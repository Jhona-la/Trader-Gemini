//! Ejecutor de Seis en USD-M Testnet, en cuenta dedicada o con reparto por símbolo.
//! Integración y arranque en informe.md. Importar este módulo no inicia tareas.
use crate::model_manifest::{sha256_hex, write_atomic};
use data_pipeline::velas_hora::{rejilla, ultima_cerrada, HORA_MS};
use execution_engine::{
    binance_api::{self as api, CosteBinance},
    binance_gateway::{
        coste_de_firma, url_de_transporte, CallPriority, Desenlace, LimiteVentana, LimitesExchange,
        Metodo, OrigenLimite, PresupuestoPuerta, Reserva, VentanaUso, ESTADO_API,
    },
    client::{classify_rate_limit_or_ban, BinanceRateLimits},
    execution_evidence::{
        parse_account_lectura, parse_active_positions, parse_query_order_response,
    },
    fixed_filter::BinanceFixedFilter as Filtro,
    puente_cuenta::DatoPosicion,
    reparto,
};
use quantum_arena::mantenimiento::{self, Tablas};
use risk_engine::perdida_diaria::{dia_utc, MS_POR_DIA_UTC};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use signal_engine::{
    mesa_cartera::{Mandato, Mesa, Regla, NO_LLEGA_MS},
    orden_cartera::{Cotizacion, Distancia, Lado, COTIZACION_VIEJA_MS},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    future::Future,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};
use strategy_core::{
    bolsa_abierta::Aprendido as DeSemana,
    bolsa_cerrada::{Aprendido, QUITA},
    cartera_seis::{con_banda, las_que_caben, otra_moneda, Seis, Serie, HORAS, PASO, PLAZAS},
    plazas::Vela,
};
// El reloj de tokio es el del sistema, y en las pruebas se puede adelantar.
use tokio::{task::JoinSet, time::Instant};

// Con el disco lleno, los de la biblioteca abortan el programa y dejarían posiciones sin vigilar.
macro_rules! println {
    ($($x:tt)*) => {{
        use std::io::Write;
        let _ = writeln!(std::io::stdout(), $($x)*);
    }};
}
macro_rules! eprintln {
    ($($x:tt)*) => {{
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), $($x)*);
    }};
}

mod abierta;
mod apunte;
mod cambios;
pub use cambios::Cambios;
mod cerrada;
pub mod comprobacion;
mod contrato;
mod cupo;
mod ensayo;
mod fuera;
mod gemelos;
mod guardado;
mod lineas;
mod mapa;
mod oido;
mod opciones;
mod oscuras;
mod parada;
mod repartidor;
pub mod repaso;

type Resultado<T> = Result<T, String>;
type Mapa<T> = BTreeMap<String, T>;
type Abiertas = BTreeMap<u64, String>;

pub use abierta::Aperturas;
pub use cerrada::Resultados;
/// De aquí salen las velas, la prima, los pagos y el volumen: datos públicos, sin clave. En Testnet casi
/// nadie negocia, y los modelos aprendieron con el mercado de verdad.
use execution_engine::client::BINANCE_BASE_URL as MERCADO;
pub use execution_engine::client::BINANCE_DEMO_URL as TESTNET;
pub use opciones::opciones;
use repartidor::Manda;
pub use repartidor::{repartidor, Cierra, Repartidor};
const PREFIJO: &str = "seis-v1-";
const PERIODO: u64 = PASO as u64 * HORA_MS;
const MINUTO_MS: u64 = 60_000;
/// Minutos que valen los precios de los contratos de bolsa.
const PRECIO_VIEJO: u64 = 5;
/// Lo más que gasta este programa en un minuto, la mitad de lo que deja Binance a todo el PC.
const PESO: usize = 1195;
const PAGINA: usize = 1500;
const PAGOS: usize = 200;
const CANDIDATAS: usize = 160;
const MAX_ENVIOS: usize = 16;
/// Veces el capital entre los modelos, los contratos de bolsa y las dos patas de las parejas. Con el apalancamiento de
/// serie, 20, son siete décimas partes de la garantía.
const BRUTO_MAXIMO: f64 = 14.0;
/// Rechazos seguidos de una pata con los que se suelta su pareja: la otra no se queda sola.
const SE_SUELTA: u32 = 3;
/// Lecturas seguidas de la cuenta con cero dólares que hacen falta para creerlo. Una suelta es una lectura rara.
const SE_CREE_EL_CERO: u32 = 5;
/// Binance las llama monedas, pero son un dólar y oro. El examen no las tenía.
const NO_SON_MONEDAS: [&str; 2] = ["USDCUSDT", "PAXGUSDT"];
/// Testnet tiene libros casi vacíos y precios que no siguen a los de verdad. Con más hueco que esto entre
/// compra y venta, o más lejos que esto del precio real, la moneda no entra.
const HUECO_MAXIMO: f64 = 0.01;
const LEJOS_DEL_REAL: f64 = 0.05;
const ORDEN: &str = "/fapi/v1/order";
const CUENTA: &str = "/fapi/v2/account";
const BREVE: &str = "/fapi/v3/account";
const POSICIONES: &str = "/fapi/v2/positionRisk";
const ABIERTAS: &str = "/fapi/v1/openOrders";
const CONDICIONALES: &str = "/fapi/v1/openAlgoOrders";
const MODO: &str = "/fapi/v1/positionSide/dual";
const APALANCAMIENTO: &str = "/fapi/v1/leverage";
const TRAMOS: &str = "/fapi/v1/leverageBracket";
const COMISION: &str = "/fapi/v1/commissionRate";
const TRATOS: &str = "/fapi/v1/userTrades";

/// La referencia opcional es (día UTC desde Unix, patrimonio USDT al abrir ese día).
/// Sólo se utiliza si no existe referencia persistida para ese día.
#[derive(Clone, Copy)]
pub struct Configuracion<'a> {
    pub activa: bool,
    pub cambia: Option<&'a Cambios>,
    pub base: &'a str,
    pub estado: &'a Path,
    /// Cuando este archivo aparece se cierra todo y [`ejecutar`] termina.
    pub alto: &'a Path,
    /// Hora UTC en milisegundos para el cierre o el relevo.
    pub hasta: Option<u64>,
    /// Entregar al llegar la hora. ALTO y el rescate siguen cerrando.
    pub relevo: bool,
    /// Cuántos minutos antes de `hasta` se empieza a recoger, hasta 60: nadie entra, y lo que hay sale esperando en el
    /// libro. A la hora se cruza sólo lo que quede, y las parejas enteras. Con 0, a la hora se cruza todo.
    pub recoge: u64,
    pub referencia: Option<(u64, f64)>,
    /// Veces el tamaño con el que se midió, que es un 10 % de volatilidad al año. De 1 a 5.
    pub tamano: f64,
    /// Cuántas veces el capital caben entre los dos motores, para la cuenta de verdad. Con él miran además lo que Binance
    /// cuenta por toda la cuenta: las órdenes de los dos, el precio de marca y su banda. De 1 a 20.
    pub tope: Option<f64>,
    /// Lo que puede perder la cuenta en el día antes de cerrarlo todo, en partes de como empezó, de 0,05 a 0,5. Si no se dice, lo
    /// de [`queda`].
    pub freno: Option<f64>,
    /// Los dólares por debajo de los que se cierra todo y no se vuelve a abrir, ni otro día ni arrancando otra vez con el mismo diario.
    pub suelo: Option<f64>,
    /// Lleva también los contratos de bolsa mientras la bolsa está cerrada, con otras tantas veces el capital
    /// como mucho.
    pub bolsa: bool,
    /// El tamaño de los contratos de bolsa, si no es el de la cartera.
    pub tamano_bolsa: Option<f64>,
    /// Lo aprendido de los cierres pasados. Sin esto, los contratos de bolsa van con la fórmula.
    pub aprendido: Option<&'a Arc<Aprendido>>,
    /// Lo aprendido de los días de entre semana. Sin esto, con la bolsa abierta no se lleva ninguno.
    pub semana: Option<&'a Arc<DeSemana>>,
    /// Cada cuántos segundos se deciden los contratos de bolsa, de 5 a 60. Cada minuto, si no se dice.
    pub cada_bolsa: Option<u64>,
    /// Lo mismo, con la bolsa abierta. Con menos de quince, los precios se escuchan en vez de preguntarse.
    pub cada_semana: Option<u64>,
    /// Cada contrato de bolsa lleva lo suyo, según lo que quitaría su peor salto, y ninguno más de estas veces la cuenta, de
    /// 0,05 a 1,2. Entre semana, además, lo que se lleva espera en el libro a venderse con ganancia. Sin esto, todos lo mismo.
    pub en_uno: Option<f64>,
    pub cada_precio: bool,
    /// La parte de la cuenta que se puede llevar ese salto, de 0,01 a 0,2. Si no se dice, 0,09.
    pub pierde_bolsa: Option<f64>,
    /// Con la bolsa cerrada, la parte de la cuenta que se puede llevar en una hora que todo se mueva a la vez, de 0,02 a 0,2.
    /// Lo que se lleva de más a un lado se suelta cruzando el libro antes de que quite tanto. Hace falta `en_uno`.
    pub suelta_bolsa: Option<f64>,
    /// Entre semana, lo más que se pone en un contrato de bolsa, en dólares, de 10 en adelante. Hace falta `en_uno`.
    pub dolares_semana: Option<f64>,
    /// Entre semana, las órdenes de los contratos de bolsa se ponen un escalón por delante del mejor precio si hay sitio.
    pub delante_bolsa: bool,
    /// En cuántos contratos de bolsa se tienen órdenes a la vez, de 10 a 40. Si no se dice, los que deja Binance según cada
    /// cuánto se decide.
    pub contratos_bolsa: Option<usize>,
    /// En cuántos contratos de bolsa se tiene posición a la vez, de 10 a 49. Si no se dice, en los que haga falta.
    pub juntos_bolsa: Option<usize>,
    /// Los contratos de bolsa que no se operan en esta corrida, separados por comas.
    pub quita_bolsa: Option<&'a str>,
    /// Los contratos de bolsa en los que no se abre con la bolsa abierta, porque ahí no pagan, separados por comas.
    pub quita_semana: Option<&'a str>,
    /// Entre semana, la regla que manda según el dinero que haya, con lo más que se pone en un contrato y los que no pagan: los
    /// dos sueltos no se admiten a la vez. Hace falta `en_uno`.
    pub repartidor: Option<&'a Arc<Repartidor>>,
    /// Entre semana no se lleva nada de una empresa mientras da resultados, si se sabe cuándo.
    pub resultados: Option<&'a Arc<Resultados>>,
    /// Entre semana, lo que se espera que hagan las de Asia al abrir su bolsa, si se pide.
    pub aperturas: Option<&'a Arc<Aperturas>>,
    pub familias: Option<&'a Arc<Familias>>,
    /// Lleva también parejas: la misma moneda vendida en un contrato y comprada en el otro. Veces el capital por
    /// lado entre todas, de 0 (ninguna) a 5.
    pub parejas: f64,
    /// El archivo donde quedan las velas ya bajadas, para que la corrida siguiente sólo pida las nuevas.
    pub velas: Option<&'a Path>,
}

impl Default for Configuracion<'_> {
    fn default() -> Self {
        Self {
            activa: false,
            cambia: None,
            base: TESTNET,
            estado: Path::new("cartera_viva.testnet.json"),
            alto: Path::new("cartera_viva.alto"),
            hasta: None,
            relevo: false,
            recoge: 0,
            referencia: None,
            tamano: 1.0,
            tope: None,
            freno: None,
            suelo: None,
            bolsa: false,
            tamano_bolsa: None,
            aprendido: None,
            semana: None,
            cada_bolsa: None,
            cada_semana: None,
            en_uno: None,
            cada_precio: false,
            pierde_bolsa: None,
            suelta_bolsa: None,
            dolares_semana: None,
            delante_bolsa: false,
            contratos_bolsa: None,
            juntos_bolsa: None,
            quita_bolsa: None,
            quita_semana: None,
            repartidor: None,
            resultados: None,
            aperturas: None,
            familias: None,
            parejas: 0.0,
            velas: None,
        }
    }
}

impl Configuracion<'_> {
    fn por_precio(&self) -> Option<&Arc<DeSemana>> {
        (self.cada_precio && self.bolsa && self.en_uno.is_some()).then_some(self.semana?)
    }

    fn limites(&self) -> Resultado<()> {
        if self.base != TESTNET {
            return Err("dirección ajena a Testnet".into());
        }
        if !(1.0..=5.0).contains(&self.tamano) {
            return Err("el tamaño va de 1 a 5".into());
        }
        if self.tope.is_some_and(|x| !(1.0..=20.0).contains(&x)) {
            return Err("TG_CARTERA_TOPE va de 1 a 20".into());
        }
        if self.freno.is_some_and(|x| !(0.05..=0.5).contains(&x)) {
            return Err("TG_CARTERA_FRENO va de 0,05 a 0,5".into());
        }
        if self
            .suelo
            .is_some_and(|x| !(1.0..f64::INFINITY).contains(&x))
        {
            return Err("TG_CARTERA_SUELO son dólares, uno como poco".into());
        }
        if self.suelo.is_some() && self.tope.is_none() {
            return Err("SUELO necesita TOPE, para que lo sepan los dos motores".into());
        }
        // Con más de ocho, sólo si a cada contrato se le mira el salto
        let hasta = if self.en_uno.is_some() { 14.0 } else { 8.0 };
        if !(1.0..=hasta).contains(&self.tamano_bolsa.unwrap_or(1.0)) {
            return Err(format!("el de los contratos de bolsa va de 1 a {hasta}"));
        }
        ritmo(self.cada_semana)?;
        if ritmo(self.cada_bolsa)? < 5_000 {
            return Err("con la bolsa cerrada se decide cada 5 segundos como mucho".into());
        }
        if self.familias.is_some() && self.en_uno.is_none() {
            return Err("las familias necesitan el reparto por riesgo".into());
        }
        if self.en_uno.is_some_and(|x| !(0.05..=1.2).contains(&x)) {
            return Err("en un contrato de bolsa se pone de 0,05 a 1,2 veces la cuenta".into());
        }
        if (self.pierde_bolsa).is_some_and(|x| self.en_uno.is_none() || !(0.01..=0.2).contains(&x))
        {
            return Err("un salto se puede llevar de 0,01 a 0,2 de la cuenta, y sólo si cada contrato lleva lo suyo".into());
        }
        if (self.suelta_bolsa).is_some_and(|x| self.en_uno.is_none() || !(0.02..=0.2).contains(&x))
        {
            return Err("si todo se mueve a la vez se suelta con 0,02 a 0,2 de la cuenta, y sólo si cada contrato lleva lo suyo".into());
        }
        if self.repartidor.is_some_and(|r| r.a_la_vez())
            && (self.suelta_bolsa.is_none() || self.aprendido.is_none())
        {
            return Err(
                "la regla mira a todos a la vez, y eso necesita soltar lo que sobra y lo aprendido"
                    .into(),
            );
        }
        if self.repartidor.is_some_and(|r| r.mira_lo_que_cuesta())
            && !self.semana.is_some_and(|s| s.sabe_lo_que_cuesta())
        {
            return Err(
                "la regla mira lo que cuesta cada orden, y lo aprendido de entre semana no lo trae"
                    .into(),
            );
        }
        if (self.dolares_semana)
            .is_some_and(|x| self.en_uno.is_none() || !x.is_finite() || x < 10.0)
        {
            return Err(
                "en un contrato se ponen 10 dólares o más, y sólo si cada uno lleva lo suyo".into(),
            );
        }
        let sueltos = self.dolares_semana.is_some() || self.quita_semana.is_some();
        if self.repartidor.is_some() && (sueltos || self.en_uno.is_none()) {
            return Err("con la regla de entre semana cada contrato lleva lo suyo, y los dólares y los que no pagan van en su archivo".into());
        }
        if (self.contratos_bolsa).is_some_and(|n| !(10..=40).contains(&n)) {
            return Err("se tienen órdenes en 10 a 40 contratos de bolsa a la vez".into());
        }
        if (self.juntos_bolsa).is_some_and(|n| !(10..=49).contains(&n)) {
            return Err("se tiene posición en 10 a 49 contratos de bolsa a la vez".into());
        }
        if self.recoge > 60 {
            return Err("se empieza a recoger una hora antes como mucho".into());
        }
        // Una pareja más pequeña que la banda de los modelos se confundiría con lo suyo
        if self.parejas != 0.0 && !(0.1..=5.0).contains(&self.parejas) {
            return Err("las parejas van de 0,1 a 5 veces el capital, o 0 sin ellas".into());
        }
        let bolsa = self.tamano_bolsa.unwrap_or(self.tamano);
        let bruto = self.tamano + 2.0 * self.parejas + if self.bolsa { bolsa } else { 0.0 };
        // Si cada contrato de bolsa lleva lo suyo, el margen se cuenta antes de pedir: cabe una vez más, la de los modelos
        let caben = BRUTO_MAXIMO + f64::from(self.en_uno.is_some());
        if bruto > caben {
            return Err(format!(
                "{bruto} veces el capital entre todo, y caben {caben}"
            ));
        }
        Ok(())
    }

    fn comprobar(&self) -> Resultado<bool> {
        self.limites()?;
        let direccion = std::env::var_os("TG_DIRECCION_SEIS").unwrap_or_default();
        let choca = |otra| se_pisan(Path::new(&direccion), otra);
        if !direccion.is_empty() && (choca(self.estado) || choca(self.alto)) {
            return Err("TG_DIRECCION_SEIS borraría el diario o pediría el alto".into());
        }
        let choca = |otra| self.velas.is_some_and(|v| se_pisan(v, otra));
        if choca(self.estado) || choca(self.alto) {
            return Err("TG_CARTERA_VELAS borraría el diario o pediría el alto".into());
        }
        Ok(self.activa)
    }
}

/// Cada cuánto se deciden los contratos de bolsa, en milisegundos.
fn ritmo(segundos: Option<u64>) -> Resultado<u64> {
    match segundos.unwrap_or(60) {
        s @ (1 | 5 | 10 | 15 | 20 | 30 | 60) => Ok(s * 1_000),
        s => Err(format!(
            "los contratos de bolsa se deciden cada 1, 5, 10, 15, 20, 30 o 60 segundos, y no cada {s}"
        )),
    }
}

fn contrato_usdt(s: &str) -> bool {
    let letra = |c: char| c.is_ascii_uppercase() || c.is_ascii_digit();
    s.strip_suffix("USDT").is_some_and(|s| !s.is_empty()) && s.chars().all(letra)
}

/// Contratos separados por comas. Uno mal escrito no quitaría nada, así que no se admite.
fn lista(texto: &str) -> Resultado<BTreeSet<String>> {
    let partes = texto.split(',').map(str::trim).filter(|s| !s.is_empty());
    partes
        .map(|s| match contrato_usdt(s) {
            true => Ok(s.to_owned()),
            false => Err(format!("«{s}» no es un contrato en USDT")),
        })
        .collect()
}

/// Con qué se llevan los contratos de bolsa en esta corrida.
fn ajustes(config: &Configuracion<'_>) -> Resultado<cerrada::Ajustes> {
    Ok(cerrada::Ajustes {
        veces: config.tamano_bolsa.unwrap_or(config.tamano),
        sabe: config.aprendido.cloned(),
        semana: config.semana.cloned(),
        cada: ritmo(config.cada_bolsa)?,
        cada_semana: ritmo(config.cada_semana)?,
        en_uno: config.en_uno,
        pierde: config.pierde_bolsa.unwrap_or(QUITA),
        suelta: config.suelta_bolsa,
        dolares: config.dolares_semana,
        delante: config.delante_bolsa,
        contratos: config.contratos_bolsa,
        juntos: config.juntos_bolsa,
        entre_todos: config.tope,
        quita: config.quita_bolsa.map_or(Ok(BTreeSet::new()), lista)?,
        quita_semana: match config.repartidor {
            Some(r) => r.quita.clone(),
            None => config.quita_semana.map_or(Ok(BTreeSet::new()), lista)?,
        },
        repartidor: config.repartidor.cloned(),
        resultados: config.resultados.cloned(),
        aperturas: config.aperturas.cloned(),
        familias: config.familias.cloned(),
    })
}

/// ¿Son el mismo archivo, aunque uno se escriba relativo, con otro camino o con otras mayúsculas?
fn mismo_destino(a: &Path, b: &Path) -> bool {
    let entero = |r: &Path| {
        let r = std::path::absolute(r).unwrap_or_else(|_| r.to_path_buf());
        let carpeta = r.parent().and_then(|c| c.canonicalize().ok());
        let r = match (carpeta, r.file_name()) {
            (Some(c), Some(n)) => c.join(n),
            _ => r,
        };
        let r = r.to_string_lossy().into_owned();
        if cfg!(windows) {
            r.to_lowercase()
        } else {
            r
        }
    };
    entero(a) == entero(b)
}

/// Cada uno se escribe primero en su `.tmp`: tampoco puede ser el del otro.
fn se_pisan(a: &Path, b: &Path) -> bool {
    let tmp = |r: &Path| {
        let mut r = r.as_os_str().to_owned();
        r.push(".tmp");
        PathBuf::from(r)
    };
    mismo_destino(a, b) || mismo_destino(&tmp(a), b) || mismo_destino(a, &tmp(b))
}

/// Sólo se pisa otra dirección. `--mirar` no sabe dónde está el diario: un camino equivocado lo borraría.
fn publicar_direccion(ruta: &Path, linea: &str) -> std::io::Result<()> {
    if std::fs::read(ruta).is_ok_and(|b| !b.starts_with(b"{\"vela\":")) {
        return Err(std::io::Error::other("en TG_DIRECCION_SEIS hay otra cosa"));
    }
    write_atomic(ruta, linea.as_bytes())
}

#[derive(Clone, Debug, Default)]
struct Cuenta {
    flotante: f64,
    patrimonio: f64,
    solo_cierre: bool,
    posiciones: Mapa<f64>,
    marcas: Mapa<f64>,
    // Contrato de plaza y lado, antes de repartir la cuenta entre motores.
    riesgo_diario: BTreeMap<(String, String), (f64, f64)>,
    tramos: Arc<Tablas>,
    palancas: Mapa<u8>,
    techos: Mapa<f64>,
    iniciales: Mapa<f64>,
    ajeno: f64,
    mantenimiento: f64,
    /// Alguna moneda tiene los dos lados abiertos. Aquí no pasa solo: se cierra todo.
    dobles: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Reglas {
    limite: Filtro,
    mercado: Filtro,
    banda: (f64, f64),
    alta: u64,
    /// Cuándo se liquida el contrato. En un perpetuo sano, el año 2100.
    entrega: u64,
    /// El contrato está en USDC, y allí quien espera en el libro no paga comisión.
    en_usdc: bool,
}

trait Creible {
    fn estrecho(&self) -> bool;
    fn creible(&self, real: f64) -> bool;
}

impl Creible for Cotizacion {
    fn estrecho(&self) -> bool {
        self.venta <= self.compra * (1.0 + HUECO_MAXIMO)
    }

    fn creible(&self, real: f64) -> bool {
        self.estrecho() && ((self.compra + self.venta) * 0.5 / real - 1.0).abs() <= LEJOS_DEL_REAL
    }
}

impl Reglas {
    fn en_banda(&self, lado: Lado, precio: f64, marca: f64) -> bool {
        (lado != Lado::Compra || precio <= marca * self.banda.1)
            && (lado != Lado::Venta || precio >= marca * self.banda.0)
    }

    /// Todo lo que se puede comprar por partes se puede cerrar por partes: un solo paso, y desde uno.
    fn sin_restos(&self) -> bool {
        [self.limite, self.mercado]
            .iter()
            .all(|f| f.step_size == self.limite.step_size && f.min_qty <= f.step_size)
    }
}

/// El transporte nunca decide metas, reintentos de órdenes ni cierres.
trait Bolsa: Send + Sync + 'static {
    fn ahora(&self) -> u64;
    fn comun(&self) -> Arc<Mutex<Comun>> {
        Arc::default()
    }
    /// El que escucha a la bolsa real, si se decide tan a menudo que preguntando no llega el cupo.
    fn canal(&self) -> Option<&oido::Canal> {
        None
    }
    // En la reproducción el diario intermedio no puede reanudar una cuenta virtual.
    #[cfg(feature = "repaso-noche")]
    const SOLO_MEMORIA: bool = false;
    #[cfg(any(test, feature = "repaso-noche"))]
    fn mide(&self, _: bool, _: bool, _: Option<&Objetivo>, _: &[Pedido]) {}
    /// El freno del día está echado: no hay nada que decidir.
    fn frenada(&self) {}
    fn revisar_cupo(&self, _: u64) -> impl Future<Output = ()> + Send {
        async {}
    }
    fn revisar_marcas(&self) -> impl Future<Output = ()> + Send {
        async {}
    }
    fn libros_ahora(&self) -> Option<(Value, bool)> {
        None
    }
    /// Pone en cada contrato esa palanca.
    fn sube_palancas(&self, _: Mapa<u8>) -> impl Future<Output = ()> + Send {
        async {}
    }
    fn seguir_libros(&self, _: &oido::Canal, _: &[String]) {}
    fn escuchar(self: Arc<Self>, _: oido::Emisor) -> impl Future<Output = ()> + Send {
        async {}
    }
    fn datos(&self, dato: Dato<'_>) -> impl Future<Output = Resultado<Value>> + Send;
    fn contratos(&self) -> impl Future<Output = Resultado<Mapa<Reglas>>> + Send {
        async move { catalogo(&self.datos(Dato::Catalogo).await?) }
    }
    /// Velas de otra plaza que cierran después de `desde` y hasta `hasta`. Vacío si la moneda no cotiza allí.
    fn fuera(
        &self,
        _plaza: usize,
        _simbolo: &str,
        _desde: u64,
        _hasta: u64,
    ) -> impl Future<Output = Resultado<fuera::Velas>> + Send {
        async { Ok(Vec::new()) }
    }
    fn tramos(&self) -> impl Future<Output = Resultado<Tablas>> + Send {
        async { Err("sin tramos".into()) }
    }
    fn cuenta(&self, contrastar: bool) -> impl Future<Output = Resultado<Cuenta>> + Send;
    fn saldos(&self, c: &Cuenta) -> Resultado<Mapa<f64>> {
        Ok(c.posiciones.clone())
    }
    fn abiertas(&self) -> impl Future<Output = Resultado<Abiertas>> + Send;
    fn paradas(&self) -> Option<&Mutex<Vec<Value>>> {
        None
    }
    fn auxiliar(&self, _: &str, _: Peticion) -> impl Future<Output = Resultado<Value>> + Send {
        async { Err("sin paradas".into()) }
    }
    /// Se comprueba la zona reservada y el modo de dos lados de la cuenta.
    fn reservada(&self) -> impl Future<Output = Resultado<()>> + Send;
    fn orden(&self, pedido: &Pedido) -> impl Future<Output = Resultado<Respuesta>> + Send;
    /// Apunta lo que cobra hoy en un contrato: por esperar en el libro, por cruzar y por esperar sólo a la gente de la app.
    /// Esperar en los de bolsa es gratis «hasta nuevo aviso», y de eso vive su cartera.
    fn apunta_comisiones(&self) -> impl Future<Output = ()> + Send {
        async {}
    }
    /// Las monedas con dos contratos: su nombre, el de su gemelo y si el gemelo es el de USDC.
    fn parejas(&self) -> Vec<(String, String, bool)> {
        Vec::new()
    }
    /// Lo comprado y vendido de una moneda entre dos horas, las dos incluidas.
    fn tratos(
        &self,
        _simbolo: &str,
        _desde: u64,
        _hasta: u64,
    ) -> impl Future<Output = Resultado<Value>> + Send {
        async { Ok(Value::Array(Vec::new())) }
    }
}

#[derive(Clone, Copy)]
enum Dato<'a> {
    Hora,
    Catalogo,
    /// El de la bolsa real: en Testnet faltan nueve de cada diez contratos de acciones.
    CatalogoReal,
    Volumen,
    /// Lo último que vale cada contrato en la bolsa real.
    Precios,
    Libros,
    Velas {
        simbolo: &'a str,
        desde: u64,
        n: usize,
        prima: bool,
    },
    /// Velas de un minuto: del contrato o de su índice, que con la bolsa abierta es el precio de la acción.
    Minutos {
        simbolo: &'a str,
        desde: u64,
        n: usize,
        indice: bool,
    },
    /// El índice de todos, ahora.
    Indices,
    /// El libro de todos en la bolsa real.
    LibrosReales,
    Pagos {
        simbolo: &'a str,
        desde: u64,
        hasta: u64,
    },
}

// --- Calendario y series. Todos los sellos de vela son de APERTURA. ---

fn corte(ahora: u64) -> u64 {
    // el examen decide a las 0, 4, 8... UTC con la vela que acaba de cerrar, la que abrió a las 23, 3, 7...
    corte_cada(PERIODO, ahora)
}

/// La última vela con la que toca decidir si se decide cada `periodo`.
fn corte_cada(periodo: u64, ahora: u64) -> u64 {
    (ultima_cerrada(ahora) + HORA_MS) / periodo * periodo - HORA_MS
}

fn numero(v: &Value) -> Resultado<f64> {
    v.as_f64()
        .or_else(|| v.as_str()?.parse().ok())
        .filter(|n| n.is_finite())
        .ok_or_else(|| "número ausente o no finito".into())
}

fn filas(v: &Value) -> Resultado<&[Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| "se esperaba una lista".into())
}

fn simbolo(v: &Value) -> Resultado<&str> {
    v["symbol"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "falta el símbolo".into())
}

fn reglas(v: &Value, con_tope: bool) -> Resultado<Reglas> {
    let filtros = filas(&v["filters"])?;
    let filtro = |nombre: &str| {
        filtros
            .iter()
            .find(|f| f["filterType"] == nombre)
            .ok_or_else(|| format!("falta {nombre}"))
    };
    let precio = filtro("PRICE_FILTER")?;
    let minimo = numero(&filtro("MIN_NOTIONAL")?["notional"])?;
    let construir = |lote: &Value| -> Resultado<Filtro> {
        let f = Filtro::with_limits(
            numero(&precio["tickSize"])?,
            numero(&lote["stepSize"])?,
            numero(&precio["minPrice"])?,
            numero(&precio["maxPrice"])?,
            // Binance manda minQty 0 en alguna moneda: ahí el mínimo es el paso.
            numero(&lote["minQty"])?.max(numero(&lote["stepSize"])?),
            numero(&lote["maxQty"])?,
            minimo,
        );
        if !f.is_valid_config() || minimo <= 0.0 {
            return Err("filtros inválidos".into());
        }
        Ok(f)
    };
    // Un filtro de apertura ausente no retira del catálogo un contrato que hay que cerrar.
    let banda = filtro("PERCENT_PRICE")
        .and_then(|f| Ok((numero(&f["multiplierDown"])?, numero(&f["multiplierUp"])?)));
    Ok(Reglas {
        banda: if con_tope {
            banda.unwrap_or_default()
        } else {
            banda?
        },
        limite: construir(filtro("LOT_SIZE")?)?,
        mercado: construir(filtro("MARKET_LOT_SIZE")?)?,
        alta: v["onboardDate"].as_u64().ok_or("falta onboardDate")?,
        // Sin fecha de baja no se habilitan entradas de Bolsa con tope. El lote sigue sirviendo para salir.
        entrega: v["deliveryDate"]
            .as_u64()
            .unwrap_or(if con_tope && cerrada::es_suyo(v) {
                0
            } else {
                u64::MAX
            }),
        en_usdc: v["marginAsset"] == "USDC",
    })
}

/// El catálogo se lee cada minuto y sus avisos son siempre los mismos: cada uno se dice una vez.
fn una_vez(aviso: String) {
    static DICHOS: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    let mut dichos = DICHOS.lock().unwrap_or_else(|e| e.into_inner());
    if !dichos.contains(&aviso) {
        println!("{aviso}");
        dichos.insert(aviso);
    }
}

fn catalogo(info: &Value) -> Resultado<Mapa<Reglas>> {
    catalogo_para(info, reparto::de_cartera)
}

fn catalogo_para(info: &Value, admite: impl Fn(&str) -> bool) -> Resultado<Mapa<Reglas>> {
    contratos_de(info, admite, es_moneda, false)
}

fn es_moneda(v: &Value) -> bool {
    // El contrato en USDC sólo vale si ya trae el nombre de la moneda: es donde se opera.
    let en_dolares = |x: &Value| x == "USDT" || x == "USDC";
    v["contractType"] == "PERPETUAL"
        && en_dolares(&v["quoteAsset"])
        && v["underlyingType"] == "COIN"
        && NO_SON_MONEDAS.iter().all(|x| v["symbol"] != *x)
}

/// Las reglas de los contratos que cotizan, son de los que se piden y se pueden cerrar enteros.
fn contratos_de(
    info: &Value,
    admite: impl Fn(&str) -> bool,
    son: impl Fn(&Value) -> bool,
    con_tope: bool,
) -> Resultado<Mapa<Reglas>> {
    let mut salida = Mapa::new();
    for v in filas(&info["symbols"])? {
        if v["status"] != "TRADING" || v["marginAsset"] != v["quoteAsset"] || !son(v) {
            continue;
        }
        let s = simbolo(v)?;
        if !s.ends_with("USDT") || !admite(s) {
            continue;
        }
        let r = match reglas(v, con_tope) {
            // Un llenado a medias dejaría un resto que ninguna orden puede cerrar.
            Ok(r) if !r.sin_restos() => {
                una_vez(format!(
                    "CATALOGO se salta {s}: su lote mínimo es mayor que su paso"
                ));
                continue;
            }
            Ok(r) => {
                if matches!(r.entrega, 0 | u64::MAX) {
                    una_vez(format!("CATALOGO {s} no dice cuándo se retira"));
                }
                r
            }
            Err(e) => {
                una_vez(format!("CATALOGO se salta {s}: {e}"));
                continue;
            }
        };
        if salida.insert(s.into(), r).is_some() {
            return Err("catálogo duplicado".into());
        }
    }
    if salida.is_empty() {
        return Err("catálogo vacío".into());
    }
    Ok(salida)
}

fn mas_dinero(datos: &Value, reglas: &Mapa<Reglas>, ultima: u64) -> Resultado<Vec<String>> {
    let mut volumen = Mapa::new();
    let alta_maxima = ultima.saturating_sub(1439 * HORA_MS);
    for v in filas(datos)? {
        let s = simbolo(v)?;
        let Some(r) = reglas.get(s) else { continue };
        // Seis exige al menos sesenta días y vuelve a ordenar por dinero de treinta días.
        if r.alta > alta_maxima {
            continue;
        }
        let dinero = numero(&v["quoteVolume"])?;
        if dinero < 0.0 || volumen.insert(s.to_owned(), dinero).is_some() {
            return Err("volumen inválido o repetido".into());
        }
    }
    // Testnet tiene monedas que la bolsa real no: sin volumen no son candidatas.
    let mut orden: Vec<_> = volumen.into_iter().filter(|(_, v)| *v > 0.0).collect();
    orden.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    // Seis se queda con las cien de más dinero en treinta días: hay que darle de sobra
    orden.truncate(CANDIDATAS);
    if orden.len() < 10 {
        return Err("menos de diez contratos aptos".into());
    }
    Ok(orden.into_iter().map(|(s, _)| s).collect())
}

#[derive(Serialize, Deserialize)]
struct Historia {
    ultima: u64,
    columnas: [Vec<f64>; 8],
    fuera: [fuera::DeFuera; PLAZAS],
    /// Lo dice el catálogo en cada cálculo.
    #[serde(skip)]
    en_usdc: bool,
}

impl Historia {
    fn serie(&self) -> Serie<'_> {
        let [cierre, alto, bajo, volumen_usdt, operaciones, compra_usdt, prima, pago] =
            &self.columnas;
        Serie {
            cierre,
            alto,
            bajo,
            volumen_usdt,
            operaciones,
            compra_usdt,
            prima,
            pago,
            fuera: self.fuera.each_ref().map(|f| f.fila.as_slice()),
            sin_comision: self.en_usdc,
        }
    }

    fn valida(&self, alta: u64) -> bool {
        let s = self.serie();
        let desde = self.ultima - (HORAS - 1) as u64 * HORA_MS;
        let mut sin_pago = 0;
        for i in 0..HORAS {
            if desde + (i as u64 + 1) * HORA_MS <= alta {
                continue;
            }
            if !(s.cierre[i].is_finite()
                && s.alto[i].is_finite()
                && s.bajo[i].is_finite()
                && s.bajo[i] > 0.0
                && s.bajo[i] <= s.cierre[i]
                && s.cierre[i] <= s.alto[i]
                && s.volumen_usdt[i].is_finite()
                && s.volumen_usdt[i] >= 0.0
                && s.operaciones[i].is_finite()
                && s.operaciones[i] >= 0.0
                && s.compra_usdt[i].is_finite()
                && s.compra_usdt[i] >= 0.0
                && s.prima[i].is_finite())
            {
                return false;
            }
            sin_pago = if s.pago[i].is_finite() {
                0
            } else {
                sin_pago + 1
            };
            if sin_pago >= 8 {
                return false;
            }
        }
        true
    }
}

fn nuevas(anterior: Option<u64>, ultima: u64) -> Resultado<usize> {
    match anterior {
        None => Ok(HORAS),
        Some(a) if a <= ultima => Ok(((ultima - a) / HORA_MS).min(HORAS as u64) as usize),
        _ => Err("retroceso respecto a la serie".into()),
    }
}

fn paginas(ultima: u64, n: usize) -> impl Iterator<Item = (u64, usize)> {
    (0..n)
        .step_by(PAGINA)
        .map(move |i| (ultima - (n - i - 1) as u64 * HORA_MS, (n - i).min(PAGINA)))
}

fn pagina(velas: &Value, primas: &Value, desde: u64, n: usize) -> Resultado<[Vec<f64>; 8]> {
    let fin = desde + n as u64 * HORA_MS;
    let r = rejilla(velas, primas, fin - HORA_MS, n).ok_or("rejilla inválida")?;
    let mut operaciones = vec![f64::NAN; n];
    let mut compra = vec![f64::NAN; n];
    for (datos, es_prima) in [(velas, false), (primas, true)] {
        let mut previa = None;
        for fila in filas(datos)? {
            let t = fila[0].as_u64().ok_or("vela sin hora")?;
            if !(desde..fin).contains(&t) || t % HORA_MS != 0 || previa.is_some_and(|p| p >= t) {
                return Err("vela fuera de página, abierta o repetida".into());
            }
            previa = Some(t);
            if !es_prima {
                let i = ((t - desde) / HORA_MS) as usize;
                operaciones[i] = numero(&fila[8])?;
                compra[i] = numero(&fila[10])?;
            }
        }
    }
    Ok([
        r.cierre,
        r.alto,
        r.bajo,
        r.volumen_usdt,
        operaciones,
        compra,
        r.prima,
        vec![f64::NAN; n],
    ])
}

fn colocar_pagos(
    datos: &Value,
    s: &str,
    inicio: u64,
    cursor: u64,
    pago: &mut [f64],
) -> Resultado<Option<u64>> {
    let lista = filas(datos)?;
    let mut siguiente = cursor;
    let fin = inicio + pago.len() as u64 * HORA_MS;
    for v in lista {
        let t = v["fundingTime"].as_u64().ok_or("pago sin hora")?;
        if simbolo(v)? != s || !(siguiente..fin).contains(&t) {
            return Err("pago de otra moneda, repetido o fuera de hora".into());
        }
        let i = ((t - inicio) / HORA_MS) as usize;
        if pago[i].is_finite() {
            return Err("dos pagos en una hora".into());
        }
        pago[i] = numero(&v["fundingRate"])?;
        siguiente = t + 1;
    }
    Ok((lista.len() == PAGOS && siguiente < fin).then_some(siguiente))
}

/// Sólo reemplaza la serie cuando las ocho columnas nuevas son utilizables. Un fallo de la red es un error;
/// unos datos que no sirven dejan fuera a esa moneda y devuelve el motivo.
async fn completar(
    b: &impl Bolsa,
    s: &str,
    alta: u64,
    ultima: u64,
    cache: &mut Mapa<Historia>,
) -> Resultado<Option<String>> {
    let anterior = cache.get(s);
    let n = nuevas(anterior.map(|h| h.ultima), ultima)?;
    if n == 0 {
        return Ok(None);
    }
    let mut columnas: [Vec<f64>; 8] = std::array::from_fn(|i| {
        let mut v = Vec::with_capacity(HORAS);
        if let Some(h) = anterior {
            v.extend_from_slice(&h.columnas[i][n..]);
        }
        v
    });
    for (desde, largo) in paginas(ultima, n) {
        let dato = |prima| Dato::Velas {
            simbolo: s,
            desde,
            n: largo,
            prima,
        };
        let v = b.datos(dato(false)).await?;
        let p = b.datos(dato(true)).await?;
        let nueva = match pagina(&v, &p, desde, largo) {
            Ok(x) => x,
            Err(e) => return Ok(Some(e)),
        };
        for (columna, trozo) in columnas.iter_mut().zip(nueva) {
            columna.extend(trozo);
        }
    }
    let inicio = ultima - (n - 1) as u64 * HORA_MS;
    let mut cursor = inicio;
    loop {
        let pagos = b
            .datos(Dato::Pagos {
                simbolo: s,
                desde: cursor,
                hasta: ultima + HORA_MS - 1,
            })
            .await?;
        match colocar_pagos(&pagos, s, inicio, cursor, &mut columnas[7][HORAS - n..]) {
            Ok(Some(t)) => cursor = t,
            Ok(None) => break,
            Err(e) => return Ok(Some(e)),
        }
    }
    let mut h = Historia {
        ultima,
        columnas,
        fuera: Default::default(),
        en_usdc: false,
    };
    if !h.valida(alta) {
        return Ok(Some("serie incompleta".into()));
    }
    h.fuera = cache.remove(s).map(|h| h.fuera).unwrap_or_default();
    cache.insert(s.to_owned(), h);
    Ok(None)
}

#[derive(Default)]
struct Objetivo {
    ultima: u64,
    /// De los contratos de bolsa: la lista vale una hora, y sus órdenes van siempre pegadas al mejor precio.
    bolsa: bool,
    // El índice del modelo sólo existe durante el cálculo. Después siempre se usa el símbolo.
    pesos: Mapa<(f64, f64)>,
    /// Lo que cuesta operar cada una, para la banda.
    costes: Mapa<f64>,
    /// La página con lo que esperan los modelos.
    mapa: String,
    /// Aparte de los pesos, y sin contar con ellos.
    parejas: Vec<gemelos::Pareja>,
    /// Los contratos de bolsa cambian de peso cada poco, con el precio de entonces.
    vivo: Option<cerrada::Vivo>,
    saltos: Mapa<f64>,
    /// A qué distancia del precio medio se vende con ganancia lo que se lleva de cada uno.
    gana: Mapa<f64>,
    /// Los que bajan hasta su peso ya, cruzando el libro.
    ya: BTreeSet<String>,
    /// Los dólares que se cogen ya del otro lado del libro, de los que entran y prometen tanto que no esperan, y lo que se puede
    /// pagar de más que esperando.
    coge: Mapa<(f64, f64)>,
    /// Las órdenes se ponen un escalón por delante del mejor precio, si hay sitio.
    delante: bool,
    /// La corrida se acaba: no se quiere nada, y lo que hay sale esperando en el libro.
    recoge: bool,
}

impl Objetivo {
    /// ¿Sigue siendo con el que hay que operar?
    fn vale(&self, ahora: u64) -> bool {
        self.ultima == corte_cada(periodo(self.bolsa), ahora)
    }

    /// ¿Hay que volver a mirar los precios de los contratos de bolsa?
    fn toca(&self, ahora: u64) -> bool {
        (self.vivo.as_ref()).is_some_and(|v| v.toca(ahora))
    }

    /// ¿Se puede abrir algo con estos pesos? No con precios de hace más de cinco minutos, ni entre semana con Nueva York
    /// negociando.
    fn abre(&self, ahora: u64) -> bool {
        let hace = |v: &cerrada::Vivo| (ahora / MINUTO_MS).saturating_sub(v.mirado / MINUTO_MS);
        (self.vivo.as_ref()).is_none_or(|v| {
            hace(v) <= PRECIO_VIEJO
                && !v.por_abrir(ahora)
                && v.parte > 0.0
                && v.ajustes
                    .repartidor
                    .as_ref()
                    .is_none_or(|r| r.pone(v.abierta(), ahora) == v.parte)
        })
    }

    /// El dinero con el que se hacen sus cuentas.
    fn dinero(&self, cuenta: &Cuenta) -> f64 {
        match &self.vivo {
            Some(v) => v.dinero(cuenta),
            None => reparto::parte_cartera(cuenta.patrimonio),
        }
    }

    /// Los pesos con los precios de ahora y lo que hay en la cuenta. Si no salen, se quedan los de antes.
    fn al_minuto(
        &mut self,
        mirada: &abierta::Mirada,
        ahora: u64,
        cuenta: &Cuenta,
        reglas: &Mapa<Reglas>,
        memoria: &mut cerrada::Memoria,
    ) {
        let Some(v) = &mut self.vivo else { return };
        match v.pesos_de_ahora(mirada, ahora, cuenta, reglas, memoria) {
            Ok(q) => {
                (self.pesos, self.gana, self.ya, self.coge) = (q.pesos, q.gana, q.ya, q.coge);
                v.mirado = ahora;
            }
            Err(e) => {
                // Lo que prometía entonces, ahora no se sabe
                self.coge.clear();
                eprintln!("BOLSA {e}");
            }
        }
    }

    // La espera del disco queda en la tarea de cálculo, fuera del pulso de la mesa.
    async fn guardar_direccion(&self) {
        let Some(ruta) = std::env::var_os("TG_DIRECCION_SEIS").filter(|r| !r.is_empty()) else {
            return;
        };
        let linea = self.linea();
        let resultado =
            tokio::task::spawn_blocking(move || publicar_direccion(Path::new(&ruta), &linea)).await;
        if !matches!(resultado, Ok(Ok(()))) {
            eprintln!("no se publicó el objetivo de Seis: {resultado:?}");
        }
    }

    /// Para juzgarla después: la hora de la última vela y, por moneda, el peso y el precio.
    fn linea(&self) -> String {
        let pesos: Vec<_> = (self.pesos.iter())
            .filter(|(_, (p, _))| *p != 0.0)
            .map(|(s, (p, precio))| format!("\"{s}\":[{p:.6},{precio}]"))
            .collect();
        format!(
            "{{\"vela\":{},\"pesos\":{{{}}}}}",
            self.ultima,
            pesos.join(",")
        )
    }
}

/// Pone al día lo que se ve de estas monedas en otras plazas con lo que ha llegado. Lo que no llegó se queda sin dato.
fn mira_fuera(
    nombres: &[String],
    corte: u64,
    cache: &mut Mapa<Historia>,
    llegan: [Vec<fuera::Llegada>; PLAZAS],
) {
    for (p, llegan) in llegan.into_iter().enumerate() {
        println!(
            "{} {} monedas con velas nuevas, {} preguntadas",
            fuera::NOMBRES[p].to_uppercase(),
            llegan.iter().filter(|(_, v, _)| !v.is_empty()).count(),
            llegan.len()
        );
        for (s, velas, fallo) in llegan {
            if let Some(h) = cache.get_mut(&s) {
                h.fuera[p].fallo = fallo;
                h.fuera[p].pon(velas);
            }
        }
    }
    for s in nombres {
        if let Some(h) = cache.get_mut(s) {
            h.fuera.iter_mut().for_each(|f| f.al_dia(corte));
        }
    }
    let series: Vec<_> = nombres.iter().map(|s| cache[s].serie()).collect();
    for (p, i) in otra_moneda(&series) {
        let s = &nombres[i];
        println!(
            "FUERA DE {} {s}: no vale lo mismo que en Binance",
            fuera::NOMBRES[p]
        );
        if let Some(h) = cache.get_mut(s) {
            h.fuera[p].fila.clear();
        }
    }
}

async fn calcular(
    b: &impl Bolsa,
    seis: &Seis,
    reglas: &Mapa<Reglas>,
    ultima: u64,
    cache: &mut Mapa<Historia>,
) -> Resultado<Objetivo> {
    let libros = leer_libros(&b.datos(Dato::Libros).await?, b.ahora())?;
    let mut reglas = reglas.clone();
    // Binance avisa de una retirada adelantando la fecha de entrega. A menos de tres días la moneda no se
    // elige, y lo que haya en ella se cierra como lo de cualquier otra que sale de la selección.
    reglas.retain(|s, r| {
        r.entrega >= ultima + HORA_MS + RETIRADA_MS && libros.get(s).is_some_and(Creible::estrecho)
    });
    let nombres = mas_dinero(&b.datos(Dato::Volumen).await?, &reglas, ultima)?;
    cache.retain(|s, _| nombres.contains(s));
    let fin = ultima + HORA_MS;
    let [kr, us] = [0, 1].map(|p| fuera::faltan(&nombres, p, fin, cache));
    let (mut corea, mut eeuu) = (Vec::new(), Vec::new());
    let nombres: Resultado<Vec<String>> = {
        let plazas = async {
            tokio::join!(
                fuera::trae(b, 0, kr, fin, &mut corea),
                fuera::trae(b, 1, us, fin, &mut eeuu)
            )
        };
        let aqui = de_binance(b, nombres, &reglas, &libros, ultima, cache);
        tokio::pin!(plazas, aqui);
        tokio::select! {
            _ = &mut plazas => aqui.await,
            r = &mut aqui => {
                if r.is_ok() {
                    let _ = tokio::time::timeout(fuera::PACIENCIA, plazas).await;
                }
                r
            }
        }
    };
    // Aunque Binance falle, lo que han contestado las plazas vale para el intento siguiente
    mira_fuera(nombres.as_deref().unwrap_or(&[]), fin, cache, [corea, eeuu]);
    let nombres = nombres?;
    if corte(b.ahora()) != ultima {
        return Err("corte vencido".into());
    }
    for s in &nombres {
        if let Some(h) = cache.get_mut(s) {
            h.en_usdc = reglas[s].en_usdc;
        }
    }
    let series: Vec<_> = nombres.iter().map(|s| cache[s].serie()).collect();
    let pesos = seis.objetivo(&series).ok_or("Seis sin objetivo")?;
    let mapa = mapa::pagina(ultima, &nombres, &seis.notas(&series), &pesos);
    let costes = (nombres.iter().cloned())
        .zip(series.iter().map(Serie::coste))
        .collect();
    let pesos = nombres
        .into_iter()
        .zip(pesos)
        .zip(series)
        .map(|((s, p), serie)| (s, (p, serie.cierre[HORAS - 1])))
        .collect();
    Ok(Objetivo {
        ultima,
        pesos,
        costes,
        mapa,
        ..Default::default()
    })
}

fn periodo(bolsa: bool) -> u64 {
    if bolsa {
        HORA_MS
    } else {
        PERIODO
    }
}

/// Lo que se ha bajado ya de cada contrato, para pedir sólo lo nuevo.
#[derive(Default)]
struct Memoria {
    monedas: Mapa<Historia>,
    bolsa: cerrada::Memoria,
    pagos: gemelos::Pagos,
    /// Dónde quedan las velas de las monedas para la corrida siguiente, si se pide.
    archivo: Option<PathBuf>,
}

/// Lo que lleva cada motor: la cartera, o los contratos de bolsa mientras la bolsa está cerrada. Todo lo demás, la
/// mesa, el diario, los frenos y los cierres, es lo mismo.
#[derive(Clone)]
enum Receta {
    /// Los modelos y, aparte, tantas veces el capital en parejas.
    Seis(Arc<Seis>, f64),
    /// Los contratos de bolsa mientras la bolsa está cerrada.
    Bolsa(cerrada::Ajustes),
}

impl From<Arc<Seis>> for Receta {
    fn from(seis: Arc<Seis>) -> Self {
        Self::Seis(seis, 0.0)
    }
}

impl Receta {
    fn es_bolsa(&self) -> bool {
        matches!(self, Self::Bolsa(..))
    }

    /// Las parejas y los contratos de bolsa se deciden mirando lo que ya hay en la cuenta. Los modelos solos, no.
    fn mira_la_cuenta(&self) -> bool {
        !matches!(self, Self::Seis(_, veces) if *veces <= 0.0)
    }

    /// Cada cuánto se decide dentro de la hora, en milisegundos.
    fn cada(&self) -> u64 {
        match self {
            Self::Seis(..) => MINUTO_MS,
            Self::Bolsa(ajustes) => ajustes.cada,
        }
    }

    /// Cómo empiezan sus líneas. Las de la cartera las lee vigia_cartera.
    fn voz(&self) -> &'static str {
        voz(self.es_bolsa())
    }

    async fn calcular(
        &self,
        b: &impl Bolsa,
        reglas: &Mapa<Reglas>,
        ultima: u64,
        cuenta: &Cuenta,
        memoria: &mut Memoria,
    ) -> Resultado<Objetivo> {
        match self {
            Self::Seis(seis, veces) => {
                memoria.recuerda(b.ahora(), ultima).await;
                let mut o = calcular(b, seis, reglas, ultima, &mut memoria.monedas).await?;
                memoria.guarda(b.ahora());
                if *veces > 0.0 {
                    let pagos = &mut memoria.pagos;
                    let hay = &cuenta.posiciones;
                    o.parejas = gemelos::calcular(b, reglas, ultima, *veces, hay, pagos).await?;
                }
                for p in &o.parejas {
                    for s in [&p.moneda, &p.gemelo] {
                        o.pesos.entry(s.clone()).or_insert((0.0, p.precio));
                    }
                }
                o.guardar_direccion().await;
                Ok(o)
            }
            Self::Bolsa(ajustes) => {
                cerrada::calcular(b, reglas, ultima, ajustes, cuenta, &mut memoria.bolsa).await
            }
        }
    }
}

fn voz(bolsa: bool) -> &'static str {
    if bolsa {
        "BOLSA "
    } else {
        ""
    }
}

/// Pone al día las velas de Binance de estas monedas. Devuelve las que sirven.
async fn de_binance(
    b: &impl Bolsa,
    nombres: Vec<String>,
    reglas: &Mapa<Reglas>,
    libros: &Mapa<Cotizacion>,
    ultima: u64,
    cache: &mut Mapa<Historia>,
) -> Resultado<Vec<String>> {
    let candidatas = nombres.len();
    let mut utiles = Vec::with_capacity(candidatas);
    let mut lejos = 0;
    for s in nombres {
        if corte(b.ahora()) != ultima {
            return Err("corte vencido".into());
        }
        match completar(b, &s, reglas[&s].alta, ultima, cache).await? {
            None => {
                let real = cache[&s].serie().cierre[HORAS - 1];
                let aqui = (libros[&s].compra + libros[&s].venta) * 0.5;
                if libros[&s].creible(real) {
                    utiles.push(s);
                } else {
                    println!("FUERA {s}: en Testnet vale {aqui} y de verdad {real}");
                    lejos += 1;
                }
            }
            Some(motivo) => {
                println!("FUERA {s}: {motivo}");
                cache.remove(&s);
            }
        }
    }
    // Una moneda rara se deja fuera. Si son muchas, lo raro son los datos.
    if (utiles.len() + lejos) * 10 < candidatas * 9 {
        return Err(format!(
            "sólo sirven {} de {candidatas} monedas",
            utiles.len()
        ));
    }
    Ok(utiles)
}

// --- Decisiones puras. Una pérdida observada queda enclavada aunque el saldo rebote. ---

fn espera_bolsa(bolsa: bool, valor: Option<&str>) -> Option<u64> {
    let valor = valor.filter(|_| bolsa);
    let n = valor?.parse::<u64>().ok()?;
    (15..=240).contains(&n).then(|| n * MINUTO_MS)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum Vuelta {
    Cerrando,
    Desde(u64),
    Usada,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Diario {
    // Límite firmado de lo propio, incluida la orden que puede llenarse sin proceso.
    #[serde(default, skip_serializing_if = "Mapa::is_empty")]
    autorizadas: Mapa<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    intervencion: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cambio: Option<Arc<cambios::Hecho>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    relevo: Option<Mapa<f64>>,
    // Hasta el FIN también: quien se cae a mitad de recibir vuelve sabiendo que ya lo aceptó.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    recibido: bool,
    // La prohibición de reabrir sobrevive a una caída hasta el FIN de esta sesión.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    sin_abrir: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Mapa::is_empty")]
    seguros: Mapa<parada::Seguro>,
    dia: Option<u64>,
    inicio: Option<f64>,
    frenada: bool,
    liquidando: bool,
    // La cuenta bajó de lo firmado: no se quita sola.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    agotada: bool,
    /// Lo que se apartó al empezar un [`ensayo`]. Manda sobre la opción y sobre su archivo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    aparte: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vuelta: Option<Vuelta>,
}

/// Lo que queda del capital del día cuando salta el freno: cae un 5 % por cada vez el tamaño y nunca más del 10 %.
/// El peor día de la receta en 53 meses fue −2,7 % a tamaño uno. A tamaño tres, un 5 % fijo habría cerrado todo seis
/// días que sólo eran malos.
fn queda(tamano: f64) -> f64 {
    1.0 - (0.05 * tamano).min(0.10)
}

/// Con cuánto dinero salta el freno del día: lo que queda de la `base` si nadie dice cuánto se aguanta, y nunca por debajo del suelo.
pub fn piso_del_dia(base: f64, freno: Option<f64>, tamano: f64, suelo: Option<f64>) -> f64 {
    (base * freno.map_or_else(|| queda(tamano), |x| 1.0 - x)).max(suelo.unwrap_or(0.0))
}

impl Cuenta {
    fn actualizar_riesgo(
        &mut self,
        s: &str,
        lado: &Value,
        cantidad: &Value,
        entrada: &Value,
        pnl: &Value,
        nominal: &Value,
    ) {
        let Some(lado) = lado.as_str() else { return };
        let clave = (s.to_owned(), lado.to_owned());
        self.riesgo_diario.remove(&clave);
        let Ok(q) = numero(cantidad) else { return };
        if q == 0. {
            return;
        }
        let base = numero(entrada)
            .ok()
            .zip(numero(pnl).ok())
            .filter(|(e, _)| *e > 0.)
            .map(|(e, p)| e + p / q)
            .or_else(|| numero(nominal).ok().map(|n| (n / q).abs()));
        if let Some(p) = base.filter(|p| p.is_finite() && *p > 0.) {
            self.riesgo_diario.insert(clave, (q, p));
        }
    }
}

// Esta rama de join3 no espera ni libros ni señales. Soltar el estado antes de la red.
// Un cierre ya decidido no depende de estimar otra vez el patrimonio.
fn piso_para_contraste(piso: Option<f64>, salida: bool) -> Option<f64> {
    piso.filter(|_| !salida)
}

#[test]
fn salida_no_pide_segunda_foto_por_marcas() {
    assert_eq!(piso_para_contraste(Some(80.), true), None);
    assert_eq!(piso_para_contraste(Some(80.), false), Some(80.));
    assert_eq!(piso_para_contraste(None, false), None);
}

// Sólo se reutiliza el contraste si la evidencia que lo provocó sigue idéntica.
#[derive(PartialEq)]
struct EvidenciaDiaria {
    patrimonio: f64,
    piso: f64,
    posiciones: BTreeMap<(String, String), (f64, f64)>,
    precios: BTreeMap<String, (u64, f64)>,
}

impl EvidenciaDiaria {
    fn nueva(c: &Cuenta, comun: &Comun, piso: f64) -> Self {
        let precios = c
            .riesgo_diario
            .keys()
            .filter_map(|(s, _)| Some((s.clone(), *comun.revision.precios_diarios.get(s)?)))
            .collect();
        Self {
            patrimonio: c.patrimonio,
            piso,
            posiciones: c.riesgo_diario.clone(),
            precios,
        }
    }
}

#[test]
fn cambia_la_evidencia_aunque_se_repita_el_sello() {
    let mut c = Cuenta {
        patrimonio: 100.,
        ..Cuenta::default()
    };
    c.riesgo_diario
        .insert(("A".into(), "LONG".into()), (1., 100.));
    let mut comun = Comun::default();
    comun.revision.precios_diarios.insert("A".into(), (10, 89.));
    let previa = EvidenciaDiaria::nueva(&c, &comun, 80.);
    assert!(previa == EvidenciaDiaria::nueva(&c, &comun, 80.));
    comun.revision.precios_diarios.insert("A".into(), (10, 88.));
    assert!(previa != EvidenciaDiaria::nueva(&c, &comun, 80.));
    comun.revision.precios_diarios.insert("A".into(), (10, 89.));
    c.patrimonio = 99.;
    assert!(previa != EvidenciaDiaria::nueva(&c, &comun, 80.));
}

fn falta_transporte(error: &str) -> bool {
    [CUENTA, BREVE].iter().any(|ruta| {
        error == format!("sin respuesta de {ruta}") || error == format!("{ruta} devolvió HTTP 408")
    })
}

async fn cuenta_con_marcas(
    b: &impl Bolsa,
    estado: &Mutex<Comun>,
    contrastar: bool,
    piso: Option<f64>,
    previa: &mut Option<(Instant, EvidenciaDiaria)>,
) -> (Resultado<Cuenta>, Option<u64>) {
    let mut nueva = None;
    let foto = b.cuenta(contrastar).await;
    let alerta = piso.filter(|_| !contrastar).and_then(|limite| {
        let c = foto.as_ref().ok()?;
        let ahora = b.ahora();
        let comun = oido::abre(estado);
        if !c.riesgo_diario.is_empty() {
            let sello = comun.contraste_diario(c, ahora, limite)?;
            let datos = EvidenciaDiaria::nueva(c, &comun, limite);
            if c.patrimonio >= limite
                && previa.as_ref().is_some_and(|(t, anterior)| {
                    t.elapsed() < Duration::from_secs(5) && anterior == &datos
                })
            {
                return None;
            }
            nueva = Some(datos);
            return Some(sello);
        }
        comun.alerta_diaria(c, ahora, limite).then_some(())?;
        c.posiciones
            .keys()
            .filter_map(|s| {
                comun.marca(s, ahora)?;
                Some(comun.marcas[s].0)
            })
            .max()
    });
    if contrastar || foto.is_err() {
        *previa = None;
    }
    if alerta.is_some() {
        {
            let confirmada = b.cuenta(true).await;
            *previa = nueva
                .filter(|datos| {
                    confirmada.as_ref().is_ok_and(|c| {
                        c.patrimonio >= datos.piso
                            && c.patrimonio == datos.patrimonio
                            && c.riesgo_diario == datos.posiciones
                    })
                })
                .map(|datos| (Instant::now(), datos));
            (confirmada, alerta)
        }
    } else {
        (foto, None)
    }
}

impl Diario {
    fn requiere_paradas(&self) -> bool {
        let queda = self.seguros.values().any(parada::Seguro::queda);
        self.relevo.is_some() || self.recibido || queda
    }

    /// `previo` es la última lectura de un día anterior: con ella empieza el día, aunque la red falle
    /// justo a medianoche o el portátil haya dormido. Lo perdido entretanto cuenta contra el freno.
    fn observar(
        &mut self,
        ahora: u64,
        capital: f64,
        referencia: Option<(u64, f64)>,
        previo: Option<f64>,
        queda: f64,
    ) -> bool {
        let dia = dia_utc(ahora);
        if !capital.is_finite() || self.dia.is_some_and(|d| dia < d) {
            return false;
        }
        if self.dia != Some(dia) {
            self.dia = Some(dia);
            self.inicio = None;
            self.frenada = false;
            self.vuelta = None;
            // Si quedan cierres de ayer se terminan antes de poder reabrir.
        }
        if self.inicio.is_none() {
            self.inicio = referencia
                .filter(|(d, x)| *d == dia && x.is_finite() && *x > 0.0)
                // Una referencia manual baja tampoco debe desarmar el freno sin diario.
                .map(|(_, x)| {
                    x.max(capital)
                        .max(previo.filter(|p| p.is_finite()).unwrap_or(x))
                })
                .or(previo.filter(|x| x.is_finite() && *x > 0.0))
                .or_else(|| (ahora % MS_POR_DIA_UTC < 5_000 && capital > 0.0).then_some(capital));
        }
        if capital <= 0.0 || self.inicio.is_some_and(|x| capital < x * queda) {
            self.frenada = true;
            self.liquidando = true;
        }
        self.inicio.is_some() && !self.frenada && !self.liquidando
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Registro {
    cuenta: String,
    diario: Diario,
    siguiente: u64,
    pendientes: Abiertas,
}

// Ambos motores pasan el control antes de que cualquiera pueda abrir.
async fn recibir<B: Bolsa>(
    motores: &mut [(&B, &mut Registro, &Path)],
    config: &mut Configuracion<'_>,
) -> Resultado<()> {
    if config.hasta == Some(1) {
        return Ok(());
    }
    for (b, r, _) in motores.iter_mut() {
        let Some(d) = &r.diario.relevo else { continue };
        if config.alto.exists() {
            return Ok(());
        }
        // La primera conexión puede tardar. Se insiste como en `llevar`: rendirse deja lo heredado sin nadie.
        let mut intentos = 0;
        let c = loop {
            let lee = async {
                b.reservada().await?;
                b.cuenta(true).await
            };
            match lee.await {
                Ok(c) => break c,
                Err(e) if intentos == 5 => return Err(e),
                Err(e) => eprintln!("RELEVO sin comprobar la cuenta: {e}"),
            }
            intentos += 1;
            tokio::time::sleep(RESPIRO).await;
        };
        let reales = b.saldos(&c)?;
        let mut cerrar = c.dobles;
        if cerrar {
            eprintln!("RELEVO dos lados en la cuenta {reales:?}");
        }
        let nuevas = reales.keys().filter(|s| !d.contains_key(*s));
        for s in d.keys().chain(nuevas) {
            let antes = d.get(s).copied().unwrap_or_default();
            let hay = reales.get(s).copied().unwrap_or_default();
            if antes == hay {
                continue;
            }
            if hay == 0. || antes != 0. && hay.signum() == antes.signum() && hay.abs() < antes.abs()
            {
                println!("RELEVO {s} diario={antes} Binance={hay}, se acepta");
                // Lo cerró su parada. Las monedas no tienen, y ahí la meta nueva decide
                if b.paradas().is_some() {
                    r.diario.sin_abrir.insert(s.clone());
                }
            } else {
                eprintln!("RELEVO {s} diario={antes} Binance={hay}, se cierra todo");
                cerrar = true;
            }
        }
        if cerrar {
            // Si se interrumpe el cierre, el vigilante también debe retomarlo como ALTO.
            if let Err(e) = std::fs::File::create_new(config.alto) {
                eprintln!("RELEVO no se pudo marcar ALTO: {e}");
            }
            config.hasta = Some(1);
            config.relevo = false;
            return Ok(());
        }
    }
    if motores.iter().all(|(_, r, _)| r.diario.relevo.is_none()) {
        return Ok(());
    }
    // Una caída entre escrituras deja siempre alguno por consumir, y la vuelta siguiente las rehace: primero el motor que no
    // llegó a entregar y después los que sí, la bolsa antes por sus prohibiciones.
    for entrega in [false, true] {
        let toca = motores.iter_mut().rev();
        for (_, r, ruta) in toca.filter(|(_, r, _)| r.diario.relevo.is_some() == entrega) {
            r.diario.relevo = None;
            r.diario.recibido |= entrega;
            // Los archivos con que acabó el que entrega no son los de éste, ni los del motor que no llegó a entregar. Su
            // número sí cuenta: su último cambio no se repite
            if let Some(h) = &mut r.diario.cambio {
                *h = Arc::new(cambios::Hecho::solo_numero(h.numero));
            }
            r.guardar(ruta)?;
        }
    }
    Ok(())
}

impl Registro {
    fn reconocer(&mut self, c: &Cuenta, comun: &mut Comun, ronda: Option<&Ronda>) {
        let Some(lista) = &mut comun.empresas else {
            return;
        };
        let d = &mut self.diario;
        let ajena = c.dobles
            || c.posiciones.iter().any(|(s, q)| {
                !d.autorizadas.get(s).is_some_and(|tope| {
                    q.signum() == tope.signum() && q.abs() <= tope.abs() * (1. + 1e-12)
                })
            });
        if ajena && !d.intervencion {
            eprintln!("Posición sin respaldo en el diario, se suspenden las aperturas");
            d.intervencion = true;
        }
        if d.intervencion {
            // La actualización de catálogo sólo cambia las entradas de la lista que aún existen.
            lista.clear();
            return;
        }
        d.autorizadas.retain(|s, tope| {
            let q = c.posiciones.get(s).copied().unwrap_or(0.0);
            // Una foto de antes del último llenado no la baja: la siguiente parecería de otro, y para siempre. El que ya
            // no está en la ronda no espera nada, y la cuenta que llega entre ronda y ronda se ha vuelto a leer.
            if self.pendientes.values().any(|otro| otro == s)
                || ronda.is_some_and(|r| r.nombres.binary_search(s).is_ok() && !r.confirma(s, q))
            {
                return true;
            }
            *tope = q;
            q != 0.0
        });
    }

    fn leer(ruta: &Path, cuenta: String) -> Resultado<Self> {
        let r: Self = match std::fs::read(ruta) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|_| "estado ilegible")?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Self {
                cuenta: cuenta.clone(),
                diario: Diario::default(),
                siguiente: 1,
                pendientes: Abiertas::new(),
            },
            Err(e) => return Err(format!("lectura del estado: {e}")),
        };
        if r.cuenta != cuenta
            || r.siguiente == 0
            || r.diario.inicio.is_some_and(|x| !x.is_finite() || x <= 0.0)
            || r.pendientes
                .iter()
                .any(|(&id, s)| id >= r.siguiente || s.is_empty())
        {
            return Err("estado inválido o de otra cuenta".into());
        }
        Ok(r)
    }

    fn guardar(&self, ruta: &Path) -> Resultado<()> {
        let datos = serde_json::to_vec(self).map_err(|_| "estado no serializable")?;
        write_atomic(ruta, &datos).map_err(|e| format!("persistencia del estado: {e}"))
    }

    fn adoptar(&mut self, abiertas: &Abiertas, ahora: u64) -> Resultado<()> {
        self.siguiente = self
            .siguiente
            .max(ahora.checked_mul(1000).ok_or("hora inválida")?);
        for (&id, s) in abiertas {
            if self.pendientes.get(&id).is_some_and(|otro| otro != s) {
                return Err("identificador propio en dos monedas".into());
            }
            self.siguiente = self.siguiente.max(id.checked_add(1).ok_or("id agotado")?);
            self.pendientes.insert(id, s.clone());
        }
        Ok(())
    }
}

fn propias(datos: &Value) -> Resultado<Abiertas> {
    let mut salida = Abiertas::new();
    for v in filas(datos)? {
        let nombre = v["clientOrderId"]
            .as_str()
            .ok_or("orden sin identificador")?;
        let Some(sufijo) = nombre.strip_prefix(PREFIJO) else {
            continue;
        };
        let id: u64 = sufijo
            .parse()
            .map_err(|_| "identificador propio ilegible")?;
        if sufijo != id.to_string() || salida.insert(id, simbolo(v)?.into()).is_some() {
            return Err("identificador propio ambiguo".into());
        }
    }
    Ok(salida)
}

/// Nunca abre un lado sin haber cerrado el otro. Si aun así aparecen los dos, cuenta el mayor, o el largo
/// si son iguales, para que la cuenta y positionRisk elijan el mismo. Al cerrarlo, la lectura siguiente
/// enseña el que queda.
fn una_por_moneda(abiertas: impl IntoIterator<Item = (String, f64)>) -> Mapa<f64> {
    let mut m = Mapa::new();
    for (s, q) in abiertas {
        let actual = m.entry(s).or_insert(q);
        if q.abs() > actual.abs() || (q.abs() == actual.abs() && q > *actual) {
            *actual = q;
        }
    }
    m
}

// La reserva procede del catálogo apto de Testnet. Sólo la cuenta dedicada usa None.
#[derive(Clone, Default)]
struct ReservaSeis(Option<Arc<BTreeSet<String>>>);

impl ReservaSeis {
    fn contiene(&self, s: &str) -> bool {
        self.0.as_ref().is_none_or(|monedas| monedas.contains(s))
    }

    fn comprobar(&self, s: &str) -> Resultado<()> {
        if !self.contiene(s) {
            return Err(format!(
                "{s} fuera de la reserva de Seis, revisar el reparto y el diario"
            ));
        }
        Ok(())
    }

    fn comprobar_pedido(&self, p: &Pedido) -> Resultado<()> {
        if self.0.is_some() {
            self.comprobar(&p.simbolo)?;
            let mut simbolos = p
                .consulta
                .split('&')
                .filter_map(|x| x.strip_prefix("symbol="));
            if simbolos.next() != Some(codificar(&p.simbolo).as_str()) || simbolos.next().is_some()
            {
                return Err("símbolo de envío distinto o ambiguo".into());
            }
        }
        Ok(())
    }

    fn ordenes(&self, mut datos: Value) -> Resultado<Value> {
        if let Some(monedas) = &self.0 {
            // Un símbolo ausente no demuestra que la orden pertenezca al bot.
            for v in filas(&datos)? {
                simbolo(v)?;
            }
            datos
                .as_array_mut()
                .ok_or("se esperaba una lista")?
                .retain(|v| v["symbol"].as_str().is_some_and(|s| monedas.contains(s)));
        }
        Ok(datos)
    }
}

fn leer_cuenta(texto: &str, reserva: &ReservaSeis, breve: bool) -> Resultado<Cuenta> {
    // Con varias garantías el USDT puede quedar a deber, y lo que se lleva se tiene que poder cerrar: se lee como un cero, que
    // no deja abrir, y la deuda se descuenta.
    if texto.contains(r#""walletBalance":"-"#) {
        let mut foto: Value = serde_json::from_str(texto).map_err(|e| format!("cuenta: {e}"))?;
        let mut activos = foto["assets"].as_array_mut().into_iter().flatten();
        if let Some(fila) = activos.find(|f| f["asset"] == "USDT") {
            let debe = numero(&fila["walletBalance"])?;
            if debe < 0.0 {
                fila["walletBalance"] = "0".into();
                let mut c = leer_cuenta(&foto.to_string(), reserva, breve)?;
                (c.solo_cierre, c.patrimonio) = (true, c.patrimonio + debe);
                return Ok(c);
            }
        }
    }
    let (_, lectura) = parse_account_lectura(texto)?;
    // El cero confirmado prohíbe abrir, pero no invalida las cantidades de salida.
    let solo_cierre = lectura.rechazo_arranque.is_some() || breve && lectura.saldo == 0.0;
    if let Some(e) = lectura.rechazo_arranque {
        if lectura.saldo != 0.0 {
            return Err(e);
        }
        una_vez("USDT en cero con garantía alternativa. Sólo se permiten cierres.".into());
    }
    let patrimonio = lectura.saldo + lectura.upnl_del_activo.ok_or("falta PnL USDT")?;
    if !patrimonio.is_finite() {
        return Err("patrimonio inválido".into());
    }
    let mut abiertas = Vec::new();
    let todas = lectura.posiciones.ok_or("faltan posiciones")?;
    if !breve && todas.is_empty() {
        return Err("cuenta V2 sin filas de posición".into());
    }
    for ((s, lado), fila) in todas {
        if !reserva.contiene(&s) {
            continue;
        }
        match (lado.as_str(), fila.dato) {
            ("LONG", DatoPosicion::Abierta { cantidad, .. }) if cantidad > 0.0 => {
                abiertas.push((s, cantidad));
            }
            ("SHORT", DatoPosicion::Abierta { cantidad, .. }) if cantidad < 0.0 => {
                abiertas.push((s, cantidad));
            }
            ("LONG" | "SHORT", DatoPosicion::Cerrada) => {}
            ("BOTH", _) => return Err("la cuenta ya no lleva dos lados por moneda".into()),
            _ => return Err("posición incompleta".into()),
        }
    }
    let lados = abiertas.len();
    let posiciones = una_por_moneda(abiertas);
    Ok(Cuenta {
        patrimonio,
        solo_cierre,
        dobles: posiciones.len() < lados,
        posiciones,
        ..Default::default()
    })
}

/// `hora_ms` es cuándo se pidió. La que trae Binance es la del último cambio: en una moneda tranquila es
/// vieja aunque el libro siga en pie.
fn leer_libros(datos: &Value, hora_ms: u64) -> Resultado<Mapa<Cotizacion>> {
    let mut libros = Mapa::new();
    for v in filas(datos)? {
        let (Ok(compra), Ok(venta)) = (numero(&v["bidPrice"]), numero(&v["askPrice"])) else {
            continue;
        };
        if compra > 0.0 && venta > compra {
            let c = Cotizacion {
                compra,
                venta,
                hora_ms: hora_ms.saturating_sub(v["edad_local_ms"].as_u64().unwrap_or(0)),
            };
            if libros.insert(simbolo(v)?.into(), c).is_some() {
                return Err("libro duplicado".into());
            }
        }
    }
    Ok(libros)
}

struct Ronda {
    ultima: u64,
    bolsa: bool,
    recoge: bool,
    nombres: Vec<String>,
    filtros: Vec<Reglas>,
    /// Con posición abierta pero ya sin cotizar: las liquida Binance y no paran a las demás.
    retiradas: BTreeSet<String>,
    /// El precio de verdad con el que se decidió. Falta en lo que sólo se cierra.
    reales: Vec<Option<f64>>,
    /// Lo que se querría en cada pata si no hubiera pareja.
    sin_pareja: Mapa<f64>,
    /// En cuántos contratos se tienen órdenes a la vez, si se cuentan.
    contratos: Option<usize>,
    al_segundo: bool,
    mesa: Mesa,
}

// No volver a truncar un decimal que ya está en la rejilla. Por ejemplo, el f64 de
// 0,15 es un poco menor que 150 milésimas. Un segundo floor dejaría una sin cerrar.
fn en_rejilla(x: f64, base: f64, paso: f64) -> bool {
    let n = (x - base) / paso;
    x >= base && n.is_finite() && (n - n.round()).abs() <= 4.0 * f64::EPSILON * (n + 1.0)
}

fn en_lotes(f: Filtro, cantidad: f64) -> f64 {
    if en_rejilla(cantidad, f.min_qty, f.step_size) {
        f.format_qty(cantidad).as_str().parse().unwrap_or(0.0)
    } else {
        f.round_qty(cantidad)
    }
}

impl Ronda {
    fn nueva(
        objetivo: &Objetivo,
        cuenta: &Cuenta,
        reglas: &Mapa<Reglas>,
        primer_id: u64,
        tamano: f64,
    ) -> Resultado<Self> {
        // El diario y su referencia están en USDT de la cuenta completa.
        let capital = objetivo.dinero(cuenta);
        // Al volver la bolsa no se quiere ningún contrato: es para cerrar lo que quede
        let nada = objetivo.pesos.is_empty() && !objetivo.bolsa && !objetivo.recoge;
        if !capital.is_finite() || capital <= 0.0 || nada {
            return Err("no hay capital u objetivo".into());
        }
        // Lo de las parejas va aparte: ni cuenta como posición de los modelos ni lo mueve su banda. Lo que hay ahora en
        // un gemelo, su moneda lo lleva al revés.
        let mut llevadas = Mapa::new();
        // Una pata parada no se puede cerrar: mientras siga ahí, la otra se queda con ella. Y al recoger se quedan las dos, que
        // a la hora se cruzan a la vez: esperando, una sale y la otra se queda sola. El 26 de diciembre les pasó a seis parejas
        // de nueve durante media hora, y costó un 1,2 % de la cuenta
        let parada = |s: &String| !reglas.contains_key(s) && cuenta.posiciones.contains_key(s);
        let mut de_pareja = Mapa::new();
        for (gemelo, &q) in &cuenta.posiciones {
            if let Some(moneda) = contrato::moneda_de(gemelo) {
                if objetivo.recoge || parada(gemelo) || parada(&moneda) {
                    de_pareja.insert(gemelo.clone(), q);
                    de_pareja.insert(moneda.clone(), -q);
                }
                llevadas.insert(gemelo.clone(), q);
                llevadas.insert(moneda, -q);
            }
        }
        let de = |m: &Mapa<f64>, s: &String| m.get(s).copied().unwrap_or(0.0);
        for p in &objetivo.parejas {
            if let Some(q) = p.cantidad(de(&llevadas, &p.gemelo), capital, reglas) {
                de_pareja.insert(p.gemelo.clone(), q);
                de_pareja.insert(p.moneda.clone(), -q);
            }
        }
        let claves: BTreeSet<_> = objetivo
            .pesos
            .iter()
            // Los de bolsa entran y salen dentro de la hora: aquí están todos los que se pueden operar
            .filter_map(|(s, &(p, _))| (p != 0.0 || objetivo.bolsa).then_some(s))
            .chain(cuenta.posiciones.keys())
            .chain(de_pareja.keys())
            .cloned()
            .collect();
        let (nombres, fuera): (Vec<_>, Vec<_>) =
            (claves.into_iter()).partition(|s| reglas.contains_key(s));
        for s in &fuera {
            println!("FUERA {s}: ha dejado de cotizar");
        }
        if nombres.is_empty() {
            return Err("ninguna de esas monedas cotiza".into());
        }
        let mut filtros = Vec::new();
        let mut posiciones = Vec::new();
        let mut actuales = Vec::new();
        let mut metas = Vec::new();
        let mut minimos = Vec::new();
        for s in &nombres {
            let r = reglas[s];
            let cantidad = cuenta.posiciones.get(s).copied().unwrap_or(0.0);
            let suya = cantidad - de(&llevadas, s);
            // Para un contrato que salió de la selección la meta exacta es cero.
            let (peso, actual) = match objetivo.pesos.get(s) {
                Some(&(p, precio)) if p.is_finite() && precio.is_finite() && precio > 0.0 => {
                    (p, suya * precio / capital)
                }
                Some(_) => return Err("precio o peso inválido".into()),
                None => (0.0, 0.0),
            };
            filtros.push(r);
            posiciones.push(cantidad);
            actuales.push(actual);
            metas.push(peso);
            // Un paso entero también puede valer más que el mínimo: en BTC son unos 90 dólares.
            let paso = objetivo
                .pesos
                .get(s)
                .map_or(0.0, |&(_, precio)| r.limite.step_size * precio);
            minimos.push(r.limite.min_notional.max(paso) / (capital * tamano));
        }
        // Los de bolsa ya vienen contados: repartir entre menos lo que no cabe pasaría del tope de cada uno
        let caben = match objetivo.bolsa {
            true => metas,
            false => las_que_caben(&metas, &actuales, &minimos),
        };
        let metas: Vec<_> = caben.into_iter().map(|p| p * tamano).collect();
        let reglas_mesa = filtros
            .iter()
            .map(|r| Regla {
                paso: r.limite.step_size,
                minimo_usdt: r.limite.min_notional,
                escalon: if objetivo.delante {
                    r.limite.tick_size
                } else {
                    0.0
                },
            })
            .collect();
        let reales = (nombres.iter())
            .map(|s| objetivo.pesos.get(s).map(|&(_, precio)| precio))
            .collect();
        let quedan = metas.iter().filter(|p| **p != 0.0).count();
        println!(
            "{}TAMANO {tamano} veces {capital:.2}: {quedan} monedas",
            voz(objetivo.bolsa)
        );
        if !objetivo.parejas.is_empty() {
            let (n, de) = (de_pareja.len() / 2, objetivo.parejas.len());
            println!("PAREJAS {n} de {de}");
        }
        let mut mesa = Mesa::nueva(reglas_mesa, &posiciones, primer_id).ok_or("mesa inválida")?;
        if std::env::var("TG_CARTERA_MUEVE").as_deref() == Ok("1") {
            mesa.habilitar_movimientos();
        }
        if objetivo.bolsa {
            // Cada orden vive un minuto, como se midió. Lo que quede a los 55 de volver la bolsa se cruza
            mesa = mesa.con_calma(MINUTO_MS, 55 * MINUTO_MS);
        } else if objetivo.recoge {
            // Pegada al mejor precio se mueve con cada paso, y ochenta monedas cada cinco segundos llenan el cupo de Binance
            mesa = mesa.con_calma(15_000, HORA_MS);
        }
        let mut sin_pareja = Mapa::new();
        // La que ya no está en el objetivo se cierra entera: su coste no cuenta.
        let costes: Vec<_> = (nombres.iter())
            .map(|s| objetivo.costes.get(s).copied().unwrap_or(1.0))
            .collect();
        for (i, p) in con_banda(&actuales, &metas, &costes)
            .ok_or("banda inválida")?
            .into_iter()
            .enumerate()
        {
            let (s, antes) = (&nombres[i], de(&llevadas, &nombres[i]));
            let con = |pareja: f64| match objetivo.pesos.get(s) {
                Some(&(_, precio)) if p != 0.0 => match p == actuales[i] {
                    true if pareja == antes => posiciones[i],
                    quieta => {
                        let suya = p * capital / precio;
                        let q = pareja + if quieta { posiciones[i] - antes } else { suya };
                        q.signum() * en_lotes(filtros[i].limite, q.abs())
                    }
                },
                _ => pareja,
            };
            let cantidad = con(de(&de_pareja, s));
            if !cantidad.is_finite() {
                return Err("cantidad no finita".into());
            }
            if de_pareja.contains_key(s) && !contrato::las_dos(s).iter().any(parada) {
                sin_pareja.insert(s.clone(), con(0.0));
            }
            mesa.quiero(i, cantidad);
        }
        Ok(Self {
            ultima: objetivo.ultima,
            bolsa: objetivo.bolsa,
            recoge: objetivo.recoge,
            nombres,
            filtros,
            retiradas: fuera.into_iter().collect(),
            reales,
            sin_pareja,
            contratos: objetivo.vivo.as_ref().map(cerrada::Vivo::contratos),
            al_segundo: objetivo.vivo.as_ref().is_some_and(|v| v.cada() == 1_000),
            mesa,
        })
    }

    /// Suelta la pareja de esta pata, si la hay: las dos vuelven a lo que piden los modelos.
    fn suelta(&mut self, pata: &str) {
        for s in contrato::las_dos(pata) {
            if let (Some(q), Ok(i)) = (self.sin_pareja.remove(&s), self.nombres.binary_search(&s)) {
                println!("PAREJA suelta {s}: a la otra pata no la dejan entrar");
                self.mesa.quiero(i, q);
            }
        }
    }

    /// Otros pesos para lo mismo. Si no `abre`, sólo se quita de lo que hay.
    #[cfg(test)]
    fn mueve(&mut self, pesos: &Mapa<(f64, f64)>, dinero: f64, abre: bool) {
        self.mueve_con(pesos, dinero, abre, None);
    }

    fn mueve_con(
        &mut self,
        pesos: &Mapa<(f64, f64)>,
        dinero: f64,
        abre: bool,
        vivo: Option<&cerrada::Vivo>,
    ) {
        let minima = |s| match vivo {
            Some(v) => v.minima(s, dinero / v.ajustes.veces),
            None => cerrada::minima(dinero, None),
        };
        for (i, s) in self.nombres.iter().enumerate() {
            let Some(&(peso, precio)) = pesos.get(s).filter(|(_, precio)| *precio > 0.0) else {
                self.mesa.no_abre(i);
                continue;
            };
            let (f, hay) = (self.filtros[i].limite, self.mesa.posicion(i));
            let q = cerrada::meta(f, hay, peso * dinero, precio, abre, minima(s));
            self.mesa.quiero(i, q);
            self.reales[i] = Some(precio);
        }
    }

    /// Lo que se lleva y no hay que tocar espera en el libro a venderse con esta ganancia. Va después de [`Ronda::mueve`].
    fn espera_ganar(&mut self, gana: &Mapa<f64>) {
        for (i, s) in self.nombres.iter().enumerate() {
            if let Some(aparte) = gana.get(s) {
                self.mesa.gana(i, *aparte);
            }
        }
    }

    /// Lo que sobra de éstos sale ahora, sin esperar en el libro. Va después de [`Ronda::mueve`].
    fn suelta_ya(&mut self, ya: &BTreeSet<String>) {
        for (i, s) in self
            .nombres
            .iter()
            .enumerate()
            .filter(|(_, s)| ya.contains(*s))
        {
            println!(
                "BOLSA SALE YA {s}: de {} a {}",
                self.mesa.posicion(i),
                self.mesa.ya(i)
            );
        }
    }

    /// Lo que no espera en el libro, si no se le ha `dicha` ya a la mesa en esta decisión. Va después de [`Ronda::mueve_con`].
    fn coge_una_vez(&mut self, o: &Objetivo, dicha: &mut Option<u64>) {
        let esta = o.vivo.as_ref().map(|v| v.mirado);
        if *dicha != esta {
            self.coge(&o.coge);
            *dicha = esta;
        }
    }

    fn coge(&mut self, coge: &Mapa<(f64, f64)>) {
        for (i, s) in self.nombres.iter().enumerate() {
            if let Some(&(dolares, mas)) = coge.get(s) {
                self.mesa.coge(i, dolares, mas);
            }
        }
    }

    fn vigente(&self, ahora: u64, reglas: &Mapa<Reglas>) -> bool {
        self.ultima == corte_cada(periodo(self.bolsa), ahora)
            && self
                .nombres
                .iter()
                .zip(&self.filtros)
                .all(|(s, r)| reglas.get(s) == Some(r))
    }

    fn coincide(&self, c: &Cuenta, pendientes: &Abiertas, resueltas: &Abiertas) -> bool {
        c.posiciones
            .keys()
            .all(|s| self.nombres.binary_search(s).is_ok() || self.retiradas.contains(s))
            && self.nombres.iter().all(|s| {
                (pendientes.values().chain(resueltas.values())).any(|p| p == s)
                    || self.confirma(s, c.posiciones.get(s).copied().unwrap_or(0.0))
            })
    }

    /// ¿Lleva la mesa en este contrato lo mismo que dice la cuenta?
    fn confirma(&self, s: &String, q: f64) -> bool {
        self.nombres.binary_search(s).is_ok_and(|i| {
            (self.mesa.posicion(i) - q).abs() < self.filtros[i].limite.step_size * 1e-3
        })
    }

    fn segundo(
        &mut self,
        ahora: u64,
        libros: &Mapa<Cotizacion>,
        distancias: &mut Mapa<Distancia>,
        freno: bool,
        solo: Option<usize>,
    ) -> Vec<Mandato> {
        let mut precios = Vec::with_capacity(self.nombres.len());
        let mut notas = Vec::with_capacity(self.nombres.len());
        for (s, real) in self.nombres.iter().zip(&self.reales) {
            let c = libros
                .get(s)
                .copied()
                .filter(|c| c.hora_ms <= ahora && ahora - c.hora_ms <= COTIZACION_VIEJA_MS)
                // El libro de Testnet puede vaciarse o irse después de decidir: así no se opera.
                .filter(|c| real.is_none_or(|x| c.creible(x)))
                .unwrap_or(Cotizacion {
                    compra: f64::NAN,
                    venta: f64::NAN,
                    hora_ms: 0,
                });
            let medio = (c.compra + c.venta) * 0.5;
            let d = distancias.entry(s.clone()).or_default();
            if solo.is_none() {
                d.observa(ahora, medio);
            }
            // El oscilador se midió con monedas y a las horas de la cartera: en lo demás, siempre pegada. Al recoger, además,
            // deja puesto el lado que pierde mientras el mercado no se dé la vuelta. En once meses de velas de un minuto sale
            // de media igual de caro, y el peor cierre de cada cien cuesta 44 puntos básicos en vez de 12
            let pegada = self.bolsa || self.recoge;
            notas.push(if pegada { f64::NAN } else { d.nota(medio) });
            precios.push(c);
        }
        // Sin libro, `quiere` no pone nada en esa moneda. Si faltan muchos, lo raro es la bolsa.
        let sin_libro = precios.iter().filter(|c| c.compra.is_nan()).count();
        let incompleto = sin_libro * 5 > self.nombres.len();
        self.mesa.tramitar(ahora, freno || incompleto, |i| {
            solo.is_none_or(|j| j == i).then(|| (precios[i], notas[i]))
        })
    }
}

fn clave(m: Mandato) -> (usize, u64) {
    match m {
        Mandato::Poner { moneda, id, .. }
        | Mandato::Mover { moneda, id, .. }
        | Mandato::Coger { moneda, id, .. }
        | Mandato::Cruzar { moneda, id, .. }
        | Mandato::Quitar { moneda, id }
        | Mandato::Preguntar { moneda, id } => (moneda, id),
    }
}

fn lado_api(lado: Lado) -> &'static str {
    match lado {
        Lado::Compra => api::SIDE_BUY,
        Lado::Venta => api::SIDE_SELL,
    }
}

/// Comprar abre un largo o cierra un corto; vender, al revés. Con dos lados por moneda, `reduceOnly` no
/// se puede mandar: es el lado el que impide que un cierre abra nada.
fn pierna(lado: Lado, solo_reduce: bool) -> &'static str {
    match (lado, solo_reduce) {
        (Lado::Compra, false) | (Lado::Venta, true) => "LONG",
        (Lado::Venta, false) | (Lado::Compra, true) => "SHORT",
    }
}

fn cierra(consulta: &str) -> bool {
    let trae = |x: &str| consulta.split('&').any(|p| p == x);
    (trae("side=SELL") && trae("positionSide=LONG"))
        || (trae("side=BUY") && trae("positionSide=SHORT"))
}

fn codificar(s: &str) -> String {
    url::form_urlencoded::byte_serialize(s.as_bytes()).collect()
}

#[derive(Debug)]
struct Pedido {
    metodo: Metodo,
    simbolo: String,
    id: u64,
    envio: u64,
    consulta: String,
    precio: Option<f64>,
    vence: u64,
    esperado: Option<(Lado, f64)>,
    /// Lado y sentido de la GTX para el PUT y las consultas que lo resuelven.
    cambio: Option<(Lado, bool)>,
}

impl Pedido {
    fn abre_a(&self) -> Option<Lado> {
        self.esperado.map(|(lado, _)| lado)
    }

    fn no_abre(&self) -> bool {
        if self.metodo == Metodo::Put {
            return self.cambio.is_some_and(|(_, cierre)| cierre);
        }
        self.metodo != Metodo::Post || cierra(&self.consulta)
    }

    fn puede_salir(&self, decision: u64, ahora: u64, libro: Option<Cotizacion>) -> bool {
        // GET, DELETE y liquidaciones a mercado no consumen una cotización.
        if self.no_abre() && self.precio.is_none() {
            return true;
        }
        let fresco =
            libro.is_some_and(|c| c.hora_ms <= ahora && ahora - c.hora_ms <= COTIZACION_VIEJA_MS);
        fresco
            && ahora >= decision
            && (self.no_abre()
                || ahora <= self.vence
                    && corte(ahora) == corte(decision)
                    && dia_utc(ahora) == dia_utc(decision))
    }

    fn seguimiento(s: &str, id: u64, quitar: bool) -> Self {
        Self {
            metodo: if quitar { Metodo::Delete } else { Metodo::Get },
            simbolo: s.to_owned(),
            id,
            envio: 0,
            esperado: None,
            precio: None,
            vence: u64::MAX,
            cambio: None,
            consulta: format!("symbol={}&origClientOrderId={PREFIJO}{id}", codificar(s)),
        }
    }

    fn de_mesa(s: &str, m: Mandato, filtros: Option<Reglas>) -> Resultado<Self> {
        let (_, id) = clave(m);
        let mueve = matches!(m, Mandato::Mover { .. });
        let (lado, cantidad, precio, solo_reduce) = match m {
            Mandato::Preguntar { .. } => return Ok(Self::seguimiento(s, id, false)),
            Mandato::Quitar { .. } => return Ok(Self::seguimiento(s, id, true)),
            Mandato::Poner {
                lado,
                cantidad,
                precio,
                solo_reduce,
                ..
            }
            | Mandato::Mover {
                lado,
                cantidad,
                precio,
                solo_reduce,
                ..
            } => (lado, cantidad, Some(precio), solo_reduce),
            Mandato::Coger {
                lado,
                cantidad,
                precio,
                ..
            } => (lado, cantidad, Some(precio), false),
            Mandato::Cruzar {
                lado,
                cantidad,
                solo_reduce,
                ..
            } => (lado, cantidad, None, solo_reduce),
        };
        let coge = matches!(m, Mandato::Coger { .. });
        if !cantidad.is_finite() || cantidad <= 0.0 {
            return Err("cantidad inválida".into());
        }
        let (simbolo, direccion) = (codificar(s), lado_api(lado));
        let mut consulta = if mueve {
            format!("symbol={simbolo}&origClientOrderId={PREFIJO}{id}&side={direccion}")
        } else {
            format!("symbol={simbolo}&newClientOrderId={PREFIJO}{id}&side={direccion}&newOrderRespType=RESULT")
        };
        let mut ajustado = None;
        let (q, texto) = if let Some(r) = filtros {
            let f = if precio.is_some() {
                r.limite
            } else {
                r.mercado
            };
            let q = en_lotes(f, cantidad.min(f.max_qty));
            if q < f.min_qty || q > f.max_qty {
                return Err("lote imposible".into());
            }
            if let Some(p) = precio {
                let p = if en_rejilla(p, f.min_price, f.tick_size) {
                    p
                } else {
                    // La que espera, hacia su lado del libro. La que coge lo que hay, hacia el otro
                    f.round_price(p, (lado == Lado::Venta) != coge)
                };
                if !(f.min_price..=f.max_price).contains(&p)
                    || (!solo_reduce && p * q < f.min_notional)
                {
                    return Err("precio o importe fuera del filtro".into());
                }
                if !mueve {
                    let tipo = api::ORDER_TYPE_LIMIT;
                    let plazo = match coge {
                        true => api::TIME_IN_FORCE_IOC,
                        false => api::TIME_IN_FORCE_GTX,
                    };
                    consulta.push_str(&format!("&type={tipo}&timeInForce={plazo}"));
                }
                ajustado = Some(p);
                consulta.push_str(&format!("&price={}", f.format_price(p).as_str()));
            }
            (q, f.format_qty(q).as_str().to_owned())
        } else if solo_reduce && precio.is_none() {
            // El contrato ha desaparecido del catálogo. Sólo intentar el saldo exacto de la cuenta.
            (cantidad, cantidad.to_string())
        } else {
            return Err("falta el filtro de la moneda".into());
        };
        if precio.is_none() {
            consulta.push_str(&format!("&type={}", api::ORDER_TYPE_MARKET));
        }
        consulta.push_str(&format!("&quantity={texto}"));
        if !mueve {
            consulta.push_str(&format!("&positionSide={}", pierna(lado, solo_reduce)));
        }
        Ok(Self {
            metodo: if mueve { Metodo::Put } else { Metodo::Post },
            simbolo: s.into(),
            id,
            envio: 0,
            consulta,
            precio: ajustado,
            vence: u64::MAX,
            esperado: Some((lado, q)),
            cambio: mueve.then_some((lado, solo_reduce)),
        })
    }

    fn cierre(s: &str, posicion: f64, id: u64, filtros: Option<Reglas>) -> Resultado<Self> {
        let lado = if posicion > 0.0 {
            Lado::Venta
        } else {
            Lado::Compra
        };
        Self::de_mesa(
            s,
            Mandato::Cruzar {
                moneda: 0,
                id,
                lado,
                cantidad: posicion.abs(),
                solo_reduce: true,
            },
            filtros,
        )
    }
}

#[derive(Debug, PartialEq)]
enum Respuesta {
    /// Acumulado y (precio, total) del PUT o del GET que lo resuelve.
    EnLibro(f64, (f64, f64)),
    Parte {
        llenado: f64,
        sigue: bool,
    },
    Ausente,
    Corregida,
    SinTurno,
    /// Sólo el rechazo de un alta demuestra que no quedó nada en el libro.
    Rechazada(i64),
}

/// La orden que sólo espera habría cruzado. Es normal: se vuelve a poner en su sitio.
const CRUZARIA: i64 = -5022;
/// Con estos códigos la orden pudo entrar: fallo interno, desconexión, respuesta inesperada, tiempo
/// agotado e identificador repetido.
const DUDOSOS: [i64; 6] = [-1003, -1000, -1001, -1006, -1007, -4116];
/// Lo que descansa una moneda tras un rechazo, para no repetirlo cada cinco segundos. Si le rechazan
/// también la siguiente, el doble, y así hasta media hora: Testnet no admite más XPL y se le pedía cada minuto.
const CASTIGO_MS: u64 = 60_000;
const RETIRADA_MS: u64 = 3 * MS_POR_DIA_UTC;
/// La posición pasaría de lo que Binance deja con el apalancamiento que tiene esa moneda. Con menos
/// apalancamiento deja más, así que se baja un escalón cada vez que lo dice.
const NO_CABE: i64 = -2027;
/// No hay margen: casi siempre, porque lo que se acaba de quitar todavía lo ocupa.
const SIN_MARGEN: i64 = -2019;
/// Demasiadas órdenes sin llenar: en ese contrato, o en todos, no se puede abrir durante un rato. Véase [`cupo`].
const SIN_CUPO: i64 = -4400;
const ESCALONES: [u8; 4] = [10, 5, 3, 2];

// positionRisk V2 y account V2 incluyen también las filas a cero. En hedge manda el menor.
fn apalancamientos(filas: &[Value]) -> Mapa<u8> {
    let mut mapa = Mapa::<u8>::new();
    for fila in filas {
        let Ok(s) = simbolo(fila) else { continue };
        let x = numero(&fila["leverage"])
            .ok()
            .filter(|x| x.fract() == 0.0 && (1.0..=255.0).contains(x))
            .unwrap_or(0.0) as u8;
        let actual = mapa.entry(s.to_owned()).or_insert(x);
        *actual = (*actual).min(x);
    }
    mapa
}

fn siguiente_escalon(actuales: &mut Mapa<u8>, simbolo: &str) -> Option<u8> {
    let actual = actuales.get_mut(simbolo)?;
    let x = ESCALONES.into_iter().find(|&x| x < *actual)?;
    *actual = x; // Reservar el descenso antes de soltar el cerrojo y enviar.
    Some(x)
}

/// La bajada a `x` no llegó: el próximo rechazo la pide otra vez. Si otro ya siguió bajando, manda el suyo.
fn repite_escalon(actuales: &mut Mapa<u8>, simbolo: &str, antes: u8, x: u8) {
    if let Some(v) = actuales.get_mut(simbolo).filter(|v| **v == x) {
        *v = antes;
    }
}

fn interpretar(p: &Pedido, estado: u16, cuerpo: &str) -> Resultado<Respuesta> {
    if !(200..300).contains(&estado) {
        let codigo = serde_json::from_str::<Value>(cuerpo)
            .ok()
            .and_then(|v| v["code"].as_i64());
        // -1121: la moneda ya no existe. Preguntar otra vez por su orden no la va a encontrar.
        if p.metodo == Metodo::Get && estado == 400 && matches!(codigo, Some(-2013 | -1121)) {
            return Ok(Respuesta::Ausente);
        }
        if let (Metodo::Post | Metodo::Put, 400, Some(c)) = (p.metodo, estado, codigo) {
            if !DUDOSOS.contains(&c) {
                return Ok(Respuesta::Rechazada(c));
            }
        }
        return Err(format!("orden HTTP {estado}, código {codigo:?}"));
    }
    let id = format!("{PREFIJO}{}", p.id);
    let a = parse_query_order_response(cuerpo, &p.simbolo, &id)?;
    if let Some((lado, q)) = p.esperado {
        if a.side != lado_api(lado) || a.orig_qty != q {
            return Err("respuesta de otra cantidad o lado".into());
        }
    }
    if let Some((lado, cierre)) = p.cambio {
        if a.side != lado_api(lado)
            || a.lado_posicion != pierna(lado, cierre)
            || a.order_type != api::ORDER_TYPE_LIMIT
            || a.vigencia != api::TIME_IN_FORCE_GTX
        {
            return Err("respuesta de otra orden al mover".into());
        }
        if a.is_active() {
            if !a.price.is_finite() || a.price <= 0.0 {
                return Err("falta el precio de la orden viva".into());
            }
            return Ok(Respuesta::EnLibro(a.executed_qty, (a.price, a.orig_qty)));
        }
    }
    Ok(Respuesta::Parte {
        llenado: a.executed_qty,
        sigue: a.is_active(),
    })
}

// --- Adaptador REST. El mismo presupuesto cubre mercado, cuenta y órdenes. ---

const FINANCIACION: &str = "/fapi/v1/fundingRate";
const LIBROS: &str = "/fapi/v1/ticker/bookTicker";
const INFO: &str = "/fapi/v1/exchangeInfo";
const VOLUMEN: &str = "/fapi/v1/ticker/24hr";
const PRECIOS: &str = "/fapi/v2/ticker/price";
const VELAS: &str = "/fapi/v1/klines";
const PRIMAS: &str = "/fapi/v1/premiumIndexKlines";
const VELAS_DEL_INDICE: &str = "/fapi/v1/indexPriceKlines";
const INDICES: &str = "/fapi/v1/premiumIndex";

/// Lo que gasta del cupo pedir `n` velas de una vez.
fn peso_de_velas(n: usize) -> usize {
    match n {
        1..=99 => 1,
        100..=499 => 2,
        500..=1000 => 5,
        _ => 10,
    }
}

struct Peticion {
    metodo: Metodo,
    ruta: &'static str,
    consulta: String,
    firmada: bool,
    /// Lo público que alimenta la señal, que se pide a la bolsa real.
    real: bool,
    coste: CosteBinance,
    prioridad: CallPriority,
}

impl Peticion {
    fn sesion(metodo: Metodo) -> Self {
        let mut p = Self::publica(Dato::Hora);
        (p.metodo, p.ruta) = (metodo, oido::SESION);
        p
    }
    fn publica(dato: Dato<'_>) -> Self {
        use CallPriority::{Batch, Critica, Lectura};
        let real = !matches!(dato, Dato::Hora | Dato::Catalogo | Dato::Libros);
        let (ruta, consulta, peso, prioridad) = match dato {
            Dato::Hora => ("/fapi/v1/time", String::new(), 1, Critica),
            Dato::Catalogo => (INFO, String::new(), 1, Critica),
            Dato::CatalogoReal => (INFO, String::new(), 1, Batch),
            Dato::Volumen => (VOLUMEN, String::new(), 40, Batch),
            // Mientras se baja la historia, que es lo que llena el cupo, los de cada minuto tienen que pasar
            Dato::Precios => (PRECIOS, String::new(), 2, Critica),
            Dato::Libros => (LIBROS, String::new(), 5, Lectura),
            Dato::LibrosReales => (LIBROS, String::new(), 5, Critica),
            Dato::Indices => (INDICES, String::new(), 10, Critica),
            Dato::Velas {
                simbolo,
                desde,
                n,
                prima,
            } => {
                let ruta = if prima { PRIMAS } else { VELAS };
                let fin = desde + n as u64 * HORA_MS - 1;
                let consulta = format!(
                    "symbol={}&interval=1h&startTime={desde}&endTime={fin}&limit={n}",
                    codificar(simbolo)
                );
                (ruta, consulta, peso_de_velas(n), Batch)
            }
            Dato::Minutos {
                simbolo,
                desde,
                n,
                indice,
            } => {
                let (ruta, cual) = match indice {
                    true => (VELAS_DEL_INDICE, "pair"),
                    false => (VELAS, "symbol"),
                };
                let fin = desde + n as u64 * MINUTO_MS - 1;
                let consulta = format!(
                    "{cual}={}&interval=1m&startTime={desde}&endTime={fin}&limit={n}",
                    codificar(simbolo)
                );
                (ruta, consulta, peso_de_velas(n), Batch)
            }
            Dato::Pagos {
                simbolo,
                desde,
                hasta,
            } => {
                let consulta = format!(
                    "symbol={}&startTime={desde}&endTime={hasta}&limit={PAGOS}",
                    codificar(simbolo)
                );
                // Además del contador específico de financiación se reserva una unidad local.
                (FINANCIACION, consulta, 1, Batch)
            }
        };
        Self {
            metodo: Metodo::Get,
            ruta,
            consulta,
            firmada: false,
            real,
            coste: CosteBinance { peso, ordenes: 0 },
            prioridad,
        }
    }

    /// Sólo lo público que alimenta la señal sale de Testnet. Todo lo firmado, y las reglas, la hora y el
    /// libro con los que se manda, es de Testnet.
    fn origen(&self) -> &'static str {
        if self.real && !self.firmada && self.metodo == Metodo::Get {
            MERCADO
        } else {
            TESTNET
        }
    }

    fn privada(metodo: Metodo, ruta: &'static str, consulta: String) -> Resultado<Self> {
        if metodo != Metodo::Get
            && matches!(
                ruta,
                MODO | "/fapi/v1/marginType" | "/fapi/v1/multiAssetsMargin"
            )
        {
            return Err("la cartera no cambia el modo de la cuenta".into());
        }
        let tarifa = if ruta == BREVE { CUENTA } else { ruta }; // GET v2 y v3 pesan 5.
        let coste = coste_de_firma(metodo, tarifa, ruta == ORDEN).map_err(|e| e.to_string())?;
        let prioridad = if matches!(metodo, Metodo::Post | Metodo::Put) && !cierra(&consulta) {
            CallPriority::Alta
        } else {
            CallPriority::Critica
        };
        Ok(Self {
            metodo,
            ruta,
            consulta,
            firmada: true,
            real: false,
            coste,
            prioridad,
        })
    }
}

struct Gobernador {
    puerta: PresupuestoPuerta,
    /// Los de Binance, que cuentan lo que gasta todo el PC.
    topes: [usize; 3],
    pagos: VentanaUso,
    revision_pendiente: bool,
    pausa_hasta: u64,
    archivo: Option<PathBuf>,
}

#[derive(Default)]
struct Costes {
    turnos: Mapa<Instant>,
    tarifas: Mapa<(Instant, f64)>,
    pagos: Mapa<(u64, f64)>,
    siguiente: Option<Instant>,
}

impl Costes {
    fn elegir(&mut self, empresas: &Mapa<bool>) -> Option<String> {
        let ahora = Instant::now();
        if self.siguiente.is_some_and(|t| ahora < t) {
            return None;
        }
        let s = empresas
            .iter()
            .filter(|(_, vale)| **vale)
            .map(|(s, _)| s)
            .filter(|s| {
                self.tarifas
                    .get(*s)
                    .is_none_or(|(u, _)| u.elapsed().as_secs() >= 3000)
            })
            .min_by_key(|s| self.turnos.get(*s).copied())?
            .clone();
        self.turnos.insert(s.clone(), ahora);
        self.siguiente = Some(ahora + Duration::from_secs(5));
        Some(s)
    }

    // Dos cruces y un pago desfavorable, sin contar rebajas ni cobros futuros.
    fn tasa(&self, s: &str, t: u64) -> Option<f64> {
        let &(hora, cruce) = self.tarifas.get(s)?;
        let &(cuando, pago) = self.pagos.get(s)?;
        (hora.elapsed().as_secs() < 3600 && cuando > t).then_some(2. * cruce + pago.abs())
    }
}

impl Testnet {
    async fn leer_tarifa(&self) {
        use execution_engine::execution_evidence::parse_commission_rates;
        let s = {
            let mut c = oido::abre(&self.estado_api);
            let c = &mut *c;
            let (Some(costes), Some(lista)) = (&mut c.costes, &c.empresas) else {
                return;
            };
            let Some(s) = costes.elegir(lista) else {
                return;
            };
            s
        };
        let Ok(mut p) = Peticion::privada(Metodo::Get, COMISION, format!("symbol={s}")) else {
            return;
        };
        p.prioridad = CallPriority::Alta;
        let valor = self
            .leer(p)
            .await
            .ok()
            .and_then(|v| parse_commission_rates(&v, &s).ok());
        let mut c = oido::abre(&self.estado_api);
        let Some(costes) = &mut c.costes else { return };
        if let Some((_, cruce)) = valor.filter(|(e, x)| *e <= 0. && x.is_finite() && *x >= 0.) {
            costes.tarifas.insert(s, (Instant::now(), cruce));
        } else {
            costes.tarifas.remove(&s);
            eprintln!("Sin tarifa válida para {s}, se suspenden sus aperturas");
        }
    }
}

impl Gobernador {
    fn nuevo() -> Self {
        let limites = LimitesExchange::respaldo_lg12();
        Self {
            puerta: PresupuestoPuerta::nuevo(limites),
            topes: limites.como_arreglo().map(|l| l.limite),
            pagos: VentanaUso::nueva(LimiteVentana {
                limite: 500,
                ventana_ms: 300_000,
                origen: OrigenLimite::RespaldoLg12,
            }),
            revision_pendiente: false,
            pausa_hasta: 0,
            archivo: None,
        }
    }

    fn pared() -> Resultado<u64> {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .map_err(|e| e.to_string())
    }

    /// Si no se entiende o no se puede leer, un minuto: es peor no arrancar que esperar de más.
    fn recuperar_pausa(&mut self, ruta: PathBuf, ahora: u64, utc: u64) {
        let resta = match std::fs::read(&ruta) {
            Ok(s) => Self::resta(&String::from_utf8_lossy(&s), utc).unwrap_or(MINUTO_MS),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
            Err(e) => {
                eprintln!("no se lee la espera de Binance: {e}");
                MINUTO_MS
            }
        };
        self.pausa_hasta = ahora.saturating_add(resta).max(self.pausa_hasta);
        self.revision_pendiente |= resta > 0;
        self.archivo = Some(ruta);
    }

    /// Lo que falta de la espera escrita: cuándo acaba y cuándo se escribió. Si el reloj del PC ha ido hacia atrás, no más de lo que
    /// faltaba entonces. Binance no castiga más de tres días: un número mayor no es una espera, y creérselo dejaría la cartera sin
    /// poder cerrar.
    fn resta(texto: &str, utc: u64) -> Option<u64> {
        let mut n = texto.split_whitespace().map(|x| x.parse::<u64>().ok());
        let (fin, desde) = (n.next()??, n.next().unwrap_or(Some(0))?);
        let resta = fin.saturating_sub(utc.max(desde));
        (resta <= 3 * MS_POR_DIA_UTC).then_some(resta)
    }

    fn guardar_pausa(&self, ahora: u64, utc: u64) -> Resultado<()> {
        if let Some(ruta) = &self.archivo {
            // Si otro dejó escrita una más larga, vale la suya
            let previa = std::fs::read_to_string(ruta).ok();
            let previa = previa.and_then(|s| Self::resta(&s, utc)).unwrap_or(0);
            let resta = self.pausa_hasta.saturating_sub(ahora).max(previa);
            let escrita = format!("{} {utc}", utc.saturating_add(resta));
            write_atomic(ruta, escrita.as_bytes()).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn reservar(&mut self, p: &Peticion, ahora: u64) -> Option<Reserva> {
        if ahora < self.pausa_hasta {
            return None;
        }
        let pago = p.ruta == FINANCIACION;
        if pago && self.pagos.uso_local(ahora) >= self.pagos.limite().limite {
            return None;
        }
        // Lo de este programa se mira aparte. La noche del 26 de diciembre un grabador del mismo PC gastaba 1.150 por minuto y
        // la cartera, contándolo como suyo, estuvo cinco horas leyendo la cuenta cada cien segundos en vez de cada sesenta.
        let suyo = match p.prioridad {
            CallPriority::Critica => PESO,
            _ => PESO * 4 / 5,
        };
        if self.puerta.uso_local(ahora)[0] + p.coste.peso > suyo {
            return None;
        }
        let uso = self.puerta.uso_efectivo(ahora);
        let gasto = execution_engine::binance_gateway::contadores_de(p.coste);
        // Ambos motores comparten el gobernador. Reservar margen para salir.
        let local = self.puerta.uso_local(ahora);
        let limites = LimitesExchange::respaldo_lg12().como_arreglo();
        let margen = if p.prioridad == CallPriority::Alta {
            33
        } else {
            0
        };
        if (1..3).any(|i| gasto[i] > 0 && local[i] + gasto[i] + margen >= limites[i].limite / 2) {
            return None;
        }
        if (0..3).any(|i| uso[i].saturating_add(gasto[i]) > self.topes[i]) {
            return None;
        }
        let r = self.puerta.admitir(p.prioridad, p.coste, ahora).ok()?;
        if pago {
            self.pagos.reservar(1, ahora);
            self.pagos.liberar(1, false, ahora);
        }
        Some(r)
    }

    fn frenar(&mut self, ahora: u64, espera: u64) {
        // Binance no castiga más de tres días: un plazo mayor está mal escrito, y dejaría sin poder cerrar
        let espera = espera.min(3 * MS_POR_DIA_UTC);
        self.pausa_hasta = self.pausa_hasta.max(ahora.saturating_add(espera));
        self.revision_pendiente = true;
    }

    fn exceso(cuerpo: &str, utc: u64, respaldo: u64) -> Option<u64> {
        let v: Value = serde_json::from_str(cuerpo).ok()?;
        if v["code"].as_i64() != Some(-1003) {
            return None;
        }
        let fin = v["msg"]
            .as_str()
            .and_then(|s| s.split_once("banned until "))
            .and_then(|(_, s)| {
                s.split(|c: char| !c.is_ascii_digit())
                    .next()?
                    .parse::<u64>()
                    .ok()
            });
        let queda = fin.unwrap_or(0).saturating_sub(utc);
        Some(respaldo.max(if queda > 3 * MS_POR_DIA_UTC { 0 } else { queda }))
    }

    fn cabeceras(
        &mut self,
        estado: u16,
        h: &reqwest::header::HeaderMap,
        ruta: &str,
        ahora: u64,
    ) -> Desenlace {
        if estado == 503 || classify_rate_limit_or_ban(estado, h).is_some() {
            let espera = h
                .get("Retry-After")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|n| *n > 0)
                .unwrap_or(match estado {
                    418 => 1_800,
                    503 => 1,
                    _ => 60,
                });
            self.frenar(ahora, espera.saturating_mul(1000));
            return Desenlace::LimiteExchange;
        }
        let leer = |clave: &str| h.get(clave)?.to_str().ok()?.parse::<usize>().ok();
        Desenlace::Respuesta(BinanceRateLimits {
            // Binance advierte que esta cabecera del bookTicker es inexacta.
            weight_1m: if ruta == LIBROS {
                None
            } else {
                leer("x-mbx-used-weight-1m")
            },
            orders_10s: leer("x-mbx-order-count-10s"),
            orders_1m: leer("x-mbx-order-count-1m"),
        })
    }
}

/// Cuál de los dos motores habla, si hay dos en la misma cuenta. Cada uno ve y toca sólo lo suyo.
#[derive(Clone, Copy, PartialEq)]
enum Papel {
    Solo,
    Monedas,
    Bolsa,
}

/// Lo que contestará Binance en una prueba: a qué petición, y con qué.
#[cfg(test)]
type Respuestas = std::collections::VecDeque<(Metodo, &'static str, Resultado<String>)>;

struct Testnet {
    /// Lo que no cuenta de la cuenta, si es un [`ensayo`].
    sobra: f64,
    #[cfg(test)]
    local: Option<std::net::SocketAddr>,
    condiciones: Mutex<Option<(Instant, Mapa<f64>)>>,
    paradas: Option<Mutex<Vec<Value>>>,
    papel: Papel,
    #[cfg(test)]
    respuestas: Option<Mutex<Respuestas>>,
    canal: Option<oido::Canal>,
    estado_api: Arc<Mutex<cupo::Estado>>,
    /// Los contratos que no son de criptomonedas, coticen o no. Se fija al arrancar.
    de_bolsa: std::sync::OnceLock<BTreeSet<String>>,
    // La pertenencia se fija al arrancar. Una caída del catálogo no oculta posiciones al cierre.
    reserva_seis: std::sync::OnceLock<ReservaSeis>,
    /// Qué monedas se operan en su contrato en USDC. También se fija al arrancar.
    en_usdc: std::sync::OnceLock<contrato::EnUsdc>,
    /// Usa los dos contratos de cada moneda.
    con_parejas: bool,
    cliente: Arc<reqwest::Client>,
    clave: reqwest::header::HeaderValue,
    secreto: String,
    origen: Instant,
    // Hora del servidor al arrancar el reloj monotónico local.
    origen_utc: std::sync::atomic::AtomicU64,
    /// Uno por bolsa: el límite es de cada dirección y la real la comparte el capturador.
    gobernador: Arc<[Mutex<Gobernador>; 2]>,
    plazas: fuera::Plazas,
    /// Por moneda, el menor apalancamiento observado o ya solicitado.
    apalancamientos: Mutex<Mapa<u8>>,
}

struct EnvioPendiente<'a>(&'a Testnet, &'static str, Option<Reserva>);

impl Drop for EnvioPendiente<'_> {
    fn drop(&mut self) {
        if let Some(r) = self.2.take() {
            if let Ok(mut g) = self.0.presupuesto(self.1) {
                g.puerta
                    .cerrar(r, Desenlace::SinRespuesta, self.0.transcurrido());
            }
        }
    }
}

impl Testnet {
    fn nueva(clave: &str, secreto: &str) -> Resultado<Self> {
        if clave.is_empty() || secreto.is_empty() {
            return Err("faltan credenciales Testnet".into());
        }
        let mut clave = clave
            .parse::<reqwest::header::HeaderValue>()
            .map_err(|_| "clave inválida")?;
        clave.set_sensitive(true);
        let cliente =
            data_pipeline::http_cliente::cliente_compartido().ok_or("no hay cliente HTTP")?;
        Ok(Self {
            sobra: 0.0,
            papel: Papel::Solo,
            #[cfg(test)]
            local: None,
            condiciones: Mutex::default(),
            paradas: None,
            #[cfg(test)]
            respuestas: None,
            canal: None,
            estado_api: Arc::default(),
            de_bolsa: std::sync::OnceLock::new(),
            reserva_seis: std::sync::OnceLock::new(),
            en_usdc: std::sync::OnceLock::new(),
            con_parejas: false,
            plazas: fuera::Plazas::nuevas(Arc::clone(&cliente)),
            cliente,
            clave,
            secreto: secreto.into(),
            origen: Instant::now(),
            origen_utc: std::sync::atomic::AtomicU64::new(0),
            gobernador: Arc::new(std::array::from_fn(|_| Mutex::new(Gobernador::nuevo()))),
            apalancamientos: Mutex::default(),
        })
    }

    /// Se parte en dos: uno para las monedas y otro para los contratos de bolsa. El cupo de peticiones es el mismo.
    fn en_dos(self) -> Resultado<(Self, Self)> {
        let clave = self.clave.to_str().map_err(|_| "clave inválida")?;
        let bolsa = Self {
            sobra: self.sobra,
            papel: Papel::Bolsa,
            paradas: (std::env::var("TG_CARTERA_BOLSA_PARADA").as_deref() == Ok("1"))
                .then(Mutex::default),
            origen: self.origen,
            gobernador: Arc::clone(&self.gobernador),
            estado_api: Arc::clone(&self.estado_api),
            ..Self::nueva(clave, &self.secreto)?
        };
        let monedas = Self {
            papel: Papel::Monedas,
            ..self
        };
        Ok((monedas, bolsa))
    }

    /// Cómo empiezan los identificadores de sus órdenes. Dentro del programa son todos [`PREFIJO`].
    fn prefijo(&self) -> &'static str {
        match self.papel {
            Papel::Bolsa => oido::PREFIJO_BOLSA,
            _ => PREFIJO,
        }
    }

    fn es_suyo(&self, simbolo: &str) -> Resultado<bool> {
        if self.papel == Papel::Solo {
            return Ok(true);
        }
        let de_bolsa = self.de_bolsa.get().ok_or("sin catálogo confirmado")?;
        Ok(de_bolsa.contains(simbolo) == (self.papel == Papel::Bolsa))
    }

    fn transcurrido(&self) -> u64 {
        self.origen.elapsed().as_millis() as u64
    }

    fn reserva(&self) -> Resultado<ReservaSeis> {
        if !reparto::activo() {
            return Ok(ReservaSeis::default());
        }
        self.reserva_seis
            .get()
            .cloned()
            .ok_or_else(|| "sin catálogo de Seis confirmado".into())
    }

    // Seis sin tope necesita para TRAMO la marca de su propia foto, también al salir de la caché.
    fn entregar_cuenta(&self, mut c: Cuenta) -> Cuenta {
        c.patrimonio -= self.sobra;
        if self.papel == Papel::Bolsa
            || c.dobles
            || c.posiciones.is_empty()
            || oido::abre(&self.estado_api).tope.is_some()
        {
            return c;
        }
        let Some(nombres) = self.en_usdc.get() else {
            return c;
        };
        c.marcas.clear();
        for (s, &q) in &c.posiciones {
            let lado = if q > 0. { "LONG" } else { "SHORT" };
            let clave = (nombres.contrato(s), lado.into());
            let Some(&(cantidad, precio)) = c.riesgo_diario.get(&clave) else {
                continue;
            };
            if cantidad == q && precio > 0. && (q * precio).is_finite() {
                c.marcas.insert(s.clone(), precio);
            }
        }
        c
    }

    fn en_usdc(&self) -> Resultado<&contrato::EnUsdc> {
        self.en_usdc
            .get()
            .ok_or_else(|| "sin catálogo confirmado".into())
    }

    fn presupuesto(&self, origen: &str) -> Resultado<std::sync::MutexGuard<'_, Gobernador>> {
        self.gobernador[usize::from(origen == MERCADO)]
            .lock()
            .map_err(|_| "gobernador indisponible".into())
    }

    // Mismo orden de bloqueo en ambos motores. Las cabeceras externas siguen
    // contando sólo en su plaza. La suma local incluye las reservas en vuelo.
    fn reservar_conjunto(&self, p: &Peticion, ahora: u64) -> Resultado<Option<Reserva>> {
        let mut mesa = self.presupuesto(TESTNET)?;
        let mut senal = self.presupuesto(MERCADO)?;
        if p.ruta == ORDEN
            && p.prioridad == CallPriority::Alta
            && (mesa.revision_pendiente || senal.revision_pendiente)
        {
            return Ok(None);
        }
        let peso = mesa.puerta.uso_local(ahora)[0] + senal.puerta.uso_local(ahora)[0];
        let tope = if p.prioridad == CallPriority::Critica {
            PESO
        } else {
            PESO * 4 / 5
        };
        if peso + p.coste.peso > tope && p.coste.peso != 0 {
            return Ok(None);
        }
        let gobernador = if p.origen() == MERCADO {
            &mut senal
        } else {
            &mut mesa
        };
        Ok(gobernador.reservar(p, ahora))
    }

    fn preparar(&self, p: &Peticion) -> Resultado<reqwest::RequestBuilder> {
        #[cfg(test)]
        if let Some(local) = self.local {
            let metodo = reqwest::Method::from_bytes(p.metodo.como_str().as_bytes()).unwrap();
            return Ok(self
                .cliente
                .request(metodo, format!("http://{local}{}?{}", p.ruta, p.consulta)));
        }
        let mut q = p.consulta.clone();
        if p.firmada {
            if !q.is_empty() {
                q.push('&');
            }
            q.push_str(&format!("recvWindow=5000&timestamp={}", self.ahora()));
            let mut firma = [0; 64];
            api::sign_payload_to_buffer(&q, &self.secreto, &mut firma);
            if firma == [b'0'; 64] {
                return Err("firma inválida".into());
            }
            q.push_str("&signature=");
            q.push_str(std::str::from_utf8(&firma).map_err(|_| "firma no ASCII")?);
        }
        let url = url_de_transporte(p.origen(), p.ruta, &q)?;
        let metodo = reqwest::Method::from_bytes(p.metodo.como_str().as_bytes())
            .map_err(|_| "método inválido")?;
        let mut envio = self.cliente.request(metodo, url);
        if p.firmada || p.ruta == oido::SESION {
            envio = envio.header("X-MBX-APIKEY", self.clave.clone());
        }
        if p.prioridad != CallPriority::Batch {
            envio = envio.timeout(Duration::from_secs(3));
        }
        Ok(envio)
    }

    fn hora_envio(&self, p: &Peticion) -> Option<u64> {
        (self.papel == Papel::Bolsa && p.ruta == ORDEN && p.metodo != Metodo::Get)
            .then(|| self.ahora())
    }

    async fn enviar(&self, p: Peticion) -> Resultado<Option<(u16, String)>> {
        #[cfg(test)]
        if let Some(cola) = &self.respuestas {
            let (metodo, ruta, cuerpo) = cola
                .lock()
                .unwrap()
                .pop_front()
                .expect("petición inesperada");
            assert_eq!((metodo, ruta), (p.metodo, p.ruta));
            return cuerpo.map(|texto| Some(pruebas::respuesta_http(texto)));
        }
        let reserva = loop {
            let turno = self.reservar_conjunto(&p, self.transcurrido())?;
            if let Some(r) = turno {
                break r;
            }
            if p.prioridad != CallPriority::Batch {
                return Ok(None);
            }
            // Aún no salió ninguna petición. Sólo la descarga histórica puede esperar aquí.
            tokio::time::sleep(Duration::from_millis(250)).await;
        };
        let envio = match self.preparar(&p) {
            Ok(e) => e,
            Err(e) => {
                self.presupuesto(p.origen())?.puerta.cerrar(
                    reserva,
                    Desenlace::NoSalio,
                    self.transcurrido(),
                );
                return Err(e);
            }
        };
        // También puede vencer preparando la petición. Devolver el turno si no llegó a salir.
        if p.ruta == ORDEN
            && VENCE_LIBRO
                .try_with(|t| Instant::now() > *t)
                .unwrap_or(false)
        {
            self.presupuesto(p.origen())?.puerta.cerrar(
                reserva,
                Desenlace::NoSalio,
                self.transcurrido(),
            );
            return Ok(None);
        }
        let _ = RED.try_with(|r| *r.borrow_mut()[2].get_or_insert_with(Instant::now));
        let enviado = self.hora_envio(&p);
        let mut pendiente = EnvioPendiente(self, p.origen(), Some(reserva));
        let respuesta = envio.send().await;
        let reserva = pendiente.2.take().ok_or("falta reserva de envío")?;
        // Registrar fuera de la salida, sin consultas firmadas ni cabeceras.
        if let Some(t) = enviado {
            println!("BOLSA ENVIO {t} {}", p.metodo.como_str());
        }
        {
            let mut g = self.presupuesto(p.origen())?;
            let t = self.transcurrido();
            let anterior = g.pausa_hasta;
            let fin = match &respuesta {
                Ok(r) => g.cabeceras(r.status().as_u16(), r.headers(), p.ruta, t),
                Err(_) => Desenlace::SinRespuesta,
            };
            g.puerta.cerrar(reserva, fin, t);
            if g.pausa_hasta > anterior {
                // La respuesta que ha llegado vale aunque no se pueda apuntar la espera
                if let Err(e) = Gobernador::pared().and_then(|utc| g.guardar_pausa(t, utc)) {
                    eprintln!("no se apunta la espera de Binance: {e}");
                }
            }
        }
        let r = respuesta.map_err(|_| format!("sin respuesta de {}", p.ruta))?;
        let estado = r.status().as_u16();
        let espera = r
            .headers()
            .get("Retry-After")
            .and_then(|h| h.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|s| *s > 0);
        let cuerpo = r.text().await.map_err(|_| "cuerpo de respuesta perdido")?;
        if cuerpo.contains("-1003") {
            let utc = Gobernador::pared()?;
            let respaldo = if matches!(estado, 418 | 429 | 503) {
                0
            } else {
                espera.unwrap_or(60).saturating_mul(1000)
            };
            if let Some(ms) = Gobernador::exceso(&cuerpo, utc, respaldo) {
                let mut g = self.presupuesto(p.origen())?;
                let t = self.transcurrido();
                // Con cabeceras de veto ya se registró el plazo. El cuerpo puede ampliarlo.
                if ms > 0 {
                    g.frenar(t, ms);
                    g.guardar_pausa(t, utc)?;
                }
                return Err("límite de Binance -1003".into());
            }
        }
        let _ = RED.try_with(|r| *r.borrow_mut()[3].get_or_insert_with(Instant::now));
        Ok(Some((estado, cuerpo)))
    }

    async fn leer(&self, p: Peticion) -> Resultado<String> {
        let ruta = p.ruta;
        let (estado, cuerpo) = self
            .enviar(p)
            .await?
            .ok_or("sin turno o pausa de Binance")?;
        if !(200..300).contains(&estado) {
            return Err(format!("{ruta} devolvió HTTP {estado}"));
        }
        Ok(cuerpo)
    }

    // El modo afecta a toda la cuenta. Sólo se comprueba, también al despedirse.
    async fn dos_lados(&self) -> Resultado<()> {
        let v: Value = serde_json::from_str(&self.privada(MODO).await?)
            .map_err(|_| "modo de posición ilegible")?;
        if v["dualSidePosition"] != true {
            return Err("la cuenta ya debe estar en modo de dos lados".into());
        }
        Ok(())
    }

    /// La cuenta entera, las órdenes que esperan y las condicionales, de todas las monedas.
    async fn fotos(&self) -> Resultado<[Value; 3]> {
        self.datos(Dato::Hora).await?;
        Ok([
            self.filas_de(CUENTA).await?,
            self.filas_de(ABIERTAS).await?,
            self.filas_de(CONDICIONALES).await?,
        ])
    }

    /// Una cuenta que se estrena tiene que estar vacía: lo que haya puesto otro no se adopta, aunque lleve su prefijo.
    fn estreno(cuenta: &Value, ordenes: &Value, condicionales: &Value) -> Resultado<()> {
        if cuenta["canTrade"] != true
            || !filas(ordenes)?.is_empty()
            || !filas(condicionales)?.is_empty()
        {
            return Err("cuenta sin permiso o con órdenes previas".into());
        }
        let posiciones = filas(&cuenta["positions"])?;
        if posiciones.is_empty() {
            return Err("cuenta sin detalle de posiciones".into());
        }
        for fila in posiciones {
            if fila["isolated"] != false || numero(&fila["positionAmt"])? != 0.0 {
                return Err("hay margen aislado, desconocido o una posición previa".into());
            }
        }
        Ok(())
    }

    /// Si no se puede bajar, la moneda se queda como estaba y descansa como con cualquier rechazo.
    async fn bajar_apalancamiento(&self, simbolo: &str) -> Resultado<()> {
        let baja = (self.apalancamientos.lock().ok())
            .and_then(|mut b| Some((*b.get(simbolo)?, siguiente_escalon(&mut b, simbolo)?)));
        let Some((antes, x)) = baja else {
            return Ok(());
        };
        let puesta = self.pone_apalancamiento(simbolo, x).await;
        if puesta.is_err() {
            if let Ok(mut b) = self.apalancamientos.lock() {
                repite_escalon(&mut b, simbolo, antes, x);
            }
        }
        puesta
    }

    async fn pone_apalancamiento(&self, simbolo: &str, x: u8) -> Resultado<()> {
        let contrato = self.en_usdc()?.contrato(simbolo);
        let consulta = format!("symbol={}&leverage={x}", codificar(&contrato));
        self.leer(Peticion::privada(Metodo::Post, APALANCAMIENTO, consulta)?)
            .await?;
        println!("APALANCAMIENTO {simbolo} {x}");
        Ok(())
    }

    /// Una orden ajena dentro de la reserva puede abrir algo cuando ya no mira nadie.
    async fn sin_ajenas(&self) -> Resultado<()> {
        let reserva = self.reserva()?;
        let mut n = 0;
        for ruta in [ABIERTAS, CONDICIONALES] {
            let mut v = self.filas_de(ruta).await?;
            self.en_usdc()?.traducir(&mut v, contrato::de_otro)?;
            let v = reserva.ordenes(v)?;
            n += filas(&v)?.len();
            if ruta == ABIERTAS {
                n -= propias(&v)?.len();
            } else if let Some(m) = &self.paradas {
                let nuestras = filas(&v)?.iter().filter(|v| parada::leer(v).is_some());
                let mut lista = oido::abre(m);
                *lista = nuestras.cloned().collect();
                n -= lista.len();
            }
        }
        match n {
            0 => Ok(()),
            n => Err(format!("hay {n} órdenes de otro en la cuenta")),
        }
    }

    // Una sola consulta de ambas listas sin separarlas entre motores. Va en la tarea de marcas.
    async fn comprobar_ordenes(&self) {
        let inicio = Instant::now();
        {
            let mut c = oido::abre(&self.estado_api);
            let r = &mut c.revision;
            if r.proxima.is_some_and(|t| inicio < t) || r.ajena {
                return;
            }
            r.proxima = Some(inicio + Duration::from_secs(30));
            let RevisionOrdenes {
                propias, en_diario, ..
            } = r;
            propias.retain(|id, (_, t)| {
                en_diario.iter().any(|d| d.contains(id))
                    || inicio.duration_since(*t).as_secs() < 120
            });
            r.nativas.retain(|id, _| r.propias.contains_key(id));
            r.finales.retain(|id, _| r.propias.contains_key(id));
        }
        for (ruta, campo) in [(ABIERTAS, "clientOrderId"), (CONDICIONALES, "clientAlgoId")] {
            let lista = self
                .privada(ruta)
                .await
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok());
            let mut c = oido::abre(&self.estado_api);
            let r = &mut c.revision;
            let Some(filas) = lista.as_ref().and_then(Value::as_array) else {
                r.ultima = None;
                eprintln!("Sin lista de órdenes comprobada, se suspenden las aperturas");
                return;
            };
            for f in filas {
                let Some(id) = f[campo].as_str() else {
                    r.detener();
                    return;
                };
                if ruta == ABIERTAS && !r.misma_orden(id, &f["orderId"]) {
                    r.detener();
                    return;
                }
                let propia = r.propias.get_mut(id);
                let Some((_, visto)) = propia.filter(|(s, _)| {
                    f["symbol"].as_str() == Some(s.as_str())
                        && (ruta == ABIERTAS || parada::leer(f).is_some())
                }) else {
                    r.detener();
                    return;
                };
                // La que sigue puesta sin cambiar no caduca, por muchos minutos que lleve.
                *visto = inicio;
            }
        }
        oido::abre(&self.estado_api).revision.ultima = Some(inicio);
    }

    async fn privada(&self, ruta: &'static str) -> Resultado<String> {
        // La lista sólo puede contradecir acuses anteriores a la petición.
        let previas =
            (ruta == CONDICIONALES).then(|| oido::abre(&self.estado_api).confirmadas_antes());
        let texto = self
            .leer(Peticion::privada(Metodo::Get, ruta, String::new())?)
            .await?;
        if let Some(ids) = previas.filter(|ids| !ids.is_empty()) {
            if let Ok(lista) = serde_json::from_str::<Vec<Value>>(&texto) {
                oido::abre(&self.estado_api).contrastar_previas(&lista, &ids);
            }
        }
        Ok(texto)
    }

    async fn filas_de(&self, ruta: &'static str) -> Resultado<Value> {
        self.separa(ruta, &self.privada(ruta).await?)
    }

    /// Las filas de este motor. De la cuenta, que llega entera, sólo se quitan las posiciones del otro.
    fn separa(&self, ruta: &str, texto: &str) -> Resultado<Value> {
        let texto = texto.replace(self.prefijo(), PREFIJO);
        let mut v: Value = serde_json::from_str(&texto).map_err(|_| format!("{ruta} ilegible"))?;
        if self.papel != Papel::Solo {
            // Antes de separar, también se ve la posición que ambos catálogos descartarían.
            if matches!(ruta, CUENTA | BREVE) {
                let mut comun = oido::abre(&self.estado_api);
                if let Some(lista) = &mut comun.empresas {
                    let fuera = filas(&v["positions"]).map_or(true, |posiciones| {
                        posiciones.iter().any(|f| {
                            numero(&f["positionAmt"]).map_or(true, |q| {
                                q != 0.
                                    && !f["symbol"].as_str().is_some_and(|s| lista.contains_key(s))
                            })
                        })
                    });
                    if fuera && !lista.is_empty() {
                        lista.clear();
                        eprintln!(
                            "Posición fuera de la lista o ilegible, se suspenden las aperturas"
                        );
                    }
                }
            }
            self.es_suyo("")?; // que haya catálogo
            let lista = if matches!(ruta, CUENTA | BREVE) {
                &mut v["positions"]
            } else {
                &mut v
            };
            (lista.as_array_mut().ok_or("se esperaba una lista")?).retain(|f| {
                let s = f["symbol"].as_str();
                s.is_none_or(|s| self.es_suyo(s) == Ok(true))
            });
        }
        Ok(v)
    }
}

impl Bolsa for Testnet {
    fn saldos(&self, c: &Cuenta) -> Resultado<Mapa<f64>> {
        let u = self.en_usdc()?;
        let filas = c.posiciones.iter();
        Ok(filas.map(|(s, &q)| (u.contrato(s), q)).collect())
    }
    fn comun(&self) -> Arc<Mutex<Comun>> {
        self.estado_api.clone()
    }
    fn paradas(&self) -> Option<&Mutex<Vec<Value>>> {
        self.paradas.as_ref()
    }
    async fn auxiliar(&self, s: &str, mut p: Peticion) -> Resultado<Value> {
        self.reserva()?.comprobar(s)?;
        let reloj = p.ruta == "/fapi/v1/countdownCancelAll"
            && oido::abre(&self.estado_api).oscuras.is_some();
        if self.paradas.is_none() && !reloj || !self.es_suyo(s)? {
            return Err("fuera de bolsa".into());
        }
        // La consulta previa a un cero puede retrasarlo hasta otra ventana.
        if p.ruta == "/fapi/v1/countdownCancelAll" {
            let mut c = oido::abre(&self.estado_api);
            if c.oscuras.is_some() && !Comun::anotar_reloj(&mut c.despachos, Instant::now()) {
                return Err("sin peso para el reloj".into());
            }
        }
        let contrato = if reloj {
            let real = self.en_usdc()?.contrato(s);
            p.consulta = p.consulta.replacen(&codificar(s), &codificar(&real), 1);
            Some(real)
        } else {
            None
        };
        let (http, texto) = self.enviar(p).await?.ok_or("sin turno")?;
        let mut v = parada::contestacion(http, &texto)?;
        if let Some(real) = contrato {
            if v["symbol"] == real {
                v["symbol"] = s.into();
            } else if v["symbol"].is_string() {
                return Err("acuse de otro contrato".into());
            }
        }
        Ok(v)
    }
    async fn revisar_cupo(&self, ahora: u64) {
        let consulta = Arc::clone(&oido::abre(&self.estado_api).consulta_cupo);
        let Ok(_turno) = consulta.try_lock() else {
            return;
        };
        if oido::abre(&self.estado_api).toca(ahora) {
            let respuesta = self.privada(ESTADO_API).await;
            oido::abre(&self.estado_api).recibir(respuesta);
        }
        drop(_turno);
        if self.papel == Papel::Bolsa {
            self.leer_tarifa().await;
        }
    }

    async fn revisar_marcas(&self) {
        if self.papel == Papel::Bolsa {
            return;
        }
        let Ok(contratos) = self.en_usdc() else {
            return;
        };
        let mut p = Peticion::publica(Dato::Indices);
        p.real = false;
        let texto = self.leer(p).await.unwrap_or_default();
        let mut v = serde_json::from_str(&texto).unwrap_or_default();
        let marca = |f: &Value| {
            let dato = (f["time"].as_u64()?, numero(&f["markPrice"]).ok()?);
            Some((simbolo(f).ok()?.to_owned(), dato))
        };
        let precios = filas(&v)
            .unwrap_or_default()
            .iter()
            .filter_map(marca)
            .collect();
        {
            let mut comun = oido::abre(&self.estado_api);
            comun.revision.precios_diarios = precios;
            if comun.tope.is_none() {
                return;
            }
        }
        if contratos.traducir(&mut v, |_| Ok(false)).is_ok() {
            if let Some(costes) = &mut oido::abre(&self.estado_api).costes {
                costes.pagos = filas(&v)
                    .unwrap_or_default()
                    .iter()
                    .filter_map(|f| {
                        let cuando = f["nextFundingTime"].as_u64()?;
                        let tasa = numero(&f["lastFundingRate"]).ok()?;
                        Some((simbolo(f).ok()?.to_owned(), (cuando, tasa)))
                    })
                    .collect();
            }
            let marcas = filas(&v)
                .unwrap_or_default()
                .iter()
                .filter_map(marca)
                .collect();
            oido::abre(&self.estado_api).marcas = marcas;
        }
        let dedicada = oido::abre(&self.estado_api).empresas.is_some();
        if dedicada {
            self.comprobar_ordenes().await;
        }
    }

    fn libros_ahora(&self) -> Option<(Value, bool)> {
        let (mut v, falta) = self.canal()?.filas_locales(None, true)?;
        self.en_usdc().ok()?.traducir(&mut v, |_| Ok(false)).ok()?;
        Some((v, falta))
    }

    async fn sube_palancas(&self, faltan: Mapa<u8>) {
        for (s, x) in faltan {
            match self.pone_apalancamiento(&s, x).await {
                Ok(()) => _ = oido::abre(&self.apalancamientos).insert(s, x),
                Err(e) => eprintln!("{s}: se queda con la palanca que tiene: {e}"),
            }
        }
    }

    fn seguir_libros(&self, c: &oido::Canal, ronda: &[String]) {
        let Ok(e) = self.en_usdc() else { return };
        let reales: BTreeSet<_> = ronda.iter().map(|s| e.contrato(s)).collect();
        c.escuchar(&reales.iter().map(String::as_str).collect::<Vec<_>>(), true);
    }
    async fn escuchar(self: Arc<Self>, tx: oido::Emisor) {
        let mut espera = execution_engine::reconexion_ws::EsperaReconexion::usuario();
        loop {
            quantum_arena::freno_binance::esperar(oido::PLAZA).await;
            self.sesion(&tx, &mut espera).await;
            if self.papel == Papel::Bolsa {
                oido::abre(&self.estado_api).acta.corte();
            }
            *oido::abre(&self.canal().unwrap().privada) = Default::default();
            eprintln!("BOLSA canal de cuenta interrumpido, se consulta por red");
            tokio::time::sleep(espera.fallo(None)).await;
        }
    }
    fn canal(&self) -> Option<&oido::Canal> {
        self.canal.as_ref()
    }

    fn ahora(&self) -> u64 {
        self.origen_utc
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_add(self.transcurrido())
    }

    async fn apunta_comisiones(&self) {
        let dedicada = oido::abre(&self.estado_api).empresas.is_some();
        if dedicada {
            if self.papel == Papel::Bolsa {
                oido::abre(&self.estado_api)
                    .costes
                    .get_or_insert_with(Costes::default);
                self.leer_tarifa().await;
            }
            return;
        }
        let simbolo = match self.papel {
            Papel::Bolsa => "TSLAUSDT",
            _ => "BTCUSDT",
        };
        match Peticion::privada(Metodo::Get, COMISION, format!("symbol={simbolo}")) {
            Ok(p) => match self.leer(p).await {
                Ok(v) => println!("COMISION {}", v.trim()),
                Err(e) => eprintln!("COMISION {simbolo}: {e}"),
            },
            Err(e) => eprintln!("COMISION {simbolo}: {e}"),
        }
    }

    async fn fuera(
        &self,
        plaza: usize,
        simbolo: &str,
        desde: u64,
        hasta: u64,
    ) -> Resultado<fuera::Velas> {
        self.plazas.velas(plaza, simbolo, desde, hasta).await
    }

    async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
        let canal = self.canal().filter(|_| matches!(dato, Dato::Libros));
        let locales = canal.and_then(|c| {
            if self.papel == Papel::Bolsa {
                c.filas_locales(None, true)
                    .and_then(|(v, falta)| (!falta).then_some(v))
            } else {
                c.libros(None)
            }
        });
        if let Some(mut v) = locales {
            self.en_usdc()?.traducir(&mut v, |_| Ok(false))?;
            return Ok(v);
        }
        let pedido = Instant::now();
        let inicio = self.transcurrido();
        let texto = self.leer(Peticion::publica(dato)).await?;
        let mut v: Value =
            serde_json::from_str(&texto).map_err(|_| "datos de mercado ilegibles")?;
        if matches!(dato, Dato::Hora) {
            let servidor = v["serverTime"]
                .as_u64()
                .filter(|t| *t >= 1_600_000_000_000)
                .ok_or("hora de Binance inválida")?;
            let fin = self.transcurrido();
            if fin - inicio > 1_500 {
                return Err("hora de Binance demasiado incierta".into());
            }
            let origen = servidor.checked_sub(fin).ok_or("hora fuera de rango")?;
            self.origen_utc
                .store(origen, std::sync::atomic::Ordering::Relaxed);
        } else if matches!(dato, Dato::Catalogo) {
            let limites = LimitesExchange::desde_exchange_info(&texto)?.limites;
            let mut g = self.presupuesto(TESTNET)?;
            for (tope, l) in g.topes.iter_mut().zip(limites.como_arreglo()) {
                *tope = (*tope).min(l.limite);
            }
            drop(g);
            if self.en_usdc.get().is_none() {
                let nombres = contrato::EnUsdc::del_catalogo(&v, self.con_parejas)?;
                let _ = self.en_usdc.set(nombres);
            }
            if self.de_bolsa.get().is_none() {
                let _ = self.de_bolsa.set(cerrada::contratos(&v)?);
            }
            self.en_usdc()?.catalogo(&mut v)?;
        } else if matches!(dato, Dato::Libros) {
            if let Some(c) = canal {
                c.actualiza_respuesta(&mut v, pedido);
            }
            self.en_usdc()?.traducir(&mut v, |_| Ok(false))?;
        }
        Ok(v)
    }

    async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
        let info = self.datos(Dato::Catalogo).await?;
        let con_tope = oido::abre(&self.estado_api).tope.is_some();
        let mut reglas = if self.papel == Papel::Bolsa {
            oido::abre(&self.estado_api).confirmar_empresas(&info)?;
            contratos_de(&info, |_| true, cerrada::es_suyo, con_tope)?
        } else {
            contratos_de(&info, reparto::de_cartera, es_moneda, con_tope)?
        };
        // Uno que se estrene en marcha espera al reinicio: ninguno de los dos sabría de quién es
        reglas.retain(|s, _| self.es_suyo(s) == Ok(true));
        if reparto::activo() {
            let reserva = self
                .reserva_seis
                .get_or_init(|| ReservaSeis(Some(Arc::new(reglas.keys().cloned().collect()))));
            // El catálogo fresco limita altas. El contrato que deja de cotizar sigue visible
            // para la salida y las consultas. Las nuevas incorporaciones esperan al reinicio.
            reglas.retain(|s, _| reserva.contiene(s));
            if reglas.is_empty() {
                return Err("sin contratos disponibles dentro del reparto".into());
            }
        }
        Ok(reglas)
    }

    async fn tramos(&self) -> Resultado<Tablas> {
        // Se comparte únicamente la lectura en vuelo. Cada motor separa y traduce sus filas.
        let lectura = {
            let mut estado = oido::abre(&self.estado_api);
            estado.lectura_tramos.upgrade().unwrap_or_else(|| {
                let nueva = Arc::new(tokio::sync::OnceCell::new());
                estado.lectura_tramos = Arc::downgrade(&nueva);
                nueva
            })
        };
        let texto = lectura.get_or_init(|| self.privada(TRAMOS)).await;
        let mut v = self.separa(TRAMOS, texto.as_ref().map_err(String::clone)?)?;
        self.en_usdc()?.traducir(&mut v, |_| Ok(false))?;
        mantenimiento::leer(&v.to_string())
    }

    async fn cuenta(&self, contrastar: bool) -> Resultado<Cuenta> {
        let canal = self.canal().filter(|c| !c.solo_senal);
        let privada = || canal.map(|c| oido::abre(&c.privada));
        // Una lectura empezada antes de que acabe la espera no la levanta
        let revisiones = [TESTNET, MERCADO].map(|origen| {
            let g = oido::abre(&self.gobernador[usize::from(origen == MERCADO)]);
            (g.revision_pendiente && self.transcurrido() >= g.pausa_hasta).then_some(g.pausa_hasta)
        });
        let contrastar = contrastar || revisiones.iter().any(Option::is_some);
        if let Some(c) = privada().and_then(|mut p| p.cuenta(contrastar, self.ahora())) {
            return Ok(self.entregar_cuenta(c));
        }
        let (reserva, en_usdc) = (self.reserva()?, self.en_usdc()?);
        let condiciones = oido::abre(&self.condiciones)
            .clone()
            .filter(|(t, ..)| !contrastar && t.elapsed().as_secs() < 600);
        let ruta = if condiciones.is_some() { BREVE } else { CUENTA };
        let texto = self.privada(ruta).await?;
        let entera: Value = serde_json::from_str(&texto).map_err(|_| "cuenta ilegible")?;
        let mut riesgo = Cuenta::default();
        for f in filas(&entera["positions"])? {
            let s = simbolo(f)?;
            if s.ends_with("USDT") || (!en_usdc.solo_usdt() && s.ends_with("USDC")) {
                riesgo.actualizar_riesgo(
                    s,
                    &f["positionSide"],
                    &f["positionAmt"],
                    &f["entryPrice"],
                    &f["unrealizedProfit"],
                    &f["notional"],
                );
            }
        }
        drop(entera);
        let mut foto = self.separa(ruta, &texto)?;
        en_usdc.traducir(&mut foto["positions"], |_| Ok(false))?;
        let mut cuenta = leer_cuenta(&foto.to_string(), &reserva, ruta == BREVE)?;
        cuenta.riesgo_diario = riesgo.riesgo_diario;
        cuenta.flotante = foto["assets"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|f| f["asset"] == "USDT" || (!en_usdc.solo_usdt() && f["asset"] == "USDC"))
            .map(|f| numero(&f["unrealizedProfit"]).unwrap_or(f64::NAN))
            .sum();
        cuenta.patrimonio += en_usdc.dinero(&foto)?;
        let mut nuevos = if contrastar {
            let mut foto = self.filas_de(POSICIONES).await?;
            en_usdc.traducir(&mut foto, |_| Ok(false))?;
            let riesgo = parse_active_positions(&foto.to_string())?;
            let reales = una_por_moneda(
                riesgo
                    .into_iter()
                    .filter(|p| reserva.contiene(&p.symbol))
                    .map(|p| (p.symbol, if p.is_long { p.qty } else { -p.qty })),
            );
            if reales != cuenta.posiciones {
                return Err("cuenta y positionRisk discrepan".into());
            }
            apalancamientos(filas(&foto)?)
        } else if let Some((_, techos)) = condiciones {
            cuenta.techos = techos;
            Mapa::new()
        } else {
            apalancamientos(filas(&foto["positions"])?)
        };
        if self.papel == Papel::Bolsa {
            cuenta.margenes(&foto, ruta == BREVE)?;
        }
        let mut anteriores = oido::abre(&self.apalancamientos);
        if ruta == CUENTA {
            for (s, x) in &mut nuevos {
                if let Some(&previo) = anteriores.get(s).filter(|&&p| p > 0) {
                    *x = (*x).min(previo);
                }
            }
            *anteriores = nuevos;
            *oido::abre(&self.condiciones) = Some((Instant::now(), cuenta.techos.clone()));
        }
        cuenta.palancas = anteriores.clone();
        if let Some(mut p) = privada() {
            p.comparar(&cuenta, &texto, en_usdc.solo_usdt())?;
        }
        for (i, vencimiento) in revisiones.into_iter().enumerate() {
            if let Some(fin) = vencimiento {
                let mut g = oido::abre(&self.gobernador[i]);
                if g.pausa_hasta == fin {
                    g.revision_pendiente = false;
                }
            }
        }
        drop(anteriores);
        Ok(self.entregar_cuenta(cuenta))
    }

    async fn abiertas(&self) -> Resultado<Abiertas> {
        let mut datos = self.filas_de(ABIERTAS).await?;
        self.en_usdc()?.traducir(&mut datos, |_| Ok(false))?;
        propias(&self.reserva()?.ordenes(datos)?)
    }

    async fn reservada(&self) -> Resultado<()> {
        self.datos(Dato::Hora).await?;
        if self.en_usdc.get().is_none() {
            self.contratos().await?;
        }
        // Aquí, y no en cada lectura: en marcha, algo en el contrato que no se usa no puede impedir cerrar lo suyo.
        self.en_usdc()?.comprobar(self.filas_de(CUENTA).await?)?;
        self.sin_ajenas().await?;
        self.dos_lados().await
    }

    async fn orden(&self, pedido: &Pedido) -> Resultado<Respuesta> {
        self.reserva()?.comprobar_pedido(pedido)?;
        if !self.es_suyo(&pedido.simbolo)? {
            return Err("orden de un contrato que lleva el otro motor".into());
        }
        let en_usdc = self.en_usdc()?;
        let contrato = || en_usdc.contrato(&pedido.simbolo);
        if !pedido.no_abre() && oido::abre(&self.estado_api).bloqueada(&contrato(), self.ahora()) {
            return Ok(Respuesta::SinTurno);
        }
        let consulta = (en_usdc.enviar(pedido)).replace(PREFIJO, self.prefijo());
        let mut peticion = Peticion::privada(pedido.metodo, ORDEN, consulta)?;
        if pedido.metodo == Metodo::Put && pedido.no_abre() {
            peticion.prioridad = CallPriority::Critica;
        }
        let Some((estado, cuerpo)) = self.enviar(peticion).await? else {
            return Ok(Respuesta::SinTurno);
        };
        let cuerpo = cuerpo.replace(self.prefijo(), PREFIJO);
        let cuerpo = en_usdc.recibir(cuerpo)?;
        let r = interpretar(pedido, estado, &cuerpo);
        if matches!(r, Ok(Respuesta::EnLibro(..) | Respuesta::Parte { .. })) {
            // Puede acabar aquí antes de su primer aviso: su número se aprende antes de olvidarla.
            let id = format!("{}{}", self.prefijo(), pedido.id);
            oido::abre(&self.estado_api).confirmar_orden(&id, &cuerpo);
        }
        let s = &pedido.simbolo;
        if r == Ok(Respuesta::Rechazada(-1021)) {
            let primera = oido::abre(&self.estado_api).desfasadas.insert(s.clone());
            if primera && self.datos(Dato::Hora).await.is_ok() {
                return Ok(Respuesta::Corregida);
            }
        } else if pedido.esperado.is_some() {
            oido::abre(&self.estado_api).desfasadas.remove(s);
        }
        if pedido.metodo == Metodo::Post && r == Ok(Respuesta::Rechazada(NO_CABE)) {
            if let Err(e) = self.bajar_apalancamiento(&pedido.simbolo).await {
                eprintln!("{}: apalancamiento sin bajar: {e}", pedido.simbolo);
            }
        }
        r
    }

    fn parejas(&self) -> Vec<(String, String, bool)> {
        let Some(e) = self.en_usdc.get() else {
            return Vec::new();
        };
        e.parejas().map(|(m, g, x)| (m, g.into(), x)).collect()
    }

    async fn tratos(&self, simbolo: &str, desde: u64, hasta: u64) -> Resultado<Value> {
        let consulta = format!(
            "symbol={}&startTime={desde}&endTime={hasta}&limit=1000",
            codificar(&self.en_usdc()?.contrato(simbolo))
        );
        let mut p = Peticion::privada(Metodo::Get, TRATOS, consulta)?;
        // Sólo es para la cuenta de después: espera a que haya sitio y no se lo quita a ninguna orden
        p.prioridad = CallPriority::Batch;
        serde_json::from_str(&self.leer(p).await?).map_err(|_| "userTrades ilegible".into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Paso {
    Esperar,
    Preguntar,
    Contrastar,
}

struct Seguimiento {
    // Sólo un POST propio que abre en libro puede retirarse por señal.
    entrada: Option<Lado>,
    esperado: Option<(Lado, f64)>,
    propuesto: Option<(Lado, f64)>,
    marca: (u64, u64),
    nativo: u64,
    llenado: f64,
    desde: u64,
    turno: u64,
    envio: u64,
    paso: Paso,
    cambio: Option<(Lado, bool)>,
    quitar: bool,
    en_vuelo: bool,
    emergencia: bool,
    /// Consultas seguidas sin respuesta.
    calladas: u32,
}

impl Seguimiento {
    fn nuevo(turno: u64, emergencia: bool, esperado: Option<(Lado, f64)>) -> Self {
        Self {
            entrada: None,
            esperado,
            propuesto: None,
            marca: (0, 0),
            nativo: 0,
            llenado: 0.0,
            desde: 0,
            turno,
            envio: 0,
            paso: Paso::Esperar,
            cambio: None,
            quitar: false,
            en_vuelo: true,
            emergencia,
            calladas: 0,
        }
    }

    /// Si no contestan se pregunta cada vez menos: al segundo, a los dos, a los cuatro y después cada cinco. Si el reloj
    /// ha vuelto atrás al ponerlo en hora, no se espera a que alcance lo que ya marcaba.
    fn toca(&self, ahora: u64) -> bool {
        let espera = (500 << self.calladas.min(4)).min(5_000);
        self.calladas == 0 || ahora < self.turno || ahora >= self.turno + espera
    }
}

use cupo::Estado as Comun;
#[derive(Default)]
struct RevisionOrdenes {
    precios_diarios: Mapa<(u64, f64)>,
    bajas: Mapa<u64>,
    calendario: Option<Value>,
    propias: Mapa<(String, Instant)>,
    nativas: Mapa<u64>,
    finales: Mapa<(String, f64, f64)>,
    /// Las que siguen en el diario de cada motor. Ésas no caducan aunque Binance pase minutos sin contestar.
    en_diario: [BTreeSet<String>; 2],
    proxima: Option<Instant>,
    ultima: Option<Instant>,
    ajena: bool,
}

impl RevisionOrdenes {
    fn misma_orden(&mut self, id: &str, nativa: &Value) -> bool {
        let Some(n) = nativa.as_u64().filter(|n| *n > 0) else {
            return false;
        };
        if let Some(anterior) = self.nativas.get(id) {
            return *anterior == n;
        }
        if !self.en_diario.iter().any(|d| d.contains(id)) {
            return false;
        }
        self.nativas.insert(id.into(), n);
        true
    }

    fn coincide(&mut self, orden: &Value) -> Option<()> {
        let id = orden["c"].as_str()?;
        if self.propias.get(id)?.0 != orden["s"].as_str()? || !self.misma_orden(id, &orden["i"]) {
            return None;
        }
        let estado = orden["X"].as_str()?;
        let q = numero(&orden["q"]).ok()?;
        let z = numero(&orden["z"]).ok()?;
        if let Some((fin, cantidad, lleno)) = self.finales.get(id) {
            // Con el mismo número, un aviso de cuando seguía viva sólo puede llegar tarde.
            let tarde = matches!(estado, "NEW" | "PARTIALLY_FILLED") && z <= *lleno;
            return (tarde || fin == estado && *cantidad == q && *lleno == z).then_some(());
        }
        // Un PUT legítimo puede cambiar la cantidad antes del final.
        if matches!(
            estado,
            "FILLED" | "CANCELED" | "EXPIRED" | "EXPIRED_IN_MATCH" | "REJECTED"
        ) {
            self.finales.insert(id.into(), (estado.into(), q, z));
        }
        Some(())
    }

    fn detener(&mut self) {
        if !self.ajena {
            eprintln!("Orden fuera de los diarios, se suspenden las aperturas");
        }
        self.ajena = true;
    }

    fn bloquea(&self) -> bool {
        self.ajena
            || self.proxima.is_some() && self.ultima.is_none_or(|t| t.elapsed().as_secs() >= 60)
    }

    fn recordar(&mut self, registro: &Registro, indice: usize) {
        let prefijo = [PREFIJO, oido::PREFIJO_BOLSA][indice];
        let t = Instant::now();
        // La que acaba de salir del diario empieza ahora a caducar: aún puede venir en una lista pedida antes.
        for id in std::mem::take(&mut self.en_diario[indice]) {
            if let Some((_, visto)) = self.propias.get_mut(&id) {
                *visto = t;
            }
        }
        let ordenes = (registro.pendientes.iter()).map(|(id, s)| (format!("{prefijo}{id}"), s));
        let paradas = (registro.diario.seguros.iter())
            .flat_map(|(s, seguro)| seguro.vivas.keys().map(move |id| (id.clone(), s)));
        for (id, s) in ordenes.chain(paradas) {
            self.en_diario[indice].insert(id.clone());
            self.propias.insert(id, (s.clone(), t));
        }
    }
}

fn unidad_empresa(f: &Value) -> Value {
    let lote = f["filters"]
        .as_array()
        .and_then(|a| a.iter().find(|x| x["filterType"] == "LOT_SIZE"));
    serde_json::json!([
        f["baseAsset"],
        f["contractSize"],
        f["quantityPrecision"],
        lote.map(|x| &x["stepSize"])
    ])
}

impl Comun {
    fn confirmar_orden(&mut self, id: &str, cuerpo: &str) {
        let r = &mut self.revision;
        if self.empresas.is_none() || !r.propias.contains_key(id) {
            return;
        }
        let v = serde_json::from_str::<Value>(cuerpo).unwrap_or_default();
        if let Some(n) = v["orderId"].as_u64().filter(|n| *n > 0) {
            if *r.nativas.entry(id.into()).or_insert(n) != n {
                r.detener();
            }
        }
    }

    fn observar_orden(&mut self, orden: &Value) {
        if self.empresas.is_none() {
            return;
        }
        if self.revision.coincide(orden).is_none() {
            self.revision.detener();
        }
    }

    fn confirmar_empresas(&mut self, info: &Value) -> Resultado<()> {
        if let Some(lista) = &mut self.empresas {
            lista.values_mut().for_each(|v| *v = false);
            for f in filas(&info["symbols"])? {
                if let Some(vale) = lista.get_mut(simbolo(f)?) {
                    let s = simbolo(f)?.to_owned();
                    let unidad = unidad_empresa(f);
                    let mut baja = f["deliveryDate"].as_u64().unwrap_or(0);
                    if let Some(a) = &self.revision.calendario {
                        for campo in ["division_ms", "suspension_ms", "baja_ms"] {
                            if let Some(fecha) = a[s.as_str()].get(campo) {
                                baja = baja.min(fecha.as_u64().unwrap_or(0));
                            }
                        }
                    }
                    self.revision.bajas.insert(s.clone(), baja);
                    *vale = self
                        .revision
                        .calendario
                        .as_ref()
                        .is_some_and(|a| a[s.as_str()]["unidad"] == unidad)
                        && baja > 0
                        && cerrada::es_suyo(f)
                        && f["underlyingType"] == "EQUITY"
                        && f["status"] == "TRADING"
                        && f["marginAsset"] == "USDT";
                }
            }
        }
        Ok(())
    }

    fn retirar_empresa(&self, s: &str, t: u64) -> bool {
        self.empresas
            .as_ref()
            .is_some_and(|lista| lista.contains_key(s))
            && (!self.permitida(s)
                || self
                    .revision
                    .bajas
                    .get(s)
                    .is_some_and(|b| *b < t.saturating_add(RETIRADA_MS)))
    }

    fn plaza_vigente(&self, s: &str, t: u64) -> bool {
        self.revision
            .calendario
            .as_ref()
            .is_none_or(|a| comprobacion::validar_plaza(&a[s], t).is_ok())
    }

    fn permitida(&self, s: &str) -> bool {
        self.empresas
            .as_ref()
            .is_none_or(|lista| lista.get(s) == Some(&true))
    }

    fn marca(&self, s: &str, t: u64) -> Option<f64> {
        let &(hora, p) = self.marcas.get(s)?;
        (t.checked_sub(hora)? <= MINUTO_MS && p.is_finite() && p > 0.0).then_some(p)
    }

    // Sólo adelanta la consulta. La orden de cierre exige patrimonio confirmado.
    fn contraste_diario(&self, c: &Cuenta, ahora: u64, piso: f64) -> Option<u64> {
        let mut estimado = c.patrimonio;
        let mut caidas = 0;
        let mut sello = 0;
        for ((s, _), &(q, base)) in &c.riesgo_diario {
            let Some(&(t, p)) = self.revision.precios_diarios.get(s) else {
                continue;
            };
            if !(p.is_finite()
                && p > 0.
                && ahora.checked_sub(t).is_some_and(|edad| edad <= MINUTO_MS))
            {
                continue;
            }
            let cambio = q * (p - base);
            estimado += cambio;
            if cambio < -1e-8 {
                caidas += 1;
                sello = sello.max(t);
            }
        }
        (caidas >= 2 && estimado < piso).then_some(sello)
    }

    fn alerta_diaria(&self, c: &Cuenta, ahora: u64, piso: f64) -> bool {
        let mut estimado = c.patrimonio;
        let mut caidas = 0;
        for (s, q) in &c.posiciones {
            if let (Some(p), Some(base)) = (self.marca(s, ahora), c.marcas.get(s)) {
                let cambio = q * (p - base);
                estimado += cambio;
                if cambio < -1e-8 {
                    caidas += 1;
                }
            }
        }
        caidas >= 2 && estimado < piso
    }

    fn capital(&self) -> Option<f64> {
        let c = self.fotos.iter().map(|f| f.patrimonio).reduce(f64::min)?;
        (c.is_finite() && c > 0.0).then_some(c)
    }

    // Al modificar, el total sustituye al anterior. La posición inicial sigue contando.
    fn libre_para(&self, s: &str, t: u64) -> Option<f64> {
        if self.oscuras.is_some()
            && (!self.retirando.is_empty()
                || self
                    .coberturas
                    .values()
                    .any(|v| v.keys().any(|id| self.caducadas.contains(id))))
        {
            // La lista o el canal contradicen al diario. Ni siquiera recortar otra alta hasta conciliar.
            return None;
        }
        (!self.revision.bloquea()).then_some(())?;
        let mut libre = self.capital()? * self.tope?;
        for (k, q) in self.fotos.iter().flat_map(|c| &c.posiciones) {
            if !self.reservas.contains_key(k) {
                libre -= q.abs() * self.marca(k, t)?;
            }
        }
        for (k, &(antes, total)) in &self.reservas {
            libre -= (antes + if k == s { 0.0 } else { total }) * self.marca(k, t)?;
        }
        if let Some(costes) = &self.costes {
            let factor = |k: &str| Some(self.tope? * costes.tasa(k, t)?);
            for (k, q) in self.fotos.iter().flat_map(|c| &c.posiciones) {
                if !self.reservas.contains_key(k) {
                    libre -= q.abs() * self.marca(k, t)? * factor(k)?;
                }
            }
            for (k, &(base, total)) in &self.reservas {
                let q = base + if k == s { 0. } else { total };
                libre -= q * self.marca(k, t)? * factor(k)?;
            }
            libre /= 1. + factor(s)?;
        }
        if self.oscuras.is_some() {
            libre = libre.min(self.libre_oscuras(s, t)?);
        }
        Some(libre)
    }

    // En la cuenta de empresas sólo Bolsa puede abrir. El margen ajeno ya incluye al otro motor.
    fn cabe_el_margen(&self, t: u64) -> Option<()> {
        if self.empresas.is_none() {
            return Some(());
        }
        let c = self.fotos.get(1)?;
        let mut margen = c.clone();
        let maximo = 0.8 * self.capital()? - c.ajeno;
        for (s, q) in &c.posiciones {
            margen.reservar(s, q.abs() * self.marca(s, t)?);
        }
        for (s, &(base, total)) in &self.reservas {
            let n = (base + total) * self.marca(s, t)?;
            (n <= c.cabe(s, maximo)).then_some(())?;
            margen.reservar(s, n);
        }
        (margen.iniciales.values().sum::<f64>() <= maximo).then_some(())
    }

    fn respalda(&self, p: &Pedido, t: u64) -> bool {
        if self.tope.is_none() || p.no_abre() {
            return true;
        }
        // El otro motor pudo ver el suelo entre dos lecturas de éste
        if self.agotada {
            return false;
        }
        let s = &p.simbolo;
        if self.sentidos.contains_key(s) && self.cabe_el_lado(s, t).is_none() {
            return false;
        }
        // Tras guardar el diario puede haber vencido la última sesión conocida.
        if self.aperturas.as_ref().is_some_and(|a| a.agotado(s, t)) {
            return false;
        }
        let (Some((_, q)), Some(m), Some(&(_, total))) =
            (p.esperado, self.marca(s, t), self.reservas.get(s))
        else {
            return false;
        };
        // Si cambió la marca hay que volver a calcular las bandas y el mínimo.
        self.permitida(s)
            && !self.retirar_empresa(s, t)
            && self.plaza_vigente(s, t)
            && p.vence == self.marcas[s].0 + MINUTO_MS
            && self.cabe_el_margen(t).is_some()
            && q <= total
            && self.libre_para(s, t).is_some_and(|libre| q * m <= libre)
    }

    fn admite(
        &mut self,
        p: &mut Pedido,
        t: u64,
        r: Option<&mut Ronda>,
        i: usize,
        compra: f64,
    ) -> Option<()> {
        let (s, cierre) = (&p.simbolo, p.no_abre());
        if !cierre && (!self.plaza_vigente(s, t) || !self.permitida(s)) {
            return None;
        }
        if !cierre && self.empresas.is_some() && (!r.as_ref()?.bolsa || self.retirar_empresa(s, t))
        {
            return None;
        }
        if self.tope.is_none() && self.fotos.is_empty() || cierre && p.precio.is_none() {
            return self.cupo.reservar(s, cierre);
        }
        // Sin precio de marca no se abre. Lo que cierra sale igual.
        let marca = self.marca(s, t);
        if cierre && (self.tope.is_some() || marca.is_none()) {
            return self.cupo.reservar(s, cierre);
        }
        let (r, (lado, q), m) = (r?, p.esperado?, marca?);
        let (regla, precio) = (r.filtros[i], p.precio.unwrap_or(m));
        p.vence = self.marcas[s].0 + MINUTO_MS;
        if self.tope.is_some() {
            if r.bolsa && regla.entrega < t.saturating_add(RETIRADA_MS) {
                return None;
            }
            let (baja, sube) = regla.banda;
            (baja <= 1. && sube >= 1.).then_some(())?;
        }
        regla.en_banda(lado, precio, m).then_some(())?;
        let f = p.precio.map_or(regla.mercado, |_| regla.limite);
        if self.tope.is_none() {
            (cierre || q * precio >= f.min_notional).then_some(())?;
            return self.cupo.reservar(s, cierre);
        };
        (p.metodo == Metodo::Put || !self.reservas.contains_key(s)).then_some(())?;
        #[cfg(test)]
        if self.medir_simulacion && self.libre_para(s, t).is_none() {
            let sin_cobertura = self.oscuras.is_some()
                && (!self.retirando.is_empty()
                    || self
                        .coberturas
                        .values()
                        .any(|v| v.keys().any(|id| self.caducadas.contains(id)))
                    || self.libre_oscuras(s, t).is_none());
            self.vetos_simulados[if sin_cobertura { 2 } else { 5 }] += 1;
        }
        let libre = self.libre_para(s, t)?;
        let inicial = (r.mesa.posicion(i).abs(), 0.0);
        let (base, anterior) = self.reservas.get(s).copied().unwrap_or(inicial);
        let cabe = en_lotes(f, q.min(libre.max(0.0) / m));
        #[cfg(test)]
        if self.medir_simulacion
            && cabe < q
            && !(cabe >= f.min_qty
                && cabe * m <= libre
                && cabe * precio >= f.min_notional
                && (p.precio.is_some() || cabe * compra >= f.min_notional * 1.02))
        {
            let oscuras = self.libre_oscuras(s, t).is_some_and(|x| x == libre);
            self.vetos_simulados[if oscuras { 2 } else { 1 }] += 1;
        }
        (cabe >= f.min_qty && cabe * m <= libre && cabe * precio >= f.min_notional).then_some(())?;
        // El recorte también tiene que pasar el margen del libro, además del mínimo a la marca.
        (p.precio.is_some() || cabe * compra >= f.min_notional * 1.02).then_some(())?;
        self.cupo.reservar(s, false)?;
        self.reservas.insert(s.clone(), (base, cabe.max(anterior)));
        if r.bolsa {
            self.sentidos
                .insert(s.clone(), if lado == Lado::Compra { 1. } else { -1. });
        } else {
            self.sentidos.remove(s);
        }
        if cabe < q {
            let campo = |x| format!("quantity={}", f.format_qty(x).as_str());
            p.consulta = p.consulta.replace(&campo(q), &campo(cabe));
            if self.oscuras.is_some() && !p.consulta.split('&').any(|x| x == campo(cabe)) {
                self.reservas.remove(s);
                if anterior > 0. {
                    self.reservas.insert(s.clone(), (base, anterior));
                }
                return None;
            }
            p.esperado = Some((lado, cabe));
            r.mesa.ajustar_alta(i, cabe);
        }
        Some(())
    }

    // Inclina se mira por sentido de la orden. Lado se mira por sentido del riesgo.
    fn cabe_el_lado(&self, s: &str, t: u64) -> Option<()> {
        let Some(l) = &self.lados else {
            return Some(());
        };
        let c = self.fotos.get(1)?;
        let capital = self.capital()? * l.parte;
        let beta = |k: &str| {
            l.beta
                .get(k)
                .copied()
                .filter(|x| x.is_finite())
                .unwrap_or(1.)
        };
        let lado = |k: &str, dir: f64| (beta(k) < 0.) != (dir < 0.);
        let sentido = self.sentidos[s];
        let vigilar = lado(s, sentido);
        let (mut usado, mut neto, mut suma) = (0., [0.; 2], [0.; 2]);
        for (k, q) in &c.posiciones {
            let n = q * self.marca(k, t)?;
            neto[0] += n;
            neto[1] += n * beta(k);
            if lado(k, *q) == vigilar {
                usado += n.abs() * beta(k).abs().max(0.2);
            }
        }
        for (k, &(base, total)) in &self.reservas {
            let Some(&dir) = self.sentidos.get(k) else {
                continue;
            };
            let hay = c.posiciones.get(k).copied().unwrap_or_default();
            (hay * dir >= 0.).then_some(())?;
            let falta = (base + total - hay.abs()).max(0.) * self.marca(k, t)?;
            // En dinero se juntan las del mismo sentido, y en lo que se mueven con todos, las del mismo lado.
            if sentido == dir {
                suma[0] += dir * falta;
            }
            if lado(k, dir) == vigilar {
                usado += falta * beta(k).abs().max(0.2);
                suma[1] += dir * falta * beta(k);
            }
        }
        (usado <= capital * l.maximo + 1e-9).then_some(())?;
        for (antes, extra) in neto.into_iter().zip(suma) {
            ((antes + extra).abs() <= antes.abs().max(capital * l.inclina) + 1e-9).then_some(())?;
        }
        Some(())
    }

    fn salto(&mut self, t: u64) -> Option<String> {
        (self.hora < t / HORA_MS).then_some(())?;
        let capital = self.capital()?;
        let (mut bruto, mut margen, mut peores) = (0.0, Some(0.0), Vec::<f64>::new());
        for c in &self.fotos {
            for (s, q) in &c.posiciones {
                let n = q.abs() * self.marca(s, t)?;
                bruto += n;
                margen = margen.and_then(|x| Some(x + mantenimiento::margen(c.tramos.get(s)?, n)?));
                peores.extend(self.saltos.get(s).map(|x| n * x));
            }
        }
        peores.sort_by(|a, b| b.total_cmp(a));
        let perdida = |x: f64| format!("{x:.2} USD ({:.2}%)", 100.0 * x / capital);
        let distancia = margen.map_or("sin tramos".into(), |m| perdida(capital - m));
        self.hora = t / HORA_MS;
        let (diez, tres) = (perdida(bruto * 0.1), perdida(peores.iter().take(3).sum()));
        let n = peores.len();
        let tres = if n == 0 { "sin modelo" } else { tres.as_str() };
        let linea = format!("SALTO {t} 10%={diez} tres={tres} modelos={n} liquidación={distancia}");
        Some(linea)
    }
}

// Al guardar una tanda puede seguir viva una entrada de la decisión anterior.
struct LimiteLados {
    beta: Mapa<f64>,
    maximo: f64,
    inclina: f64,
    parte: f64,
}

impl LimiteLados {
    fn de(v: &cerrada::Vivo, c: &Cuenta) -> Option<Self> {
        let (maximo, juntos) = v.limite_lados()?;
        // En cierres la inclinación neta ya se decide en la foto.
        let inclina = if v.abierta() {
            v.manda.inclina * v.manda.veces(v.ajustes.veces)
        } else {
            f64::INFINITY
        };
        Some(Self {
            maximo,
            inclina,
            parte: v.dinero(c) / c.patrimonio,
            beta: v.nombres.iter().cloned().zip(juntos).collect(),
        })
    }
}

#[derive(Default)]
struct CambiosNota {
    minuto: u64,
    usados: u8,
    vetada: bool,
}

impl CambiosNota {
    fn contar(&mut self, ahora: u64) {
        if ahora / MINUTO_MS > self.minuto {
            self.minuto = ahora / MINUTO_MS;
            self.usados = 0;
        }
        self.usados = self.usados.saturating_add(1);
    }
}

struct Motor {
    // Primera y última respuesta seguidas durante la entrega.
    inicio_relevo: Option<Instant>,
    entrega: Option<(u64, u64)>,
    /// Desde cuándo no se puede decidir mientras se entrega.
    sin_decidir: Option<u64>,
    espera: Option<u64>,
    protege: bool,
    auxiliares: JoinSet<parada::Acuse>,
    registro: Registro,
    por_nota: Option<Mapa<CambiosNota>>,
    seguimiento: BTreeMap<u64, Seguimiento>,
    ronda: Option<Ronda>,
    /// De qué decisión es lo último que se le dijo a la mesa que no esperase. Una ronda que se hace otra vez no lo repite.
    dicha: Option<u64>,
    renovando: bool,
    distancias: Mapa<Distancia>,
    contrastar_cuenta: bool,
    // Hora de servidor de la última marca de la tanda que provocó el contraste.
    marca_freno: Option<u64>,
    /// Las últimas lecturas seguidas de la cuenta con cero dólares.
    ceros: u32,
    /// Día y patrimonio de la última lectura de la cuenta.
    ultima_lectura: Option<(u64, f64)>,
    /// Rechazadas desde el último segundo, con lo que descansan la primera vez y si era para cerrar; desde y hasta cuándo
    /// descansa cada una, y cuántas van seguidas.
    rechazadas: Mapa<(u64, bool)>,
    castigo: Mapa<(u64, u64)>,
    seguidas: Mapa<u32>,
    /// Cierres seguidos que Binance no deja porque dice que ya no hay nada que cerrar.
    choques: Mapa<u32>,
    tamano: f64,
    freno: Option<f64>,
    suelo: Option<f64>,
    /// La lectura anterior ya estaba por debajo.
    bajo: bool,
    /// Las órdenes puestas, para no llegar a las que Binance no deja.
    comun: Arc<Mutex<Comun>>,
    indice: usize,
    /// Las que acabaron mientras se leían la cuenta o las órdenes puestas: lo leído puede ser de antes.
    resueltas: Abiertas,
}

impl Motor {
    // La decisión y el último control de envío deben mirar las mismas sesiones.
    fn cambiar_ajustes(&self, actuales: &mut cerrada::Ajustes, nuevos: &cerrada::Ajustes) {
        let mut comun = oido::abre(&self.comun);
        actuales.clone_from(nuevos);
        comun.aperturas = actuales.aperturas.clone();
    }

    fn nuevo(registro: Registro, ahora: u64) -> Self {
        let seguimiento = registro
            .pendientes
            .keys()
            .map(|&id| {
                (
                    id,
                    Seguimiento {
                        paso: Paso::Preguntar,
                        quitar: true,
                        en_vuelo: false,
                        ..Seguimiento::nuevo(ahora, false, None)
                    },
                )
            })
            .collect();
        Self {
            inicio_relevo: None,
            entrega: None,
            sin_decidir: None,
            espera: None,
            registro,
            por_nota: None,
            seguimiento,
            ronda: None,
            dicha: None,
            renovando: false,
            distancias: Mapa::new(),
            contrastar_cuenta: true,
            marca_freno: None,
            ceros: 0,
            ultima_lectura: None,
            rechazadas: Mapa::new(),
            castigo: Mapa::new(),
            seguidas: Mapa::new(),
            choques: Mapa::new(),
            tamano: 1.0,
            freno: None,
            suelo: None,
            bajo: false,
            comun: Arc::default(),
            indice: 0,
            protege: false,
            auxiliares: JoinSet::new(),
            resueltas: Abiertas::new(),
        }
    }

    fn por_contrastar(&self) -> BTreeSet<u64> {
        self.seguimiento
            .iter()
            .filter_map(|(&id, v)| (v.paso == Paso::Contrastar).then_some(id))
            .collect()
    }

    fn revisar_abiertas(&self) -> bool {
        self.seguimiento
            .values()
            .any(|v| v.paso == Paso::Contrastar)
    }

    fn confirmar(&mut self, abiertas: &Abiertas, ahora: u64) -> Resultado<()> {
        self.confirmar_lista(abiertas, ahora, &self.por_contrastar())
    }

    fn confirmar_lista(
        &mut self,
        abiertas: &Abiertas,
        ahora: u64,
        previas: &BTreeSet<u64>,
    ) -> Resultado<()> {
        let mut abiertas = abiertas.clone();
        abiertas.retain(|id, _| !self.resueltas.contains_key(id));
        {
            let mut comun = oido::abre(&self.comun);
            if comun.empresas.is_some() {
                abiertas.retain(|id, s| {
                    let propia = self.registro.pendientes.get(id) == Some(&*s);
                    if !propia {
                        comun.revision.detener();
                    }
                    propia
                });
            }
        }
        let abiertas = &abiertas;
        if abiertas.keys().any(|id| !self.seguimiento.contains_key(id)) {
            // Una orden de importe desconocido no deja saldo que se pueda prestar.
            let mut comun = oido::abre(&self.comun);
            if comun.tope.is_some() {
                comun.fotos[self.indice].patrimonio = 0.;
            }
            drop(comun);
            self.retirar();
        }
        self.registro.adoptar(abiertas, ahora)?;
        for &id in abiertas.keys() {
            let v = self.seguimiento.entry(id).or_insert_with(|| Seguimiento {
                en_vuelo: false,
                quitar: true,
                ..Seguimiento::nuevo(ahora, false, None)
            });
            if v.paso == Paso::Contrastar && previas.contains(&id) {
                v.paso = Paso::Preguntar;
            }
        }
        // Una ausencia sólo cuenta si el GET dudoso terminó antes de pedir esta lista.
        for &id in previas {
            if !self
                .seguimiento
                .get(&id)
                .is_some_and(|v| v.paso == Paso::Contrastar)
            {
                continue;
            }
            if let Some(r) = &mut self.ronda {
                let s = &self.registro.pendientes[&id];
                if let Ok(i) = r.nombres.binary_search(s) {
                    // La espera ya se cumplió en tiempo monotónico antes de consultar abiertas.
                    r.mesa.parte(i, id, 0., false);
                }
            }
            self.olvidar(id);
            // GET -2013 y ausencia en openOrders no descartan un llenado.
            // Antes de otra orden en esta moneda hay que volver a leer la posición.
            self.contrastar_cuenta = true;
        }
        Ok(())
    }

    fn olvidar(&mut self, id: u64) {
        let v = self.seguimiento.remove(&id);
        if let Some(s) = self.registro.pendientes.remove(&id) {
            let mut c = oido::abre(&self.comun);
            let parada = self.protege
                && self
                    .registro
                    .diario
                    .seguros
                    .get(&s)
                    .is_some_and(|a| !a.vivas.is_empty());
            if !parada && !self.registro.pendientes.values().any(|otra| *otra == s) {
                c.cupo.retirar(self.indice, &s);
            }
            // Al cancelar, el resto que no se llenó deja de justificar una posición mayor.
            if let (Some(&(base, _)), Some(a), Some(t)) = (
                c.reservas.get(&s),
                v.as_ref()
                    .filter(|a| a.esperado.is_some() && a.paso != Paso::Contrastar),
                self.registro.diario.autorizadas.get_mut(&s),
            ) {
                *t = t.signum() * (base + a.llenado);
            }
            let adoptada = v.as_ref().is_some_and(|v| v.esperado.is_none());
            let falta = v.is_some_and(|v| v.llenado > 0.0 || v.paso == Paso::Contrastar);
            // Otra orden adoptada del mismo contrato no es dueña de la reserva.
            let reservada = !adoptada && c.reservas.remove(&s).is_some();
            if c.tope.is_some() && (adoptada || reservada && falta) {
                c.fotos[self.indice].patrimonio = 0.0;
                self.contrastar_cuenta = true;
            }
            self.resueltas.insert(id, s);
        }
    }

    fn respuesta(&mut self, p: &Pedido, respuesta: Resultado<Respuesta>, transcurrido: u64) {
        if self.registro.pendientes.get(&p.id) != Some(&p.simbolo) {
            return;
        }
        let Some(v) = self.seguimiento.get_mut(&p.id) else {
            return;
        };
        // Tras preguntar_todo aún puede contestar un envío anterior del mismo id.
        if p.envio != v.envio || (v.cambio.is_some() || p.cambio.is_some()) && !v.en_vuelo {
            return;
        }
        v.en_vuelo = false;
        if matches!(p.metodo, Metodo::Post | Metodo::Put) {
            v.desde = transcurrido;
        } else if matches!(respuesta, Err(_) | Ok(Respuesta::SinTurno)) {
            v.calladas += 1;
        } else {
            v.calladas = 0;
        }
        // Todo PUT que salió cuenta, aun si Binance lo rechaza.
        let corregida = respuesta == Ok(Respuesta::Corregida);
        if matches!(p.metodo, Metodo::Post | Metodo::Put) && respuesta == Ok(Respuesta::SinTurno)
            || p.metodo == Metodo::Post && matches!(respuesta, Ok(Respuesta::Rechazada(_)))
            || corregida && p.metodo == Metodo::Post
        {
            oido::abre(&self.comun).cupo.no_cuenta(&p.simbolo, v.turno);
        }
        if p.metodo == Metodo::Put
            && matches!(
                respuesta,
                Ok(Respuesta::Corregida | Respuesta::SinTurno | Respuesta::Rechazada(_))
            )
        {
            // Sólo se rechazó el cambio. Sigue comprometido el total anterior, incluidos sus parciales.
            let mut comun = oido::abre(&self.comun);
            if let (Some((_, total)), Some(reserva)) =
                (v.esperado, comun.reservas.get_mut(&p.simbolo))
            {
                reserva.1 = total;
                if let Some(a) = self.registro.diario.autorizadas.get_mut(&p.simbolo) {
                    *a = a.signum() * (reserva.0 + total);
                }
                v.propuesto = None;
            }
        }
        if corregida
            || p.no_abre()
                && matches!(p.metodo, Metodo::Post | Metodo::Put)
                && respuesta == Ok(Respuesta::SinTurno)
        {
            (v.cambio, v.propuesto) = (None, None);
            if let Some(r) = &mut self.ronda {
                if let Ok(i) = r.nombres.binary_search(&p.simbolo) {
                    r.mesa.no_salio(i, p.id);
                }
            }
            if p.metodo == Metodo::Post {
                self.olvidar(p.id);
            }
            return;
        }
        // Un cierre en conflicto exige reconciliar las órdenes y el saldo, no esperar un minuto.
        // Si tres veces seguidas no sirve, sigue abajo: desde ahí se vuelve a pedir una vez por minuto, y no doce.
        if p.metodo == Metodo::Post
            && p.no_abre()
            && matches!(respuesta, Ok(Respuesta::Rechazada(-2022)))
        {
            let van = self.choques.entry(p.simbolo.clone()).or_default();
            if *van < SE_SUELTA {
                *van += 1;
                v.paso = Paso::Contrastar;
                self.contrastar_cuenta = true;
                self.retirar();
                return;
            }
        }
        let respuesta = match respuesta {
            Ok(Respuesta::EnLibro(llenado, orden)) => {
                if llenado < v.llenado {
                    v.paso = Paso::Preguntar;
                    return;
                }
                // El GET puede adelantarse al PUT. Se cree el parcial, pero la ampliación
                // sigue reservada. Nunca hace falta esperar a que se resuelva para retirar.
                let ampliacion_en_viaje = p.metodo == Metodo::Get
                    && v.propuesto.is_some_and(|(_, q)| q > orden.1)
                    && transcurrido.saturating_sub(v.desde) < NO_LLEGA_MS
                    && oido::abre(&self.comun).reservas.contains_key(&p.simbolo);
                if !ampliacion_en_viaje {
                    if let Some(r) = &mut self.ronda {
                        if let Ok(i) = r.nombres.binary_search(&p.simbolo) {
                            r.mesa.resultado_movimiento(i, p.id, Some(orden));
                        }
                    }
                    if let Some(r) = oido::abre(&self.comun).reservas.get_mut(&p.simbolo) {
                        r.1 = orden.1;
                        if let Some(a) = self.registro.diario.autorizadas.get_mut(&p.simbolo) {
                            *a = a.signum() * (r.0 + orden.1);
                        }
                    }
                    v.esperado = v.cambio.take().map(|(lado, _)| (lado, orden.1));
                    v.propuesto = None;
                }
                Ok(Respuesta::Parte {
                    llenado,
                    sigue: true,
                })
            }
            Ok(Respuesta::Rechazada(codigo)) if p.metodo == Metodo::Put => {
                // Al agotar los cambios se vuelve a quitar y poner, sólo si el GET la encuentra viva.
                v.quitar |= codigo == -5026;
                v.paso = Paso::Preguntar;
                return;
            }
            // El gobernador ni siquiera dejó salir el POST. No hay nada que consultar.
            Ok(Respuesta::SinTurno) if p.metodo == Metodo::Post => Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: false,
            }),
            Ok(Respuesta::Rechazada(codigo)) => {
                if codigo != CRUZARIA {
                    let de_bolsa = self.ronda.as_ref().is_some_and(|r| r.bolsa);
                    let espera = match codigo {
                        SIN_CUPO => 5 * CASTIGO_MS,
                        // Los de bolsa se deciden cada poco, y al momento siguiente ya cabe
                        SIN_MARGEN if de_bolsa => CASTIGO_MS / 12,
                        _ => CASTIGO_MS,
                    };
                    (self.rechazadas).insert(p.simbolo.clone(), (espera, p.no_abre()));
                }
                Ok(Respuesta::Parte {
                    llenado: 0.0,
                    sigue: false,
                })
            }
            otra => otra,
        };
        match respuesta {
            Ok(Respuesta::Parte { llenado, sigue }) => {
                if v.marca.0 > 0 && llenado < v.llenado {
                    v.paso = Paso::Preguntar;
                    return;
                }
                v.llenado = v.llenado.max(llenado);
                if sigue || llenado > 0.0 {
                    self.seguidas.remove(&p.simbolo);
                    self.choques.remove(&p.simbolo);
                }
                if let Some(r) = &mut self.ronda {
                    if let Ok(i) = r.nombres.binary_search(&p.simbolo) {
                        r.mesa.parte(i, p.id, llenado, sigue);
                    }
                }
                if sigue {
                    v.paso = if v.emergencia || p.metodo == Metodo::Delete {
                        Paso::Preguntar
                    } else {
                        Paso::Esperar
                    };
                } else {
                    self.olvidar(p.id);
                }
            }
            Ok(Respuesta::Ausente)
                if p.metodo == Metodo::Get
                    && transcurrido.saturating_sub(v.desde) >= NO_LLEGA_MS =>
            {
                v.paso = Paso::Contrastar;
            }
            // Ni un cambio o una retirada dudosos ni un fallo de red prueban el final.
            _ => v.paso = Paso::Preguntar,
        }
    }

    /// Cierto mientras un cero de dólares pueda ser una lectura rara: esa cuenta no se usa, y se vuelve a leer. Con ella se
    /// cerraría todo y no se abriría hasta el día siguiente.
    fn cero_dudoso(&mut self, c: &Cuenta) -> bool {
        self.ceros = if c.solo_cierre { self.ceros + 1 } else { 0 };
        (1..SE_CREE_EL_CERO).contains(&self.ceros)
    }

    fn preguntar_todo(&mut self, transcurrido: u64) {
        for v in self.seguimiento.values_mut().filter(|v| v.en_vuelo) {
            v.en_vuelo = false;
            v.desde = transcurrido; // puede estar en camino: la espera empieza ahora
            v.paso = Paso::Preguntar;
        }
    }

    fn retirar(&mut self) {
        if self.ronda.take().is_some() {
            self.contrastar_cuenta = true;
        }
        for v in self.seguimiento.values_mut() {
            if !v.emergencia {
                v.quitar = true;
            }
        }
    }

    fn gestionar(
        &mut self,
        ahora: u64,
        libros: &Mapa<Cotizacion>,
        parada: bool,
        solo: Option<usize>,
    ) -> Resultado<Vec<Pedido>> {
        let mut altas = Vec::new();
        let mut comun = oido::abre(&self.comun);
        // El que lleva una parada también tiene una orden puesta, aunque ahora no haya ronda.
        let con_parada = |a: &parada::Seguro| self.protege && !a.vivas.is_empty();
        let paradas = (self.registro.diario.seguros.iter()).filter(|(_, a)| con_parada(a));
        let vivas = (self.registro.pendientes.values()).chain(paradas.map(|(s, _)| s));
        comun.cupo.mira(ahora, self.indice, vivas);
        if let Some(r) = self.ronda.as_mut().filter(|_| !self.renovando) {
            if self
                .registro
                .siguiente
                .checked_add(r.nombres.len() as u64)
                .is_none()
            {
                return Err("se agotaron los identificadores".into());
            }
            if comun.revision.bloquea() {
                r.mesa.solo_reducir();
            }
            let seguros = &self.registro.diario.seguros;
            if let Some(n) = r.contratos {
                let quedan = |s: &String| {
                    let mut q = comun.cupo.quedan(s, n);
                    // El cupo compartido tampoco debe frenar el cambio de precio de una salida.
                    if comun.tope.is_some() {
                        q.cerrar = u32::MAX;
                    }
                    q
                };
                r.mesa.quedan(r.nombres.iter().map(quedan).collect());
            }
            let lineas = r.nombres.iter().enumerate();
            for (i, s) in lineas.filter(|(i, _)| solo.is_none_or(|j| *i == j)) {
                if r.bolsa
                    && (comun.retirar_empresa(s, ahora)
                        || comun.tope.is_some()
                            && r.filtros[i].entrega < ahora.saturating_add(RETIRADA_MS))
                {
                    r.mesa.retirar_contrato(i);
                }
                if !comun.permitida(s)
                    || !comun.plaza_vigente(s, ahora)
                    || self.registro.diario.sin_abrir.contains(s)
                    || self.protege && seguros.get(s).is_some_and(|a| a.bloqueada(ahora))
                {
                    #[cfg(test)]
                    if comun.medir_simulacion {
                        let causa = if !comun.permitida(s) {
                            0
                        } else if !comun.plaza_vigente(s, ahora) {
                            5
                        } else {
                            3
                        };
                        comun.vetos_simulados[causa] += 1;
                    }
                    r.mesa.no_abre(i);
                }
            }
            for m in r.segundo(ahora, libros, &mut self.distancias, parada, solo) {
                let (i, id) = clave(m);
                match m {
                    Mandato::Preguntar { .. } | Mandato::Quitar { .. } => {
                        if let Some(v) = self.seguimiento.get_mut(&id) {
                            if matches!(m, Mandato::Quitar { .. }) {
                                v.quitar = true;
                            } else if v.paso == Paso::Esperar {
                                v.paso = Paso::Preguntar;
                            }
                        }
                    }
                    _ => {
                        self.registro.siguiente = self.registro.siguiente.max(id + 1);
                        match Pedido::de_mesa(&r.nombres[i], m, Some(r.filtros[i])) {
                            Ok(p) => {
                                // El máximo o el paso de MARKET_LOT_SIZE puede reducir lo que pidió Mesa.
                                if matches!(
                                    m,
                                    Mandato::Cruzar {
                                        solo_reduce: false,
                                        ..
                                    }
                                ) && !p.esperado.is_some_and(|(_, q)| {
                                    libros.get(&p.simbolo).is_some_and(|l| {
                                        // Binance mide el mínimo con su precio de marca, no con el libro.
                                        q * l.compra >= r.filtros[i].mercado.min_notional * 1.02
                                    })
                                }) {
                                    r.mesa.parte(i, id, 0.0, false);
                                } else {
                                    let compra = libros.get(&p.simbolo).map_or(0.0, |l| l.compra);
                                    altas.push((i, p, compra));
                                }
                            }
                            Err(e) if matches!(m, Mandato::Mover { .. }) => {
                                eprintln!("{}: {e}", r.nombres[i]);
                                r.mesa.resultado_movimiento(i, id, None);
                                if let Some(v) = self.seguimiento.get_mut(&id) {
                                    v.quitar = true;
                                }
                            }
                            Err(e) => {
                                eprintln!("{}: {e}", r.nombres[i]);
                                r.mesa.parte(i, id, 0.0, false); // rechazo local, no salió
                            }
                        }
                    }
                }
            }
        }
        drop(comun);
        Ok(self.programar(ahora, altas, solo.is_none()))
    }

    /// ¿Descansa esta moneda tras un rechazo? Lo que cierra no espera nunca más de un minuto.
    fn descansa(&self, s: &str, cierra: bool, ahora: u64) -> bool {
        (self.castigo.get(s)).is_some_and(|c| !cierra || c.0 + CASTIGO_MS > ahora)
    }

    fn simultaneas(&self) -> usize {
        if self.indice == 1
            && self.ronda.as_ref().is_some_and(|r| r.bolsa)
            && !self.registro.diario.liquidando
        {
            33
        } else {
            MAX_ENVIOS
        }
    }

    fn programar(
        &mut self,
        ahora: u64,
        altas: Vec<(usize, Pedido, f64)>,
        mas: bool,
    ) -> Vec<Pedido> {
        self.programar_lote(ahora, altas, mas, false)
    }

    fn programar_lote(
        &mut self,
        ahora: u64,
        mut altas: Vec<(usize, Pedido, f64)>,
        mas: bool,
        solo_bajas: bool,
    ) -> Vec<Pedido> {
        let retirar = {
            let c = oido::abre(&self.comun);
            !c.retirando.is_empty()
                || c.oscuras.is_some() && c.libre_oscuras("", ahora).is_some_and(|v| v < 0.)
        };
        if retirar {
            for v in self
                .seguimiento
                .values_mut()
                .filter(|v| v.entrada.is_some())
            {
                v.quitar = true;
            }
        }
        let ocupados = self.seguimiento.values().filter(|v| v.en_vuelo).count();
        let cupo = self.simultaneas().saturating_sub(ocupados);
        let mut salida = Vec::new();
        // Una consulta que siempre falla no puede monopolizar los turnos ni impedir otros cierres.
        let maximo = if self.registro.diario.liquidando {
            cupo.div_ceil(2)
        } else {
            cupo
        };
        let mut cola: Vec<_> = self
            .seguimiento
            .iter_mut()
            .filter(|(_, v)| {
                mas && !v.en_vuelo
                    && (!solo_bajas || v.quitar && v.paso == Paso::Esperar)
                    && v.toca(ahora)
                    && v.paso != Paso::Contrastar
                    // Tras un GET temprano sigue pendiente el cambio, pero ya se puede quitar.
                    && (v.quitar || v.paso == Paso::Preguntar || v.cambio.is_some())
            })
            .collect();
        cola.sort_by_key(|(_, v)| (!(v.quitar && v.paso == Paso::Esperar), v.turno));
        for (&id, v) in cola.into_iter().take(maximo) {
            let s = &self.registro.pendientes[&id];
            // Si Mesa pide GET y DELETE juntos, sólo se quita tras confirmar que sigue viva.
            let mut p = Pedido::seguimiento(s, id, v.quitar && v.paso == Paso::Esperar);
            v.envio += 1;
            p.envio = v.envio;
            p.cambio = v.cambio;
            salida.push(p);
            v.en_vuelo = true;
            v.turno = ahora;
        }
        // Primero lo que cierra: si no, dieciséis entradas que se rechazan una y otra vez lo dejan sin turno
        {
            let c = oido::abre(&self.comun);
            altas.sort_by(|(_, a, _), (_, b, _)| {
                b.no_abre()
                    .cmp(&a.no_abre())
                    .then_with(|| c.valor(&b.simbolo).total_cmp(&c.valor(&a.simbolo)))
            });
        }
        let rapida = self.ronda.as_ref().filter(|r| r.al_segundo);
        let tope = rapida.and_then(|r| r.contratos);
        let mut comun = oido::abre(&self.comun);
        for (i, mut p, compra) in altas {
            let frenada = !p.no_abre()
                && self
                    .por_nota
                    .as_ref()
                    .and_then(|m| m.get(&p.simbolo))
                    .is_some_and(|c| c.vetada || (c.minuto >= ahora / MINUTO_MS && c.usados >= 5));
            let lleno = salida.len() == cupo
                || frenada
                || !p.no_abre()
                    && comun.oscuras.is_some()
                    && !self.registro.con_reloj(&p.simbolo, p.abre_a(), ahora);
            #[cfg(test)]
            if comun.medir_simulacion && lleno && salida.len() < cupo && !frenada && !p.no_abre() {
                comun.vetos_simulados[4] += 1;
            }
            let mut admite = |p: &mut Pedido, r: Option<&mut Ronda>| {
                comun.admite(p, ahora, r, i, compra).is_some()
            };
            if p.metodo == Metodo::Put {
                let cabe = !lleno
                    && !self.descansa(&p.simbolo, p.no_abre(), ahora)
                    && self.registro.pendientes.get(&p.id) == Some(&p.simbolo);
                let seguimiento = self.seguimiento.get_mut(&p.id);
                if let Some(v) = seguimiento
                    .filter(|v| cabe && !v.en_vuelo && !v.quitar && v.paso == Paso::Esperar)
                    .filter(|_| admite(&mut p, self.ronda.as_mut()))
                {
                    v.envio += 1;
                    p.envio = v.envio;
                    (v.en_vuelo, v.turno, v.cambio) = (true, ahora, p.cambio);
                    v.propuesto = p.esperado;
                    salida.push(p);
                } else if let Some(r) = &mut self.ronda {
                    r.mesa.resultado_movimiento(i, p.id, None);
                }
                continue;
            }
            let lleno =
                lleno || !p.no_abre() && tope.is_some_and(|n| self.registro.pendientes.len() >= n);
            let espera = self.descansa(&p.simbolo, p.no_abre(), ahora)
                || self.registro.pendientes.values().any(|s| s == &p.simbolo);
            if lleno || espera || !admite(&mut p, self.ronda.as_mut()) {
                // No encolar una cotización que quizá ya sea vieja al conseguir turno.
                if let Some(r) = &mut self.ronda {
                    if espera && !lleno {
                        r.mesa.parte(i, p.id, 0.0, false);
                    } else {
                        r.mesa.no_salio(i, p.id);
                    }
                }
                continue;
            }
            comun.cupo.vivas[self.indice].insert(p.simbolo.clone());
            self.registro.pendientes.insert(p.id, p.simbolo.clone());
            let mut v = Seguimiento::nuevo(ahora, false, p.esperado);
            if !p.no_abre() && p.precio.is_some() {
                v.entrada = p.esperado.map(|(lado, _)| lado);
            }
            self.seguimiento.insert(p.id, v);
            salida.push(p);
        }
        if let Some(m) = &mut self.por_nota {
            for p in &salida {
                if !p.no_abre()
                    || p.metodo == Metodo::Delete
                        && self
                            .seguimiento
                            .get(&p.id)
                            .is_some_and(|v| v.entrada.is_some())
                {
                    m.entry(p.simbolo.clone()).or_default().contar(ahora);
                }
            }
        }
        // Se guarda en el mismo diario que el identificador, antes del POST o PUT.
        if comun.empresas.is_some() {
            for p in salida.iter().filter(|p| !p.no_abre()) {
                if let (Some((lado, _)), Some(&(base, total))) =
                    (p.esperado, comun.reservas.get(&p.simbolo))
                {
                    let signo = if lado == Lado::Compra { 1. } else { -1. };
                    self.registro
                        .diario
                        .autorizadas
                        .insert(p.simbolo.clone(), signo * (base + total));
                }
            }
        }
        salida
    }

    // Nunca pasar esta foto a decidir, cuidar, a_cero ni al relevo.
    fn liquidar_por_canal(
        &mut self,
        canal: &oido::Canal,
        ahora: u64,
        reglas: &Mapa<Reglas>,
        pedidos: &mut Vec<Pedido>,
    ) -> Resultado<()> {
        if self.registro.diario.liquidando && !canal.solo_senal {
            let foto = oido::abre(&canal.privada).para_salir().cloned();
            if let Some(c) = foto {
                self.liquidar(ahora, &c, reglas, pedidos)?;
            }
        }
        Ok(())
    }

    fn liquidar(
        &mut self,
        ahora: u64,
        cuenta: &Cuenta,
        reglas: &Mapa<Reglas>,
        salida: &mut Vec<Pedido>,
    ) -> Resultado<()> {
        let mut ocupados = self.seguimiento.values().filter(|v| v.en_vuelo).count();
        for (s, &posicion) in &cuenta.posiciones {
            if ocupados >= MAX_ENVIOS {
                break;
            }
            // Lo que ha terminado mientras se leía la cuenta puede salir en ella sin cerrar: a la vuelta siguiente se sabe
            let suya = |otra| s == otra;
            if self.descansa(s, true, ahora)
                || self.registro.pendientes.values().any(suya)
                || self.resueltas.values().any(suya)
            {
                continue;
            }
            let id = self.registro.siguiente;
            let p = match Pedido::cierre(s, posicion, id, reglas.get(s).copied()) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("cierre de {s} pendiente: {e}");
                    continue;
                }
            };
            let mut comun = oido::abre(&self.comun);
            comun.cupo.puesta(s, true);
            comun.cupo.vivas[self.indice].insert(s.clone());
            self.registro.siguiente = id.checked_add(1).ok_or("se agotaron los identificadores")?;
            self.registro.pendientes.insert(id, s.clone());
            self.seguimiento
                .insert(id, Seguimiento::nuevo(ahora, true, p.esperado));
            salida.push(p);
            ocupados += 1;
        }
        Ok(())
    }

    fn a_cero(&self, cuenta: Option<&Cuenta>) -> bool {
        cuenta.is_some_and(|c| c.posiciones.is_empty())
            && self.seguimiento.is_empty()
            && self.resueltas.is_empty()
    }

    fn impedir_vuelta(&mut self) {
        let d = &mut self.registro.diario;
        d.frenada |= self.espera.is_some() || d.vuelta.is_some();
        d.vuelta = None;
    }

    /// Por debajo de esto se cierra todo: lo del día o el suelo, lo que llegue antes.
    fn piso(&self) -> Option<f64> {
        let d = &self.registro.diario;
        let base = d.inicio.filter(|_| !d.frenada)?;
        Some(piso_del_dia(base, self.freno, self.tamano, self.suelo))
    }

    fn toca_volver(&self, ahora: u64) -> bool {
        matches!((self.espera, self.registro.diario.vuelta),
            (Some(n), Some(Vuelta::Desde(t))) if dia_utc(t) == dia_utc(ahora) && ahora.saturating_sub(t) >= n)
    }

    /// Sin decisión se cierra todo. Mientras se entrega, si lleva dos minutos así: `entrega` es la hora de ahora.
    fn pedidos(&mut self, decision: Resultado<Vec<Pedido>>, entrega: Option<u64>) -> Vec<Pedido> {
        let desde = self.sin_decidir.take();
        decision.unwrap_or_else(|e| {
            eprintln!("sin decisión: {e}");
            self.sin_decidir = entrega
                .map(|t| (t, desde.unwrap_or(t)))
                .filter(|(t, d)| t.saturating_sub(*d) < 120_000)
                .map(|(_, d)| d);
            if self.sin_decidir.is_none() {
                self.impedir_vuelta();
                self.registro.diario.liquidando = true;
            }
            Vec::new()
        })
    }

    fn decidir(&mut self, foto: Foto<'_>) -> Resultado<Vec<Pedido>> {
        let Foto {
            ahora,
            cuenta,
            objetivo,
            reglas,
            libros,
            referencia,
            confiable,
        } = foto;
        {
            let mut comun = oido::abre(&self.comun);
            let limitada = comun.tope.is_some();
            if comun.oscuras.is_some() {
                if let Some(o) = objetivo {
                    for (s, &(peso, _)) in &o.pesos {
                        comun.valores.insert(s.clone(), peso);
                    }
                }
            }
            if let Some(c) = cuenta {
                self.registro.reconocer(c, &mut comun, self.ronda.as_ref());
            }
            if let Some(parte) = comun.fotos.get_mut(self.indice) {
                let conocida = confiable && self.seguimiento.values().all(|v| v.esperado.is_some());
                let valida = cuenta.filter(|c| {
                    conocida
                        && !c.dobles
                        && (!limitada
                            || !self.contrastar_cuenta
                                && !c.solo_cierre
                                && self
                                    .ronda
                                    .as_ref()
                                    .map_or(self.seguimiento.is_empty(), |r| {
                                        r.coincide(c, &self.registro.pendientes, &Abiertas::new())
                                    }))
                });
                *parte = valida.cloned().unwrap_or_default();
            }
        }
        if self.indice == 1 {
            if let (Some(v), Some(c)) = (objetivo.and_then(|o| o.vivo.as_ref()), cuenta) {
                let mut comun = oido::abre(&self.comun);
                comun.monedas = v.ajustes.repartidor.as_ref().map_or(0.0, |r| r.monedas);
                if comun.tope.is_some() {
                    comun.lados = LimiteLados::de(v, c);
                }
            }
        }
        self.castigo.retain(|_, c| c.1 > ahora);
        for (s, (espera, cerraba)) in std::mem::take(&mut self.rechazadas) {
            let n = self.seguidas.entry(s.clone()).or_default();
            let hasta = ahora + (espera << (*n).min(5));
            *n += 1;
            if let Some(r) = self.ronda.as_mut().filter(|_| *n >= SE_SUELTA) {
                r.suelta(&s);
            }
            // Si lo que no dejaron fue abrir, por falta de margen o por el cupo, cerrar no espera
            let desde = if cerraba { ahora } else { 0 };
            self.castigo.insert(s, (desde, hasta));
        }
        let mut permite = false;
        let al_dia = confiable && !self.contrastar_cuenta && self.registro.pendientes.is_empty();
        let libre = self.espera.is_some() && al_dia && self.a_cero(cuenta) && self.limpia();
        if !libre && matches!(self.registro.diario.vuelta, Some(Vuelta::Desde(_))) {
            self.registro.diario.vuelta = Some(Vuelta::Cerrando);
        }
        if let Some(c) = cuenta {
            if self.a_cero(cuenta) {
                let d = &mut self.registro.diario;
                d.liquidando = self.espera.is_some() && !libre && (d.frenada || d.liquidando);
            }
            self.registro.diario.liquidando |= c.dobles;
            // Al arrancar, lo que haya de más en la cuenta sube el listón del día. Si no, con un ingreso, o al pasar a
            // contar también los USDC, el freno no saltaría hasta el día siguiente.
            if self.ultima_lectura.is_none() && !self.registro.diario.recibido {
                if let Some(x) = &mut self.registro.diario.inicio {
                    *x = x.max(c.patrimonio);
                }
            }
            let dia = dia_utc(ahora);
            let previo = (self.ultima_lectura.replace((dia, c.patrimonio)))
                .filter(|(d, _)| *d < dia)
                .map(|(_, x)| x);
            let queda = (self.freno).map_or_else(|| queda(self.tamano), |x| 1.0 - x);
            let nueva = !self.registro.diario.frenada || self.registro.diario.dia != Some(dia);
            permite =
                (self.registro.diario).observar(ahora, c.patrimonio, referencia, previo, queda);
            let d = &mut self.registro.diario;
            // La primera vez se vuelve a preguntar: esto no tiene vuelta
            let bajo = self.suelo.is_some_and(|x| c.patrimonio < x);
            let seguro = bajo && self.bajo;
            self.bajo = bajo;
            self.contrastar_cuenta |= bajo && !seguro;
            {
                let mut comun = oido::abre(&self.comun);
                comun.agotada |= seguro || d.agotada;
                if comun.agotada && !d.agotada {
                    eprintln!(
                        "SUELO {:.2}: se cierra todo y no se vuelve a abrir",
                        c.patrimonio
                    );
                    d.agotada = true;
                }
            }
            permite &= !bajo;
            if c.solo_cierre || d.agotada {
                permite = false;
                d.frenada = true;
            }
            if self.registro.diario.frenada && !c.posiciones.is_empty() {
                self.registro.diario.liquidando = true;
            }
            let vuelve = self.toca_volver(ahora);
            let d = &mut self.registro.diario;
            if self.espera.is_some() && d.frenada && d.dia == Some(dia) {
                if c.solo_cierre
                    || d.agotada
                    || c.dobles
                    || c.patrimonio <= 0.0
                    || !c.patrimonio.is_finite()
                {
                    d.vuelta = None;
                } else if vuelve {
                    d.inicio = Some(c.patrimonio);
                    d.vuelta = Some(Vuelta::Usada);
                    d.frenada = false;
                    d.liquidando = false;
                    permite = true;
                } else {
                    if nueva {
                        println!("BOLSA FRENO {ahora} patrimonio={:.4}", c.patrimonio);
                        d.vuelta.get_or_insert(Vuelta::Cerrando);
                    }
                    if libre && d.vuelta == Some(Vuelta::Cerrando) {
                        d.vuelta = Some(Vuelta::Desde(ahora));
                    }
                }
            }
        }
        // Sólo la banda de apertura puede cambiar sin invalidar los cierres de la ronda.
        if let Some(r) = self
            .ronda
            .as_mut()
            .filter(|_| oido::abre(&self.comun).tope.is_some())
        {
            for (s, f) in r.nombres.iter().zip(&mut r.filtros) {
                if let Some(nueva) = reglas.get(s) {
                    f.banda = nueva.banda;
                }
            }
        }
        let actual = objetivo.filter(|o| o.vale(ahora));
        if self.renovando && actual.is_some_and(|o| o.vivo.is_none()) {
            self.retirar();
        }
        self.renovando &= actual.is_none();
        // También mientras se renueva: hasta que haya otro objetivo, lo que espera se podría llenar por encima del tope nuevo
        if !permite
            || !confiable
            || actual.is_none()
            || self.ronda.as_ref().is_some_and(|r| {
                !r.vigente(ahora, reglas)
                    || cuenta
                        .is_some_and(|c| !r.coincide(c, &self.registro.pendientes, &self.resueltas))
            })
        {
            self.retirar();
        }
        if self.ronda.is_none()
            && permite
            && confiable
            && self.seguimiento.is_empty()
            && self.resueltas.is_empty()
            && !self.contrastar_cuenta
        {
            if let (Some(o), Some(c)) = (actual, cuenta) {
                // Con la bolsa abierta y nada en la mano, el motor de sus contratos no tiene nada que hacer
                if !o.pesos.is_empty() || !c.posiciones.is_empty() {
                    match Ronda::nueva(o, c, reglas, self.registro.siguiente, self.tamano) {
                        Ok(mut r) => {
                            // Lo que ya se sabía sigue valiendo: la pata que no dejan entrar, hasta que le acepten
                            // una orden o se arranque otra vez, y los precios viejos
                            for (s, _) in self.seguidas.iter().filter(|(_, n)| **n >= SE_SUELTA) {
                                r.suelta(s);
                            }
                            if o.bolsa {
                                let (capital, abre) = (o.dinero(c), o.abre(ahora));
                                r.mueve_con(&o.pesos, capital * self.tamano, abre, o.vivo.as_ref());
                                r.espera_ganar(&o.gana);
                                r.suelta_ya(&o.ya);
                                r.coge_una_vez(o, &mut self.dicha);
                            }
                            self.ronda = Some(r);
                        }
                        Err(e) => eprintln!("sin aperturas: {e}"),
                    }
                }
            }
        }
        if let (Some(v), Some(r)) = (actual.and_then(|o| o.vivo.as_ref()), &mut self.ronda) {
            v.aplicar_vetos(r, ahora);
        }
        if cuenta.is_some_and(|c| c.frena(0.0, ahora)) {
            if let Some(r) = self.ronda.as_mut().filter(|r| r.bolsa) {
                r.mesa.solo_reducir();
            }
        }
        if cuenta.is_some_and(|c| c.patrimonio < oido::abre(&self.comun).monedas) {
            if let Some(r) = self.ronda.as_mut().filter(|r| !r.bolsa) {
                r.mesa.solo_reducir();
            }
        }
        let parada = libros.is_empty() || self.revisar_abiertas() || self.contrastar_cuenta;
        // Reservar primero los huecos de las posiciones libres de órdenes pendientes.
        let mut salida = Vec::new();
        if self.registro.diario.liquidando {
            if let Some(c) = cuenta {
                self.liquidar(ahora, c, reglas, &mut salida)?;
            }
        }
        if salida.is_empty() {
            self.gestionar(ahora, libros, parada, None)
        } else {
            // Los cierres ya ocupan turno. Aprovechar los libres para retirar órdenes vivas.
            salida.extend(self.programar_lote(ahora, Vec::new(), true, true));
            Ok(salida)
        }
    }
}

struct Foto<'a> {
    ahora: u64,
    cuenta: Option<&'a Cuenta>,
    objetivo: Option<&'a Objetivo>,
    reglas: &'a Mapa<Reglas>,
    libros: &'a Mapa<Cotizacion>,
    referencia: Option<(u64, f64)>,
    confiable: bool,
}

// --- Lazo. La descarga histórica y las respuestas de órdenes no detienen el pulso. ---

struct Reloj {
    maximo: u64,
    solicitado: Option<u64>,
    /// Cada cuánto se decide.
    periodo: u64,
}

impl Default for Reloj {
    fn default() -> Self {
        Self {
            maximo: 0,
            solicitado: None,
            periodo: PERIODO,
        }
    }
}

impl Reloj {
    fn observar(&mut self, ahora: u64) -> bool {
        if ahora < self.maximo {
            return false;
        }
        self.maximo = ahora;
        true
    }

    fn nuevo_corte(&mut self, ahora: u64) -> Option<u64> {
        let ultima = corte_cada(self.periodo, ahora);
        if ahora < self.maximo || self.solicitado.is_some_and(|previa| previa >= ultima) {
            return None;
        }
        self.solicitado = Some(ultima);
        Some(ultima)
    }
}

/// Un archivo de lo aprendido, si se pide, con su huella. Con uno solo de los dos, o si el archivo no es ése, no se arranca.
fn firmado(
    ruta: Option<OsString>,
    firmada: Option<OsString>,
) -> Resultado<Option<(Vec<u8>, String)>> {
    let (ruta, firmada) = match (ruta, firmada) {
        (None, None) => return Ok(None),
        (Some(r), Some(f)) => (PathBuf::from(r), f),
        _ => return Err("lo aprendido se pide con su archivo y con su huella".into()),
    };
    let bytes = std::fs::read(&ruta).map_err(|e| format!("{}: {e}", ruta.display()))?;
    let huella = crate::model_manifest::sha256_hex(&bytes);
    if firmada != *huella {
        return Err(format!(
            "lo aprendido no es lo firmado: su huella es {huella}"
        ));
    }
    Ok(Some((bytes, huella)))
}

const ROTO: &str = "lo aprendido está dañado o es de otra versión";

/// Lo aprendido de los cierres de la bolsa, si se pide. Sin archivo ni huella, `None`: se va con la fórmula.
pub fn aprendido(
    ruta: Option<OsString>,
    firmada: Option<OsString>,
) -> Resultado<Option<Arc<Aprendido>>> {
    let Some((bytes, huella)) = firmado(ruta, firmada)? else {
        return Ok(None);
    };
    let sabe = Aprendido::lee(&bytes).ok_or(ROTO)?;
    println!("BOLSA APRENDIDO hasta={} sha256={huella}", sabe.hasta);
    Ok(Some(Arc::new(sabe)))
}

/// Lo aprendido de los días de entre semana, si se pide. Sin archivo ni huella, `None`: con la bolsa abierta no se lleva nada.
pub fn de_semana(
    ruta: Option<OsString>,
    firmada: Option<OsString>,
) -> Resultado<Option<Arc<DeSemana>>> {
    let Some((bytes, huella)) = firmado(ruta, firmada)? else {
        return Ok(None);
    };
    let sabe = DeSemana::lee(&bytes).ok_or(ROTO)?;
    println!("BOLSA SEMANA hasta={} sha256={huella}", sabe.hasta);
    Ok(Some(Arc::new(sabe)))
}

/// Cuándo dan resultados las empresas, si se pide. Sin archivo ni huella, `None`: se opera como cualquier otro día.
pub fn resultados(
    ruta: Option<OsString>,
    firmada: Option<OsString>,
) -> Resultado<Option<Arc<Resultados>>> {
    let Some((bytes, huella)) = firmado(ruta, firmada)? else {
        return Ok(None);
    };
    let sabe = Resultados::lee(&bytes).ok_or("el calendario de resultados está dañado")?;
    let (n, hasta) = sabe.cuantos();
    println!("BOLSA RESULTADOS contratos={n} hasta={hasta} sha256={huella}");
    Ok(Some(Arc::new(sabe)))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Familias {
    familias: Vec<Familia>,
    #[serde(default)]
    sueltos: Vec<String>,
    #[serde(default)]
    dudosos: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Familia {
    nombre: String,
    motivo: String,
    miembros: Vec<(String, i8)>,
    #[serde(default)]
    fuentes: Vec<String>,
}

impl Familias {
    fn lee(bytes: &[u8]) -> Option<Self> {
        let f: Self = serde_json::from_slice(bytes).ok()?;
        let mut nombres = BTreeSet::new();
        let mut vistos = BTreeSet::new();
        let vacio = |s: &String| s.trim().is_empty();
        for g in &f.familias {
            if !nombres.insert(g.nombre.trim())
                || vacio(&g.nombre)
                || vacio(&g.motivo)
                || g.fuentes.iter().any(vacio)
                || g.miembros.len() < 2
            {
                return None;
            }
            for (s, signo) in &g.miembros {
                if !matches!(*signo, 1 | -1) || !vistos.insert(s) {
                    return None;
                }
            }
        }
        if f.familias.is_empty()
            || f.dudosos.iter().any(vacio)
            || !f.sueltos.iter().all(|s| vistos.insert(s))
            || !vistos.into_iter().all(|s| contrato_usdt(s))
        {
            return None;
        }
        Some(f)
    }
}

/// Se verifica la huella antes de interpretar una sola familia.
pub fn familias(
    ruta: Option<OsString>,
    firmada: Option<OsString>,
    en_uno: Option<f64>,
) -> Resultado<Option<Arc<Familias>>> {
    let Some((bytes, huella)) = firmado(ruta, firmada)? else {
        return Ok(None);
    };
    if !en_uno.is_some_and(|x| (0.05..=1.2).contains(&x)) {
        return Err("las familias requieren TG_CARTERA_BOLSA_EN_UNO entre 0,05 y 1,2".into());
    }
    let f = Familias::lee(&bytes).ok_or("archivo de familias inválido")?;
    println!("BOLSA FAMILIAS grupos={} sha256={huella}", f.familias.len());
    Ok(Some(Arc::new(f)))
}

/// Lo que se espera de cada acción de Asia al abrir su bolsa, si se pide. Sin archivo ni huella, `None`: como cualquier otra.
pub fn aperturas(
    ruta: Option<OsString>,
    firmada: Option<OsString>,
) -> Resultado<Option<Arc<Aperturas>>> {
    let Some((bytes, huella)) = firmado(ruta, firmada)? else {
        return Ok(None);
    };
    let sabe = Aperturas::lee(&bytes).ok_or("el archivo de las aperturas está dañado")?;
    let (n, hasta) = sabe.cuantos();
    println!("BOLSA APERTURAS contratos={n} hasta={hasta} sha256={huella}");
    Ok(Some(Arc::new(sabe)))
}

/// El llamador decide explícitamente cuándo activar la cuenta. TG_DIRECCION_SEIS sólo indica la salida.
/// Al cancelar este futuro se descartan las tareas y los identificadores quedan en el registro.
/// Calcula lo que haría ahora con los precios de verdad y lo enseña junto al libro de Testnet. No lleva
/// claves, no mira ninguna cuenta y no manda órdenes. Con `bolsa`, también los contratos de bolsa. Con `parejas`, las
/// que abriría sin nada en la mano. `aprendido`, `semana`, `cada_bolsa` y `velas`, como en [`Configuracion`]: el ritmo no
/// cambia lo que se enseña, pero uno que no vale se dice aquí.
#[allow(clippy::too_many_arguments)]
pub async fn mirar(
    seis: &Seis,
    bolsa: bool,
    parejas: f64,
    aprendido: Option<&Arc<Aprendido>>,
    semana: Option<&Arc<DeSemana>>,
    cada_bolsa: Option<u64>,
    velas: Option<&Path>,
    familias: Option<(&Arc<Familias>, f64)>,
) -> Resultado<()> {
    let cada = ritmo(cada_bolsa)?;
    if bolsa {
        println!("BOLSA CADA {} s", cada / 1_000);
    }
    reparto::inicializar()?;
    // Sólo piden datos públicos
    let mut b = Testnet::nueva("ninguna", "ninguna")?;
    b.con_parejas = parejas > 0.0;
    let (monedas, de_bolsa) = b.en_dos()?;
    let recetas = [
        (monedas, Receta::Seis(Arc::new(seis.clone()), parejas)),
        (
            de_bolsa,
            Receta::Bolsa(cerrada::Ajustes {
                sabe: aprendido.cloned(),
                semana: semana.cloned(),
                familias: familias.map(|(f, _)| Arc::clone(f)),
                en_uno: familias.map(|(_, x)| x),
                ..Default::default()
            }),
        ),
    ];
    for (b, receta) in recetas.into_iter().take(1 + usize::from(bolsa)) {
        b.datos(Dato::Hora).await?;
        let reglas = b.contratos().await?;
        let ultima = corte_cada(periodo(receta.es_bolsa()), b.ahora());
        // Sin cuenta, como si sobrara el dinero: todos caben
        let cuenta = Cuenta {
            patrimonio: 1e6,
            ..Default::default()
        };
        let mut memoria = Memoria::nueva(velas);
        let o = (receta.calcular(&b, &reglas, ultima, &cuenta, &mut memoria)).await?;
        let libros = leer_libros(&b.datos(Dato::Libros).await?, b.ahora())?;
        let voz = receta.voz();
        println!("{voz}OBJETIVO {}", o.linea());
        for (s, (peso, precio)) in o.pesos.iter().filter(|(_, (p, _))| *p != 0.0) {
            let (compra, venta) = libros.get(s).map_or((0.0, 0.0), |l| (l.compra, l.venta));
            println!("{voz}LIBRO {s} peso={peso:.6} real={precio} compra={compra} venta={venta}");
        }
    }
    Ok(())
}

/// Escucha a la bolsa real un rato, sin claves, sin cuenta y sin órdenes, y dice qué llega, con cuánto retraso y cuántas veces
/// se habría podido decidir sin preguntar. Es para saberlo antes de operar así desde un equipo.
pub async fn escuchar(segundos: u64) -> Resultado<()> {
    const CADA: u64 = 5;
    let mut b = Testnet::nueva("ninguna", "ninguna")?;
    b.canal = Some(oido::Canal::default());
    b.datos(Dato::Hora).await?;
    let info = b.datos(Dato::CatalogoReal).await?;
    let nombres = cerrada::que_cotizan(&info)?;
    let canal = b.canal.as_ref().ok_or("sin canal")?;
    canal.escucha_a(&nombres);
    let (mut oidas, mut preguntadas, mut sin) = (0, 0, 0);
    for s in 1..=segundos {
        tokio::time::sleep(Duration::from_secs(1)).await;
        if !canal.se_puede() {
            sin += 1;
        } else if canal.mirada().is_some() {
            oidas += 1;
        } else {
            preguntadas += 1;
            if let Err(e) = abierta::Mirada::pide(&b, true).await {
                eprintln!("sin precios: {e}");
            }
        }
        if s % CADA == 0 {
            println!("CANAL {s} s: {}", canal.cuenta(b.ahora(), CADA));
        }
    }
    println!("CANAL FIN: {oidas} segundos escuchando, {preguntadas} preguntando y {sin} sin poder decidir");
    Ok(())
}

const CERROJO: &str = "cartera_seis_";

/// ¿Hay una cartera en marcha? Mira si alguien tiene tomado su cerrojo en `carpeta`, la temporal del equipo.
/// Sin reparto de monedas, el bot tomaría por suyas las posiciones de la cartera y al parar las cerraría.
pub fn hay_cartera_en_marcha(carpeta: &Path) -> bool {
    let Ok(archivos) = std::fs::read_dir(carpeta) else {
        return false;
    };
    archivos.flatten().any(|a| {
        let nombre = a.file_name().to_string_lossy().into_owned();
        let suyo = nombre.starts_with(CERROJO) && nombre.ends_with(".lock");
        let abre = || std::fs::OpenOptions::new().write(true).open(a.path());
        suyo && abre().is_ok_and(|f| matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock)))
    })
}

pub async fn ejecutar(
    config: Configuracion<'_>,
    seis: &Seis,
    clave: &str,
    secreto: &str,
) -> Resultado<Option<String>> {
    if !config.comprobar()? {
        return Ok(None);
    }
    reparto::inicializar()?;
    if config.parejas > 0.0 && reparto::activo() {
        return Err("las parejas necesitan la cuenta entera".into());
    }
    let mut b = Testnet::nueva(clave, secreto)?;
    if let Some(valor) = std::env::var_os("TG_CARTERA_EMPRESAS") {
        let nombres = lista(valor.to_str().ok_or("lista de empresas ilegible")?)?;
        if nombres.is_empty()
            || !config.bolsa
            || reparto::activo()
            || config.parejas != 0.0
            || !config.tope.is_some_and(|x| x <= BRUTO_MAXIMO)
        {
            return Err(
                "EMPRESAS requiere una lista, Bolsa dedicada sin parejas y TOPE de 1 a 14".into(),
            );
        }
        // Si falta el archivo se conserva el camino de salida, sin habilitar altas.
        let calendario = comprobacion::calendario_firmado().unwrap_or(Value::Null);
        oido::abre(&b.estado_api).revision.calendario = Some(calendario);
        oido::abre(&b.estado_api).empresas =
            Some(nombres.into_iter().map(|s| (s, false)).collect());
    }
    if let Some(v) = std::env::var_os("TG_CARTERA_A_OSCURAS") {
        let veces = v
            .to_str()
            .and_then(|x| x.parse::<f64>().ok())
            .filter(|x| x.is_finite() && *x > 0.)
            .ok_or("A_OSCURAS requiere un número positivo")?;
        config
            .tope
            .ok_or("A_OSCURAS necesita TOPE para compartir reservas y marcas")?;
        oido::abre(&b.estado_api).oscuras = Some(veces);
    }
    oido::abre(&b.estado_api).monedas = config.repartidor.map_or(0.0, |r| r.monedas);
    if config.tope.is_some() {
        let mut comun = oido::abre(&b.estado_api);
        comun.fotos = vec![Cuenta::default(); 1 + usize::from(config.bolsa)];
        comun.tope = config.tope;
    }
    // Aunque hoy no se quieran: si queda una de otro día, se ven sus dos patas y se cierran las dos
    b.con_parejas = !reparto::activo();
    let cuenta = sha256_hex(clave.as_bytes());
    if let Some(dir) = config.estado.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    // Uno por cuenta, no por carpeta: dos carteras con la misma clave comprarían dos veces.
    let bloqueo = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(std::env::temp_dir().join(format!("{CERROJO}{}.lock", &cuenta[..16])))
        .map_err(|e| format!("archivo de exclusión: {e}"))?;
    bloqueo
        .try_lock()
        .map_err(|_| "ya hay otra cartera con esta cuenta")?;
    for (origen, nombre) in [(TESTNET, "privada"), (MERCADO, "mercado")] {
        let mut ruta = config.estado.as_os_str().to_owned();
        ruta.push(format!(".espera-{nombre}"));
        let ruta = PathBuf::from(ruta);
        if se_pisan(&ruta, config.alto) || config.velas.is_some_and(|v| se_pisan(&ruta, v)) {
            return Err("la espera de Binance coincide con ALTO o VELAS".into());
        }
        b.presupuesto(origen)?
            .recuperar_pausa(ruta, b.transcurrido(), Gobernador::pared()?);
    }
    let retoma = config.estado.try_exists().map_err(|e| e.to_string())?;
    let mut registro = Registro::leer(config.estado, cuenta.clone())?;
    let estado = config
        .estado
        .with_file_name(match config.estado.file_name() {
            Some(n) => format!("bolsa_{}", n.to_string_lossy()),
            None => return Err("el diario no tiene nombre".into()),
        });
    // Mirar la cuenta entera antes de separarla y antes de adoptar órdenes por prefijo.
    let reanuda = config.bolsa && estado.try_exists().map_err(|e| e.to_string())?;
    if es_estreno(reparto::activo(), retoma, reanuda) {
        // La primera conexión puede tardar más de lo que el reloj admite: insiste medio minuto, como `llevar`.
        let mut intentos = 0;
        let [foto, abiertas, condicionales] = loop {
            match b.fotos().await {
                Ok(fotos) => break fotos,
                Err(e) if intentos == 5 => return Err(e),
                Err(e) => eprintln!("cuenta sin comprobar: {e}"),
            }
            intentos += 1;
            tokio::time::sleep(RESPIRO).await;
        };
        Testnet::estreno(&foto, &abiertas, &condicionales)?;
    }
    let pide = ensayo::ruta();
    let cierra = config.hasta == Some(1);
    let aparte = match (
        ensayo::toca(
            registro.diario.aparte,
            pide.as_deref(),
            &cuenta,
            retoma || reanuda,
            cierra,
            reparto::activo(),
        )?,
        pide,
    ) {
        (ensayo::Toca::Esto(x), _) => Some(x),
        (ensayo::Toca::Estrenar, Some(ruta)) => {
            let pisa = |r: &Path| se_pisan(&ruta, r);
            if [config.estado, config.alto, &estado].into_iter().any(pisa)
                || config.velas.is_some_and(pisa)
            {
                return Err("el ensayo pide un archivo para él solo".into());
            }
            b.contratos().await?;
            let total = b.cuenta(true).await?.patrimonio;
            Some(ensayo::estrena(&ruta, &cuenta, total)?)
        }
        _ => None,
    };
    registro.diario.aparte = aparte;
    let mut config = config;
    if let Some(x) = aparte {
        println!("ENSAYO de {} dólares, aparte {x:.2}", ensayo::DOLARES);
        b.sobra = x;
        // Lo que dice quien la arranca es de la cuenta entera
        if let Some((_, total)) = &mut config.referencia {
            *total -= x;
        }
    }
    let (b, bolsa) = if config.bolsa {
        let (mut b, mut bolsa) = b.en_dos()?;
        let (de_bolsa, de_monedas) = que_oye(&config);
        if let Some(solo_senal) = de_bolsa {
            bolsa.canal.insert(oido::Canal::default()).solo_senal = solo_senal;
        }
        if de_monedas {
            b.canal = Some(oido::Canal::default());
        }
        (Arc::new(b), Some(bolsa))
    } else {
        (Arc::new(b), None)
    };
    if reparto::activo() {
        // Antes de releer o cancelar órdenes heredadas, incluso en una reanudación de emergencia.
        b.contratos().await?;
        let reserva = b.reserva()?;
        for s in registro.pendientes.values() {
            reserva.comprobar(s)?;
        }
    }
    let seis = Receta::Seis(Arc::new(seis.clone()), config.parejas);
    let Some(mut bolsa) = bolsa else {
        recibir(
            &mut [(b.as_ref(), &mut registro, config.estado)],
            &mut config,
        )
        .await?;
        let _lector = (config.cambia.filter(|_| config.hasta != Some(1)))
            .map(|c| {
                let reloj = Arc::clone(&b);
                c.iniciar(&config, &registro, None, move || reloj.ahora())
            })
            .transpose()?;
        let resultado = llevar(b.clone(), seis, registro, retoma, config).await;
        oido::abre(&b.estado_api).acta.avanzar(b.ahora(), true);
        return resultado;
    };
    // Los dos a la vez en la misma cuenta, cada uno con sus contratos y su diario. Paran con el mismo aviso.
    let ajustes = ajustes(&config)?;
    println!("BOLSA CADA {} s", ajustes.cada / 1_000);
    if ajustes.semana.is_some() {
        println!("BOLSA ENTRE SEMANA, CADA {} s", ajustes.cada_semana / 1_000);
    }
    if let Some(x) = ajustes.dolares {
        println!("BOLSA ENTRE SEMANA, COMO MUCHO {x} DOLARES EN UNO");
    }
    if let Some(x) = ajustes.en_uno {
        println!(
            "BOLSA EN UNO {x} PIERDE {}: cada contrato, lo suyo",
            ajustes.pierde
        );
    }
    if let Some(x) = ajustes.suelta {
        println!(
            "BOLSA SUELTA {x}: si todo se mueve a la vez, lo que sobra a un lado sale cruzando"
        );
    }
    if let Some(n) = ajustes.juntos {
        println!("BOLSA JUNTOS {n}: con posición en tantos contratos, no entra en otro");
    }
    if let Some(x) = ajustes.entre_todos {
        println!("BOLSA TOPE {x}: lo más que se lleva entre todos, aunque quede margen");
    }
    if !ajustes.quita.is_empty() {
        println!("BOLSA SIN {:?}", ajustes.quita);
    }
    let mut suyo = Registro::leer(&estado, cuenta)?;
    let agotada = registro.diario.agotada || suyo.diario.agotada;
    (registro.diario.agotada, suyo.diario.agotada) = (agotada, agotada);
    {
        let mut comun = oido::abre(&b.estado_api);
        if comun.empresas.is_some() {
            comun.revision.proxima = Some(Instant::now());
            comun.revision.recordar(&registro, 0);
            comun.revision.recordar(&suyo, 1);
        }
    }
    // Lo recibido trae sus paradas puestas, también si se cayó justo después de apuntarlo.
    if config.relevo || suyo.diario.requiere_paradas() {
        bolsa.paradas.get_or_insert_default();
    }
    if config.hasta != Some(1)
        && (!retoma || !reanuda)
        && (registro.diario.relevo.is_some() || suyo.diario.relevo.is_some())
    {
        return Err("falta un diario para el relevo".into());
    }
    recibir(
        &mut [
            (b.as_ref(), &mut registro, config.estado),
            (&bolsa, &mut suyo, &estado),
        ],
        &mut config,
    )
    .await?;
    let otra = Configuracion {
        estado: &estado,
        tamano: ajustes.veces,
        ..config
    };
    let _lector = (config.cambia.filter(|_| config.hasta != Some(1)))
        .map(|c| {
            let reloj = Arc::clone(&b);
            c.iniciar(&config, &registro, Some(&suyo), move || reloj.ahora())
        })
        .transpose()?;
    let bolsa = Arc::new(bolsa);
    let aparte = async {
        let fin = llevar(bolsa, Receta::Bolsa(ajustes), suyo, reanuda, otra).await;
        if let Err(e) = &fin {
            eprintln!("BOLSA parada, la cartera sigue: {e}");
        }
        fin
    };
    let (fin, aparte) = tokio::join!(llevar(b.clone(), seis, registro, retoma, config), aparte);
    oido::abre(&b.estado_api).acta.avanzar(b.ahora(), true);
    fn entrega(f: &Resultado<Option<String>>) -> Option<&str> {
        f.as_ref().ok()?.as_deref()?.strip_prefix("RELEVO ")
    }
    match (entrega(&fin), entrega(&aparte)) {
        (Some(m), Some(s)) => return Ok(Some(format!("RELEVO monedas={m} bolsa={s}"))),
        (None, None) => {}
        _ => return Err("relevo incompleto entre motores".into()),
    }
    match aparte {
        Ok(None) => fin,
        Ok(Some(e)) => fin.map(|f| f.or(Some(format!("contratos de bolsa: {e}")))),
        // No llegó a arrancar: no hay nada suyo que cerrar
        Err(e) if !reanuda => fin.map(|f| f.or(Some(format!("sin contratos de bolsa: {e}")))),
        Err(e) => Err(format!("contratos de bolsa: {e}")),
    }
}

/// Lo que oye el motor de la bolsa y si las monedas oyen también. `Some(true)` son sólo los precios. `Some(false)`, con cada
/// segundo, con cada minuto y sin decir el ritmo, es además la cuenta por su canal firmado (listenKey), los libros de lo que lleva
/// y el cupo cada poco: así la cuenta ya está leída al empezar el minuto. Si ese canal calla tres segundos se vuelve a preguntar.
fn que_oye(config: &Configuracion) -> (Option<bool>, bool) {
    let cada = config.cada_semana;
    // Preguntando, decidir cada pocos segundos se comería el cupo de los dos
    let rapido = cada.is_some_and(|s| s < 15);
    let puede = config.cambia.is_some() && (config.cada_precio || rapido);
    let oye = config.semana.is_some() && (rapido || cada.unwrap_or(60) == 60);
    let oye = oye || puede || config.por_precio().is_some();
    let con_cuenta = matches!(cada, None | Some(1 | 60));
    (oye.then_some(!con_cuenta), oye && cada == Some(1))
}

/// Sin diario de ninguno de los dos motores y con la cuenta para la cartera sola, se mira que la cuenta esté vacía.
fn es_estreno(con_el_bot: bool, retoma: bool, reanuda: bool) -> bool {
    !con_el_bot && !retoma && !reanuda
}

const RESPIRO: Duration = Duration::from_millis(if cfg!(test) { 1 } else { 5_000 });

/// De principio a fin. Devuelve un aviso si acabó con lo suyo a cero pero la cuenta no quedó comprobada.
async fn llevar<B: Bolsa>(
    b: Arc<B>,
    receta: impl Into<Receta>,
    mut registro: Registro,
    retoma: bool,
    mut config: Configuracion<'_>,
) -> Resultado<Option<String>> {
    let receta = receta.into();
    // La primera conexión puede tardar más de lo que el reloj admite: insiste medio minuto.
    let mut intentos = 0;
    while let Err(e) = b.reservada().await {
        eprintln!("cuenta sin comprobar: {e}");
        intentos += 1;
        if intentos == 6 {
            // Sólo la cuenta dedicada puede retomar cierres sin haber verificado la reserva.
            if !retoma || reparto::activo() {
                return Err(e);
            }
            eprintln!("se retoma sólo para cerrar");
            config.hasta = Some(0);
            config.relevo = false;
            break;
        }
        tokio::time::sleep(RESPIRO).await;
    }
    let mut avisos = 0;
    loop {
        registro = vigilar(Arc::clone(&b), receta.clone(), registro, config).await?;
        if let Some(p) = &registro.diario.relevo {
            return Ok(Some(format!("RELEVO {p:?}")));
        }
        match despedir(b.as_ref()).await {
            Ok(None) => return Ok(None),
            // Lo suyo está a cero. Por algo de otro no se queda más de unos diez minutos.
            Ok(Some(e)) if avisos == 60 => return Ok(Some(e)),
            Ok(Some(e)) => {
                avisos += 1;
                eprintln!("a cero, pero {e}");
            }
            // Si la última mirada enseña algo, se vuelve a vigilar y se cierra. Nunca se va sin más.
            Err(e) => eprintln!("sin despedir: {e}"),
        }
        tokio::time::sleep(RESPIRO).await;
    }
}

/// Mira otra vez, ya parada. `Err`: puede quedar algo suyo. `Some`: lo suyo está a cero, pero hay algo de
/// otro o no se pudo mirar. Lo suyo se mira lo último.
async fn despedir<B: Bolsa>(b: &B) -> Resultado<Option<String>> {
    let aviso = b.reservada().await.err();
    if b.paradas().is_some_and(|p| !oido::abre(p).is_empty()) {
        return Err("quedan paradas".into());
    }
    if !b.abiertas().await?.is_empty() || !b.cuenta(true).await?.posiciones.is_empty() {
        return Err("quedan órdenes o posiciones".into());
    }
    Ok(aviso)
}

type Calculo = (Memoria, Resultado<Objetivo>);
type Marcas = [Option<Instant>; 5];
tokio::task_local!(static RED: std::cell::RefCell<Marcas>);
tokio::task_local!(static VENCE_LIBRO: Instant);

fn resumen(viajes: &mut Vec<Marcas>) -> String {
    let mut texto = format!("n={} nuevas=N/D mediana/peor_us", viajes.len());
    let nombres = ["precio", "salida", "red", "uso", "total"];
    for (i, nombre) in nombres.into_iter().enumerate() {
        let (a, b) = if i == 4 { (0, 4) } else { (i, i + 1) };
        let lapso = |v: &Marcas| Some((v[b]? - v[a]?).as_micros());
        let mut v: Vec<_> = viajes.iter().filter_map(lapso).collect();
        v.sort_unstable();
        let n = v.len();
        if let Some(peor) = v.last() {
            let mediana = (v[(n - 1) / 2] + v[n / 2]) as f64 / 2.0;
            texto.push_str(&format!(" {nombre}={mediana}/{peor}({n})"));
        } else {
            texto.push_str(&format!(" {nombre}=N/D"));
        }
    }
    viajes.clear();
    texto
}

/// Han llegado los tramos. Con ellos no hacen falta otros hasta la hora siguiente, si no ha empezado ya.
fn recibe_tramos(nuevas: Resultado<Tablas>, tramos: &mut Arc<Tablas>, pedir: &mut Option<Instant>) {
    let bien = nuevas.is_ok();
    cerrada::actualizar_tramos(tramos, nuevas);
    if bien && !tramos.is_empty() && pedir.is_some_and(|x| x > Instant::now()) {
        *pedir = None;
    }
}

struct Camino<'a, B> {
    b: &'a Arc<B>,
    config: Configuracion<'a>,
    guardado: Registro,
    envios: JoinSet<(Pedido, Resultado<Respuesta>, Marcas)>,
    tramo: Option<apunte::Tramo>,
    libros: Mapa<Cotizacion>,
    // Inicio monotónico y UTC de la lectura que alimenta también las reposiciones.
    lectura: (Instant, u64),
    precio: Option<Instant>,
    origen: Instant,
}

async fn vigilar<B: Bolsa>(
    b: Arc<B>,
    receta: impl Into<Receta>,
    mut registro: Registro,
    config: Configuracion<'_>,
) -> Resultado<Registro> {
    let mut receta = receta.into();
    let mut numero = 0;
    let cambios = config
        .cambia
        .filter(|_| !matches!(config.hasta, Some(0 | 1)));
    let recibe = registro.diario.recibido || registro.diario.relevo.is_some();
    // El mismo límite se aplica al objetivo y a las altas que esperan el guardado en Camino.
    let mut config = config;
    if config.relevo {
        config.recoge = 0;
    }
    let voz = receta.voz();
    while let Err(e) = b.datos(Dato::Hora).await {
        eprintln!("sin hora de Binance: {e}");
        tokio::time::sleep(RESPIRO).await;
    }
    b.apunta_comisiones().await;
    let contabilidad = b.comun();
    oido::abre(&contabilidad)
        .acta
        .iniciar(b.ahora(), config.bolsa);
    // Un número que se usó y no llegó al disco no se repite, aunque falle la primera lista de órdenes.
    registro.adoptar(&Abiertas::new(), b.ahora())?;
    let origen = Instant::now();
    let mut camino = Camino {
        b: &b,
        config,
        guardado: registro.clone(),
        envios: JoinSet::new(),
        tramo: None,
        libros: Mapa::new(),
        lectura: (origen, b.ahora()),
        precio: None,
        origen,
    };
    let mut motor = Motor::nuevo(registro, b.ahora());
    (motor.tamano, motor.freno) = (config.tamano, config.freno);
    motor.suelo = config.suelo;
    if config.tope.is_some() {
        motor.comun = b.comun();
        if receta.es_bolsa() {
            oido::abre(&motor.comun).aperturas = config.aperturas.cloned();
        }
    }
    motor.indice = usize::from(receta.es_bolsa());
    let minutos = std::env::var("TG_CARTERA_BOLSA_VUELVE").ok();
    motor.espera = espera_bolsa(receta.es_bolsa(), minutos.as_deref());
    motor.iniciar_paradas(b.as_ref(), receta.es_bolsa());
    let mut reloj = Reloj {
        periodo: periodo(receta.es_bolsa()),
        ..Default::default()
    };
    let mut calculos = JoinSet::<Calculo>::new();
    let mut indicadores = JoinSet::new();
    let mut contraste_previo = None;
    let mut marcas = JoinSet::new();
    let mut actualizar = Instant::now();
    let mut tablas = JoinSet::<Resultado<Tablas>>::new();
    // Cuándo hay que pedirlos: al cambiar la hora, y al minuto si no llegaron.
    let mut pedir_tramos = Some(Instant::now());
    // Sin tramos se reparte como con cinco veces: a los primeros se les espera, pero una vez y un segundo.
    let mut espera_tramos = true;
    let mut descartar_calculo = false;
    let mut memoria = Memoria::nueva(config.velas);
    let mut objetivo: Option<Objetivo> = None;
    let mut reglas: Mapa<Reglas> = Mapa::new();
    let mut sincronizar = Instant::now() + Duration::from_secs(60);
    let mut revisar = Instant::now();
    let mut reintentar = Instant::now();
    let mut consultar_abiertas = Instant::now();
    let mut iniciada = false;
    let mut contar = Instant::now();
    let mut tramos = Arc::default();
    let mut apuntes = JoinSet::<Resultado<()>>::new();
    // A cada contrato, una vez por hora
    let (mut palancas, mut pedidas) = (JoinSet::new(), BTreeSet::new());
    let detalle = (config.estado).with_file_name(if receta.es_bolsa() {
        "detalle_bolsa.jsonl"
    } else {
        "detalle.jsonl"
    });
    let mut hora_valida = true;
    let mut catalogo_valido = false;
    let cada = if receta.es_bolsa() { 250 } else { 1_000 };
    let mut libros_pendientes = JoinSet::new();
    let mut rellenos = JoinSet::<Resultado<()>>::new();
    // El minuto cuya primera foto no estaba entera, y si ya ha llegado lo que le faltaba
    let mut completar_minuto: Option<(u64, bool)> = None;
    let mut preparado = None;
    let mut pulso = tokio::time::interval(Duration::from_millis(cada));
    pulso.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut vuelta: Option<Instant> = None;
    let mut metas: Option<(u64, bool)> = None;
    let mut sin_cuenta = false;
    let (tx, mut avisos) = tokio::sync::mpsc::channel(256);
    let mut lector = JoinSet::new();
    let privado = b.canal().filter(|c| !c.solo_senal);
    let limites = config.tope.is_some()
        || privado.is_some()
        || std::env::var("TG_CARTERA_MUEVE").as_deref() == Ok("1");
    let prefijo = [PREFIJO, oido::PREFIJO_BOLSA][usize::from(receta.es_bolsa())];
    if privado.is_some() {
        lector.spawn(Arc::clone(&b).escuchar(tx));
    }
    let mut por_precio = config.por_precio().and_then(|_| b.canal());
    let mut aviso = abierta::Despertador::default();
    let (mut hora, mut viajes) = (b.ahora() / HORA_MS, Vec::new());
    #[cfg(test)]
    let anotar = std::env::var_os("TG_SIMULA_ORDENES").is_some();
    // Lo que contesta Binance se usa al momento. Da la línea que se ha quedado sin orden y puede reponerse ya
    macro_rules! acuse {
        ($fin:expr) => {
            'acuse: {
                let Ok((p, respuesta, mut marcas)) = $fin else {
                    oido::abre(&contabilidad).acta.acuse(
                        b.ahora(),
                        motor.indice,
                        &Err("interrumpido".into()),
                    );
                    eprintln!(
                        "se interrumpió un envío: se pregunta por todos los que estaban en camino"
                    );
                    motor.preguntar_todo(origen.elapsed().as_millis() as u64);
                    break 'acuse None;
                };
                if let Err(e) = &respuesta {
                    eprintln!("{} {}: {e}", p.simbolo, p.id);
                }
                if let Some((lado, cantidad)) = p.esperado {
                    println!(
                        "{voz}ORDEN {} {} {lado:?} {cantidad} {respuesta:?}",
                        b.ahora(),
                        p.simbolo
                    );
                }
                let termina = p.metodo == Metodo::Delete
                    && matches!(respuesta, Ok(Respuesta::Parte { sigue: false, .. }))
                    && motor
                        .seguimiento
                        .get(&p.id)
                        .is_some_and(|v| v.en_vuelo && v.quitar && v.envio == p.envio);
                if respuesta == Ok(Respuesta::Corregida) {
                    reloj.maximo = b.ahora();
                    camino.libros.clear();
                }
                motor.contrastar_cuenta |= privado.is_some() && motor.ronda.is_none();
                marcas[4] = Some(Instant::now());
                if p.metodo != Metodo::Get && marcas[2].is_some() {
                    viajes.push(marcas);
                }
                if p.metodo != Metodo::Get {
                    let sin_turno = Ok(Respuesta::SinTurno);
                    oido::abre(&contabilidad).acta.acuse(
                        b.ahora(),
                        motor.indice,
                        if marcas[2].is_none() {
                            &sin_turno
                        } else {
                            &respuesta
                        },
                    );
                }
                motor.respuesta(&p, respuesta, origen.elapsed().as_millis() as u64);
                // El mensaje pudo llegar antes del acuse del POST o del PUT.
                if motor.por_nota.is_some()
                    && motor.seguimiento.values().any(|v| {
                        v.entrada.is_some()
                            && v.quitar
                            && !v.en_vuelo
                            && v.paso == Paso::Esperar
                            && v.toca(b.ahora())
                    })
                {
                    let t = b.ahora();
                    let bajas = motor.programar(t, Vec::new(), true);
                    if !bajas.is_empty() {
                        camino.mandar(&mut motor, bajas, t).await;
                    }
                }
                if !termina || motor.seguimiento.contains_key(&p.id) {
                    break 'acuse None;
                }
                motor
                    .ronda
                    .as_ref()
                    .and_then(|r| r.nombres.binary_search(&p.simbolo).ok())
            }
        };
    }
    macro_rules! esperar {
        ($f:expr) => { esperar!(false, $f) };
        ($reponer:expr, $f:expr) => {{
            let mut tarea = std::pin::pin!($f);
            loop {
                let Some(i) = (tokio::select! {
                    biased;
                    Some(v) = avisos.recv() => motor.aviso(prefijo, &v).flatten(),
                    Some(Ok(r)) = motor.auxiliares.join_next() => { motor.acuse_parada(r, b.ahora()); continue; }
                    Some(fin) = camino.envios.join_next() => acuse!(fin),
                    listo = &mut tarea => break listo,
                }) else { continue };
                let mut lineas = vec![i];
                while let Ok(v) = avisos.try_recv() { lineas.extend(motor.aviso(prefijo, &v).flatten()); }
                while let Some(fin) = camino.envios.try_join_next() { lineas.extend(acuse!(fin)); }
                // Durante una lectura se recogen todos los acuses. La decisión usará la foto nueva.
                if !$reponer || cambios.is_some_and(|c| c.toca(b.ahora(), numero)) { continue; }
                let (t, d) = (b.ahora(), &motor.registro.diario);
                if !objetivo.as_ref().is_some_and(|o| o.vale(t) && o.abre(t) && !o.toca(t)) { continue }
                if t < reloj.maximo || Instant::now() >= revisar || Instant::now() >= sincronizar { continue }
                if !hora_valida || !catalogo_valido || !iniciada || !motor.ronda.as_ref().is_some_and(|r| r.vigente(t, &reglas))
                    || d.frenada || d.liquidando || d.dia != Some(dia_utc(t)) || motor.contrastar_cuenta
                    || motor.revisar_abiertas() || config.alto.exists() || config.hasta.is_some_and(|h| t >= h)
                    || camino.libros.is_empty() { continue; }
                let lote = camino.repuestas(&mut motor, lineas, t);
                #[cfg(test)]
                if anotar { b.mide(false, false, objetivo.as_ref(), &lote); }
                if !lote.is_empty() { camino.mandar(&mut motor, lote, t).await; }
            }
        }};
    }
    loop {
        let h = b.ahora() / HORA_MS;
        if h > hora {
            println!("{voz}CAMINO {hora} {}", resumen(&mut viajes));
            hora = h;
        }
        let vivo = objetivo.as_ref().and_then(|o| o.vivo.as_ref());
        let ahora = por_precio.map_or(0, |_| b.ahora());
        let abierto = vivo.filter(|v| v.abierta() && v.mirado / HORA_MS == ahora / HORA_MS);
        por_precio.inspect(|_| aviso.hora(ahora, abierto.is_some()));
        if por_precio.is_some() && abierto.is_some() {
            motor.por_nota.get_or_insert_with(Mapa::new);
        } else {
            motor.por_nota = None;
        }
        let atiende = por_precio.zip(abierto);
        let m = &mut memoria.bolsa.minutero;
        if let Some((canal, v)) = atiende {
            if let cerrada::Regla::Abierta(_, sabe) = &v.regla {
                aviso.prepara(canal, v, m, sabe);
            }
        }
        let precio = async {
            match atiende {
                Some((_, v)) => aviso.precio(v, m, ahora).await,
                None => None,
            }
        };
        let (tic, por_el_precio) = esperar!(true, async {
            tokio::select! {
                biased;
                t = pulso.tick() => (t, false),
                Some(()) = precio => (Instant::now(), true),
            }
        });
        if !por_el_precio && receta.es_bolsa() {
            // El siguiente pulso cae en un múltiplo del reloj de la plaza.
            let resto = cada - b.ahora() % cada;
            pulso.reset_at(Instant::now() + Duration::from_millis(resto));
        }
        if por_el_precio && atiende.is_some_and(|(_, v)| aviso.revisar(v, &mut motor, b.ahora())) {
            let t = b.ahora();
            let bajas = motor.programar(t, Vec::new(), true);
            if !bajas.is_empty() {
                camino.mandar(&mut motor, bajas, t).await;
            }
        }
        let despierta = !sin_cuenta && atiende.is_some_and(|(_, v)| aviso.turno(v, b.ahora()));
        if por_el_precio && !despierta {
            continue;
        }
        // Los contratos de bolsa se deciden al empezar cada minuto, o cada cuarto de minuto, y salir diez segundos tarde
        // cuesta entre un 3 y un 7 % de lo que se gana. En los primeros segundos, mientras toca decidir o hay algo en
        // camino, no se espera: cinco si se decide cada minuto, y los mismos en total si se decide más veces. El resto, pase
        // lo que pase, se mira cada tres segundos: el cupo de peticiones es de los dos motores. Decidiendo cada pocos segundos
        // se escuchan los precios, la cuenta y los libros donde se opera
        let t = b.ahora();
        let mut renovar = false;
        if let Some(p) = cambios.and_then(|c| c.tomar(t, numero)) {
            let previa = numero;
            numero = p.hecho.numero;
            motor.registro.diario.cambio = Some(p.hecho.clone());
            config.hasta = p.hasta;
            camino.config.hasta = p.hasta;
            vuelta = None;
            if let Receta::Bolsa(a) = &mut receta {
                let mas = !a.quita.is_subset(&p.ajustes.quita);
                motor.cambiar_ajustes(a, &p.ajustes);
                por_precio = b
                    .canal()
                    .filter(|_| config.cada_precio && a.semana.is_some() && a.en_uno.is_some());
                if p.solo_hora != Some(previa) || objetivo.is_none() {
                    motor.renovando = motor.ronda.is_some();
                    for (id, s) in &motor.registro.pendientes {
                        if a.quita.contains(s) {
                            if let Some(v) = motor.seguimiento.get_mut(id).filter(|v| !v.emergencia)
                            {
                                v.quitar = true;
                            }
                        }
                    }
                    aviso = Default::default();
                    metas = None;
                    reintentar = Instant::now();
                    descartar_calculo = !calculos.is_empty();
                    if let Some(o) = objetivo.as_ref().filter(|o| !o.recoge) {
                        renovar = o.vale(t)
                            && o.vivo.as_ref().is_some_and(|v| {
                                v.asia.is_some() == cerrada::mira_asia(a, o.ultima + HORA_MS)
                            });
                        if !renovar {
                            objetivo = None;
                        }
                    }
                    if let Some(c) = privado.filter(|_| mas) {
                        b.seguir_libros(c, &reglas.keys().cloned().collect::<Vec<_>>());
                    }
                }
            }
        }
        // Cada consulta tiene como máximo una tarea. Una espera no retiene las otras ni los cierres.
        if let Receta::Bolsa(ajustes) = &receta {
            if hora_valida && calculos.is_empty() && ajustes.semana.is_some() {
                if let Some(a) = &ajustes.aperturas {
                    memoria.bolsa.minutero.pide_cierres(&b, a);
                }
            }
        }
        let _ = indicadores.try_join_next();
        if limites && hora_valida && indicadores.is_empty() {
            let bolsa = Arc::clone(&b);
            indicadores.spawn(async move { bolsa.revisar_cupo(t).await });
        }
        if let Some(Ok(nuevas)) = tablas.try_join_next() {
            recibe_tramos(nuevas, &mut tramos, &mut pedir_tramos);
        }
        let vivo = objetivo.as_ref().and_then(|o| o.vivo.as_ref());
        let cada = vivo.map_or(receta.cada(), cerrada::Vivo::cada);
        let se_puede = || cada == 1_000 || b.canal().is_none_or(oido::Canal::se_puede);
        let toca = !sin_cuenta && objetivo.as_ref().is_some_and(|o| o.toca(t)) && se_puede();
        let minuto = cada == MINUTO_MS && vivo.is_some_and(cerrada::Vivo::abierta);
        let falta = MINUTO_MS - t % MINUTO_MS;
        let preparar = minuto
            && (750..=1250).contains(&falta)
            && preparado != Some(t / MINUTO_MS)
            && privado.is_some();
        if preparar {
            preparado = Some(t / MINUTO_MS);
            if let Some(c) = privado {
                oido::abre(&c.privada).preparar_minuto();
            }
            // Dejar margen a la cuenta, al reloj y al catálogo antes del corte.
            let cerca = Instant::now() + Duration::from_millis(4000);
            if sincronizar <= cerca {
                sincronizar = Instant::now();
            }
            if revisar <= cerca {
                revisar = Instant::now();
            }
        }
        let repasar = completar_minuto
            .is_some_and(|(m, llego)| m == t / MINUTO_MS && (llego || !rellenos.is_empty()))
            && !motor.contrastar_cuenta
            && !sin_cuenta;
        let prisa = t % cada < (cada / 12).max(1_000) && (!camino.envios.is_empty() || toca);
        let descanso = match (receta.es_bolsa(), prisa) {
            (true, _) if cada == 1_000 => b.canal().map_or(5_000, oido::Canal::cada),
            (true, false) => 3_000,
            (true, true) if cada < 15_000 => 900,
            _ => 0,
        };
        let tic = if cada == 1_000 { tic } else { Instant::now() };
        if !preparar
            && !repasar
            && !despierta
            && vuelta.is_some_and(|v| tic - v < Duration::from_millis(descanso))
        {
            continue;
        }
        vuelta = Some(tic);
        if let Some(fin) = calculos.try_join_next() {
            // Tampoco vuelve a leer lo guardado: si se interrumpió por eso, se interrumpiría siempre
            let (actualizada, resultado) = fin
                .unwrap_or_else(|_| (Memoria::default(), Err("se interrumpió el cálculo".into())));
            memoria = actualizada;
            match resultado {
                // Lo que se acaba de calcular ya no sirve: se está recogiendo
                _ if std::mem::take(&mut descartar_calculo)
                    || objetivo.as_ref().is_some_and(|o| o.recoge) => {}
                Ok(mut o) => {
                    println!("{voz}OBJETIVO {}", o.linea());
                    if !o.mapa.is_empty() {
                        let ruta = config.estado.with_file_name("mapa.html");
                        let texto = std::mem::take(&mut o.mapa);
                        tokio::task::spawn_blocking(move || {
                            if let Err(e) = write_atomic(&ruta, texto.as_bytes()) {
                                eprintln!("sin mapa: {e}");
                            }
                        });
                    }
                    if let Some(t) = &mut camino.tramo {
                        t.mira(&o);
                    }
                    oido::abre(&motor.comun).saltos.extend(o.saltos.clone());
                    objetivo = Some(o);
                }
                Err(e) => {
                    eprintln!("{voz}sin objetivo: {e}");
                    objetivo = None;
                    reintentar = Instant::now() + Duration::from_secs(60);
                }
            }
        }

        if Instant::now() >= sincronizar {
            let hora = esperar!(b.datos(Dato::Hora));
            if let Err(e) = &hora {
                eprintln!("sin hora de Binance: {e}");
            }
            hora_valida = hora.is_ok();
            sincronizar = Instant::now() + Duration::from_secs(if hora_valida { 60 } else { 5 });
        }
        let t = b.ahora();
        let avanza = reloj.observar(t);
        if hora_valida && avanza && reloj.nuevo_corte(t).is_some() {
            pedir_tramos = Some(Instant::now());
            pedidas.clear();
            objetivo = None;
            contar = Instant::now(); // la cuenta con la que se abre el reparto
            revisar = Instant::now();
            reintentar = Instant::now();
        }
        let hacen_falta = receta.es_bolsa() || config.tope.is_some();
        let toca = pedir_tramos.is_some_and(|x| Instant::now() >= x);
        if hacen_falta && hora_valida && tablas.is_empty() && toca {
            pedir_tramos = Some(Instant::now() + Duration::from_secs(60));
            let bolsa = Arc::clone(&b);
            tablas.spawn(async move { bolsa.tramos().await });
        }
        // Cerrar todo de golpe a la hora costó una noche entera de ganancias (26 de diciembre)
        let recoge = config.recoge * MINUTO_MS;
        if (config.hasta).is_some_and(|h| (h.saturating_sub(recoge)..h).contains(&t))
            && objetivo.as_ref().is_none_or(|o| !o.recoge || !o.vale(t))
        {
            println!("{voz}RECOGE {t}");
            objetivo = Some(Objetivo {
                ultima: corte_cada(reloj.periodo, t),
                bolsa: receta.es_bolsa(),
                recoge: true,
                ..Default::default()
            });
            motor.retirar();
        }
        if Instant::now() >= revisar {
            match esperar!(b.contratos()) {
                Ok(nuevas) => {
                    if objetivo
                        .as_ref()
                        .is_some_and(|o| o.pesos.keys().any(|s| !nuevas.contains_key(s)))
                    {
                        objetivo = None;
                    }
                    reglas = nuevas;
                    catalogo_valido = true;
                }
                Err(e) => {
                    eprintln!("catálogo no confirmado: {e}");
                    catalogo_valido = false;
                }
            }
            revisar = Instant::now() + Duration::from_secs(if catalogo_valido { 60 } else { 5 });
        }
        if (!iniciada || motor.revisar_abiertas()) && Instant::now() >= consultar_abiertas {
            motor.resueltas.clear();
            let previas = motor.por_contrastar();
            match esperar!(b.abiertas()) {
                Ok(abiertas) => match motor.confirmar_lista(&abiertas, b.ahora(), &previas) {
                    Ok(()) => iniciada = true,
                    Err(e) => {
                        eprintln!("órdenes sin conciliar: {e}");
                        iniciada = false;
                    }
                },
                Err(e) => {
                    eprintln!("órdenes sin conciliar: {e}");
                    iniciada = false;
                }
            }
            consultar_abiertas = Instant::now() + Duration::from_secs(5);
        }

        let _ = marcas.try_join_next();
        if !receta.es_bolsa()
            && hora_valida
            && catalogo_valido
            && marcas.is_empty()
            && Instant::now() >= actualizar
        {
            actualizar =
                Instant::now() + Duration::from_secs(if config.tope.is_some() { 15 } else { 30 });
            let bolsa = Arc::clone(&b);
            marcas.spawn(async move { bolsa.revisar_marcas().await });
        }
        let leer_libro =
            objetivo.as_ref().is_some_and(|o| !o.pesos.is_empty()) || motor.ronda.is_some();
        let pedido_libros = Instant::now();
        let inicio = b.ahora();
        // Sin poder leer la cuenta no se va a decidir nada: no se piden precios para tirarlos
        renovar &= objetivo
            .as_ref()
            .is_some_and(|o| !o.recoge && o.vivo.is_some());
        let mut toca = renovar
            || !motor.contrastar_cuenta
                && objetivo.as_ref().is_some_and(|o| o.toca(inicio))
                && se_puede();
        let con_indice = (objetivo.as_ref())
            .is_some_and(|o| o.vivo.as_ref().is_some_and(cerrada::Vivo::con_indice));
        let mut contrastar = motor.contrastar_cuenta;
        motor.resueltas.clear();
        while let Some(fin) = rellenos.try_join_next() {
            if let Ok(Err(e)) = &fin {
                eprintln!("BOLSA respaldo: {e}");
            }
            completar_minuto =
                (completar_minuto.filter(|_| matches!(fin, Ok(Ok(()))))).map(|(m, _)| (m, true));
        }
        // Con la cuenta por contrastar no se da por gastado: los que faltaban en la primera foto esperarían al otro minuto
        toca |= minuto && repasar && completar_minuto == Some((inicio / MINUTO_MS, true));
        let mut local = None;
        if minuto && (preparar || toca) && con_indice {
            if let Some((foto, falta)) = b.canal().and_then(oido::Canal::reciente) {
                let util = foto
                    .libros
                    .keys()
                    .any(|s| foto.precios.contains_key(s) && foto.indices.contains_key(s));
                if !repasar && falta.contains(&true) && rellenos.is_empty() {
                    let bolsa = Arc::clone(&b);
                    rellenos.spawn(async move {
                        let canal = bolsa.canal().ok_or_else(|| "sin canal".to_owned())?;
                        canal.completar(bolsa.as_ref(), falta).await
                    });
                }
                if toca && util {
                    if !rellenos.is_empty() {
                        completar_minuto = Some((inicio / MINUTO_MS, false));
                    }
                    local = Some(foto);
                }
            }
        }
        let _ = libros_pendientes.try_join_next();
        let locales = (minuto && toca && leer_libro)
            .then(|| b.libros_ahora())
            .flatten()
            .filter(|(v, _)| v.as_array().is_some_and(|l| !l.is_empty()));
        if matches!(locales, Some((_, true))) && libros_pendientes.is_empty() {
            let bolsa = Arc::clone(&b);
            libros_pendientes.spawn(async move {
                let _ = bolsa.datos(Dato::Libros).await;
            });
        }
        let piso = piso_para_contraste(
            motor.piso(),
            motor.registro.diario.liquidando
                || config.alto.exists()
                || config.hasta.is_some_and(|h| inicio >= h) && !config.relevo,
        );
        let estado = b.comun();
        let lectura = futures_util::future::join3(
            cuenta_con_marcas(b.as_ref(), &estado, contrastar, piso, &mut contraste_previo),
            async {
                if let Some((v, _)) = locales {
                    leer_libros(&v, inicio)
                } else if leer_libro {
                    (b.datos(Dato::Libros).await).and_then(|v| leer_libros(&v, inicio))
                } else {
                    Ok(Mapa::new())
                }
            },
            async {
                if toca {
                    if let Some(foto) = local {
                        Some(Ok(foto))
                    } else if minuto && con_indice && !rellenos.is_empty() {
                        Some(abierta::Mirada::al_completar(b.as_ref(), &mut rellenos).await)
                    } else {
                        Some(abierta::Mirada::pide(b.as_ref(), con_indice).await)
                    }
                } else {
                    None
                }
            },
        );
        let ((mut cuenta, alerta), libros, mirada) = esperar!(lectura);
        if alerta.is_some() {
            motor.marca_freno = alerta;
            contrastar = true;
            motor.contrastar_cuenta = true;
        }
        if let (Some(_), Ok(c)) = (privado, &cuenta) {
            let consultas = motor.consultas_previas(
                c,
                config.alto.exists()
                    || config.hasta.is_some_and(|h| b.ahora() >= h)
                    || motor.inicio_relevo.is_some(),
            );
            let leer = consultas.iter().map(|p| b.orden(p));
            let acuses = esperar!(futures_util::future::join_all(leer));
            for (p, a) in consultas.iter().zip(acuses) {
                motor.respuesta(p, a, origen.elapsed().as_millis() as u64);
            }
        }
        let mut ahora = b.ahora();
        let parar = config.alto.exists() || config.hasta.is_some_and(|h| ahora >= h);
        let vuelve = !parar
            && motor.toca_volver(ahora)
            && motor.a_cero(cuenta.as_ref().ok())
            && motor.limpia()
            && matches!(&cuenta, Ok(c) if !c.solo_cierre && !c.dobles && c.patrimonio > 0.);
        if vuelve {
            // También se adoptan las normales que no figuren en el diario.
            let libre = camino.envios.is_empty() && esperar!(b.reservada()).is_ok();
            iniciada &= libre;
            if iniciada {
                iniciada = match esperar!(b.abiertas()) {
                    Ok(abiertas) => motor.confirmar(&abiertas, b.ahora()).is_ok(),
                    Err(_) => false,
                };
            }
            motor.iniciar_paradas(b.as_ref(), true);
            motor.resueltas.clear();
            contrastar = true;
            motor.contrastar_cuenta = true;
            cuenta = esperar!(b.cuenta(true));
            ahora = b.ahora();
        }
        // Si los tramos llegaron durante la cuenta sirven ya para el primer reparto. Con algo abierto o pedido no se les
        // espera: puede que toque cerrarlo.
        let vacia = matches!(&cuenta, Ok(c) if c.posiciones.is_empty())
            && motor.registro.pendientes.is_empty();
        let primeros = std::mem::take(&mut espera_tramos) && vacia && !tablas.is_empty();
        let llegan = match primeros {
            true => {
                let un_segundo = Duration::from_secs(1);
                let espera = tokio::time::timeout(un_segundo, tablas.join_next());
                esperar!(espera).ok().flatten()
            }
            false => tablas.try_join_next(),
        };
        if let Some(Ok(nuevas)) = llegan {
            recibe_tramos(nuevas, &mut tramos, &mut pedir_tramos);
        }
        let muda = cuenta.as_ref().is_err_and(|e| falta_transporte(e));
        if let Some(canal) = privado.filter(|_| cuenta.is_err() && !muda) {
            // Un 408 posterior no debe rehabilitar una base que pudo discrepar.
            oido::abre(&canal.privada).invalidar_salida();
        }
        sin_cuenta = cuenta.is_err();
        let cuenta = match cuenta {
            Ok(c) if motor.cero_dudoso(&c) => {
                eprintln!("la cuenta dice cero dólares: se vuelve a leer");
                motor.contrastar_cuenta = true;
                None
            }
            // Se llenó algo o se pidió contrastar mientras se leía: esta cuenta puede ser de antes
            Ok(_) if !contrastar && motor.contrastar_cuenta => None,
            Ok(_) if contrastar && !motor.resueltas.is_empty() => None,
            Ok(mut c) if dia_utc(inicio) == dia_utc(ahora) => {
                motor.contrastar_cuenta = false;
                c.tramos = Arc::clone(&tramos);
                Some(c)
            }
            Ok(_) => None, // No usar una cuenta de ayer como saldo de medianoche.
            Err(e) => {
                eprintln!("sin lectura de cuenta: {e}");
                motor.contrastar_cuenta = true;
                None
            }
        };
        let libros = libros.unwrap_or_else(|e| {
            eprintln!("sin libro: {e}");
            Mapa::new()
        });
        // Si la cuenta quedó plana sólo en la relectura, falta aún el control de órdenes de la vuelta.
        if !vuelve && motor.toca_volver(ahora) {
            motor.registro.diario.vuelta = Some(Vuelta::Cerrando);
        }
        let confiable = iniciada
            && hora_valida
            && avanza
            && reloj.observar(ahora)
            && catalogo_valido
            && !motor.revisar_abiertas()
            && reloj.solicitado == Some(corte_cada(reloj.periodo, ahora));
        let conectado = privado.is_some_and(|p| p.privada.try_lock().is_ok_and(|v| v.vigente()));
        oido::abre(&estado).muestra(ahora, motor.indice, cuenta.as_ref(), conectado);
        if let Some(c) = &cuenta {
            if Instant::now() >= contar {
                contar = Instant::now() + Duration::from_secs(60);
                println!(
                    "{voz}CUENTA {ahora} patrimonio={:.4} posiciones={}",
                    c.patrimonio,
                    c.posiciones.len()
                );
                let detallar = camino.tramo.as_ref().is_none_or(|t| t.vencido(ahora));
                #[cfg(feature = "repaso-noche")]
                let detallar = detallar && !B::SOLO_MEMORIA;
                if detallar {
                    let en_camino = motor.registro.pendientes.values().cloned();
                    if let Some(t) = camino.tramo.replace(apunte::Tramo::nuevo(ahora, en_camino)) {
                        let (b, q) = (Arc::clone(&b), c.posiciones.clone());
                        apuntes.spawn(t.apuntar(b, ahora, q, detalle.clone(), apunte::PAUSA));
                    }
                }
            }
        }
        if let Some(fin) = apuntes.try_join_next() {
            if let Err(e) = fin.map_err(|e| e.to_string()).flatten() {
                eprintln!("reparto sin apuntar: {e}");
            }
        }
        let vivo = objetivo.as_ref().and_then(|o| o.vivo.as_ref());
        let _ = palancas.try_join_next();
        if let (Some(v), Some(c), false) = (vivo, &cuenta, parar) {
            let mut faltan = v.les_falta_palanca(c);
            faltan.retain(|s, _| palancas.is_empty() && pedidas.insert(s.clone()));
            if !faltan.is_empty() {
                let bolsa = Arc::clone(&b);
                palancas.spawn(async move { bolsa.sube_palancas(faltan).await });
            }
        }
        let activo = por_precio.filter(|_| vivo.is_some_and(cerrada::Vivo::abierta));
        let extra = despierta && !toca && confiable && vivo.is_some_and(|v| aviso.turno(v, ahora));
        aviso.pendiente &= !despierta;
        let mirada = mirada.or_else(|| activo.filter(|_| extra)?.mirada().map(Ok));
        if let Some(c) = cuenta.as_ref().filter(|_| activo.is_some()) {
            aviso.posiciones.clone_from(&c.posiciones);
        }
        camino.precio = None;
        if mirada.is_some() && cuenta.is_some() {
            completar_minuto.take_if(|(_, llego)| *llego);
        }
        // Sin saber lo que hay puesto no se cambia nada: a la vuelta siguiente se vuelve a mirar
        if renovar {
            // Selección nueva con las mismas series de precios.
            objetivo = None;
            if let (Receta::Bolsa(a), Some(Ok(v)), Some(c)) = (&receta, mirada, &cuenta) {
                let ultima = corte_cada(HORA_MS, inicio);
                let m = &mut memoria.bolsa;
                m.minutero.invalidar();
                let nuevo = cerrada::seleccion(ultima, a, c, &reglas, m, &libros)
                    .and_then(|s| cerrada::repartir(s, ultima, &v, inicio, c, &reglas, m));
                match nuevo {
                    Ok(o) => {
                        oido::abre(&motor.comun).saltos.extend(o.saltos.clone());
                        objetivo = Some(o);
                    }
                    Err(e) => eprintln!("BOLSA se vuelve a calcular: {e}"),
                }
            }
        } else if let (Some(o), Some(mirada), Some(c)) = (&mut objetivo, mirada, &cuenta) {
            match mirada {
                Ok(v) => {
                    let t = if extra { ahora } else { inicio };
                    o.al_minuto(&v, t, c, &reglas, &mut memoria.bolsa);
                    let leido = o.vivo.as_ref().is_some_and(|v| v.mirado == t);
                    camino.precio = aviso.causa.filter(|_| extra && leido);
                    if leido {
                        // Una foto parcial de otros contratos no rehabilita la meta vieja.
                        motor.nueva_nota(|s| {
                            v.precios.contains_key(s)
                                && v.indices.contains_key(s)
                                && v.libros.contains_key(s)
                                && o.pesos.contains_key(s)
                        });
                    }
                    activo.inspect(|_| aviso.decidio(extra));
                }
                Err(e) => eprintln!("{voz}sin precios: {e}"),
            }
        }
        // Otras metas sólo con otros precios, o cuando los que hay se hacen viejos: cada vez que se ponen, las órdenes se
        // pueden mover
        let va = (objetivo.as_ref()).and_then(|o| Some((o.vivo.as_ref()?.mirado, o.abre(ahora))));
        if va != metas {
            if let (Some((_, abre)), Some(o), Some(r), Some(c)) =
                (va, &objetivo, &mut motor.ronda, &cuenta)
            {
                let capital = o.dinero(c);
                if numero != 0 {
                    r.actualizar(o, c, &reglas);
                }
                r.mueve_con(&o.pesos, capital * motor.tamano, abre, o.vivo.as_ref());
                r.espera_ganar(&o.gana);
                r.suelta_ya(&o.ya);
                r.coge_una_vez(o, &mut motor.dicha);
                metas = va;
            }
        }
        let alto = config.alto.exists();
        let hasta = config
            .hasta
            .filter(|&h| ahora >= h || motor.inicio_relevo.is_some());
        let entrega = hasta.filter(|_| config.relevo && !alto);
        let parar = alto || hasta.is_some() && !config.relevo;
        let fin = parar && iniciada && motor.a_cero(cuenta.as_ref());
        if entrega.is_some() {
            objetivo = None;
        } else if parar {
            motor.inicio_relevo = None;
            motor.entrega = None;
            motor.registro.diario.relevo = None;
            motor.impedir_vuelta();
            if fin && (!motor.protege || motor.limpia()) {
                if recibe || config.relevo || !motor.registro.diario.sin_abrir.is_empty() {
                    motor.registro.diario.sin_abrir.clear();
                    motor.registro.diario.recibido = false;
                    motor.registro.guardar(config.estado)?;
                } else if motor.protege || motor.espera.is_some() {
                    let _ = motor.registro.guardar(config.estado);
                }
                // El cierre también cuesta. Ya está a cero: puede esperar a que quede sitio en el minuto. Si no, se va igual.
                if let Some(t) = camino.tramo {
                    let (b, nada) = (Arc::clone(&b), Mapa::new());
                    apuntes.spawn(t.apuntar(b, ahora, nada, detalle, Duration::ZERO));
                }
                let apunta = async { while apuntes.join_next().await.is_some() {} };
                let _ = tokio::time::timeout(Duration::from_secs(180), apunta).await;
                return Ok(motor.registro);
            }
            motor.registro.diario.liquidando = true;
        }
        let foto = Foto {
            ahora,
            cuenta: cuenta.as_ref(),
            objetivo: objetivo.as_ref(),
            reglas: &reglas,
            libros: &libros,
            referencia: config.referencia,
            confiable: confiable && !fin,
        };
        motor.cuidar(&b, &foto);
        let decision = motor.decidir(foto);
        if cuenta.is_some() && !motor.registro.diario.frenada {
            motor.marca_freno = None;
        }
        let salto = oido::abre(&motor.comun).salto(ahora);
        salto.inspect(|linea| println!("{linea}"));
        if let Some(c) = privado {
            let ronda: &[String] = motor.ronda.as_ref().map_or(&[], |r| &r.nombres);
            b.seguir_libros(c, ronda);
        }
        let decidida = decision.is_ok();
        let desde = entrega.map(|_| motor.plazo_entrega(ahora, cuenta.is_some()));
        let reloj_entrega = entrega.map(|_| {
            motor
                .inicio_relevo
                .map_or(ahora, |u| u.elapsed().as_millis() as u64)
        });
        let mut pedidos = motor.pedidos(decision, reloj_entrega);
        if let Some(c) = &cuenta {
            if (recibe || numero != 0) && confiable && !parar && motor.resueltas.is_empty() {
                if let Receta::Bolsa(a) = &receta {
                    // La selección nueva no recorta la foto. Salir incluso sin precios del modelo.
                    if c.posiciones.keys().any(|s| a.quita.contains(s)) {
                        let mut fuera = c.clone();
                        fuera.posiciones.retain(|s, _| a.quita.contains(s));
                        motor.liquidar(ahora, &fuera, &reglas, &mut pedidos)?;
                    }
                }
            }
            if desde.is_some() && !iniciada && decidida {
                motor.reducir_sin_lista(ahora, c, &reglas, &mut pedidos)?;
            }
            if let Some(h) = desde.filter(|_| {
                iniciada
                    && decidida
                    && (motor.inicio_relevo.is_none()
                        || !pedidos.iter().any(|p| p.no_abre() && p.esperado.is_some()))
            }) {
                match motor.entregar(&b, c, &reglas, h, &mut pedidos).await {
                    Ok(true)
                        if camino.envios.is_empty()
                            && b.ahora() >= ahora
                            && !config.alto.exists() =>
                    {
                        motor.registro.diario.sin_abrir.clear();
                        motor.registro.diario.relevo = Some(b.saldos(c)?);
                        motor.registro.guardar(config.estado)?;
                        return Ok(motor.registro);
                    }
                    Err(e) => eprintln!("{voz}relevo pendiente: {e}"),
                    _ => {}
                }
            }
        }
        if let Some(canal) = privado.filter(|_| muda && decidida) {
            motor.liquidar_por_canal(canal, ahora, &reglas, &mut pedidos)?;
        }
        motor.renovar(&b, ahora, fin);
        #[cfg(any(test, feature = "repaso-noche"))]
        b.mide(despierta, extra, objetivo.as_ref(), &pedidos);
        if motor.registro.diario.frenada {
            b.frenada();
        }
        camino.lectura = (pedido_libros, inicio);
        camino.libros = libros;
        camino
            .mandar_lote(&mut motor, pedidos, ahora, sin_cuenta)
            .await;
        let d = &motor.registro.diario;
        if let (true, Some(Vuelta::Usada), Some(x)) = (vuelve, d.vuelta, d.inicio) {
            println!("BOLSA VUELVE {ahora} patrimonio={x:.4}");
        }
        if d.frenada {
            // La vuelta necesita un cálculo posterior al freno, aunque no haya cambiado la hora.
            objetivo = None;
            metas = None;
            descartar_calculo = !calculos.is_empty();
        }

        let ultima = corte_cada(reloj.periodo, ahora);
        let hay = if receta.mira_la_cuenta() {
            cuenta
        } else {
            Some(Cuenta::default())
        };
        let hay = hay.filter(|_| {
            confiable
                && entrega.is_none()
                && calculos.is_empty()
                && Instant::now() >= reintentar
                && objetivo.as_ref().is_none_or(|o| o.ultima != ultima)
                && !motor.registro.diario.frenada
                && !motor.registro.diario.liquidando
        });
        if let Some(cuenta) = hay {
            let bolsa = Arc::clone(&b);
            let receta = receta.clone();
            let filtros = reglas.clone();
            let mut series = std::mem::take(&mut memoria);
            calculos.spawn(async move {
                let b = bolsa.as_ref();
                let resultado = (receta.calcular(b, &filtros, ultima, &cuenta, &mut series)).await;
                (series, resultado)
            });
        }
    }
}

impl<B: Bolsa> Camino<'_, B> {
    /// Las que ya han contestado se reponen juntas: el diario se escribe una vez, y no una por orden.
    fn repuestas(&self, motor: &mut Motor, lineas: Vec<usize>, ahora: u64) -> Vec<Pedido> {
        let mut lote = Vec::new();
        for i in lineas {
            if self.envios.len() + lote.len() >= motor.simultaneas() {
                break;
            }
            match motor.gestionar(ahora, &self.libros, false, Some(i)) {
                Ok(v) => lote.extend(v),
                Err(e) => {
                    eprintln!("sin reposición: {e}");
                    motor.registro.diario.liquidando = true;
                    break;
                }
            }
        }
        lote
    }

    async fn mandar(&mut self, motor: &mut Motor, pedidos: Vec<Pedido>, ahora: u64) {
        self.mandar_lote(motor, pedidos, ahora, false).await;
    }

    async fn mandar_lote(
        &mut self,
        motor: &mut Motor,
        pedidos: Vec<Pedido>,
        ahora: u64,
        sin_cuenta: bool,
    ) {
        let decision = Instant::now();
        let (cierres, altas): (Vec<_>, Vec<_>) = pedidos.into_iter().partition(Pedido::no_abre);
        {
            let mut comun = oido::abre(&motor.comun);
            if comun.empresas.is_some() && !comun.revision.ajena {
                comun.revision.recordar(&motor.registro, motor.indice);
            }
        }
        let (pedido, inicio) = self.lectura;
        let bolsa_horaria = motor.ronda.as_ref().is_some_and(|r| r.bolsa);
        let hasta = self
            .config
            .hasta
            .map(|h| h.saturating_sub(self.config.recoge * MINUTO_MS));
        let compartido = self.config.tope.map(|_| Arc::clone(&motor.comun));
        let marca_freno = motor.marca_freno;
        let exigir_reloj = compartido
            .as_ref()
            .is_some_and(|c| oido::abre(c).oscuras.is_some());
        let mut lanzar = |p: Pedido| {
            if let (Some(t), Some(_)) = (&mut self.tramo, p.esperado) {
                t.pide(&p.simbolo);
            }
            let bolsa = Arc::clone(self.b);
            let libro = self.libros.get(&p.simbolo).copied();
            let marcas = [self.precio, Some(decision), None, None, None];
            let comun = compartido.clone();
            let suyo = motor.registro.diario.seguros.get(&p.simbolo);
            let suyo = suyo.filter(|_| exigir_reloj);
            let cubierta = suyo.is_some_and(|a| a.cubre(p.abre_a(), ahora));
            let reloj = suyo.and_then(|a| a.vence_reloj);
            let alto = (!p.no_abre()).then(|| self.config.alto.to_owned());
            self.envios.spawn(RED.scope(marcas.into(), async move {
                let parado = alto.is_some_and(|ruta| ruta.exists());
                let respaldo = comun
                    .as_ref()
                    .is_none_or(|c| oido::abre(c).respalda(&p, bolsa.ahora()));
                let t = bolsa.ahora();
                let vigente = p.no_abre()
                    || (!exigir_reloj || cubierta || parada::margen(reloj))
                        && !parado
                        && hasta.is_none_or(|h| t < h)
                        && (!bolsa_horaria || t / MINUTO_MS == ahora / MINUTO_MS);
                // UTC puede retroceder durante la escritura del diario.
                let vence = libro.and_then(|c| {
                    let resto =
                        COTIZACION_VIEJA_MS.checked_sub(inicio.saturating_sub(c.hora_ms))?;
                    Some(pedido + Duration::from_millis(resto))
                });
                // La voz o el lado pudieron cambiar desde la decisión. GET y DELETE siguen.
                let seguro = !sin_cuenta
                    || matches!(p.metodo, Metodo::Get | Metodo::Delete)
                    || bolsa
                        .canal()
                        .is_some_and(|c| !c.solo_senal && oido::abre(&c.privada).admite_salida(&p));
                let respuesta =
                    if !seguro || !respaldo || !vigente || !p.puede_salir(ahora, t, libro) {
                        Ok(Respuesta::SinTurno)
                    } else if p.no_abre() && p.precio.is_none() {
                        if let Some(u) = marca_freno.filter(|_| p.esperado.is_some()) {
                            eprintln!(
                                "FRENO marca={u} cierre={} demora_ms={}",
                                p.simbolo,
                                t.saturating_sub(u)
                            );
                        }
                        bolsa.orden(&p).await
                    } else if let Some(fin) = vence.filter(|fin| Instant::now() <= *fin) {
                        VENCE_LIBRO.scope(fin, bolsa.orden(&p)).await
                    } else {
                        Ok(Respuesta::SinTurno)
                    };
                (p, respuesta, RED.with(|r| *r.borrow()))
            }));
        };
        cierres.into_iter().for_each(&mut lanzar);
        #[cfg(feature = "repaso-noche")]
        if B::SOLO_MEMORIA {
            altas.into_iter().for_each(lanzar);
            return;
        }
        if self.guardado != motor.registro {
            let (foto, ruta) = (motor.registro.clone(), self.config.estado.to_owned());
            let tarea = tokio::task::spawn_blocking(move || foto.guardar(&ruta).map(|_| foto));
            match tarea.await.map_err(|e| e.to_string()).flatten() {
                Ok(r) => self.guardado = r,
                Err(e) => {
                    eprintln!("{e}");
                    motor.impedir_vuelta();
                    motor.registro.diario.liquidando = true;
                    let t = self.origen.elapsed().as_millis() as u64;
                    for p in altas {
                        motor.respuesta(&p, Ok(Respuesta::SinTurno), t);
                        oido::abre(&self.b.comun()).acta.acuse(
                            ahora,
                            motor.indice,
                            &Ok(Respuesta::SinTurno),
                        );
                    }
                    return;
                }
            }
        }
        altas.into_iter().for_each(lanzar);
    }
}

#[cfg(any(test, feature = "repaso-noche"))]
fn tramos_simulados(
    nombres: impl IntoIterator<Item = String>,
    x: u8,
    techo: f64,
) -> Resultado<mantenimiento::Tablas> {
    let filas: Value = nombres
        .into_iter()
        .map(|s| {
            serde_json::json!({
                "symbol": s, "brackets": [{"notionalFloor": 0, "notionalCap": techo,
                "initialLeverage": x, "maintMarginRatio": 0.01, "cum": 0}]
            })
        })
        .collect();
    mantenimiento::leer(&filas.to_string())
}

#[cfg(any(test, feature = "repaso-noche"))]
mod simula;
#[cfg(feature = "repaso-noche")]
pub use simula::repasa_bolsa;

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;

    mod azar;
    mod cambios;
    mod camino;
    mod por_canal;
    mod proteccion;

    pub(super) fn respuesta_http(texto: String) -> (u16, String) {
        match texto.strip_prefix("HTTP400 ") {
            Some(s) => (400, s.into()),
            _ => (200, texto),
        }
    }

    const S: &str = "BTCUSDT";
    const T: u64 = 20_000 * MS_POR_DIA_UTC + 5 * HORA_MS;
    const INICIO: f64 = 1000.0;

    fn solo_btc() -> ReservaSeis {
        ReservaSeis(Some(Arc::new(BTreeSet::from([S.to_owned()]))))
    }

    #[test]
    fn reparto_catalogo_descarta_al_bot_y_contratos_no_aptos() {
        let info = json!({"symbols":[
            contrato(S, "0.001", "0.001", "0"),
            contrato("ETHUSDT", "0.001", "0.001", "0"),
            contrato("ARKUSDT", "3", "1", "3"),
        ]});
        let parcial = catalogo_para(&info, |s| s != "ETHUSDT").unwrap();
        assert_eq!(parcial.keys().collect::<Vec<_>>(), [S]);
        assert_eq!(catalogo_para(&info, |_| true).unwrap().len(), 2);
        assert!(catalogo_para(&info, |_| false).is_err());
    }

    #[test]
    fn reparto_ordenes_ignora_prefijo_de_seis_en_moneda_ajena() {
        let v = json!([
            {"symbol":S, "clientOrderId":"seis-v1-8"},
            {"symbol":"ETHUSDT", "clientOrderId":"seis-v1-8"},
            {"symbol":"FUERAUSDT", "clientOrderId":"manual"}
        ]);
        assert!(propias(&v).is_err());
        let dentro = solo_btc().ordenes(v).unwrap();
        assert_eq!(propias(&dentro).unwrap(), Abiertas::from([(8, S.into())]));
        assert_eq!(filas(&dentro).unwrap().len(), 1);
    }

    #[test]
    fn reparto_condicional_propia_sigue_impidiendo_el_arranque() {
        let r = solo_btc();
        let v = json!([{"symbol":"ETHUSDT","algoId":1},{"symbol":S,"algoId":2}]);
        assert_eq!(r.ordenes(v).unwrap(), json!([{"symbol":S,"algoId":2}]));
        assert!(r.ordenes(json!([{"algoId":3}])).is_err());
        assert!(r.ordenes(json!({})).is_err());
    }

    #[test]
    fn reparto_doble_ajena_no_liquida_y_se_conserva_el_patrimonio_comun() {
        let texto = json!({
            "assets":[{"asset":"USDT","walletBalance":"1660","unrealizedProfit":"-10"}],
            "positions":[
                {"symbol":S,"positionSide":"LONG","positionAmt":"0.2","unrealizedProfit":"0"},
                {"symbol":"ETHUSDT","positionSide":"LONG","positionAmt":"3","unrealizedProfit":"-8"},
                {"symbol":"ETHUSDT","positionSide":"SHORT","positionAmt":"-1","unrealizedProfit":"-2"}
            ]
        }).to_string();
        let c = leer_cuenta(&texto, &solo_btc(), false).unwrap();
        assert_eq!(c.patrimonio, 1650.0);
        assert!(!c.dobles);
        assert_eq!(c.posiciones, Mapa::from([(S.into(), 0.2)]));
        let entera = leer_cuenta(&texto, &ReservaSeis::default(), false).unwrap();
        assert!(entera.dobles && entera.posiciones.len() == 2);
        let mut m = motor();
        assert!(paso(&mut m, T, &c, None).is_empty());
        m.registro.diario.liquidando = true;
        let cierres = paso(&mut m, T + 1000, &c, None);
        assert_eq!(cierres.len(), 1);
        assert_eq!(cierres[0].simbolo, S);
        assert!(cierres[0].no_abre());
    }

    #[test]
    fn reparto_ajena_no_impide_el_fin() {
        let texto = r#"{"assets":[{"asset":"USDT","walletBalance":"100","unrealizedProfit":"0"}],
            "positions":[{"symbol":"ETHUSDT","positionSide":"LONG","positionAmt":"1","unrealizedProfit":"0"}]}"#;
        let c = leer_cuenta(texto, &solo_btc(), false).unwrap();
        assert!(motor().a_cero(Some(&c)));
        let entera = leer_cuenta(texto, &ReservaSeis::default(), false).unwrap();
        assert!(!motor().a_cero(Some(&entera)));
    }

    #[test]
    fn reparto_rechaza_seguimiento_y_cierre_fuera_de_la_reserva() {
        let reserva = solo_btc();
        for pedido in [
            Pedido::seguimiento("ETHUSDT", 1, false),
            Pedido::seguimiento("ETHUSDT", 1, true),
            Pedido::cierre("FUERAUSDT", 1.0, 2, None).unwrap(),
        ] {
            assert!(reserva.comprobar_pedido(&pedido).is_err());
            assert!(ReservaSeis::default().comprobar_pedido(&pedido).is_ok());
        }
        assert!(reserva.comprobar(S).is_ok());
    }

    #[test]
    fn reparto_verifica_el_simbolo_que_se_envia() {
        let reserva = solo_btc();
        let mut pedido = Pedido::seguimiento(S, 7, true);
        assert!(reserva.comprobar_pedido(&pedido).is_ok());
        pedido.consulta.push_str("&symbol=ETHUSDT");
        assert!(reserva.comprobar_pedido(&pedido).is_err());
        pedido.consulta = "symbol=ETHUSDT".into();
        assert!(reserva.comprobar_pedido(&pedido).is_err());
    }

    pub(super) fn reglas_prueba() -> Reglas {
        let f = Filtro::new(0.01, 0.001, 5.0);
        Reglas {
            limite: f,
            mercado: f,
            banda: (0.0, f64::INFINITY),
            alta: 0,
            entrega: u64::MAX,
            en_usdc: false,
        }
    }

    fn contratos() -> Mapa<Reglas> {
        Mapa::from([(S.into(), reglas_prueba())])
    }

    fn cuenta(posicion: f64, patrimonio: f64) -> Cuenta {
        let mut posiciones = Mapa::new();
        if posicion != 0.0 {
            posiciones.insert(S.into(), posicion);
        }
        Cuenta {
            patrimonio,
            posiciones,
            ..Default::default()
        }
    }

    fn objetivo() -> Objetivo {
        Objetivo {
            ultima: corte(T),
            pesos: Mapa::from([(S.into(), (0.1, 100.0))]),
            ..Default::default()
        }
    }

    /// El de los contratos de bolsa, que vale una hora. Con `pesos` vacío, el de cuando vuelve la bolsa.
    fn de_bolsa(pesos: Mapa<(f64, f64)>) -> Objetivo {
        Objetivo {
            ultima: corte_cada(HORA_MS, T),
            bolsa: true,
            pesos,
            ..Default::default()
        }
    }

    fn libro(t: u64) -> Mapa<Cotizacion> {
        Mapa::from([(
            S.into(),
            Cotizacion {
                compra: 100.0,
                venta: 101.0,
                hora_ms: t,
            },
        )])
    }

    fn motor() -> Motor {
        let mut m = Motor::nuevo(
            Registro {
                cuenta: "prueba".into(),
                diario: Diario::default(),
                siguiente: 7,
                pendientes: Abiertas::new(),
            },
            T,
        );
        m.contrastar_cuenta = false;
        m
    }

    /// Una para cada ensayo: dos a la vez en el mismo diario se quitan el temporal, y el que pierde liquida.
    fn carpeta_propia() -> PathBuf {
        let (yo, hilo) = (std::process::id(), std::thread::current().id());
        std::env::temp_dir().join(format!("cartera_seis_{yo}_{hilo:?}"))
    }

    fn paso(m: &mut Motor, t: u64, c: &Cuenta, o: Option<&Objetivo>) -> Vec<Pedido> {
        m.resueltas.clear(); // la cuenta se lee después
        decide(m, t, c, o)
    }

    fn decide(m: &mut Motor, t: u64, c: &Cuenta, o: Option<&Objetivo>) -> Vec<Pedido> {
        m.decidir(Foto {
            ahora: t,
            cuenta: Some(c),
            objetivo: o,
            reglas: &contratos(),
            libros: &libro(t),
            referencia: Some((dia_utc(T), INICIO)),
            confiable: true,
        })
        .unwrap()
    }

    fn primero(m: &mut Motor) -> Pedido {
        let mut p = paso(m, T, &cuenta(0.0, INICIO), Some(&objetivo()));
        assert_eq!(p.len(), 1);
        let p = p.remove(0);
        assert_eq!(p.metodo, Metodo::Post);
        assert!(p.consulta.contains("type=LIMIT&timeInForce=GTX"));
        p
    }

    fn cotiza(m: &mut Motor, ms: u64, precio: f64) -> Vec<Pedido> {
        let mut libros = libro(T + ms);
        libros.get_mut(S).unwrap().compra = precio;
        m.gestionar(T + ms, &libros, false, None).unwrap()
    }

    fn unico(pedidos: Vec<Pedido>, metodo: Metodo) -> Pedido {
        assert_eq!(pedidos.len(), 1, "{pedidos:?}");
        let p = pedidos.into_iter().next().unwrap();
        assert_eq!((p.metodo, p.id), (metodo, 7));
        p
    }

    fn acuse(
        p: &Pedido,
        estado: &str,
        precio: f64,
        total: f64,
        lleno: f64,
    ) -> Resultado<Respuesta> {
        let fila = json!({"symbol":S, "clientOrderId":"seis-v1-7", "orderId":12, "side":"BUY",
            "type":"LIMIT", "timeInForce":"GTX", "positionSide":"LONG", "status":estado,
            "price":precio.to_string(), "origQty":total.to_string(), "executedQty":lleno.to_string()});
        interpretar(p, 200, &fila.to_string())
    }

    fn cambio_en_vuelo() -> (Motor, Pedido) {
        let mut m = motor();
        oido::abre(&m.comun).cupo.mira(T, 0, std::iter::empty());
        let alta = primero(&mut m);
        m.respuesta(
            &alta,
            acuse(&alta, "PARTIALLY_FILLED", 100.0, 0.75, 0.15),
            220,
        );
        let r = m.ronda.as_mut().unwrap();
        r.contratos = Some(40);
        r.mesa.habilitar_movimientos();
        r.mesa.quiero(0, 0.65);
        let p = unico(cotiza(&mut m, 6_000, 100.25), Metodo::Put);
        (m, p)
    }

    #[test]
    fn mover_conserva_el_id_gasta_una_orden_y_respeta_el_freno_de_apertura() {
        let (m, p) = cambio_en_vuelo();
        assert_eq!(m.registro.siguiente, 8);
        assert_eq!(m.registro.pendientes, Abiertas::from([(7, S.into())]));
        assert_eq!(oido::abre(&m.comun).cupo.quedan(S, 40).abrir, 3);
        assert!(!p.no_abre() && !p.puede_salir(T, T + 5_001, Some(libro(T)[S])));
        let campos: BTreeSet<_> = p.consulta.split('&').collect();
        assert_eq!(
            campos,
            BTreeSet::from([
                "symbol=BTCUSDT",
                "origClientOrderId=seis-v1-7",
                "side=BUY",
                "quantity=0.650",
                "price=100.25"
            ])
        );
        let peticion = Peticion::privada(p.metodo, ORDEN, p.consulta.clone()).unwrap();
        assert_eq!((peticion.coste.peso, peticion.coste.ordenes), (0, 1));
        assert_eq!(peticion.prioridad, CallPriority::Alta);
        let cierre = Mandato::Mover {
            moneda: 0,
            id: 7,
            lado: Lado::Venta,
            cantidad: 0.3,
            precio: 100.255,
            solo_reduce: true,
        };
        let p = Pedido::de_mesa(S, cierre, Some(reglas_prueba())).unwrap();
        assert!(p.no_abre() && p.consulta.contains("price=100.26"));
        assert!(!p.consulta.contains("positionSide") && !p.consulta.contains("reduceOnly"));
    }

    #[test]
    fn lo_comprado_mas_lo_pendiente_no_supera_la_meta_si_se_llena_durante_el_viaje() {
        let (mut m, p) = cambio_en_vuelo();
        // Se sabían 0,15. Otros 0,20 se ejecutan antes de que entre el PUT.
        m.respuesta(&p, acuse(&p, "PARTIALLY_FILLED", 100.25, 0.65, 0.35), 6_220);
        let comprado = m.ronda.as_ref().unwrap().mesa.posicion(0);
        assert!((comprado - 0.35).abs() < 1e-9);
        assert!(cotiza(&mut m, 12_000, 100.25).is_empty());
        let otro = unico(cotiza(&mut m, 13_000, 100.50), Metodo::Put);
        let total = otro.esperado.unwrap().1;
        let pendiente = total - 0.35;
        assert!((pendiente - 0.30).abs() < 1e-9);
        assert!(comprado + pendiente <= 0.65 + 1e-9);
        // Si al siguiente PUT se le suma otra vez el parcial del viaje, quedarían 0,50 y se comprarían 0,85.
        m.respuesta(&otro, acuse(&otro, "CANCELED", 100.50, 0.65, 0.35), 13_220);
        let resto = cotiza(&mut m, 19_000, 100.50);
        assert_eq!(resto.len(), 1);
        assert_eq!(resto[0].metodo, Metodo::Post);
        assert!(0.35 + resto[0].esperado.unwrap().1 <= 0.65 + 1e-9);
    }

    #[test]
    fn un_put_interrumpido_no_puede_contestar_por_el_get_que_lo_sustituye() {
        let (mut m, p) = cambio_en_vuelo();
        m.preguntar_todo(6_100);
        let q = unico(cotiza(&mut m, 7_000, 100.25), Metodo::Get);
        m.respuesta(&p, acuse(&p, "PARTIALLY_FILLED", 100.25, 0.65, 0.20), 7_050);
        assert!(cotiza(&mut m, 12_000, 100.50).is_empty());
        m.respuesta(&q, acuse(&q, "FILLED", 100.25, 0.65, 0.65), 12_100);
        assert!(m.seguimiento.is_empty() && m.registro.pendientes.is_empty());
        assert!(cotiza(&mut m, 13_000, 100.50).is_empty());
    }

    #[test]
    fn si_el_put_confirma_el_total_lleno_termina_sin_otra_orden() {
        let (mut m, p) = cambio_en_vuelo();
        m.respuesta(&p, acuse(&p, "FILLED", 100.25, 0.65, 0.65), 6_220);
        assert!(m.seguimiento.is_empty() && m.registro.pendientes.is_empty());
        assert!(cotiza(&mut m, 12_000, 100.50).is_empty());
    }

    #[test]
    fn si_se_llena_entera_no_se_repone_y_el_acuse_tardio_no_la_resucita() {
        let (mut m, p) = cambio_en_vuelo();
        m.respuesta(&p, interpretar(&p, 400, r#"{"code":-2011}"#), 6_220);
        let q = unico(cotiza(&mut m, 7_500, 100.25), Metodo::Get);
        m.respuesta(&q, acuse(&q, "FILLED", 100.0, 0.75, 0.75), 7_720);
        m.respuesta(&p, acuse(&p, "PARTIALLY_FILLED", 100.25, 0.65, 0.35), 8_000);
        assert!(m.seguimiento.is_empty() && m.registro.pendientes.is_empty());
        assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.75);
        let pedidos = cotiza(&mut m, 12_000, 100.25);
        assert_eq!(pedidos.len(), 1);
        assert_eq!(pedidos[0].esperado, Some((Lado::Venta, 0.1)));
        assert!(pedidos[0].no_abre());
    }

    #[test]
    fn un_put_perdido_se_resuelve_con_el_precio_y_el_total_reales() {
        for aplicado in [false, true] {
            let (mut m, p) = cambio_en_vuelo();
            m.respuesta(&p, Err("sin respuesta".into()), 6_220);
            let q = unico(cotiza(&mut m, 7_500, 100.25), Metodo::Get);
            let (precio, total) = if aplicado {
                (100.25, 0.65)
            } else {
                (100.0, 0.75)
            };
            m.respuesta(
                &q,
                acuse(&q, "PARTIALLY_FILLED", precio, total, 0.35),
                7_720,
            );
            assert!((m.ronda.as_ref().unwrap().mesa.posicion(0) - 0.35).abs() < 1e-9);
            let sigue = cotiza(&mut m, 12_000, 100.25);
            if aplicado {
                assert!(sigue.is_empty());
            } else {
                assert_eq!(
                    unico(sigue, Metodo::Put).esperado,
                    Some((Lado::Compra, 0.65))
                );
            }
        }
    }

    #[test]
    fn un_rechazo_del_cambio_nunca_es_el_final_de_la_orden() {
        for codigo in [-2011, -2013, -5022, -5026, -5027, -5029] {
            let (mut m, p) = cambio_en_vuelo();
            let error = json!({"code":codigo}).to_string();
            m.respuesta(&p, interpretar(&p, 400, &error), 6_220);
            assert_eq!(oido::abre(&m.comun).cupo.quedan(S, 40).abrir, 3);
            let q = unico(cotiza(&mut m, 7_500, 100.25), Metodo::Get);
            assert!(cotiza(&mut m, 12_000, 100.50).is_empty());
            if codigo == -5022 {
                m.respuesta(&q, acuse(&q, "CANCELED", 100.0, 0.75, 0.35), 12_220);
                let siguiente = cotiza(&mut m, 13_000, 100.25);
                assert_eq!(siguiente[0].esperado, Some((Lado::Compra, 0.3)));
                assert_eq!(siguiente[0].id, 8);
            } else {
                m.respuesta(&q, acuse(&q, "PARTIALLY_FILLED", 100.0, 0.75, 0.35), 12_220);
                let siguiente = cotiza(&mut m, 13_000, 100.50);
                assert!(siguiente
                    .iter()
                    .all(|p| p.id == 7 && p.metodo != Metodo::Post));
                assert_eq!(m.registro.pendientes.len(), 1);
                if codigo == -5026 {
                    unico(siguiente, Metodo::Delete);
                }
            }
        }
    }

    #[test]
    fn quitar_durante_el_cambio_espera_el_acuse_o_la_consulta() {
        for perdida in [false, true] {
            let (mut m, p) = cambio_en_vuelo();
            assert!(m
                .gestionar(T + 6_100, &libro(T + 6_100), true, None)
                .unwrap()
                .is_empty());
            if perdida {
                m.respuesta(&p, Err("sin respuesta".into()), 6_220);
                let q = unico(cotiza(&mut m, 7_500, 100.25), Metodo::Get);
                m.respuesta(&q, acuse(&q, "PARTIALLY_FILLED", 100.25, 0.65, 0.35), 7_720);
            } else {
                m.respuesta(&p, acuse(&p, "PARTIALLY_FILLED", 100.25, 0.65, 0.35), 6_220);
            }
            let quita = unico(cotiza(&mut m, 8_000, 100.25), Metodo::Delete);
            m.respuesta(&quita, acuse(&quita, "CANCELED", 100.25, 0.65, 0.35), 8_220);
            assert!(m.seguimiento.is_empty() && m.registro.pendientes.is_empty());
        }
    }

    #[test]
    fn con_parcial_y_sin_cupo_se_quita_la_vieja_si_su_resto_excede_la_meta() {
        let (mut m, p) = cambio_en_vuelo();
        m.respuesta(&p, Err("se perdió el cambio".into()), 6_220);
        let q = unico(cotiza(&mut m, 7_500, 100.25), Metodo::Get);
        m.respuesta(&q, acuse(&q, "PARTIALLY_FILLED", 100.0, 0.75, 0.35), 7_720);
        m.ronda.as_mut().unwrap().contratos = Some(60);
        // Sin la comprobación de que cabe, se dejarían vivas 0,40. Con 0,35 compradas son 0,75 para una meta de 0,65.
        let pedidos = cotiza(&mut m, 8_000, 100.0);
        let expuesta = m.ronda.as_ref().unwrap().mesa.posicion(0) + (0.75 - 0.35);
        assert!(
            matches!(pedidos.as_slice(), [p] if p.metodo == Metodo::Delete && p.id == 7),
            "sin retirada se comprarían {expuesta} para una meta de 0,65"
        );
        assert!(
            !m.ronda.as_ref().unwrap().mesa.quieta(),
            "hasta que conteste el DELETE"
        );
    }

    #[test]
    fn un_put_ausente_exige_contrastar_abiertas_y_cuenta() {
        let (mut m, p) = cambio_en_vuelo();
        m.respuesta(&p, interpretar(&p, 400, r#"{"code":-2013}"#), 6_220);
        for ms in [11_000, 16_220] {
            let q = unico(cotiza(&mut m, ms, 100.25), Metodo::Get);
            m.respuesta(&q, interpretar(&q, 400, r#"{"code":-2013}"#), ms);
            assert_eq!(m.revisar_abiertas(), ms == 16_220);
        }
        assert!(cotiza(&mut m, 17_000, 100.25).is_empty());
        m.confirmar(&Abiertas::new(), T + 17_000).unwrap();
        assert!(m.contrastar_cuenta && m.registro.pendientes.is_empty());
        assert!(paso(&mut m, T + 18_000, &cuenta(0.15, INICIO), Some(&objetivo())).is_empty());
    }

    #[test]
    fn un_acuse_incompleto_o_de_otro_lado_no_confirma_el_cambio() {
        let (mut m, p) = cambio_en_vuelo();
        for atributo in ["price", "origQty", "side", "positionSide", "clientOrderId"] {
            let mut fila = json!({"symbol":S, "clientOrderId":"seis-v1-7", "orderId":12,
                "side":"BUY", "positionSide":"LONG", "price":"100.25", "type":"LIMIT",
                "timeInForce":"GTX", "status":"PARTIALLY_FILLED", "origQty":"0.65","executedQty":"0.35"});
            fila[atributo] = json!(match atributo {
                "side" => "SELL",
                "positionSide" => "SHORT",
                "origQty" => "0.75",
                _ => "",
            });
            assert!(
                interpretar(&p, 200, &fila.to_string()).is_err(),
                "{atributo}"
            );
        }
        m.respuesta(&p, Err("dudosa".into()), 6_220);
        let q = unico(cotiza(&mut m, 7_500, 100.25), Metodo::Get);
        assert!(acuse(&q, "PARTIALLY_FILLED", 0.0, 0.65, 0.35).is_err());
    }

    #[test]
    fn cuarenta_cierres_antes_de_las_consultas() {
        let mut m = motor();
        m.registro.diario.dia = Some(dia_utc(T));
        m.registro.diario.frenada = true;
        m.registro.diario.liquidando = true;
        let mut c = cuenta(0., INICIO);
        let mut reglas = contratos();
        for i in 0..40 {
            let s = format!("X{i:02}USDT");
            c.posiciones.insert(s.clone(), 0.5);
            reglas.insert(s, reglas_prueba());
        }
        for id in 100..116 {
            m.registro.pendientes.insert(id, format!("Y{id}USDT"));
            m.seguimiento.insert(id, Seguimiento::nuevo(T, false, None));
        }
        let mut vistos = BTreeSet::new();
        for n in [0, 16, 16, 8] {
            let pedidos = m
                .decidir(Foto {
                    ahora: T + 5000,
                    cuenta: Some(&c),
                    objetivo: None,
                    reglas: &reglas,
                    libros: &libro(T + 5000),
                    referencia: Some((dia_utc(T), INICIO)),
                    confiable: true,
                })
                .unwrap();
            assert_eq!(pedidos.len(), n);
            for p in pedidos.iter().take(n) {
                assert_eq!(p.metodo, Metodo::Post);
                assert!(p.no_abre() && vistos.insert(p.simbolo.clone()));
                c.posiciones.remove(&p.simbolo);
                m.olvidar(p.id);
            }
            if n == 0 {
                assert!(pedidos.is_empty());
                m.preguntar_todo(5000);
            }
        }
        assert_eq!(vistos.len(), 40);
    }

    #[test]
    fn sin_sitio_para_enviar_el_cambio_conserva_la_orden_y_su_cupo() {
        let mut m = motor();
        let alta = primero(&mut m);
        m.respuesta(&alta, acuse(&alta, "NEW", 100.0, 0.75, 0.0), 220);
        m.ronda.as_mut().unwrap().mesa.habilitar_movimientos();
        for id in 20..20 + MAX_ENVIOS as u64 {
            m.seguimiento.insert(id, Seguimiento::nuevo(T, false, None));
        }
        assert!(cotiza(&mut m, 6_000, 100.25).is_empty());
        assert_eq!(oido::abre(&m.comun).cupo.quedan(S, 40).abrir, 4);
        assert!(!m.ronda.as_ref().unwrap().mesa.quieta());
        m.seguimiento.remove(&20);
        unico(cotiza(&mut m, 12_000, 100.25), Metodo::Put);
    }

    #[test]
    fn el_filtro_local_retira_la_viva_sin_olvidarla() {
        let mut m = motor();
        let p = primero(&mut m);
        m.respuesta(&p, acuse(&p, "NEW", 100.0, 0.75, 0.0), 220);
        let r = m.ronda.as_mut().unwrap();
        r.mesa.habilitar_movimientos();
        r.filtros[0].limite.max_price = 100.0;
        unico(cotiza(&mut m, 6_000, 100.25), Metodo::Delete);
        assert_eq!(m.registro.pendientes[&7], S);
        assert!(!m.ronda.as_ref().unwrap().mesa.quieta());
    }

    #[test]
    fn el_put_que_no_salio_no_gasta_cupo_ni_borra_la_viva() {
        let (mut m, p) = cambio_en_vuelo();
        m.respuesta(&p, Ok(Respuesta::SinTurno), 6_220);
        assert_eq!(oido::abre(&m.comun).cupo.quedan(S, 40).abrir, 4);
        assert!(!m.ronda.as_ref().unwrap().mesa.quieta());
        unico(cotiza(&mut m, 7_500, 100.25), Metodo::Get);
    }

    #[test]
    fn solo_se_estrena_sin_diario_y_con_la_cuenta_para_la_cartera() {
        for caso in 0..8 {
            let [con_el_bot, retoma, reanuda] = [1, 2, 4].map(|bit| caso & bit != 0);
            assert_eq!(es_estreno(con_el_bot, retoma, reanuda), caso == 0);
        }
    }

    #[test]
    fn estreno_no_adopta_posiciones_ni_ordenes_aunque_el_prefijo_coincida() {
        let vacia = json!([]);
        let mut foto = json!({"canTrade":true, "positions":[
            {"symbol":S, "isolated":false, "positionAmt":"0"}]});
        let limpia = |v: &Value| Testnet::estreno(v, &vacia, &vacia).is_ok();
        assert!(limpia(&foto));
        let vieja = json!([{"symbol":S,"clientOrderId":"seis-v1-7"}]);
        assert!(Testnet::estreno(&foto, &vieja, &vacia).is_err());
        assert!(Testnet::estreno(&foto, &vacia, &vieja).is_err());
        foto["positions"][0]["positionAmt"] = json!("-0.01");
        assert!(!limpia(&foto));
        foto["positions"][0]["positionAmt"] = json!("0");
        for aislado in [Value::Null, json!(true)] {
            foto["positions"][0]["isolated"] = aislado;
            assert!(!limpia(&foto));
        }
        foto["positions"][0]["isolated"] = json!(false);
        foto["canTrade"] = json!(false);
        assert!(!limpia(&foto));
    }

    #[tokio::test]
    async fn estreno_lee_dos_lados_y_no_puede_escribir_modos() {
        let mut b = Testnet::nueva("simulada", "simulado").unwrap();
        b.respuestas = Some(Mutex::default());
        let cola = b.respuestas.as_ref().unwrap();
        for doble in [json!(true), json!(false), Value::Null, json!("true")] {
            let cuerpo = json!({"dualSidePosition": doble}).to_string();
            oido::abre(cola).push_back((Metodo::Get, MODO, Ok(cuerpo)));
            assert_eq!(b.dos_lados().await.is_ok(), doble == true);
            assert!(oido::abre(cola).is_empty());
        }
        for ruta in [MODO, "/fapi/v1/marginType", "/fapi/v1/multiAssetsMargin"] {
            assert!(Peticion::privada(Metodo::Post, ruta, String::new()).is_err());
        }
    }

    #[test]
    fn el_estreno_mira_tambien_la_ultima_posicion_manual() {
        let vacia = json!([]);
        let mut foto = json!({"canTrade":true,"positions":[
            {"symbol":S,"isolated":false,"positionAmt":"0"},
            {"symbol":"TSLAUSDT","isolated":false,"positionAmt":"0.01"}]});
        assert_eq!(
            Testnet::estreno(&foto, &vacia, &vacia).unwrap_err(),
            "hay margen aislado, desconocido o una posición previa"
        );
        foto["positions"][1]["positionAmt"] = json!("0");
        assert!(Testnet::estreno(&foto, &vacia, &vacia).is_ok());
        foto["positions"] = vacia.clone();
        assert!(Testnet::estreno(&foto, &vacia, &vacia).is_err());
    }

    #[test]
    fn dos_motores_en_una_cuenta_y_cada_uno_ve_lo_suyo() {
        let uno = Testnet::nueva("clave", "secreto").unwrap();
        assert!(uno.es_suyo("TSLAUSDT").unwrap(), "solo, todo es suyo");
        let (monedas, bolsa) = uno.en_dos().unwrap();
        assert!(Arc::ptr_eq(&monedas.gobernador, &bolsa.gobernador));
        assert!(
            monedas.separa(ABIERTAS, "[]").is_err(),
            "sin catálogo no se sabe"
        );
        for b in [&monedas, &bolsa] {
            b.de_bolsa.set(BTreeSet::from(["TSLAUSDT".into()])).unwrap();
        }
        let ordenes = r#"[{"symbol":"BTCUSDT","clientOrderId":"seis-v1-8"},
            {"symbol":"TSLAUSDT","clientOrderId":"bolsa-v1-8"}]"#;
        let foto = r#"{"assets":[{"asset":"USDT","walletBalance":"1000","unrealizedProfit":"0"}],
            "positions":[
                {"symbol":"BTCUSDT","positionSide":"LONG","positionAmt":"0.9","unrealizedProfit":"0"},
                {"symbol":"TSLAUSDT","positionSide":"SHORT","positionAmt":"-3","unrealizedProfit":"0"}]}"#;
        for (b, s, q) in [(&monedas, S, 0.9), (&bolsa, "TSLAUSDT", -3.0)] {
            let suyas = propias(&b.separa(ABIERTAS, ordenes).unwrap()).unwrap();
            assert_eq!(suyas, Abiertas::from([(8, s.into())]));
            let foto = b.separa(CUENTA, foto).unwrap().to_string();
            let c = leer_cuenta(&foto, &ReservaSeis::default(), false).unwrap();
            assert_eq!(
                (c.patrimonio, c.posiciones),
                (1000.0, Mapa::from([(s.into(), q)]))
            );
        }
    }

    #[test]
    fn la_orden_de_un_contrato_de_bolsa_va_pegada_aunque_el_oscilador_diga_que_no() {
        // Cuarenta minutos quieta y un salto hacia arriba: para comprar, el oscilador pide esperar fuera
        let libro = |i: u64| {
            let compra = if i < 2399 { 100.0 } else { 100.4 };
            let c = Cotizacion {
                compra,
                venta: compra + 0.01,
                hora_ms: T + i * 1000,
            };
            Mapa::from([(S.into(), c)])
        };
        let pone = |o: &Objetivo| {
            let mut r = Ronda::nueva(o, &cuenta(0.0, INICIO), &contratos(), 7, 1.0).unwrap();
            let mut distancias = Mapa::new();
            for i in 0..2399 {
                r.segundo(T + i * 1000, &libro(i), &mut distancias, true, None);
            }
            let m = r.segundo(T + 2_399_000, &libro(2399), &mut distancias, false, None);
            m.into_iter().map(clave).count()
        };
        assert_eq!(pone(&objetivo()), 0);
        assert_eq!(pone(&de_bolsa(objetivo().pesos)), 1);
    }

    /// El mercado se va para arriba y hay un corto. El oscilador pide esperar a que vuelva, y si no vuelve el corto llega
    /// a la hora puesto y perdiendo. Al recoger se compra ya, pegado al mejor precio, y sólo lo que hay.
    #[test]
    fn al_recoger_no_se_espera_a_que_el_mercado_se_de_la_vuelta() {
        let quiere = |o: &Objetivo, hay: f64, compra: f64| {
            let mut r = Ronda::nueva(o, &cuenta(hay, INICIO), &contratos(), 7, 1.0).unwrap();
            let mut distancias = Mapa::new();
            (0..2399).for_each(|i| {
                let d: &mut Distancia = distancias.entry(S.into()).or_default();
                d.observa(T + i * 1000, 100.0);
            });
            let hora_ms = T + 2_399_000;
            let c = Cotizacion {
                compra,
                venta: compra + 0.01,
                hora_ms,
            };
            r.segundo(
                hora_ms,
                &Mapa::from([(S.into(), c)]),
                &mut distancias,
                false,
                None,
            )
        };
        let nada = Objetivo {
            ultima: corte(T),
            pesos: Mapa::from([(S.into(), (0.0, 100.0))]),
            ..Default::default()
        };
        let recoge = Objetivo {
            ultima: corte(T),
            recoge: true,
            ..Default::default()
        };
        for (hay, compra, lado, precio) in [
            (-0.9, 100.4, Lado::Compra, 100.4),
            (0.9, 99.6, Lado::Venta, 99.61),
        ] {
            assert!(quiere(&nada, hay, compra).is_empty(), "el oscilador espera");
            let v = quiere(&recoge, hay, compra);
            assert!(
                matches!(v[..], [Mandato::Poner { lado: l, cantidad: 0.9, precio: p, solo_reduce: true, .. }]
                    if l == lado && p == precio),
                "{v:?}"
            );
        }
    }

    /// El caso que debe fallar: al recoger, una pata sale y la otra se queda sola hasta la hora. Sale lo de los modelos, y la
    /// pareja se queda entera hasta que se cruza.
    #[test]
    fn al_recoger_ninguna_pareja_se_queda_con_una_pata() {
        const G: &str = "BTC~USDT";
        let reglas = Mapa::from([(S.into(), reglas_prueba()), (G.into(), reglas_prueba())]);
        let mut l = libro(T);
        l.insert(G.into(), l[S]);
        let recoge = Objetivo {
            ultima: corte(T),
            recoge: true,
            ..Default::default()
        };
        // En la moneda hay tres vendidos de la pareja y medio comprado de los modelos
        let mut c = cuenta(-2.5, INICIO);
        c.posiciones.insert(G.into(), 3.0);
        let mut r = Ronda::nueva(&recoge, &c, &reglas, 7, 1.0).unwrap();
        let v = r.segundo(T, &l, &mut Mapa::new(), false, None);
        assert!(
            matches!(v[..], [Mandato::Poner { moneda, lado: Lado::Venta, cantidad: 0.5, .. }]
                if r.nombres[moneda] == S),
            "{v:?}"
        );
    }

    /// El caso que debe fallar: con el precio subiendo cada segundo, la orden que recoge se quita y se pone diez veces por
    /// minuto.
    #[test]
    fn al_recoger_la_orden_se_mueve_cuatro_veces_por_minuto() {
        let recoge = Objetivo {
            ultima: corte(T),
            recoge: true,
            ..Default::default()
        };
        let mut r = Ronda::nueva(&recoge, &cuenta(-0.9, INICIO), &contratos(), 7, 1.0).unwrap();
        let (mut distancias, mut puestas) = (Mapa::new(), 0);
        for i in 0..60 {
            let hora_ms = T + i * 1000;
            let compra = 100.0 + 0.01 * i as f64;
            let c = Cotizacion {
                compra,
                venta: compra + 0.01,
                hora_ms,
            };
            let precios = Mapa::from([(S.into(), c)]);
            for m in r.segundo(hora_ms, &precios, &mut distancias, false, None) {
                let (Mandato::Poner { id, .. } | Mandato::Quitar { id, .. }) = m else {
                    panic!("{m:?}")
                };
                let pone = matches!(m, Mandato::Poner { .. });
                r.mesa.parte(0, id, 0.0, pone);
                puestas += u32::from(pone);
            }
        }
        assert_eq!(puestas, 4);
    }

    #[test]
    fn familias_rechaza_signos_solos_y_repetidos() {
        let lee = |miembros: Value| {
            let f = json!({"nombre":"X","motivo":"mismo valor","miembros":miembros});
            Familias::lee(json!({"familias":[f]}).to_string().as_bytes()).is_some()
        };
        assert!(lee(json!([["AUSDT", 1], ["BUSDT", -1]])));
        for mal in [
            json!([["AUSDT", 1]]),
            json!([["AUSDT", 1], ["BUSDT", 2]]),
            json!([["AUSDT", 1], ["AUSDT", -1]]),
            json!([["AUSDT", 1], ["bUSDT", 1]]),
        ] {
            assert!(!lee(mal));
        }
        assert!(Familias::lee(b"{").is_none());
        assert!(familias(None, None, None).unwrap().is_none());
        assert!(familias(None, Some("sola".into()), Some(1.12)).is_err());
    }

    /// El caso que debe fallar: se pide lo aprendido y se arranca con la fórmula sin decir nada, porque el archivo es otro,
    /// está a medias, falta, o sólo se dio una de las dos cosas.
    #[test]
    fn lo_aprendido_tiene_que_ser_lo_firmado() {
        // Un árbol de una sola hoja, que no espera que vuelva nada
        let mut bueno = [0; 52];
        bueno[..6].copy_from_slice(b"BOLSA1");
        (bueno[8], bueno[28], bueno[32], bueno[36]) = (12, 1, 1, 255);
        let ruta = std::env::temp_dir().join(format!("aprendido_{}.bin", std::process::id()));
        let pide = |firmada: Option<&str>, esta: bool| {
            aprendido(
                esta.then(|| ruta.clone().into()),
                firmada.map(OsString::from),
            )
        };
        let huella = crate::model_manifest::sha256_hex;
        std::fs::write(&ruta, &bueno[..51]).unwrap();
        let a_medias = pide(Some(&huella(&bueno[..51])), true).unwrap_err();
        std::fs::write(&ruta, bueno).unwrap();
        let suya = huella(&bueno);
        assert!(pide(Some(&suya), true).unwrap().is_some() && pide(None, false).unwrap().is_none());
        let (otra, sola) = (pide(Some("ab"), true), pide(None, true));
        let sin_archivo = pide(Some(&suya), false).unwrap_err();
        std::fs::remove_file(&ruta).unwrap();
        assert!(otra.unwrap_err().contains("no es lo firmado") && a_medias.contains("dañado"));
        assert!(sola.unwrap_err() == sin_archivo && sin_archivo.contains("con su huella"));
        assert!(pide(Some(&suya), true).is_err());
    }

    /// El caso que debe fallar, de Codex: la cuenta ya sabe que se vendió una parte, la mesa no, y lo demás se vende antes de
    /// que llegue la retirada. Se volvía a comprar.
    #[test]
    fn no_recompra_si_lo_que_espera_ganar_acaba_de_llenarse() {
        let mut m = motor();
        let mut o = de_bolsa(objetivo().pesos);
        // Una unidad a 100 de una cuenta de 1.000. Con +1 pb se mantiene, pero no se entra.
        o.gana.insert(S.into(), 12e-4);
        let venta = paso(&mut m, T, &cuenta(1.0, INICIO), Some(&o)).remove(0);
        assert_eq!(venta.esperado, Some((Lado::Venta, 1.0)));
        assert!(venta.no_abre());
        let parte = |llenado, sigue| Ok(Respuesta::Parte { llenado, sigue });
        m.respuesta(&venta, parte(0.0, true), 100);
        o.pesos.get_mut(S).unwrap().0 = 0.04;
        let r = m.ronda.as_mut().unwrap();
        r.mueve(&o.pesos, INICIO, true);
        r.espera_ganar(&o.gana);
        let pregunta = paso(&mut m, T + 30_000, &cuenta(0.4, INICIO), Some(&o)).remove(0);
        assert_eq!((pregunta.metodo, pregunta.id), (Metodo::Get, venta.id));
        m.respuesta(&pregunta, parte(1.0, false), 33_100);
        for s in [36, 60, 100] {
            let pedidos = paso(&mut m, T + s * 1_000, &cuenta(0.0, INICIO), Some(&o));
            assert!(pedidos.iter().all(Pedido::no_abre), "{pedidos:?}");
        }
    }

    /// Con 40 contratos con órdenes, Binance deja ocho en cada uno cada diez minutos: cinco para abrir y siete para cerrar.
    #[test]
    fn en_un_ciclo_no_se_ponen_mas_ordenes_de_las_que_deja_binance() {
        let parte = |llenado, sigue| Ok(Respuesta::Parte { llenado, sigue });
        for (lleva, peso, caben) in [(0.0, 0.1, 5), (1.0, 0.0, 7)] {
            let mut m = motor();
            let o = de_bolsa(Mapa::from([(S.into(), (peso, 100.0))]));
            oido::abre(&m.comun)
                .cupo
                .mira(T + cupo::CICLO_MS, 0, std::iter::empty());
            let mut puestas = [0, 0];
            // Cada minuto el precio se va un poco, y la orden querría ir detrás
            for i in 0..20 {
                let t = T - T % cupo::CICLO_MS + cupo::CICLO_MS + i * MINUTO_MS;
                if let Some(r) = &mut m.ronda {
                    r.contratos = Some(40);
                    r.mueve(&o.pesos, INICIO, true);
                }
                for s in 0..3 {
                    let c = Cotizacion {
                        compra: 100.0 + 0.1 * i as f64,
                        venta: 100.01 + 0.1 * i as f64,
                        hora_ms: t + s * 1_000,
                    };
                    let libros = Mapa::from([(S.into(), c)]);
                    let foto = Foto {
                        ahora: t + s * 1_000,
                        cuenta: Some(&cuenta(lleva, INICIO)),
                        objetivo: Some(&o),
                        reglas: &contratos(),
                        libros: &libros,
                        referencia: Some((dia_utc(T), INICIO)),
                        confiable: true,
                    };
                    for p in m.decidir(foto).unwrap() {
                        let pone = p.metodo == Metodo::Post;
                        puestas[(i / 10) as usize] += u32::from(pone);
                        // Que no haya turno para quitarla o para preguntar no devuelve ninguna al cupo: la orden se puso
                        if !pone {
                            m.respuesta(&p, Ok(Respuesta::SinTurno), 100);
                        }
                        m.respuesta(&p, parte(0.0, p.metodo != Metodo::Delete), 100);
                    }
                }
            }
            assert_eq!(puestas, [caben, caben], "{lleva}");
        }
    }

    #[test]
    fn cada_minuto_puede_querer_otra_cosa_y_la_orden_aguanta_en_su_sitio() {
        let quiere = |r: &mut Ronda, p: f64| {
            r.mueve(&Mapa::from([(S.into(), (p, 100.0))]), INICIO, true);
        };
        let mut r = {
            let o = de_bolsa(objetivo().pesos);
            Ronda::nueva(&o, &cuenta(0.0, INICIO), &contratos(), 7, 1.0).unwrap()
        };
        quiere(&mut r, 0.1);
        let pide = |r: &mut Ronda, s: u64| {
            let t = T + s * 1000;
            r.segundo(t, &libro(t), &mut Mapa::new(), false, None)
        };
        // Quiere el 10 % de 1.000, que son 100, a 100
        let pone = |m: &[Mandato], lado, cuanto: f64| {
            assert!(
                matches!(m, [Mandato::Poner { lado: l, cantidad, .. }]
                    if *l == lado && (cantidad - cuanto).abs() < 1e-9),
                "{m:?}"
            );
        };
        pone(&pide(&mut r, 0), Lado::Compra, 1.0);
        // Un poco más cada minuto: la orden sigue donde estaba
        for s in [3, 20] {
            quiere(&mut r, 0.104);
            assert!(pide(&mut r, s).is_empty());
        }
        // Lo contrario: se retira, y la nueva sale en cuanto se va la anterior
        quiere(&mut r, -0.1);
        assert!(matches!(
            pide(&mut r, 23)[..],
            [Mandato::Quitar { id: 7, .. }]
        ));
        r.mesa.parte(0, 7, 0.0, false);
        pone(&pide(&mut r, 24), Lado::Venta, 1.0);
        // Llena. Lo que cambie menos de medio punto del total no se toca
        r.mesa.parte(0, 8, 1.0, false);
        quiere(&mut r, -0.104);
        assert!(pide(&mut r, 120).is_empty());
        quiere(&mut r, -0.106);
        pone(&pide(&mut r, 123), Lado::Venta, 0.06);
    }

    #[test]
    fn si_desaparece_su_precio_se_retira_la_entrada_aunque_siga_el_libro() {
        let mut m = motor();
        let c = cuenta(0.0, INICIO);
        let mut o = de_bolsa(objetivo().pesos);
        let p = paso(&mut m, T, &c, Some(&o)).remove(0);
        assert!(!p.no_abre());
        let viva = Respuesta::Parte {
            llenado: 0.0,
            sigue: true,
        };
        m.respuesta(&p, Ok(viva), 100);
        // El cálculo sigue, pero omite el símbolo sin precio real.
        o.pesos.remove(S);
        let r = m.ronda.as_mut().unwrap();
        r.mueve(&o.pesos, INICIO, true);
        r.espera_ganar(&o.gana);
        let pedidos = paso(&mut m, T + 1_000, &c, Some(&o));
        assert!(pedidos
            .iter()
            .any(|x| x.id == p.id && x.metodo == Metodo::Delete));
    }

    #[test]
    fn con_mantenimiento_alto_una_meta_anterior_solo_puede_cerrar() {
        let abre = de_bolsa(Mapa::from([(S.into(), (0.1, 100.0))]));
        let mut c = cuenta(0.0, INICIO);
        c.mantenimiento = INICIO * 0.5;
        assert_eq!(paso(&mut motor(), T, &c, Some(&abre)).len(), 1);
        c.mantenimiento += 0.01;
        assert!(paso(&mut motor(), T, &c, Some(&abre)).is_empty());
        c.posiciones.insert(S.into(), 1.0);
        let cierra = de_bolsa(Mapa::new());
        let salida = paso(&mut motor(), T, &c, Some(&cierra));
        assert_eq!(salida.len(), 1);
        assert!(salida[0].no_abre());
    }

    /// El caso que debe fallar: uno que al empezar la hora no se quería no entra hasta la hora siguiente, o el que sobra se
    /// queda.
    #[test]
    fn los_de_bolsa_entran_y_salen_dentro_de_la_hora() {
        let o = de_bolsa(Mapa::from([(S.into(), (0.0, 100.0))]));
        let mut r = Ronda::nueva(&o, &cuenta(0.0, INICIO), &contratos(), 7, 1.0).unwrap();
        let mut pide = |s: u64, peso: f64| {
            r.mueve(&Mapa::from([(S.into(), (peso, 100.0))]), INICIO, true);
            let t = T + s * 1000;
            let mut q = 0.0;
            for m in r.segundo(t, &libro(t), &mut Mapa::new(), false, None) {
                if let Mandato::Poner {
                    id, lado, cantidad, ..
                } = m
                {
                    q = cantidad * if lado == Lado::Compra { 1.0 } else { -1.0 };
                    r.mesa.parte(0, id, cantidad, false);
                }
            }
            q
        };
        let salen =
            [(0, 0.0), (60, 0.1), (120, 0.1), (180, 0.0), (240, 0.0)].map(|(s, p)| pide(s, p));
        assert_eq!(salen, [0.0, 1.0, 0.0, -1.0, 0.0]);
        // El que ya no se quiere se cierra entero, por poco que haya
        let mut r = Ronda::nueva(&o, &cuenta(0.04, INICIO), &contratos(), 7, 1.0).unwrap();
        r.mueve(&o.pesos, INICIO, true);
        assert!(matches!(
            r.segundo(T, &libro(T), &mut Mapa::new(), false, None)[..],
            [Mandato::Poner {
                lado: Lado::Venta,
                cantidad: 0.04,
                ..
            }]
        ));
    }

    /// La primera salió en el segundo siete. Dentro de su minuto no se mueve aunque el precio se vaya, y al empezar otro
    /// se mueve ya: si esperase sesenta segundos justos, cada minuto saldría más tarde que el anterior.
    #[test]
    fn la_orden_se_mueve_en_cuanto_empieza_otro_minuto() {
        let o = de_bolsa(objetivo().pesos);
        let mut r = Ronda::nueva(&o, &cuenta(0.0, INICIO), &contratos(), 7, 1.0).unwrap();
        // A qué precio se pone, o cero si se quita
        let mut pide = |s: u64, compra: f64| {
            let t = T + s * 1000;
            if s == 7 || s.is_multiple_of(60) {
                r.mueve(&o.pesos, INICIO, true);
            }
            let mut l = libro(t);
            l.get_mut(S).unwrap().compra = compra;
            let m = r.segundo(t, &l, &mut Mapa::new(), false, None);
            m.into_iter()
                .filter_map(|m| match m {
                    Mandato::Poner { precio, .. } => Some(precio),
                    Mandato::Quitar { moneda, id } => {
                        r.mesa.parte(moneda, id, 0.0, false);
                        Some(0.0)
                    }
                    _ => None, // pregunta por la que lleva un rato callada
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(pide(7, 100.0), [100.0]);
        assert!(pide(20, 100.5).is_empty());
        assert_eq!((pide(60, 100.5), pide(61, 100.5)), (vec![0.0], vec![100.5]));
        // Si al empezar el otro está en su sitio, se queda todo ese minuto
        assert!(pide(120, 100.5).is_empty() && pide(125, 100.2).is_empty());
        assert_eq!(pide(180, 100.2), [0.0]);
    }

    /// El caso que debe fallar: el cierre se acaba, o los precios son viejos, y la meta crece o cambia de lado. No se
    /// abre nada. Lo que sale ahora y, ya lleno, lo que sale al minuto siguiente.
    #[test]
    fn sin_abrir_solo_se_quita() {
        for (peso, abre, salen) in [
            (0.12, true, [0.3, 0.0]),
            (0.12, false, [0.0, 0.0]),
            (0.05, false, [-0.4, 0.0]),
            (-0.05, false, [-0.9, 0.0]),
            (-0.05, true, [-0.9, -0.5]),
        ] {
            let o = de_bolsa(Mapa::from([(S.into(), (0.09, 100.0))]));
            let mut r = Ronda::nueva(&o, &cuenta(0.9, INICIO), &contratos(), 7, 1.0).unwrap();
            r.mueve(&Mapa::from([(S.into(), (peso, 100.0))]), INICIO, abre);
            for (sale, t) in salen.into_iter().zip([T, T + 60_000]) {
                let mut q = 0.0;
                for m in r.segundo(t, &libro(t), &mut Mapa::new(), false, None) {
                    if let Mandato::Poner {
                        id, lado, cantidad, ..
                    } = m
                    {
                        q = cantidad * if lado == Lado::Compra { 1.0 } else { -1.0 };
                        r.mesa.parte(0, id, cantidad, false);
                    }
                }
                assert!((q - sale).abs() < 1e-9, "{peso} {abre}: {q} y no {sale}");
            }
        }
    }

    #[test]
    fn al_volver_la_bolsa_lo_que_no_se_llena_se_cruza_antes_de_una_hora() {
        let nada = de_bolsa(Mapa::new());
        let mut r = Ronda::nueva(&nada, &cuenta(0.9, INICIO), &contratos(), 7, 1.0).unwrap();
        let mut pide = |s: u64| {
            let t = T + s * 1000;
            let m = r.segundo(t, &libro(t), &mut Mapa::new(), false, None);
            for m in &m {
                if let Mandato::Quitar { moneda, id } = *m {
                    r.mesa.parte(moneda, id, 0.0, false);
                }
            }
            m
        };
        assert!(matches!(pide(0)[..], [Mandato::Poner { .. }]));
        assert!(!pide(3299)
            .iter()
            .any(|m| matches!(m, Mandato::Quitar { .. })));
        assert!(matches!(pide(3300)[..], [Mandato::Quitar { .. }]));
        assert!(matches!(
            pide(3303)[..],
            [Mandato::Cruzar {
                solo_reduce: true,
                ..
            }]
        ));
    }

    #[test]
    fn al_volver_la_bolsa_se_cierra_lo_que_quede_y_nada_mas() {
        let nada = de_bolsa(Mapa::new());
        assert!(nada.vale(T) && !nada.vale(T + HORA_MS));
        let mut m = motor();
        let p = paso(&mut m, T, &cuenta(0.9, INICIO), Some(&nada));
        assert_eq!(p.len(), 1);
        for x in [
            "side=SELL",
            "positionSide=LONG",
            "quantity=0.9",
            "timeInForce=GTX",
        ] {
            assert!(p[0].consulta.contains(x), "{x} en {}", p[0].consulta);
        }
        let mut m = motor();
        assert!(paso(&mut m, T, &cuenta(0.0, INICIO), Some(&nada)).is_empty());
        assert!(m.ronda.is_none());
        // La cartera, en cambio, nunca se queda sin nada que querer: eso es un fallo y no cierra nada
        let vacio = Objetivo {
            pesos: Mapa::new(),
            ..objetivo()
        };
        let mut m = motor();
        assert!(paso(&mut m, T, &cuenta(0.9, INICIO), Some(&vacio)).is_empty());
    }

    /// El libro va de 100 a 101. El caso que debe fallar: que la que coge lo que hay salga a mercado o esperando, a otro precio,
    /// con un libro viejo o dos veces, o que lo que no cogió no se ponga a esperar.
    #[test]
    fn lo_que_no_espera_sale_al_mejor_precio_del_otro_lado_y_sin_quedarse() {
        for (peso, compra, contra, suyo) in [(0.1, true, "101", "100"), (-0.1, false, "100", "101")]
        {
            let mut o = de_bolsa(Mapa::from([(S.into(), (peso, 100.0))]));
            // Los dólares dan para cuatro décimas
            let dolares = 0.4 * contra.parse::<f64>().unwrap();
            o.coge = Mapa::from([
                (S.into(), (dolares, 0.02)),
                ("OTROUSDT".into(), (40.0, 0.02)),
            ]);
            let quieta = de_bolsa(Mapa::from([(S.into(), (0.0, 100.0))]));
            let mut m = motor();
            assert!(paso(&mut m, T, &cuenta(0.0, INICIO), Some(&quieta)).is_empty());
            let r = m.ronda.as_mut().unwrap();
            r.mueve(&o.pesos, INICIO, true);
            r.coge(&o.coge);
            let p = paso(&mut m, T, &cuenta(0.0, INICIO), Some(&o));
            assert_eq!(p.len(), 1);
            let (lado, pierna) = [("SELL", "SHORT"), ("BUY", "LONG")][usize::from(compra)];
            for x in [
                "type=LIMIT&timeInForce=IOC",
                &format!("price={contra}"),
                &format!("side={lado}"),
                &format!("positionSide={pierna}"),
            ] {
                assert!(p[0].consulta.contains(x), "{x} en {}", p[0].consulta);
            }
            let (_, pide) = p[0].esperado.unwrap();
            assert_eq!(pide, 0.4);
            let viejo = Some(libro(T - COTIZACION_VIEJA_MS - 1)[S]);
            assert!(!p[0].no_abre() && !p[0].puede_salir(T, T, viejo));
            assert!(p[0].puede_salir(T, T, Some(libro(T)[S])));
            // Había menos: vence sin quedarse, y lo que falta espera en el libro
            let vence = json!({"symbol":S, "clientOrderId":format!("{PREFIJO}{}", p[0].id), "orderId":12,
                "side":lado, "type":"LIMIT", "timeInForce":"IOC", "positionSide":pierna, "status":"EXPIRED",
                "price":contra, "origQty":"0.4", "executedQty":"0.15"});
            let r = interpretar(&p[0], 200, &vence.to_string());
            let lleva = if compra { 0.15 } else { -0.15 };
            m.respuesta(&p[0], r, T + 300);
            let p = paso(&mut m, T + 1_000, &cuenta(lleva, INICIO), Some(&o));
            assert_eq!(p.len(), 1);
            assert!(p[0].consulta.contains("timeInForce=GTX"));
            assert!(p[0].consulta.contains(&format!("price={suyo}")));
            let (_, falta) = p[0].esperado.unwrap();
            assert!((falta + 0.15 - 1.0).abs() < 1e-9, "{falta}");
        }
        // Un precio que no cae en su sitio se va hacia el otro lado del libro: si no, no cogería nada
        for (lado, precio, sale) in [
            (Lado::Compra, 101.003, "price=101.01"),
            (Lado::Venta, 99.997, "price=99.99"),
        ] {
            let m = Mandato::Coger {
                moneda: 0,
                id: 9,
                lado,
                cantidad: 0.4,
                precio,
            };
            let p = Pedido::de_mesa(S, m, Some(reglas_prueba())).unwrap();
            assert!(p.consulta.contains(sale), "{sale} en {}", p.consulta);
        }
    }

    /// El caso que debe fallar: la ronda que se hace otra vez en la misma decisión vuelve a coger, y se paga dos veces por lo mismo.
    #[test]
    fn la_ronda_que_se_hace_coge_una_vez_en_cada_decision() {
        let mut o = de_bolsa(Mapa::from([(S.into(), (0.1, 100.0))]));
        o.coge = Mapa::from([(S.into(), (40.4, 0.03))]);
        let mut m = motor();
        for (mirado, como) in [
            (T, "timeInForce=IOC"),
            (T, "timeInForce=GTX"),
            (T + 15_000, "timeInForce=IOC"),
        ] {
            let (mut vivo, ..) = cerrada::pruebas::escenario(0.35);
            vivo.mirado = mirado;
            o.vivo = Some(vivo);
            m.ronda = None;
            let p = paso(&mut m, T, &cuenta(0.0, INICIO), Some(&o));
            assert_eq!(p.len(), 1, "{mirado} {como}");
            assert!(p[0].consulta.contains(como), "{mirado} {}", p[0].consulta);
            // Nadie la llena: con una en camino no se hace otra ronda
            let nada = Respuesta::Parte {
                llenado: 0.0,
                sigue: false,
            };
            m.respuesta(&p[0], Ok(nada), T + 300);
        }
    }

    /// El caso que debe fallar: con cero de la cuenta se sigue comprando, o lo que ya había se queda ahí para siempre.
    #[test]
    fn se_trabaja_con_la_parte_de_la_cuenta_que_diga_la_regla() {
        for (pone, lleva, pide) in [
            (1.0, 0.0, Some((Lado::Compra, 1.0))),
            (0.5, 0.0, Some((Lado::Compra, 0.5))),
            (0.0, 0.0, None),
            (0.0, 0.6, None),
            (0.0, 1.5, Some((Lado::Venta, 0.5))),
        ] {
            let mut o = de_bolsa(Mapa::from([(S.into(), (0.1, 100.0))]));
            let (mut vivo, ..) = cerrada::pruebas::escenario(0.35);
            (vivo.mirado, vivo.parte) = (T, pone);
            o.vivo = Some(vivo);
            let mut m = motor();
            let p = paso(&mut m, T, &cuenta(lleva, INICIO), Some(&o));
            assert_eq!(p.first().and_then(|p| p.esperado), pide, "{pone} {lleva}");
        }
    }

    #[test]
    fn arranca_desde_la_posicion_heredada_y_respeta_la_banda() {
        let c = leer_cuenta(
            r#"{
            "assets":[{"asset":"USDT","walletBalance":"1010","unrealizedProfit":"-10"}],
            "positions":[{"symbol":"BTCUSDT","positionSide":"LONG","positionAmt":"0.90",
                          "unrealizedProfit":"-10"}]
        }"#,
            &ReservaSeis::default(),
            false,
        )
        .unwrap();
        assert_eq!(c.patrimonio, INICIO);
        let mut m = motor();
        assert!(paso(&mut m, T, &c, Some(&objetivo())).is_empty());
        assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.9);
        let mut m = motor();
        let p = paso(&mut m, T, &cuenta(0.25, INICIO), Some(&objetivo()));
        // Meta tras banda 0,75 BTC. Ya había 0,25 BTC.
        assert_eq!(p[0].esperado, Some((Lado::Compra, 0.5)));
    }

    #[test]
    fn retira_solo_las_propias_y_relee_el_parcial_del_arranque() {
        let heredadas = propias(&json!([
            {"symbol":"BTCUSDT","clientOrderId":"seis-v1-81"},
            {"symbol":"BTCUSDT","clientOrderId":"otro-seis-v1-82"}
        ]))
        .unwrap();
        assert_eq!(heredadas.len(), 1);
        let mut m = motor();
        m.confirmar(&heredadas, T).unwrap();
        let v = paso(&mut m, T, &cuenta(0.1, INICIO), Some(&objetivo()));
        assert_eq!((v.len(), v[0].metodo, v[0].id), (1, Metodo::Delete, 81));
        m.respuesta(
            &v[0],
            Ok(Respuesta::Parte {
                llenado: 0.4,
                sigue: false,
            }),
            T + 500,
        );
        let p = paso(&mut m, T + 1000, &cuenta(0.4, INICIO), Some(&objetivo()));
        assert!(p[0].id > 81);
        assert_eq!(p[0].esperado, Some((Lado::Compra, 0.35)));
    }

    #[test]
    fn parcial_acumulado_no_suma_dos_veces() {
        let mut m = motor();
        let p = primero(&mut m);
        for (lleno, sigue) in [(0.2, true), (0.2, true), (0.1, true), (0.4, false)] {
            m.respuesta(
                &p,
                Ok(Respuesta::Parte {
                    llenado: lleno,
                    sigue,
                }),
                T + 1000,
            );
        }
        assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.4);
        let resto = paso(&mut m, T + 5000, &cuenta(0.4, INICIO), Some(&objetivo()));
        assert_eq!(resto[0].esperado, Some((Lado::Compra, 0.35)));
    }

    #[test]
    fn respuesta_perdida_solo_consulta_hasta_conciliar() {
        let mut m = motor();
        let p = primero(&mut m);
        m.respuesta(&p, Err("timeout".into()), T);
        let c = cuenta(0.0, INICIO);
        for t in [T + 1000, T + NO_LLEGA_MS] {
            let v = paso(&mut m, t, &c, Some(&objetivo()));
            assert_eq!(v.len(), 1);
            assert_eq!((v[0].metodo, v[0].id), (Metodo::Get, p.id));
            let ausente = interpretar(&v[0], 400, r#"{"code":-2013}"#);
            m.respuesta(&v[0], ausente, t);
            assert_eq!(m.revisar_abiertas(), t == T + NO_LLEGA_MS);
        }
        assert!(paso(&mut m, T + 11_000, &c, Some(&objetivo())).is_empty());
        m.confirmar(&Abiertas::new(), T + 12_000).unwrap();
        assert!(m.contrastar_cuenta);
        assert!(paso(&mut m, T + 12_000, &c, Some(&objetivo())).is_empty());
        m.contrastar_cuenta = false;
        let v = paso(&mut m, T + 13_000, &cuenta(0.75, INICIO), Some(&objetivo()));
        assert!(v.is_empty(), "el envío perdido ya se había llenado");
    }

    #[test]
    fn perdida_de_cancelacion_no_equivale_a_cancelada() {
        let mut m = motor();
        let p = primero(&mut m);
        m.respuesta(
            &p,
            Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: true,
            }),
            T,
        );
        let quitar = paso(&mut m, T + 1000, &cuenta(0.0, INICIO), None);
        assert_eq!(quitar[0].metodo, Metodo::Delete);
        m.respuesta(&quitar[0], Err("sin respuesta".into()), T + 1000);
        let ver = paso(&mut m, T + 2000, &cuenta(0.2, INICIO), Some(&objetivo()));
        assert_eq!(
            (ver.len(), ver[0].metodo, ver[0].id),
            (1, Metodo::Get, p.id)
        );
        assert!(interpretar(&quitar[0], 400, r#"{"code":-2013}"#).is_err());
    }

    #[test]
    fn minimo_de_cinco_usdt_y_paso() {
        let prueba = |meta| {
            let mut r =
                Ronda::nueva(&objetivo(), &cuenta(0.0, INICIO), &contratos(), 7, 1.0).unwrap();
            r.mesa.quiero(0, meta);
            r.segundo(T, &libro(T), &mut Mapa::new(), false, None)
        };
        assert!(prueba(0.0499).is_empty());
        let v = prueba(0.0509);
        let p = Pedido::de_mesa(S, v[0], Some(reglas_prueba())).unwrap();
        assert_eq!(p.esperado, Some((Lado::Compra, 0.05)));
        assert!(p.consulta.contains("quantity=0.050&positionSide=LONG"));
    }

    #[test]
    fn deja_de_cotizar_retira_sin_reasignar_el_indice() {
        let mut m = motor();
        let p = primero(&mut m);
        m.respuesta(
            &p,
            Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: true,
            }),
            T,
        );
        let v = m
            .decidir(Foto {
                ahora: T + 1000,
                cuenta: Some(&cuenta(0.0, INICIO)),
                objetivo: Some(&objetivo()),
                reglas: &Mapa::new(),
                libros: &libro(T + 1000),
                referencia: None,
                confiable: true,
            })
            .unwrap();
        assert_eq!((v.len(), v[0].metodo, v[0].id), (1, Metodo::Delete, p.id));
        assert!(m.ronda.is_none());
        assert!(Ronda::nueva(&objetivo(), &cuenta(0.1, INICIO), &Mapa::new(), 8, 1.0).is_err());
    }

    #[test]
    fn el_tamano_multiplica_lo_que_se_pide_y_va_de_uno_a_cinco() {
        let pide = |tamano| {
            let c = cuenta(0.0, INICIO);
            let mut r = Ronda::nueva(&objetivo(), &c, &contratos(), 7, tamano).unwrap();
            match r.segundo(T, &libro(T), &mut Mapa::new(), false, None)[..] {
                [Mandato::Poner { cantidad, .. }] => cantidad,
                _ => f64::NAN,
            }
        };
        assert!((pide(3.0) / pide(1.0) - 3.0).abs() < 0.05);
        for (tamano, vale, en_bolsa) in [
            (1.0, true, true),
            (5.0, true, true),
            (0.5, false, false),
            (6.0, false, true),
            (8.1, false, false),
            (f64::NAN, false, false),
        ] {
            let c = Configuracion {
                tamano,
                ..Default::default()
            };
            assert_eq!(c.comprobar().is_ok(), vale, "{tamano}");
            let c = Configuracion {
                tamano_bolsa: Some(tamano),
                ..Default::default()
            };
            assert_eq!(c.comprobar().is_ok(), en_bolsa, "bolsa {tamano}");
        }
        // Y lo que dice llega a los contratos de bolsa
        let mut c = Configuracion {
            tamano: 2.0,
            ..Default::default()
        };
        let llega = |c: &Configuracion| ajustes(c).map(|a| (a.veces, a.cada));
        assert_eq!(llega(&c), Ok((2.0, 60_000)));
        (c.tamano_bolsa, c.cada_bolsa) = (Some(7.0), Some(15));
        assert_eq!(llega(&c), Ok((7.0, 15_000)));
        for cada in [0, 1, 2, 5, 10, 15, 20, 30, 45, 60, 120] {
            let vale = [5, 10, 15, 20, 30, 60].contains(&cada);
            let c = Configuracion {
                cada_bolsa: Some(cada),
                ..Default::default()
            };
            assert_eq!(c.comprobar().is_ok(), vale, "cada {cada}");
        }
        // Con cada uno a lo suyo cabe hasta catorce, y en uno se pone de un 5 % de la cuenta a 1,2 veces ella
        for (en_uno, pierde_bolsa, veces, vale) in [
            (Some(0.56), None, 14.0, true),
            (Some(1.12), Some(0.18), 14.0, true),
            (None, None, 10.0, false),
            (Some(0.56), None, 14.1, false),
            (Some(0.04), None, 7.0, false),
            (Some(1.21), None, 7.0, false),
            (Some(f64::NAN), None, 7.0, false),
            (Some(0.07), Some(0.011), 7.0, true),
            (Some(0.07), Some(0.009), 7.0, false),
            (Some(0.56), Some(0.21), 7.0, false),
            (None, Some(0.18), 7.0, false),
        ] {
            let c = Configuracion {
                tamano_bolsa: Some(veces),
                en_uno,
                pierde_bolsa,
                ..Default::default()
            };
            assert_eq!(c.comprobar().is_ok(), vale, "{en_uno:?} {veces}");
            let a = ajustes(&c).unwrap();
            assert_eq!(a.en_uno.is_some(), en_uno.is_some());
            assert_eq!(a.pierde, pierde_bolsa.unwrap_or(0.09));
        }
        // Soltar lo que sobra, sólo si cada uno lleva lo suyo. Mirarlos todos a la vez, además, con eso y con lo aprendido
        let sabe = cerrada::pruebas::nada_vuelve();
        let regla = |cierres: &str| {
            let archivo = format!(r#"{{"reglas": [{{}}], "cierres": [{cierres}]}}"#);
            Arc::new(Repartidor::lee(archivo.as_bytes()).unwrap())
        };
        let (una, todos) = (
            regla(r#"{"margen": 0.2}"#),
            regla(r#"{}, {"desde": 9, "aversion": 12}"#),
        );
        for (en_uno, suelta_bolsa, repartidor, sabe, vale) in [
            (Some(1.12), Some(0.05), None, None, true),
            (Some(1.12), None, Some(&una), None, true),
            (Some(1.12), Some(0.05), Some(&todos), Some(&sabe), true),
            (Some(1.12), Some(0.05), Some(&todos), None, false),
            (Some(1.12), None, Some(&todos), Some(&sabe), false),
            (None, Some(0.05), None, None, false),
            (Some(1.12), Some(0.019), None, None, false),
            (Some(1.12), Some(0.21), None, None, false),
            (Some(1.12), Some(f64::NAN), None, None, false),
        ] {
            let c = Configuracion {
                en_uno,
                suelta_bolsa,
                repartidor,
                aprendido: sabe,
                ..Default::default()
            };
            let dice = format!("{en_uno:?} {suelta_bolsa:?} {}", repartidor.is_some());
            assert_eq!(c.comprobar().is_ok(), vale, "{dice}");
            let llega = ajustes(&c).unwrap().suelta;
            assert_eq!(llega.map(f64::to_bits), suelta_bolsa.map(f64::to_bits));
        }
        // Lo que cuesta cada orden, sólo si lo aprendido de entre semana lo trae
        let mira = br#"{"reglas": [{}, {"desde": 9, "aversion": 25, "coste": 0.5}]}"#;
        let mira = Arc::new(Repartidor::lee(mira).unwrap());
        let (sin, con) = (abierta::pruebas::sabe(), abierta::pruebas::sabe_del_sitio());
        for (semana, vale) in [(None, false), (Some(&sin), false), (Some(&con), true)] {
            let c = Configuracion {
                en_uno: Some(1.12),
                repartidor: Some(&mira),
                semana,
                ..Default::default()
            };
            assert_eq!(c.comprobar().is_ok(), vale);
        }
        for (en_uno, dolares_semana, vale) in [
            (Some(1.12), Some(10.0), true),
            (Some(1.12), Some(100.0), true),
            (Some(1.12), Some(9.9), false),
            (Some(1.12), Some(f64::NAN), false),
            (Some(1.12), Some(f64::INFINITY), false),
            (None, Some(100.0), false),
        ] {
            let c = Configuracion {
                en_uno,
                dolares_semana,
                ..Default::default()
            };
            assert_eq!(c.comprobar().is_ok(), vale, "{en_uno:?} {dolares_semana:?}");
            let llegan = ajustes(&c).unwrap().dolares;
            assert_eq!(llegan.map(f64::to_bits), dolares_semana.map(f64::to_bits));
        }
        // Con la regla en su archivo, ni los dólares ni los que no pagan van sueltos: no se sabría cuál manda
        let r = Repartidor::lee(br#"{"quita": ["AUSDT"], "reglas": [{}]}"#);
        let r = r.map(Arc::new);
        for (en_uno, dolares_semana, quita_semana, vale) in [
            (Some(1.12), None, None, true),
            (None, None, None, false),
            (Some(1.12), Some(100.0), None, false),
            (Some(1.12), None, Some("BUSDT"), false),
        ] {
            let c = Configuracion {
                en_uno,
                dolares_semana,
                quita_semana,
                repartidor: r.as_ref(),
                ..Default::default()
            };
            assert_eq!(
                c.comprobar().is_ok(),
                vale,
                "{en_uno:?} {dolares_semana:?} {quita_semana:?}"
            );
            assert_eq!(
                ajustes(&c).unwrap().quita_semana,
                ["AUSDT".to_owned()].into()
            );
        }
        // El que se deja fuera se escribe entero, o no se arranca
        let quita = |quita_bolsa| {
            let c = Configuracion {
                quita_bolsa,
                quita_semana: quita_bolsa,
                ..Default::default()
            };
            ajustes(&c).map(|a| {
                assert_eq!(a.quita, a.quita_semana);
                a.quita.into_iter().collect::<Vec<_>>().join(" ")
            })
        };
        assert_eq!(quita(None).unwrap(), "");
        assert_eq!(quita(Some("")).unwrap(), "");
        let dos = quita(Some("SAMSUNGUSDT, BITOUSDT,")).unwrap();
        assert_eq!(dos, "BITOUSDT SAMSUNGUSDT");
        for mal in ["BITO", "bitousdt", "USDT", "BITOUSDT;X", "BITO USDT"] {
            assert!(quita(Some(mal)).is_err(), "{mal}");
        }
        // Lo de esta noche cabe; todo al máximo son 20 veces el capital, y no
        for (tamano, de_bolsa, parejas, vale) in [
            (1.0, 5.0, 3.0, true),
            (1.0, 8.0, 2.0, true),
            (1.0, 8.0, 3.0, false),
            (1.0, 1.0, 0.05, false),
            (1.0, 1.0, 0.1, true),
            (5.0, 5.0, 5.0, false),
            (4.0, 4.0, 3.1, false),
        ] {
            let c = Configuracion {
                tamano,
                bolsa: true,
                tamano_bolsa: Some(de_bolsa),
                parejas,
                ..Default::default()
            };
            assert_eq!(c.comprobar().is_ok(), vale, "{tamano} {de_bolsa} {parejas}");
        }
    }

    /// El caso que debe fallar: una pata entra y a la otra le dicen que no una y otra vez. No se queda sola: al tercer
    /// rechazo seguido se suelta la pareja y la que entró vuelve a lo que piden los modelos.
    #[test]
    fn una_pata_no_se_queda_sola() {
        const G: &str = "BTC~USDT";
        let reglas = Mapa::from([(S.into(), reglas_prueba()), (G.into(), reglas_prueba())]);
        let mut o = objetivo();
        o.pesos.insert(S.into(), (0.0, 100.0));
        o.pesos.insert(G.into(), (0.0, 100.0));
        o.parejas.push(gemelos::Pareja {
            moneda: S.into(),
            gemelo: G.into(),
            peso: -0.3,
            precio: 100.0,
        });
        let mut m = motor();
        let paso = |m: &mut Motor, t: u64, s: f64| {
            let mut l = libro(t);
            l.insert(G.into(), l[S]);
            m.resueltas.clear();
            m.decidir(Foto {
                ahora: t,
                cuenta: Some(&cuenta(s, INICIO)),
                objetivo: Some(&o),
                reglas: &reglas,
                libros: &l,
                referencia: Some((dia_utc(T), INICIO)),
                confiable: true,
            })
            .unwrap()
        };
        let abre = |p: &Pedido| (p.simbolo.clone(), p.no_abre(), p.esperado.unwrap().1);
        let v = paso(&mut m, T, 0.0);
        assert_eq!(
            v.iter().map(abre).collect::<Vec<_>>(),
            [(S.into(), false, 3.0), (G.into(), false, 3.0)]
        );
        let entra = Ok(Respuesta::Parte {
            llenado: 3.0,
            sigue: false,
        });
        m.respuesta(&v[0], entra, 0);
        let (mut p, mut t) = (v.into_iter().nth(1).unwrap(), T);
        for minutos in [1, 2] {
            m.respuesta(&p, interpretar(&p, 400, r#"{"code":-2019}"#), t - T);
            t += 1_000;
            assert!(paso(&mut m, t, 3.0).is_empty(), "con {minutos} se espera");
            t += minutos * 60_000 + 6_000;
            p = paso(&mut m, t, 3.0).remove(0);
            assert_eq!((p.simbolo.as_str(), p.no_abre()), (G, false));
        }
        m.respuesta(&p, interpretar(&p, 400, r#"{"code":-2019}"#), t - T);
        let v = paso(&mut m, t + 1_000, 3.0);
        assert_eq!(
            v.iter().map(abre).collect::<Vec<_>>(),
            [(S.into(), true, 3.0)]
        );
        // Y la ronda siguiente no la vuelve a pedir, ni una pata ni la otra
        let sale = Ok(Respuesta::Parte {
            llenado: 3.0,
            sigue: false,
        });
        m.respuesta(&v[0], sale, t + 1_000 - T);
        m.retirar();
        m.contrastar_cuenta = false;
        assert!(paso(&mut m, t + HORA_MS / 60, 0.0).is_empty() && m.ronda.is_some());
    }

    /// Una pata parada no se puede cerrar: mientras siga en la cuenta, la otra se queda con ella, aunque ya no se lleven
    /// parejas. Cuando Binance la liquida, se cierra la que queda.
    #[test]
    fn con_una_pata_parada_se_quedan_las_dos() {
        const G: &str = "BTC~USDT";
        let mut o = objetivo();
        o.pesos.insert(S.into(), (0.0, 100.0));
        for (parada, otra) in [(S, G), (G, S)] {
            let reglas = Mapa::from([(otra.into(), reglas_prueba())]);
            let mut l = libro(T);
            l.insert(G.into(), l[S]);
            for (hay, salen) in [(&[S, G][..], 0), (&[otra], 1)] {
                let mut c = cuenta(0.0, INICIO);
                let q = |s: &str| if s == G { 3.0 } else { -3.0 };
                c.posiciones = hay.iter().map(|s| (s.to_string(), q(s))).collect();
                let mut r = Ronda::nueva(&o, &c, &reglas, 7, 1.0).unwrap();
                r.suelta(otra); // aunque a la que cotiza no la dejaran entrar antes
                let v = r.segundo(T, &l, &mut Mapa::new(), false, None);
                assert_eq!(v.len(), salen, "{parada} {hay:?}");
            }
        }
    }

    /// Los modelos se calculan aunque la cuenta no llegue: las órdenes esperan, pero el objetivo ya está cuando vuelve.
    /// Las parejas salen de lo que hay en la cuenta, y con ellas se espera.
    #[tokio::test(start_paused = true)]
    async fn sin_parejas_se_calcula_aunque_la_cuenta_no_llegue() {
        struct SinCuenta(Mutex<u32>, Instant);
        impl Bolsa for SinCuenta {
            fn ahora(&self) -> u64 {
                T + self.1.elapsed().as_millis() as u64
            }
            async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
                match dato {
                    Dato::Hora => Ok(json!({})),
                    Dato::Catalogo => {
                        Ok(json!({"symbols":[contrato(S, "0.001", "0.001", "0.001")]}))
                    }
                    Dato::Volumen => {
                        *self.0.lock().unwrap() += 1;
                        Err("sin mercado".into())
                    }
                    _ => Ok(json!([])),
                }
            }
            async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
                Err("HTTP 503".into())
            }
            async fn abiertas(&self) -> Resultado<Abiertas> {
                Ok(Abiertas::new())
            }
            async fn reservada(&self) -> Resultado<()> {
                Ok(())
            }
            async fn orden(&self, _: &Pedido) -> Resultado<Respuesta> {
                Err("no se pide".into())
            }
        }
        for (parejas, pide) in [(0.0, true), (1.0, false)] {
            let b = Arc::new(SinCuenta(Mutex::new(0), Instant::now()));
            let carpeta = carpeta_propia();
            let config = Configuracion {
                estado: &carpeta.join("estado.json"),
                alto: &carpeta.join("ALTO"),
                ..Default::default()
            };
            let receta = Receta::Seis(Arc::new(seis_nulo()), parejas);
            let fin = vigilar(Arc::clone(&b), receta, motor().registro, config);
            assert!(tokio::time::timeout(Duration::from_secs(20), fin)
                .await
                .is_err());
            assert_eq!(*b.0.lock().unwrap() > 0, pide, "{parejas}");
        }
    }

    /// Las dos patas de una pareja llevan lo mismo, los modelos siguen a lo suyo en la misma moneda, y no se retoca
    /// nada mientras no haga falta.
    #[test]
    fn una_pareja_va_aparte_de_los_modelos() {
        const G: &str = "BTC~USDT";
        let reglas = Mapa::from([(S.into(), reglas_prueba()), (G.into(), reglas_prueba())]);
        let mut l = libro(T);
        l.insert(G.into(), l[S]);
        // Lo que se manda por cada una, con su signo
        let pide = |peso: f64, precio: f64, s: f64, g: f64| {
            let mut o = objetivo();
            o.pesos.insert(S.into(), (0.1, precio));
            if peso != 0.0 {
                o.pesos.insert(G.into(), (0.0, precio));
                o.parejas.push(gemelos::Pareja {
                    moneda: S.into(),
                    gemelo: G.into(),
                    peso,
                    precio,
                });
            }
            let mut c = cuenta(s, INICIO);
            if g != 0.0 {
                c.posiciones.insert(G.into(), g);
            }
            let mut r = Ronda::nueva(&o, &c, &reglas, 7, 1.0).unwrap();
            let nombres = r.nombres.clone();
            let mut v = (0.0, 0.0);
            for m in r.segundo(T, &l, &mut Mapa::new(), false, None) {
                if let Mandato::Poner {
                    moneda,
                    lado,
                    cantidad,
                    ..
                } = m
                {
                    let q = if lado == Lado::Compra {
                        cantidad
                    } else {
                        -cantidad
                    };
                    *(if nombres[moneda] == S {
                        &mut v.0
                    } else {
                        &mut v.1
                    }) = q;
                }
            }
            v
        };
        let cerca = |(a, b): (f64, f64), (x, y): (f64, f64)| {
            assert!(
                (a - x).abs() < 2e-3 && (b - y).abs() < 2e-3,
                "{a} {b} y no {x} {y}"
            );
        };
        let (solo, _) = pide(0.0, 100.0, 0.0, 0.0);
        assert!(solo > 0.5);
        // 0,3 veces mil dólares a 100 son 3 por lado
        cerca(pide(-0.3, 100.0, 0.0, 0.0), (3.0 + solo, -3.0));
        cerca(pide(0.3, 100.0, 0.0, 0.0), (solo - 3.0, 3.0));
        // con todo puesto y el precio un 10 % más allá, nada; y si a la otra pata le falta algo, sólo eso
        cerca(pide(-0.3, 110.0, 3.0 + solo, -3.0), (0.0, 0.0));
        cerca(pide(-0.3, 100.0, 2.0 + solo, -3.0), (1.0, 0.0));
        // cuando se acaba, se cierran las dos y lo de los modelos no se toca; y cuando gira, tampoco
        cerca(pide(0.0, 100.0, 3.0 + solo, -3.0), (-3.0, 3.0));
        cerca(pide(0.3, 100.0, 3.0 + solo, -3.0), (-(3.0 + solo), 3.0));
    }

    #[test]
    fn salir_de_la_seleccion_si_cotiza_implica_cerrar() {
        let mut c = cuenta(0.9, INICIO);
        c.posiciones.insert("ETHUSDT".into(), -0.01);
        let mut reglas = contratos();
        reglas.insert("ETHUSDT".into(), reglas_prueba());
        let mut l = libro(T);
        l.insert("ETHUSDT".into(), l[S]);
        let mut r = Ronda::nueva(&objetivo(), &c, &reglas, 7, 1.0).unwrap();
        let v = r.segundo(T, &l, &mut Mapa::new(), false, None);
        assert!(matches!(
            v[..],
            [Mandato::Poner {
                moneda: 1,
                lado: Lado::Compra,
                solo_reduce: true,
                ..
            }]
        ));
    }

    #[test]
    fn la_fecha_adelantada_no_borra_la_perdida_nocturna() {
        let mut d = Diario::default();
        let hoy = dia_utc(T);
        assert!(!d.observar(T, 47.0, Some((hoy, 47.0)), Some(50.0), 0.95));
        assert_eq!(d.inicio, Some(50.0));
        assert!(d.frenada && d.liquidando);
    }

    #[test]
    fn referencia_manual_baja_no_anula_el_freno_en_el_primer_arranque() {
        let mut d = Diario::default();
        let r = Some((dia_utc(T), 1.0));
        assert!(d.observar(T, 50.0, r, None, queda(14.0)));
        assert_eq!(d.inicio, Some(50.0));
        assert!(d.observar(T + 1, 45.0, r, None, queda(14.0)));
        assert!(!d.observar(T + 2, 44.99, r, None, queda(14.0)));
        assert!(d.liquidando && d.frenada);
        let mut mayor = Diario::default();
        assert!(!mayor.observar(T, 50.0, Some((dia_utc(T), 60.0)), None, queda(14.0)));
        assert_eq!(mayor.inicio, Some(60.0));
    }

    fn con_vuelta() -> Motor {
        let mut m = motor();
        m.espera = espera_bolsa(true, Some("60"));
        m.tamano = 2.0;
        m.registro.diario.dia = Some(dia_utc(T));
        m.registro.diario.inicio = Some(200.0);
        m
    }

    // Una lectura contrastada y una meta vigente. El pedido no llega a salir al libro.
    fn pide_abrir(m: &mut Motor, t: u64, patrimonio: f64) -> bool {
        let mut o = de_bolsa(objetivo().pesos);
        o.ultima = corte_cada(HORA_MS, t);
        m.contrastar_cuenta = false;
        let pedidos = paso(m, t, &cuenta(0.0, patrimonio), Some(&o));
        for p in &pedidos {
            m.respuesta(p, Ok(Respuesta::SinTurno), t);
        }
        pedidos.iter().any(|p| !p.no_abre())
    }

    // Quitar «.filter(|_| bolsa)» habilitaría también a Seis.
    #[test]
    fn vuelta_solo_para_bolsa_y_de_quince_a_doscientos_cuarenta_minutos() {
        for (bolsa, valor) in [
            (false, Some("60")),
            (true, None),
            (true, Some("14")),
            (true, Some("241")),
            (true, Some("1.5")),
        ] {
            let mut m = con_vuelta();
            m.espera = espera_bolsa(bolsa, valor);
            assert_eq!(m.espera, None);
            assert!(!pide_abrir(&mut m, T, 178.0));
            assert!(!pide_abrir(&mut m, T + 5 * HORA_MS, 201.0));
        }
        assert_eq!(espera_bolsa(true, Some("15")), Some(900_000));
        assert_eq!(espera_bolsa(true, Some("240")), Some(14_400_000));
    }

    /// Por debajo del suelo se cierra todo aunque el freno del día no haya saltado, y no se vuelve a entrar: ni con la vuelta de la
    /// bolsa, ni otro día con más dinero, ni arrancando otra vez con ese diario y sin suelo. El caso que debe fallar: que la
    /// medianoche lo borre, como borra el freno.
    #[test]
    fn por_debajo_del_suelo_no_se_vuelve_a_abrir() {
        let mut m = con_vuelta();
        m.freno = Some(0.2);
        assert_eq!(m.piso(), Some(160.0));
        m.suelo = Some(190.0);
        assert_eq!(m.piso(), Some(190.0));
        assert!(pide_abrir(&mut m, T, 190.0));
        // Una lectura suelta no lo deja escrito: pide otra, y mientras tanto no se abre
        assert!(!pide_abrir(&mut m, T + 1000, 189.99));
        assert!(m.contrastar_cuenta && !m.registro.diario.agotada);
        assert!(pide_abrir(&mut m, T + 2000, 190.0));
        for ms in [3000, 4000] {
            assert!(!pide_abrir(&mut m, T + ms, 189.99));
            assert_eq!(m.registro.diario.agotada, ms == 4000);
        }
        let texto = serde_json::to_string(&m.registro.diario).unwrap();
        for mut m in [m, con_vuelta()] {
            m.registro.diario = serde_json::from_str(&texto).unwrap();
            for horas in [3, 24, 72] {
                assert!(!pide_abrir(&mut m, T + horas * HORA_MS, 500.0), "{horas}");
            }
        }
        for (patrimonio, cierra) in [(960.0, false), (959.99, true)] {
            let mut m = motor();
            m.suelo = Some(960.0);
            let c = cuenta(0.02, patrimonio);
            assert!(paso(&mut m, T, &c, None).is_empty());
            m.contrastar_cuenta = false;
            let p = paso(&mut m, T + 1000, &c, None);
            assert_eq!(p.iter().any(|p| p.consulta.contains("type=MARKET")), cierra);
        }
        for (x, vale) in [(1.0, true), (0.99, false), (f64::NAN, false)] {
            let c = Configuracion {
                suelo: Some(x),
                tope: Some(14.0),
                ..Default::default()
            };
            assert_eq!(c.limites().is_ok(), vale, "{x}");
            assert!(Configuracion { tope: None, ..c }.limites().is_err());
        }
    }

    // Quitar «d.inicio = Some(c.patrimonio)» dejaría el listón en 200.
    #[test]
    fn vuelta_espera_desde_la_ultima_orden_y_mide_desde_el_patrimonio_al_volver() {
        let mut m = con_vuelta();
        let cierre = paso(&mut m, T, &cuenta(0.2, 178.0), None);
        assert_eq!(cierre.len(), 1);
        assert!(cierre[0].no_abre() && cierre[0].consulta.contains("type=MARKET"));
        let plana = cuenta(0.0, 176.0);
        paso(&mut m, T + HORA_MS, &plana, None);
        assert!(m.registro.diario.frenada); // aún falta el acuse
        let fin = Ok(Respuesta::Parte {
            llenado: 0.2,
            sigue: false,
        });
        m.respuesta(&cierre[0], fin, 0);
        paso(&mut m, T + HORA_MS + 1, &plana, None);
        let tarde = T + 2 * HORA_MS;
        m.confirmar(&Abiertas::from([(9, S.into())]), tarde)
            .unwrap();
        let quita = paso(&mut m, tarde, &plana, None);
        assert_eq!(quita[0].metodo, Metodo::Delete);
        m.respuesta(
            &quita[0],
            Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: false,
            }),
            0,
        );
        let libre = tarde + 1;
        paso(&mut m, libre, &plana, None);
        paso(&mut m, libre + HORA_MS - 1, &cuenta(0.0, 179.0), None);
        assert!(m.registro.diario.frenada);
        // Sin objetivo también se habilita el siguiente cálculo.
        let vuelve = libre + HORA_MS;
        paso(&mut m, vuelve, &plana, None);
        let d = &m.registro.diario;
        assert!(!d.frenada && !d.liquidando);
        assert_eq!(d.inicio, Some(176.0));
        paso(&mut m, vuelve + 1, &cuenta(0.0, 158.4), None);
        assert!(!m.registro.diario.frenada);
        paso(&mut m, vuelve + 2, &cuenta(0.0, 158.39), None);
        assert!(m.registro.diario.frenada);
    }

    // Quitar «d.vuelta = Some(Vuelta::Usada)» permitiría otra entrada el mismo día.
    #[test]
    fn vuelta_a_las_0340_y_tras_el_segundo_freno_solo_a_medianoche_utc() {
        let mut m = con_vuelta();
        let dia = dia_utc(T) * MS_POR_DIA_UTC;
        let hora = |h: u64, min: u64| dia + h * HORA_MS + min * MINUTO_MS;
        assert!(!pide_abrir(&mut m, hora(2, 40), 178.0));
        assert!(!pide_abrir(&mut m, hora(3, 40) - 1, 176.0));
        assert!(pide_abrir(&mut m, hora(3, 40), 176.0));
        assert!(!pide_abrir(&mut m, hora(5, 0), 158.39));
        assert!(!pide_abrir(&mut m, hora(6, 0), 158.39));
        assert!(!pide_abrir(&mut m, hora(23, 59), 158.39));
        assert!(pide_abrir(&mut m, hora(24, 0), 158.39));
        // El nuevo día también dispone de una vuelta.
        assert!(!pide_abrir(&mut m, hora(25, 0), 140.0));
        assert!(pide_abrir(&mut m, hora(26, 0), 140.0));
    }

    // Quitar «d.vuelta = None» de impedir_vuelta conservaría el permiso tras ALTO o un fallo de escritura.
    #[test]
    fn vuelta_anulada_por_cero_solo_cierre_alto_o_diario_sin_escritura() {
        for incidente in [
            Some(cuenta(0.0, 0.0)),
            Some(Cuenta {
                solo_cierre: true,
                ..cuenta(0.0, 176.0)
            }),
            None,
        ] {
            let mut m = con_vuelta();
            assert!(!pide_abrir(&mut m, T, 178.0));
            if let Some(c) = incidente {
                paso(&mut m, T + 1, &c, None);
            } else {
                m.impedir_vuelta();
            }
            assert!(!pide_abrir(&mut m, T + HORA_MS, 205.0));
            assert!(!pide_abrir(&mut m, T + 3 * HORA_MS, 205.0));
        }
    }

    // Quitar la asignación de «Vuelta::Desde(ahora)» perdería la media hora ya esperada.
    #[test]
    fn vuelta_recuerda_la_espera_y_el_uso_y_respeta_el_diario_antiguo() {
        let reinicia = |m: Motor, ahora: u64| {
            let bytes = serde_json::to_vec(&m.registro).unwrap();
            let mut nuevo = Motor::nuevo(serde_json::from_slice(&bytes).unwrap(), ahora);
            nuevo.espera = m.espera;
            nuevo.tamano = m.tamano;
            nuevo
        };
        let mut m = con_vuelta();
        assert!(!pide_abrir(&mut m, T, 178.0));
        let mut m = reinicia(m, T + HORA_MS / 2);
        assert!(!pide_abrir(&mut m, T + HORA_MS / 2, 176.0));
        assert!(pide_abrir(&mut m, T + HORA_MS, 176.0));
        let mut m = reinicia(m, T + 2 * HORA_MS);
        assert!(!pide_abrir(&mut m, T + 2 * HORA_MS, 158.0));
        assert!(!pide_abrir(&mut m, T + 4 * HORA_MS, 177.0));
        let antiguo = r#"{"dia":20000,"inicio":200.0,"frenada":true,"liquidando":false}"#;
        m.registro.diario = serde_json::from_str(antiguo).unwrap();
        assert!(!pide_abrir(&mut m, T + 5 * HORA_MS, 176.0));
        assert!(!pide_abrir(&mut m, T + 7 * HORA_MS, 201.0));
    }

    #[test]
    fn mas_del_cinco_por_ciento_se_enclava_hasta_otro_dia() {
        let mut d = Diario::default();
        assert!(d.observar(T, 950.0, Some((dia_utc(T), INICIO)), None, queda(1.0)));
        assert!(!d.observar(T + 1, 949.99, None, None, queda(1.0)));
        let bytes = serde_json::to_vec(&d).unwrap();
        let mut d: Diario = serde_json::from_slice(&bytes).unwrap();
        d.liquidando = false;
        assert!(!d.observar(
            T + 2000,
            1200.0,
            Some((dia_utc(T), 800.0)),
            None,
            queda(1.0)
        ));
        assert!(!d.observar(T - MS_POR_DIA_UTC, INICIO, None, None, queda(1.0)));
        assert!(d.frenada);
        let manana = (dia_utc(T) + 1) * MS_POR_DIA_UTC;
        assert!(d.observar(manana + 100, 980.0, None, None, queda(1.0)));
        assert_eq!(d.inicio, Some(980.0));
    }

    /// El freno crece con el tamaño y se para en el 10 %.
    #[test]
    fn a_mas_tamano_el_freno_del_dia_salta_mas_abajo() {
        for (tamano, aguanta, salta) in [
            (1.0, 950.0, 949.9),
            (1.5, 925.0, 924.9),
            (3.0, 900.0, 899.9),
            (5.0, 900.0, 899.9),
        ] {
            let mira = |capital| {
                let base = Some((dia_utc(T), INICIO));
                Diario::default().observar(T, capital, base, None, queda(tamano))
            };
            assert!(mira(aguanta) && !mira(salta), "{tamano}");
        }
    }

    #[test]
    fn el_veto_solo_no_activa_paradas_al_reiniciar() {
        let mut diario = Diario::default();
        diario.sin_abrir.insert(S.into());
        let datos = serde_json::to_vec(&diario).unwrap();
        let mut leido: Diario = serde_json::from_slice(&datos).unwrap();
        assert!(!leido.requiere_paradas(), "el veto encendió las paradas");
        assert!(leido.sin_abrir.contains(S));
        leido.recibido = true;
        assert!(leido.requiere_paradas(), "se perdió la protección recibida");
    }

    /// El caso que debe fallar: que lo que se pide no llegue al motor y siga saltando en el 10 %.
    #[test]
    fn ensayo_de_cincuenta_con_suelo_y_tope() {
        let neto = ensayo::capital(6400., &Ok(Some(6350.))).unwrap();
        assert_eq!(neto, 50.);
        let mut compartida = Comun::default();
        compartida.tope = Some(2.);
        compartida.fotos = vec![cuenta(0., neto), cuenta(0., neto)];
        for foto in &mut compartida.fotos {
            foto.posiciones.clear();
        }
        assert_eq!(compartida.libre_para("X", T), Some(100.));
        let mut diario = Diario::default();
        assert!(diario.observar(T, 45., Some((dia_utc(T), neto)), None, queda(14.)));
        assert!(!diario.observar(T + 1, 44.99, None, None, queda(14.)));
        let mut m = con_vuelta();
        m.registro.diario.inicio = Some(neto);
        m.freno = Some(0.5);
        m.suelo = Some(35.);
        let _ = pide_abrir(&mut m, T, 35.);
        assert!(!m.bajo);
        assert!(!pide_abrir(&mut m, T + 1000, 34.99));
        assert!(!m.registro.diario.agotada);
        assert!(!pide_abrir(&mut m, T + 2000, 34.99));
        assert!(m.registro.diario.agotada);
    }

    #[cfg(feature = "repaso-noche")]
    #[test]
    fn cambios_archivados_entran_a_su_hora() {
        let c = Configuracion {
            bolsa: true,
            ..Default::default()
        };
        let versiones = [
            (
                "CAMBIO HECHO numero=1 desde=1000 entra=1400 hasta=None {}".into(),
                serde_json::json!({"numero":1,"desde":1000,"entorno":{"TG_CARTERA_BOLSA_EN_UNO":"0.5"}}),
            ),
            (
                "CAMBIO HECHO numero=2 desde=2000 entra=2000 hasta=Some(9000000) {}".into(),
                serde_json::json!({"numero":2,"desde":2000,"entorno":{"TG_CARTERA_HASTA":"9000000"}}),
            ),
        ];
        let cambios = Cambios::grabados(&c, &Mapa::new(), &versiones, 0)
            .unwrap()
            .unwrap();
        // El primero se dejó tarde: vale desde que entró, no desde la hora que pedía
        assert!(cambios.tomar(1399, 0).is_none());
        assert_eq!(cambios.tomar(1400, 0).unwrap().ajustes.en_uno, Some(0.5));
        assert!(cambios.tomar(1999, 1).is_none());
        let segundo = cambios.tomar(2000, 1).unwrap();
        assert_eq!(segundo.hasta, Some(9000000));
        assert_eq!(segundo.ajustes.en_uno, Some(0.5));
        assert!(cambios.completo());
        // El que alargó la corrida horas antes de empezar a repetir ya manda, aunque el plazo de entonces esté a punto de vencer
        let c = Configuracion {
            hasta: Some(4_000_000),
            ..c
        };
        let valores = Mapa::from([("TG_CARTERA_HASTA".into(), "4000000".into())]);
        let mut largas = versiones.clone();
        largas[0].0 = largas[0].0.replace("None", "Some(4000000)");
        for (empieza, manda, hasta) in [(3_999_000, 2, 9_000_000), (1500, 1, 4_000_000)] {
            let cambios = Cambios::grabados(&c, &valores, &largas, empieza)
                .unwrap()
                .unwrap();
            let p = cambios.tomar(empieza, 0).unwrap();
            assert_eq!((p.hecho.numero, p.hasta), (manda, Some(hasta)));
            assert_eq!(cambios.completo(), manda == 2);
        }
        // Uno que entra antes que el anterior o antes de su hora no pudo hacerse así, y sin la hora en que entró no se sabe
        for (a, b) in [
            ("desde=2000 entra=2000", "desde=1000 entra=1400"),
            ("entra=2000", "entra=1999"),
            ("entra=2000 ", ""),
        ] {
            let mut mal = versiones.clone();
            mal[1].0 = mal[1].0.replace(a, b);
            assert_ne!(mal[1].0, versiones[1].0);
            if a.starts_with("desde") {
                mal[1].1["desde"] = serde_json::json!(1000);
            }
            assert!(
                Cambios::grabados(&Configuracion { hasta: None, ..c }, &Mapa::new(), &mal, 0)
                    .is_err(),
                "{b}"
            );
        }
    }

    /// Con menos dinero del que dice la regla, los modelos de monedas no abren y sueltan lo que lleven. Los de bolsa no se enteran.
    #[test]
    fn con_poco_dinero_las_monedas_solo_sueltan() {
        for (desde, hay, abre) in [
            (0., 999.9, true),
            (1000., 999.9, false),
            (1000., 1000., true),
        ] {
            for (mut o, afecta) in [(objetivo(), true), (de_bolsa(objetivo().pesos), false)] {
                let mut m = motor();
                oido::abre(&m.comun).monedas = desde;
                let pide = |m: &mut Motor, o: &Objetivo, posicion| {
                    let p = paso(m, T, &cuenta(posicion, hay), Some(o));
                    p.iter().map(Pedido::no_abre).collect::<Vec<_>>()
                };
                let abren = pide(&mut m, &o, 0.);
                assert_eq!(
                    abren.contains(&false),
                    abre || !afecta,
                    "{desde} {hay} {afecta}"
                );
                // Lo que ya se llevaba y no se quiere sale igual
                let mut m = motor();
                oido::abre(&m.comun).monedas = desde;
                o.pesos.get_mut(S).unwrap().0 = 0.;
                assert_eq!(pide(&mut m, &o, 5.), [true], "{desde} {hay} {afecta}");
            }
        }
    }

    #[test]
    fn el_freno_del_dia_salta_donde_se_diga() {
        for (freno, aguanta, salta) in [
            (None, 90.0, 89.9),
            (Some(0.2), 80.0, 79.9),
            (Some(0.05), 95.0, 94.9),
        ] {
            for (patrimonio, frena) in [(aguanta, false), (salta, true)] {
                let mut m = motor();
                (m.tamano, m.freno) = (14.0, freno);
                m.decidir(Foto {
                    ahora: T,
                    cuenta: Some(&cuenta(0.0, patrimonio)),
                    objetivo: None,
                    reglas: &contratos(),
                    libros: &Mapa::new(),
                    referencia: Some((dia_utc(T), 100.0)),
                    confiable: true,
                })
                .unwrap();
                assert_eq!(m.registro.diario.frenada, frena, "{freno:?} {patrimonio}");
            }
        }
        for (x, vale) in [(0.05, true), (0.5, true), (0.04, false), (0.51, false)] {
            let c = Configuracion {
                freno: Some(x),
                ..Default::default()
            };
            assert_eq!(c.limites().is_ok(), vale, "{x}");
        }
    }

    #[test]
    fn cincuenta_con_veintiocho_posiciones_frena_y_sale_en_dos_tandas() {
        let mut m = motor();
        m.tamano = 14.;
        let mut c = cuenta(0., 50.);
        let mut reglas = Mapa::new();
        for i in 0..28 {
            let s = format!("E{i:02}USDT");
            c.posiciones
                .insert(s.clone(), if i < 14 { 0.25 } else { -0.25 });
            reglas.insert(s, reglas_prueba());
        }
        let decidir = |m: &mut Motor, t, c: &Cuenta| {
            m.resueltas.clear();
            m.decidir(Foto {
                ahora: t,
                cuenta: Some(c),
                objetivo: None,
                reglas: &reglas,
                libros: &Mapa::new(),
                referencia: Some((dia_utc(T), 50.)),
                confiable: true,
            })
            .unwrap()
        };
        assert!(decidir(&mut m, T, &c).is_empty());
        c.patrimonio = 45.;
        assert!(decidir(&mut m, T + 1, &c).is_empty());
        assert!(!m.registro.diario.frenada);
        c.patrimonio = 44.99;
        for (ms, n) in [(250, 16), (500, 12)] {
            let tanda = decidir(&mut m, T + ms, &c);
            assert_eq!(tanda.len(), n);
            assert!(m.registro.diario.frenada && !m.a_cero(Some(&c)));
            for p in tanda {
                assert!(p.no_abre() && p.consulta.contains("type=MARKET"));
                let q = c.posiciones.remove(&p.simbolo).unwrap();
                let lado = if q > 0. { Lado::Venta } else { Lado::Compra };
                assert_eq!(p.esperado, Some((lado, q.abs())));
                m.respuesta(
                    &p,
                    Ok(Respuesta::Parte {
                        llenado: q.abs(),
                        sigue: false,
                    }),
                    ms,
                );
            }
        }
        assert!(!m.a_cero(Some(&c)));
        assert!(decidir(&mut m, T + 750, &c).is_empty());
        assert!(m.a_cero(Some(&c)) && m.registro.diario.frenada);
    }

    /// Prueba de mutación. Debe caer si se quita solo_reduce del mandato O del texto firmado.
    #[test]
    fn el_cierre_del_freno_llega_al_cable_del_lado_que_cierra() {
        for (cantidad, lado, pierna) in [(0.02, "SELL", "LONG"), (-0.02, "BUY", "SHORT")] {
            let mut m = motor();
            let c = cuenta(cantidad, 949.0);
            let p = paso(&mut m, T, &c, None);
            assert_eq!(p.len(), 1);
            assert_eq!(p[0].metodo, Metodo::Post);
            let q: Mapa<String> = url::form_urlencoded::parse(p[0].consulta.as_bytes())
                .into_owned()
                .collect();
            assert_eq!(q["type"], "MARKET");
            assert_eq!(q["side"], lado);
            assert_eq!(q["quantity"], "0.020");
            assert!(!q.contains_key("reduceOnly"));
            assert_eq!(q["positionSide"], pierna);
            m.respuesta(&p[0], Err("respuesta perdida".into()), T);
            let v = paso(&mut m, T + 1000, &c, Some(&objetivo()));
            assert_eq!((v.len(), v[0].metodo, v[0].id), (1, Metodo::Get, p[0].id));
        }
    }

    #[test]
    fn freno_retira_la_entrada_en_la_misma_tanda_que_otro_cierre() {
        for n in [1, 16] {
            let mut m = motor();
            let alta = primero(&mut m);
            m.respuesta(
                &alta,
                Ok(Respuesta::Parte {
                    llenado: 0.,
                    sigue: true,
                }),
                100,
            );
            let mut c = cuenta(0., 940.);
            for i in 0..n {
                c.posiciones.insert(format!("X{i:02}USDT"), 0.1);
            }
            let lote = paso(&mut m, T + 1000, &c, None);
            assert_eq!(lote.iter().filter(|p| p.metodo == Metodo::Post).count(), n);
            assert_eq!(lote.len(), (n + 1).min(MAX_ENVIOS));
            let baja = |p: &Pedido| p.id == alta.id && p.metodo == Metodo::Delete;
            assert_eq!(lote.iter().any(baja), n == 1);
        }
    }

    #[test]
    fn freno_espera_el_final_de_la_viva_y_cierra_el_saldo_real() {
        let mut m = motor();
        let p = primero(&mut m);
        m.respuesta(
            &p,
            Ok(Respuesta::Parte {
                llenado: 0.1,
                sigue: true,
            }),
            T,
        );
        let v = paso(&mut m, T + 1000, &cuenta(0.1, 940.0), Some(&objetivo()));
        assert_eq!((v.len(), v[0].metodo), (1, Metodo::Delete));
        m.respuesta(
            &v[0],
            Ok(Respuesta::Parte {
                llenado: 0.15,
                sigue: false,
            }),
            T + 1500,
        );
        let c = paso(&mut m, T + 2000, &cuenta(0.15, 1001.0), Some(&objetivo()));
        assert_eq!(c[0].esperado, Some((Lado::Venta, 0.15)));
        assert!(cierra(&c[0].consulta));
    }

    #[test]
    fn faltan_datos_o_meta_no_abre_ni_inventa_saldo_diario() {
        let mut m = motor();
        assert!(!m
            .registro
            .diario
            .observar(T, INICIO, None, None, queda(1.0)));
        assert!(m.registro.diario.inicio.is_none());
        assert!(paso(&mut m, T, &cuenta(0.0, INICIO), None).is_empty());
        let sin_libro = m
            .decidir(Foto {
                ahora: T,
                cuenta: Some(&cuenta(0.0, INICIO)),
                objetivo: Some(&objetivo()),
                reglas: &contratos(),
                libros: &libro(T - 6000),
                referencia: None,
                confiable: true,
            })
            .unwrap();
        assert!(sin_libro.is_empty());
        assert!(leer_cuenta(
            r#"{"assets":[{"asset":"USDT","walletBalance":"1000"}]}"#,
            &ReservaSeis::default(),
            false,
        )
        .is_err());
        assert!(leer_libros(&json!([{"symbol":S,"bidPrice":"1"}]), T)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn reloj_salta_y_no_repite_ni_anticipa_una_vela() {
        let t = T - HORA_MS; // las cuatro en punto
        let mut r = Reloj::default();
        assert_eq!(corte(t - 1), t - 5 * HORA_MS);
        assert_eq!(r.nuevo_corte(t), Some(t - HORA_MS));
        assert!(r.observar(t + 3 * PERIODO));
        assert_eq!(
            r.nuevo_corte(t + 3 * PERIODO),
            Some(t + 3 * PERIODO - HORA_MS)
        );
        assert!(!r.observar(t));
        assert_eq!(r.nuevo_corte(t), None);
        assert_eq!(r.nuevo_corte(t + 3 * PERIODO + 100), None);
        assert!(nuevas(Some(t), t - HORA_MS).is_err());
    }

    #[test]
    fn dos_paginas_y_luego_solo_cuatro_horas() {
        let t = corte(T);
        assert_eq!(
            paginas(t, nuevas(None, t).unwrap()).collect::<Vec<_>>(),
            [(t - 2999 * HORA_MS, 1500), (t - 1499 * HORA_MS, 1500)]
        );
        assert_eq!(
            paginas(t, nuevas(Some(t - PERIODO), t).unwrap()).collect::<Vec<_>>(),
            [(t - 3 * HORA_MS, 4)]
        );
        assert_eq!(nuevas(Some(t), t).unwrap(), 0);
        let vela = json!([[
            t,
            "1",
            "12",
            "8",
            "10",
            "0",
            t + HORA_MS - 1,
            "1000",
            17,
            "0",
            "375",
            "0"
        ]]);
        let prima = json!([[t, "0", "0", "0", "-0.0001"]]);
        let p = pagina(&vela, &prima, t, 1).unwrap();
        assert_eq!([p[4][0], p[5][0], p[6][0]], [17.0, 375.0, -0.0001]);
        assert!(pagina(&vela, &prima, t - HORA_MS, 1).is_err());
    }

    #[test]
    fn hueco_en_la_serie_o_en_la_financiacion_invalida_el_corte() {
        let mut h = Historia {
            ultima: corte(T),
            columnas: std::array::from_fn(|_| vec![1.0; HORAS]),
            fuera: Default::default(),
            en_usdc: false,
        };
        h.columnas[7].fill(f64::NAN);
        for i in (0..HORAS).step_by(8) {
            h.columnas[7][i] = 0.0;
        }
        assert!(h.valida(0));
        h.columnas[7][8] = f64::NAN;
        assert!(!h.valida(0));
        h.columnas[7][8] = -0.0002;
        h.columnas[6][HORAS - 1] = f64::NAN;
        assert!(!h.valida(0));
        let mut pagos = [f64::NAN; 4];
        let evento = json!([{"symbol":S,"fundingTime":T+1,"fundingRate":"-0.001"}]);
        assert_eq!(colocar_pagos(&evento, S, T, T, &mut pagos).unwrap(), None);
        assert_eq!(pagos[0], -0.001);
        assert!(pagos[1..].iter().all(|x| x.is_nan()));
    }

    #[test]
    fn al_volver_solo_reducir_hasta_contrastar() {
        for estado in [429, 418, 503, 400] {
            let b = Testnet::nueva("simulada", "simulado").unwrap();
            let mut h = reqwest::header::HeaderMap::new();
            h.insert("retry-after", "7".parse().unwrap());
            let mut g = b.presupuesto(TESTNET).unwrap();
            if estado == 400 {
                let cuerpo = r#"{"code":-1003,"msg":"IP banned until 8000."}"#;
                let ms = Gobernador::exceso(cuerpo, 1000, 0).unwrap();
                g.frenar(100, ms);
                assert!(interpretar(&primero(&mut motor()), estado, cuerpo).is_err());
                // Un plazo en otra unidad no para la cartera para siempre
                let raro = r#"{"code":-1003,"msg":"banned until 1800000000000000."}"#;
                assert_eq!(Gobernador::exceso(raro, 1000, 60_000), Some(60_000));
                let mut otro = Gobernador::nuevo();
                otro.frenar(100, u64::MAX);
                assert_eq!(otro.pausa_hasta, 100 + 3 * MS_POR_DIA_UTC);
            } else {
                let _ = g.cabeceras(estado, &h, ORDEN, 100);
            }
            drop(g);
            let alta =
                Peticion::privada(Metodo::Post, ORDEN, primero(&mut motor()).consulta).unwrap();
            let cierre = Peticion::privada(
                Metodo::Post,
                ORDEN,
                Pedido::cierre(S, 0.25, 18, Some(reglas_prueba()))
                    .unwrap()
                    .consulta,
            )
            .unwrap();
            assert!(b.reservar_conjunto(&cierre, 7099).unwrap().is_none());
            assert!(b.reservar_conjunto(&alta, 7100).unwrap().is_none());
            assert!(b.reservar_conjunto(&cierre, 7100).unwrap().is_some());
        }
    }

    #[test]
    fn el_veto_alcanza_al_cierre_y_no_se_acorta_con_otra_respuesta() {
        for (estado, valor, segundos) in [
            (418, None, 1_800_u64),
            (429, None, 60),
            (418, Some("7"), 7),
            (429, Some("90"), 90),
            (418, Some("0"), 1_800),
            (429, Some("mal"), 60),
        ] {
            let (uno, dos) = Testnet::nueva("simulada", "simulado")
                .unwrap()
                .en_dos()
                .unwrap();
            let mut h = reqwest::header::HeaderMap::new();
            if let Some(s) = valor {
                h.insert("retry-after", s.parse().unwrap());
            }
            let p = Pedido::cierre(S, 0.25, 17, Some(reglas_prueba())).unwrap();
            let envio = Peticion::privada(Metodo::Post, ORDEN, p.consulta.clone()).unwrap();
            assert!(matches!(
                uno.presupuesto(TESTNET)
                    .unwrap()
                    .cabeceras(estado, &h, ORDEN, 100),
                Desenlace::LimiteExchange
            ));
            let fin = 100 + segundos * 1_000;
            h.insert("retry-after", "1".parse().unwrap());
            let mut g = dos.presupuesto(TESTNET).unwrap();
            let _ = g.cabeceras(429, &h, CUENTA, 101);
            assert!(g.reservar(&envio, fin - 1).is_none());
            assert!(g.reservar(&envio, fin).is_some());
        }
    }

    #[test]
    fn una_espera_corta_no_pisa_otra_larga() {
        let ruta = carpeta_propia().with_extension("esperas");
        for fin in [90_000, 10_000] {
            let mut g = Gobernador::nuevo();
            g.archivo = Some(ruta.clone());
            g.pausa_hasta = fin;
            g.guardar_pausa(0, 1_000).unwrap();
        }
        let mut h = Gobernador::nuevo();
        h.recuperar_pausa(ruta.clone(), 0, 2_000);
        assert_eq!(h.pausa_hasta, 89_000);
        // Ni un número imposible, ni uno que no se lee, ni un reloj que ha ido un día atrás paran la cartera o la dejan sin arrancar
        let dia = MS_POR_DIA_UTC;
        let imposible = u64::MAX.to_string();
        for (escrito, utc, falta) in [
            (imposible.as_bytes(), 2_000, MINUTO_MS),
            (&b"\xff\xfe"[..], 2_000, MINUTO_MS),
            (b"", 2_000, MINUTO_MS),
            (b"172920000 172800000", dia, 120_000),
            (b"172920000 172800000", 2 * dia + 50_000, 70_000),
            (b"172920000 172800000", 3 * dia, 0),
            (b"172920000", 2 * dia, 120_000),
        ] {
            std::fs::write(&ruta, escrito).unwrap();
            let mut h = Gobernador::nuevo();
            h.recuperar_pausa(ruta.clone(), 0, utc);
            assert_eq!(h.pausa_hasta, falta, "{escrito:?} {utc}");
        }
        std::fs::remove_file(&ruta).unwrap();
        std::fs::create_dir(&ruta).unwrap();
        let mut h = Gobernador::nuevo();
        h.recuperar_pausa(ruta, 0, 2_000);
        assert_eq!(h.pausa_hasta, MINUTO_MS);
    }

    #[test]
    fn un_seguro_vacio_no_reactiva_las_paradas() {
        let mut d = Diario::default();
        d.seguros.insert(S.into(), Default::default());
        assert!(!d.requiere_paradas());
        d.seguros
            .get_mut(S)
            .unwrap()
            .vivas
            .insert("orden".into(), (1.0, 1));
        assert!(d.requiere_paradas());
    }

    #[test]
    fn la_espera_sobrevive_al_reinicio() {
        let ruta = carpeta_propia().with_extension("espera");
        let mut g = Gobernador::nuevo();
        let mut h = reqwest::header::HeaderMap::new();
        h.insert("retry-after", "90".parse().unwrap());
        let _ = g.cabeceras(429, &h, CUENTA, 100);
        g.archivo = Some(ruta.clone());
        g.guardar_pausa(100, 1_000).unwrap();
        let mut otro = Gobernador::nuevo();
        otro.recuperar_pausa(ruta, 20, 31_000);
        let p = Peticion::privada(Metodo::Get, CUENTA, String::new()).unwrap();
        assert!(otro.reservar(&p, 60_019).is_none(), "se olvidó Retry-After");
        assert!(otro.reservar(&p, 60_020).is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn el_envio_lleva_la_hora_anterior_a_la_red() {
        let (_, b) = Testnet::nueva("simulada", "simulado")
            .unwrap()
            .en_dos()
            .unwrap();
        let marca = |metodo| {
            let p = Peticion::privada(metodo, ORDEN, String::new()).unwrap();
            b.hora_envio(&p)
        };
        let t = marca(Metodo::Post).unwrap();
        tokio::time::advance(Duration::from_millis(230)).await;
        assert_eq!(b.ahora() - t, 230);
        assert!(marca(Metodo::Get).is_none());
        assert_eq!(marca(Metodo::Delete), Some(b.ahora()));
    }

    #[test]
    fn la_senal_y_la_cuenta_comparten_el_techo_local() {
        let (uno, dos) = Testnet::nueva("simulada", "simulado")
            .unwrap()
            .en_dos()
            .unwrap();
        let precio = Peticion::publica(Dato::Indices);
        let cuenta = Peticion::privada(Metodo::Get, CUENTA, String::new()).unwrap();
        for _ in 0..60 {
            let r = uno.reservar_conjunto(&precio, 0).unwrap().unwrap();
            uno.presupuesto(MERCADO)
                .unwrap()
                .puerta
                .cerrar(r, Desenlace::SinRespuesta, 0);
        }
        for _ in 0..119 {
            let r = dos.reservar_conjunto(&cuenta, 0).unwrap().unwrap();
            dos.presupuesto(TESTNET)
                .unwrap()
                .puerta
                .cerrar(r, Desenlace::SinRespuesta, 0);
        }
        assert!(uno.reservar_conjunto(&cuenta, 59_999).unwrap().is_none());
        assert!(uno.reservar_conjunto(&cuenta, 60_000).unwrap().is_some());
    }

    #[test]
    fn ni_los_cierres_agotan_media_ventana() {
        let mut g = Gobernador::nuevo();
        let p = Pedido::cierre(S, 0.25, 17, Some(reglas_prueba())).unwrap();
        let envio = Peticion::privada(Metodo::Post, ORDEN, p.consulta).unwrap();
        for i in 0..599 {
            let t = (i / 149) * 10_000;
            let r = g.reservar(&envio, t).unwrap();
            g.puerta.cerrar(r, Desenlace::SinRespuesta, t);
            if i == 148 {
                assert!(g.reservar(&envio, t).is_none());
            }
        }
        assert!(g.reservar(&envio, 59_999).is_none());
        assert!(g.reservar(&envio, 60_000).is_some());
    }

    /// Lo que abre se para antes que lo que cierra: con los treinta y tres contratos dentro, salir de todos tiene sitio.
    #[test]
    fn las_entradas_dejan_sitio_para_treinta_y_tres_salidas() {
        let mut g = Gobernador::nuevo();
        let p = Pedido::cierre(S, 0.25, 17, Some(reglas_prueba())).unwrap();
        let mut envio = Peticion::privada(Metodo::Post, ORDEN, p.consulta).unwrap();
        let caben = [CallPriority::Alta, CallPriority::Critica].map(|prioridad| {
            envio.prioridad = prioridad;
            let mut n = 0;
            while let Some(r) = g.reservar(&envio, 0) {
                g.puerta.cerrar(r, Desenlace::SinRespuesta, 0);
                n += 1;
            }
            n
        });
        assert_eq!(caben, [116, 33]);
    }

    #[test]
    fn peso_comun_queda_bajo_la_mitad_en_ventana_movil() {
        let mut g = Gobernador::nuevo();
        let p = Peticion::privada(Metodo::Get, CUENTA, String::new()).unwrap();
        let v = Peticion::publica(Dato::Velas {
            simbolo: S,
            desde: T,
            n: 1500,
            prima: true,
        });
        let r = g.reservar(&v, 0).unwrap();
        g.puerta.cerrar(r, Desenlace::SinRespuesta, 0);
        for _ in 0..237 {
            let r = g.reservar(&p, 0).unwrap();
            g.puerta
                .cerrar(r, Desenlace::Respuesta(BinanceRateLimits::default()), 0);
        }
        assert_eq!(g.puerta.uso_local(0)[0], PESO);
        assert!(g.reservar(&p, 59_999).is_none());
        assert!(g.reservar(&p, 60_000).is_some());
    }

    /// El caso que debe fallar: otro programa del mismo PC lee mucho, y éste, contándolo como suyo, deja de ver la cuenta y no
    /// puede ni cerrar.
    #[test]
    fn lo_que_gastan_otros_en_el_mismo_pc_no_deja_ciega_a_la_cartera() {
        let cabe = |de_todos: usize, p: &Peticion| {
            let mut g = Gobernador::nuevo();
            let hora = g.reservar(&Peticion::publica(Dato::Hora), 0).unwrap();
            let limites = BinanceRateLimits {
                weight_1m: Some(de_todos),
                ..Default::default()
            };
            g.puerta.cerrar(hora, Desenlace::Respuesta(limites), 0);
            g.reservar(p, 1).is_some()
        };
        let cuenta = Peticion::privada(Metodo::Get, CUENTA, String::new()).unwrap();
        let cierre = format!("symbol={S}&side=SELL&type=MARKET&positionSide=LONG&quantity=1");
        let cierre = Peticion::privada(Metodo::Post, ORDEN, cierre).unwrap();
        let libros = Peticion::publica(Dato::Libros);
        assert!(cierre.prioridad == CallPriority::Critica);
        for de_todos in [0, 1_150, 1_250, 1_900] {
            assert!(cabe(de_todos, &libros) && cabe(de_todos, &cuenta) && cabe(de_todos, &cierre));
        }
        // Cerca del límite de verdad, lo que puede esperar espera, y cerrar se puede hasta el final
        assert!(!cabe(2_000, &libros) && cabe(2_000, &cuenta) && cabe(2_390, &cierre));
        assert!(!cabe(2_401, &cuenta) && !cabe(2_401, &cierre));
    }

    /// El caso que debe fallar, visto en Testnet el 26 de diciembre: al arrancar se baja la historia de cien monedas y
    /// los precios de los contratos de bolsa se quedaban sin turno.
    #[test]
    fn bajar_la_historia_no_deja_sin_precios() {
        let mut g = Gobernador::nuevo();
        let velas = Peticion::publica(Dato::Velas {
            simbolo: S,
            desde: T,
            n: 1500,
            prima: false,
        });
        while let Some(r) = g.reservar(&velas, 0) {
            let nada = Desenlace::Respuesta(BinanceRateLimits::default());
            g.puerta.cerrar(r, nada, 0);
        }
        assert!(g.puerta.uso_local(0)[0] > PESO / 2);
        assert!(g.reservar(&Peticion::publica(Dato::Precios), 0).is_some());
    }

    /// El caso que debe fallar: sin pausa, a las setenta monedas el libro se queda sin turno y no se abre nada.
    #[test]
    fn apuntar_no_deja_al_libro_sin_turno() {
        let sin_turno = |pausa: u64| {
            let mut g = Gobernador::nuevo();
            let mut pide = |p: Peticion, t: u64| {
                let r = g.reservar(&p, t);
                let nada = Desenlace::Respuesta(BinanceRateLimits::default());
                r.map(|r| g.puerta.cerrar(r, nada, t)).is_some()
            };
            let (mut faltan, mut negados) = (100, 0);
            for t in (0..240_000).step_by(1000) {
                let privada = |ruta| Peticion::privada(Metodo::Get, ruta, String::new()).unwrap();
                assert!(pide(privada(CUENTA), t));
                negados += usize::from(!pide(Peticion::publica(Dato::Libros), t));
                while faltan > 0 && t >= (100 - faltan) * pausa {
                    let mut p = privada(TRATOS);
                    p.prioridad = CallPriority::Batch;
                    if !pide(p, t) {
                        break;
                    }
                    faltan -= 1;
                }
            }
            assert_eq!(faltan, 0);
            negados
        };
        assert_eq!(sin_turno(apunte::PAUSA.as_millis() as u64), 0);
        assert!(sin_turno(0) > 0);
    }

    #[test]
    fn decide_a_las_mismas_horas_que_el_examen() {
        let dia = 20_000 * MS_POR_DIA_UTC;
        for (ahora, abre) in [(4, 3), (5, 3), (7, 3), (8, 7), (23, 19), (24, 23)] {
            let c = corte(dia + ahora * HORA_MS + 1);
            assert_eq!(c, dia + abre * HORA_MS, "a las {ahora}");
        }
        assert_eq!(corte(dia + 4 * HORA_MS - 1), dia - HORA_MS);
    }

    /// Sin red a medianoche el día empieza igual, con la última lectura de ayer, y el freno sigue puesto.
    #[test]
    fn el_dia_empieza_aunque_falle_la_red_a_medianoche() {
        let manana = (dia_utc(T) + 1) * MS_POR_DIA_UTC;
        let mira = |m: &mut Motor, ahora: u64, patrimonio: f64| {
            paso(m, ahora, &cuenta(0.0, patrimonio), None);
            (m.registro.diario.inicio, m.registro.diario.frenada)
        };
        let mut m = motor();
        mira(&mut m, T, INICIO);
        mira(&mut m, manana - 1000, 990.0);
        // La primera lectura del día llega ocho horas tarde.
        let tarde = manana + 8 * HORA_MS;
        assert_eq!(mira(&mut m, tarde, 985.0), (Some(990.0), false));
        assert_eq!(mira(&mut m, tarde + 1000, 940.0), (Some(990.0), true));
        // Recién arrancado, sin lectura anterior ni referencia de hoy, sigue sin abrir nada.
        let mut m = motor();
        assert_eq!(mira(&mut m, tarde, 985.0), (None, false));
    }

    /// El caso que debe fallar: entra dinero, o se pasa a contar otra moneda, se arranca otra vez y el freno sigue
    /// midiendo desde lo poco que había.
    #[test]
    fn al_arrancar_el_freno_mide_desde_lo_que_haya_de_mas() {
        let arranca = |inicio: f64| {
            let mut m = motor();
            m.registro.diario.dia = Some(dia_utc(T));
            m.registro.diario.inicio = Some(inicio);
            m
        };
        let mira = |m: &mut Motor, ahora: u64, patrimonio: f64| {
            paso(m, ahora, &cuenta(0.0, patrimonio), None);
            (m.registro.diario.inicio, m.registro.diario.frenada)
        };
        let mut m = arranca(INICIO / 4.0);
        assert_eq!(mira(&mut m, T, INICIO), (Some(INICIO), false));
        // Sólo al arrancar: lo que se gana después no lo mueve
        let mas = INICIO * 1.02;
        assert_eq!(mira(&mut m, T + 1000, mas), (Some(INICIO), false));
        let menos = INICIO * 0.94;
        assert_eq!(mira(&mut m, T + 2000, menos), (Some(INICIO), true));
        // Si hay menos que al empezar el día, manda lo que había
        let mut m = arranca(INICIO);
        assert_eq!(mira(&mut m, T, menos), (Some(INICIO), true));
        // Un freno que ya estaba puesto sigue puesto
        let mut m = arranca(INICIO / 4.0);
        m.registro.diario.frenada = true;
        assert_eq!(mira(&mut m, T, INICIO), (Some(INICIO), true));
    }

    /// A quien no contesta se le pregunta cada vez menos, y en cuanto contesta vuelve a su ritmo.
    #[test]
    fn a_quien_no_contesta_se_le_pregunta_cada_vez_menos() {
        let mut m = motor();
        m.registro.pendientes.insert(7, S.into());
        let v = Seguimiento {
            paso: Paso::Preguntar,
            en_vuelo: false,
            ..Seguimiento::nuevo(T, false, None)
        };
        m.seguimiento.insert(7, v);
        let mut horas = Vec::new();
        for t in (0..20_000).step_by(250) {
            for p in m.programar(T + t, Vec::new(), true) {
                horas.push(t);
                m.respuesta(&p, Err("HTTP 503".into()), t);
            }
        }
        assert_eq!(horas, [0, 1_000, 3_000, 7_000, 12_000, 17_000]);
        // Si el reloj vuelve atrás, no se le deja esperando
        assert!(m.seguimiento[&7].toca(T + 10_000) && !m.seguimiento[&7].toca(T + 18_000));
        let p = m.programar(T + 22_000, Vec::new(), true).remove(0);
        let viva = Respuesta::Parte {
            llenado: 0.0,
            sigue: true,
        };
        m.respuesta(&p, Ok(viva), 22_000);
        assert!(m.seguimiento[&7].calladas == 0 && m.seguimiento[&7].paso == Paso::Esperar);
    }

    /// Lo que gastan los datos de la bolsa real no puede dejar sin turno a una orden.
    #[test]
    fn cada_bolsa_tiene_su_limite() {
        let b = Testnet::nueva("clave", "secreto").unwrap();
        b.presupuesto(MERCADO).unwrap().pausa_hasta = u64::MAX;
        let datos = Peticion::publica(Dato::Volumen);
        let cuenta = Peticion::privada(Metodo::Get, CUENTA, String::new()).unwrap();
        let hay = |p: &Peticion| b.presupuesto(p.origen()).unwrap().reservar(p, 0).is_some();
        assert!(!hay(&datos));
        assert!(hay(&cuenta));
    }

    /// Si algo firmado, o una orden, pudiera salir hacia la bolsa real, esta prueba cae.
    #[test]
    fn la_clave_solo_va_a_testnet() {
        // Las dos direcciones son de otro archivo: que nadie las cruce ni cambie la de pruebas por otra.
        assert!(TESTNET.contains("demo") && !MERCADO.contains("demo"));
        let b = Testnet::nueva("clave", "secreto").unwrap();
        let publicos = [
            Dato::Hora,
            Dato::Catalogo,
            Dato::Libros,
            Dato::Volumen,
            Dato::Pagos {
                simbolo: S,
                desde: T,
                hasta: T,
            },
        ];
        let de_senal = |r: &str| [VOLUMEN, VELAS, PRIMAS, FINANCIACION].contains(&r);
        let velas = [false, true].map(|prima| Dato::Velas {
            simbolo: S,
            desde: T,
            n: 4,
            prima,
        });
        for d in publicos.into_iter().chain(velas) {
            let p = Peticion::publica(d);
            let r = b.preparar(&p).unwrap().build().unwrap();
            let real = r.url().as_str().starts_with(MERCADO);
            assert_ne!(real, r.url().as_str().starts_with(TESTNET));
            assert_eq!(real, de_senal(p.ruta), "{}", p.ruta);
            assert!(r.headers().get("X-MBX-APIKEY").is_none());
        }
        for (m, ruta) in [
            (Metodo::Post, ORDEN),
            (Metodo::Put, ORDEN),
            (Metodo::Delete, ORDEN),
            (Metodo::Get, ORDEN),
            (Metodo::Get, CUENTA),
            (Metodo::Get, POSICIONES),
            (Metodo::Get, ABIERTAS),
            (Metodo::Get, MODO),
        ] {
            let p = Peticion::privada(m, ruta, String::new()).unwrap();
            let r = b.preparar(&p).unwrap().build().unwrap();
            assert!(r.url().as_str().starts_with(TESTNET), "{ruta}");
            assert!(r.headers().contains_key("X-MBX-APIKEY"));
        }
    }

    /// Testnet publica monedas con minQty 0 y otras con reglas ilegibles: ninguna tumba a las demás.
    #[test]
    fn una_moneda_rara_no_tumba_el_catalogo() {
        let fila = |s: &str, minimo: &str, paso: &str| {
            json!({
                "symbol": s, "status": "TRADING", "contractType": "PERPETUAL",
                "quoteAsset": "USDT", "marginAsset": "USDT", "onboardDate": 1,
                "underlyingType": if s == "BTCDOMUSDT" { "INDEX" } else { "COIN" },
                "filters": [
                    {"filterType": "PRICE_FILTER", "tickSize": "0.1", "minPrice": "0.1", "maxPrice": "900000"},
                    {"filterType": "LOT_SIZE", "minQty": minimo, "stepSize": paso, "maxQty": "1000"},
                    {"filterType": "MARKET_LOT_SIZE", "minQty": minimo, "stepSize": paso, "maxQty": "100"},
                    {"filterType": "PERCENT_PRICE", "multiplierUp":"1.10","multiplierDown":"0.90"},
                    {"filterType": "MIN_NOTIONAL", "notional": "5"}
                ]
            })
        };
        let c = catalogo(&json!({"symbols": [
            fila("AUSDT", "0.001", "0.001"),
            fila("TUSDT", "0", "1"),
            fila("MALAUSDT", "1", "0"),
            fila("BTCDOMUSDT", "1", "1"),
            fila("PAXGUSDT", "1", "1"),
        ]}))
        .unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c["TUSDT"].mercado.min_qty, 1.0);
        assert!(!c.contains_key("MALAUSDT"));
    }

    #[test]
    fn apagada_y_solo_acepta_el_origen_exacto() {
        let mut c = Configuracion::default();
        assert_eq!(c.comprobar(), Ok(false));
        c.activa = true;
        assert_eq!(c.comprobar(), Ok(true));
        for base in [
            MERCADO.to_owned(),
            format!("{TESTNET}.ejemplo.org"),
            format!("{TESTNET}@ejemplo.org"),
            TESTNET.replace("https", "http"),
        ] {
            c.base = base.leak();
            assert!(c.comprobar().is_err());
        }
    }

    #[test]
    fn reinicio_con_post_en_camino_aun_ausente_de_abiertas() {
        let mut antes = motor();
        let original = primero(&mut antes);
        let datos = serde_json::to_vec(&antes.registro).unwrap();
        let mut despues = Motor::nuevo(serde_json::from_slice(&datos).unwrap(), T + 100);
        despues.confirmar(&Abiertas::new(), T + 200).unwrap();
        despues.contrastar_cuenta = false;
        let c = cuenta(0.0, INICIO);
        let v = paso(&mut despues, T + 300, &c, Some(&objetivo()));
        assert_eq!(
            (v.len(), v[0].metodo, v[0].id),
            (1, Metodo::Get, original.id)
        );
        despues.respuesta(&v[0], Ok(Respuesta::Ausente), 300);
        // Incluso si UTC avanza cuatro horas, sólo han pasado 300 ms del reloj monotónico.
        let v = paso(&mut despues, T + PERIODO, &c, None);
        assert_eq!(
            (v.len(), v[0].metodo, v[0].id),
            (1, Metodo::Get, original.id)
        );
    }

    #[test]
    fn rechaza_acuses_ajenos_o_incompletos_y_acepta_el_acumulado() {
        let p = Pedido::seguimiento(S, 7, false);
        let mut fila = json!({"symbol":S,"clientOrderId":"seis-v1-7","orderId":12,"side":"BUY",
                              "status":"PARTIALLY_FILLED","origQty":"0.75","executedQty":"0.2"});
        assert_eq!(
            interpretar(&p, 200, &fila.to_string()),
            Ok(Respuesta::Parte {
                llenado: 0.2,
                sigue: true
            })
        );
        fila["clientOrderId"] = json!("seis-v1-8");
        assert!(interpretar(&p, 200, &fila.to_string()).is_err());
        fila["clientOrderId"] = json!("seis-v1-7");
        fila["executedQty"] = Value::Null;
        assert!(interpretar(&p, 200, &fila.to_string()).is_err());
        assert!(interpretar(&p, 503, r#"{"code":-2013}"#).is_err());
    }

    #[test]
    fn un_cierre_incierto_no_se_duplica_y_se_repite_solo_el_resto() {
        for estado in [418, 429, 503] {
            let mut m = motor();
            m.tamano = 14.;
            m.registro.diario.dia = Some(dia_utc(T));
            m.registro.diario.inicio = Some(50.);
            let mut c = cuenta(0.25, 44.99);
            for i in 0..27 {
                c.posiciones.insert(format!("E{i:02}USDT"), -0.25);
            }
            let reglas: Mapa<_> = c
                .posiciones
                .keys()
                .map(|s| (s.clone(), reglas_prueba()))
                .collect();
            let decidir = |m: &mut Motor, t, c: &Cuenta| {
                m.resueltas.clear();
                m.decidir(Foto {
                    ahora: t,
                    cuenta: Some(c),
                    objetivo: None,
                    reglas: &reglas,
                    libros: &Mapa::new(),
                    referencia: Some((dia_utc(T), 50.)),
                    confiable: true,
                })
                .unwrap()
            };
            let primera = decidir(&mut m, T, &c);
            assert_eq!(primera.len(), 16);
            let p = &primera[0];
            assert!(p.no_abre() && p.simbolo == S);
            m.respuesta(p, interpretar(p, estado, r#"{"code":-2019}"#), 100);
            // El único hueco va primero a las doce posiciones sin orden.
            for ms in 1..=12 {
                let v = decidir(&mut m, T + ms * 500, &c);
                assert_eq!(v.len(), 1);
                let otra = &v[0];
                assert!(otra.metodo == Metodo::Post && otra.no_abre() && otra.simbolo != S);
                assert!(c.posiciones.remove(&otra.simbolo).is_some());
                m.respuesta(
                    otra,
                    Ok(Respuesta::Parte {
                        llenado: 0.25,
                        sigue: false,
                    }),
                    ms * 500,
                );
            }
            // Las otras 15 siguen en vuelo. El gobernador se prueba aparte.
            for ms in [10_099, 10_100] {
                let v = decidir(&mut m, T + ms, &c);
                assert_eq!(v.len(), 1);
                assert_eq!((v[0].metodo, v[0].id), (Metodo::Get, p.id));
                m.respuesta(&v[0], interpretar(&v[0], 400, r#"{"code":-2013}"#), ms);
                assert_eq!(m.revisar_abiertas(), ms == 10_100);
            }
            m.confirmar(&Abiertas::new(), T + 10_200).unwrap();
            assert!(m.contrastar_cuenta);
            assert!(!m.registro.pendientes.contains_key(&p.id));
            // La relectura posterior a abiertas confirma 0,15 ejecutados.
            c.posiciones.insert(S.into(), 0.10);
            m.contrastar_cuenta = false;
            let v = decidir(&mut m, T + 10_500, &c);
            assert_eq!(v.len(), 1);
            assert_ne!(v[0].id, p.id);
            assert!(v[0].no_abre() && v[0].simbolo == S);
            assert_eq!(v[0].esperado, Some((Lado::Venta, 0.10)));
        }
    }

    #[test]
    fn un_rechazo_local_no_deja_orden_fantasma() {
        let mut m = motor();
        let p = primero(&mut m);
        assert!(p.puede_salir(T, T + 100, Some(libro(T)[S])));
        assert!(!p.puede_salir(T, T + 5001, Some(libro(T)[S])));
        assert!(!p.puede_salir(T, T + 100, None));
        assert!(Pedido::cierre(S, -0.15, 8, None)
            .unwrap()
            .puede_salir(T, T + 5001, None));
        m.respuesta(&p, Ok(Respuesta::SinTurno), 0);
        assert!(m.registro.pendientes.is_empty());
        assert!(m.ronda.as_ref().unwrap().mesa.quieta());
        assert!(paso(&mut m, T + 1000, &cuenta(0.0, INICIO), Some(&objetivo())).is_empty());
    }

    #[test]
    fn tras_el_freno_un_llenado_tardio_tambien_se_cierra() {
        let mut m = motor();
        assert!(paso(&mut m, T, &cuenta(0.0, 949.0), None).is_empty());
        assert!(paso(&mut m, T + 1000, &cuenta(0.0, INICIO), Some(&objetivo())).is_empty());
        let v = paso(&mut m, T + 2000, &cuenta(-0.15, INICIO), Some(&objetivo()));
        assert_eq!(v[0].esperado, Some((Lado::Compra, 0.15)));
        assert!(v[0].consulta.contains("side=BUY"));
        assert!(v[0].consulta.contains("quantity=0.150&positionSide=SHORT"));
    }

    /// Seis monedas con objetivo; las que se digan se quedan sin libro o sin cotizar.
    fn seis_monedas(sin_libro: usize, sin_reglas: usize, c: &Cuenta) -> Vec<String> {
        let mut m = motor();
        let mut o = objetivo();
        let mut r = contratos();
        let mut l = libro(T);
        let base = l[S];
        for i in 0..5 {
            let s = format!("M{i}USDT");
            o.pesos.insert(s.clone(), (-0.1, 100.0));
            r.insert(s.clone(), reglas_prueba());
            l.insert(s, base);
        }
        for i in 0..sin_libro {
            l.remove(&format!("M{i}USDT"));
        }
        for i in 0..sin_reglas {
            r.remove(&format!("M{i}USDT"));
        }
        m.decidir(Foto {
            ahora: T,
            cuenta: Some(c),
            objetivo: Some(&o),
            reglas: &r,
            libros: &l,
            referencia: Some((dia_utc(T), INICIO)),
            confiable: true,
        })
        .unwrap()
        .into_iter()
        .map(|p| p.simbolo)
        .collect()
    }

    #[test]
    fn un_libro_ausente_para_a_su_moneda_y_muchos_a_todas() {
        let c = cuenta(0.0, INICIO);
        assert_eq!(seis_monedas(0, 0, &c).len(), 6);
        let una = seis_monedas(1, 0, &c);
        assert_eq!(una.len(), 5);
        assert!(!una.contains(&"M0USDT".to_owned()));
        assert!(seis_monedas(2, 0, &c).is_empty());
    }

    #[test]
    fn una_moneda_que_deja_de_cotizar_con_posicion_no_para_a_las_demas() {
        let mut c = cuenta(0.0, INICIO);
        c.posiciones.insert("M0USDT".into(), 3.0);
        let v = seis_monedas(0, 1, &c);
        assert_eq!(v.len(), 5);
        assert!(!v.contains(&"M0USDT".to_owned()));
    }

    /// El libro de una moneda tranquila lleva una hora vieja y sigue valiendo.
    #[test]
    fn el_libro_vale_desde_que_se_pide() {
        let quieto = json!([{"symbol":S,"bidPrice":"1","askPrice":"2","time":1}]);
        assert_eq!(leer_libros(&quieto, T).unwrap()[S].hora_ms, T);
        let vacio = json!([{"symbol":S,"bidPrice":"0","askPrice":"0","time":T}]);
        assert!(leer_libros(&vacio, T).unwrap().is_empty());
    }

    #[test]
    fn conflicto_al_cerrar_concilia_antes_de_reintentar_el_resto() {
        let mut m = motor();
        let p = paso(&mut m, T, &cuenta(0.2, 900.0), None).remove(0);
        assert!(cierra(&p.consulta));
        m.respuesta(&p, interpretar(&p, 400, r#"{"code":-2022}"#), 100);
        assert!(m.revisar_abiertas() && m.contrastar_cuenta);
        assert!(paso(&mut m, T + 1000, &cuenta(0.2, 900.0), None).is_empty());
        m.confirmar(&Abiertas::new(), T + 2000).unwrap();
        assert!(m.contrastar_cuenta && !m.descansa(S, true, T + 2000));
        m.contrastar_cuenta = false;
        let v = paso(&mut m, T + 3000, &cuenta(0.1, 900.0), None);
        assert_eq!(v.len(), 1);
        assert_ne!(p.id, v[0].id);
        assert_eq!(v[0].esperado, Some((Lado::Venta, 0.1)));
        assert!(cierra(&v[0].consulta));
    }

    /// El caso que debe fallar: Binance no deja cerrar nunca, y se le vuelve a pedir doce veces por minuto.
    #[test]
    fn un_cierre_que_choca_siempre_acaba_descansando() {
        let mut m = motor();
        let mut van = 0;
        for s in 0..60 {
            let ahora = T + 1000 * s;
            m.contrastar_cuenta = false;
            for p in paso(&mut m, ahora, &cuenta(0.2, 900.0), None) {
                assert!(cierra(&p.consulta));
                van += 1;
                m.respuesta(
                    &p,
                    interpretar(&p, 400, r#"{"code":-2022}"#),
                    100 + 1000 * s,
                );
            }
            if m.revisar_abiertas() {
                m.confirmar(&Abiertas::new(), ahora).unwrap();
            }
        }
        assert_eq!(van, SE_SUELTA + 1);
    }

    /// El caso que debe fallar: una sola lectura con cero dólares, y la cartera lo vende todo y no abre en el resto del día.
    #[test]
    fn un_cero_suelto_no_cierra_nada_y_cinco_seguidos_si() {
        let mut m = motor();
        let normal = cuenta(0.0, INICIO);
        let cero = Cuenta {
            solo_cierre: true,
            patrimonio: 0.0,
            ..normal.clone()
        };
        for _ in 1..SE_CREE_EL_CERO {
            assert!(m.cero_dudoso(&cero));
        }
        assert!(!m.cero_dudoso(&normal));
        assert!(!paso(&mut m, T, &normal, Some(&objetivo())).is_empty());
        assert!(!m.registro.diario.frenada);
        for i in 1..=SE_CREE_EL_CERO {
            assert_eq!(m.cero_dudoso(&cero), i < SE_CREE_EL_CERO);
        }
        assert!(paso(&mut m, T + 1000, &cero, Some(&objetivo())).is_empty());
        assert!(m.registro.diario.frenada);
    }

    #[test]
    fn en_el_freno_margen_y_minimo_no_detienen_las_otras_salidas() {
        for codigo in [-2019, -4164] {
            let mut m = motor();
            m.tamano = 14.0;
            m.registro.diario.dia = Some(dia_utc(T));
            m.registro.diario.inicio = Some(50.0);
            let mut c = cuenta(0.25, 44.99);
            for n in 0..27 {
                c.posiciones.insert(format!("E{n:02}USDT"), 0.25);
            }
            let reglas: Mapa<_> = c
                .posiciones
                .keys()
                .map(|s| (s.clone(), reglas_prueba()))
                .collect();
            let decidir = |m: &mut Motor, t, c: &Cuenta| {
                m.resueltas.clear();
                m.decidir(Foto {
                    ahora: t,
                    cuenta: Some(c),
                    objetivo: None,
                    reglas: &reglas,
                    libros: &Mapa::new(),
                    referencia: Some((dia_utc(T), 50.)),
                    confiable: true,
                })
                .unwrap()
            };
            let tanda = decidir(&mut m, T, &c);
            assert_eq!(tanda.len(), 16);
            let p = &tanda[0];
            assert_eq!(p.simbolo, S);
            let cuerpo = json!({"code":codigo}).to_string();
            m.respuesta(p, interpretar(p, 400, &cuerpo), 10);
            // Quedan quince en vuelo. La plaza liberada es para otra salida.
            let otra = decidir(&mut m, T + 250, &c);
            assert_eq!(otra.len(), 1);
            assert!(otra[0].no_abre() && otra[0].simbolo != S);
            for q in tanda[1..].iter().chain(&otra) {
                m.respuesta(
                    q,
                    Ok(Respuesta::Parte {
                        llenado: 0.25,
                        sigue: false,
                    }),
                    300,
                );
                c.posiciones.remove(&q.simbolo);
            }
            let siguen = decidir(&mut m, T + 60_249, &c);
            assert_eq!(siguen.len(), 11);
            assert!(siguen.iter().all(|q| q.simbolo != S && q.no_abre()));
            let nueva = decidir(&mut m, T + 60_250, &c);
            assert_eq!(nueva.len(), 1);
            assert_eq!(nueva[0].simbolo, S);
            assert_ne!(nueva[0].id, p.id);
            assert_eq!(nueva[0].esperado, Some((Lado::Venta, 0.25)));
        }
    }

    #[test]
    fn el_rechazo_gtx_no_retiene_el_cierre_urgente() {
        let mut m = motor();
        let o = de_bolsa(Mapa::new());
        let mut c = cuenta(0.25, 50.);
        for i in 0..27 {
            c.posiciones.insert(format!("E{i:02}USDT"), 0.25);
        }
        let reglas: Mapa<_> = c
            .posiciones
            .keys()
            .map(|s| (s.clone(), reglas_prueba()))
            .collect();
        let decidir = |m: &mut Motor, t, c: &Cuenta| {
            m.resueltas.clear();
            let libros = c
                .posiciones
                .keys()
                .map(|s| (s.clone(), libro(t)[S]))
                .collect();
            m.decidir(Foto {
                ahora: t,
                cuenta: Some(c),
                objetivo: Some(&o),
                reglas: &reglas,
                libros: &libros,
                referencia: Some((dia_utc(T), 50.)),
                confiable: true,
            })
            .unwrap()
        };
        m.tamano = 14.;
        let tanda = decidir(&mut m, T, &c);
        assert_eq!(tanda.len(), 16);
        let p = &tanda[0];
        assert!(p.no_abre() && p.consulta.contains("timeInForce=GTX"));
        m.respuesta(p, interpretar(p, 400, r#"{"code":-5022}"#), 100);
        c.patrimonio = 44.99;
        let v = decidir(&mut m, T + 250, &c);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].simbolo, p.simbolo);
        assert!(v[0].no_abre() && v[0].consulta.contains("type=MARKET"));
        assert!(!m.descansa(&p.simbolo, true, T + 250));
    }

    /// Un rechazo claro no se pregunta: la moneda descansa un minuto y las demás siguen. Si Binance duda,
    /// se pregunta y no se repite.
    #[test]
    fn un_rechazo_claro_descansa_y_uno_dudoso_se_pregunta() {
        let mut m = motor();
        let p = primero(&mut m);
        let (c, o) = (cuenta(0.0, INICIO), objetivo());
        let cruzaria = interpretar(&p, 400, r#"{"code":-5022}"#);
        assert_eq!(cruzaria, Ok(Respuesta::Rechazada(-5022)));
        m.respuesta(&p, cruzaria, 0);
        assert!(m.registro.pendientes.is_empty() && !m.revisar_abiertas());
        let p = paso(&mut m, T + 6_000, &c, Some(&o)).remove(0);
        m.respuesta(&p, interpretar(&p, 400, r#"{"code":-2019}"#), 6_000);
        assert!(paso(&mut m, T + 12_000, &c, Some(&o)).is_empty());
        assert!(paso(&mut m, T + 60_000, &c, Some(&o)).is_empty());
        let p = paso(&mut m, T + 72_001, &c, Some(&o)).remove(0);
        assert_eq!(p.metodo, Metodo::Post);
        for (estado, cuerpo) in [(400, r#"{"code":-1007}"#), (503, r#"{"code":-2019}"#)] {
            assert!(interpretar(&p, estado, cuerpo).is_err());
        }
        m.respuesta(&p, interpretar(&p, 400, r#"{"code":-1007}"#), 72_001);
        let v = paso(&mut m, T + 78_001, &c, Some(&o));
        assert_eq!((v.len(), v[0].metodo, v[0].id), (1, Metodo::Get, p.id));
    }

    #[test]
    fn tramos_firmados_de_la_cuenta_sin_simbolo_y_con_peso_uno() {
        let p = Peticion::privada(Metodo::Get, TRAMOS, String::new()).unwrap();
        assert!(p.firmada && p.consulta.is_empty());
        assert_eq!(
            (p.origen(), p.ruta, p.coste.peso, p.coste.ordenes),
            (TESTNET, "/fapi/v1/leverageBracket", 1, 0)
        );
    }

    #[test]
    fn tras_reiniciar_baja_desde_lo_leido_incluso_sin_posicion() {
        let foto = json!([
            {"symbol": S, "positionAmt": "0", "leverage": "5"},
            {"symbol": S, "positionAmt": "0", "leverage": 5},
            {"symbol": "Y", "leverage": "10"},
            {"symbol": "Z", "leverage": "2"},
            {"symbol": "W"}
        ]);
        let mut b = apalancamientos(filas(&foto).unwrap());
        assert_eq!(siguiente_escalon(&mut b, S), Some(3));
        assert_eq!(siguiente_escalon(&mut b, S), Some(2));
        assert_eq!(siguiente_escalon(&mut b, "Y"), Some(5));
        for s in ["Z", "W", "AUSENTE"] {
            assert_eq!(siguiente_escalon(&mut b, s), None);
        }
    }

    /// Cada moneda baja por su escalera y, al llegar abajo, se queda.
    #[test]
    fn el_apalancamiento_baja_un_escalon_por_rechazo() {
        let mut b = Mapa::from([("X".into(), 20), ("Y".into(), 20)]);
        let mut baja = |s| siguiente_escalon(&mut b, s);
        assert_eq!(
            [baja("X"), baja("X"), baja("Y")],
            [Some(10), Some(5), Some(10)]
        );
        assert_eq!([baja("X"), baja("X"), baja("X")], [Some(3), Some(2), None]);
        // Sin respuesta se vuelve a pedir la misma, salvo que otro rechazo ya bajara más
        repite_escalon(&mut b, "X", 3, 2);
        repite_escalon(&mut b, "Y", 20, 15);
        assert_eq!([b["X"], b["Y"]], [3, 10]);
        let consulta = "symbol=X&leverage=5".to_owned();
        let p = Peticion::privada(Metodo::Post, APALANCAMIENTO, consulta).unwrap();
        assert_eq!((p.origen(), p.coste.ordenes), (TESTNET, 0));
    }

    /// El caso que debe fallar: dar por puesta la palanca que Binance no quiso, o dejar a los demás sin la suya.
    #[tokio::test]
    async fn se_apunta_la_palanca_que_binance_acepta() {
        let mut bolsa = Testnet::nueva("simulada", "simulado").unwrap();
        let catalogo = json!({"symbols": [{"symbol": "X"}, {"symbol": "Y"}, {"symbol": "Z"}]});
        let en_usdc = contrato::EnUsdc::del_catalogo(&catalogo, false).unwrap();
        assert!(bolsa.en_usdc.set(en_usdc).is_ok());
        let contesta = |r| (Metodo::Post, APALANCAMIENTO, r);
        bolsa.respuestas = Some(Mutex::new(
            [
                contesta(Ok(r#"{"leverage":50}"#.into())),
                contesta(Err("sin turno".into())),
                contesta(Ok(r#"{"leverage":75}"#.into())),
            ]
            .into(),
        ));
        let tenia = ["X", "Y", "Z"].map(|s| (s.to_owned(), 20));
        *oido::abre(&bolsa.apalancamientos) = tenia.into();
        let faltan = [("X", 50), ("Y", 50), ("Z", 75)].map(|(s, x)| (s.to_owned(), x));
        bolsa.sube_palancas(faltan.into()).await;
        let queda = oido::abre(&bolsa.apalancamientos).clone();
        assert_eq!([queda["X"], queda["Y"], queda["Z"]], [50, 20, 75]);
        assert!(oido::abre(bolsa.respuestas.as_ref().unwrap()).is_empty());
    }

    /// Rechazada una vez tras otra, descansa el doble cada vez, hasta 32 minutos. Una que entra lo borra.
    #[test]
    fn una_moneda_rechazada_siempre_se_intenta_cada_vez_menos() {
        let mut m = motor();
        let (c, o) = (cuenta(0.0, INICIO), objetivo());
        let mut p = primero(&mut m);
        let mut t = T;
        for minutos in [1, 2, 4, 8, 16, 32, 32] {
            m.respuesta(&p, interpretar(&p, 400, r#"{"code":-2027}"#), t - T);
            t += 1_000;
            assert!(paso(&mut m, t, &c, Some(&o)).is_empty());
            // Lo que no dejaron fue abrir: cerrar no espera nada
            assert_eq!(m.castigo[S], (0, t + minutos * 60_000));
            assert!(!m.descansa(S, true, t) && m.descansa(S, false, t));
            assert!(paso(&mut m, t + minutos * 60_000 - 1, &c, Some(&o)).is_empty());
            t += minutos * 60_000 + 6_000;
            p = paso(&mut m, t, &c, Some(&o)).remove(0);
            assert_eq!(p.metodo, Metodo::Post);
        }
        let puesta = Ok(Respuesta::Parte {
            llenado: 0.0,
            sigue: true,
        });
        m.respuesta(&p, puesta, t - T);
        assert!(m.seguidas.is_empty());

        // Si lo rechazado fue cerrar, cerrar no espera más de un minuto, aunque la moneda descanse media hora.
        let mut m = motor();
        m.castigo.insert(S.into(), (T, T + 32 * 60_000));
        let cierre = || Pedido::cierre(S, 1.0, 99, Some(reglas_prueba())).unwrap();
        let mut salen = |ahora| m.programar(ahora, vec![(0, cierre(), 0.)], true).len();
        assert_eq!((salen(T + 59_999), salen(T + 60_000)), (0, 1));
        m.respuesta(&cierre(), Ok(Respuesta::Rechazada(-1111)), 60_000);
        paso(&mut m, T + 61_000, &cuenta(1.0, INICIO), Some(&o));
        assert_eq!(m.castigo[S].0, T + 61_000);
    }

    /// Dieciséis entradas que el mercado rechaza una y otra vez, y una salida que va detrás por orden alfabético: sale en el
    /// primer turno. Escenario del informe 2102 de Codex.
    #[test]
    fn una_salida_no_pierde_el_turno_con_las_entradas() {
        let mut m = motor();
        let mut c = cuenta(0.0, 50.0);
        c.posiciones.insert("ZUSDT".into(), 0.1);
        let mut o = de_bolsa(Mapa::from([("ZUSDT".into(), (0.0, 100.0))]));
        for i in 0..=MAX_ENVIOS {
            let peso = if i % 2 == 0 { 0.02 } else { -0.02 };
            o.pesos.insert(format!("A{i:02}USDT"), (peso, 100.0));
        }
        let reglas = (o.pesos.keys())
            .map(|s| (s.clone(), reglas_prueba()))
            .collect();
        let mut r = Ronda::nueva(&o, &c, &reglas, 7, 14.0).unwrap();
        r.mueve(&o.pesos, 700.0, true);
        m.ronda = Some(r);
        let mut turno = |t: u64| {
            let l = libro(t)[S];
            let libros = o.pesos.keys().map(|s| (s.clone(), l)).collect();
            let salen = m.gestionar(t, &libros, false, None).unwrap();
            assert!(salen.len() <= MAX_ENVIOS);
            for p in &salen {
                m.respuesta(p, Ok(Respuesta::Rechazada(CRUZARIA)), t - T);
            }
            salen.into_iter().map(|p| p.simbolo).collect::<Vec<_>>()
        };
        let primero = turno(T);
        assert_eq!((primero.len(), primero[0].as_str()), (MAX_ENVIOS, "ZUSDT"));
        // Las que no cupieron no empiezan ninguna calma: salen en el turno siguiente
        assert_eq!(turno(T + 1_000), ["A15USDT", "A16USDT"]);
    }

    #[test]
    fn la_direccion_no_pisa_el_diario_ni_por_otro_camino() {
        let c = std::env::temp_dir().join(format!("direccion_{}", std::process::id()));
        std::fs::create_dir_all(c.join("otra")).unwrap();
        let (diario, rodeo) = (c.join("estado.json"), c.join("otra/../estado.json"));
        assert!(mismo_destino(&diario, &rodeo) && mismo_destino(Path::new("x"), Path::new("./x")));
        assert!(!mismo_destino(&diario, &c.join("alto")) && !se_pisan(&diario, &c.join("alto")));
        assert!(
            se_pisan(&c.join("a"), &c.join("a.tmp")) && se_pisan(&c.join("a.tmp"), &c.join("a"))
        );
        assert_eq!(
            mismo_destino(&diario, &c.join("ESTADO.json")),
            cfg!(windows)
        );
        std::fs::write(&diario, r#"{"cuenta":"x"}"#).unwrap();
        assert!(publicar_direccion(&rodeo, "{\"vela\":1,\"pesos\":{}}").is_err());
        assert_eq!(std::fs::read(&diario).unwrap(), br#"{"cuenta":"x"}"#);
        for vela in ["{\"vela\":1,\"pesos\":{}}", "{\"vela\":2,\"pesos\":{}}"] {
            publicar_direccion(&c.join("direccion.json"), vela).unwrap();
        }
        assert!(std::fs::read(c.join("direccion.json"))
            .unwrap()
            .starts_with(b"{\"vela\":2"));
        std::fs::remove_dir_all(&c).unwrap();
    }

    #[test]
    fn el_cerrojo_tomado_delata_a_la_cartera_en_marcha() {
        let c = std::env::temp_dir().join(format!("cerrojo_{}", std::process::id()));
        std::fs::create_dir_all(&c).unwrap();
        assert!(!hay_cartera_en_marcha(&c.join("no_existe")) && !hay_cartera_en_marcha(&c));
        let toma = |nombre: &str| {
            let f = std::fs::File::create(c.join(nombre)).unwrap();
            f.try_lock().unwrap();
            f
        };
        let ajeno = toma("otra_cosa.lock");
        assert!(!hay_cartera_en_marcha(&c));
        let suyo = toma("cartera_seis_0011223344556677.lock");
        assert!(hay_cartera_en_marcha(&c));
        drop((ajeno, suyo));
        assert!(
            !hay_cartera_en_marcha(&c),
            "el archivo se queda y el cerrojo no"
        );
        std::fs::remove_dir_all(&c).unwrap();
    }

    #[test]
    fn seleccion_por_dinero_determinista_y_sin_las_que_la_bolsa_real_no_tiene() {
        let mut reglas = Mapa::new();
        let mut filas = Vec::new();
        for i in 0..=CANDIDATAS {
            let s = format!("MON{i:03}USDT");
            reglas.insert(s.clone(), reglas_prueba());
            filas.push(json!({"symbol":s,"quoteVolume":i+1}));
        }
        let elegidas = mas_dinero(&Value::Array(filas.clone()), &reglas, T).unwrap();
        assert_eq!(elegidas.len(), CANDIDATAS);
        assert_eq!(elegidas[0], "MON160USDT");
        assert_eq!(elegidas[CANDIDATAS - 1], "MON001USDT");
        filas.pop();
        let elegidas = mas_dinero(&Value::Array(filas), &reglas, T).unwrap();
        assert_eq!(elegidas.len(), CANDIDATAS);
        assert_eq!(elegidas[0], "MON159USDT");
    }

    #[test]
    fn cada_orden_dice_su_lado_y_un_cierre_no_puede_abrir() {
        for (lado, reduce, texto) in [
            (Lado::Compra, false, "side=BUY&positionSide=LONG"),
            (Lado::Compra, true, "side=BUY&positionSide=SHORT"),
            (Lado::Venta, false, "side=SELL&positionSide=SHORT"),
            (Lado::Venta, true, "side=SELL&positionSide=LONG"),
        ] {
            let m = Mandato::Poner {
                moneda: 0,
                id: 7,
                lado,
                cantidad: 0.5,
                precio: 100.0,
                solo_reduce: reduce,
            };
            let p = Pedido::de_mesa(S, m, Some(reglas_prueba())).unwrap();
            let q: Vec<_> = p.consulta.split('&').collect();
            assert!(texto.split('&').all(|x| q.contains(&x)), "{}", p.consulta);
            assert!(!p.consulta.contains("reduceOnly"));
            assert_eq!(p.no_abre(), reduce);
        }
    }

    #[test]
    fn cero_usdt_con_usdc_conserva_el_cierre_y_no_reabre() {
        for (saldo, queda) in [("0", 50.0), ("-5", 45.0)] {
            cierra_y_no_reabre(saldo, queda);
        }
        // Otra garantía a deber no toca los USDT que hay
        let foto = json!({"multiAssetsMargin": true, "positions": [],
            "assets": [{"asset":"USDT","walletBalance":"9","unrealizedProfit":"0"},
                       {"asset":"USDC","walletBalance":"-5","unrealizedProfit":"0"}]});
        let c = leer_cuenta(&foto.to_string(), &ReservaSeis::default(), true).unwrap();
        assert!(!c.solo_cierre && c.patrimonio == 9.0);
    }

    fn cierra_y_no_reabre(saldo: &str, queda: f64) {
        let foto = json!({
            "multiAssetsMargin": true, "totalWalletBalance": "50",
            "assets": [{"asset":"USDT","walletBalance":saldo,"unrealizedProfit":"0"},
                       {"asset":"USDC","walletBalance":"50","unrealizedProfit":"0"}],
            "positions": [{"symbol":S,"positionSide":"LONG","positionAmt":"0.1","unrealizedProfit":"0"}]
        });
        let mut c = leer_cuenta(&foto.to_string(), &ReservaSeis::default(), false)
            .expect("un saldo nulo no borra la posición");
        let nombres = json!({"symbols":[{"symbol":S},{"symbol":"BTCUSDC"}]});
        let ruta = contrato::EnUsdc::del_catalogo(&nombres, false).unwrap();
        c.patrimonio += ruta.dinero(&foto).unwrap();
        assert_eq!((c.patrimonio, c.solo_cierre), (queda, true));
        let mut m = motor();
        m.registro.diario.dia = Some(dia_utc(T));
        m.registro.diario.inicio = Some(50.0);
        let v = paso(&mut m, T, &c, Some(&objetivo()));
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].esperado, Some((Lado::Venta, 0.1)));
        assert!(v[0].consulta.contains("type=MARKET") && cierra(&v[0].consulta));
        m.respuesta(
            &v[0],
            Ok(Respuesta::Parte {
                llenado: 0.1,
                sigue: false,
            }),
            100,
        );
        c.posiciones.clear();
        assert!(paso(&mut m, T + 1000, &c, Some(&objetivo())).is_empty());
        assert!(m.registro.diario.frenada);
        let mut rota = foto;
        rota["assets"][0]["walletBalance"] = Value::Null;
        assert!(leer_cuenta(&rota.to_string(), &ReservaSeis::default(), false).is_err());
    }

    #[test]
    fn lee_los_dos_lados_y_rechaza_la_cuenta_de_uno() {
        let leer = |filas: &str| {
            leer_cuenta(
                &format!(
                    r#"{{"assets":[{{"asset":"USDT","walletBalance":"10","unrealizedProfit":"0"}}],
                    "positions":[{filas}]}}"#
                ),
                &ReservaSeis::default(),
                false,
            )
        };
        let fila = |lado: &str, q: &str| {
            format!(
                r#"{{"symbol":"BTCUSDT","positionSide":"{lado}","positionAmt":"{q}","unrealizedProfit":"0"}}"#
            )
        };
        let dos = |l: &str, s: &str| leer(&format!("{},{}", fila("LONG", l), fila("SHORT", s)));
        assert_eq!(dos("0", "0").unwrap().posiciones.len(), 0);
        assert_eq!(dos("0.9", "0").unwrap().posiciones[S], 0.9);
        assert_eq!(dos("0", "-0.4").unwrap().posiciones[S], -0.4);
        // Los dos a la vez: primero el mayor, y la lectura siguiente enseña el otro.
        assert_eq!(dos("0.3", "-0.4").unwrap().posiciones[S], -0.4);
        // Iguales: siempre el largo, venga en el orden que venga.
        let iguales = dos("0.4", "-0.4").unwrap();
        assert!(iguales.dobles && !dos("0.4", "0").unwrap().dobles);
        assert_eq!(iguales.posiciones[S], 0.4);
        for v in [[0.4, -0.4], [-0.4, 0.4]] {
            assert_eq!(una_por_moneda(v.map(|q| (S.into(), q)))[S], 0.4);
        }
        assert!(dos("-0.9", "0").is_err());
        assert!(leer(&fila("BOTH", "0")).is_err());
    }

    #[test]
    fn un_envio_interrumpido_se_pregunta_en_vez_de_olvidarse() {
        let mut m = motor();
        let p = primero(&mut m);
        m.preguntar_todo(20_000);
        let v = paso(&mut m, T + 1000, &cuenta(0.0, INICIO), Some(&objetivo()));
        assert_eq!((v.len(), v[0].metodo, v[0].id), (1, Metodo::Get, p.id));
        // Puede seguir en camino: no se da por perdido hasta pasados los diez segundos desde ahora.
        for (t, paso) in [
            (NO_LLEGA_MS - 1, Paso::Preguntar),
            (NO_LLEGA_MS, Paso::Contrastar),
        ] {
            m.respuesta(&v[0], Ok(Respuesta::Ausente), 20_000 + t);
            assert_eq!(m.seguimiento[&p.id].paso, paso, "{t}");
        }
    }

    #[test]
    fn con_los_dos_lados_abiertos_se_cierra_y_no_se_abre() {
        let mut m = motor();
        let mut c = cuenta(0.9, INICIO);
        c.dobles = true;
        let v = paso(&mut m, T, &c, Some(&objetivo()));
        assert_eq!((v.len(), v[0].no_abre()), (1, true));
        assert!(m.registro.diario.liquidando && m.ronda.is_none());
    }

    #[test]
    fn un_libro_que_se_va_despues_de_decidir_no_recibe_ordenes() {
        for (compra, venta, sale) in [
            (100.0, 101.0, 1), // hueco del 1 % justo y a medio punto del precio real
            (100.0, 101.1, 0), // hueco
            (106.0, 106.1, 0), // lejos por arriba
            (94.0, 94.1, 0),   // lejos por abajo
        ] {
            let mut m = motor();
            let mut l = libro(T);
            *l.get_mut(S).unwrap() = Cotizacion {
                compra,
                venta,
                hora_ms: T,
            };
            let p = m
                .decidir(Foto {
                    ahora: T,
                    cuenta: Some(&cuenta(0.0, INICIO)),
                    objetivo: Some(&objetivo()),
                    reglas: &contratos(),
                    libros: &l,
                    referencia: Some((dia_utc(T), INICIO)),
                    confiable: true,
                })
                .unwrap();
            assert_eq!(p.len(), sale, "{compra} {venta}");
        }
    }

    #[test]
    fn una_moneda_retirada_deja_de_preguntarse() {
        let mut p = Pedido::seguimiento(S, 7, false);
        let cuerpo = r#"{"code":-1121,"msg":"Invalid symbol."}"#;
        assert_eq!(interpretar(&p, 400, cuerpo), Ok(Respuesta::Ausente));
        p.metodo = Metodo::Delete;
        assert!(interpretar(&p, 400, cuerpo).is_err());
    }

    fn contrato(s: &str, paso: &str, mercado: &str, minimo: &str) -> Value {
        json!({"symbol":s,"status":"TRADING","contractType":"PERPETUAL","quoteAsset":"USDT",
            "marginAsset":"USDT","underlyingType":"COIN","onboardDate":0,"filters":[
            {"filterType":"PRICE_FILTER","tickSize":"0.01","minPrice":"0.01","maxPrice":"100000"},
            {"filterType":"LOT_SIZE","stepSize":paso,"minQty":minimo,"maxQty":"1000"},
            {"filterType":"MARKET_LOT_SIZE","stepSize":mercado,"minQty":mercado,"maxQty":"1000"},
            {"filterType":"PERCENT_PRICE","multiplierUp":"1.10","multiplierDown":"0.90"},
            {"filterType":"MIN_NOTIONAL","notional":"5"}]})
    }

    /// En la foto del 24 de diciembre: ARK tiene dos lotes, 3 y 1, y SPELL pide 100 de golpe con paso 1.
    #[test]
    fn lo_que_podria_dejar_un_resto_no_entra() {
        let c = catalogo(&json!({"symbols":[
            contrato("ARKUSDT", "3", "1", "3"),
            contrato("SPELLUSDT", "1", "1", "100"),
            contrato(S, "0.001", "0.001", "0")
        ]}));
        assert_eq!(c.unwrap().keys().collect::<Vec<_>>(), [S]);
    }

    struct CuentaSimulada {
        /// Cuántas veces falla todavía la comprobación de la cuenta.
        fallos: Mutex<u32>,
        posicion: Mutex<f64>,
        enviadas: Mutex<Vec<String>>,
        /// Con libro, si alguien llena las órdenes que esperan en él.
        espera: Option<bool>,
        /// Cuántas lecturas de la cuenta dicen cero dólares, desde el primer minuto.
        ceros: Mutex<u32>,
        origen: Instant,
    }

    impl Bolsa for CuentaSimulada {
        async fn tramos(&self) -> Resultado<mantenimiento::Tablas> {
            tramos_simulados([S.into()], 20, 1e9)
        }
        fn ahora(&self) -> u64 {
            T + self.origen.elapsed().as_millis() as u64
        }
        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            match dato {
                Dato::Hora => Ok(json!({})),
                Dato::Catalogo => Ok(json!({"symbols":[contrato(S,"0.001","0.001","0.001")]})),
                Dato::Velas { n, .. } => Ok(vec![json!([0, 0, 0, 0, "100"]); n].into()),
                Dato::Libros if self.espera.is_some() => {
                    Ok(json!([{"symbol": S, "bidPrice": "99.9", "askPrice": "100.1"}]))
                }
                _ => Err("sin mercado".into()),
            }
        }
        /// Todo lo mandado se llenó cruzando, a 99,9.
        async fn tratos(&self, _: &str, _: u64, _: u64) -> Resultado<Value> {
            let trato = |q: &String| {
                let dato = |k: &str| q.split('&').find_map(|p| p.strip_prefix(k)).unwrap();
                json!({"side": dato("side="), "maker": false, "qty": dato("quantity="), "price": "99.9",
                    "commission": "0.04", "commissionAsset": "USDT"})
            };
            Ok(self.enviadas.lock().unwrap().iter().map(trato).collect())
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            let c = cuenta(*self.posicion.lock().unwrap(), INICIO);
            let mut n = self.ceros.lock().unwrap();
            if *n == 0 || self.ahora() < T + MINUTO_MS {
                return Ok(c);
            }
            *n -= 1;
            Ok(Cuenta {
                solo_cierre: true,
                patrimonio: 0.0,
                ..c
            })
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Ok(Abiertas::new())
        }
        async fn reservada(&self) -> Resultado<()> {
            let mut n = self.fallos.lock().unwrap();
            if *n == 0 {
                return Ok(());
            }
            if *n != u32::MAX {
                *n -= 1;
            }
            Err("HTTP 503".into())
        }
        async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
            let quieta = self.espera == Some(false) && !p.consulta.contains("type=MARKET");
            if quieta && p.metodo != Metodo::Post {
                let sigue = p.metodo != Metodo::Delete;
                return Ok(Respuesta::Parte {
                    llenado: 0.0,
                    sigue,
                });
            }
            let hora = (self.ahora() - T) / MINUTO_MS;
            (self.enviadas.lock().unwrap()).push(format!("{hora} {}", p.consulta));
            if quieta {
                return Ok(Respuesta::Parte {
                    llenado: 0.0,
                    sigue: true,
                });
            }
            let (lado, q) = p.esperado.ok_or("sólo se esperan cierres")?;
            *self.posicion.lock().unwrap() += if lado == Lado::Compra { q } else { -q };
            Ok(Respuesta::Parte {
                llenado: q,
                sigue: false,
            })
        }
    }

    fn simulada(fallos: u32) -> Arc<CuentaSimulada> {
        Arc::new(CuentaSimulada {
            fallos: Mutex::new(fallos),
            posicion: Mutex::new(0.9),
            enviadas: Mutex::default(),
            espera: None,
            ceros: Mutex::default(),
            origen: Instant::now(),
        })
    }

    /// El caso que debe fallar: el programa usa una lectura suelta con cero dólares, y vende lo que llevaba.
    #[tokio::test(start_paused = true)]
    async fn con_un_cero_suelto_se_sigue_igual_y_con_cinco_seguidos_se_cierra() {
        for (ceros, minuto) in [(0, "20 "), (1, "20 "), (4, "20 "), (5, "1 ")] {
            let mut b = simulada(0);
            let suya = Arc::get_mut(&mut b).unwrap();
            (suya.espera, suya.ceros) = (Some(true), Mutex::new(ceros));
            let carpeta = carpeta_propia();
            let config = Configuracion {
                activa: true,
                estado: &carpeta.join("estado.json"),
                alto: &carpeta.join("ALTO"),
                hasta: Some(T + 20 * MINUTO_MS),
                referencia: Some((dia_utc(T), INICIO)),
                ..Default::default()
            };
            let seis = Arc::new(seis_nulo());
            let fin = vigilar(Arc::clone(&b), seis, motor().registro, config).await;
            assert!(fin.is_ok() && *b.posicion.lock().unwrap() == 0.0);
            let v = b.enviadas.lock().unwrap();
            assert!(v[0].starts_with(minuto), "{ceros} {v:?}");
        }
    }

    /// Desde diez minutos antes de la hora sale esperando en el libro. El caso que debe fallar: nadie la compra, y la
    /// corrida termina con ella puesta, o no termina.
    #[tokio::test(start_paused = true)]
    async fn antes_de_terminar_se_recoge_con_calma() {
        for (llenan, recoge) in [(true, 10), (false, 10), (true, 0)] {
            let mut b = simulada(0);
            Arc::get_mut(&mut b).unwrap().espera = Some(llenan);
            let carpeta = carpeta_propia();
            let config = Configuracion {
                activa: true,
                estado: &carpeta.join("estado.json"),
                alto: &carpeta.join("ALTO"),
                hasta: Some(T + 20 * MINUTO_MS),
                recoge,
                referencia: Some((dia_utc(T), INICIO)),
                ..Default::default()
            };
            let seis = Arc::new(seis_nulo());
            let fin = vigilar(Arc::clone(&b), seis, motor().registro, config).await;
            assert!(fin.is_ok() && *b.posicion.lock().unwrap() == 0.0);
            let v = b.enviadas.lock().unwrap();
            let sale = |q: &String, tipo: &str| {
                let (hora, orden) = q.split_once(' ').unwrap();
                assert!(orden.contains("side=SELL") && orden.contains(tipo), "{q}");
                hora.parse::<u64>().unwrap()
            };
            match (llenan, recoge) {
                (_, 0) => assert!(v.len() == 1 && sale(&v[0], "type=MARKET") == 20, "{v:?}"),
                (true, _) => assert!(v.len() == 1 && sale(&v[0], "GTX") == 10, "{v:?}"),
                (false, _) => {
                    let (ultima, antes) = v.split_last().unwrap();
                    assert!(
                        sale(ultima, "type=MARKET") == 20 && !antes.is_empty(),
                        "{v:?}"
                    );
                    assert!(antes.iter().all(|q| (10..20).contains(&sale(q, "GTX"))));
                }
            }
        }
    }

    /// Se cayó con 0,9 abiertos y al volver Binance falla. Un fallo pasajero o uno que no se va: en los dos
    /// casos cierra antes de irse. Sin diario no hay nada suyo y se va sin tocar nada.
    #[tokio::test]
    async fn al_retomar_un_fallo_de_binance_no_la_echa_con_algo_abierto() {
        // Sin hora de cierre, el fallo que no se va es lo único que la hace cerrar.
        for (fallos, retoma, hasta, queda, aviso) in [
            (1, true, Some(T), 0.0, Ok(None)),
            (u32::MAX, true, None, 0.0, Ok(Some("HTTP 503".to_owned()))),
            (5, false, Some(T), 0.0, Ok(None)),
            (6, false, None, 0.9, Err("HTTP 503".to_owned())),
        ] {
            let b = simulada(fallos);
            let carpeta = carpeta_propia();
            let config = Configuracion {
                estado: &carpeta.join("estado.json"),
                alto: &carpeta.join("ALTO"),
                hasta,
                ..Default::default()
            };
            let registro = motor().registro;
            let fin = llevar(
                Arc::clone(&b),
                Arc::new(seis_nulo()),
                registro,
                retoma,
                config,
            );
            let fin = tokio::time::timeout(Duration::from_secs(20), fin).await;
            assert_eq!(fin.expect("no termina"), aviso);
            assert_eq!(*b.posicion.lock().unwrap(), queda);
            assert_eq!(b.enviadas.lock().unwrap().len(), usize::from(queda == 0.0));
        }
    }

    /// Llega la hora de terminar con una posición abierta y el diario no se puede escribir (la carpeta no
    /// existe): se cierra igual, y sólo entonces termina.
    #[tokio::test]
    async fn sin_poder_guardar_el_diario_cierra_y_termina() {
        let carpeta = carpeta_propia();
        let config = Configuracion {
            estado: &carpeta.join("estado.json"),
            alto: &carpeta.join("ALTO"),
            hasta: Some(T),
            referencia: Some((dia_utc(T), INICIO)),
            ..Default::default()
        };
        let b = simulada(0);
        let fin = vigilar(
            Arc::clone(&b),
            Arc::new(seis_nulo()),
            motor().registro,
            config,
        );
        let fin = tokio::time::timeout(Duration::from_secs(20), fin).await;
        assert!(fin.expect("no termina").is_ok());
        let v = b.enviadas.lock().unwrap();
        assert_eq!(v.len(), 1, "{v:?}");
        assert!(v[0].contains("side=SELL") && v[0].contains("&quantity=0.900&positionSide=LONG"));
        assert_eq!(*b.posicion.lock().unwrap(), 0.0);
    }

    /// El cierre también cuesta, y es lo último que se apunta antes de irse.
    #[tokio::test]
    async fn lo_que_costo_cerrar_queda_apuntado() {
        let carpeta = std::env::temp_dir().join(format!("cartera_apunta_{}", std::process::id()));
        std::fs::create_dir_all(&carpeta).unwrap();
        let config = Configuracion {
            estado: &carpeta.join("estado.json"),
            alto: &carpeta.join("ALTO"),
            hasta: Some(T),
            ..Default::default()
        };
        let fin = vigilar(simulada(0), Arc::new(seis_nulo()), motor().registro, config);
        let fin = tokio::time::timeout(Duration::from_secs(20), fin).await;
        assert!(fin.expect("no termina").is_ok());
        let texto = std::fs::read_to_string(carpeta.join("detalle.jsonl")).unwrap();
        std::fs::remove_dir_all(&carpeta).unwrap();
        let v: Value = serde_json::from_str(texto.trim_end()).unwrap();
        assert_eq!(v["corte_ms"], corte(T) + HORA_MS);
        assert_eq!(v["precios"][S], json!([100.0, 100.0]));
        assert_eq!(v["hechos"]["posiciones_fin"], json!({}));
        assert_eq!(
            v["hechos"]["ejecuciones"],
            json!([{"moneda": S, "cantidad": -0.9, "precio": 99.9, "comision": 0.04, "espera": false}])
        );
    }

    #[derive(Default)]
    struct MercadoSimulado {
        monedas: Vec<&'static str>,
        paginas: Mutex<Vec<(u64, usize, bool)>>,
        pagos: Mutex<Vec<u64>>,
        /// Lo que tarda cada plaza en contestar por una moneda
        tarda: [Duration; PLAZAS],
        /// Binance deja de contestar por las que empiezan por MAL
        sin_red: bool,
        /// Las veces que la plaza va a fallar todavía por Z
        tropiezos: Mutex<u32>,
    }

    /// El caso que debe fallar: una plaza lenta retrasa medio minuto y nada más. Lo que ya había contestado vale, y
    /// la vez siguiente se empieza por las que se quedaron sin preguntar.
    #[tokio::test(start_paused = true)]
    async fn una_plaza_lenta_retrasa_medio_minuto_y_nada_mas() {
        let b = MercadoSimulado {
            monedas: vec!["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"],
            tarda: [Duration::from_secs(1), Duration::from_secs(11)],
            ..Default::default()
        };
        let una = |s: &&str| (s.to_string(), reglas_prueba());
        let reglas = b.monedas.iter().map(una).collect();
        let (mut cache, empezo) = (Mapa::new(), Instant::now());
        let _ = calcular(&b, &seis_nulo(), &reglas, corte(T), &mut cache).await;
        assert_eq!(empezo.elapsed(), fuera::PACIENCIA);
        let fin = corte(T) + HORA_MS;
        let nombres: Vec<String> = b.monedas.iter().map(|s| s.to_string()).collect();
        let al_dia = |p| fuera::faltan(&nombres, p, fin, &cache);
        let cuantas = |p| al_dia(p).iter().filter(|x| x.1 == fin - PERIODO).count();
        assert_eq!([cuantas(0), cuantas(1)], [10, 2]);
        assert_eq!(
            al_dia(1)[8..].iter().map(|x| &x.0).collect::<Vec<_>>(),
            ["A", "B"]
        );
    }

    /// Las que tienen ya la última vela de la primera plaza.
    fn con_plaza(b: &MercadoSimulado, cache: &Mapa<Historia>) -> usize {
        let (fin, nombres) = (corte(T) + HORA_MS, b.monedas.iter().map(|s| s.to_string()));
        let v = fuera::faltan(&nombres.collect::<Vec<_>>(), 0, fin, cache);
        v.iter().filter(|x| x.1 == fin - PERIODO).count()
    }

    /// El caso que debe fallar: cinco monedas rotas que van siempre delante dejarían muda a la plaza para siempre.
    #[tokio::test(start_paused = true)]
    async fn las_que_fallan_siempre_no_callan_a_las_demas() {
        let b = MercadoSimulado {
            monedas: vec!["0A", "0B", "0C", "0D", "0E", "A", "B", "C", "D", "E"],
            ..Default::default()
        };
        let una = |s: &&str| (s.to_string(), reglas_prueba());
        let reglas = b.monedas.iter().map(una).collect();
        let mut cache = Mapa::new();
        for quedan in [0, 5, 5] {
            let _ = calcular(&b, &seis_nulo(), &reglas, corte(T), &mut cache).await;
            assert_eq!(con_plaza(&b, &cache), quedan);
        }
    }

    /// El caso que debe fallar: la página que ya llegó no se tira porque la plaza se quede colgada en la siguiente.
    #[tokio::test(start_paused = true)]
    async fn una_pagina_que_ya_llego_no_se_pierde() {
        let b = MercadoSimulado {
            monedas: vec!["A", "A MEDIAS", "B", "C", "D", "E", "F", "G", "H", "I"],
            ..Default::default()
        };
        let una = |s: &&str| (s.to_string(), reglas_prueba());
        let reglas = b.monedas.iter().map(una).collect();
        let mut cache = Mapa::new();
        let _ = calcular(&b, &seis_nulo(), &reglas, corte(T), &mut cache).await;
        assert_eq!(con_plaza(&b, &cache), 2);
    }

    /// Y otro: la que falla una sola vez se queda detrás de cinco rotas, y nadie vuelve a preguntar por ella.
    #[tokio::test(start_paused = true)]
    async fn la_que_falla_una_vez_vuelve_aunque_haya_cinco_rotas() {
        let b = MercadoSimulado {
            monedas: vec!["0A", "0B", "0C", "0D", "0E", "A", "B", "C", "D", "Z"],
            tarda: [Duration::from_secs(1), Duration::ZERO],
            tropiezos: Mutex::new(1),
            ..Default::default()
        };
        let una = |s: &&str| (s.to_string(), reglas_prueba());
        let reglas = b.monedas.iter().map(una).collect();
        let mut cache = Mapa::new();
        for _ in 0..4 {
            let _ = calcular(&b, &seis_nulo(), &reglas, corte(T), &mut cache).await;
        }
        assert_eq!(*b.tropiezos.lock().unwrap(), 0);
        assert_eq!(con_plaza(&b, &cache), 5);
    }

    #[tokio::test(start_paused = true)]
    async fn si_falla_binance_lo_de_las_plazas_se_queda() {
        let mut b = MercadoSimulado {
            monedas: vec!["A", "B", "C", "D", "E", "F", "G", "H", "I", "MAL"],
            tarda: [Duration::from_secs(100); PLAZAS],
            ..Default::default()
        };
        let una = |s: &&str| (s.to_string(), reglas_prueba());
        let reglas = b.monedas.iter().map(una).collect();
        let mut cache = Mapa::new();
        let _ = calcular(&b, &seis_nulo(), &reglas, corte(T), &mut cache).await;
        assert_eq!(con_plaza(&b, &cache), 0);
        (b.tarda, b.sin_red) = (Default::default(), true);
        let r = calcular(&b, &seis_nulo(), &reglas, corte(T), &mut cache).await;
        assert_eq!(r.err().as_deref(), Some("sin red"));
        assert_eq!(con_plaza(&b, &cache), 9);
    }

    impl Bolsa for MercadoSimulado {
        async fn tramos(&self) -> Resultado<mantenimiento::Tablas> {
            tramos_simulados(self.monedas.iter().map(|s| s.to_string()), 20, 1e9)
        }
        async fn fuera(&self, p: usize, s: &str, _: u64, z: u64) -> Resultado<fuera::Velas> {
            if s.starts_with('0') {
                return Err("rota".into());
            }
            if s == "Z" && p == 0 && *self.tropiezos.lock().unwrap() > 0 {
                *self.tropiezos.lock().unwrap() -= 1;
                return Err("un tropiezo".into());
            }
            let ultima = z == corte(T) + HORA_MS;
            if p == 0 && s == "A MEDIAS" && !ultima {
                return std::future::pending().await;
            }
            if ultima {
                tokio::time::sleep(self.tarda[p]).await;
            }
            Ok(vec![(z, [1.0, 1.0])])
        }

        fn ahora(&self) -> u64 {
            T
        }

        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            match dato {
                Dato::Volumen => Ok(Value::Array(
                    (self.monedas.iter())
                        .map(|s| json!({"symbol":s,"quoteVolume":1}))
                        .collect(),
                )),
                Dato::Libros => Ok(Value::Array(
                    (self.monedas.iter())
                        .map(|s| {
                            let (compra, venta) = match *s {
                                "HUECO" => (9.0, 11.0),
                                "LEJOS" => (20.0, 20.01),
                                _ => (10.0, 10.01),
                            };
                            json!({"symbol":s,"bidPrice":compra,"askPrice":venta})
                        })
                        .collect(),
                )),
                Dato::Velas { simbolo, .. } if simbolo.starts_with("MAL") && self.sin_red => {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    Err("sin red".into())
                }
                Dato::Velas { simbolo, .. } if simbolo.starts_with("MAL") => Ok(json!([])),
                Dato::Velas {
                    desde, n, prima, ..
                } => {
                    self.paginas.lock().unwrap().push((desde, n, prima));
                    Ok(Value::Array(
                        (0..n)
                            .map(|i| {
                                let t = desde + i as u64 * HORA_MS;
                                if prima {
                                    json!([t, 0, 0, 0, "-0.0001"])
                                } else {
                                    json!([
                                        t,
                                        10,
                                        12,
                                        8,
                                        10,
                                        0,
                                        t + HORA_MS - 1,
                                        1000,
                                        t / HORA_MS,
                                        0,
                                        400
                                    ])
                                }
                            })
                            .collect(),
                    ))
                }
                Dato::Pagos {
                    simbolo,
                    desde,
                    hasta,
                } => {
                    self.pagos.lock().unwrap().push(desde);
                    let intervalo = 8 * HORA_MS;
                    let primero = desde.div_ceil(intervalo) * intervalo;
                    Ok(Value::Array(
                        (primero..=hasta)
                            .step_by(intervalo as usize)
                            .take(PAGOS)
                            .map(
                                |t| json!({"symbol":simbolo,"fundingTime":t,"fundingRate":"0.001"}),
                            )
                            .collect(),
                    ))
                }
                _ => Err("consulta de mercado inesperada".into()),
            }
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            unreachable!()
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            unreachable!()
        }
        async fn reservada(&self) -> Resultado<()> {
            unreachable!()
        }
        async fn orden(&self, _: &Pedido) -> Resultado<Respuesta> {
            unreachable!()
        }
    }

    #[tokio::test]
    async fn cache_incremental_con_financiacion_paginada_sin_red() {
        let b = MercadoSimulado::default();
        let mut series = Mapa::new();
        let t = corte(T) + HORA_MS;
        assert_eq!(completar(&b, S, 0, t, &mut series).await.unwrap(), None);
        assert_eq!(b.paginas.lock().unwrap().len(), 4); // dos de velas y dos de prima
        assert_eq!(b.pagos.lock().unwrap().len(), 2);
        let r = completar(&b, S, 0, t + PERIODO, &mut series).await;
        assert_eq!(r.unwrap(), None);
        let r = completar(&b, S, 0, t + PERIODO, &mut series).await;
        assert_eq!(r.unwrap(), None);
        let paginas = b.paginas.lock().unwrap();
        assert_eq!(paginas.len(), 6);
        assert_eq!(
            &paginas[4..],
            &[(t + HORA_MS, 4, false), (t + HORA_MS, 4, true)]
        );
        assert_eq!(b.pagos.lock().unwrap().len(), 3);
        let s = series[S].serie();
        assert_eq!(s.operaciones.len(), HORAS);
        assert_eq!(s.operaciones[HORAS - 5], (t / HORA_MS) as f64);
        assert_eq!(s.operaciones[HORAS - 1], (t / HORA_MS + 4) as f64);
        assert_eq!(s.pago[HORAS - 1], 0.001);
        assert!(s.pago[HORAS - 2].is_nan());
    }

    fn seis_nulo() -> Seis {
        use strategy_core::seis_entrena::{escribe, Modelo, Nodo, HOJA, VUELTAS};
        let hoja = Nodo {
            medida: HOJA,
            corte: 0.0,
            valor: 0.0,
            menor: 0,
            mayor: 0,
        };
        let nulo = Modelo {
            lineal: [0.0; strategy_core::cartera_seis::MEDIDAS + 1],
            base: 0.0,
            arboles: vec![vec![hoja]; VUELTAS],
            redes: None,
        };
        let mut bytes = Vec::new();
        escribe(&mut bytes, [&nulo; 3]).unwrap();
        Seis::lee(&bytes).unwrap()
    }

    /// Una moneda sin datos se queda fuera; si faltan muchas, no se decide nada.
    #[tokio::test]
    async fn una_moneda_sin_datos_no_para_la_decision_y_muchas_si() {
        let seis = seis_nulo();
        // A la última moneda le quedan estas horas de contrato en el momento de decidir.
        let quedan = std::cell::Cell::new(None);
        let decide = async |malas: &[&'static str]| {
            let mut monedas = vec!["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"];
            for (m, mala) in monedas.iter_mut().zip(malas) {
                *m = mala;
            }
            let mut reglas: Mapa<_> = (monedas.iter())
                .map(|s| (s.to_string(), reglas_prueba()))
                .collect();
            if let Some(horas) = quedan.get() {
                reglas.get_mut("J").unwrap().entrega = corte(T) + HORA_MS + horas * HORA_MS;
            }
            let b = MercadoSimulado {
                monedas,
                ..Default::default()
            };
            let mut series = Mapa::new();
            let o = calcular(&b, &seis, &reglas, corte(T), &mut series).await;
            let quedan = o.as_ref().map_or(0, |o| o.pesos.len());
            (series.len(), quedan, o.err().unwrap_or_default())
        };
        let (series, _, error) = decide(&["MALA"]).await;
        assert_eq!(series, 9);
        assert!(!error.contains("sólo sirven"), "{error}");
        let dos = decide(&["MALA", "MALB"]).await;
        assert_eq!(dos, (8, 0, "sólo sirven 8 de 10 monedas".into()));
        // La que en Testnet vale otra cosa se queda fuera sin contar como dato malo.
        let (series, _, error) = decide(&["MALA", "LEJOS"]).await;
        assert_eq!(series, 9);
        assert!(!error.contains("sólo sirven"), "{error}");
        // A la que retiran dentro de 71 horas no se la elige; a 72, todavía sí.
        quedan.set(Some(71));
        let (series, _, error) = decide(&[]).await;
        assert!(series == 0 && error.contains("menos de diez"), "{error}");
        quedan.set(Some(72));
        assert_eq!(decide(&[]).await.0, 10);
        quedan.set(None);
        // La del hueco grande ni siquiera es candidata.
        let (series, _, error) = decide(&["HUECO"]).await;
        assert!(series == 0 && error.contains("menos de diez"), "{error}");
    }
}
