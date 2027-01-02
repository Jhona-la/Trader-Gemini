//! De dónde salen los pesos de los contratos de bolsa: cada hora, las velas de todos ellos en la bolsa real; cada
//! minuto, su precio de entonces y lo que ya hay puesto, y la regla de [`strategy_core::bolsa_cerrada`]. Con la bolsa
//! abierta, si se pide, la de [`strategy_core::bolsa_abierta`]. En Testnet sólo cotiza uno de cada diez, pero los demás
//! ayudan a saber qué se mueve junto.
use super::abierta::{dicen, Aperturas, Dicen, Minutero, Mirada};
use super::*;
use futures_util::future::join_all;
use regla::ORDEN;
use strategy_core::bolsa_abierta;
use strategy_core::bolsa_cerrada::{self as regla, Reparto, HORAS};

/// Los precios que se van mirando se guardan este rato, aunque cambie la hora. Con las velas de una hora solas se gana un
/// 3 % menos.
pub(super) const VISTOS_MS: u64 = 3 * HORA_MS;

pub(super) fn actualizar_tramos(tablas: &mut Arc<Tablas>, lectura: Resultado<Tablas>) {
    // Uno sin palanca no deja a los demás sin la suya
    let sanos: Tablas = (lectura.unwrap_or_default().into_iter())
        .filter(|(_, t)| !t.is_empty() && t.iter().all(|v| v.palanca.unwrap_or(0) > 0))
        .collect();
    if sanos.is_empty() {
        eprintln!("BOLSA sin tramos nuevos, siguen los anteriores o 5x");
    } else {
        Arc::make_mut(tablas).extend(sanos);
    }
}

impl Cuenta {
    pub(super) fn marca(&mut self, s: &str, q: f64, entrada: &Value, pnl: &Value) {
        let e = numero(entrada).unwrap_or(f64::NAN);
        let p = e + numero(pnl).unwrap_or(f64::NAN) / q;
        if e > 0.0 && p > 0.0 && p.is_finite() {
            self.marcas.insert(s.into(), p);
        }
    }
    pub(super) fn frena(&self, calculado: f64, ahora: u64) -> bool {
        let alto = self.mantenimiento.max(calculado) > 0.5 * self.patrimonio;
        if alto {
            let hora = ahora - ahora % HORA_MS;
            una_vez(format!("BOLSA {hora} mantenimiento > 50 %, sin abrir"));
        }
        alto
    }

    pub(super) fn margenes(&mut self, foto: &Value, breve: bool) -> Resultado<()> {
        self.mantenimiento = numero(&foto["totalMaintMargin"])?;
        for f in filas(&foto["positions"])? {
            let s = simbolo(f)?;
            let q = numero(&f["positionAmt"]).unwrap_or_default();
            if breve && q != 0.0 {
                // La marca ayuda a proteger la posición, pero su ausencia no impide cerrarla.
                if let Ok(n) = numero(&f["notional"]) {
                    let p = (n / q).abs();
                    if p.is_finite() && p > 0. {
                        self.marcas.insert(s.into(), p);
                    }
                }
            } else {
                self.marca(s, q, &f["entryPrice"], &f["unrealizedProfit"]);
            }
            if let Ok(tope) = numero(&f["maxNotional"]) {
                let previo = self.techos.entry(s.into()).or_insert(tope);
                *previo = previo.min(tope);
            }
            // initialMargin ya suma posición y órdenes abiertas.
            *self.iniciales.entry(s.into()).or_default() += numero(&f["initialMargin"])?;
        }
        // La cuenta es común a ambos motores, las filas ya son sólo de éste.
        self.ajeno =
            (numero(&foto["totalInitialMargin"])? - self.iniciales.values().sum::<f64>()).max(0.0);
        Ok(())
    }

    fn puesta(&self, s: &str) -> u8 {
        *self.palancas.get(s).filter(|&&x| x > 0).unwrap_or(&5)
    }

    pub(super) fn palanca(&self, s: &str, n: f64) -> f64 {
        let puesta = self.puesta(s);
        let ts = self.tramos.get(s).map_or(&[][..], Vec::as_slice);
        let tramo = ts.iter().find(|t| n <= t.techo).or(ts.last());
        puesta.min(tramo.and_then(|t| t.palanca).unwrap_or(5)) as f64
    }

    pub(super) fn reservar(&mut self, s: &str, n: f64) {
        if n > 0.0 {
            let usado = n / self.palanca(s, n);
            let previo = self.iniciales.entry(s.into()).or_default();
            *previo = previo.max(usado);
        }
    }

    pub(super) fn cabe(&self, s: &str, margen: f64) -> f64 {
        let puesta = self.puesta(s);
        // La palanca de cada tramo, sin volver a buscarlo: se mira de todos los contratos en cada decisión
        let hasta = |techo: f64, deja: Option<u8>| {
            techo.min(margen * f64::from(puesta.min(deja.unwrap_or(5))))
        };
        let techo = self.tramos.get(s).map_or_else(
            || hasta(f64::INFINITY, None),
            |ts| {
                ts.iter()
                    .map(|t| hasta(t.techo, t.palanca))
                    .fold(0.0, f64::max)
            },
        );
        self.techos.get(s).map_or(techo, |t| techo.min(*t))
    }
}

/// La parte del total que lleva cada contrato, según las veces el capital que se pongan. Uno se ha movido un 36 %
/// dentro de un cierre: aunque fuera la mitad más y en contra, no se lleva más del 9 % de la cuenta. Regla y cuentas:
/// PREREGISTRO_CUANTO_PONER_EN_LOS_CIERRES.md (26 dic 2026).
pub(super) fn tope(veces: f64) -> f64 {
    (0.16 / veces).min(0.05)
}

/// Cierre y dinero de las últimas [`HORAS`] horas de un contrato. `NaN` antes de que cotizara.
pub(super) struct Velas {
    ultima: u64,
    cierre: Vec<f64>,
    dinero: Vec<f64>,
}

/// Lo que más se acerca a ese dinero en lotes enteros, sin pasarse de una cuarta parte más. Cero si la orden más pequeña
/// que admite Binance ya se pasa: con 8 dólares por contrato, uno de cada veinte no se puede llevar. Redondeando siempre
/// hacia abajo se quedaba sin poner un dólar de cada ocho.
fn al_lote(f: Filtro, dinero: f64, precio: f64) -> f64 {
    let lote = f.step_size * precio;
    // La orden se pone al mejor precio del libro, que puede quedar algo por debajo del de ahora
    let minimo = (1.02 * f.min_notional / lote - 1e-9)
        .ceil()
        .max(f.min_qty / f.step_size);
    let tope = (1.25 * dinero / lote + 1e-9).floor();
    // Sin precio, el tope no es un número y tampoco se cumple
    if minimo <= tope && tope.is_finite() {
        en_lotes(f, (dinero / lote).round().clamp(minimo, tope) * f.step_size)
    } else {
        0.0
    }
}

/// Por debajo de cuánto dinero no se manda una orden: [`ORDEN`] del total, que es un cuarto de lo que se pone en cada uno. Si
/// en cada uno se ponen como mucho `dolares`, un cuarto de eso.
pub(super) fn minima(total: f64, dolares: Option<f64>) -> f64 {
    (ORDEN * total).min(dolares.map_or(f64::INFINITY, |x| 0.25 * x))
}

/// Cuánto tiene que haber de un contrato si hay `hay` y le toca ese dinero, con su signo. En lotes enteros. No se toca por
/// menos de `orden`, ni por menos de lote y medio del mismo lado mientras lo que hay no se haya pasado de la mitad más. El
/// que ya no se quiere se cierra entero. Si no `abre`, sólo se quita.
pub(super) fn meta(f: Filtro, hay: f64, toca: f64, precio: f64, abre: bool, orden: f64) -> f64 {
    let (lado, toca) = (toca.signum(), toca.abs());
    let mut q = lado * al_lote(f, toca, precio);
    if q == 0.0 && toca > 0.0 && lado * hay > 0.0 {
        // Ya está dentro y ahora no se podría abrir: sigue, con una cuarta parte de más o un lote como mucho
        let cabe = (1.25 * toca / precio).max(f.step_size).max(f.min_qty);
        q = lado * en_lotes(f, hay.abs().min(cabe));
    }
    if !abre {
        q = q.clamp(hay.min(0.0), hay.max(0.0));
    }
    let falta = (q - hay).abs();
    let casi = q * hay > 0.0 && falta < 1.5 * f.step_size && hay.abs() * precio <= 1.5 * toca;
    if q == 0.0 || !casi && falta * precio >= orden {
        q
    } else {
        hay
    }
}

pub(super) type Senales = Mapa<(bool, u64, u64)>;

/// Lo que se sabe de un cierre de una hora para otra.
#[derive(Default)]
pub(super) struct Memoria {
    velas: Mapa<Velas>,
    han_vuelto: BTreeSet<String>,
    /// Lo que valía cada uno en cada minuto que se ha mirado, del más viejo al último.
    vistos: Vec<(u64, Mapa<f64>)>,
    /// Con la bolsa abierta, los dos últimos días de cada uno y de su acción.
    pub(super) minutero: Minutero,
    /// De los que se llevan, si comprado y desde cuándo se ve.
    pub(super) desde: Mapa<(bool, u64)>,
    /// De los que dan señal con la bolsa abierta, si es de comprar, desde cuándo y la última vez que se vio.
    senales: Senales,
    /// Las reglas que mandaban en la última decisión, la de la bolsa abierta y la de la cerrada.
    manda: Option<usize>,
    cierra: Option<usize>,
}

/// Con qué se llevan los contratos de bolsa.
#[derive(Clone)]
pub(super) struct Ajustes {
    /// El capital que se pone entre todos, en veces la cuenta. Lo de cada uno, en [`tope`].
    pub(super) veces: f64,
    /// Lo aprendido de los cierres pasados, si se usa. Si no, la fórmula.
    pub(super) sabe: Option<Arc<regla::Aprendido>>,
    /// Lo aprendido de los días de entre semana. Sin ello, con la bolsa abierta no se lleva nada.
    pub(super) semana: Option<Arc<bolsa_abierta::Aprendido>>,
    /// Cada cuánto se decide, en milisegundos.
    pub(super) cada: u64,
    /// Lo mismo, con la bolsa abierta.
    pub(super) cada_semana: u64,
    /// Lo más que se pone en un contrato, en partes de la cuenta. Con ello cada uno lleva lo suyo, según lo que quitaría su
    /// peor salto. Sin ello, todos lo mismo: lo que dice [`tope`].
    pub(super) en_uno: Option<f64>,
    /// La parte de la cuenta que se puede llevar ese salto.
    pub(super) pierde: f64,
    /// Con la bolsa cerrada, la parte de la cuenta que se puede llevar en una hora que todo se mueva a la vez.
    pub(super) suelta: Option<f64>,
    /// Con la bolsa abierta, lo más que se pone en un contrato, en dólares: lo que se gana está en contratos que se negocian
    /// poco, y una orden más grande sólo se llena cuando el precio se va en contra. PREREGISTRO_CUANTO_DINERO_CABE.md.
    pub(super) dolares: Option<f64>,
    /// Con la bolsa abierta, la regla que manda según el dinero que haya. Sin ella, la de siempre.
    pub(super) repartidor: Option<Arc<Repartidor>>,
    /// Con la bolsa abierta, las órdenes van un escalón por delante del mejor precio si hay sitio.
    pub(super) delante: bool,
    /// En cuántos contratos se tienen órdenes a la vez, si no es en los de siempre.
    pub(super) contratos: Option<usize>,
    /// En cuántos contratos se tiene posición a la vez, contando los que están entrando. Binance se guarda dejar en sólo cerrar
    /// a quien tenga algo en cincuenta o más.
    pub(super) juntos: Option<usize>,
    /// Lo más que se lleva entre todos, en veces la cuenta, cuando la regla no le pone tope: el de la cuenta entera, que mira cada
    /// orden antes de mandarla.
    pub(super) entre_todos: Option<f64>,
    /// Los que esta vez no se operan: el día que una acción se parte, su contrato puede valer la mitad durante una hora.
    pub(super) quita: BTreeSet<String>,
    /// Los que con la bolsa abierta no pagan, según lo que dejaron las noches anteriores. PREREGISTRO_LOS_QUE_NO_PAGAN.md.
    pub(super) quita_semana: BTreeSet<String>,
    /// Cuándo da resultados la empresa de cada contrato, y cuándo abre su bolsa si es de Asia.
    pub(super) resultados: Option<Arc<Resultados>>,
    /// Lo que se espera que hagan las de Asia al abrir su bolsa.
    pub(super) aperturas: Option<Arc<Aperturas>>,
    pub(super) familias: Option<Arc<Familias>>,
}

/// De cada contrato, los ratos en que no se le toca: cuándo puede dar resultados su empresa y cuándo abre su bolsa.
#[derive(Debug, Default, Deserialize)]
#[serde(transparent)]
pub struct Resultados(Mapa<Vec<Rato>>);

/// Desde qué milisegundo y hasta cuál. Con un `true` detrás sólo se deja de abrir, y lo que ya se lleva se queda.
#[derive(Debug, Deserialize)]
struct Rato(u64, u64, #[serde(default)] bool);

impl Resultados {
    /// Lo que se lleva se empieza a vender media hora antes, que es lo que una salida espera en el libro antes de cruzar.
    const ANTES_MS: u64 = 30 * MINUTO_MS;

    pub(super) fn lee(bytes: &[u8]) -> Option<Self> {
        let r: Self = serde_json::from_slice(bytes).ok()?;
        let dia = |a: u64, b: u64| (1..=24 * HORA_MS).contains(&b.saturating_sub(a));
        let bien = |(s, v): (&String, &Vec<Rato>)| {
            s.ends_with("USDT") && (v.iter()).all(|r| r.0 > Self::ANTES_MS && dia(r.0, r.1))
        };
        (!r.0.is_empty() && r.0.iter().all(bien)).then_some(r)
    }

    /// Cuántos contratos, y hasta cuándo se sabe.
    pub(super) fn cuantos(&self) -> (usize, u64) {
        let fin = self.0.values().flatten().map(|r| r.1).max();
        (self.0.len(), fin.unwrap_or_default())
    }

    /// Una acción salta con sus resultados entre un 5 y un 20 %, y hacia dónde no se sabe: ni se abre ni se guarda nada suyo.
    /// PREREGISTRO_LOS_RESULTADOS_DE_LAS_EMPRESAS.md. Al abrir la bolsa de las de Asia, lo recién comprado pierde: no se abre.
    /// PREREGISTRO_CUANDO_ABRE_ASIA.md. `Some(true)`, si lo que se lleva se queda.
    fn calla(&self, s: &str, ahora: u64) -> Option<bool> {
        (self.0.get(s).into_iter().flatten())
            .filter(|r| (r.0 - Self::ANTES_MS..r.1).contains(&ahora))
            .map(|r| r.2)
            .min()
    }
}

impl Ajustes {
    /// Con qué se reparte si cada uno lleva lo suyo, y con la bolsa abierta lo que manda. Con mil dólares o más se cambia menos
    /// de contrato: la orden ya no cabe entera en lo que se negocia. Cuentas: CUANTO_PONER_20261226.md.
    fn reparto(&self, cuenta: f64, manda: Option<&Manda>) -> Option<Reparto> {
        let siempre = Manda::default();
        let manda = manda.unwrap_or(&siempre);
        self.en_uno.map(|en_uno| Reparto {
            cuenta,
            veces: self.veces,
            margen: if cuenta < 1_000.0 { 0.15 } else { 0.20 },
            exige: 0.0,
            en_uno: manda.en_uno.unwrap_or(en_uno).min(manda.dolares / cuenta),
            quita: manda.pierde.unwrap_or(self.pierde),
            suyo: manda.suyo,
            contra: manda.contra,
            gana: manda.gana,
            por_nota: manda.por_nota,
            a_medias: manda.completa,
            // En la última media hora no entra nadie, o en menos si la regla pide menos. Antes de eso, a los que no abren en su propia
            // bolsa los para `por_abrir`
            antes: manda.antes.min(30),
            con_ella: manda.con_ella,
            inclina: manda.inclina,
            familias: Vec::new(),
            suelta: self.suelta,
            aversion: None,
            sin_tope: false,
            entre_todos: self.entre_todos,
            garantia: regla::GARANTIA,
            coste: 0.0,
            palancas: Vec::new(),
        })
    }
}

impl Default for Ajustes {
    fn default() -> Self {
        Self {
            veces: 1.0,
            sabe: None,
            semana: None,
            cada: MINUTO_MS,
            cada_semana: MINUTO_MS,
            en_uno: None,
            pierde: regla::QUITA,
            suelta: None,
            dolares: None,
            repartidor: None,
            delante: false,
            contratos: None,
            juntos: None,
            entre_todos: None,
            quita: BTreeSet::new(),
            quita_semana: BTreeSet::new(),
            resultados: None,
            aperturas: None,
            familias: None,
        }
    }
}

/// Lo que cambia de una hora a otra, según esté la bolsa.
pub(super) enum Regla {
    Cerrada(regla::Foto),
    Abierta(bolsa_abierta::Dia, Arc<bolsa_abierta::Aprendido>),
}

/// Lo que se quiere de cada contrato: la parte del total y el precio con el que se decidió, y de los que ya se llevan, a qué
/// distancia del medio se venden con ganancia, en tanto por uno. De los que entran o se completan y no esperan, los dólares que se
/// cogen ya del otro lado del libro, y cuánto se puede pagar de más que esperando, en tanto por uno.
#[derive(Default)]
pub(super) struct Quieren {
    pub(super) pesos: Mapa<(f64, f64)>,
    pub(super) gana: Mapa<f64>,
    /// De los que se llevan, los que tienen que bajar hasta su peso ya, cruzando el libro.
    pub(super) ya: BTreeSet<String>,
    pub(super) coge: Mapa<(f64, f64)>,
}

/// Lo que va a cada lado, en partes del total, y lo más que puede ir. Cada contrato cuenta lo que se mueve cuando se
/// mueven todos: el que va al revés que los demás, en el otro lado, y el que no se sabe, como uno corriente.
#[derive(Default)]
struct Lados {
    juntos: Vec<f64>,
    tope: Option<f64>,
    van: [f64; 2],
}

impl Lados {
    /// A qué lado va ese contrato con ese peso, y cuánto cuenta.
    fn mira(&self, i: usize, peso: f64) -> (usize, f64) {
        let x = self.juntos.get(i).filter(|x| x.is_finite());
        let x = x.copied().unwrap_or(1.0);
        (usize::from((x < 0.0) != (peso < 0.0)), x.abs().max(0.2))
    }

    /// Lo que todavía se le puede añadir hacia donde va.
    fn cabe(&self, i: usize, peso: f64) -> f64 {
        let (lado, cuenta) = self.mira(i, peso);
        self.tope
            .map_or(f64::INFINITY, |x| (x - self.van[lado]).max(0.0) / cuenta)
    }

    fn suma(&mut self, i: usize, peso: f64, pone: f64) {
        let (lado, cuenta) = self.mira(i, peso);
        self.van[lado] += pone * cuenta;
    }
}

/// Desde que la bolsa vuelve de un fin de semana o de una fiesta, a las ocho de la tarde de Nueva York, hasta las siete.
const VUELVE_MS: u64 = 11 * HORA_MS;

/// Lo que hace falta para rehacer los pesos con otro precio.
pub(super) struct Vivo {
    pub(super) regla: Regla,
    /// En invierno China se mira a las 00:55, pero la regla del domingo dura hasta la 01:00 UTC.
    pub(super) asia: Option<bolsa_abierta::Dia>,
    pub(super) ajustes: Ajustes,
    /// Lo que manda con el dinero que hay, con la bolsa abierta y con ella cerrada.
    pub(super) manda: Manda,
    pub(super) cierra: Cierra,
    /// En el orden de la foto.
    pub(super) nombres: Vec<String>,
    /// Cuándo se miraron los precios por última vez.
    pub(super) mirado: u64,
    /// La parte de la cuenta con la que se decidió por última vez. Con cero sólo se suelta.
    pub(super) parte: f64,
    /// Y el dinero que trabajaba como mucho.
    pub(super) trabaja: f64,
    #[cfg(test)]
    pub(super) notas: Option<Mutex<Vec<bolsa_abierta::Nota>>>,
}

impl Vivo {
    fn veto_nuevo(&self, s: &str, ahora: u64) -> Option<bool> {
        let r = self.ajustes.resultados.as_ref()?;
        if !self.abierta() && !(self.asia.is_some() && self.abre_su_bolsa(s, ahora)) {
            return None;
        }
        r.calla(s, ahora)
            .filter(|&v| r.calla(s, self.mirado) != Some(v))
    }

    pub(super) fn aplicar_vetos(&self, ronda: &mut Ronda, ahora: u64) {
        for (i, s) in ronda.nombres.iter().enumerate() {
            match self.veto_nuevo(s, ahora) {
                Some(false) => ronda.mesa.retirar_contrato(i),
                Some(true) => ronda.mesa.no_abre(i),
                None => {}
            }
        }
    }

    /// ¿Toca volver a mirar los precios?
    pub(super) fn toca(&self, ahora: u64) -> bool {
        self.mirado / self.cada() != ahora / self.cada()
            || self.ajustes.resultados.is_some()
                && self
                    .nombres
                    .iter()
                    .any(|s| self.veto_nuevo(s, ahora).is_some())
    }

    /// Cada cuánto se decide, en milisegundos.
    pub(super) fn cada(&self) -> u64 {
        match self.regla {
            Regla::Cerrada(_) => self.ajustes.cada,
            Regla::Abierta(..) => self.ajustes.cada_semana,
        }
    }

    /// En cuántos contratos se pueden tener órdenes a la vez.
    pub(super) fn contratos(&self) -> usize {
        let siempre = match self.regla {
            Regla::Cerrada(_) => cupo::CERRADA,
            Regla::Abierta(..) => cupo::contratos(self.ajustes.cada_semana),
        };
        let n = self.ajustes.contratos.unwrap_or(siempre);
        match self.cada() {
            1_000 => n.min(siempre),
            _ => n,
        }
    }

    /// ¿Se decide con la bolsa abierta? Entonces hace falta mirar más cosas.
    pub(super) fn abierta(&self) -> bool {
        matches!(self.regla, Regla::Abierta(..))
    }

    pub(super) fn con_indice(&self) -> bool {
        self.abierta() || self.asia.is_some()
    }

    /// El dinero que es suyo: el de la cartera, o la parte que diga la regla. Con éste se elige qué escalón manda. Si no se abre
    /// nada, lo que se lleva se suelta con las cuentas de siempre.
    fn suyo(&self, cuenta: &Cuenta) -> f64 {
        let parte = if self.parte > 0.0 { self.parte } else { 1.0 };
        reparto::parte_cartera(cuenta.patrimonio) * parte
    }

    /// El dinero con el que se hacen todas sus cuentas: el suyo, hasta lo que diga su escalón que trabaja como mucho.
    pub(super) fn dinero(&self, cuenta: &Cuenta) -> f64 {
        self.suyo(cuenta).min(self.trabaja)
    }

    /// Lo más que se añade a un contrato de una vez con esta cuenta, en dólares, si ahora se entra por partes.
    fn partes(&self, cuenta: f64) -> Option<f64> {
        match self.abierta() {
            true => self.manda.partes(cuenta),
            false => self.cierra.partes(cuenta),
        }
    }

    /// En cada decisión, la regla del dinero que hay en ese momento. Las de Asia que abren el domingo entran de una vez y van
    /// como siempre: con una parte cada una.
    pub(super) fn al_dinero(&mut self, capital: f64, memoria: &mut Memoria) {
        let Some(r) = &self.ajustes.repartidor else {
            return;
        };
        let (i, manda) = r.manda(capital, memoria.manda);
        memoria.manda = Some(i);
        self.manda = match self.abierta() {
            true => manda,
            false => Manda::siempre(manda.una_vez(capital)),
        };
        if let Some((i, cierra)) = r.cierra(capital, memoria.cierra) {
            (memoria.cierra, self.cierra) = (Some(i), cierra);
        }
    }

    /// Los pesos, con la regla del dinero que hay en este momento. Si no salen sigue mandando la de antes, que es la de los
    /// pesos que se quedan.
    pub(super) fn pesos_de_ahora(
        &mut self,
        mirada: &Mirada,
        ahora: u64,
        cuenta: &Cuenta,
        reglas: &Mapa<Reglas>,
        memoria: &mut Memoria,
    ) -> Resultado<Quieren> {
        let antes = (self.manda, memoria.manda, self.cierra, memoria.cierra);
        let era = (self.parte, self.trabaja);
        self.parte =
            (self.ajustes.repartidor.as_ref()).map_or(1.0, |r| r.pone(self.abierta(), ahora));
        let capital = self.suyo(cuenta);
        self.al_dinero(capital, memoria);
        let vuelve = regla::cerrada(ahora.saturating_sub(VUELVE_MS));
        self.trabaja = (self.manda.trabaja)
            .filter(|_| self.abierta() && !vuelve)
            .unwrap_or(f64::INFINITY);
        let q = self.pesos(mirada, ahora, cuenta, reglas, memoria);
        if q.is_err() {
            (self.manda, memoria.manda, self.cierra, memoria.cierra) = antes;
            (self.parte, self.trabaja) = era;
            return q;
        }
        if memoria.manda != antes.1 {
            println!(
                "BOLSA ENTRE SEMANA, CON {capital:.0} DOLARES {:?}",
                self.manda
            );
        }
        if memoria.cierra != antes.3 {
            // Con esto el repaso del cierre puede volver a operarlo igual
            let dice = serde_json::to_string(&self.cierra).unwrap_or_default();
            println!("BOLSA CERRADA {ahora} CON {capital:.0} DOLARES {dice}");
        }
        q
    }

    /// Si el total no tiene tope, los contratos en los que Binance deja más palanca de la que tienen puesta, contando con lo más
    /// que se puede llevar de cada uno. Ponerla no mueve dinero ni acerca la liquidación: aparta menos garantía por lo mismo.
    pub(super) fn les_falta_palanca(&self, cuenta: &Cuenta) -> Mapa<u8> {
        let capital = reparto::parte_cartera(cuenta.patrimonio);
        let r = self.reparto(capital, self.abierta().then_some(&self.manda));
        let Some(en_uno) = r.filter(|_| self.sin_tope().is_some()).map(|r| r.en_uno) else {
            return Mapa::new();
        };
        let deja = |s: &String| {
            let tramo = (cuenta.tramos.get(s)?.iter()).find(|t| en_uno * capital <= t.techo)?;
            (tramo.palanca).filter(|p| *p > cuenta.palancas.get(s).copied().unwrap_or(u8::MAX))
        };
        (self.nombres.iter())
            .filter_map(|s| Some((s.clone(), deja(s)?)))
            .collect()
    }

    /// De qué dinero es una orden corriente con esta cuenta, si no la dice el total.
    pub(super) fn orden(&self, cuenta: f64) -> Option<f64> {
        match self.abierta() {
            true => self.manda.orden(cuenta),
            false => self.cierra.orden(cuenta),
        }
    }

    /// Por debajo de cuánto dinero no se le manda una orden a ese contrato con esta cuenta.
    pub(super) fn minima(&self, s: &str, cuenta: f64) -> f64 {
        let corriente = self.tope_asia(s).or_else(|| self.orden(cuenta));
        minima(self.veces() * cuenta, corriente)
    }

    /// La misma foto y el mismo escalón para repartir y para respaldar las órdenes en libro.
    pub(super) fn limite_lados(&self) -> Option<(f64, Vec<f64>)> {
        Some(match &self.regla {
            Regla::Abierta(dia, _) => (self.manda.lado?, dia.con_todos()),
            Regla::Cerrada(foto) => (self.cierra.lado?, foto.con_todos()),
        })
    }

    /// Lo que se pone ahora entre todos, en veces la cuenta.
    fn veces(&self) -> f64 {
        match self.abierta() {
            true => self.manda.veces(self.ajustes.veces),
            false => self.cierra.veces(self.ajustes.veces),
        }
    }

    /// La parte de la cuenta que ocupa la garantía si lo que se pone entre todos no tiene tope, y nada si lo tiene.
    fn sin_tope(&self) -> Option<f64> {
        match self.abierta() {
            true => self.manda.garantia,
            false => self.cierra.garantia,
        }
    }

    /// Con qué se reparte: lo de las opciones con `manda`, o con lo que manda con la bolsa cerrada.
    pub(super) fn reparto(&self, cuenta: f64, manda: Option<&Manda>) -> Option<Reparto> {
        let mut r = self.ajustes.reparto(cuenta, manda)?;
        r.veces = self.veces();
        match manda {
            Some(m) => m.mira_a_todos(&mut r),
            None => self.cierra.cambia(&mut r),
        }
        Some(r)
    }

    /// Cuánto lleva cada uno dando señal del mismo lado, y si con eso ya se puede entrar en él. Un hueco de más de diez
    /// minutos es otra señal.
    pub(super) fn madura(
        &self,
        s: &str,
        nota: bolsa_abierta::Nota,
        ahora: u64,
        m: &mut Senales,
    ) -> bool {
        use bolsa_abierta::Nota::{Puntos, Sitio};
        const HUECO_MS: u64 = 10 * MINUTO_MS + 30_000;
        let x = match nota {
            Puntos(x) | Sitio(x, _) if x.abs() > bolsa_abierta::ENTRA => x,
            _ => return false,
        };
        let compra = x > 0.0;
        let v = m.entry(s.into()).or_insert((compra, ahora, ahora));
        if v.0 != compra || ahora.saturating_sub(v.2) > HUECO_MS {
            *v = (compra, ahora, ahora);
        }
        v.2 = ahora;
        x.abs() > self.manda.nota && ahora.saturating_sub(v.1) >= self.manda.senal * MINUTO_MS
    }

    /// Entre semana, ¿está Nueva York a punto de abrir, o lleva abierta menos de lo que dice la regla? Entonces no se abre nada, menos
    /// a las horas en que la regla deja entrar a lo que más promete: a los demás los para
    /// [`bolsa_abierta::Dia::pesos_por_riesgo`].
    pub(super) fn por_abrir(&self, ahora: u64) -> bool {
        let deja = self.manda.con_ella.is_some() && bolsa_abierta::con_ella(ahora);
        let (antes, tras) = (self.manda.antes, self.manda.tras());
        self.abierta() && !deja && bolsa_abierta::por_abrir(ahora, antes, tras)
    }

    /// Si en ese contrato manda ahora lo que se espera al abrir su bolsa, y no su nota de siempre.
    pub(super) fn abre_su_bolsa(&self, s: &str, ahora: u64) -> bool {
        (self.ajustes.aperturas.as_ref()).is_some_and(|a| a.abre(s, ahora))
    }

    pub(super) fn tope_asia(&self, s: &str) -> Option<f64> {
        self.asia.as_ref()?;
        let a = self.ajustes.aperturas.as_ref()?;
        (self.manda.tope()).filter(|_| a.antiguas(self.mirado, self.mirado).any(|(k, _)| k == s))
    }

    /// Peso y precio de cada uno, también de los que ahora no se quieren. Los que no cuentan en este cierre no salen.
    /// Al que ya está en la cuenta hay que ganarle el sitio. El que con el dinero que hay no llega a una orden no ocupa
    /// el de otro.
    pub(super) fn pesos(
        &self,
        mirada: &Mirada,
        ahora: u64,
        cuenta: &Cuenta,
        reglas: &Mapa<Reglas>,
        memoria: &mut Memoria,
    ) -> Resultado<Quieren> {
        if mirada.precios.is_empty() {
            return Err("sin precios".into());
        }
        let valen: Mapa<f64> = (self.nombres.iter().chain(cuenta.posiciones.keys()))
            .filter_map(|s| Some((s.clone(), *mirada.precios.get(s)?)))
            .collect();
        let en_orden = |m: &Mapa<f64>| -> Vec<f64> {
            (self.nombres.iter())
                .map(|s| m.get(s).copied().unwrap_or(f64::NAN))
                .collect()
        };
        let precios = en_orden(&valen);
        let veces = self.veces();
        let tope = tope(veces);
        let capital = self.dinero(cuenta);
        let total = capital * veces;
        if !(total > 0.0 && total.is_finite()) {
            return Err("sin dinero que repartir".into());
        }
        let mut reparte = self.reparto(capital, self.abierta().then_some(&self.manda));
        // initialMargin incluye el resto en libro. Reservar toma el máximo, sin volver a sumar la parte llena.
        let mut margen = cuenta.clone();
        let mut mantenimiento = 0.0;
        // Lo más que va a cada lado, y lo que ya va: también lo que se lleva de los que esta hora no tienen
        // velas, que no están en la lista
        let mut fuera = 0.0;
        let mut lados = Lados::default();
        if let Some((x, juntos)) = self.limite_lados() {
            (lados.juntos, lados.tope) = (juntos, Some(x / veces));
        }
        for (s, q) in &cuenta.posiciones {
            let i = self.nombres.iter().position(|x| x == s);
            if i.is_none() && *q != 0.0 {
                // Sin precio ni marca, lo que dice Binance que ocupa; y si tampoco, todo
                let precio = valen.get(s).or_else(|| cuenta.marcas.get(s));
                let ocupa = cuenta.iniciales.get(s).copied().unwrap_or_default();
                let vale = match precio.filter(|p| p.is_finite() && **p > 0.0) {
                    Some(p) => q.abs() * p,
                    None => ocupa * cuenta.palanca(s, 0.0),
                };
                fuera += if vale > 0.0 { vale } else { total * 1.05 };
            }
            let i = i.unwrap_or(self.nombres.len());
            let Some(precio) = valen.get(s) else {
                // Sin precio este minuto, lo que dice Binance que ocupa
                let ocupa = cuenta.iniciales.get(s).copied().unwrap_or_default();
                lados.suma(i, *q, ocupa * cuenta.palanca(s, 0.0) / total);
                margen.iniciales.insert(s.clone(), ocupa);
                continue;
            };
            let n = q.abs() * precio;
            lados.suma(i, *q, n / total);
            margen.reservar(s, n);
            if let Some(ts) = cuenta.tramos.get(s) {
                mantenimiento += mantenimiento::margen(ts, n).unwrap_or_default();
            }
        }
        // Una décima más de lo que se quiere ocupar, sin llegar nunca a todo: el sitio para cambiar unos por otros. Lo que no trabaja
        // sí es garantía: lo que ocupa otro motor se descuenta de la cuenta entera
        let hasta = (self.sin_tope().unwrap_or(regla::GARANTIA) + 0.1).min(0.95);
        let presupuesto = (hasta * capital).min(hasta * cuenta.patrimonio - margen.ajeno);
        let mut libre = presupuesto - margen.iniciales.values().sum::<f64>();
        let freno = cuenta.frena(mantenimiento, ahora);
        // Lo que puede llevar cada uno. `NaN` en los que ahora no se operan
        let mut topes = match (&reparte, &self.regla) {
            (None, _) => vec![tope; self.nombres.len()],
            (Some(r), Regla::Cerrada(foto)) => foto.topes(r),
            (Some(r), Regla::Abierta(dia, _)) => dia.topes(r),
        };
        let mut llega: Vec<_> = (self.nombres.iter().zip(&precios).zip(&topes))
            .map(|((s, precio), tope)| {
                reglas.get(s).is_some_and(|r| {
                    let minimo = (1.02 * r.limite.min_notional).max(r.limite.min_qty * precio);
                    let cabe = cuenta.cabe(s, f64::INFINITY) >= minimo;
                    cabe && al_lote(r.limite, total * tope, *precio) > 0.0
                })
            })
            .collect();
        let lleva: Vec<_> = (self.nombres.iter().zip(&precios).zip(&topes))
            .map(|((s, precio), tope)| match cuenta.posiciones.get(s) {
                Some(q) if precio.is_finite() => q * precio / total,
                // Sin precio este minuto, como si llevara lo suyo
                Some(q) if tope.is_finite() => q.signum() * tope,
                _ => 0.0,
            })
            .collect();
        // Lo que vale un lote de cada uno
        let lotes: Vec<_> = (self.nombres.iter().zip(&precios))
            .map(|(s, precio)| reglas.get(s).map_or(0.0, |r| r.limite.step_size * precio))
            .collect();
        let menor = minima(total, self.orden(capital));
        if let (Some(f), Some(r)) = (&self.ajustes.familias, &mut reparte) {
            let indices: BTreeMap<_, usize> = self.nombres.iter().zip(0..).collect();
            for g in &f.familias {
                // Una posición sin valorar no sirve de cobertura.
                let incierta = g.miembros.iter().any(|(s, _)| {
                    cuenta.posiciones.get(s).is_some_and(|q| *q != 0.0)
                        && indices.get(s).is_none_or(|&i| {
                            !precios[i].is_finite()
                                || precios[i] <= 0.0
                                || !topes[i].is_finite()
                                || !reglas.contains_key(s)
                        })
                });
                let mut grupo = Vec::new();
                for (s, signo) in &g.miembros {
                    let Some(&i) = indices.get(s) else { continue };
                    if incierta {
                        llega[i] = false;
                        continue;
                    }
                    let Some(f) = reglas.get(s).map(|r| r.limite) else {
                        continue;
                    };
                    let lote = f.step_size * precios[i];
                    let minimo = menor.max(1.02 * f.min_notional).max(f.min_qty * precios[i]);
                    grupo.push(regla::Miembro {
                        i,
                        signo: f64::from(*signo),
                        lote: lote / total,
                        minimo: minimo / total,
                    });
                }
                r.familias.push(grupo);
            }
        }
        let desde = &mut memoria.desde;
        desde.retain(|s, (comprado, _)| {
            (cuenta.posiciones.get(s)).is_some_and(|q| (*q > 0.0) == *comprado)
        });
        for (s, q) in &cuenta.posiciones {
            desde.entry(s.clone()).or_insert((*q > 0.0, ahora));
        }
        if let Some(r) = reparte.as_mut().filter(|r| r.aversion.is_some()) {
            r.palancas = (self.nombres.iter().zip(&topes))
                .map(|(s, tope)| cuenta.palanca(s, total * tope))
                .collect();
        }
        let (mut gana, mut coge) = (Mapa::new(), Mapa::new());
        let mut sale = vec![0.0; self.nombres.len()];
        // Lo que calla el calendario de resultados: con la bolsa abierta y, el domingo, los de Asia que ya se miran
        let calla = |s: &String, asia: &BTreeSet<&String>| {
            (self.ajustes.resultados.as_ref())
                .filter(|_| self.abierta() || asia.contains(s))
                .and_then(|r| r.calla(s, ahora))
        };
        let mut abiertas = BTreeSet::new();
        let mut domingo = match &self.regla {
            Regla::Abierta(..) => None,
            Regla::Cerrada(foto) => {
                let vistos = &mut memoria.vistos;
                vistos.retain(|(t, _)| *t < ahora && ahora - t <= VISTOS_MS);
                vistos.push((ahora, valen));
                let vistos: Vec<_> = (vistos.iter())
                    .map(|(ms, m)| regla::Vistos {
                        ms: *ms,
                        precios: en_orden(m),
                    })
                    .collect();
                let sabe = self.ajustes.sabe.as_deref();
                let quiero = match &reparte {
                    None => foto.pesos_en_orden(&vistos, &lleva, &llega, tope, sabe),
                    Some(r) => {
                        let mut caben = llega.clone();
                        let mut d = foto.decide(&vistos, &lleva, &caben, r, sabe);
                        // Lo que no da ni para la orden más pequeña no se puede mandar: su sitio es para los demás. Al quitar uno
                        // puede quedarse corto otro. Si al final sobra algo que no da para nadie, no se cuenta como puesto
                        for quedan in (0..=4).rev() {
                            let Some(antes) = d.as_mut().filter(|_| r.aversion.is_some()) else {
                                break;
                            };
                            let mut cortos: Vec<(f64, usize)> = Vec::new();
                            for (i, p) in antes.pesos.iter().enumerate() {
                                let nuevo = lleva[i] == 0.0 && p.is_finite() && *p != 0.0;
                                if let Some(f) = reglas.get(&self.nombres[i]).filter(|_| nuevo) {
                                    if al_lote(f.limite, p.abs() * total, precios[i]) == 0.0 {
                                        cortos.push((p.abs(), i));
                                    }
                                }
                            }
                            // De golpe podrían irse todos: cada vez, la mitad que menos lleva
                            cortos.sort_by(|a, b| a.0.total_cmp(&b.0));
                            let salen = match quedan {
                                0 => cortos.len(),
                                _ => cortos.len().div_ceil(2),
                            };
                            for (_, i) in &cortos[..salen] {
                                (caben[*i], antes.pesos[*i]) = (false, 0.0);
                            }
                            if quedan == 0 || cortos.is_empty() {
                                break;
                            }
                            d = foto.decide(&vistos, &lleva, &caben, r, sabe);
                        }
                        d.map(|d| {
                            sale = d.ya;
                            (d.pesos, d.orden)
                        })
                    }
                };
                quiero.map(|(mut pesos, orden)| {
                    for ((p, hay), lote) in pesos.iter_mut().zip(&lleva).zip(&lotes) {
                        *p = self.cierra.a_trozos(*p, *hay, capital, total, *lote);
                    }
                    (pesos, orden)
                })
            }
        };
        if self.asia.is_some() && domingo.is_none() {
            return Err("sin reparto de cierre".into());
        }
        let semana = match &self.regla {
            Regla::Abierta(dia, sabe) => Some((dia, sabe)),
            Regla::Cerrada(_) => self.asia.as_ref().zip(self.ajustes.semana.as_ref()),
        };
        let mut asia: BTreeSet<&String> = BTreeSet::new();
        let (mut pesos, mut orden) = match semana {
            None => domingo.take(),
            Some((dia, sabe)) => {
                let minutero = &mut memoria.minutero;
                let cuestan = self.manda.coste > 0.0;
                let Dicen {
                    mut notas,
                    mut espera,
                    mueven,
                } = match dicen(dia, sabe, &self.nombres, mirada, ahora, minutero, cuestan) {
                    Err(_) if self.asia.is_some() => Dicen::nada(self.nombres.len()),
                    r => r?,
                };
                if let Some(a) = &self.ajustes.aperturas {
                    if self.asia.is_some() {
                        asia.extend(a.antiguas(ahora, ahora).map(|(s, _)| s));
                    }
                    let todos = self.nombres.iter().zip(&mut notas).zip(&mut espera);
                    for ((s, nota), espera) in todos {
                        if self.asia.is_some() && !asia.contains(s) {
                            *nota = bolsa_abierta::Nota::NoSeSabe;
                            continue;
                        }
                        let antes = *nota;
                        if a.mira(s, ahora, nota, minutero) {
                            abiertas.insert(s.as_str());
                        }
                        if *nota != antes {
                            *espera = Aperturas::en_una_hora(*nota);
                        }
                    }
                }
                let mut reparto = self.reparto(capital, Some(&self.manda));
                if let (Some(r), Some(suyo)) = (&mut reparto, &reparte) {
                    r.familias.clone_from(&suyo.familias);
                    r.palancas.clone_from(&suyo.palancas);
                }
                let a_la_vez = self.abierta() && self.manda.aversion.is_some();
                // En los que entre semana no pagan ni se abre ni se completa, salvo cuando abre su bolsa, que es otra regla
                let abre = |s: &str| self.abre_su_bolsa(s, ahora);
                for (s, llega) in self.nombres.iter().zip(&mut llega) {
                    if self.abierta() && self.ajustes.quita_semana.contains(s) && !abre(s) {
                        *llega = false;
                        abiertas.insert(s.as_str());
                    }
                }
                if self.abierta() && self.ajustes.repartidor.is_some() {
                    let cierra = self.por_abrir(ahora);
                    let senales = &mut memoria.senales;
                    for ((s, nota), llega) in self.nombres.iter().zip(&notas).zip(&mut llega) {
                        let madura = a_la_vez || self.madura(s, *nota, ahora, senales);
                        *llega &= abre(s) || madura && !cierra;
                    }
                }
                #[cfg(test)]
                if let Some(n) = &self.notas {
                    n.lock().unwrap().clone_from(&notas);
                }
                match &reparto {
                    None => dia.pesos(&notas, ahora, &lleva, &llega, tope),
                    // Lo que calla el calendario y lo que acaba de abrir su bolsa, antes de repartir: su sitio es para otros
                    Some(r) if a_la_vez => {
                        for (i, s) in self.nombres.iter().enumerate() {
                            let veto = calla(s, &asia);
                            llega[i] &= veto.is_none() && !abiertas.contains(s.as_str());
                            if veto == Some(false) {
                                notas[i] = bolsa_abierta::Nota::Fuera;
                            }
                        }
                        let vista = bolsa_abierta::Vista {
                            notas: &notas,
                            espera: &espera,
                            ahora: &mueven,
                        };
                        (dia.decide(&vista, &lleva, &llega, r)).map(|d| {
                            sale = d.ya;
                            (d.pesos, d.orden)
                        })
                    }
                    Some(r) => {
                        for m in r.familias.iter().flatten() {
                            let s = &self.nombres[m.i];
                            let veto = calla(s, &asia);
                            llega[m.i] &= veto.is_none() && !abiertas.contains(s.as_str());
                            if veto == Some(false) {
                                notas[m.i] = bolsa_abierta::Nota::Fuera;
                            }
                        }
                        // La primera vez que se ve ya hace una decisión que entró
                        let aguanta = self.manda.aguanta * MINUTO_MS;
                        let hace = aguanta.saturating_sub(self.ajustes.cada_semana);
                        let viejo = |s| {
                            (desde.get(s)).is_some_and(|(_, t)| ahora.saturating_sub(*t) >= hace)
                        };
                        let viejos: Vec<_> = self.nombres.iter().map(viejo).collect();
                        let quiero =
                            dia.pesos_por_riesgo(&notas, ahora, &lleva, &llega, &viejos, r);
                        quiero.map(|(mut q, orden)| {
                            for ((q, hay), lote) in q.iter_mut().zip(&lleva).zip(&lotes) {
                                q.peso = self.manda.a_trozos(q.peso, *hay, capital, total, *lote);
                            }
                            gana = (self.nombres.iter().zip(&q))
                                .filter(|(_, q)| q.gana > 0.0)
                                .map(|(s, q)| (s.clone(), q.gana))
                                .collect();
                            if let Some([puntos, dolares]) = self.manda.cruza {
                                let v = dia.coge(&notas, puntos, dolares).into_iter();
                                coge = v
                                    .filter(|(i, ..)| orden.contains(i))
                                    .map(|(i, x, mas)| (self.nombres[i].clone(), (x, mas)))
                                    .collect();
                            }
                            (q.iter().map(|q| q.peso).collect(), orden)
                        })
                    }
                }
            }
        }
        .ok_or("contratos insuficientes")?;
        // Sólo se sustituye la decisión de esos contratos, antes del único control de margen y cupo.
        if let Some((normal, turno)) = domingo {
            let suyo = |i: &usize| asia.contains(&self.nombres[*i]);
            orden.retain(suyo);
            orden.extend(turno.into_iter().filter(|i| !suyo(i)));
            for (i, p) in pesos.iter_mut().enumerate().filter(|(i, _)| !suyo(i)) {
                *p = normal[i];
                gana.remove(&self.nombres[i]);
            }
            // Cada reparto contó con el cupo entero de las familias que tienen de los dos
            let r = reparte.as_ref().filter(|r| !r.familias.is_empty());
            let otro = self.reparto(capital, Some(&self.manda));
            if let (Some(otro), Some(dia)) = (otro, &self.asia) {
                let de_asia = dia.topes(&otro).into_iter().enumerate();
                for (i, tope) in de_asia.filter(|(i, _)| suyo(i)) {
                    topes[i] = tope;
                }
                if let Some(r) = r {
                    let espera: Vec<_> =
                        self.nombres.iter().map(|s| gana.contains_key(s)).collect();
                    r.en_familia(&topes, &lleva, &espera, &mut pesos, &orden);
                }
            }
        }
        for ((s, p), hay) in self.nombres.iter().zip(&mut pesos).zip(&lleva) {
            match calla(s, &asia).or(abiertas.contains(s.as_str()).then_some(true)) {
                _ if !p.is_finite() => {}
                None => {}
                // Lo que se lleva se queda: ni se abre ni se completa
                Some(true) if *hay != 0.0 => *p = p.clamp(hay.min(0.0), hay.max(0.0)),
                Some(_) => {
                    *p = 0.0;
                    gana.remove(s);
                }
            }
        }
        // Si todo se mueve a la vez, lo que sobra a un lado sale ahora. Lo que además se quiera quitar, con calma
        let mut ya = BTreeSet::new();
        for (i, sale) in sale.iter().enumerate().filter(|(_, x)| **x != 0.0) {
            pesos[i] = lleva[i] - sale;
            orden.retain(|k| *k != i);
            gana.remove(&self.nombres[i]);
            ya.insert(self.nombres[i].clone());
        }
        // ¿Hace falta una orden para llegar a ese peso?
        let hace_falta = |i: usize, p: f64| {
            let (s, precio) = (&self.nombres[i], precios[i]);
            let de_asia = || self.manda.tope().filter(|_| asia.contains(s));
            let minima = minima(total, de_asia().or_else(|| self.orden(capital)));
            let hay = cuenta.posiciones.get(s).copied().unwrap_or(0.0);
            let meta = |r: &Reglas| meta(r.limite, hay, p * total, precio, true, minima);
            precio > 0.0 && p.is_finite() && reglas.get(s).is_some_and(|r| meta(r) != hay)
        };
        // Los que tendrán orden pase lo que pase: los que salen, y con la bolsa abierta todo lo que se lleva, que espera en el
        // libro a venderse. El sitio que queda es para lo que más promete
        let mut con_orden: BTreeSet<&str> = match self.abierta() {
            // Lo que se aguanta no tiene orden puesta y no le quita el sitio a nadie
            true => (cuenta.posiciones.keys())
                .filter(|s| self.manda.gana > 0.0 || gana.contains_key(*s))
                .map(String::as_str)
                .collect(),
            false => BTreeSet::new(),
        };
        for (i, (p, hay)) in pesos.iter().zip(&lleva).enumerate() {
            if *hay != 0.0 && p * hay.signum() < hay.abs() && hace_falta(i, *p) {
                con_orden.insert(&self.nombres[i]);
            }
        }
        // Redondear al lote más cercano puede pasar del total: un poco, y no más. Con la bolsa abierta ocupa su sitio lo que
        // se lleva, y con ella cerrada, lo que se va a quedar. Sin tope, lo que manda es el margen
        let mut bruto = match self.sin_tope() {
            Some(_) => (self.ajustes.entre_todos).map_or(f64::INFINITY, |x| x * capital - fuera),
            None => 1.05 * total - fuera,
        };
        for (hay, p) in lleva.iter().zip(&pesos) {
            let queda = match self.abierta() {
                true => hay.abs(),
                false => (p * hay.signum()).clamp(0.0, hay.abs()),
            };
            bruto -= if queda.is_finite() {
                queda * total
            } else {
                0.0
            };
        }
        // Los que ya se llevan tienen su sitio, aunque se estén cerrando
        let mut con_algo = cuenta.posiciones.values().filter(|q| **q != 0.0).count();
        for i in orden {
            let (s, precio, p) = (&self.nombres[i], precios[i], &mut pesos[i]);
            let Some(r) = reglas.get(s).filter(|_| precio > 0.0 && p.is_finite()) else {
                continue;
            };
            let (f, mut pide) = (r.limite, p.abs() * total);
            let hay = (lleva[i] * p.signum()).max(0.0) * total;
            if pide <= hay {
                continue;
            }
            // Aquí se mide lo que se añade: lo que se suelta ya viene en sus trozos. Las de Asia del domingo traen su tope puesto
            let parte = self.partes(capital).filter(|_| !asia.contains(s));
            if let Some(parte) = parte.filter(|x| pide > hay + x) {
                pide = hay + parte;
                *p = p.signum() * pide / total;
            }
            let usado = margen.iniciales.get(s).copied().unwrap_or_default();
            let abre = !freno && libre >= 0.0;
            let limite = cuenta.cabe(s, if abre { usado + libre } else { 0.0 });
            let limite = limite.min(hay + bruto.max(0.0));
            let limite = limite.min(hay + lados.cabe(i, *p) * total);
            // Redondear al lote más cercano tampoco puede pasar del tope de este contrato
            let limite = match reparte {
                Some(_) => limite.min(topes[i].max(0.0) * total * (1.0 + 1e-9)),
                None => limite,
            };
            // El lote más cercano puede superar tanto el presupuesto como el techo del contrato.
            let mut ocupa = pide.max(al_lote(f, pide, precio) * precio);
            if ocupa > limite {
                let entero = en_lotes(f, limite / precio) * precio;
                let basta = entero >= 1.02 * f.min_notional && entero <= limite;
                ocupa = if basta { entero.max(hay) } else { hay };
                *p = p.signum() * ocupa / total;
            }
            // El que se completa no espera a la vez a venderse: cabe una orden por contrato. Si lo que falta no da para una,
            // se queda como estaba
            if gana.contains_key(s) {
                let falta = al_lote(f, p.abs() * total, precio) * precio - hay;
                if falta < 1.02 * f.min_notional || !hace_falta(i, *p) {
                    *p = lleva[i];
                    continue;
                }
                gana.remove(s);
            }
            if hace_falta(i, *p) {
                let nuevo = cuenta.posiciones.get(s).is_none_or(|q| *q == 0.0);
                let lleno = nuevo && (self.ajustes.juntos).is_some_and(|n| con_algo >= n);
                if lleno || con_orden.len() >= self.contratos() && !con_orden.contains(s.as_str()) {
                    *p = p.signum() * hay / total;
                    continue;
                }
                con_algo += usize::from(nuevo);
                con_orden.insert(s);
            }
            libre -= (ocupa / cuenta.palanca(s, ocupa) - usado).max(0.0);
            bruto -= (ocupa - hay).max(0.0);
            lados.suma(i, *p, (ocupa - hay).max(0.0) / total);
        }
        // Fuera de aquí todos los pesos son partes de lo de siempre
        let de_siempre = veces / self.ajustes.veces;
        let pesos = (self.nombres.iter().zip(pesos).zip(precios))
            .filter(|((_, p), precio)| p.is_finite() && precio.is_finite())
            .map(|((s, p), precio)| (s.clone(), (p * de_siempre, precio)))
            .collect();
        Ok(Quieren {
            pesos,
            gana,
            ya,
            coge,
        })
    }
}

pub(super) fn es_suyo(v: &Value) -> bool {
    v["contractType"] == "TRADIFI_PERPETUAL" && v["quoteAsset"] == "USDT"
}

/// Sin regla local puede faltar el contrato o haber fallado alguno de sus filtros.
fn sin_regla_de_ejecucion(info: &Value, reglas: &Mapa<Reglas>) -> Resultado<Vec<String>> {
    let mut faltan = Vec::new();
    for f in filas(&info["symbols"])? {
        if es_suyo(f) && f["status"] == "TRADING" && f["underlyingType"] == "EQUITY" {
            let s = simbolo(f)?;
            if !reglas.contains_key(s) {
                faltan.push(s.to_owned());
            }
        }
    }
    faltan.sort_unstable();
    Ok(faltan)
}

/// Los que se pueden operar ahora en la bolsa real.
pub(super) fn que_cotizan(info: &Value) -> Resultado<Vec<&str>> {
    (filas(&info["symbols"])?.iter())
        .filter(|v| es_suyo(v) && v["status"] == "TRADING")
        .map(simbolo)
        .collect()
}

/// Cuántas horas antes que la bolsa vuelve a tener precio lo que hay detrás de un contrato, si es que vuelve antes: los
/// futuros de materias primas, a las 18:00 del domingo de Nueva York, y las divisas, a las 17:00.
pub(super) fn vuelve_antes(v: &Value) -> Option<u64> {
    match v["underlyingType"].as_str()? {
        "COMMODITY" => Some(2),
        "FX" => Some(3),
        _ => None,
    }
}

/// Todos los que no son de criptomonedas, coticen o no y sea cual sea su moneda.
pub(super) fn contratos(info: &Value) -> Resultado<BTreeSet<String>> {
    (filas(&info["symbols"])?.iter())
        .filter(|v| v["contractType"] == "TRADIFI_PERPETUAL")
        .map(|v| simbolo(v).map(String::from))
        .collect()
}

pub(super) fn catalogo(info: &Value) -> Resultado<Mapa<Reglas>> {
    contratos_de(info, |_| true, es_suyo, false)
}

/// Cuántas velas le faltan a un contrato hasta `ultima`.
fn faltan(v: Option<&Velas>, ultima: u64) -> usize {
    v.map_or(HORAS, |v| {
        ((ultima.saturating_sub(v.ultima) / HORA_MS) as usize).min(HORAS)
    })
}

/// Las últimas `n` velas de un contrato: cierre y dinero de cada hora.
async fn bajar(b: &impl Bolsa, s: &str, ultima: u64, n: usize) -> Resultado<Vec<[f64; 2]>> {
    let desde = ultima + HORA_MS - n as u64 * HORA_MS;
    let mut nuevas = vec![[f64::NAN; 2]; n];
    if n == 0 {
        return Ok(nuevas);
    }
    let datos = b
        .datos(Dato::Velas {
            simbolo: s,
            desde,
            n,
            prima: false,
        })
        .await?;
    for fila in filas(&datos)? {
        let t = fila[0].as_u64().ok_or("vela sin hora")?;
        let i = t.checked_sub(desde).filter(|d| d % HORA_MS == 0);
        let hueco = i.and_then(|d| nuevas.get_mut((d / HORA_MS) as usize));
        *hueco.ok_or("vela fuera de página")? = [numero(&fila[4])?, numero(&fila[7])?];
    }
    Ok(nuevas)
}

impl Velas {
    fn vacias() -> Self {
        Self {
            ultima: 0,
            cierre: vec![f64::NAN; HORAS],
            dinero: vec![f64::NAN; HORAS],
        }
    }

    fn pon(&mut self, ultima: u64, nuevas: &[[f64; 2]]) {
        for (columna, cual) in [(&mut self.cierre, 0), (&mut self.dinero, 1)] {
            columna.drain(..nuevas.len());
            columna.extend(nuevas.iter().map(|x| x[cual]));
        }
        self.ultima = ultima;
    }
}

/// Lo que tiene que haber de cada contrato al empezar esta hora, y con qué rehacerlo cada poco. Con la bolsa abierta, y sin
/// lo aprendido entre semana, nada: lo que quede se cierra.
pub(super) async fn calcular(
    b: &impl Bolsa,
    reglas: &Mapa<Reglas>,
    ultima: u64,
    ajustes: &Ajustes,
    cuenta: &Cuenta,
    memoria: &mut Memoria,
) -> Resultado<Objetivo> {
    let fin = ultima + HORA_MS;
    let cerrada = regla::cerrada(fin);
    if !cerrada {
        memoria.vistos.clear();
        if ajustes.semana.is_none() {
            *memoria = Memoria::default();
            if let Some(c) = b.canal() {
                c.escucha_a(&[]);
            }
            return Ok(Objetivo {
                ultima,
                bolsa: true,
                ..Default::default()
            });
        }
    }
    let info = b.datos(Dato::CatalogoReal).await?;
    let suyos = || (filas(&info["symbols"])).map(|v| v.iter().filter(|v| es_suyo(v)));
    let nombres = que_cotizan(&info)?;
    let sin_regla = sin_regla_de_ejecucion(&info, reglas)?;
    if !sin_regla.is_empty() {
        una_vez(format!(
            "BOLSA acciones con señal pública sin regla operable en Testnet: {}",
            sin_regla.join(",")
        ));
    }
    // Desde esta hora, de éstos alguien ya sabe lo que valen. Los que haya se cierran, y su sitio es de otro
    memoria.han_vuelto = (suyos()?)
        .filter(|v| vuelve_antes(v).is_some_and(|horas| !regla::cerrados_todos(fin, horas)))
        .filter_map(|v| v["symbol"].as_str().map(str::to_owned))
        .collect();
    let velas = &mut memoria.velas;
    velas.retain(|s, _| nombres.contains(&s.as_str()));
    let mut fallan = 0;
    // De ocho en ocho: mientras no acabe, no hay órdenes puestas
    for juntos in nombres.chunks(8) {
        if corte_cada(HORA_MS, b.ahora()) != ultima {
            return Err("corte vencido".into());
        }
        let piden = (juntos.iter()).map(|s| bajar(b, s, ultima, faltan(velas.get(*s), ultima)));
        for (s, llega) in juntos.iter().zip(join_all(piden).await) {
            match llega {
                Ok(nuevas) => {
                    (velas.entry((*s).into()).or_insert_with(Velas::vacias)).pon(ultima, &nuevas)
                }
                // Si no llegan, se queda como estaba y a la hora siguiente se piden todas las que falten
                Err(e) => {
                    println!("BOLSA {s} sin velas: {e}");
                    fallan += 1;
                    // Uno raro se queda fuera. Si son muchos, lo raro es la red
                    if fallan * 10 > nombres.len() {
                        return Err(e);
                    }
                }
            }
        }
    }
    // Una hora antes de que vuelva la bolsa ya se tiene casi todo, que al arrancar tarda minutos
    let asia = mira_asia(ajustes, fin);
    if asia || ajustes.semana.is_some() && !(cerrada && regla::cerrada(fin + HORA_MS)) {
        let sigue = || corte_cada(HORA_MS, b.ahora()) == ultima;
        memoria.minutero.a_ritmo(ajustes.cada_semana);
        (memoria.minutero.completa(b, &nombres, sigue)).await?;
        #[cfg(feature = "repaso-noche")]
        if let Some(tabla) = ajustes.repartidor.as_ref().and_then(|r| r.notas.as_ref()) {
            memoria.minutero.comparte(tabla, b.ahora(), &nombres);
        }
    }
    if let Some(canal) = b.canal() {
        canal.escucha_a(if cerrada && !asia { &[] } else { &nombres });
    }
    let libros = leer_libros(&b.datos(Dato::Libros).await?, b.ahora())?;
    let vivo = seleccion(ultima, ajustes, cuenta, reglas, memoria, &libros);
    let mirada = Mirada::pide(b, !cerrada || asia).await?;
    repartir(vivo?, ultima, &mirada, b.ahora(), cuenta, reglas, memoria)
}

pub(super) fn mira_asia(ajustes: &Ajustes, fin: u64) -> bool {
    regla::cerrada(fin)
        && ajustes.semana.is_some()
        && ajustes
            .aperturas
            .as_ref()
            .is_some_and(|a| a.antiguas(fin, fin + HORA_MS - 1).next().is_some())
}

pub(super) fn seleccion(
    ultima: u64,
    ajustes: &Ajustes,
    cuenta: &Cuenta,
    reglas: &Mapa<Reglas>,
    memoria: &Memoria,
    libros: &Mapa<Cotizacion>,
) -> Resultado<Vivo> {
    let fin = ultima + HORA_MS;
    let cerrada = regla::cerrada(fin);
    let asia = mira_asia(ajustes, fin);
    if !cerrada && ajustes.semana.is_none() {
        return Err("sin modelo de semana".into());
    }
    let velas: Vec<_> = (memoria.velas.iter())
        .filter(|(_, v)| v.ultima == ultima)
        .collect();
    let series: Vec<_> = (velas.iter())
        .map(|(s, v)| {
            let cotiza = reglas
                .get(*s)
                .is_some_and(|r| r.entrega >= fin + RETIRADA_MS);
            let real = v.cierre[HORAS - 1];
            regla::Serie {
                cierre: &v.cierre,
                dinero: &v.dinero,
                // Al que ya se lleva no se le echa una hora entera porque en este momento no se vea bien su libro
                se_opera: cotiza
                    && !ajustes.quita.contains(*s)
                    && !(cerrada && memoria.han_vuelto.contains(s.as_str()))
                    && (cuenta.posiciones.contains_key(*s)
                        || libros.get(*s).is_some_and(|l| l.creible(real))),
            }
        })
        .collect();
    let regla = match (cerrada, &ajustes.semana) {
        (false, Some(sabe)) => bolsa_abierta::dia(&series).map(|d| Regla::Abierta(d, sabe.clone())),
        _ => regla::foto(&series, ultima).map(Regla::Cerrada),
    };
    Ok(Vivo {
        regla: regla.ok_or("contratos insuficientes")?,
        asia: if asia {
            Some(bolsa_abierta::dia(&series).ok_or("sin día de Asia")?)
        } else {
            None
        },
        ajustes: ajustes.clone(),
        manda: Manda::siempre(ajustes.dolares),
        cierra: Cierra::default(),
        nombres: velas.iter().map(|(s, _)| (*s).clone()).collect(),
        mirado: 0,
        parte: 1.0,
        trabaja: f64::INFINITY,
        #[cfg(test)]
        notas: std::env::var_os("TG_SIMULA_ORDENES").map(|_| Mutex::default()),
    })
}

pub(super) fn repartir(
    mut vivo: Vivo,
    ultima: u64,
    mirada: &Mirada,
    ahora: u64,
    cuenta: &Cuenta,
    reglas: &Mapa<Reglas>,
    memoria: &mut Memoria,
) -> Resultado<Objetivo> {
    vivo.mirado = ahora;
    let mut o = Objetivo {
        ultima,
        bolsa: true,
        ..Default::default()
    };
    Quieren {
        pesos: o.pesos,
        gana: o.gana,
        ya: o.ya,
        coge: o.coge,
    } = vivo.pesos_de_ahora(mirada, ahora, cuenta, reglas, memoria)?;
    o.delante = vivo.abierta() && vivo.ajustes.delante;
    // Sin banda: de eso se encarga ORDEN
    o.costes = o.pesos.keys().map(|s| (s.clone(), 0.0)).collect();
    for (i, salto) in match &vivo.regla {
        Regla::Cerrada(f) => f.saltos(),
        Regla::Abierta(d, _) => d.saltos(),
    } {
        o.saltos.insert(vivo.nombres[i].clone(), salto);
    }
    o.vivo = Some(vivo);
    Ok(o)
}

#[cfg(test)]
pub(super) mod pruebas {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Sábado 19 de diciembre de 2026, 12:00 UTC.
    const T: u64 = 1_797_681_600_000;
    pub(in super::super) const TODOS: usize = 20;

    // Mismo historial reescalado, desvíos de signo alterno. A mayor índice, más promete.
    pub(in crate::cartera_viva) fn escenario(en_uno: f64) -> (Vivo, Mirada, Mapa<Reglas>) {
        let reglas = catalogo(&info()).unwrap();
        let nombres: Vec<_> = reglas.keys().cloned().collect();
        let precios = nombres
            .iter()
            .map(|s| json!({"symbol":s,"price":100}))
            .collect();
        let historia: Vec<Vec<f64>> = (0..TODOS)
            .map(|i| {
                let lado = if i % 2 == 0 { 1.0 } else { -1.0 };
                let base = 100.0 * (lado * (i + 1) as f64 * 0.003).exp();
                (0..HORAS)
                    .map(|h| {
                        if h < HORAS - 48 && h % 2 == 0 {
                            base * 1.002
                        } else {
                            base
                        }
                    })
                    .collect()
            })
            .collect();
        let series: Vec<_> = historia
            .iter()
            .map(|cierre| regla::Serie {
                cierre,
                dinero: &[1e6; HORAS],
                se_opera: true,
            })
            .collect();
        let vivo = Vivo {
            regla: Regla::Cerrada(regla::foto(&series, T - HORA_MS).unwrap()),
            asia: None,
            ajustes: Ajustes {
                veces: 7.0,
                en_uno: Some(en_uno),
                ..SIEMPRE
            },
            manda: Manda::siempre(None),
            cierra: Cierra::default(),
            nombres,
            mirado: T + MINUTO_MS,
            parte: 1.0,
            trabaja: f64::INFINITY,
            notas: None,
        };
        (vivo, Mirada::solo(precios), reglas)
    }

    /// Un árbol de una sola hoja, que no espera que vuelva nada: con él no se abre ninguno.
    pub(in super::super) fn nada_vuelve() -> Arc<regla::Aprendido> {
        let mut hoja = [0; 52];
        hoja[..6].copy_from_slice(b"BOLSA1");
        (hoja[8], hoja[28], hoja[32], hoja[36]) = (12, 1, 1, 255);
        Arc::new(regla::Aprendido::lee(&hoja).unwrap())
    }

    fn con_palanca(x: u8, techo: f64) -> Cuenta {
        let nombres = (0..TODOS).map(|i| format!("C{i:02}USDT"));
        Cuenta {
            patrimonio: 100.0,
            palancas: nombres.clone().map(|s| (s, x)).collect(),
            tramos: Arc::new(tramos_simulados(nombres, 20, techo).unwrap()),
            ..Default::default()
        }
    }

    /// El uno se mueve al revés que los demás, y del dos no se sabe. El caso que debe fallar: que vender el uno no quite sitio a
    /// comprar el cero, cuando con la misma bajada pierden los dos.
    #[test]
    fn el_que_se_mueve_al_reves_cuenta_en_el_otro_lado() {
        let mut l = Lados {
            juntos: vec![1.0, -1.5, f64::NAN, 0.01],
            tope: Some(2.0),
            ..Default::default()
        };
        l.suma(0, 0.3, 1.0);
        l.suma(1, -0.1, 0.5);
        let cabe = |i, peso| l.cabe(i, peso);
        assert_eq!(
            [cabe(0, 1.0), cabe(2, 1.0), cabe(3, 1.0)],
            [0.25, 0.25, 1.25]
        );
        assert_eq!([cabe(1, -1.0), cabe(1, 1.0)], [0.25 / 1.5, 2.0 / 1.5]);
        assert_eq!([cabe(0, -1.0), cabe(9, -1.0)], [2.0, 2.0]);
        // Pasado el tope no cabe nada, y sin tope cabe todo
        l.suma(0, 1.0, 5.0);
        assert_eq!((l.cabe(0, 1.0), l.cabe(0, -1.0)), (0.0, 2.0));
        l.tope = None;
        assert_eq!(l.cabe(0, 1.0), f64::INFINITY);
    }

    // Cae si se netean los lados, se pierde el suelo o el último se adelanta al penúltimo.
    #[test]
    fn lado_tres_compras_dos_ventas_y_un_exceso() {
        let mut l = Lados {
            juntos: vec![1., 2., 0.01, -1., -0.5, 1.],
            tope: Some(4.),
            ..Default::default()
        };
        l.suma(5, -5., 5.);
        for (i, pide, sale) in [
            (0, 1., 1.),
            (1, 0.5, 0.5),
            (2, 5., 5.),
            (3, -0.5, -0.5),
            (4, -2., -1.),
            (5, -1., 0.),
        ] {
            let cabe = l.cabe(i, pide);
            let agrega = pide.signum() * cabe.min(pide.abs());
            assert_eq!(agrega, sale);
            l.suma(i, pide, agrega.abs());
        }
        assert_eq!(l.van, [4., 5.]);
    }

    // Cae si se omite el descuento entre contratos, se invierte la prioridad o se hereda el lado del día.
    #[test]
    fn lado_del_cierre_respeta_el_orden_y_la_ausencia() {
        let (mut v, mirada, reglas) = escenario(0.35);
        let c = con_palanca(20, 1e9);
        let pesos = |v: &Vivo| {
            v.pesos(&mirada, v.mirado, &c, &reglas, &mut Memoria::default())
                .unwrap()
                .pesos
        };
        let antes = pesos(&v);
        v.manda.lado = Some(1.);
        v.cierra = Cierra::lee("{}").unwrap();
        assert_eq!(pesos(&v), antes);
        v.cierra = Cierra::lee(r#"{"lado":1}"#).unwrap();
        let ahora = pesos(&v);
        for signo in [-1.0_f64, 1.] {
            let suma = |p: &Mapa<(f64, f64)>| {
                p.values()
                    .map(|(x, _)| (signo * *x).max(0.) * 7.)
                    .sum::<f64>()
            };
            assert!(suma(&antes) > 1. && suma(&ahora) <= 1. + 1e-9);
        }
        for s in ["C19USDT", "C18USDT"] {
            assert_ne!(antes[s].0, 0.);
            assert_eq!(ahora[s], antes[s]);
        }
    }

    // Cae si se presta el resto pendiente, se duplica el parcial o se permiten catorce veces.
    #[test]
    fn lado_cuatro_reserva_en_el_mismo_segundo_y_rechaza_catorce() {
        let (mut v, _, _) = escenario(0.35);
        v.cierra = Cierra::lee(r#"{"lado":4}"#).unwrap();
        let c = con_palanca(20, 1e9);
        let mut comun = Comun::default();
        comun.tope = Some(14.);
        comun.lados = LimiteLados::de(&v, &c);
        comun.fotos = vec![c; 2];
        for s in ["A", "B"] {
            comun.marcas.insert(s.into(), (T, 100.));
            comun.sentidos.insert(s.into(), 1.);
        }
        comun.reservas.insert("A".into(), (0., 3.));
        assert!(comun.cabe_el_lado("A", T).is_some());
        for (cantidad, cabe) in [(1., true), (1.01, false), (11., false)] {
            comun.fotos[1].posiciones.clear();
            comun.reservas.insert("B".into(), (0., cantidad));
            assert_eq!(comun.cabe_el_lado("B", T).is_some(), cabe);
            comun.fotos[1].posiciones.insert("A".into(), 1.5);
            assert_eq!(comun.cabe_el_lado("B", T).is_some(), cabe);
        }
        comun.reservas.remove("A");
        comun.reservas.insert("B".into(), (0., 2.5));
        assert!(comun.cabe_el_lado("B", T).is_some());
    }

    // Cae si al agotar el lado se bloquea cerrar o se fuerza liquidar en vez de reducir un trozo.
    #[test]
    fn lado_agotado_deja_cerrar_y_reducir() {
        let (mut v, mirada, reglas) = escenario(0.35);
        let mut c = con_palanca(20, 1e9);
        let s = "C18USDT";
        c.posiciones.insert(s.into(), -1.2);
        let queda = |v: &Vivo| {
            let q = v
                .pesos(&mirada, v.mirado, &c, &reglas, &mut Memoria::default())
                .unwrap();
            q.pesos[s].0 * 700.
        };
        v.cierra = Cierra::lee(r#"{"sale":[0.1,10,10]}"#).unwrap();
        let antes = queda(&v);
        v.cierra.lado = Some(1.);
        assert!((antes + 110.).abs() < 1e-8);
        assert_eq!(queda(&v), antes);
        let mut comun = Comun::default();
        comun.tope = Some(14.);
        comun.lados = LimiteLados::de(&v, &c);
        comun.fotos = vec![c; 2];
        comun.sentidos.insert(s.into(), -1.);
        comun.marcas.insert(s.into(), (T, 100.));
        assert!(comun.cabe_el_lado(s, T).is_none());
        for cantidad in [-1.2, -0.1] {
            assert!(comun.respalda(&Pedido::cierre(s, cantidad, 9, None).unwrap(), T));
        }
    }

    /// Con la bolsa cerrada y mucho dinero se entra y se sale por partes, y cada uno lleva lo que diga la regla de ese dinero. El
    /// caso que debe fallar: que se pida de una vez todo lo que le toca, que se suelte entero, o que con poco dinero cambie algo.
    #[test]
    fn con_la_bolsa_cerrada_manda_la_regla_del_dinero_que_hay() {
        let con_parte = |pone: f64, en_uno: f64, veces: f64, pierde: f64, cierres: Value| {
            let (mut v, mirada, reglas) = escenario(en_uno);
            (v.ajustes.veces, v.ajustes.pierde) = (veces, pierde);
            // El lado de reglas no debe heredarse en cierres.
            let archivo = json!({"pone": [1, pone], "reglas": [{"lado": 1}], "cierres": cierres});
            let archivo = archivo.to_string();
            v.ajustes.repartidor = Some(Arc::new(Repartidor::lee(archivo.as_bytes()).unwrap()));
            (v, mirada, reglas)
        };
        let con = |en_uno: f64, veces: f64, pierde: f64, cierres: Value| {
            con_parte(1.0, en_uno, veces, pierde, cierres)
        };
        // Los dólares que quiere de cada uno con lo que lleva, y lo menos que se manda
        let quiere = |(mut v, mirada, reglas): (Vivo, Mirada, Mapa<Reglas>),
                      dinero: f64,
                      lleva: &[(&str, f64)]| {
            let c = Cuenta {
                patrimonio: dinero,
                posiciones: (lleva.iter())
                    .map(|(s, x)| ((*s).to_owned(), x / 100.0))
                    .collect(),
                ..con_palanca(20, 1e9)
            };
            let ahora = v.mirado;
            let q = v.pesos_de_ahora(&mirada, ahora, &c, &reglas, &mut Memoria::default());
            let suyo = v.dinero(&c);
            let todo = v.ajustes.veces * suyo;
            let quiere: Mapa<_> = (q.unwrap().pesos.into_iter())
                .map(|(s, (p, _))| (s, p * todo))
                .collect();
            (quiere, v.minima("C19USDT", suyo))
        };
        let casi = |(a, x): (Mapa<f64>, f64), (b, y): (Mapa<f64>, f64)| {
            let igual = |(a, b): (&f64, &f64)| (a - b).abs() < 1e-6;
            a.keys().eq(b.keys()) && a.values().zip(b.values()).all(igual) && igual((&x, &y))
        };
        let q = regla::QUITA;
        let siempre = quiere(con(0.35, 7.0, q, json!([])), 10_000.0, &[]);
        let pone = |x: &Mapa<f64>| x.values().map(|x| x.abs()).sum::<f64>();
        let entero = siempre.0["C18USDT"];
        assert!(
            entero > 3_000.0 && siempre.0["C19USDT"] < -3_000.0 && pone(&siempre.0) > 40_000.0,
            "{siempre:?}"
        );
        assert_eq!(
            quiere(con(0.35, 7.0, q, json!([{}])), 10_000.0, &[]),
            siempre
        );
        // Lo que dice la regla es lo mismo que si lo dijeran las opciones
        for (regla, veces, en_uno, pierde) in [
            (json!([{"en_uno": 0.2, "pierde": 0.05}]), 7.0, 0.2, 0.05),
            (json!([{"veces": 3.5}]), 3.5, 0.35, q),
            // Más que lo de siempre, no
            (json!([{"veces": 14}]), 7.0, 0.35, q),
        ] {
            for lleva in [&[][..], &[("C18USDT", 900.0), ("C17USDT", -900.0)]] {
                let dice = quiere(con(0.35, 7.0, q, regla.clone()), 10_000.0, lleva);
                let otra = quiere(con(en_uno, veces, pierde, json!([])), 10_000.0, lleva);
                assert!(casi(dice, otra), "{regla} {lleva:?}");
            }
        }
        let partes = json!([{}, {"desde": 5_000, "margen": 0.3, "suyo": 0.01, "inclina": 0.45,
            "entra": [0.05, 60, 5_000], "sale": [0.03, 60, 5_000]}]);
        let por_partes = |dinero: f64, lleva: &[(&str, f64)]| {
            quiere(con(0.35, 7.0, q, partes.clone()), dinero, lleva)
        };
        let (entra, menor) = por_partes(10_000.0, &[]);
        assert!((entra["C18USDT"] - 500.0).abs() < 1e-6 && (menor - 125.0).abs() < 1e-9);
        assert!(entra.values().all(|x| x.abs() < 500.01) && pone(&entra) < pone(&siempre.0));
        // Cada vez otra parte, y lo que va del revés se suelta en trozos: al final, entero, y se entra por el otro lado
        for (lleva, va) in [
            (500.0, 1_000.0),
            (entero - 200.0, entero),
            (-2_000.0, -1_700.0),
            (-500.0, -200.0),
            (-400.0, 500.0),
        ] {
            let q = por_partes(10_000.0, &[("C18USDT", lleva)]).0["C18USDT"];
            assert!((q - va).abs() < 1e-6, "{lleva}: {q}");
        }
        // Con media cuenta, todo como si sólo hubiera la mitad: también la regla que manda
        for (dinero, lleva) in [
            (10_000.0, &[][..]),
            (10_000.0, &[("C18USDT", 500.0)]),
            (4_000.0, &[]),
        ] {
            let media = quiere(
                con_parte(0.5, 0.35, 7.0, q, partes.clone()),
                2.0 * dinero,
                lleva,
            );
            assert!(casi(media, por_partes(dinero, lleva)), "{dinero} {lleva:?}");
        }
        // Con poco dinero manda la primera, que no dice nada
        for lleva in [&[][..], &[("C19USDT", -600.0)]] {
            let igual = quiere(con(0.35, 7.0, q, json!([])), 1_000.0, lleva);
            assert_eq!(por_partes(1_000.0, lleva), igual);
        }
        // Con la cuenta rondando el escalón manda la misma, y si los pesos no salen no cambia nada
        let (mut v, mirada, reglas) = con(0.35, 7.0, q, partes.clone());
        let mut memoria = Memoria::default();
        let mut por_partes = |mirada: &Mirada, dinero: f64| {
            let c = Cuenta {
                patrimonio: dinero,
                ..con_palanca(20, 1e9)
            };
            let q = v.pesos_de_ahora(mirada, T + MINUTO_MS, &c, &reglas, &mut memoria);
            (q.is_ok(), v.cierra.partes(dinero).is_some())
        };
        for (mirada, dinero, dice) in [
            (&mirada, 6_000.0, (true, true)),
            (&mirada, 4_600.0, (true, true)),
            (&Mirada::default(), 1_000.0, (false, true)),
            (&mirada, 4_600.0, (true, true)),
            (&mirada, 4_400.0, (true, false)),
        ] {
            assert_eq!(por_partes(mirada, dinero), dice, "{dinero}");
        }
        // La parte de la cuenta con la que se trabaja tampoco cambia si los pesos no salen
        let (mut v, mirada, reglas) = con_parte(0.5, 0.35, 7.0, q, json!([]));
        let ciega = Mirada::default();
        for (mirada, parte) in [(&ciega, 1.0), (&mirada, 0.5), (&ciega, 0.5)] {
            let c = con_palanca(20, 1e9);
            let q = v.pesos_de_ahora(mirada, v.mirado, &c, &reglas, &mut Memoria::default());
            assert_eq!((q.is_ok(), v.parte), (!std::ptr::eq(mirada, &ciega), parte));
        }
        // El margen, el dinero de cada uno y lo que se inclina llegan al reparto; con las de Asia, sólo lo que se pone entre todos
        let (mut v, ..) = con(
            0.35,
            7.0,
            q,
            json!([{"veces": 5, "margen": 0.3, "suyo": 0.01, "inclina": 0.45}]),
        );
        v.al_dinero(10_000.0, &mut Memoria::default());
        let r = v.reparto(10_000.0, None).unwrap();
        assert_eq!(
            [r.veces, r.margen, r.suyo, r.inclina],
            [5.0, 0.3, 0.01, 0.45]
        );
        let r = v.reparto(10_000.0, Some(&v.manda)).unwrap();
        assert_eq!([r.veces, r.margen, r.suyo], [5.0, 0.2, regla::DE_SU_DINERO]);
        // Mirar a todos a la vez también, y sin tope sólo si dice cuánta garantía. A las de Asia no les cambia nada
        for (dice, lleva) in [
            (json!({"aversion": 12}), (Some(12.0), false, 0.7)),
            (
                json!({"aversion": 12, "garantia": 0.9}),
                (Some(12.0), true, 0.9),
            ),
            (json!({}), (None, false, 0.7)),
        ] {
            let (mut v, ..) = con(0.35, 7.0, q, json!([dice]));
            v.al_dinero(10_000.0, &mut Memoria::default());
            let r = v.reparto(10_000.0, None).unwrap();
            assert_eq!((r.aversion, r.sin_tope, r.garantia), lleva);
            let r = v.reparto(10_000.0, Some(&v.manda)).unwrap();
            assert_eq!((r.aversion, r.sin_tope), (None, false));
        }
    }

    #[test]
    fn familia_sin_precio_o_ausente_de_la_foto() {
        let (mut v, mut mirada, reglas) = escenario(0.35);
        let mut c = con_palanca(20, 1000.0);
        let pesos = |v: &Vivo, c: &Cuenta, m: &Mirada| {
            v.pesos(m, v.mirado, c, &reglas, &mut Memoria::default())
                .unwrap()
                .pesos
        };
        let datos = br#"{"familias":[{"nombre":"X","motivo":"mismo valor","miembros":[["C19USDT",1],["C00USDT",1],["OTRAUSDT",1]]}]}"#;
        v.ajustes.familias = Some(Arc::new(Familias::lee(datos).unwrap()));
        assert_ne!(pesos(&v, &c, &mirada)["C19USDT"].0, 0.0);
        c.posiciones.insert("OTRAUSDT".into(), 0.01);
        assert_eq!(pesos(&v, &c, &mirada)["C19USDT"].0, 0.0);
        c.posiciones.clear();
        c.posiciones.insert("C00USDT".into(), 0.01);
        mirada.precios.remove("C00USDT");
        let p = pesos(&v, &c, &mirada);
        assert_eq!(p["C19USDT"].0, 0.0);
        assert_ne!(p["C18USDT"].0, 0.0);
    }

    #[test]
    fn capacidad_de_cien_dolares_con_ochenta_de_margen() {
        let s = "C19USDT";
        for (x, tope) in [(5, 400.0), (10, 800.0), (20, 1600.0), (25, 2000.0)] {
            let mut c = con_palanca(25, 1e6);
            c.tramos = Arc::new(tramos_simulados([s.into()], x, 1e6).unwrap());
            assert_eq!(c.cabe(s, 0.8 * c.patrimonio), tope);
        }
    }

    #[test]
    fn a_veinte_no_cambia_un_peso_y_a_cinco_entran_los_mejores_hasta_cuatro() {
        let (v, mirada, reglas) = escenario(0.35);
        let calcular = |c: &Cuenta| {
            let q = v
                .pesos(&mirada, v.mirado, c, &reglas, &mut Memoria::default())
                .unwrap();
            v.nombres.iter().map(|s| q.pesos[s].0).collect::<Vec<_>>()
        };
        let Regla::Cerrada(foto) = &v.regla else {
            unreachable!()
        };
        let vistos = [regla::Vistos {
            ms: v.mirado,
            precios: vec![100.0; TODOS],
        }];
        let r = v.ajustes.reparto(100.0, None).unwrap();
        let (antes, _) = foto
            .pesos_por_riesgo(&vistos, &[0.0; TODOS], &[true; TODOS], &r, None)
            .unwrap();
        let bruto = |p: &[f64]| p.iter().map(|x| x.abs()).sum::<f64>() * 7.0;
        assert!(bruto(&antes) > 4.0);
        assert_eq!(calcular(&con_palanca(20, 1000.0)), antes);
        let cinco = calcular(&con_palanca(5, 1000.0));
        assert!((bruto(&cinco) - 4.0).abs() < 1e-10, "{cinco:?}");
        assert_eq!(&cinco[9..], &antes[9..]);
        assert!(cinco[..8].iter().all(|x| *x == 0.0));
        assert!((cinco[8].abs() * 700.0 - 15.0).abs() < 1e-9);
        let mut sin_lectura = Cuenta {
            patrimonio: 100.0,
            ..Default::default()
        };
        assert_eq!(calcular(&sin_lectura), cinco);
        sin_lectura.palancas = con_palanca(25, 1000.0).palancas;
        assert_eq!(calcular(&sin_lectura), cinco);

        // Con ocho ya dentro, la regla puede llegar a las siete veces sin inclinarse.
        let mut c = con_palanca(20, 1000.0);
        let mut lleva = [0.0; TODOS];
        for (i, (s, lleva)) in v.nombres.iter().zip(&mut lleva[..8]).enumerate() {
            let cantidad = if i % 2 == 0 { 0.35 } else { -0.35 };
            c.posiciones.insert(s.clone(), cantidad);
            *lleva = cantidad * 100.0 / 700.0;
        }
        let (siete, _) = foto
            .pesos_por_riesgo(&vistos, &lleva, &[true; TODOS], &r, None)
            .unwrap();
        assert!((bruto(&siete) - 7.0).abs() < 1e-10);
        assert_eq!(calcular(&c), siete);
        c.palancas.values_mut().for_each(|x| *x = 5);
        let cuatro = calcular(&c);
        assert!((bruto(&cuatro) - 4.0).abs() < 1e-10);
        assert!((0..8).all(|i| (cuatro[i] - lleva[i]).abs() < 1e-12));
        assert!(cuatro[8..16].iter().all(|x| *x == 0.0));
        assert!((cuatro[16].abs() * 700.0 - 15.0).abs() < 1e-9);
        assert_eq!(&cuatro[17..], &siete[17..]);
    }

    /// El caso que debe fallar: la bolsa está cerrada, todo cae a la vez y lo comprado espera en el libro a que alguien lo quiera.
    #[test]
    fn si_todo_cae_a_la_vez_lo_que_sobra_sale_ya() {
        let (mut v, mut mirada, reglas) = escenario(1.12);
        let mut c = con_palanca(20, 1000.0);
        // Comprado de más: dos veces la cuenta, y sólo de lo que se espera que suba, que son los pares
        for i in [4, 6, 12, 16] {
            c.posiciones.insert(v.nombres[i].clone(), 0.5);
        }
        // Una hora cada cuarto de minuto. Al final, cada uno vale lo que valía por esto
        let mut mira = |v: &Vivo, cae: f64| {
            let vale = |k: u32| 100.0 * (1.0 - cae * f64::from(k) / 240.0);
            let mut memoria = Memoria::default();
            for k in 0..240 {
                let precios = v.nombres.iter().map(|s| (s.clone(), vale(k))).collect();
                let hace = u64::from(240 - k) * 15_000;
                memoria.vistos.push((v.mirado - hace, precios));
            }
            for x in mirada.precios.values_mut() {
                *x = vale(240);
            }
            let q = v.pesos(&mirada, v.mirado, &c, &reglas, &mut memoria);
            q.unwrap()
        };
        assert!(mira(&v, 0.05).ya.is_empty(), "sin pedirlo, no");
        v.ajustes.suelta = Some(0.05);
        for aversion in [json!({}), json!({"aversion": 12})] {
            v.cierra = Cierra::lee(&aversion.to_string()).unwrap();
            assert!(mira(&v, 0.0).ya.is_empty(), "en calma, no");
            let q = mira(&v, 0.05);
            assert!(!q.ya.is_empty(), "{aversion}");
            // Se queda con lo que quitaría la mitad de eso, y empieza por lo que menos promete
            let queda = |s: &String| q.pesos[s].0 * 7.0;
            let suma: f64 = c.posiciones.keys().map(queda).sum();
            assert!((0.4..0.65).contains(&suma), "{aversion} {suma}");
            assert!(q.ya.contains("C04USDT") && queda(&"C04USDT".into()).abs() < 1e-9);
            assert!(q.pesos.iter().all(|(s, p)| !q.ya.contains(s) || p.0 >= 0.0));
        }
    }

    /// Con todos a la vez nadie dice cuántas veces la cuenta: sale de lo que deja Binance en cada contrato.
    #[test]
    fn mirando_a_todos_la_palanca_sale_de_lo_que_deja_binance() {
        let (mut v, mirada, reglas) = escenario(1.12);
        (v.ajustes.veces, v.ajustes.pierde) = (14.0, 0.18);
        v.ajustes.suelta = Some(0.05);
        v.cierra = Cierra::lee(r#"{"aversion": 5}"#).unwrap();
        let llega = |x: u8| {
            let mut c = con_palanca(20, 1e6);
            c.palancas.values_mut().for_each(|p| *p = x);
            // Todas las órdenes se van llenando
            let mut memoria = Memoria::default();
            for k in 0..200 {
                let t = v.mirado + k * 15_000;
                let q = v.pesos(&mirada, t, &c, &reglas, &mut memoria).unwrap();
                let hay = |p: f64| (p * 1400.0 / 100.0 * 1000.0).round() / 1000.0;
                c.posiciones = (q.pesos.iter())
                    .map(|(s, p)| (s.clone(), hay(p.0)))
                    .filter(|(_, q)| *q != 0.0)
                    .collect();
            }
            c.posiciones.values().map(|q| q.abs()).sum::<f64>()
        };
        let [cinco, diez, veinte] = [5, 10, 20].map(llega);
        // Siete décimas de la cuenta en margen, y con más palanca, más. Sin pasar de lo que se pide
        assert!((3.0..=3.6).contains(&cinco), "{cinco}");
        assert!((6.0..=7.1).contains(&diez), "{diez}");
        assert!((11.0..=14.1).contains(&veinte), "{veinte}");
    }

    /// El caso que debe fallar: sin tope, quedarse en lo que se pedía, o seguir con la palanca que tenía puesta cada contrato.
    #[test]
    fn sin_tope_el_total_lo_pone_el_margen_y_cada_uno_va_con_lo_que_deja_binance() {
        let (mut v, mirada, reglas) = escenario(1.12);
        (v.ajustes.veces, v.ajustes.pierde) = (14.0, 0.18);
        v.ajustes.suelta = Some(0.05);
        v.cierra = Cierra::lee(r#"{"aversion": 5}"#).unwrap();
        // Binance deja cincuenta hasta mil dólares y once después, y en la cuenta están a veinte
        let suyos = |s: &String| {
            json!({"symbol": s, "brackets": [
                {"notionalFloor": 0, "notionalCap": 1000, "initialLeverage": 50, "maintMarginRatio": 0.01, "cum": 0},
                {"notionalFloor": 1000, "notionalCap": 1e6, "initialLeverage": 11, "maintMarginRatio": 0.04, "cum": 30}]})
        };
        let tramos: Value = v.nombres.iter().map(suyos).collect();
        let mut c = Cuenta {
            tramos: Arc::new(mantenimiento::leer(&tramos.to_string()).unwrap()),
            ..con_palanca(20, 1e6)
        };
        assert!(v.les_falta_palanca(&c).is_empty(), "sin pedirlo, no");
        v.cierra = Cierra::lee(r#"{"aversion": 5, "garantia": 0.7}"#).unwrap();
        let faltan = v.les_falta_palanca(&c);
        assert_eq!(faltan.len(), v.nombres.len());
        assert!(faltan.values().all(|p| *p == 50));
        // Con más dinero cabe en el tramo de once, y ya tiene más: no se le toca
        c.patrimonio = 1_000.0;
        assert!(v.les_falta_palanca(&c).is_empty());
        c.patrimonio = 100.0;
        c.palancas.remove("C03USDT");
        assert!(!v.les_falta_palanca(&c).contains_key("C03USDT"));
        c.palancas.extend(faltan);
        assert!(v.les_falta_palanca(&c).is_empty(), "ya la tienen");
        let mut llega = |tope| {
            v.ajustes.entre_todos = tope;
            c.posiciones.clear();
            let mut memoria = Memoria::default();
            let mut mas = 0.0f64;
            for k in 0..200 {
                let t = v.mirado + k * 15_000;
                let q = v.pesos(&mirada, t, &c, &reglas, &mut memoria).unwrap();
                let hay = |p: f64| (p * 1400.0 / 100.0 * 1000.0).round() / 1000.0;
                c.posiciones = (q.pesos.iter())
                    .map(|(s, p)| (s.clone(), hay(p.0)))
                    .filter(|(_, q)| *q != 0.0)
                    .collect();
                mas = mas.max(c.posiciones.values().map(|q| q.abs()).sum());
            }
            mas
        };
        // Veinte contratos y de cada uno como mucho 1,12 veces: ahora paran ahí, y no en catorce
        let lleva = llega(None);
        assert!((16.0..=22.5).contains(&lleva), "{lleva}");
        // Si la cuenta entera tiene tope, se reparte sabiéndolo: nunca pide más, y lo que cabe se pone. Aquí cada uno de los
        // veinte se redondea a la milésima más cercana, y entre todos eso son diez como mucho
        for tope in [14.0, 10.0] {
            let lleva = llega(Some(tope));
            let bien = lleva <= tope + 0.01 && lleva > 0.9 * tope;
            assert!(bien, "{lleva} con {tope}");
        }
    }

    #[test]
    fn el_margen_del_parcial_no_se_presta_hasta_la_baja() {
        let (v, mut mirada, reglas) = escenario(0.35);
        mirada.precios.insert("ANTERIOR".into(), 100.);
        let quiere = |viva: bool| {
            let mut c = Cuenta {
                patrimonio: 50.,
                ..con_palanca(20, 1000.)
            };
            c.palancas.insert("ANTERIOR".into(), 20);
            c.tramos = Arc::new(tramos_simulados(c.palancas.keys().cloned(), 20, 1000.).unwrap());
            c.posiciones.insert("ANTERIOR".into(), 0.25);
            let inicial = if viva { "2.5" } else { "1.25" };
            let total = if viva { "40" } else { "38.75" };
            let foto = json!({"totalInitialMargin":total,"totalMaintMargin":"1",
                "positions":[{"symbol":"ANTERIOR","initialMargin":inicial,
                    "positionInitialMargin":"1.25","positionAmt":"0.25"}]});
            c.margenes(&foto, false).unwrap();
            assert_eq!(c.ajeno, 37.5);
            let q = v
                .pesos(&mirada, v.mirado, &c, &reglas, &mut Memoria::default())
                .unwrap();
            q.pesos["C19USDT"].0.abs()
        };
        assert_eq!(quiere(true), 0.);
        assert!(quiere(false) > 0.);
    }

    #[test]
    fn cuenta_el_libro_una_vez_y_no_gasta_el_margen_de_otro_motor() {
        let (v, mirada, reglas) = escenario(0.35);
        let mut c = con_palanca(20, 1000.0);
        let foto = json!({"totalInitialMargin":"79.5","totalMaintMargin":"50",
            "positions":[{"symbol":"C19USDT", "initialMargin":"1", "maxNotional":"25",
                "openOrderInitialMargin":"1","positionInitialMargin":"0"}]});
        c.margenes(&foto, false).unwrap();
        c.reservar("C19USDT", 20.0);
        assert_eq!(c.iniciales["C19USDT"], 1.0);
        let pesos = |c: &Cuenta| {
            v.pesos(&mirada, v.mirado, c, &reglas, &mut Memoria::default())
                .unwrap()
                .pesos
        };
        let p = pesos(&c);
        // Hay 20 esperando más 10 libres. Sólo caben 25 en ese contrato y el resto no alcanza el mínimo.
        assert!((p["C19USDT"].0.abs() * 700.0 - 25.0).abs() < 1e-9);
        assert_eq!(p.values().filter(|p| p.0 != 0.0).count(), 1);
        c.mantenimiento = 50.01;
        assert!(pesos(&c).values().all(|p| p.0 == 0.0));
    }

    /// Con 400 en la cuenta y 100 trabajando se pide lo mismo que con 100, y lo que otro motor tenga ocupado sale de lo que espera.
    /// El caso que debe fallar: que por tener las monedas 80 de garantía no se pueda comprar nada, habiendo 320.
    #[test]
    fn lo_que_no_trabaja_sigue_siendo_garantia() {
        let (mut v, mirada, reglas) = escenario(0.35);
        v.trabaja = 100.0;
        let pesos = |patrimonio, ajeno, mantenimiento| {
            let c = Cuenta {
                patrimonio,
                ajeno,
                mantenimiento,
                ..con_palanca(20, 1000.0)
            };
            let q = v.pesos(&mirada, v.mirado, &c, &reglas, &mut Memoria::default());
            q.unwrap().pesos
        };
        let sola = pesos(100.0, 0.0, 0.0);
        assert!(sola.values().any(|p| p.0 != 0.0));
        assert_eq!(pesos(400.0, 80.0, 50.01), sola);
        for (ajeno, mantenimiento) in [(320.0, 0.0), (0.0, 200.01)] {
            let nada = pesos(400.0, ajeno, mantenimiento);
            assert!(nada.values().all(|p| p.0 == 0.0), "{ajeno} {mantenimiento}");
        }
    }

    #[test]
    fn solo_piden_a_la_vez_los_que_deja_binance_y_salir_se_puede_siempre() {
        let (mut v, mirada, reglas) = escenario(0.35);
        let mut c = con_palanca(20, 1000.0);
        let pesos = |v: &Vivo, c: &Cuenta, t, memoria: &mut Memoria| -> Vec<f64> {
            let q = v.pesos(&mirada, t, c, &reglas, memoria).unwrap();
            v.nombres.iter().map(|s| q.pesos[s].0 * 700.0).collect()
        };
        let t = cupo::CICLO_MS * (v.mirado / cupo::CICLO_MS);
        let todos = pesos(&v, &c, t, &mut Memoria::default());
        let piden = |p: &[f64]| (0..TODOS).filter(|i| p[*i] != 0.0).collect::<Vec<_>>();
        assert!(piden(&todos).len() > 8);
        v.ajustes.contratos = Some(4);
        let mut memoria = Memoria::default();
        let cuatro = pesos(&v, &c, t, &mut memoria);
        // Los cuatro que más prometen
        assert_eq!(piden(&cuatro), [16, 17, 18, 19]);
        assert!(piden(&cuatro).iter().all(|i| cuatro[*i] == todos[*i]));
        // Mientras no se llenan no entra otro. Cuando ya los tiene no piden nada, y hacen sitio
        assert_eq!(pesos(&v, &c, t + 60_000, &mut memoria), cuatro);
        for i in piden(&cuatro) {
            c.posiciones.insert(v.nombres[i].clone(), cuatro[i] / 100.0);
        }
        let ocho = pesos(&v, &c, t + 120_000, &mut memoria);
        assert_eq!(piden(&ocho).len(), 8);
        // Diez del lado que pierde salen a la vez, aunque sólo quepan cuatro, y no entra ninguno
        c.posiciones.clear();
        for (s, p) in v.nombres.iter().zip(&todos).skip(10) {
            c.posiciones.insert(s.clone(), -p.signum() * 0.35);
        }
        let salen = pesos(&v, &c, t + 180_000, &mut memoria);
        assert!(
            salen[10..]
                .iter()
                .zip(&todos[10..])
                .all(|(p, q)| p * q >= 0.0),
            "{salen:?}"
        );
        assert!(salen[..10].iter().all(|p| *p == 0.0));
    }

    #[test]
    fn no_se_llega_a_los_contratos_con_los_que_binance_deja_solo_cerrar() {
        let (mut v, mirada, reglas) = escenario(0.35);
        let mut c = con_palanca(20, 1000.0);
        let pesos = |v: &Vivo, c: &Cuenta| -> Vec<f64> {
            let q = v.pesos(&mirada, v.mirado, c, &reglas, &mut Memoria::default());
            let q = q.unwrap();
            v.nombres.iter().map(|s| q.pesos[s].0 * 700.0).collect()
        };
        let piden = |p: &[f64]| (0..TODOS).filter(|i| p[*i] != 0.0).collect::<Vec<_>>();
        let todos = pesos(&v, &c);
        v.ajustes.juntos = Some(4);
        let cuatro = pesos(&v, &c);
        assert_eq!(piden(&cuatro), [16, 17, 18, 19]);
        // Ya los tiene: al contrario que con las órdenes, no hace sitio, y lo que se lleva se puede completar
        for i in piden(&cuatro) {
            c.posiciones
                .insert(v.nombres[i].clone(), 0.5 * cuatro[i] / 100.0);
        }
        assert_eq!(pesos(&v, &c), cuatro);
        // Uno que sale ocupa sitio hasta que no queda nada. Una posición a cero no ocupa
        let sale = &v.nombres[0];
        let q = c.posiciones.remove(&v.nombres[19]).unwrap();
        (c.posiciones).insert(sale.clone(), -todos[0].signum() * 0.35);
        let ahora = pesos(&v, &c);
        assert!(ahora[0] * todos[0] >= 0.0 && ahora[19] == 0.0);
        c.posiciones.insert(sale.clone(), 0.0);
        assert_eq!(pesos(&v, &c)[19].signum(), q.signum());
        assert_eq!(piden(&pesos(&v, &c)).len(), 4);
    }

    #[test]
    fn el_mantenimiento_se_calcula_con_deduccion_y_no_recorta_la_posicion() {
        let (v, mirada, reglas) = escenario(0.35);
        let mut c = con_palanca(20, 1000.0);
        let s = "C19USDT";
        c.posiciones.insert(s.into(), -0.2);
        c.tramos = Arc::new(mantenimiento::leer(r#"[{"symbol":"C19USDT","brackets":[
            {"notionalFloor":0,"notionalCap":10,"initialLeverage":20,"maintMarginRatio":0.01,"cum":0},
            {"notionalFloor":10,"notionalCap":1000,"initialLeverage":5,"maintMarginRatio":0.05,"cum":0.4}
        ]}]"#).unwrap());
        assert_eq!(c.palanca(s, 9.0), 20.0);
        assert_eq!(c.palanca(s, 20.0), 5.0);
        assert_eq!(c.cabe(s, 0.25), 5.0);
        assert_eq!(c.cabe(s, 1.0), 10.0);
        assert_eq!(c.cabe(s, 4.0), 20.0);
        c.palancas.insert(s.into(), 3);
        assert_eq!(c.palanca(s, 20.0), 3.0);
        let calcular = |c: &Cuenta| {
            v.pesos(&mirada, v.mirado, c, &reglas, &mut Memoria::default())
                .unwrap()
                .pesos
        };
        c.mantenimiento = 50.01;
        let p = calcular(&c);
        assert!((p[s].0 * 700.0 + 20.0).abs() < 1e-9);
        assert!(p.iter().all(|(k, p)| k == s || p.0 == 0.0));
        assert!((mantenimiento::margen(&c.tramos[s], 20.0).unwrap() - 0.6).abs() < 1e-12);
    }

    #[test]
    fn el_mantenimiento_del_tramo_frena_aunque_falte_el_total() {
        let (v, mirada, reglas) = escenario(0.35);
        let mut c = con_palanca(20, 1000.0);
        // Contrato fuera de la selección de hoy. El segundo tramo pide 60 - 9,9.
        c.posiciones.insert("ANTERIOR".into(), 0.6);
        c.tramos = Arc::new(mantenimiento::leer(r#"[{"symbol":"ANTERIOR","brackets":[
            {"notionalFloor":0,"notionalCap":10,"initialLeverage":20,"maintMarginRatio":0.01,"cum":0},
            {"notionalFloor":10,"notionalCap":1000,"initialLeverage":5,"maintMarginRatio":1,"cum":9.9}
        ]}]"#).unwrap());
        let mut mirada = mirada;
        mirada.precios.insert("ANTERIOR".into(), 100.0);
        let mut memoria = Memoria::default();
        for t in [v.mirado, v.mirado + MINUTO_MS, v.mirado + HORA_MS] {
            let q = v.pesos(&mirada, t, &c, &reglas, &mut memoria).unwrap();
            assert!(q.pesos.values().all(|p| p.0 == 0.0));
            assert!(!c.frena(50.0, t) && c.frena(50.1, t));
        }
    }

    #[test]
    fn una_lectura_fallida_no_pierde_los_tramos_ni_sube_la_palanca() {
        let mut c = con_palanca(25, 20.0);
        let s = "C19USDT";
        let buenas = Arc::clone(&c.tramos);
        actualizar_tramos(&mut c.tramos, Err("HTTP 503".into()));
        assert!(Arc::ptr_eq(&c.tramos, &buenas));
        actualizar_tramos(&mut c.tramos, tramos_simulados([s.to_owned()], 0, 120.0));
        assert_eq!(c.palanca(s, 19.0), 20.0);
        actualizar_tramos(&mut c.tramos, tramos_simulados([s.to_owned()], 10, 120.0));
        assert_eq!(c.palanca(s, 21.0), 10.0);
        assert_eq!(c.palanca("C18USDT", 19.0), 20.0);
        assert_eq!(c.palanca("SINTRAMOS", 10.0), 5.0);
        // El caso que debe fallar: uno con cero, y los demás de la misma lectura se quedan sin los suyos
        let mut mezcla = tramos_simulados(["NUEVO".to_owned()], 15, 120.0).unwrap();
        mezcla.extend(tramos_simulados([s.to_owned()], 0, 120.0).unwrap());
        c.palancas.insert("NUEVO".into(), 20);
        actualizar_tramos(&mut c.tramos, Ok(mezcla));
        assert_eq!([c.palanca("NUEVO", 19.0), c.palanca(s, 21.0)], [15.0, 10.0]);
    }

    /// El caso que debe fallar: el reparto pone unos céntimos en uno, la orden no se puede mandar y ese dinero no es de nadie.
    #[test]
    fn lo_que_no_da_para_una_orden_lo_llevan_los_demas() {
        let (mut v, mirada, reglas) = escenario(1.12);
        (v.ajustes.veces, v.ajustes.pierde) = (14.0, 0.18);
        (v.ajustes.suelta, v.ajustes.entre_todos) = (Some(0.05), Some(14.0));
        v.cierra = Cierra::lee(r#"{"aversion": 5, "garantia": 0.9}"#).unwrap();
        // Con tan poco, al último que cabe le toca menos de cuatro dólares
        let mut sin_nada = Vec::new();
        for capital in (10..=40).map(|x| 0.5 * f64::from(x)) {
            let c = Cuenta {
                patrimonio: capital,
                ..con_palanca(20, 1e6)
            };
            let q = v
                .pesos(&mirada, v.mirado, &c, &reglas, &mut Memoria::default())
                .unwrap();
            let total = 14.0 * capital;
            for (s, (p, precio)) in q.pesos.iter().filter(|(_, x)| x.0 != 0.0) {
                let manda = al_lote(reglas[s].limite, p.abs() * total, *precio);
                let pide = p.abs() * total;
                assert!(manda > 0.0, "{s} con {capital}: {pide} dólares");
            }
            if q.pesos.values().all(|x| x.0 == 0.0) {
                sin_nada.push(capital);
            }
        }
        // Con cinco dólares puede que a ninguno le toque una orden entera; con diez, no
        assert!(sin_nada.iter().all(|x| *x < 10.0), "{sin_nada:?}");
    }

    #[test]
    fn sin_velas_tambien_ocupa_bruto() {
        let (v, mut mirada, reglas) = escenario(0.28);
        let mut c = con_palanca(20, 1000.0);
        c.posiciones.insert("ANTERIOR".into(), 7.4);
        c.palancas.insert("ANTERIOR".into(), 20);
        Arc::make_mut(&mut c.tramos)
            .extend(tramos_simulados(["ANTERIOR".into()], 20, 1000.0).unwrap());
        mirada.precios.insert("ANTERIOR".into(), 100.0);
        let q = v
            .pesos(&mirada, v.mirado, &c, &reglas, &mut Memoria::default())
            .unwrap();
        assert!(q.pesos.values().all(|p| p.0 == 0.0));
    }

    #[test]
    fn una_posicion_sin_precio_todavia_ocupa_margen() {
        let (mut v, mirada, reglas) = escenario(1.12);
        v.ajustes.veces = 14.0;
        v.ajustes.pierde = 0.18;
        let mut c = con_palanca(20, 1e6);
        c.posiciones.insert("ANTERIOR".into(), 3.995);
        c.margenes(
            &json!({
                "totalInitialMargin": "79.9", "totalMaintMargin": "4",
                "positions": [{"symbol": "ANTERIOR", "initialMargin": "79.9",
                    "positionInitialMargin": "79.9", "openOrderInitialMargin": "0"}]
            }),
            false,
        )
        .unwrap();
        assert!(!mirada.precios.contains_key("ANTERIOR"));
        // Quedan 0,10 de los 80. Ni a 20 veces alcanza el mínimo de 5.
        let q = v
            .pesos(&mirada, v.mirado, &c, &reglas, &mut Memoria::default())
            .unwrap();
        assert!(q.pesos.values().all(|p| p.0 == 0.0), "{:?}", q.pesos);
    }

    #[test]
    fn el_lote_no_sube_una_entrada_por_encima_del_tope_de_riesgo() {
        let (v, mirada, mut reglas) = escenario(0.28);
        let s = "C19USDT";
        let cuenta = con_palanca(20, 1000.0);
        for (paso, esperado) in [(0.10, 20.0), (0.07, 28.0), (0.30, 0.0)] {
            let f = Filtro::new(0.01, paso, 5.0);
            reglas.get_mut(s).unwrap().limite = f;
            let q = v
                .pesos(&mirada, v.mirado, &cuenta, &reglas, &mut Memoria::default())
                .unwrap();
            let toca = q.pesos[s].0 * 700.0;
            let puesto = meta(f, 0.0, toca, 100.0, true, 3.5).abs() * 100.0;
            assert!((puesto - esperado).abs() < 1e-9, "{paso} {puesto}");
        }
    }

    #[test]
    fn si_quiere_28_y_solo_caben_20_no_redondea_por_encima_del_tramo() {
        let (v, mirada, mut reglas) = escenario(0.28);
        let s = "C19USDT";
        let pide = |c: &Cuenta, reglas: &Mapa<Reglas>| {
            let q = v
                .pesos(&mirada, v.mirado, c, reglas, &mut Memoria::default())
                .unwrap();
            let dolares = q.pesos[s].0 * 700.0;
            let cantidad = meta(reglas[s].limite, 0.0, dolares, 100.0, true, 3.5);
            (dolares.abs(), cantidad.abs() * 100.0)
        };
        assert!((pide(&con_palanca(20, 1000.0), &reglas).0 - 28.0).abs() < 1e-9);
        let cuenta = con_palanca(20, 20.0);
        let (peso, enviado) = pide(&cuenta, &reglas);
        assert!((peso - 20.0).abs() < 1e-9 && enviado == 20.0);
        reglas.get_mut(s).unwrap().limite = Filtro::new(0.01, 0.07, 5.0);
        assert!((pide(&cuenta, &reglas).1 - 14.0).abs() < 1e-9);
        reglas.get_mut(s).unwrap().limite = Filtro::new(0.01, 0.01, 21.0);
        assert_eq!(pide(&cuenta, &reglas), (0.0, 0.0));
    }
    /// La fórmula, cada minuto y sin palanca.
    const SIEMPRE: Ajustes = Ajustes {
        veces: 1.0,
        sabe: None,
        semana: None,
        cada: MINUTO_MS,
        cada_semana: MINUTO_MS,
        en_uno: None,
        pierde: regla::QUITA,
        suelta: None,
        dolares: None,
        repartidor: None,
        delante: false,
        contratos: None,
        juntos: None,
        entre_todos: None,
        quita: BTreeSet::new(),
        quita_semana: BTreeSet::new(),
        resultados: None,
        aperturas: None,
        familias: None,
    };

    fn contrato(i: usize) -> Value {
        let que_es = match i {
            7 => "COMMODITY",
            8 => "FX",
            _ => "EQUITY",
        };
        json!({"symbol": format!("C{i:02}USDT"), "status": "TRADING", "contractType": "TRADIFI_PERPETUAL",
            "underlyingType": que_es, "quoteAsset": "USDT", "marginAsset": "USDT", "onboardDate": 0,
            "deliveryDate": 9_000_000_000_000_u64,
            "filters": [
                {"filterType": "PRICE_FILTER", "tickSize": "0.01", "minPrice": "0.01", "maxPrice": "1000000"},
                {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01", "maxQty": "1000"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.01", "minQty": "0.01", "maxQty": "100"},
                {"filterType": "PERCENT_PRICE", "multiplierUp":"1.10","multiplierDown":"0.90"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}]})
    }

    pub(in super::super) fn info() -> Value {
        let mut s: Vec<_> = (0..TODOS).map(contrato).collect();
        let cambia = |i: usize, k: &str, x: Value| {
            let mut v = contrato(i);
            v[k] = x;
            v
        };
        s.push(cambia(90, "contractType", "PERPETUAL".into())); // una moneda
        s.push(cambia(91, "status", "SETTLING".into()));
        let mut en_usdc = cambia(92, "quoteAsset", "USDC".into());
        en_usdc["marginAsset"] = "USDC".into();
        s.push(en_usdc);
        json!({"symbols": s})
    }

    /// Una cuenta vacía a la que le llega para todos.
    fn de_sobra() -> Cuenta {
        Cuenta {
            patrimonio: 1e5,
            ..Default::default()
        }
    }

    /// Una bolsa real de mentira: cada contrato con su precio, que se mueve a su aire.
    pub(in super::super) struct Feria {
        pub(in super::super) ahora: AtomicU64,
        /// De cuántas horas fue cada petición de velas.
        pedidas: Mutex<Vec<usize>>,
        roto: Option<usize>,
    }

    /// Lo que vale en ese instante.
    pub(in super::super) fn precio(i: usize, t: u64) -> f64 {
        let h = t as f64 / HORA_MS as f64;
        let x = 0.01 * (h * 0.9).sin() + 0.004 * ((h * (1.1 + 0.37 * i as f64)).sin());
        100.0 * (1.0 + i as f64) * x.exp()
    }

    impl Bolsa for Feria {
        async fn tramos(&self) -> Resultado<mantenimiento::Tablas> {
            tramos_simulados((0..TODOS).map(|i| format!("C{i:02}USDT")), 20, 1e9)
        }
        fn ahora(&self) -> u64 {
            self.ahora.load(Ordering::Relaxed)
        }
        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            Ok(match dato {
                Dato::CatalogoReal => info(),
                Dato::Libros => (0..TODOS)
                    .map(|i| {
                        let p = precio(i, self.ahora());
                        // El tres vale otra cosa en Testnet
                        let p = if i == 3 { p * 1.2 } else { p };
                        json!({"symbol": format!("C{i:02}USDT"), "bidPrice": p * 0.9999, "askPrice": p * 1.0001})
                    })
                    .collect(),
                Dato::Velas {
                    simbolo, desde, n, ..
                } => {
                    self.pedidas.lock().unwrap().push(n);
                    let i: usize = simbolo[1..3].parse().unwrap();
                    let desvia = if self.roto == Some(i) { 1 } else { 0 };
                    (0..n as u64)
                        .map(|k| {
                            let t = desde + k * HORA_MS;
                            json!([t + desvia, 0, 0, 0, precio(i, t + HORA_MS), 0, 0, 1e6])
                        })
                        .collect()
                }
                Dato::Precios => (0..TODOS)
                    .map(|i| json!({"symbol": format!("C{i:02}USDT"), "price": precio(i, self.ahora()).to_string()}))
                    .collect(),
                _ => return Err("no se pide".into()),
            })
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            Err("sin cuenta".into())
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Err("sin cuenta".into())
        }
        async fn reservada(&self) -> Resultado<()> {
            Err("sin cuenta".into())
        }
        async fn orden(&self, _: &Pedido) -> Resultado<Respuesta> {
            Err("sin cuenta".into())
        }
    }

    pub(in super::super) fn feria(roto: Option<usize>) -> Feria {
        Feria {
            ahora: AtomicU64::new(T + 20_000),
            pedidas: Mutex::default(),
            roto,
        }
    }

    #[test]
    fn cada_catalogo_con_sus_contratos() {
        let suyos = catalogo(&info()).unwrap();
        assert_eq!(suyos.len(), TODOS);
        assert!(suyos.keys().all(|s| s < &"C20USDT".to_string()));
        // La cartera de monedas no los ve, y al separar la cuenta cuentan también los que ya no cotizan
        assert_eq!(
            super::super::catalogo(&info()).unwrap_err(),
            "catálogo vacío"
        );
        assert_eq!(contratos(&info()).unwrap().len(), TODOS + 2);
    }

    /// El caso que debe fallar: que por ir cada uno a lo suyo uno pase de su tope, o todos juntos del total.
    #[tokio::test]
    async fn con_la_bolsa_cerrada_cada_uno_puede_llevar_lo_suyo() {
        let b = feria(None);
        let reglas = catalogo(&info()).unwrap();
        let hora = corte_cada(HORA_MS, b.ahora());
        let lo_suyo = |en_uno| Ajustes {
            veces: 7.0,
            en_uno,
            // El tope en dólares es de los días de entre semana: aquí no quita nada
            dolares: Some(10.0),
            ..SIEMPRE
        };
        let mut salen = Vec::new();
        for en_uno in [None, Some(0.56), Some(0.05)] {
            let mut memoria = Memoria::default();
            let cuenta = Cuenta {
                patrimonio: 2e3,
                ..Default::default()
            };
            let o = calcular(&b, &reglas, hora, &lo_suyo(en_uno), &cuenta, &mut memoria).await;
            let o = o.unwrap();
            assert!(
                o.gana.is_empty(),
                "con la bolsa cerrada no se espera a ganar"
            );
            for (s, (p, _)) in &o.pesos {
                if *p != 0.0 {
                    assert!(o.saltos[s] > 0.12);
                }
            }
            let mayor = (o.pesos.values()).fold(0f64, |m, p| m.max(p.0.abs()));
            let suman: f64 = o.pesos.values().map(|p| p.0.abs()).sum();
            assert!(suman <= 1.0 + 1e-9 && suman > 0.0);
            salen.push(mayor * 7.0);
        }
        // Se mueven poco menos de un uno por ciento por hora: su peor salto se lleva el 9 % con algo menos de la mitad de la cuenta
        assert!((salen[0] - 0.16).abs() < 1e-9);
        assert!((0.35..0.56).contains(&salen[1]), "{}", salen[1]);
        assert!((salen[2] - 0.05).abs() < 1e-9);
    }

    #[test]
    fn dice_cuales_acciones_no_tienen_regla_en_la_plaza_de_prueba() {
        let info = info();
        let mut reglas = catalogo(&info).unwrap();
        assert!(sin_regla_de_ejecucion(&info, &reglas).unwrap().is_empty());
        for i in [19, 7, 8, 11] {
            reglas.remove(&format!("C{i:02}USDT"));
        }
        assert_eq!(
            sin_regla_de_ejecucion(&info, &reglas).unwrap(),
            ["C11USDT", "C19USDT"]
        );
    }

    #[tokio::test]
    async fn con_la_bolsa_cerrada_pesa_y_solo_pide_lo_nuevo() {
        let b = feria(None);
        // En Testnet cotiza la mitad
        let mut reglas = catalogo(&info()).unwrap();
        reglas.retain(|s, _| s[1..3].parse::<usize>().unwrap() < 10);
        let (nada, mut memoria) = (de_sobra(), Memoria::default());
        let hora = |b: &Feria| corte_cada(HORA_MS, b.ahora());
        let o = calcular(&b, &reglas, hora(&b), &SIEMPRE, &nada, &mut memoria)
            .await
            .unwrap();
        assert_eq!(*b.pedidas.lock().unwrap(), [HORAS; TODOS]);
        // Los diez, menos el que en Testnet vale otra cosa. También los que ahora no se quieren
        assert_eq!(o.pesos.len(), 9);
        assert!(o.pesos.keys().all(|s| reglas.contains_key(s)) && !o.pesos.contains_key("C03USDT"));
        // El que se quita no se quiere, aunque se lleve
        let sin_el = Ajustes {
            quita: BTreeSet::from(["C05USDT".into()]),
            ..SIEMPRE
        };
        let hay = Cuenta {
            posiciones: Mapa::from([("C05USDT".into(), 1.0)]),
            ..de_sobra()
        };
        let sin_el = calcular(
            &b,
            &reglas,
            hora(&b),
            &sin_el,
            &hay,
            &mut Memoria::default(),
        )
        .await;
        let sin_el = sin_el.unwrap().pesos;
        assert!(o.pesos.contains_key("C05USDT") && !sin_el.contains_key("C05USDT"));
        // Lo de entre semana aquí no cuenta
        let ajustes = Ajustes {
            quita_semana: BTreeSet::from(["C05USDT".into()]),
            ..SIEMPRE
        };
        let mut otra = Memoria::default();
        let igual = calcular(&b, &reglas, hora(&b), &ajustes, &nada, &mut otra).await;
        assert_eq!(igual.unwrap().pesos, o.pesos);
        b.pedidas.lock().unwrap().clear();
        // Si ya se lleva, sigue contando
        let suyo = Cuenta {
            posiciones: Mapa::from([("C03USDT".into(), 1.0)]),
            ..de_sobra()
        };
        let mut otra = Memoria::default();
        let con_el = calcular(&b, &reglas, hora(&b), &SIEMPRE, &suyo, &mut otra).await;
        assert!(con_el.unwrap().pesos.contains_key("C03USDT"));
        assert!(o.pesos.values().any(|p| p.0 == 0.05) && o.pesos.values().any(|p| p.0 == -0.05));
        assert_eq!(o.costes.len(), 9);

        b.ahora.fetch_add(HORA_MS, Ordering::Relaxed);
        b.pedidas.lock().unwrap().clear();
        // Los precios que se han ido viendo sirven también en la hora siguiente
        let ya_vistos = |m: &Memoria| Memoria {
            vistos: m.vistos.clone(),
            ..Default::default()
        };
        let mut otra = ya_vistos(&memoria);
        let sigue = calcular(&b, &reglas, hora(&b), &SIEMPRE, &nada, &mut memoria)
            .await
            .unwrap();
        assert_eq!(*b.pedidas.lock().unwrap(), [1; TODOS]);
        assert!(memoria.vistos.len() == 2 && memoria.vistos[1].1.len() == TODOS);
        // Lo mismo que si lo pidiera todo de nuevo
        let nueva = calcular(&b, &reglas, hora(&b), &SIEMPRE, &nada, &mut otra)
            .await
            .unwrap();
        assert_eq!(sigue.pesos, nueva.pesos);

        // Un cuarto de hora después cambian sin pedir una vela más, y dan lo mismo que calculado entonces
        let mut o = sigue;
        assert!(!o.toca(b.ahora()));
        b.ahora.fetch_add(15 * MINUTO_MS, Ordering::Relaxed);
        b.pedidas.lock().unwrap().clear();
        assert!(o.toca(b.ahora()));
        let antes = o.pesos.clone();
        let mut otra = ya_vistos(&memoria);
        let precios = b.datos(Dato::Precios).await.unwrap();
        let mirada = Mirada::solo(precios.clone());
        o.al_minuto(&mirada, b.ahora(), &nada, &reglas, &mut memoria);
        assert!(o.pesos != antes && !o.toca(b.ahora()) && b.pedidas.lock().unwrap().is_empty());
        let nueva = calcular(&b, &reglas, hora(&b), &SIEMPRE, &nada, &mut otra)
            .await
            .unwrap();
        assert_eq!(o.pesos, nueva.pesos);
        // Al que ya está dentro hay que ganarle el sitio: el que no entraba por poco se queda si se lleva
        let (fuera, _) = (o.pesos.iter()).find(|(_, p)| p.0 == 0.0).unwrap();
        let hay = Cuenta {
            posiciones: Mapa::from([(fuera.clone(), -0.7)]),
            ..de_sobra()
        };
        let vivo = o.vivo.as_ref().unwrap();
        let con = |cuenta: &Cuenta, precios: &Value| {
            let mut otra = ya_vistos(&memoria);
            let mirada = Mirada::solo(precios.clone());
            let p = vivo.pesos(&mirada, b.ahora() + 1, cuenta, &reglas, &mut otra);
            p.unwrap().pesos
        };
        let lleva = |p: &Mapa<(f64, f64)>, s: &String| p.get(s).is_some_and(|p| p.0 != 0.0);
        let otros = con(&hay, &precios);
        assert!(otros[fuera].0 == -0.05 && otros.len() == 9);
        // Con cien dólares tocan 5 a cada uno, y a los de lotes de 4, 5, 7, 8, 9 y 10 no les llega: no ocupan sitio
        let poco = Cuenta {
            patrimonio: 100.0,
            ..Default::default()
        };
        let caben = [0, 1, 2, 5].map(|i| format!("C{i:02}USDT"));
        let otros = con(&poco, &precios);
        assert!(otros.len() == 9 && caben.iter().any(|s| lleva(&otros, s)));
        assert!(otros.keys().all(|s| caben.contains(s) || !lleva(&otros, s)));
        assert!(o
            .pesos
            .keys()
            .any(|s| !caben.contains(s) && lleva(&o.pesos, s)));
        // Con lo suyo en todos los que quiere comprados, pasa de la cuarta parte: ésos siguen, y no se compra ninguno más
        let compra: Vec<_> = (o.pesos.iter()).filter(|(_, p)| p.0 > 0.0).collect();
        let cargada = |veces: f64| Cuenta {
            posiciones: (compra[1..].iter())
                .map(|(s, (_, precio))| ((*s).clone(), veces * 5e3 / precio))
                .collect(),
            ..de_sobra()
        };
        for (veces, entra) in [(0.1, true), (6.0, false)] {
            let otros = con(&cargada(veces), &precios);
            assert!(compra[1..].iter().all(|(s, _)| lleva(&otros, s)));
            assert_eq!(lleva(&otros, compra[0].0), entra);
        }
        // El que está puesto y esta vez no trae precio cuenta como lo suyo, un 5 %: con el 24 % de los demás, tampoco se abre
        let (ultimo, suman) = compra[1..].split_last().unwrap();
        let mut sin_el = precios.clone();
        (sin_el.as_array_mut().unwrap()).retain(|v| v["symbol"] != **ultimo.0);
        for esta in [false, true] {
            let mut casi = de_sobra();
            for (s, (_, precio)) in suman {
                let q = 0.24 / suman.len() as f64 * 1e5 / precio;
                casi.posiciones.insert((*s).clone(), q);
            }
            if esta {
                casi.posiciones.insert(ultimo.0.clone(), 1.0);
            }
            assert_eq!(lleva(&con(&casi, &sin_el), compra[0].0), !esta);
        }
        // Uno del que esta vez no llega el precio no sale, y los demás siguen
        let mut faltan = precios.clone();
        (faltan.as_array_mut().unwrap()).retain(|v| v["symbol"] != "C05USDT");
        let otros = con(&poco, &faltan);
        assert!(otros.len() == 8 && !otros.contains_key("C05USDT"));
        // Sin precios se queda con lo que tenía, y lo vuelve a intentar
        b.ahora.fetch_add(MINUTO_MS, Ordering::Relaxed);
        o.al_minuto(
            &Mirada::solo(json!({"code": -1})),
            b.ahora(),
            &nada,
            &reglas,
            &mut memoria,
        );
        assert!(o.pesos == nueva.pesos && o.toca(b.ahora()));
        // Los de hace más de tres horas se olvidan, y los que traen la hora de después, también
        let mas = |h: u64| b.ahora() + h * HORA_MS;
        let mut otra = ya_vistos(&memoria);
        let guarda = |o: &Objetivo, t: u64, m: &mut Memoria| {
            let vivo = o.vivo.as_ref().unwrap();
            vivo.pesos(&mirada, t, &nada, &reglas, m).unwrap();
            m.vistos.len()
        };
        assert_eq!(guarda(&o, mas(1), &mut otra), 4);
        assert_eq!(guarda(&o, mas(4), &mut otra), 2);
        assert_eq!(guarda(&o, mas(4), &mut otra), 2);
        assert_eq!(guarda(&o, mas(2), &mut otra), 2);
        // Con ellos se abre cinco minutos más, y luego sólo se quita
        let minuto = o.vivo.as_ref().unwrap().mirado / MINUTO_MS;
        assert!(o.abre((minuto + 6) * MINUTO_MS - 1) && !o.abre((minuto + 6) * MINUTO_MS));
        for (mas, salen) in [(5, true), (6, false)] {
            // Una ronda que empieza con precios viejos tampoco abre nada
            let (ahora, dinero) = ((minuto + mas) * MINUTO_MS, 1e5);
            let registro = Registro {
                cuenta: "prueba".into(),
                diario: Diario::default(),
                siguiente: 7,
                pendientes: Abiertas::new(),
            };
            let mut m = Motor::nuevo(registro, ahora);
            m.contrastar_cuenta = false;
            let libro = |p: f64| Cotizacion {
                compra: p * 0.9999,
                venta: p * 1.0001,
                hora_ms: ahora,
            };
            let foto = super::super::Foto {
                ahora,
                cuenta: Some(&Cuenta {
                    patrimonio: dinero,
                    posiciones: Mapa::new(),
                    ..Default::default()
                }),
                objetivo: Some(&o),
                reglas: &reglas,
                libros: &(o.pesos.iter())
                    .map(|(s, &(_, p))| (s.clone(), libro(p)))
                    .collect(),
                referencia: Some((dia_utc(ahora), dinero)),
                confiable: true,
            };
            assert_eq!(!m.decidir(foto).unwrap().is_empty(), salen);
            assert!(m.ronda.is_some());
        }

        // En la primera hora de cierre ya se opera
        b.ahora
            .store(T - 11 * HORA_MS + 10 * MINUTO_MS, Ordering::Relaxed);
        let o = calcular(
            &b,
            &reglas,
            hora(&b),
            &SIEMPRE,
            &nada,
            &mut Memoria::default(),
        )
        .await
        .unwrap();
        assert_eq!(o.pesos.len(), 9);

        // Y en la última se sigue decidiendo cada minuto
        b.ahora
            .store(T + 36 * HORA_MS + 59 * MINUTO_MS, Ordering::Relaxed);
        let o = calcular(
            &b,
            &reglas,
            hora(&b),
            &SIEMPRE,
            &nada,
            &mut Memoria::default(),
        )
        .await
        .unwrap();
        // El que es de materias primas y el de divisas ya no están: han vuelto antes
        assert!(o.pesos.len() == 7 && o.abre(b.ahora()));

        // Abierta la bolsa no se quiere ninguno ni se pide nada
        b.ahora.store(T + 37 * HORA_MS, Ordering::Relaxed);
        b.pedidas.lock().unwrap().clear();
        let o = calcular(&b, &reglas, hora(&b), &SIEMPRE, &nada, &mut memoria)
            .await
            .unwrap();
        assert!(o.bolsa && o.pesos.is_empty());
        assert!(memoria.velas.is_empty() && memoria.vistos.is_empty());
        assert!(b.pedidas.lock().unwrap().is_empty());
    }

    /// Lo que deja de contestar entre el minuto tres y el nueve.
    #[derive(Clone, Copy, PartialEq)]
    enum Falla {
        Nada,
        Precios,
        Preguntas,
        Cuenta,
    }

    /// La misma feria con el reloj de la prueba. Apunta qué se le pide y a qué hora, y una orden se queda en el libro
    /// hasta que se quita.
    struct Puntual {
        heredadas: Option<Mutex<Vec<Value>>>,
        relojes: Mutex<Mapa<u64>>,
        feria: Feria,
        falla: Falla,
        empieza: tokio::time::Instant,
        tramos: AtomicU64,
        precios: Mutex<Vec<u64>>,
        puestas: Mutex<Vec<u64>>,
        quitadas: Mutex<Mapa<Vec<u64>>>,
        lecturas: Mutex<Vec<u64>>,
        calladas: Mutex<BTreeMap<u64, Vec<u64>>>,
    }

    impl Puntual {
        fn falla(&self, que: Falla) -> bool {
            self.falla == que && (3..9).contains(&((self.ahora() - T) / MINUTO_MS))
        }
    }

    impl Bolsa for Puntual {
        fn paradas(&self) -> Option<&Mutex<Vec<Value>>> {
            self.heredadas.as_ref()
        }
        async fn auxiliar(&self, s: &str, p: Peticion) -> Resultado<Value> {
            assert_eq!(
                (p.metodo, p.ruta),
                (Metodo::Post, "/fapi/v1/countdownCancelAll")
            );
            let q: Mapa<String> = url::form_urlencoded::parse(p.consulta.as_bytes())
                .into_owned()
                .collect();
            let ms = q["countdownTime"].parse::<u64>().unwrap();
            if ms == 0 {
                tokio::time::sleep(Duration::from_secs(20)).await;
            }
            self.relojes.lock().unwrap().insert(s.into(), ms);
            Ok(json!({"symbol":s,"countdownTime":ms}))
        }
        async fn tramos(&self) -> Resultado<mantenimiento::Tablas> {
            self.tramos.fetch_add(1, Ordering::Relaxed);
            self.feria.tramos().await
        }
        fn ahora(&self) -> u64 {
            T + 20_000 + self.empieza.elapsed().as_millis() as u64
        }
        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            self.feria.ahora.store(self.ahora(), Ordering::Relaxed);
            match dato {
                Dato::Hora => return Ok(Value::Null),
                Dato::Precios => {
                    self.precios.lock().unwrap().push(self.ahora());
                    if self.falla(Falla::Precios) {
                        return Err("HTTP 503".into());
                    }
                }
                _ => {}
            }
            self.feria.datos(dato).await
        }
        async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
            catalogo(&info())
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            self.lecturas.lock().unwrap().push(self.ahora());
            tokio::time::sleep(Duration::from_millis(100)).await;
            if self.falla(Falla::Cuenta) {
                return Err("HTTP 503".into());
            }
            Ok(Cuenta {
                palancas: (0..TODOS).map(|i| (format!("C{i:02}USDT"), 20)).collect(),
                ..de_sobra()
            })
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Ok(Abiertas::new())
        }
        async fn reservada(&self) -> Resultado<()> {
            Ok(())
        }
        async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
            let t = self.ahora();
            tokio::time::sleep(Duration::from_millis(100)).await;
            match p.metodo {
                Metodo::Post => self.puestas.lock().unwrap().push(t),
                Metodo::Delete => (self.quitadas.lock().unwrap())
                    .entry(p.simbolo.clone())
                    .or_default()
                    .push(t),
                _ if self.falla(Falla::Preguntas) => {
                    (self.calladas.lock().unwrap().entry(p.id))
                        .or_default()
                        .push(t);
                    return Err("HTTP 503".into());
                }
                _ => {}
            }
            Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: p.metodo != Metodo::Delete,
            })
        }
    }

    /// Diez minutos de cierre con el motor entero, que en los últimos `recoge` ya no entra.
    async fn diez_minutos(falla: Falla, cada: u64, recoge: u64) -> Arc<Puntual> {
        con_relojes(falla, cada, recoge, false).await
    }
    async fn con_relojes(falla: Falla, cada: u64, recoge: u64, activos: bool) -> Arc<Puntual> {
        let b = Arc::new(Puntual {
            heredadas: activos.then(Mutex::default),
            relojes: Mutex::default(),
            feria: feria(None),
            falla,
            empieza: tokio::time::Instant::now(),
            tramos: AtomicU64::new(0),
            precios: Mutex::default(),
            puestas: Mutex::default(),
            quitadas: Mutex::default(),
            lecturas: Mutex::default(),
            calladas: Mutex::default(),
        });
        static VEZ: AtomicU64 = AtomicU64::new(0);
        let (yo, vez) = (std::process::id(), VEZ.fetch_add(1, Ordering::Relaxed));
        let carpeta = std::env::temp_dir().join(format!("cerrada_puntual_{yo}_{vez}"));
        std::fs::create_dir_all(&carpeta).unwrap();
        let config = Configuracion {
            activa: true,
            estado: &carpeta.join("estado.json"),
            alto: &carpeta.join("ALTO"),
            hasta: Some(T + 10 * MINUTO_MS),
            recoge,
            referencia: Some((dia_utc(T), 1e5)),
            ..Default::default()
        };
        let registro = Registro::leer(config.estado, "prueba".into()).unwrap();
        let receta = Receta::Bolsa(Ajustes {
            cada,
            contratos: Some(TODOS),
            ..Default::default()
        });
        let fin = vigilar(Arc::clone(&b), receta, registro, config).await;
        std::fs::remove_dir_all(&carpeta).unwrap();
        fin.unwrap();
        b
    }

    #[tokio::test(start_paused = true)]
    async fn al_esperar_el_ultimo_cero_no_reabre_ni_deja_temporizadores() {
        let fin = con_relojes(Falla::Nada, MINUTO_MS, 0, true);
        let b = tokio::time::timeout(Duration::from_secs(800), fin)
            .await
            .unwrap();
        let relojes = b.relojes.lock().unwrap();
        assert!(!relojes.is_empty() && relojes.values().all(|&ms| ms == 0));
        let puestas = b.puestas.lock().unwrap();
        assert!(!puestas.is_empty() && puestas.iter().all(|&t| t < T + 10 * MINUTO_MS));
    }

    /// Todo cae a la vez desde que empieza la prueba. Lo que cruza se llena, y lo que espera en el libro, no.
    struct Cae {
        feria: Feria,
        empieza: tokio::time::Instant,
        tiene: Mutex<Mapa<f64>>,
        cruzan: Mutex<Vec<(u64, String, f64)>>,
    }

    impl Cae {
        fn vale(&self) -> f64 {
            (-0.12 * (self.ahora() - T) as f64 / HORA_MS as f64).exp()
        }
    }

    impl Bolsa for Cae {
        async fn tramos(&self) -> Resultado<mantenimiento::Tablas> {
            self.feria.tramos().await
        }
        fn ahora(&self) -> u64 {
            T + 20_000 + self.empieza.elapsed().as_millis() as u64
        }
        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            self.feria.ahora.store(self.ahora(), Ordering::Relaxed);
            if matches!(dato, Dato::Hora) {
                return Ok(Value::Null);
            }
            let mut v = self.feria.datos(dato).await?;
            for x in v.as_array_mut().into_iter().flatten() {
                for lado in ["price", "bidPrice", "askPrice"] {
                    if let Ok(p) = numero(&x[lado]) {
                        x[lado] = (p * self.vale()).into();
                    }
                }
            }
            Ok(v)
        }
        async fn contratos(&self) -> Resultado<Mapa<Reglas>> {
            catalogo(&info())
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            Ok(Cuenta {
                palancas: (0..TODOS).map(|i| (format!("C{i:02}USDT"), 20)).collect(),
                posiciones: self.tiene.lock().unwrap().clone(),
                ..de_sobra()
            })
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Ok(Abiertas::new())
        }
        async fn reservada(&self) -> Resultado<()> {
            Ok(())
        }
        async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
            let mut llenado = 0.0;
            if p.metodo == Metodo::Post && p.precio.is_none() {
                let q: Mapa<String> = url::form_urlencoded::parse(p.consulta.as_bytes())
                    .into_owned()
                    .collect();
                llenado = q["quantity"].parse().unwrap();
                let q = if q["side"] == "SELL" {
                    -llenado
                } else {
                    llenado
                };
                let ahora = (self.ahora(), p.simbolo.clone(), q);
                self.cruzan.lock().unwrap().push(ahora);
                let mut tiene = self.tiene.lock().unwrap();
                let queda = tiene.remove(&p.simbolo).unwrap_or_default() + q;
                if queda.abs() > 1e-9 {
                    tiene.insert(p.simbolo.clone(), queda);
                }
            }
            Ok(Respuesta::Parte {
                llenado,
                sigue: p.metodo != Metodo::Delete && llenado == 0.0,
            })
        }
    }

    /// El caso que debe fallar: el programa sabe lo que tiene que soltar, y la orden que sale es la de siempre, que espera.
    #[tokio::test(start_paused = true)]
    async fn si_todo_cae_el_programa_entero_suelta_cruzando() {
        for suelta in [None, Some(0.05)] {
            // Comprado de diez, dos veces la cuenta entre todos
            let suyo = |i: usize| (format!("C{i:02}USDT"), (2e4 / precio(i, T)).round());
            let b = Arc::new(Cae {
                feria: feria(None),
                empieza: tokio::time::Instant::now(),
                tiene: Mutex::new((4..14).map(suyo).collect()),
                cruzan: Mutex::default(),
            });
            let carpeta =
                std::env::temp_dir().join(format!("cerrada_cae_{}_{suelta:?}", std::process::id()));
            std::fs::create_dir_all(&carpeta).unwrap();
            let config = Configuracion {
                activa: true,
                estado: &carpeta.join("estado.json"),
                alto: &carpeta.join("ALTO"),
                hasta: Some(T + 10 * MINUTO_MS),
                referencia: Some((dia_utc(T), 1e5)),
                ..Default::default()
            };
            let registro = Registro::leer(config.estado, "prueba".into()).unwrap();
            let receta = Receta::Bolsa(Ajustes {
                veces: 7.0,
                en_uno: Some(0.56),
                suelta,
                cada: MINUTO_MS / 4,
                contratos: Some(TODOS),
                ..Default::default()
            });
            let fin = vigilar(Arc::clone(&b), receta, registro, config).await;
            std::fs::remove_dir_all(&carpeta).unwrap();
            fin.unwrap();
            let cruzan = b.cruzan.lock().unwrap();
            let pronto = cruzan.iter().filter(|(t, ..)| *t < T + 9 * MINUTO_MS);
            let pronto: Vec<_> = pronto.collect();
            if suelta.is_none() {
                assert!(pronto.is_empty(), "{pronto:?}");
                continue;
            }
            assert!(pronto.iter().all(|(_, _, q)| *q < 0.0), "{pronto:?}");
            let sale: f64 = (pronto.iter())
                .map(|(_, s, q)| -q * precio(s[1..3].parse().unwrap(), T) / 1e5)
                .sum();
            // Cayendo un 12 % por hora, en cinco minutos ya se sabe que todo se mueve un 3,5: caben siete décimas de cuenta
            assert!((1.0..1.6).contains(&sale), "{sale} {pronto:?}");
        }
    }

    /// Cuántas veces en cada minuto entero.
    fn por_minuto(v: &[u64]) -> Vec<usize> {
        let en = |m: u64| (v.iter().filter(|t| **t / MINUTO_MS == m)).count();
        (1..10).map(|m| en(T / MINUTO_MS + m)).collect()
    }

    /// Los precios se piden al empezar el minuto y lo que cambia sale en ese mismo segundo.
    #[tokio::test(start_paused = true)]
    async fn cada_minuto_o_cada_cuarto_se_decide_nada_mas_empezar() {
        for (cada, veces) in [(MINUTO_MS, 8), (MINUTO_MS / 4, 32)] {
            let b = diez_minutos(Falla::Nada, cada, 0).await;
            assert_eq!(b.tramos.load(Ordering::Relaxed), 1);
            let tardan = |v: &Mutex<Vec<u64>>| {
                (v.lock().unwrap().iter())
                    .filter(|t| **t >= T + 2 * MINUTO_MS)
                    .map(|t| t % cada)
                    .collect::<Vec<_>>()
            };
            let (precios, puestas) = (tardan(&b.precios), tardan(&b.puestas));
            assert!(
                (veces..veces + 2).contains(&precios.len()) && precios.iter().all(|t| *t < 300),
                "{precios:?}"
            );
            assert!(
                puestas.len() > veces && puestas.iter().all(|t| *t < 1_000),
                "{puestas:?}"
            );
            // Decidir más veces no es leer la cuenta sin parar
            let lecturas = por_minuto(&b.lecturas.lock().unwrap());
            assert!(lecturas.iter().all(|n| *n <= 40), "{lecturas:?}");
        }
    }

    /// El caso que debe fallar: se empieza a recoger, y lo que ya se estaba comprando se sigue comprando.
    #[tokio::test(start_paused = true)]
    async fn mientras_se_recoge_no_se_abre_nada() {
        for cada in [MINUTO_MS, MINUTO_MS / 4] {
            let b = diez_minutos(Falla::Nada, cada, 5).await;
            let puestas = b.puestas.lock().unwrap();
            let ultima = puestas.iter().max().unwrap();
            assert!(
                (T + 4 * MINUTO_MS..T + 5 * MINUTO_MS).contains(ultima),
                "{puestas:?}"
            );
        }
    }

    /// El caso que debe fallar: Binance deja de contestar, y el motor da vueltas sin parar, le quita el turno al de las
    /// monedas, o pone y quita la misma orden cada segundo.
    #[tokio::test(start_paused = true)]
    async fn cuando_algo_no_contesta_no_se_gasta_el_cupo() {
        let fallas = [Falla::Nada, Falla::Precios, Falla::Preguntas, Falla::Cuenta];
        let ritmos = [MINUTO_MS, MINUTO_MS / 4];
        for (falla, cada) in fallas.into_iter().flat_map(|f| ritmos.map(|r| (f, r))) {
            let b = diez_minutos(falla, cada, 0).await;
            let lecturas = por_minuto(&b.lecturas.lock().unwrap());
            let quien = falla as u8;
            assert!(
                lecturas.iter().all(|n| (19..=40).contains(n)),
                "{quien}: {lecturas:?}"
            );
            for (s, t) in b.quitadas.lock().unwrap().iter() {
                let una = |t: &[u64]| t[0] / cada != t[1] / cada;
                assert!(t.windows(2).all(una), "{quien}: {s} {t:?}");
            }
            let puestas = por_minuto(&b.puestas.lock().unwrap());
            let calladas = b.calladas.lock().unwrap();
            let bien = match falla {
                Falla::Nada => puestas.iter().all(|n| *n > 0),
                // A los cinco minutos sin precios ya no se abre nada. Cuando vuelven, sí
                Falla::Precios => puestas[7] == 0 && puestas[8] > 0,
                // Sin saber lo que hay no se decide nada, y no se piden precios para tirarlos
                Falla::Cuenta => {
                    let precios = por_minuto(&b.precios.lock().unwrap());
                    precios[3..8] == [0; 5] && precios[8] > 0 && puestas[8] > 0
                }
                // Desde la cuarta vez que no le contestan, cada orden pregunta como mucho cada cinco segundos
                Falla::Preguntas => (calladas.values())
                    .all(|v| (v.windows(2).skip(3)).all(|t| t[1] - t[0] >= 5_000)),
            };
            // Cada cuarto de minuto ninguna orden dura lo bastante para que se pregunte por ella
            assert_eq!(
                calladas.values().any(|v| v.len() > 20),
                falla == Falla::Preguntas && cada == MINUTO_MS
            );
            assert!(bien, "{quien}: {puestas:?} {calladas:?}");
        }
    }

    /// Con 8 dólares por contrato. El caso que debe fallar: uno que no se puede llevar, o quedarse por debajo de los 5 que
    /// pide Binance.
    #[test]
    fn el_lote_mas_cercano_con_poco_dinero() {
        let f = catalogo(&info()).unwrap()["C00USDT"].limite;
        for (precio, son) in [
            (100.0, 0.08),
            (300.0, 0.03),
            (340.0, 0.02),
            (490.0, 0.02),
            (505.0, 0.0),
            (510.0, 0.01),
            (740.0, 0.01),
            (1_000.0, 0.01),
            (1_001.0, 0.0),
        ] {
            let q = al_lote(f, 8.0, precio);
            assert_eq!(q, son, "{precio}");
            assert!(q == 0.0 || (5.0..=10.0).contains(&(q * precio)));
        }
        assert_eq!((al_lote(f, 0.0, 100.0), al_lote(f, 8.0, 0.0)), (0.0, 0.0));
        assert_eq!(
            (al_lote(f, 8.0, f64::NAN), al_lote(f, f64::NAN, 1.0)),
            (0.0, 0.0)
        );
        // El que pide nueve lotes como poco, y el que pide once
        for (minimo, son) in [(0.09, 0.09), (0.11, 0.0)] {
            assert_eq!(
                al_lote(
                    Filtro {
                        min_qty: minimo,
                        ..f
                    },
                    8.0,
                    100.0
                ),
                son
            );
        }
    }

    /// Le tocan 8 dólares y hay algo. El caso que debe fallar: que por un poco que se mueva el precio entre o salga un
    /// lote, que el que ha subido mucho se quede con el doble de lo suyo, o que el que sobra no se cierre.
    #[test]
    fn un_lote_no_entra_y_sale() {
        for (lote, hay, toca, precio, abre, queda) in [
            (0.02, 0.0, 8.0, 100.0, true, 0.08),
            (0.02, 0.08, 8.0, 100.0, true, 0.08),
            // Tres quedarían más cerca, pero es un lote
            (0.02, 0.08, 8.0, 118.0, true, 0.08),
            (0.02, 0.08, 8.0, 62.0, true, 0.12),
            // Se ha pasado de la mitad más
            (0.02, 0.08, 8.0, 160.0, true, 0.06),
            // Ahora no se podría abrir, pero ya está dentro
            (0.05, 0.05, 8.0, 210.0, true, 0.05),
            (0.05, 0.10, 8.0, 210.0, true, 0.05),
            (0.05, 0.0, 8.0, 210.0, true, 0.0),
            // Al otro lado, y el que ya no se quiere
            (0.02, -0.08, 8.0, 100.0, true, 0.08),
            (0.02, 0.02, 0.0, 100.0, true, 0.0),
            // Sin abrir: ni más, ni al otro lado
            (0.02, 0.04, 8.0, 100.0, false, 0.04),
            (0.02, 0.04, -8.0, 100.0, false, 0.0),
        ] {
            let f = Filtro::new(0.01, lote, 5.0);
            for lado in [1.0, -1.0] {
                let q = meta(f, lado * hay, lado * toca, precio, abre, 1.75);
                assert_eq!(q, lado * queda, "{lote} {hay} {toca} {precio}");
            }
        }
    }

    /// El mayor susto visto, una mitad más grande y en contra, no se lleva la décima parte de la cuenta.
    #[test]
    fn el_tope_aguanta_un_susto() {
        for veces in [1.0, 2.0, 3.2, 5.0, 8.0] {
            assert!(tope(veces) <= 0.05 && tope(veces) * veces * 0.363 * 1.5 < 0.1);
        }
        assert_eq!((tope(2.0), tope(8.0)), (0.05, 0.02));
    }

    /// El caso que debe fallar: el domingo vuelve el mercado del petróleo, salta de verdad, y se vende como si fuera ruido.
    #[tokio::test]
    async fn lo_que_vuelve_antes_que_la_bolsa_se_suelta_antes() {
        let reglas = catalogo(&info()).unwrap();
        // Domingo 20 de diciembre, a las 21, a las 22 y a las 23
        for (horas, faltan) in [(33, 0..0), (34, 8..9), (35, 7..9)] {
            let b = feria(None);
            b.ahora.store(T + horas * HORA_MS, Ordering::Relaxed);
            let ultima = corte_cada(HORA_MS, b.ahora());
            let o = calcular(
                &b,
                &reglas,
                ultima,
                &SIEMPRE,
                &de_sobra(),
                &mut Memoria::default(),
            )
            .await
            .unwrap();
            for i in (0..TODOS).filter(|i| *i != 3) {
                let sale = o.pesos.contains_key(&format!("C{i:02}USDT"));
                assert_eq!(sale, !faltan.contains(&i), "{horas} {i}");
            }
        }
    }

    /// El caso que debe fallar: que lo aprendido mande al empezar la hora y el resto de los minutos siga la fórmula.
    #[tokio::test]
    async fn lo_aprendido_manda_a_la_hora_y_en_cada_minuto() {
        let b = feria(None);
        let (reglas, nada) = (catalogo(&info()).unwrap(), de_sobra());
        let ultima = corte_cada(HORA_MS, b.ahora());
        for (sabe, abre) in [(Some(nada_vuelve()), false), (None, true)] {
            let mut memoria = Memoria::default();
            let ajustes = Ajustes {
                sabe,
                ..Default::default()
            };
            let mut o = calcular(&b, &reglas, ultima, &ajustes, &nada, &mut memoria)
                .await
                .unwrap();
            let abren = |o: &Objetivo| o.pesos.values().any(|p| p.0 != 0.0);
            assert!(!o.pesos.is_empty() && abren(&o) == abre);
            let precios = b.datos(Dato::Precios).await.unwrap();
            let luego = b.ahora() + MINUTO_MS;
            let mirada = Mirada::solo(precios);
            o.al_minuto(&mirada, luego, &nada, &reglas, &mut memoria);
            assert!(!o.pesos.is_empty() && abren(&o) == abre);
        }
    }

    #[tokio::test]
    async fn uno_roto_se_queda_fuera() {
        let b = feria(Some(4));
        let reglas = catalogo(&info()).unwrap();
        let (nada, mut memoria) = (de_sobra(), Memoria::default());
        let ultima = corte_cada(HORA_MS, b.ahora());
        let o = calcular(&b, &reglas, ultima, &SIEMPRE, &nada, &mut memoria)
            .await
            .unwrap();
        assert!(!o.pesos.contains_key("C04USDT") && o.pesos.len() == TODOS - 2);
    }
}
