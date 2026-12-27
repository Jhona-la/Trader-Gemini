//! DEMO-A (pedido del coordinador «Demo en Testnet sin ambiguedad»; especificacion
//! `codex_app_demo_especificacion_pruebas.md` §A.2 y revision N1 de NVIDIA, cambios 1-3 y 6):
//! CONTRATO DE ARRANQUE.
//!
//! El binario `god_engine` valida UNA vez, antes de construir cualquier cliente, socket, OMS,
//! puente de cuenta, feed o pre-flight hedge, una instantanea de sus argumentos, su entorno y los
//! marcadores del perfil. El nucleo de este modulo es puro: recibe la instantanea y devuelve un
//! [`ContextoSellado`] o un [`Rechazo`]. El adaptador del proceso ([`validar_proceso`]) solo lee
//! `std::env` y el disco (dos marcadores) y no abre ningun transporte.
//!
//! Rechazo = una linea `ENTORNO_RECHAZADO campo=<nombre> motivo=<enum>` en stderr y codigo 2.
//! La linea lleva solo el NOMBRE del campo y el motivo: nunca un valor (ni de llave ni de flag).
//!
//! Perfiles (`--execution-profile <valor>`, obligatorio y una sola vez):
//!
//! | perfil          | `USE_TESTNET` | modo      | ejecutor          | llaves                   |
//! | --------------- | ------------- | --------- | ----------------- | ------------------------ |
//! | `demo-testnet`  | `true`        | Demo      | Testnet, no papel | al menos una pareja Testnet |
//! | `mainnet-live`  | `false`       | Produccion| Mainnet, no papel | una pareja de produccion |
//! | `paper-testnet` | `true`        | Demo      | papel local       | ninguna (contexto vacio) |
//! | `paper-mainnet` | `false`       | Demo      | papel local       | ninguna (contexto vacio) |
//!
//! El contexto queda SELLADO en un `OnceLock` del proceso ([`sellar`] / [`sellado`]): relevo,
//! reconexion del feed, poller de OI y demonio de simbolos lo consumen en lugar de releer el
//! entorno mutable.
//!
//! ENTORNO v2 (D128): el `.env` ya NO se exporta entero al proceso. Se lee con
//! `dotenvy::dotenv_iter()` a un mapa en memoria y cada perfil sella su LISTA BLANCA
//! ([`lista_blanca`]): solo esos nombres se toman del archivo; el resto se IGNORA con una
//! linea `INFO IGNORADA_POR_PERFIL nombre=<X>` (nunca el valor). Lo que el operador puso
//! EXPLICITAMENTE en el entorno del proceso sigue mandando: una contradiccion ahi es
//! RECHAZO fail-closed, igual que hoy. [`evaluar`] resume TODAS las comprobaciones en una
//! tabla sin valores y la usa tanto `--verificar-entorno <perfil>` como el arranque.

use std::fmt;
use std::sync::OnceLock;

/// Codigo de salida del rechazo del entorno.
pub const CODIGO_RECHAZO: i32 = 2;

/// Prefijo de la unica linea que el rechazo escribe en stderr.
pub const PREFIJO_RECHAZO: &str = "ENTORNO_RECHAZADO";

/// Estado de la tabla para un nombre que el perfil NO admite (el `.env` se ignora;
/// el registro de arranque escribe `INFO IGNORADA_POR_PERFIL nombre=<X>` a partir
/// de este mismo literal: codigo, filtro y pruebas usan `ESTADO_IGNORADA`).
pub const ESTADO_IGNORADA: &str = "IGNORADA";

/// Argumento del perfil.
pub const ARG_PERFIL: &str = "--execution-profile";
/// Alias heredado de modo: solo vale (y es obligatorio, una vez) en `mainnet-live`.
pub const ARG_FORZAR_VIVO: &str = "--force-live";

/// Host publico canonico del feed de Testnet USD-M (el mismo que usaba la base).
pub const HOST_FEED_TESTNET: &str = execution_engine::user_data_stream::HOST_FEED_TESTNET_USDM;
/// Host publico canonico del feed de Mainnet USD-M en este contrato.
pub const HOST_FEED_MAINNET: &str = execution_engine::user_data_stream::HOST_FEED_MAINNET_USDM;
/// WS privado (user data stream) de Testnet y de Mainnet: las bases que usa
/// `execution_engine::user_data_stream` (recibo; el stream las deriva del mismo venue).
pub const WS_PRIVADO_TESTNET: &str = execution_engine::user_data_stream::WS_PRIVADO_TESTNET;
pub const WS_PRIVADO_MAINNET: &str = execution_engine::user_data_stream::WS_PRIVADO_MAINNET;

/// Parejas de nombres de llaves por familia (llave, secreto). El orden de
/// `PAREJAS_TESTNET` es el orden de preferencia del ejecutor real
/// (`crates/data-pipeline/src/api_client.rs`, `resolve_credentials_from_lookup`:
/// `BINANCE_TESTNET_*` primero y `BINANCE_DEMO_*` como alternativa); `TESTNET_*`
/// queda al final por compatibilidad con el contrato base.
pub const PAREJAS_TESTNET: [(&str, &str); 3] = [
    ("BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_SECRET_KEY"),
    ("BINANCE_DEMO_API_KEY", "BINANCE_DEMO_SECRET_KEY"),
    ("TESTNET_API_KEY", "TESTNET_SECRET_KEY"),
];
pub const PAREJAS_PRODUCCION: [(&str, &str); 2] = [
    ("MAINNET_API_KEY", "MAINNET_SECRET_KEY"),
    ("BINANCE_API_KEY", "BINANCE_SECRET_KEY"),
];

/// Flags heredados que cambian la raiz de datos o el venue de las rutas auxiliares
/// (`quantum_arena::paths::is_demo_env`).
pub const FLAGS_AUXILIARES: [&str; 2] = ["SHADOW_MODE", "BINANCE_USE_DEMO"];

/// IPs inyectadas a mano al lector del feed (`god_engine`, Happy Eyeballs): con perfil sellado
/// no se admiten. Si viene del `.env` se IGNORA; si viene del proceso es CONFLICTO.
pub const VARIABLE_IPS_FEED: &str = "BINANCE_WS_IPS";

/// Regla de la lista blanca de un perfil: nombre, obligatoriedad y secreto.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReglaBlanca {
    pub nombre: &'static str,
    pub obligatoria: bool,
    pub secreta: bool,
}

const fn rb(nombre: &'static str) -> ReglaBlanca {
    ReglaBlanca {
        nombre,
        obligatoria: false,
        secreta: false,
    }
}
const fn rb_sec(nombre: &'static str) -> ReglaBlanca {
    ReglaBlanca {
        nombre,
        obligatoria: false,
        secreta: true,
    }
}
const fn rb_obl(nombre: &'static str) -> ReglaBlanca {
    ReglaBlanca {
        nombre,
        obligatoria: true,
        secreta: false,
    }
}

/// Comprobadas por el contrato en TODO perfil (obligatorias salvo indicacion).
const BLANCAS_COMUNES: &[ReglaBlanca] = &[
    rb_obl("USE_TESTNET"),
    rb("BEST_WS_ENDPOINT"),
    rb("SHADOW_MODE"),
    rb("BINANCE_USE_DEMO"),
    // Passthrough operativo del motor (nombres de `lecturas_entorno` y `template.env`).
    rb("INITIAL_CAPITAL"),
    rb("TRADING_SYMBOL"),
    rb("TELEGRAM_CHAT_ID"),
    rb_sec("TELEGRAM_BOT_TOKEN"),
    rb("TELEMETRY_PORT"),
    rb("TG_DATA_ROOT"),
    rb("TGM_DATA_DIR"),
    rb("TGM_CONFIG_DIR"),
    rb("TG_CONFIG_ROOT"),
    rb("TG_LOG_FILE"),
    rb("TG_LOG_TS"),
    rb("TG_LOG_MAX_MB"),
    rb("TG_LOG_KEEP"),
    rb("TG_GENOME_ENV"),
    rb("GOD_NO_HOT_RELOAD"),
    rb("ENABLE_ONLINE_DARWIN_MUTATION"),
    rb("ENABLE_LEGACY_DARWIN_DAEMON"),
    rb("TG_NN_TRAINER"),
    rb("TG_IGNICION_SIN_DARWIN"),
    rb("TG_RAW_ARCHIVE"),
    rb("TG_WF_CAPITAL"),
    rb("TG_LIVE_GENOME_EVOLUTION_ARMED"),
    rb("TG_LIVE_GENOME_EVOLUTION_DISARM"),
    rb("TG_GENOME_PROMOTE_ARMED"),
    rb("TG_GENOME_PROMOTE_OPERATOR"),
    rb("TG_RECIBO_MAX_EDAD_SECS"),
    rb("BINANCE_WS_TIMEOUT_SECS"),
    rb("TG_SA_ITERATIONS"),
    rb("TG_SA_INITIAL_TEMP"),
    rb("TG_SA_COOLING_RATE"),
    rb("TG_TRACE_NATIVO"),
    // Ledger M1 y cache-columnas (lecturas del arbol de `god_engine`).
    rb("TG_M1_LEDGER_JSONL"),
    rb("TG_M1_DATASET"),
    rb("TG_M1_DATA_REAL"),
    rb("TG_M1_PERIOD_START_NS"),
    rb("TG_M1_PERIOD_END_NS"),
    rb("TG_M1_WALLET_CAPITAL"),
    rb("TG_CACHE_COLUMNAS_REGISTRO_BORRADOS"),
];

/// Llaves de la familia Testnet, en el orden de preferencia de `api_client`
/// (demo-testnet exige AL MENOS UNA pareja completa entre ellas; paper-testnet
/// no las usa). Las 6 son secretas y opcionales una a una en la lista blanca.
const BLANCAS_TESTNET: &[(&str, &str)] = &[
    ("BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_SECRET_KEY"),
    ("BINANCE_DEMO_API_KEY", "BINANCE_DEMO_SECRET_KEY"),
    ("TESTNET_API_KEY", "TESTNET_SECRET_KEY"),
];
/// Llaves de la familia produccion (mainnet-live las exige; paper-mainnet no las usa).
const BLANCAS_PRODUCCION: &[(&str, &str)] = &[
    ("MAINNET_API_KEY", "MAINNET_SECRET_KEY"),
    ("BINANCE_API_KEY", "BINANCE_SECRET_KEY"),
];

/// LISTA BLANCA del perfil: nombres que el `.env` puede aportar. Los perfiles de papel no
/// usan credenciales en absoluto, asi que las llaves NO estan en su lista blanca (una linea
/// de llave en el `.env` de un papel se IGNORA, no se exporta).
pub fn lista_blanca(perfil: Perfil) -> Vec<ReglaBlanca> {
    let mut v = BLANCAS_COMUNES.to_vec();
    if perfil.papel() {
        v.push(rb("TG_SALDO_PAPEL"));
        return v;
    }
    let testnet = perfil.testnet();
    let familias: &[(&'static str, &'static str)] = if testnet {
        BLANCAS_TESTNET
    } else {
        BLANCAS_PRODUCCION
    };
    for (k, s) in familias {
        for nombre in [*k, *s] {
            // demo-testnet: "al menos una pareja completa" la decide `leer_llaves`;
            // cada nombre es opcional por si solo (nunca FALTA individual).
            let regla = if testnet {
                rb_sec(nombre)
            } else {
                ReglaBlanca {
                    nombre,
                    obligatoria: true,
                    secreta: true,
                }
            };
            v.push(regla);
        }
    }
    v
}

/// Nombres vigilados fuera de la lista blanca: en `.env` se IGNORAN; en el proceso, si
/// contradicen al perfil, son CONFLICTO. Las dos familias completas se vigilan siempre (en
/// papel ninguna esta blanqueada, asi que salen como IGNORADA si aparecen).
pub fn nombres_vigilados(perfil: Perfil) -> Vec<(&'static str, bool)> {
    let mut v: Vec<(&'static str, bool)> = vec![(VARIABLE_IPS_FEED, false)];
    let ajenas: &[(&'static str, &'static str)] = if perfil.testnet() {
        BLANCAS_PRODUCCION
    } else {
        BLANCAS_TESTNET
    };
    for (k, s) in ajenas {
        v.push((*k, true));
        v.push((*s, true));
    }
    if perfil.papel() {
        let propias: &[(&'static str, &'static str)] = if perfil.testnet() {
            BLANCAS_TESTNET
        } else {
            BLANCAS_PRODUCCION
        };
        for (k, s) in propias {
            v.push((*k, true));
            v.push((*s, true));
        }
    }
    v
}

/// `.env` leido a mapa SIN exportar al proceso (`dotenv_iter`, misma busqueda que `dotenv`).
pub fn mapa_dotenv() -> std::collections::HashMap<String, String> {
    let mut mapa = std::collections::HashMap::new();
    if let Ok(iter) = dotenvy::dotenv_iter() {
        for par in iter.flatten() {
            // Primera aparicion gana (como `dotenv`, que no pisa el ya presente).
            mapa.entry(par.0).or_insert(par.1);
        }
    }
    mapa
}

/// Secreto de arranque: `Debug`/`Display` nunca imprimen el valor. El workspace NO tiene
/// `zeroize` en Cargo.lock (verificado con `git grep -c zeroize`), asi que no se borra al
/// soltarse; se declara la limitacion en vez de anadir una dependencia.
#[derive(Clone, PartialEq, Eq)]
pub struct Secreto(String);

impl Secreto {
    pub fn nuevo(valor: String) -> Self {
        Self(valor)
    }
    pub fn exponer(&self) -> &str {
        &self.0
    }
    fn redaccion(&self) -> String {
        format!("<oculto, {} car.>", self.0.chars().count())
    }
}

impl fmt::Debug for Secreto {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.redaccion())
    }
}

impl fmt::Display for Secreto {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.redaccion())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Perfil {
    DemoTestnet,
    MainnetLive,
    PaperTestnet,
    PaperMainnet,
}

impl Perfil {
    pub const TODOS: [Perfil; 4] = [
        Perfil::DemoTestnet,
        Perfil::MainnetLive,
        Perfil::PaperTestnet,
        Perfil::PaperMainnet,
    ];

    pub fn nombre(self) -> &'static str {
        match self {
            Perfil::DemoTestnet => "demo-testnet",
            Perfil::MainnetLive => "mainnet-live",
            Perfil::PaperTestnet => "paper-testnet",
            Perfil::PaperMainnet => "paper-mainnet",
        }
    }

    pub fn desde_nombre(valor: &str) -> Option<Perfil> {
        Perfil::TODOS.into_iter().find(|p| p.nombre() == valor)
    }

    /// Venue del perfil: Testnet USD-M o Mainnet USD-M.
    pub fn testnet(self) -> bool {
        matches!(self, Perfil::DemoTestnet | Perfil::PaperTestnet)
    }

    /// Papel local: sin transporte privado de trading.
    pub fn papel(self) -> bool {
        matches!(self, Perfil::PaperTestnet | Perfil::PaperMainnet)
    }

    /// Modo Demo del orquestador (todo salvo `mainnet-live`).
    pub fn modo_demo(self) -> bool {
        !matches!(self, Perfil::MainnetLive)
    }

    /// Valor literal que debe tener `USE_TESTNET`.
    pub fn use_testnet_literal(self) -> &'static str {
        if self.testnet() {
            "true"
        } else {
            "false"
        }
    }

    pub fn host_feed(self) -> &'static str {
        if self.testnet() {
            HOST_FEED_TESTNET
        } else {
            HOST_FEED_MAINNET
        }
    }
}

/// Motivo del rechazo (enum cerrado de la linea `ENTORNO_RECHAZADO`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Motivo {
    /// El campo obligatorio no esta.
    Ausente,
    /// El argumento aparece mas de una vez.
    Duplicado,
    /// El argumento esta sin valor.
    Incompleto,
    /// Valor no reconocido (perfil o argumento).
    Desconocido,
    /// Valor ilegible: booleano que no se entiende (D138; la forma en `Rechazo.forma`) o feed que no es un host.
    Invalido,
    /// Valor valido que contradice el perfil.
    Conflicto,
    /// Valor presente pero vacio.
    Vacio,
    /// Pareja de llaves con una sola mitad.
    ParejaIncompleta,
    /// Llave de una pareja y secreto de la otra.
    ParejaCruzada,
    /// Dos parejas completas de la misma familia.
    AmbasParejas,
    /// Llave de la otra familia en el proceso (produccion en Demo o Testnet en produccion).
    FamiliaAjena,
    /// Host del feed distinto del canonico del perfil.
    HostNoCanonico,
}

impl Motivo {
    pub fn nombre(self) -> &'static str {
        match self {
            Motivo::Ausente => "AUSENTE",
            Motivo::Duplicado => "DUPLICADO",
            Motivo::Incompleto => "INCOMPLETO",
            Motivo::Desconocido => "DESCONOCIDO",
            Motivo::Invalido => "INVALIDO",
            Motivo::Conflicto => "CONFLICTO",
            Motivo::Vacio => "VACIO",
            Motivo::ParejaIncompleta => "PAREJA_INCOMPLETA",
            Motivo::ParejaCruzada => "PAREJA_CRUZADA",
            Motivo::AmbasParejas => "AMBAS_PAREJAS",
            Motivo::FamiliaAjena => "FAMILIA_AJENA",
            Motivo::HostNoCanonico => "HOST_NO_CANONICO",
        }
    }
}

/// Forma del valor que no se pudo leer como booleano (decision D138): solo la
/// categoria, para el estado `INVALIDA:<forma>` de la tabla. Nunca lleva el valor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormaInvalida {
    Vacio,
    ComillasSinCerrar,
    TextoNoBooleano,
    NumeroNoBooleano,
}

/// Rechazo del entorno: nombre del campo (nunca su valor) y motivo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rechazo {
    pub campo: &'static str,
    pub motivo: Motivo,
    /// Perfil reconocido (no sensible), si se llego a reconocer.
    pub perfil: Option<Perfil>,
    /// Forma del valor invalido de un flag booleano (nunca el valor).
    pub forma: Option<FormaInvalida>,
}

impl Rechazo {
    fn de(campo: &'static str, motivo: Motivo, perfil: Option<Perfil>) -> Self {
        Self {
            campo,
            motivo,
            perfil,
            forma: None,
        }
    }

    fn con_forma(mut self, forma: FormaInvalida) -> Self {
        self.forma = Some(forma);
        self
    }

    /// La unica linea del rechazo en stderr.
    pub fn linea(&self) -> String {
        match self.perfil {
            Some(p) => format!(
                "{PREFIJO_RECHAZO} campo={} motivo={} perfil={}",
                self.campo,
                self.motivo.nombre(),
                p.nombre()
            ),
            None => format!(
                "{PREFIJO_RECHAZO} campo={} motivo={}",
                self.campo,
                self.motivo.nombre()
            ),
        }
    }
}

/// Marcadores del disco que la base consultaba (ruta canonica y CWD).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Marcadores {
    /// `config_dir/MAINNET_ARMED` en la ruta canonica (`paths::data_join`).
    pub armado_canonico: bool,
    /// `config_dir/MAINNET_ARMED` relativo al CWD.
    pub armado_cwd: bool,
    /// `STOP_TRADING.LOCK` (CWD o carpeta del ejecutable).
    pub parada: bool,
}

/// Familia de llaves elegida (nombre de la pareja, nunca el valor).
#[derive(Clone, PartialEq, Eq)]
pub struct Credenciales {
    pub nombre_llave: &'static str,
    pub nombre_secreto: &'static str,
    llave: Secreto,
    secreto: Secreto,
}

impl Credenciales {
    pub fn llave(&self) -> &str {
        self.llave.exponer()
    }
    pub fn secreto(&self) -> &str {
        self.secreto.exponer()
    }
}

impl fmt::Debug for Credenciales {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Credenciales")
            .field("nombre_llave", &self.nombre_llave)
            .field("nombre_secreto", &self.nombre_secreto)
            .field("llave", &"<redactada>")
            .field("secreto", &"<redactado>")
            .finish()
    }
}

/// Contexto sellado del arranque: lo unico que el resto del proceso consulta sobre perfil,
/// venue, papel, llaves y feed.
#[derive(Clone, PartialEq, Eq)]
pub struct ContextoSellado {
    perfil: Perfil,
    credenciales: Option<Credenciales>,
    host_feed: &'static str,
}

impl fmt::Debug for ContextoSellado {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContextoSellado")
            .field("perfil", &self.perfil)
            .field("credenciales", &self.credenciales)
            .field("host_feed", &self.host_feed)
            .finish()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CuentaPapel {
    pub saldo: f64,
    pub tarifas: (f64, f64),
}

impl ContextoSellado {
    pub fn cuenta_papel(
        &self,
        leer: impl FnOnce(&str) -> Option<String>,
    ) -> Result<Option<CuentaPapel>, &'static str> {
        if !self.papel() {
            return Ok(None);
        }
        let saldo = leer("TG_SALDO_PAPEL")
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s > 0.0 && *s <= 1_000_000.0)
            .ok_or("TG_SALDO_PAPEL es obligatorio y debe cumplir 0 < USD <= 1000000")?;
        let vip0 = god_engine_core::reality_physics::RealityPhysics::default();
        Ok(Some(CuentaPapel {
            saldo,
            tarifas: (vip0.maker_fee(), vip0.taker_fee()),
        }))
    }

    pub fn perfil(&self) -> Perfil {
        self.perfil
    }
    pub fn testnet(&self) -> bool {
        self.perfil.testnet()
    }
    pub fn papel(&self) -> bool {
        self.perfil.papel()
    }
    pub fn modo_demo(&self) -> bool {
        self.perfil.modo_demo()
    }
    pub fn es_demo_testnet(&self) -> bool {
        self.perfil == Perfil::DemoTestnet
    }
    /// Credenciales de la familia del perfil (`None` en papel).
    pub fn credenciales(&self) -> Option<&Credenciales> {
        self.credenciales.as_ref()
    }
    /// Llave publica (vacia en papel).
    pub fn llave(&self) -> &str {
        self.credenciales.as_ref().map_or("", |c| c.llave())
    }
    /// Secreto (vacio en papel).
    pub fn secreto(&self) -> &str {
        self.credenciales.as_ref().map_or("", |c| c.secreto())
    }
    /// Host canonico del feed publico del perfil.
    pub fn host_feed(&self) -> &'static str {
        self.host_feed
    }
    /// Base del REST privado (la misma que deriva `BinanceClient::get_base_url`).
    pub fn base_rest(&self) -> &'static str {
        if self.testnet() {
            execution_engine::client::BINANCE_TESTNET_URL
        } else {
            execution_engine::client::BINANCE_BASE_URL
        }
    }
    /// Base del WS privado (user data stream).
    pub fn base_ws_privado(&self) -> &'static str {
        if self.testnet() {
            WS_PRIVADO_TESTNET
        } else {
            WS_PRIVADO_MAINNET
        }
    }

    /// A9: una URL del feed (inicial o de reconexion) solo se acepta si es `wss://` al host
    /// canonico del perfil, sin usuario, sin puerto explicito y sin fragmento.
    pub fn url_de_feed_admitida(&self, url: &str) -> bool {
        match url::Url::parse(url) {
            Ok(u) => {
                u.scheme() == "wss"
                    && u.host_str() == Some(self.host_feed)
                    && u.port().is_none()
                    && u.username().is_empty()
                    && u.password().is_none()
                    && u.fragment().is_none()
            }
            Err(_) => false,
        }
    }

    /// Recibo del arranque: perfil + venue privado + modo/papel + identidad (sin valores) + feed.
    /// La generacion OMS y la cuenta los agrega el host al publicarlo.
    pub fn recibo(&self) -> String {
        let familia = self
            .credenciales
            .as_ref()
            .map_or("ninguna", |c| c.nombre_llave);
        format!(
            "ARRANQUE_SELLADO perfil={} venue={} modo={} papel={} rest_privado={} ws_privado={} feed=wss://{} familia_llaves={}",
            self.perfil.nombre(),
            if self.testnet() { "TESTNET_USDM" } else { "MAINNET_USDM" },
            if self.modo_demo() { "DEMO" } else { "PRODUCCION" },
            self.papel(),
            if self.papel() { "ninguno" } else { self.base_rest() },
            if self.papel() { "ninguno" } else { self.base_ws_privado() },
            self.host_feed,
            familia
        )
    }
}

/// Origen efectivo de un nombre: el proceso manda; el `.env` solo aporta lo blanqueado.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origen {
    Proceso,
    Archivo,
    Ausente,
}

impl Origen {
    pub fn nombre(self) -> &'static str {
        match self {
            Origen::Proceso => "proceso",
            Origen::Archivo => ".env",
            Origen::Ausente => "ausente",
        }
    }
}

/// Instantanea de entrada del nucleo: argumentos (sin el ejecutable), el entorno del PROCESO
/// (intencion del operador), el mapa del `.env` leido SIN exportar y los marcadores.
pub struct Instantanea<'a> {
    pub args: &'a [String],
    pub proceso: &'a dyn Fn(&str) -> Option<String>,
    pub archivo: &'a dyn Fn(&str) -> Option<String>,
    /// Nombres presentes en el `.env` (para la tabla; los valores no hacen falta).
    pub nombres_archivo: &'a dyn Fn() -> Vec<String>,
    pub marcadores: Marcadores,
}

/// Un nombre esta en la lista blanca del perfil.
pub fn en_blanca(perfil: Perfil, nombre: &str) -> bool {
    lista_blanca(perfil).iter().any(|r| r.nombre == nombre)
}

/// Valor efectivo de un nombre: primero el proceso; si no esta y el nombre es de la lista
/// blanca, el `.env`. Fuera de la lista blanca el archivo es invisible para el contrato.
fn valor_efectivo(inst: &Instantanea<'_>, perfil: Perfil, nombre: &str) -> Option<String> {
    if let Some(v) = (inst.proceso)(nombre) {
        return Some(v);
    }
    if en_blanca(perfil, nombre) {
        (inst.archivo)(nombre)
    } else {
        None
    }
}

/// Origen efectivo para la tabla: el proceso gana; si no, el `.env` (solo si blanqueado).
pub fn origen_efectivo(inst: &Instantanea<'_>, perfil: Perfil, nombre: &str) -> Origen {
    if (inst.proceso)(nombre).is_some() {
        Origen::Proceso
    } else if en_blanca(perfil, nombre) && (inst.archivo)(nombre).is_some() {
        Origen::Archivo
    } else {
        Origen::Ausente
    }
}

fn leer_perfil(args: &[String]) -> Result<Perfil, Rechazo> {
    let mut valores: Vec<Option<&str>> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == ARG_PERFIL {
            let v = args
                .get(i + 1)
                .map(String::as_str)
                .filter(|v| !v.starts_with("--"));
            valores.push(v);
            i += if v.is_some() { 2 } else { 1 };
            continue;
        }
        if let Some(v) = a.strip_prefix(ARG_PERFIL).and_then(|r| r.strip_prefix('=')) {
            valores.push(Some(v));
        }
        i += 1;
    }
    match valores.as_slice() {
        [] => Err(Rechazo::de("execution-profile", Motivo::Ausente, None)),
        [_, _, ..] => Err(Rechazo::de("execution-profile", Motivo::Duplicado, None)),
        [None] | [Some("")] => Err(Rechazo::de("execution-profile", Motivo::Incompleto, None)),
        [Some(v)] => Perfil::desde_nombre(v)
            .ok_or_else(|| Rechazo::de("execution-profile", Motivo::Desconocido, None)),
    }
}

/// Todo argumento que no sea el perfil (con su valor) o `--force-live` es desconocido: ningun
/// alias puede contradecir el perfil.
fn argumentos_conocidos(args: &[String], perfil: Perfil) -> Result<(), Rechazo> {
    let mut i = 0;
    let mut forzar = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == ARG_PERFIL {
            i += 2;
            continue;
        }
        if a.starts_with(&format!("{ARG_PERFIL}=")) {
            i += 1;
            continue;
        }
        if a == ARG_FORZAR_VIVO {
            forzar += 1;
            i += 1;
            continue;
        }
        return Err(Rechazo::de("argumento", Motivo::Desconocido, Some(perfil)));
    }
    match (perfil, forzar) {
        (Perfil::MainnetLive, 0) => Err(Rechazo::de("force-live", Motivo::Ausente, Some(perfil))),
        (Perfil::MainnetLive, 1) => Ok(()),
        (Perfil::MainnetLive, _) => Err(Rechazo::de("force-live", Motivo::Duplicado, Some(perfil))),
        (_, 0) => Ok(()),
        (_, _) => Err(Rechazo::de("force-live", Motivo::Conflicto, Some(perfil))),
    }
}

fn leer_use_testnet(perfil: Perfil, inst: &Instantanea<'_>) -> Result<(), Rechazo> {
    match valor_efectivo(inst, perfil, "USE_TESTNET") {
        None => Err(Rechazo::de("USE_TESTNET", Motivo::Ausente, Some(perfil))),
        Some(v) => match booleano_tolerante(&v) {
            Err(forma) => {
                Err(Rechazo::de("USE_TESTNET", Motivo::Invalido, Some(perfil)).con_forma(forma))
            }
            Ok(b) if b != perfil.testnet() => {
                Err(Rechazo::de("USE_TESTNET", Motivo::Conflicto, Some(perfil)))
            }
            Ok(_) => Ok(()),
        },
    }
}

fn leer_marcadores(perfil: Perfil, m: Marcadores) -> Result<(), Rechazo> {
    match perfil {
        Perfil::MainnetLive => {
            if m.parada {
                return Err(Rechazo::de(
                    "STOP_TRADING.LOCK",
                    Motivo::Conflicto,
                    Some(perfil),
                ));
            }
            if !m.armado_canonico {
                // Armado solo en el CWD: desacuerdo con la ruta canonica.
                let motivo = if m.armado_cwd {
                    Motivo::Conflicto
                } else {
                    Motivo::Ausente
                };
                return Err(Rechazo::de("MAINNET_ARMED", motivo, Some(perfil)));
            }
            Ok(())
        }
        _ => {
            if m.armado_canonico || m.armado_cwd {
                return Err(Rechazo::de(
                    "MAINNET_ARMED",
                    Motivo::Conflicto,
                    Some(perfil),
                ));
            }
            if perfil == Perfil::DemoTestnet && m.parada {
                return Err(Rechazo::de(
                    "STOP_TRADING.LOCK",
                    Motivo::Conflicto,
                    Some(perfil),
                ));
            }
            Ok(())
        }
    }
}

/// Lectura tolerante de un flag booleano NO secreto (decision D138): recorta
/// espacios, quita comillas envolventes iguales (`"..."` o `'...'`), corta el
/// comentario en linea (` #` o tabulador seguido de `#`) solo fuera de comillas
/// y compara sin mayusculas: true/1/yes/si/on y false/0/no/off. Lo que no se
/// entiende devuelve la FORMA del fallo, nunca el valor.
pub fn booleano_tolerante(valor: &str) -> Result<bool, FormaInvalida> {
    let t = valor.trim();
    if t.is_empty() {
        return Err(FormaInvalida::Vacio);
    }
    let mut cuerpo = t;
    let comilla = t.as_bytes()[0];
    if comilla == b'"' || comilla == b'\'' {
        if t.len() >= 2 && t.as_bytes()[t.len() - 1] == comilla {
            cuerpo = t[1..t.len() - 1].trim();
        } else {
            return Err(FormaInvalida::ComillasSinCerrar);
        }
    } else if let Some(corte) = t.find(" #").or_else(|| t.find("\t#")) {
        cuerpo = t[..corte].trim_end();
    }
    if cuerpo.is_empty() {
        return Err(FormaInvalida::Vacio);
    }
    if cuerpo.eq_ignore_ascii_case("true")
        || cuerpo == "1"
        || cuerpo.eq_ignore_ascii_case("yes")
        || cuerpo.eq_ignore_ascii_case("si")
        || cuerpo.eq_ignore_ascii_case("on")
    {
        return Ok(true);
    }
    if cuerpo == "0"
        || cuerpo.eq_ignore_ascii_case("false")
        || cuerpo.eq_ignore_ascii_case("no")
        || cuerpo.eq_ignore_ascii_case("off")
    {
        return Ok(false);
    }
    Err(if cuerpo.parse::<f64>().is_ok() {
        FormaInvalida::NumeroNoBooleano
    } else {
        FormaInvalida::TextoNoBooleano
    })
}

/// Los flags booleanos se publican con el unico literal que entienden TODOS los lectores
/// del motor (`paths::is_demo_env`, `omni_multiplexer`: solo "true"/"false"); lo demas, tal cual.
fn literal_de_flag(nombre: &str, valor: &str) -> String {
    if nombre != "USE_TESTNET" && !FLAGS_AUXILIARES.contains(&nombre) {
        return valor.to_string();
    }
    match booleano_tolerante(valor) {
        Ok(true) => "true".to_string(),
        Ok(false) => "false".to_string(),
        Err(_) => valor.to_string(),
    }
}

fn leer_flags_auxiliares(perfil: Perfil, inst: &Instantanea<'_>) -> Result<(), Rechazo> {
    // IPs inyectadas al lector del feed: saltarian el host del perfil. Solo cuenta el
    // entorno del PROCESO (intencion del operador); una linea del `.env` se IGNORA.
    if (inst.proceso)(VARIABLE_IPS_FEED).is_some() {
        return Err(Rechazo::de(
            VARIABLE_IPS_FEED,
            Motivo::Conflicto,
            Some(perfil),
        ));
    }
    for nombre in FLAGS_AUXILIARES {
        if let Some(v) = valor_efectivo(inst, perfil, nombre) {
            match booleano_tolerante(&v) {
                Err(forma) => {
                    return Err(Rechazo::de(nombre, Motivo::Invalido, Some(perfil)).con_forma(forma))
                }
                // En un perfil Mainnet, `true` haria que las rutas auxiliares (`is_demo_env`)
                // eligieran Testnet o la raiz demo.
                Ok(true) if !perfil.testnet() => {
                    return Err(Rechazo::de(nombre, Motivo::Conflicto, Some(perfil)))
                }
                Ok(_) => {}
            }
        }
    }
    Ok(())
}

/// Modo de la regla de llaves: `UnaSola` exige exactamente una pareja completa
/// (mainnet-live); `AlMenosUna` admite una o mas y prefiere la primera en el orden
/// de `parejas` (demo-testnet, el orden de `api_client::resolve_credentials_from_lookup`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModoParejas {
    UnaSola,
    AlMenosUna,
}

/// Pares de llaves de la familia del perfil; ninguna variable de `ajenas` en el PROCESO.
/// La familia ajena solo rechaza si esta en el PROCESO (intencion del operador); una
/// linea del `.env` con llaves de la otra familia se IGNORA por lista blanca.
fn leer_llaves(
    perfil: Perfil,
    inst: &Instantanea<'_>,
    parejas: &[(&'static str, &'static str)],
    ajenas: &[(&'static str, &'static str)],
    modo: ModoParejas,
) -> Result<Credenciales, Rechazo> {
    for (k, s) in ajenas {
        for nombre in [*k, *s] {
            if (inst.proceso)(nombre).is_some() {
                return Err(Rechazo::de(nombre, Motivo::FamiliaAjena, Some(perfil)));
            }
        }
    }
    let leidas: Vec<(Option<String>, Option<String>)> = parejas
        .iter()
        .map(|(k, s)| {
            (
                valor_efectivo(inst, perfil, k),
                valor_efectivo(inst, perfil, s),
            )
        })
        .collect();
    // Mitades: (indice de pareja, true si la mitad presente es la llave, nombre del
    // faltante). Una pareja a medias es CONFLICTO con el nombre que falta (convencion
    // del contrato: el campo nombra la mitad ausente).
    let mut mitades: Vec<(usize, bool, &'static str)> = Vec::new();
    let mut completas: Vec<usize> = Vec::new();
    for (i, (k, s)) in leidas.iter().enumerate() {
        match (k, s) {
            (None, None) => {}
            (Some(_), None) => mitades.push((i, true, parejas[i].1)),
            (None, Some(_)) => mitades.push((i, false, parejas[i].0)),
            (Some(k), Some(s)) => {
                if k.trim().is_empty() {
                    return Err(Rechazo::de(parejas[i].0, Motivo::Vacio, Some(perfil)));
                }
                if s.trim().is_empty() {
                    return Err(Rechazo::de(parejas[i].1, Motivo::Vacio, Some(perfil)));
                }
                completas.push(i);
            }
        }
    }
    // Cruzada: llave de una pareja y secreto de otra, sin ninguna pareja entera.
    if completas.is_empty() {
        let llave = mitades.iter().find(|(_, es_llave, _)| *es_llave);
        let secreto = mitades.iter().find(|(_, es_llave, _)| !*es_llave);
        if let (Some(&(i_llave, _, _)), Some(_)) = (llave, secreto) {
            // `UnaSola` conserva el campo historico (la primera pareja); `AlMenosUna`
            // nombra la llave presente de la pareja cruzada.
            let campo = if modo == ModoParejas::UnaSola {
                parejas[0].0
            } else {
                parejas[i_llave].0
            };
            return Err(Rechazo::de(campo, Motivo::ParejaCruzada, Some(perfil)));
        }
    }
    if let Some(&(_, _, faltante)) = mitades.first() {
        return Err(Rechazo::de(
            faltante,
            Motivo::ParejaIncompleta,
            Some(perfil),
        ));
    }
    let elegida = match completas.as_slice() {
        [] => return Err(Rechazo::de(parejas[0].0, Motivo::Ausente, Some(perfil))),
        [i] => *i,
        [primera, ..] if modo == ModoParejas::AlMenosUna => *primera,
        _ => {
            return Err(Rechazo::de(
                parejas[0].0,
                Motivo::AmbasParejas,
                Some(perfil),
            ))
        }
    };
    let (k, s) = &leidas[elegida];
    Ok(Credenciales {
        nombre_llave: parejas[elegida].0,
        nombre_secreto: parejas[elegida].1,
        llave: Secreto::nuevo(k.clone().unwrap_or_default()),
        secreto: Secreto::nuevo(s.clone().unwrap_or_default()),
    })
}

fn leer_feed(perfil: Perfil, inst: &Instantanea<'_>) -> Result<&'static str, Rechazo> {
    let canonico = perfil.host_feed();
    match valor_efectivo(inst, perfil, "BEST_WS_ENDPOINT") {
        None => Ok(canonico),
        Some(v) if v.is_empty() => {
            Err(Rechazo::de("BEST_WS_ENDPOINT", Motivo::Vacio, Some(perfil)))
        }
        Some(v) if v == canonico => Ok(canonico),
        Some(v) => {
            // Esquema, puerto, usuario, ruta, consulta, fragmento o espacios: no es un host.
            let sintaxis_de_host = !v.contains([':', '/', '?', '#', '@', ' ', '\\'])
                && url::Url::parse(&format!("wss://{v}/"))
                    .map(|u| u.host_str() == Some(v.as_str()))
                    .unwrap_or(false);
            let motivo = if sintaxis_de_host {
                Motivo::HostNoCanonico
            } else {
                Motivo::Invalido
            };
            Err(Rechazo::de("BEST_WS_ENDPOINT", motivo, Some(perfil)))
        }
    }
}

/// NUCLEO PURO: valida la instantanea completa. Orden: perfil, argumentos, `USE_TESTNET`,
/// marcadores, flags auxiliares, llaves, feed. El primer fallo decide.
pub fn validar(inst: &Instantanea<'_>) -> Result<ContextoSellado, Rechazo> {
    evaluar(inst).resultado
}

/// Una fila de la tabla de verificacion: nombre, origen, estado y si es secreta. NUNCA lleva
/// el valor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilaVerificacion {
    pub nombre: String,
    pub origen: Origen,
    /// `OK`, `FALTA`, `IGNORADA`, `CONFLICTO` o `INVALIDA[:forma]`.
    pub estado: &'static str,
    pub secreta: bool,
}

/// Resultado completo de evaluar una instantanea: la tabla entera (todos los problemas, no
/// solo el primero), los nombres del `.env` ignorados por lista blanca, el mapa del archivo
/// (solo memoria; nunca se imprime) y el resultado sellable.
pub struct Evaluacion {
    pub filas: Vec<FilaVerificacion>,
    /// Nombres presentes SOLO en el `.env` y fuera de la lista blanca del perfil.
    pub ignoradas: Vec<String>,
    /// Mapa `.env` en memoria para exportar despues lo blanqueado (nunca se imprime).
    pub mapa: std::collections::HashMap<String, String>,
    pub resultado: Result<ContextoSellado, Rechazo>,
    pub saldo_papel: Option<String>,
}

impl Evaluacion {
    /// Valores del `.env` que hay que publicar al proceso tras sellar: solo nombres de la
    /// lista blanca del perfil (el llamador filtra los que el proceso ya trae).
    pub fn exportaciones(&self) -> Vec<(String, String)> {
        let Ok(ctx) = &self.resultado else {
            return Vec::new();
        };
        lista_blanca(ctx.perfil())
            .into_iter()
            .filter_map(|r| {
                self.mapa
                    .get(r.nombre)
                    .map(|v| (r.nombre.to_string(), literal_de_flag(r.nombre, v)))
            })
            .collect()
    }

    /// Tabla de texto sin valores, una linea por comprobacion.
    pub fn tabla(&self) -> String {
        let mut s = String::from("nombre | origen | estado | secreta\n");
        for f in &self.filas {
            s.push_str(&format!(
                "{} | {} | {} | {}\n",
                f.nombre,
                f.origen.nombre(),
                f.estado,
                if f.secreta { "si" } else { "no" }
            ));
        }
        s
    }
}

/// Evalua TODAS las comprobaciones (no solo el primer fallo): misma validacion que [`validar`]
/// mas la tabla completa y las ignoradas del `.env`. `mapa` lo rellena el adaptador del
/// proceso; en uso puro queda vacio (y `exportaciones` devuelve nada).
pub fn evaluar(inst: &Instantanea<'_>) -> Evaluacion {
    let mut rechazos: Vec<Rechazo> = Vec::new();
    let (perfil, err_perfil) = match leer_perfil(inst.args) {
        Ok(p) => (Some(p), None),
        Err(r) => {
            let err = r.clone();
            rechazos.push(r);
            (None, Some(err))
        }
    };
    if let Some(p) = perfil {
        if let Err(r) = argumentos_conocidos(inst.args, p) {
            rechazos.push(r);
        }
        if let Err(r) = leer_use_testnet(p, inst) {
            rechazos.push(r);
        }
    }
    // Marcadores: con perfil desconocido se evalua como DemoTestnet solo para la tabla.
    let p_marcadores = perfil.unwrap_or(Perfil::DemoTestnet);
    if let Err(r) = leer_marcadores(p_marcadores, inst.marcadores) {
        rechazos.push(r);
    }
    if let Some(p) = perfil {
        if let Err(r) = leer_flags_auxiliares(p, inst) {
            rechazos.push(r);
        }
        match p {
            Perfil::DemoTestnet => {
                if let Err(r) = leer_llaves(
                    p,
                    inst,
                    &PAREJAS_TESTNET,
                    &PAREJAS_PRODUCCION,
                    ModoParejas::AlMenosUna,
                ) {
                    rechazos.push(r);
                }
            }
            Perfil::MainnetLive => {
                if let Err(r) = leer_llaves(
                    p,
                    inst,
                    &PAREJAS_PRODUCCION,
                    &PAREJAS_TESTNET,
                    ModoParejas::UnaSola,
                ) {
                    rechazos.push(r);
                }
            }
            // Papel: contexto privado vacio; las llaves presentes no se leen ni se exigen.
            Perfil::PaperTestnet | Perfil::PaperMainnet => {}
        }
        if let Err(r) = leer_feed(p, inst) {
            rechazos.push(r);
        }
    }
    // El resultado reproduce `validar`: el primer rechazo por orden de etapas decide.
    let resultado = match perfil {
        Some(p) if rechazos.is_empty() => {
            let credenciales = match p {
                Perfil::DemoTestnet => leer_llaves(
                    p,
                    inst,
                    &PAREJAS_TESTNET,
                    &PAREJAS_PRODUCCION,
                    ModoParejas::AlMenosUna,
                )
                .ok(),
                Perfil::MainnetLive => leer_llaves(
                    p,
                    inst,
                    &PAREJAS_PRODUCCION,
                    &PAREJAS_TESTNET,
                    ModoParejas::UnaSola,
                )
                .ok(),
                Perfil::PaperTestnet | Perfil::PaperMainnet => None,
            };
            Ok(ContextoSellado {
                perfil: p,
                credenciales,
                host_feed: leer_feed(p, inst).unwrap_or_else(|_| p.host_feed()),
            })
        }
        // El resultado es el primer rechazo; `rechazos` conserva TODOS para la tabla
        // (un `remove(0)` aqui perderia el primer conflicto de `construir_filas`).
        Some(_) => Err(rechazos[0].clone()),
        None => Err(err_perfil
            .unwrap_or_else(|| Rechazo::de("execution-profile", Motivo::Desconocido, None))),
    };
    let filas = construir_filas(inst, perfil, &rechazos);
    let ignoradas = filas
        .iter()
        .filter(|f| f.estado == ESTADO_IGNORADA)
        .map(|f| f.nombre.clone())
        .collect();
    Evaluacion {
        filas,
        ignoradas,
        mapa: Default::default(),
        saldo_papel: perfil
            .filter(|p| p.papel())
            .and_then(|p| valor_efectivo(inst, p, "TG_SALDO_PAPEL")),
        resultado,
    }
}

/// Filas de la tabla: lista blanca del perfil + vigilados + TODO nombre del `.env`.
fn construir_filas(
    inst: &Instantanea<'_>,
    perfil: Option<Perfil>,
    rechazos: &[Rechazo],
) -> Vec<FilaVerificacion> {
    let mut nombres: Vec<(String, bool)> = Vec::new(); // (nombre, secreta)
    let mut vistos = std::collections::HashSet::new();
    if let Some(p) = perfil {
        for r in lista_blanca(p) {
            if vistos.insert(r.nombre.to_string()) {
                nombres.push((r.nombre.to_string(), r.secreta));
            }
        }
        for (n, s) in nombres_vigilados(p) {
            if vistos.insert(n.to_string()) {
                nombres.push((n.to_string(), s));
            }
        }
    }
    for n in (inst.nombres_archivo)() {
        if vistos.insert(n.clone()) {
            // Secreta por nombre (sin distinguir mayusculas): llaves, tokens y
            // passwords nunca se muestran con valor.
            let mayusculas = n.to_uppercase();
            let secreta = mayusculas.contains("KEY")
                || mayusculas.contains("SECRET")
                || mayusculas.contains("TOKEN")
                || mayusculas.contains("PASSWORD");
            nombres.push((n, secreta));
        }
    }
    nombres.sort_by(|a, b| a.0.cmp(&b.0));
    nombres
        .into_iter()
        .map(|(nombre, secreta)| {
            // Origen crudo: el proceso gana; si no, el `.env` (aunque no este blanqueado,
            // la fila debe mostrar de donde salio el nombre).
            let origen_crudo = if (inst.proceso)(&nombre).is_some() {
                Origen::Proceso
            } else if (inst.archivo)(&nombre).is_some() {
                Origen::Archivo
            } else {
                Origen::Ausente
            };
            let rechazo = rechazos.iter().find(|r| r.campo == nombre.as_str());
            let blanqueado = perfil.is_some_and(|p| en_blanca(p, &nombre));
            let estado = if let Some(r) = rechazo {
                match r.motivo {
                    Motivo::Ausente => "FALTA",
                    // Lo que no se entiende no es un choque de valores: INVALIDA:<forma>.
                    // Las variables secretas llevan INVALIDA a secas, sin forma.
                    Motivo::Invalido => estado_invalida(if secreta { None } else { r.forma }),
                    _ => "CONFLICTO",
                }
            } else if !blanqueado && origen_crudo != Origen::Ausente {
                // Fuera de la lista blanca: el `.env` se ignora; el proceso ya fue
                // rechazado arriba si contradecia (los vigilados sin rechazo sobran).
                ESTADO_IGNORADA
            } else {
                estado_blanco(perfil, &nombre, origen_crudo)
            };
            FilaVerificacion {
                nombre,
                origen: origen_crudo,
                estado,
                secreta,
            }
        })
        .collect()
}

/// Estado `INVALIDA:<forma>` para un valor booleano ilegible; `INVALIDA` a secas
/// cuando no hay forma (por ejemplo variables secretas).
fn estado_invalida(forma: Option<FormaInvalida>) -> &'static str {
    match forma {
        Some(FormaInvalida::Vacio) => "INVALIDA:vacio",
        Some(FormaInvalida::ComillasSinCerrar) => "INVALIDA:comillas_sin_cerrar",
        Some(FormaInvalida::TextoNoBooleano) => "INVALIDA:texto_no_booleano",
        Some(FormaInvalida::NumeroNoBooleano) => "INVALIDA:numero_no_booleano",
        None => "INVALIDA",
    }
}

/// Estado de un nombre que SI esta en la lista blanca (o es vigilado del proceso sin
/// rechazo): FALTA si es obligatoria y no esta; OK en cualquier otro caso presente.
fn estado_blanco(perfil: Option<Perfil>, nombre: &str, origen: Origen) -> &'static str {
    let Some(p) = perfil else { return "OK" };
    if !en_blanca(p, nombre) {
        return if origen == Origen::Proceso {
            "OK"
        } else {
            ESTADO_IGNORADA
        };
    }
    if origen == Origen::Ausente {
        let obligatoria = lista_blanca(p)
            .iter()
            .any(|r| r.nombre == nombre && r.obligatoria);
        return if obligatoria { "FALTA" } else { "OK" };
    }
    "OK"
}

static SELLADO: OnceLock<ContextoSellado> = OnceLock::new();

/// Sella el contexto del proceso. Una segunda llamada no lo cambia y devuelve `false`.
pub fn sellar(ctx: ContextoSellado) -> bool {
    SELLADO.set(ctx).is_ok()
}

/// El contexto sellado del proceso (`None` fuera de `god_engine`).
pub fn sellado() -> Option<&'static ContextoSellado> {
    SELLADO.get()
}

/// Venue de las rutas auxiliares: el sellado si existe; si no (otros binarios), la regla
/// heredada `quantum_arena::paths::is_demo_env`.
pub fn venue_testnet_auxiliar() -> bool {
    match sellado() {
        Some(ctx) => ctx.testnet(),
        None => quantum_arena::paths::is_demo_env(),
    }
}

/// Marcadores leidos del disco por el adaptador del proceso (las dos rutas de la base).
pub fn marcadores_del_proceso() -> Marcadores {
    let canonica = quantum_arena::paths::data_join("../../config_dir/MAINNET_ARMED")
        .replace("data/../../", "");
    let parada_exe = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join("STOP_TRADING.LOCK").exists()))
        .unwrap_or(false);
    Marcadores {
        armado_canonico: std::path::Path::new(&canonica).exists(),
        armado_cwd: std::path::Path::new("config_dir/MAINNET_ARMED").exists(),
        parada: std::path::Path::new("STOP_TRADING.LOCK").exists() || parada_exe,
    }
}

/// ADAPTADOR DEL PROCESO: argumentos (sin el ejecutable), `std::env` y marcadores del disco.
/// No abre ningun transporte.
pub fn validar_proceso() -> Result<ContextoSellado, Rechazo> {
    evaluar_proceso().resultado
}

/// Evalua los argumentos dados con el `.env` en memoria (sin exportar) y el entorno del
/// proceso. Devuelve la evaluacion completa con el mapa del archivo para `exportaciones`.
fn evaluar_args(args: &[String]) -> Evaluacion {
    let mapa = mapa_dotenv();
    let proceso = |k: &str| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned());
    let archivo = |k: &str| mapa.get(k).cloned();
    let nombres: Vec<String> = mapa.keys().cloned().collect();
    let nombres_archivo = || nombres.clone();
    let inst = Instantanea {
        args,
        proceso: &proceso,
        archivo: &archivo,
        nombres_archivo: &nombres_archivo,
        marcadores: marcadores_del_proceso(),
    };
    let mut ev = evaluar(&inst);
    ev.mapa = mapa;
    ev
}

/// Evaluacion completa del arranque real (argumentos de `std::env::args`).
pub fn evaluar_proceso() -> Evaluacion {
    let args: Vec<String> = std::env::args().skip(1).collect();
    evaluar_args(&args)
}

/// Argumento de la verificacion previa sin efectos.
pub const ARG_VERIFICAR: &str = "--verificar-entorno";

/// `--verificar-entorno <perfil>` (o `--verificar-entorno=<perfil>`): sin red, sin estado,
/// sin ordenes. Imprime la tabla completa (sin valores) y devuelve el codigo de salida
/// (`0` si arrancaria, `CODIGO_RECHAZO` si no). `None` si el argumento no esta.
pub fn verificacion_previa(args: &[String]) -> Option<i32> {
    let pos = args.iter().position(|a| {
        a == ARG_VERIFICAR
            || a.strip_prefix(ARG_VERIFICAR)
                .is_some_and(|r| r.starts_with('='))
    })?;
    let perfil_str = if let Some((_, v)) = args[pos].split_once('=') {
        v.to_string()
    } else {
        args.get(pos + 1)?.clone()
    };
    // Argumentos sinteticos del perfil pedido; `mainnet-live` exige `--force-live` igual que
    // el arranque real, asi que la verificacion lo incluye (es argumento, no entorno).
    let mut args2 = vec![ARG_PERFIL.to_string(), perfil_str.clone()];
    if perfil_str == "mainnet-live" {
        args2.push(ARG_FORZAR_VIVO.to_string());
    }
    let ev = evaluar_args(&args2);
    println!("{}", ev.tabla());
    Some(match ev.resultado {
        Ok(_) => 0,
        Err(_) => CODIGO_RECHAZO,
    })
}

#[cfg(test)]
mod tests_entorno_v2 {
    use super::*;
    use std::collections::HashMap;

    fn instantanea<'a>(
        args: &'a [String],
        proceso: &'a dyn Fn(&str) -> Option<String>,
        archivo: &'a dyn Fn(&str) -> Option<String>,
        nombres: &'a dyn Fn() -> Vec<String>,
    ) -> Instantanea<'a> {
        Instantanea {
            args,
            proceso,
            archivo,
            nombres_archivo: nombres,
            marcadores: Marcadores::default(),
        }
    }

    fn mapa(pares: &[(&str, &str)]) -> HashMap<String, String> {
        pares
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn papel_toma_el_saldo_del_archivo_salvo_que_lo_fije_el_proceso() {
        let args = ["--execution-profile".into(), "paper-mainnet".into()];
        let m = mapa(&[("USE_TESTNET", "false"), ("TG_SALDO_PAPEL", "1000")]);
        for (valor, esperado) in [(None, 1000.0), (Some("750"), 750.0)] {
            let proceso = |k: &str| {
                if k == "TG_SALDO_PAPEL" {
                    valor.map(str::to_owned)
                } else {
                    None
                }
            };
            let archivo = |k: &str| m.get(k).cloned();
            let ev = evaluar(&instantanea(&args, &proceso, &archivo, &Vec::new));
            let ctx = ev.resultado.unwrap();
            let cuenta = ctx.cuenta_papel(|_| ev.saldo_papel).unwrap().unwrap();
            assert_eq!(cuenta.saldo, esperado);
        }
        assert!(!en_blanca(Perfil::MainnetLive, "TG_SALDO_PAPEL"));
    }

    fn args_demo() -> Vec<String> {
        vec!["--execution-profile".into(), "demo-testnet".into()]
    }

    /// (a) `.env` con BINANCE_WS_IPS + llaves mainnet + llaves demo: valida, las 3+ se
    /// ignoran y no se exportan.
    #[test]
    fn env_con_lixo_perfil_demo_valida_e_ignora() {
        let args = args_demo();
        let m = mapa(&[
            ("USE_TESTNET", "true"),
            ("TESTNET_API_KEY", "k1"),
            ("TESTNET_SECRET_KEY", "s1"),
            ("BINANCE_WS_IPS", "1.2.3.4"),
            ("BINANCE_API_KEY", "mk"),
            ("BINANCE_SECRET_KEY", "ms"),
        ]);
        let nombres: Vec<String> = m.keys().cloned().collect();
        let proceso = |_: &str| None;
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let mut ev = evaluar(&inst);
        ev.mapa = m.clone();
        assert!(ev.resultado.is_ok(), "{:?}", ev.resultado);
        for n in ["BINANCE_WS_IPS", "BINANCE_API_KEY", "BINANCE_SECRET_KEY"] {
            assert!(
                ev.ignoradas.iter().any(|x| x == n),
                "falta {n} en ignoradas"
            );
        }
        let exp = ev.exportaciones();
        assert!(exp.iter().any(|(k, _)| k == "TESTNET_API_KEY"));
        assert!(!exp
            .iter()
            .any(|(k, _)| k == "BINANCE_API_KEY" || k == "BINANCE_WS_IPS"));
    }

    /// (b) BINANCE_WS_IPS en el PROCESO: rechazo fail-closed.
    #[test]
    fn ws_ips_en_proceso_rechaza() {
        let args = args_demo();
        let m = mapa(&[
            ("USE_TESTNET", "true"),
            ("TESTNET_API_KEY", "k"),
            ("TESTNET_SECRET_KEY", "s"),
        ]);
        let nombres: Vec<String> = m.keys().cloned().collect();
        let proceso = |k: &str| (k == "BINANCE_WS_IPS").then(|| "1.2.3.4".to_string());
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let ev = evaluar(&inst);
        assert!(ev.resultado.is_err());
        assert!(ev
            .filas
            .iter()
            .any(|f| f.nombre == "BINANCE_WS_IPS" && f.estado == "CONFLICTO"));
    }

    /// (c) Falta la llave demo: FALTA en tabla y resultado Err.
    #[test]
    fn falta_llave_demo_falta() {
        let args = args_demo();
        let m = mapa(&[("USE_TESTNET", "true"), ("TESTNET_API_KEY", "k")]);
        let nombres: Vec<String> = m.keys().cloned().collect();
        let proceso = |_: &str| None;
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let ev = evaluar(&inst);
        assert!(ev.resultado.is_err());
        // Pareja a medias: CONFLICTO con el nombre de la mitad ausente (convencion).
        assert!(ev
            .filas
            .iter()
            .any(|f| f.nombre == "TESTNET_SECRET_KEY" && f.estado == "CONFLICTO"));
    }

    /// (d) `Debug`/`Display` del Secreto no contiene el valor.
    #[test]
    fn secreto_no_imprime_valor() {
        let s = Secreto::nuevo("valor-super-secreto-123".into());
        let dbg = format!("{s:?}");
        let disp = format!("{s}");
        assert!(!dbg.contains("valor-super-secreto-123"));
        assert!(!disp.contains("valor-super-secreto-123"));
        assert!(dbg.contains("<oculto"));
    }

    /// (e) Dos problemas a la vez: la tabla muestra los dos.
    #[test]
    fn tabla_muestra_dos_problemas() {
        let args = args_demo();
        let m = mapa(&[("USE_TESTNET", "true")]);
        let nombres: Vec<String> = m.keys().cloned().collect();
        let proceso = |k: &str| (k == "BINANCE_WS_IPS").then(|| "9.9.9.9".to_string());
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let ev = evaluar(&inst);
        assert!(ev.resultado.is_err());
        let tabla = ev.tabla();
        assert!(tabla.contains("BINANCE_WS_IPS") && tabla.contains("CONFLICTO"));
        assert!(tabla.contains("TESTNET_API_KEY") && tabla.contains("FALTA"));
        // La tabla nunca imprime valores.
        assert!(!tabla.contains("9.9.9.9") && !tabla.contains("true\nTESTNET"));
    }

    /// Contradiccion dentro de la lista blanca (`USE_TESTNET=false` con demo-testnet).
    #[test]
    fn use_testnet_contradice_perfil() {
        let args = args_demo();
        let m = mapa(&[
            ("USE_TESTNET", "false"),
            ("TESTNET_API_KEY", "k"),
            ("TESTNET_SECRET_KEY", "s"),
        ]);
        let nombres: Vec<String> = m.keys().cloned().collect();
        let proceso = |_: &str| None;
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let ev = evaluar(&inst);
        assert!(ev.resultado.is_err());
        assert!(ev
            .filas
            .iter()
            .any(|f| f.nombre == "USE_TESTNET" && f.estado == "CONFLICTO"));
    }

    /// Los 19 nombres reales del `.env` del operador en demo-testnet: ARRANCA.
    /// BINANCE_WS_IPS y las llaves de produccion se IGNORAN; la pareja
    /// BINANCE_TESTNET_* (o BINANCE_DEMO_*) queda OK y se exporta.
    #[test]
    fn demo_testnet_19_nombres_arranca() {
        const NOMBRES_19: [&str; 19] = [
            "BINANCE_API_KEY",
            "BINANCE_SECRET_KEY",
            "BINANCE_USE_DEMO",
            "BINANCE_DEMO_API_KEY",
            "BINANCE_DEMO_SECRET_KEY",
            "BINANCE_TESTNET_API_KEY",
            "BINANCE_TESTNET_SECRET_KEY",
            "TELEGRAM_ENABLED",
            "TELEGRAM_BOT_TOKEN",
            "TELEGRAM_CHAT_ID",
            "LOG_LEVEL",
            "DATA_PATH",
            "TELEMETRY_PORT",
            "WandB_Key",
            "USE_TESTNET",
            "INITIAL_CAPITAL",
            "BINANCE_WS_IPS",
            "TG_SHADOW_MODE",
            "TRADER_GEMINI_ENV",
        ];
        let args = args_demo();
        let m = mapa(&[
            ("BINANCE_API_KEY", "mk"),
            ("BINANCE_SECRET_KEY", "ms"),
            ("BINANCE_USE_DEMO", "true"),
            ("BINANCE_DEMO_API_KEY", "dk"),
            ("BINANCE_DEMO_SECRET_KEY", "ds"),
            ("BINANCE_TESTNET_API_KEY", "tk"),
            ("BINANCE_TESTNET_SECRET_KEY", "ts"),
            ("TELEGRAM_ENABLED", "true"),
            ("TELEGRAM_BOT_TOKEN", "tb"),
            ("TELEGRAM_CHAT_ID", "tc"),
            ("LOG_LEVEL", "info"),
            ("DATA_PATH", "data"),
            ("TELEMETRY_PORT", "9000"),
            ("WandB_Key", "wk"),
            ("USE_TESTNET", "true"),
            ("INITIAL_CAPITAL", "1000"),
            ("BINANCE_WS_IPS", "1.2.3.4"),
            ("TG_SHADOW_MODE", "0"),
            ("TRADER_GEMINI_ENV", "dev"),
        ]);
        assert_eq!(m.len(), NOMBRES_19.len());
        let nombres: Vec<String> = m.keys().cloned().collect();
        let proceso = |_: &str| None;
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let mut ev = evaluar(&inst);
        assert!(ev.resultado.is_ok(), "{:?}", ev.resultado.as_ref().err());
        // Las 6 llaves testnet son opcionales una a una: ninguna sale FALTA.
        assert!(
            !ev.filas.iter().any(|f| f.estado == "FALTA"),
            "{:?}",
            ev.filas
        );
        // Las dos parejas completas conviven; gana BINANCE_TESTNET_* (orden api_client).
        let nombre_llave = ev
            .resultado
            .as_ref()
            .ok()
            .and_then(|c| c.credenciales())
            .map(|c| c.nombre_llave);
        assert_eq!(nombre_llave, Some("BINANCE_TESTNET_API_KEY"));
        for n in [
            "BINANCE_WS_IPS",
            "BINANCE_API_KEY",
            "BINANCE_SECRET_KEY",
            "TELEGRAM_ENABLED",
            "LOG_LEVEL",
            "DATA_PATH",
            "WandB_Key",
            "TG_SHADOW_MODE",
            "TRADER_GEMINI_ENV",
        ] {
            assert!(
                ev.ignoradas.iter().any(|x| x == n),
                "falta {n} en ignoradas"
            );
        }
        ev.mapa = m.clone();
        let exp = ev.exportaciones();
        assert!(exp.iter().any(|(k, _)| k == "BINANCE_TESTNET_API_KEY"));
        assert!(exp.iter().any(|(k, _)| k == "BINANCE_DEMO_API_KEY"));
        assert!(!exp
            .iter()
            .any(|(k, _)| k == "BINANCE_WS_IPS" || k == "BINANCE_API_KEY"));
    }

    /// Sin ninguna pareja completa: FALTA (exit 2 via `CODIGO_RECHAZO`) y la tabla
    /// marca la primera pareja del orden de preferencia.
    #[test]
    fn demo_testnet_sin_pareja_falta() {
        let args = args_demo();
        let m = mapa(&[
            ("USE_TESTNET", "true"),
            ("BINANCE_USE_DEMO", "true"),
            ("TELEGRAM_ENABLED", "true"),
            ("INITIAL_CAPITAL", "1000"),
        ]);
        let nombres: Vec<String> = m.keys().cloned().collect();
        let proceso = |_: &str| None;
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let ev = evaluar(&inst);
        assert!(ev.resultado.is_err());
        assert_eq!(CODIGO_RECHAZO, 2);
        assert!(ev
            .filas
            .iter()
            .any(|f| f.nombre == "BINANCE_TESTNET_API_KEY" && f.estado == "FALTA"));
    }

    /// Solo `BINANCE_DEMO_API_KEY` sin su secreto: CONFLICTO con el nombre de la
    /// mitad ausente (`BINANCE_DEMO_SECRET_KEY`), como fija el contrato.
    #[test]
    fn demo_testnet_mitad_demo_conflicto() {
        let args = args_demo();
        let m = mapa(&[("USE_TESTNET", "true"), ("BINANCE_DEMO_API_KEY", "dk")]);
        let nombres: Vec<String> = m.keys().cloned().collect();
        let proceso = |_: &str| None;
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let ev = evaluar(&inst);
        assert!(ev.resultado.is_err());
        assert!(ev
            .filas
            .iter()
            .any(|f| f.nombre == "BINANCE_DEMO_SECRET_KEY" && f.estado == "CONFLICTO"));
    }

    /// Dos conflictos a la vez (WS_IPS en proceso + pareja demo a medias): la tabla
    /// muestra LOS DOS (H3: `evaluar` ya no pierde el primer rechazo).
    #[test]
    fn demo_testnet_dos_conflictos_en_tabla() {
        let args = args_demo();
        let m = mapa(&[("USE_TESTNET", "true"), ("BINANCE_DEMO_API_KEY", "dk")]);
        let nombres: Vec<String> = m.keys().cloned().collect();
        let proceso = |k: &str| (k == "BINANCE_WS_IPS").then(|| "9.9.9.9".to_string());
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let ev = evaluar(&inst);
        assert!(ev.resultado.is_err());
        let conflictos: Vec<&str> = ev
            .filas
            .iter()
            .filter(|f| f.estado == "CONFLICTO")
            .map(|f| f.nombre.as_str())
            .collect();
        assert!(conflictos.contains(&"BINANCE_WS_IPS"), "{conflictos:?}");
        assert!(
            conflictos.contains(&"BINANCE_DEMO_SECRET_KEY"),
            "{conflictos:?}"
        );
    }

    // ------------------------------------------------------------ D138 (C2-C5) ----

    /// Helper de las pruebas D138: construye la instantanea demo-testnet con los
    /// pares dados y devuelve el mapa y los nombres para inspeccionar `evaluar`.
    fn instantanea_demo(pares: &[(&str, &str)]) -> (HashMap<String, String>, Vec<String>) {
        let m = mapa(pares);
        let nombres: Vec<String> = m.keys().cloned().collect();
        (m, nombres)
    }

    /// C2: variantes booleanas toleradas de BINANCE_USE_DEMO (valores de prueba,
    /// nunca del `.env` real): todas se aceptan y el perfil arranca.
    #[test]
    fn d138_flags_booleanos_tolerados() {
        for valor in [
            "TRUE",
            " true ",
            "\"true\"",
            "1",
            "true # demo",
            "Off",
            "yes",
            "0",
            " on ",
        ] {
            let args = args_demo();
            let (m, nombres) = instantanea_demo(&[
                ("USE_TESTNET", "true"),
                ("TESTNET_API_KEY", "k"),
                ("TESTNET_SECRET_KEY", "s"),
                ("BINANCE_USE_DEMO", valor),
            ]);
            let proceso = |_: &str| None;
            let archivo = |k: &str| m.get(k).cloned();
            let noms = || nombres.clone();
            let inst = instantanea(&args, &proceso, &archivo, &noms);
            let ev = evaluar(&inst);
            assert!(
                ev.resultado.is_ok(),
                "{valor:?}: {:?}",
                ev.resultado.as_ref().err()
            );
            assert!(
                ev.filas
                    .iter()
                    .any(|f| f.nombre == "BINANCE_USE_DEMO" && f.estado == "OK"),
                "{valor:?}"
            );
        }
    }

    /// C3: lo ilegible no es CONFLICTO: `INVALIDA:<forma>`, sin mostrar el valor.
    #[test]
    fn d138_flags_invalidos_forma() {
        for (valor, forma) in [
            ("verdadero", "INVALIDA:texto_no_booleano"),
            ("2", "INVALIDA:numero_no_booleano"),
            ("", "INVALIDA:vacio"),
            ("\"true", "INVALIDA:comillas_sin_cerrar"),
        ] {
            let args = args_demo();
            let (m, nombres) = instantanea_demo(&[
                ("USE_TESTNET", "true"),
                ("TESTNET_API_KEY", "k"),
                ("TESTNET_SECRET_KEY", "s"),
                ("BINANCE_USE_DEMO", valor),
            ]);
            let proceso = |_: &str| None;
            let archivo = |k: &str| m.get(k).cloned();
            let noms = || nombres.clone();
            let inst = instantanea(&args, &proceso, &archivo, &noms);
            let ev = evaluar(&inst);
            assert!(ev.resultado.is_err(), "{valor:?} debia rechazar");
            assert_eq!(CODIGO_RECHAZO, 2);
            assert!(
                ev.filas
                    .iter()
                    .any(|f| f.nombre == "BINANCE_USE_DEMO" && f.estado == forma),
                "{valor:?} -> {forma}: {:?}",
                ev.filas
                    .iter()
                    .map(|f| (f.nombre.as_str(), f.estado))
                    .collect::<Vec<_>>()
            );
        }
    }

    /// C2 tambien aplica a USE_TESTNET: variantes verdaderas arrancan; las falsas
    /// parses bien pero contradicen el perfil (CONFLICTO, no INVALIDA).
    #[test]
    fn d138_use_testnet_tolerante() {
        for valor in [
            "TRUE",
            " true ",
            "\"true\"",
            "1",
            "true # demo",
            "yes",
            " on ",
        ] {
            let args = args_demo();
            let (m, nombres) = instantanea_demo(&[
                ("USE_TESTNET", valor),
                ("TESTNET_API_KEY", "k"),
                ("TESTNET_SECRET_KEY", "s"),
            ]);
            let proceso = |_: &str| None;
            let archivo = |k: &str| m.get(k).cloned();
            let noms = || nombres.clone();
            let inst = instantanea(&args, &proceso, &archivo, &noms);
            let ev = evaluar(&inst);
            assert!(
                ev.resultado.is_ok(),
                "{valor:?}: {:?}",
                ev.resultado.as_ref().err()
            );
        }
        for valor in ["0", "Off", "no"] {
            let args = args_demo();
            let (m, nombres) = instantanea_demo(&[
                ("USE_TESTNET", valor),
                ("TESTNET_API_KEY", "k"),
                ("TESTNET_SECRET_KEY", "s"),
            ]);
            let proceso = |_: &str| None;
            let archivo = |k: &str| m.get(k).cloned();
            let noms = || nombres.clone();
            let inst = instantanea(&args, &proceso, &archivo, &noms);
            let ev = evaluar(&inst);
            assert!(
                ev.filas
                    .iter()
                    .any(|f| f.nombre == "USE_TESTNET" && f.estado == "CONFLICTO"),
                "{valor:?}"
            );
        }
    }

    /// C4: la heuristica de secreta ignora mayusculas; WandB_Key sale secreta=si.
    #[test]
    fn d138_wandb_key_secreta() {
        let args = args_demo();
        let (m, nombres) = instantanea_demo(&[
            ("USE_TESTNET", "true"),
            ("TESTNET_API_KEY", "k"),
            ("TESTNET_SECRET_KEY", "s"),
            ("WandB_Key", "wk-prueba"),
        ]);
        let proceso = |_: &str| None;
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let ev = evaluar(&inst);
        assert!(ev
            .filas
            .iter()
            .any(|f| f.nombre == "WandB_Key" && f.secreta));
        assert!(ev.tabla().contains("WandB_Key | .env | IGNORADA | si"));
    }

    /// Centinela: un valor de prueba unico no aparece en ninguna fila de la tabla,
    /// ni en variable secreta ni en no secreta.
    #[test]
    fn d138_centinela_no_aparece_en_tabla() {
        let args = args_demo();
        let (m, nombres) = instantanea_demo(&[
            ("USE_TESTNET", "true"),
            ("TESTNET_API_KEY", "zz_centinela_93"),
            ("TESTNET_SECRET_KEY", "s"),
            ("BINANCE_WS_IPS", "zz_centinela_93"),
            ("TELEGRAM_ENABLED", "zz_centinela_93"),
        ]);
        let proceso = |_: &str| None;
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let ev = evaluar(&inst);
        // BINANCE_WS_IPS y TELEGRAM_ENABLED en `.env` se IGNORAN; la pareja testnet
        // esta completa, asi que el perfil arranca y la tabla nunca muestra valores.
        assert!(ev.resultado.is_ok(), "{:?}", ev.resultado.as_ref().err());
        let tabla = ev.tabla();
        assert!(!tabla.contains("zz_centinela_93"), "{tabla}");
        assert!(tabla.contains("TESTNET_API_KEY") && tabla.contains("TELEGRAM_ENABLED"));
        // Rechazo: el centinela en un flag ilegible y en una llave a medias tampoco sale.
        for pares in [
            &[
                ("USE_TESTNET", "true"),
                ("BINANCE_USE_DEMO", "zz_centinela_93"),
                ("TESTNET_API_KEY", "k"),
                ("TESTNET_SECRET_KEY", "s"),
            ][..],
            &[
                ("USE_TESTNET", "true"),
                ("TESTNET_API_KEY", "zz_centinela_93"),
            ][..],
        ] {
            let (m, nombres) = instantanea_demo(pares);
            let archivo = |k: &str| m.get(k).cloned();
            let noms = || nombres.clone();
            let ev = evaluar(&instantanea(&args, &proceso, &archivo, &noms));
            let Err(rechazo) = &ev.resultado else {
                panic!("debia rechazar")
            };
            assert!(!ev.tabla().contains("zz_centinela_93"), "{}", ev.tabla());
            assert!(
                !rechazo.linea().contains("zz_centinela_93"),
                "{}",
                rechazo.linea()
            );
            assert!(
                !format!("{rechazo:?}").contains("zz_centinela_93"),
                "{rechazo:?}"
            );
        }
    }

    /// D141: los flags booleanos se publican con el unico literal "true"/"false" que
    /// entienden todos los lectores del motor, aunque el `.env` traiga otra forma valida.
    #[test]
    fn d141_exportaciones_publican_flags_con_literal_unico() {
        let args = args_demo();
        let (m, nombres) = instantanea_demo(&[
            ("USE_TESTNET", "1"),
            ("BINANCE_USE_DEMO", "True"),
            ("SHADOW_MODE", "yes"),
            ("TESTNET_API_KEY", "k"),
            ("TESTNET_SECRET_KEY", "s"),
        ]);
        let proceso = |_: &str| None;
        let archivo = |k: &str| m.get(k).cloned();
        let noms = || nombres.clone();
        let inst = instantanea(&args, &proceso, &archivo, &noms);
        let mut ev = evaluar(&inst);
        ev.mapa = m.clone();
        assert!(ev.resultado.is_ok(), "{:?}", ev.resultado.as_ref().err());
        let exp = ev.exportaciones();
        for nombre in ["USE_TESTNET", "BINANCE_USE_DEMO", "SHADOW_MODE"] {
            assert_eq!(
                exp.iter()
                    .find(|(k, _)| k == nombre)
                    .map(|(_, v)| v.as_str()),
                Some("true"),
                "{nombre} debe publicarse como \"true\""
            );
        }
        // El literal falso es unico por la misma rama; un nombre que no es flag se publica tal cual.
        for (nombre, valor) in [
            ("USE_TESTNET", "0"),
            ("BINANCE_USE_DEMO", "Off"),
            ("SHADOW_MODE", "no"),
        ] {
            assert_eq!(
                literal_de_flag(nombre, valor),
                "false",
                "{nombre}={valor:?}"
            );
        }
        assert_eq!(literal_de_flag("TGM_DATA_DIR", "1"), "1");
    }
}
