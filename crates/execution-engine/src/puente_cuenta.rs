//! CAPITAL-UNICO — puente de la cuenta: DOS magnitudes con nombre, cada una
//! definida igual en REST (`/fapi/v2/account`) y en el user-data stream
//! (`ACCOUNT_UPDATE`).
//!
//! - **SALDO** = `walletBalance` del activo de margen (USDT). Alimenta el
//!   arena y el tamaño. Nunca lleva PnL no realizado.
//! - **EQUITY** = saldo + PnL no realizado de las posiciones con margen en
//!   USDT. Observación separada para el freno y las guardas con posición
//!   abierta. `marginBalance` de REST NO siembra el arena.
//!
//! V3 (dictamen de Codex QRA sobre 1757709c4; decisiones del coordinador del
//! 2026-11-12):
//!
//! - **Frescura por componente (P1.1)**: el saldo y cada posición llevan su
//!   propia marca del exchange (`updateTime` de su fila en REST; `T`/`E` del
//!   evento en el stream). Se compara SIEMPRE (no sólo si cambió algo desde el
//!   ticket). Un dato con marca más nueva se aplica; uno con marca igual o más
//!   vieja, o sin marca, sólo se acepta si NO modifica lo ya observado (mismo
//!   saldo; misma cantidad de la posición). Un empate con valor distinto es una
//!   contradicción y no sobrescribe. Una lectura REST se acepta entera o se
//!   rechaza entera. La forma V2 ([`LecturaRest`], una sola marca compuesta)
//!   se sigue aceptando, pero su marca no prueba la frescura de ningún
//!   componente: cuenta como «sin orden».
//! - **Era (P1.2)**: una por sesión de cuenta. [`PuenteCuenta::nueva_era`]
//!   deja el saldo sin observar y la equity incompleta: hasta una lectura
//!   aceptada de la era nueva, [`PuenteCuenta::veta_entradas`] es verdadero y
//!   el resincronizador reintenta. La reconexión, los eventos y las lecturas
//!   llevan su era; los de otra era se rechazan sin tocar nada. La publicación
//!   se hace dentro de la misma sección crítica ([`PuenteCuenta::con_era_vigente`]).
//! - **Evidencia incompleta (P1.3)**: una posición con cantidad o PnL ausente
//!   o no finito no se convierte en cero ni en cierre: se conserva la
//!   evidencia anterior, la equity queda incompleta (no sube sobre la última
//!   completa: las pérdidas pasan, las ganancias esperan) y se vetan las
//!   entradas hasta una lectura completa. El cero explícito sí se aplica.
//!
//! V4 (hallazgo N1 de la revisión independiente de 2c3b06225): dos
//! `ACCOUNT_UPDATE` con la misma `T` (dos fills de una orden en la misma
//! transacción) aplican el último si la marca vigente de ese componente la
//! puso el stream en la misma conexión. En REST el empate sigue siendo
//! contradicción; tras una reconexión o una REST con esa marca, también.
//! Una fila con la misma cantidad y marca más vieja no pisa el PnL no
//! realizado más nuevo.
//!
//! V4B (dictamen de Codex QRA sobre la propuesta de N1 y contrato
//! `qra_capital_v4b.md`): la generación del SOCKET es distinta de la era de
//! la cuenta.
//!
//! - Cada socket del stream tiene su número ([`PuenteCuenta::socket`]). La
//!   pérdida ([`PuenteCuenta::perdida_socket`], al salir del lazo de lectura)
//!   y la apertura de uno nuevo ([`PuenteCuenta::reconexion`]) suben el
//!   número, dejan la equity incompleta y vetan las entradas desde ese mismo
//!   instante. La procedencia del stream de una marca vale sólo para el
//!   socket que la puso; un evento de otro socket se rechaza
//!   ([`Rechazo::OtroSocket`]).
//! - Dentro de un socket se conservan las dos marcas del evento (`T` y `E`).
//!   Con la misma `T`: `E` mayor aplica, `E` igual con el mismo contenido se
//!   deduplica y con otro contenido es contradicción, `E` menor es una
//!   regresión y se descarta. Sin `E` vale el orden de entrega del socket.
//! - Un empate sin orden demostrable (REST contra stream, o tras reconectar)
//!   no se resuelve por llegada: rechaza, deja el componente en empate, veta
//!   las entradas y sólo lo resuelve una lectura REST con ticket posterior.
//! - El ticket de REST lleva era, socket y generación. Una lectura de otro
//!   socket (tomada antes del corte, o con un corte en medio) se rechaza
//!   entera. Sólo suelta el veto una lectura completa con ticket tomado
//!   después del último anclaje (corte, reconexión o rechazo que dejó la
//!   equity incompleta) y con el socket abierto. La cuenta quieta (mismo
//!   saldo y mismo `updateTime`) se confirma igual: no se compara con la hora
//!   local. Una foto retrasada no pisa el PnL no realizado de un componente
//!   observado después de tomar su ticket.
//!
//! El módulo sólo usa `std` (se compila solo en las pruebas de auditoría).
//! No toca d*, `capital_del_freno` ni ningún umbral.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

/// (símbolo, `positionSide`).
pub type ClavePosicion = (String, String);

/// Lo que el puente publica: las dos magnitudes, coherentes entre sí.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observacion {
    pub saldo: f64,
    pub equity: f64,
}

/// Lo que dice una fila de posición (REST o stream).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DatoPosicion {
    /// Cantidad distinta de cero y PnL no realizado, los dos finitos.
    Abierta { cantidad: f64, upnl: f64 },
    /// Cantidad cero.
    Cerrada,
    /// Cantidad o PnL ausente o no finito: no se sabe. No modifica nada y
    /// deja la equity incompleta.
    Invalida,
}

/// Una posición de una lectura REST, con su marca (`updateTime` de su fila).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PosicionRest {
    pub dato: DatoPosicion,
    pub tiempo_ms: Option<u64>,
}

/// Lectura REST de `/fapi/v2/account` (V3), cada componente con su marca. La
/// construye [`parse_account_lectura`](crate::execution_evidence::parse_account_lectura).
#[derive(Debug, Clone, PartialEq)]
pub struct LecturaCuenta {
    /// `walletBalance` de USDT.
    pub saldo: f64,
    /// `updateTime` de la fila de USDT (`None` si falta o es 0).
    pub tiempo_saldo_ms: Option<u64>,
    /// Posiciones con margen en USDT (abiertas y cerradas). `None` si la
    /// respuesta no trae `positions[]`: la equity queda incompleta y las
    /// posiciones ya observadas se conservan.
    pub posiciones: Option<HashMap<ClavePosicion, PosicionRest>>,
    /// Revisión independiente 3a: saldo de USDT 0 con fondos en otros activos
    /// o modo multi-activo. El cero se aplica al plano de seguridad, pero el
    /// arranque no lo acepta como capital con que operar.
    pub rechazo_arranque: Option<String>,
    /// `unrealizedProfit` de la fila de USDT (suma del PnL abierto de sus
    /// posiciones), si es finito. Sólo acota la equity cuando las posiciones
    /// vienen incompletas: así una posición nunca observada tampoco cuenta 0.
    pub upnl_del_activo: Option<f64>,
}

/// Forma V2 de la lectura: una sola marca compuesta (el `updateTime` más nuevo
/// de la fila de USDT y de las posiciones). Se acepta por compatibilidad,
/// pero esa marca no prueba la frescura del saldo ni de ninguna posición
/// (dictamen de Codex QRA, P1.1): cuenta como «sin orden».
#[derive(Debug, Clone, PartialEq)]
pub struct LecturaRest {
    pub saldo: f64,
    pub upnl: Option<HashMap<ClavePosicion, f64>>,
    pub upnl_del_activo: f64,
    pub tiempo_ms: Option<u64>,
}

impl LecturaRest {
    /// La equity de esta lectura (saldo + PnL no realizado).
    pub fn equity(&self) -> f64 {
        let u = match &self.upnl {
            Some(m) => m.values().sum(),
            None => self.upnl_del_activo,
        };
        let e = self.saldo + u;
        if e.is_finite() {
            e.max(0.0)
        } else {
            self.saldo
        }
    }
}

/// Lo que [`PuenteCuenta::observar_rest`] acepta.
pub trait FuenteRest {
    fn lectura_cuenta(&self) -> LecturaCuenta;
}

impl FuenteRest for LecturaCuenta {
    fn lectura_cuenta(&self) -> LecturaCuenta {
        self.clone()
    }
}

impl FuenteRest for LecturaRest {
    fn lectura_cuenta(&self) -> LecturaCuenta {
        LecturaCuenta {
            saldo: self.saldo,
            tiempo_saldo_ms: None,
            posiciones: self.upnl.as_ref().map(|m| {
                m.iter()
                    .map(|(k, u)| {
                        let dato = if u.is_finite() {
                            // Sin la cantidad, la posición no es comparable
                            // con una ya observada.
                            DatoPosicion::Abierta { cantidad: f64::NAN, upnl: *u }
                        } else {
                            DatoPosicion::Invalida
                        };
                        (k.clone(), PosicionRest { dato, tiempo_ms: None })
                    })
                    .collect()
            }),
            rechazo_arranque: None,
            upnl_del_activo: self.upnl_del_activo.is_finite().then_some(self.upnl_del_activo),
        }
    }
}

/// Un `ACCOUNT_UPDATE` ya filtrado al activo de margen.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EventoStream {
    /// `T` (o `E`) del exchange.
    pub tiempo_ms: Option<u64>,
    /// `wb` de USDT. `None` = la fila falta o no trae `wb` (no es un cero).
    pub saldo: Option<f64>,
    /// Posiciones con margen en USDT.
    pub posiciones: Vec<(ClavePosicion, DatoPosicion)>,
}

// ---------------------------------------------------------------------
// CARTERA-2a (F1 sombra): estado por activo de la cartera. NO alimenta el
// plano operativo (saldo/equity USDT, freno, sizing): es una observación
// aparte que el host puede leer con `observacion_cartera`.
// ---------------------------------------------------------------------

/// CARTERA-2a: la fila de saldo de UN activo (de `B[]` del stream o de
/// `assets[]` de REST). Un campo ausente es `None`, nunca 0 inventado.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FilaSaldoActivo {
    pub wallet_balance: Option<f64>,
    /// `marginAvailable` (REST) o `mb`/`ma` equivalentes si vienen.
    pub margin_available: Option<f64>,
    /// `cw` (cross wallet) del stream, si viene.
    pub cross_wallet: Option<f64>,
    /// `bc` (balance change) del stream, si viene.
    pub balance_change: Option<f64>,
    /// Marca del exchange: `updateTime` de la fila (REST) o `T` del evento.
    pub marca_ms: Option<u64>,
}

/// CARTERA-2a: una posición de la cartera con su margen. `cantidad` o
/// `upnl` ausentes = evidencia inválida (la cartera queda incompleta).
#[derive(Debug, Clone, PartialEq)]
pub struct FilaPosicionCartera {
    pub clave: ClavePosicion,
    /// `marginAsset` si viene; si no, la regla del sufijo decide.
    pub margin_asset: Option<String>,
    pub cantidad: Option<f64>,
    pub upnl: Option<f64>,
    pub marca_ms: Option<u64>,
}

/// CARTERA-2a: lectura REST completa de la cartera (`assets[]` +
/// `positions[]` + totales). La construye
/// [`parse_account_cartera`](crate::execution_evidence::parse_account_cartera)
/// y la adapta el llamador; `posiciones: None` = la respuesta no trajo
/// `positions[]` (la cartera queda incompleta, no cerrada).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LecturaCartera {
    /// (activo, fila). El REST completo actualiza Y cierra: un activo
    /// cacheado que no aparece aquí se retira.
    pub activos: Vec<(String, FilaSaldoActivo)>,
    pub posiciones: Option<Vec<FilaPosicionCartera>>,
}

/// CARTERA-2a: adapta la lectura REST completa
/// ([`parse_account_cartera`](crate::execution_evidence::parse_account_cartera))
/// a [`LecturaCartera`]. `marginBalance`/`availableBalance` de la fila no
/// entran en la sombra (el equity por activo es walletBalance + upnl).
// Rutas con `::execution_engine::` (alias `extern crate self` de lib.rs):
// los contratos capital_* montan este archivo suelto con #[path] y alli
// `crate::` es la prueba, no esta biblioteca.
impl From<&::execution_engine::execution_evidence::CuentaCartera> for LecturaCartera {
    fn from(c: &::execution_engine::execution_evidence::CuentaCartera) -> Self {
        LecturaCartera {
            activos: c
                .activos
                .iter()
                .map(|a| {
                    (
                        a.activo.clone(),
                        FilaSaldoActivo {
                            wallet_balance: a.wallet_balance,
                            margin_available: a.margin_available,
                            cross_wallet: None,
                            balance_change: None,
                            marca_ms: a.update_time,
                        },
                    )
                })
                .collect(),
            posiciones: c.posiciones.as_ref().map(|ps| {
                ps.iter()
                    .map(|p| FilaPosicionCartera {
                        clave: (
                            p.simbolo.clone(),
                            p.position_side
                                .clone()
                                .unwrap_or_else(|| "BOTH".to_string()),
                        ),
                        margin_asset: p.margin_asset.clone(),
                        cantidad: p.position_amt,
                        upnl: p.unrealized_profit,
                        marca_ms: p.update_time,
                    })
                    .collect()
            }),
        }
    }
}

/// CARTERA-2a: `ACCOUNT_UPDATE` completo (TODOS los `B[]` y `P[]`), para la
/// sombra. Regla de Binance: `B[]` sólo trae los activos que cambiaron; un
/// activo ausente CONSERVA su cache.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EventoCartera {
    pub tiempo_ms: Option<u64>,
    pub activos: Vec<(String, FilaSaldoActivo)>,
    pub posiciones: Vec<FilaPosicionCartera>,
}

/// CARTERA-2a: desglose de un activo en [`ObservacionCartera`].
#[derive(Debug, Clone, PartialEq)]
pub struct ActivoCarteraObs {
    pub activo: String,
    /// `walletBalance` cacheado.
    pub saldo: f64,
    /// Suma del PnL no realizado de las posiciones con margen en el activo.
    pub upnl: f64,
    /// saldo + upnl, en unidades del activo.
    pub equity_nativa: f64,
    /// `CatalogoColateral::valor_usdt` del equity nativo (`None` = sin
    /// precio fresco o dato inválido: la cartera queda INCOMPLETA).
    pub valor_usdt: Option<f64>,
    /// `valor_usdt / equity_nativa` cuando ambos existen y equity != 0.
    pub precio_efectivo: Option<f64>,
    pub marca_ms: Option<u64>,
}

/// CARTERA-2a: lectura de la cartera completa (sombra F1).
#[derive(Debug, Clone, PartialEq)]
pub struct ObservacionCartera {
    /// `max(0, suma valor_usdt)` cuando esta completa; si esta incompleta,
    /// `min(techo, max(0, estimacion))` o el `techo` (`None` si no hay
    /// estimacion ni completa previa). En F2, `None` si falta elegibilidad
    /// relevante o valoración actual de un pasivo o importe inválido.
    pub equity: Option<f64>,
    /// `false` si falta precio fresco de algún activo o hay una posición
    /// inválida/ausente: `equity` es entonces la estimación con el valor
    /// fresco o el de la última completa, acotada por el techo conservado
    /// (o el techo si no hay estimación), nunca un 0 inventado.
    pub completa: bool,
    /// Última equity completa observada (techo; sólo baja con pérdidas
    /// observables).
    pub techo: Option<f64>,
    /// Desglose por activo, ordenado por nombre.
    pub activos: Vec<ActivoCarteraObs>,
    // ---- CARTERA-2b (F1 sombra): atribución exacta y lectura acoplada ----
    /// PnL de trading acumulado (USDT-eq), sólo entre completas consecutivas.
    pub pnl_trading_acum: f64,
    /// Revalorización del colateral acumulada (USDT-eq).
    pub reval_colateral_acum: f64,
    /// Flujos externos acumulados (USDT-eq), por `tranId` deduplicado.
    pub flujo_externo_acum: f64,
    /// `E(t) - E(t0) - (pnl + reval + flujo)`; `None` hasta la 1ª completa.
    pub residuo_acum: Option<f64>,
    /// Marca de la primera observación completa (t0).
    pub t0_ms: Option<u64>,
    /// `suma wb_i * FX_i` sobre activos con `walletBalance` finito. En F2
    /// requiere los saldos y la elegibilidad de los créditos relevantes.
    pub saldo_cartera: Option<f64>,
    /// `suma margin_available_i * FX_i`; `None` si algún activo no lo trae.
    pub margen_libre_cartera: Option<f64>,
}

/// Base y capacidad de la fase de uso, en USDT equivalentes. El libro
/// conserva la responsabilidad de descontar sus reservas y cargos.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapitalCartera {
    pub saldo_bruto: f64,
    pub equity: f64,
    pub disponible: Option<f64>,
    pub marca_saldo: Option<u64>,
    pub corte_margen_ms: u64,
    pub sesion: u64,
}

pub struct TicketCarteraUso {
    ticket: Ticket,
    orden: u64,
    solicitado: std::time::Instant,
    solicitud_ms: u64,
}

impl TicketCarteraUso {
    /// Hora sincronizada en que se pidió la lectura: el único corte que puede acreditarla.
    pub fn solicitud_ms(&self) -> u64 {
        self.solicitud_ms
    }
}

/// Respuesta validada para este ticket y este cuerpo, incluso si se esperan índices.
pub struct RespuestaUsoCartera<'a> {
    puente: &'a PuenteCuenta,
    lectura: TicketCarteraUso,
    cuenta: &'a ::execution_engine::execution_evidence::CuentaUsoCartera,
    corte: u64,
}

#[derive(Debug)]
struct DatosUsoCartera {
    elegibilidad: HashMap<String, bool>,
    disponible: Option<f64>,
    total: Option<f64>,
    solicitado: std::time::Instant,
    corte_margen_ms: u64,
}

#[derive(Debug, Clone, PartialEq)]
struct CargoNativo {
    importe: Option<f64>,
    marca: Option<u64>,
}

// Activo, símbolo, orderId y tradeId del fill. El ámbito lo da Estado.
type ClaveCargoNativo = (String, String, u64, u64);

/// Se toma ANTES de pedir la lectura REST: ata la lectura a la era, al socket
/// del stream y al orden de adquisición (generación).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ticket {
    era: u64,
    /// V4E (P1-c): sesión OMS a la que pertenece la era.
    sesion: u64,
    socket: u64,
    generacion: u64,
    revision_cartera: u64,
}

impl Ticket {
    pub fn era(&self) -> u64 {
        self.era
    }

    /// V4E (P1-c): sesión OMS (generación de `SessionToken`) de la era del ticket.
    pub fn sesion(&self) -> u64 {
        self.sesion
    }

    /// V4B: el socket del stream vigente al tomarlo.
    pub fn socket(&self) -> u64 {
        self.socket
    }

    /// Orden de adquisición: cuántos cambios había registrado el puente al
    /// tomarlo. Una lectura con generación mayor que la de una evidencia se
    /// pidió después de observarla.
    pub fn generacion(&self) -> u64 {
        self.generacion
    }
}

/// Identidad del nuevo socket registrada en la propia apertura del puente.
pub(crate) struct TestigoAperturaSocket {
    era: u64,
    sesion: u64,
    socket: u64,
}

impl TestigoAperturaSocket {
    /// Tupla (era, sesión OMS, número del socket de esta apertura).
    pub(crate) fn partes(&self) -> (u64, u64, u64) {
        (self.era, self.sesion, self.socket)
    }
}

/// Por qué no se aceptó una observación.
#[derive(Debug, Clone, PartialEq)]
pub enum Rechazo {
    /// De otra sesión de cuenta (era anterior o posterior).
    OtraEra,
    /// Marca más vieja que la ya aceptada para ese componente, con otro valor.
    Atrasada {
        componente: String,
        tiempo_ms: Option<u64>,
        ultimo_ms: u64,
    },
    /// Misma marca que la ya aceptada, con otro valor: no se sobrescribe.
    Contradiccion { componente: String, tiempo_ms: u64 },
    /// Sin marca, con otro valor que el ya observado: no lo modifica.
    SinOrden { componente: String },
    /// V4B: de otro socket del stream (un evento del socket anterior, o una
    /// lectura REST con ticket tomado antes de un corte). No cambia nada.
    OtroSocket { socket: u64, vigente: u64 },
    /// V4E (P1-c): lectura de un ejecutor de otra sesión OMS que la de la era
    /// vigente. No cambia nada, no publica ni suelta el veto.
    OtraSesion { sesion: u64, vigente: u64 },
}

impl Rechazo {
    /// Nombre corto del motivo, para el log.
    pub fn motivo(&self) -> &'static str {
        match self {
            Rechazo::OtraEra => "OtraEra",
            Rechazo::OtraSesion { .. } => "OtraSesion",
            Rechazo::Atrasada { .. } => "Atrasada",
            Rechazo::Contradiccion { .. } => "Contradiccion",
            Rechazo::SinOrden { .. } => "SinOrden",
            Rechazo::OtroSocket { .. } => "OtroSocket",
        }
    }
}

impl std::fmt::Display for Rechazo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Rechazo::OtraEra => write!(f, "observación de otra sesión de cuenta (era)"),
            Rechazo::OtraSesion { sesion, vigente } => write!(
                f,
                "lectura de un ejecutor de la sesión OMS {sesion}, vigente {vigente}: no cambia nada"
            ),
            Rechazo::OtroSocket { socket, vigente } => write!(
                f,
                "observación del socket {socket}, vigente {vigente}: anterior al corte; no cambia nada"
            ),
            Rechazo::Atrasada { componente, tiempo_ms, ultimo_ms } => write!(
                f,
                "{componente}: observación atrasada (marca {}, última aceptada {ultimo_ms})",
                tiempo_ms.map_or_else(|| "N/D".to_string(), |t| t.to_string())
            ),
            Rechazo::Contradiccion { componente, tiempo_ms } => write!(
                f,
                "{componente}: contradicción con la misma marca {tiempo_ms}; no se sobrescribe"
            ),
            Rechazo::SinOrden { componente } => write!(
                f,
                "{componente}: dato sin marca de tiempo distinto del ya observado; no lo modifica"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Veredicto {
    Aplicar,
    Igual,
}

/// V4B: cómo se ordena un dato con la MISMA marca `T` que la vigente.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Empate {
    /// Orden verificable: el dato es posterior (misma conexión con `E` mayor
    /// o, sin `E`, entregado después; o una REST con ticket posterior a un
    /// empate ya señalado). Se aplica.
    Posterior,
    /// Mismas marcas o sin orden demostrable: igual = duplicado; distinto =
    /// contradicción (pide reconciliación).
    SinOrden,
    /// Misma conexión con `E` menor: regresión, se descarta.
    Anterior,
}

/// Regla única de frescura de un componente.
fn decidir(
    componente: impl Fn() -> String,
    observado: bool,
    igual: bool,
    t: Option<u64>,
    marca: Option<u64>,
    empate: Empate,
) -> Result<Veredicto, Rechazo> {
    if !observado {
        return Ok(Veredicto::Aplicar);
    }
    match (t, marca) {
        (Some(t), Some(m)) if t > m || (t == m && empate == Empate::Posterior) => Ok(Veredicto::Aplicar),
        (Some(_), None) => Ok(Veredicto::Aplicar),
        _ if igual => Ok(Veredicto::Igual),
        (Some(t), Some(m)) if t == m && empate == Empate::SinOrden => Err(Rechazo::Contradiccion {
            componente: componente(),
            tiempo_ms: t,
        }),
        (Some(t), Some(m)) => Err(Rechazo::Atrasada {
            componente: componente(),
            tiempo_ms: Some(t),
            ultimo_ms: m,
        }),
        (None, _) => Err(Rechazo::SinOrden {
            componente: componente(),
        }),
    }
}

fn mismo_saldo(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// Cota de redondeo de cartera (diseno_cartera.txt:147,364).
pub fn tolerancia_fp_cartera(primera: f64, ultima: f64) -> f64 {
    1e-9 * primera.max(ultima).max(1.0)
}

fn maxima(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, y) => x.or(y),
    }
}

/// V4C (F2): procedencia del stream del socket `socket` con hora `hora`, sin
/// olvidar la `E` mayor ya vista en ese socket (un evento sin `E` no la borra).
fn con_e_mayor(previa: Option<Origen>, socket: u64, hora: Option<u64>) -> Option<Origen> {
    let vista = match previa {
        Some(Origen::Stream { socket: s, e }) if s == socket => e,
        _ => None,
    };
    Some(Origen::Stream {
        socket,
        e: maxima(hora, vista),
    })
}

/// V4B: quién puso la marca vigente de un componente.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origen {
    Rest,
    /// El stream, en el socket `socket`, con la hora de evento `e` (la mayor
    /// vista con esa `T`).
    Stream { socket: u64, e: Option<u64> },
}

/// V4B: evidencia de un componente (el saldo o una posición) además de su
/// valor y su marca.
#[derive(Debug, Clone, Copy, Default)]
struct Evidencia {
    origen: Option<Origen>,
    /// Generación en que se escribió por última vez (orden de adquisición).
    generacion: u64,
    /// Empate sin orden pendiente: desde esta generación (sólo lo resuelve una
    /// REST con ticket de generación igual o mayor y del socket abierto).
    empate_desde: Option<u64>,
}

impl Evidencia {
    /// Cómo ordena el stream (socket `socket`, hora `e`) un dato con la misma `T`.
    fn empate_stream(&self, socket: u64, e: Option<u64>) -> Empate {
        if self.empate_desde.is_some() {
            return Empate::SinOrden;
        }
        match self.origen {
            Some(Origen::Stream { socket: s, e: previa }) if s == socket => match (e, previa) {
                (Some(e), Some(p)) if e > p => Empate::Posterior,
                (Some(e), Some(p)) if e == p => Empate::SinOrden,
                (Some(_), Some(_)) => Empate::Anterior,
                // Sin `E`: la conexión entrega en orden.
                _ => Empate::Posterior,
            },
            _ => Empate::SinOrden,
        }
    }

    /// Cómo ordena una REST con `ticket` un dato con la misma `T`.
    fn empate_rest(&self, ticket: &Ticket, anclada: bool) -> Empate {
        match self.empate_desde {
            Some(g) if anclada && ticket.generacion >= g => Empate::Posterior,
            _ => Empate::SinOrden,
        }
    }
}

/// CARTERA-2b (F1 sombra): flujo externo de UN activo registrado por el
/// host (income `TRANSFER` y demás que cuenta
/// `risk_engine::drawdown::es_flujo_externo`). `tranId` deduplica.
#[derive(Debug, Clone)]
struct FlujoExternoCartera {
    activo: String,
    /// Importe en unidades NATIVAS del activo (signo: + entra, - sale).
    importe: f64,
    /// Marca del exchange que ubica el flujo en su intervalo V5.
    marca_ms: Option<u64>,
}

/// CARTERA-2b (F1 sombra): estado de la atribución PnL/reval/flujo. Sólo
/// avanza entre dos observaciones COMPLETAS consecutivas de la cartera.
#[derive(Debug, Clone)]
struct AtribucionCartera {
    /// Última completa: activo → (walletBalance, upnl, FX_i(t)).
    prev: HashMap<String, (f64, f64, f64)>,
    marca_prev: Option<u64>,
    /// Marca de la primera completa (t0).
    t0_ms: Option<u64>,
    /// E USDT-eq de la primera completa (`suma equity_nativa * FX_i`).
    e0: f64,
    /// E USDT-eq de la última completa (para el residuo).
    e_actual: f64,
    pnl_trading_acum: f64,
    reval_colateral_acum: f64,
    flujo_externo_acum: f64,
}

#[derive(Debug)]
struct IntervaloCartera {
    activo: String,
    desde_ms: u64,
    hasta_ms: u64,
    fx_anterior: f64,
    pendiente: bool,
}

#[derive(Debug, Default)]
struct ConciliacionCartera {
    inicio_por_activo: HashMap<String, u64>,
    marcas: HashMap<String, u64>,
    intervalos: Vec<IntervaloCartera>,
    cobertura: Option<(u64, u64)>,
    incierta: bool,
}

impl ConciliacionCartera {
    fn tiene_pendientes(&self) -> bool {
        self.incierta || self.intervalos.iter().any(|i| i.pendiente)
    }
}

#[derive(Debug, Default)]
struct Diagnostico {
    /// (fuente, motivo) → rechazos desde la última toma.
    rechazos: HashMap<(&'static str, &'static str), u64>,
    ultimo: Option<String>,
}

#[derive(Debug)]
struct ReferenciaWallet {
    total: f64,
    por_activo: HashMap<String, f64>,
}

#[derive(Debug, Default)]
struct Estado {
    era: u64,
    /// V4E (P1-c): sesión OMS de la era (generación de `SessionToken`). Una
    /// lectura de otra sesión se rechaza ([`Rechazo::OtraSesion`]).
    sesion: u64,
    /// Cambios registrados (observaciones aceptadas, cortes, anclajes).
    generacion: u64,
    /// V4B: número del socket del stream vigente.
    socket: u64,
    /// V4B: `false` entre la pérdida del socket y la apertura del siguiente.
    socket_cerrado: bool,
    /// V4B: generación del último anclaje. Una REST sólo suelta el veto con
    /// ticket de generación igual o mayor.
    ancla: u64,
    ultimo_aviso_margen: Option<u64>,
    fotos_margen_pendientes: u8,
    saldo: Option<f64>,
    marca_saldo: Option<u64>,
    ev_saldo: Evidencia,
    /// V4C: último saldo que el stream de esta era entregó, con su `T` y su
    /// `E`, sólo mientras su orden sea demostrable (ver
    /// [`Estado::registrar_saldo_stream`]). Una REST con esa misma `T` y otro
    /// valor puede ser una foto atrasada: no cierra un empate ni suelta el veto.
    ultimo_saldo_stream: Option<(u64, Option<u64>, f64)>,
    /// V4E (INV-7): saldos que el stream entregó con la misma `T` que
    /// `ultimo_saldo_stream`, con su `E`, y que se rechazaron por contradicción
    /// (evidencia pendiente). No son testigo: sólo dejan que la REST posterior
    /// arbitre a favor de uno de ellos (contrato V4B y F2 de V4C). Se vacían
    /// cuando cambia el último saldo aceptado.
    candidatos_stream: Vec<(Option<u64>, f64)>,
    /// V4C (F2): generación en que se aceptó el último evento del stream. Una
    /// REST sólo puede soltar el veto o cerrar un empate con un ticket
    /// posterior (pedida después de ese evento).
    ultimo_evento: Option<u64>,
    /// V4D (P1-b): la última REST aceptada trajo el rechazo 3a
    /// ([`LecturaCuenta::rechazo_arranque`]). Veta las entradas hasta una REST
    /// sin rechazo o un saldo positivo aplicado (el 3a exige saldo cero).
    rechazo_3a: bool,
    /// La siembra del relevo F1 se resuelve una vez en la era nueva.
    relevo_f1_pendiente: bool,
    /// Posiciones abiertas observadas: (cantidad, PnL no realizado).
    abiertas: HashMap<ClavePosicion, (f64, f64)>,
    /// Marca de cada posición observada (abierta o cerrada).
    marcas_pos: HashMap<ClavePosicion, Option<u64>>,
    ev_pos: HashMap<ClavePosicion, Evidencia>,
    completa: bool,
    /// Mientras la equity está incompleta: la última completa (techo).
    techo: Option<f64>,
    /// Equity de la era anterior (sólo para el freno, nunca para entradas).
    anterior: Option<f64>,
    /// Por qué está incompleta (diagnóstico).
    motivo: Option<&'static str>,
    diag: Diagnostico,
    // ---- CARTERA-2a (F1 sombra): estado por activo. Nunca alimenta el
    // plano operativo (saldo, equity USDT, veto, freno, sizing).
    /// Cache por activo: (activo → fila de saldo). El stream sólo trae en
    /// `B[]` los activos que cambiaron: un activo ausente CONSERVA su cache;
    /// el REST completo sí actualiza y cierra (un activo ausente se retira).
    saldos_activo: HashMap<String, FilaSaldoActivo>,
    uso_cartera: Option<DatosUsoCartera>,
    corte_rest_uso: u64,
    barrera_arranque_uso: u64,
    corte_stream_uso: u64,
    uso_corte_indeterminado: bool,
    posiciones_cerradas_uso: HashMap<ClavePosicion, u64>,
    uso_pendiente_rest: bool,
    cargos_nativos_pendientes: HashMap<ClaveCargoNativo, CargoNativo>,
    /// Posiciones de la cartera por (símbolo, positionSide), con su margen.
    posiciones_cartera: HashMap<ClavePosicion, FilaPosicionCartera>,
    /// La última evidencia de posiciones fue parcial o inválida.
    cartera_evidencia_incompleta: bool,
    /// Última EQUITY_CARTERA completa (techo; sólo baja con pérdidas
    /// observables mientras la evidencia esté incompleta).
    techo_cartera: Option<f64>,
    /// CARTERA-2c: activo → `valor_usdt` de la última observación
    /// COMPLETA. Conserva la cota de los activos que pierden precio
    /// fresco; se reemplaza entero al cerrar cada completa.
    valores_ultima_completa: HashMap<String, f64>,
    /// Wallet valorado en el mismo corte que el techo F2, si su total es finito.
    referencia_wallet: Option<ReferenciaWallet>,
    // ---- CARTERA-2b (F1 sombra): resinc acoplada y atribución ----
    /// El socket privado se cortó o reconectó: la cartera queda INCOMPLETA
    /// (con su techo) hasta la lectura acoplada account + assetIndex.
    cartera_corte: bool,
    cartera_v5: bool,
    cartera_relevo: bool,
    pico_completo_v5: Option<f64>,
    revision_cartera: u64,
    orden_sombra_f1: u64,
    orden_solicitud_rest_v5: u64,
    orden_respuesta_rest_v5: u64,
    margen_rest_v5: Option<MargenRestV5>,
    /// Acumuladores y última completa de la atribución sombra.
    cartera_atrib: Option<AtribucionCartera>,
    cartera_conciliacion: ConciliacionCartera,
    /// Flujos externos registrados pendientes del siguiente paso completo.
    cartera_flujos: Vec<FlujoExternoCartera>,
    /// `tranId` ya contados (un repetido no cuenta dos veces).
    cartera_tranids: HashSet<String>,
}

/// Muestra agregada en USD del modo multiactivo y ticket de la peticion.
#[derive(Debug)]
pub(crate) struct MargenRestV5 {
    pub(crate) ticket: Ticket,
    pub(crate) sesion: u64,
    /// None indica una respuesta de cuenta mas nueva sin unidad acreditada.
    pub(crate) total_usd: Option<f64>,
    pub(crate) marca_ms: u64,
    pub(crate) recibido: std::time::Instant,
}

impl Estado {
    fn equity_cruda(&self) -> Option<f64> {
        let s = self.saldo?;
        let e = s + self.abiertas.values().map(|(_, u)| *u).sum::<f64>();
        Some(if e.is_finite() { e.max(0.0) } else { s })
    }

    fn observacion(&self) -> Option<Observacion> {
        let saldo = self.saldo?;
        let mut equity = self.equity_cruda()?;
        if !self.completa {
            if let Some(t) = self.techo {
                equity = equity.min(t);
            }
        }
        Some(Observacion { saldo, equity })
    }

    /// V4D (P1-b): el cero del caso 3a (USDT en cero con fondos en otro
    /// activo o modo multi-activo) también veta. El cero llega igual al freno
    /// (la observación no cambia).
    fn veta_entradas(&self) -> bool {
        self.necesita_lectura() || self.rechazo_3a
    }

    /// Sin saldo observado en la era o con la equity incompleta: hace falta
    /// una REST (el caso 3a no la pide: es un dato completo).
    fn necesita_lectura(&self) -> bool {
        self.saldo.is_none() || !self.completa || self.fotos_margen_pendientes > 0
    }

    fn foto_de_margen(&mut self, holgada: bool) {
        if self.fotos_margen_pendientes > 0 {
            self.fotos_margen_pendientes = if holgada {
                self.fotos_margen_pendientes - 1
            } else {
                2
            };
        }
    }

    fn motivo_veto(&self) -> Option<&'static str> {
        if self.fotos_margen_pendientes > 0 {
            Some("EsperandoHolgura")
        } else if self.saldo.is_none() {
            Some("SinSaldo")
        } else if self.completa && self.rechazo_3a {
            Some("RechazoArranque")
        } else if !self.completa {
            Some(self.motivo.unwrap_or("Incompleta"))
        } else {
            None
        }
    }

    /// Deja la equity incompleta con techo en la equity actual.
    fn incompleta(&mut self, motivo: &'static str) {
        self.foto_de_margen(false);
        let actual = self.observacion().map(|o| o.equity);
        self.techo = match (self.techo, actual) {
            (Some(t), Some(a)) => Some(t.min(a)),
            (t, a) => t.or(a),
        };
        self.completa = false;
        self.motivo = Some(motivo);
    }

    /// V4B: incompleta y anclaje nuevo; devuelve la generación del anclaje.
    fn anclar(&mut self, motivo: &'static str) -> u64 {
        self.incompleta(motivo);
        self.generacion += 1;
        self.ancla = self.generacion;
        self.ancla
    }

    fn registrar(&mut self, fuente: &'static str, t: Option<u64>, e: Option<u64>, r: &Rechazo) {
        *self.diag.rechazos.entry((fuente, r.motivo())).or_insert(0) += 1;
        let marca = |x: Option<u64>| x.map_or_else(|| "N/D".to_string(), |v| v.to_string());
        self.diag.ultimo = Some(format!(
            "fuente={fuente} T={} E={} motivo={}: {r}",
            marca(t),
            marca(e),
            r.motivo()
        ));
    }

    /// V4C: registra el saldo `s` que entregó el stream con `T = t` y `E =
    /// hora`. `aceptado`: el puente lo aplicó o lo confirmó como igual;
    /// si no, fue una contradicción. Con la misma `T` sólo avanza con `E`
    /// mayor (la hora de evento de Binance, que una reemisión conserva); con
    /// `E` igual u omitida y otro valor no hay orden y se olvida (arbitra la
    /// REST con ticket posterior, como en V4B); con `E` menor (una reemisión
    /// vieja) no cambia nada.
    ///
    /// V4E (INV-7): un saldo RECHAZADO nunca reemplaza ni borra el último
    /// aceptado (antes, con la misma `T` y `E` igual u omitida, lo borraba y una
    /// foto atrasada con esa `T` volvía a cerrar el empate). Si trae la misma
    /// `T` que el último aceptado y otro valor, queda como candidato aparte.
    fn registrar_saldo_stream(&mut self, t: Option<u64>, hora: Option<u64>, s: f64, aceptado: bool) {
        let Some(t) = t else { return };
        if !aceptado {
            if let Some((ts, es, vs)) = self.ultimo_saldo_stream {
                // Una reemisión vieja (`E` menor que la del aceptado) no cuenta.
                let vieja = matches!((hora, es), (Some(h), Some(p)) if h < p);
                let repetido = self.candidatos_stream.iter().any(|&(e, c)| e == hora && mismo_saldo(c, s));
                if ts == t && !vieja && !mismo_saldo(vs, s) && !repetido {
                    self.candidatos_stream.push((hora, s));
                }
            }
            return;
        }
        let antes = self.ultimo_saldo_stream;
        match self.ultimo_saldo_stream {
            Some((ts, _, _)) if ts > t => {}
            Some((ts, es, vs)) if ts == t => match (hora, es) {
                (Some(h), Some(p)) if h > p => self.ultimo_saldo_stream = Some((t, hora, s)),
                (Some(h), Some(p)) if h < p => {}
                _ if mismo_saldo(vs, s) => {}
                _ => self.ultimo_saldo_stream = Some((t, hora.or(es), s)),
            },
            _ => self.ultimo_saldo_stream = Some((t, hora, s)),
        }
        let cambio = match (antes, self.ultimo_saldo_stream) {
            (Some((ta, _, va)), Some((tn, _, vn))) => ta != tn || !mismo_saldo(va, vn),
            _ => true,
        };
        if cambio {
            self.candidatos_stream.clear();
        }
    }

    /// V4E (INV-7): `s` es uno de los saldos que el stream entregó con la `T`
    /// del último aceptado y que pueden ser el último: los de la `E` mayor vista
    /// para esa `T` (el aceptado o un candidato rechazado) y los que no traen
    /// `E` (sin orden frente a los demás). Un saldo de una `E` anterior es una
    /// foto atrasada.
    fn saldo_del_stream_en_esa_marca(&self, s: f64) -> bool {
        let Some((_, es, vs)) = self.ultimo_saldo_stream else {
            return false;
        };
        let mayor = self.candidatos_stream.iter().filter_map(|&(e, _)| e).chain(es).max();
        let vale = |e: Option<u64>, v: f64| mismo_saldo(v, s) && (e.is_none() || e == mayor);
        vale(es, vs) || self.candidatos_stream.iter().any(|&(e, v)| vale(e, v))
    }

    /// V4C (F3): ante una contradicción, el techo del freno baja a la equity
    /// con el saldo menor y, por posición, el PnL no realizado menor entre lo
    /// vigente y lo que trae la lectura rechazada (`filas`; `completa`: una
    /// posición abierta que no viene se toma por cerrada). Una fila inválida
    /// no aporta. Sólo baja el techo: no escribe saldo, cantidad ni marcas.
    fn bajar_techo_en_conflicto(&mut self, saldo: Option<f64>, filas: &[(ClavePosicion, DatoPosicion)], completa: bool) {
        let Some(s) = (match (self.saldo, saldo) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }) else {
            return;
        };
        let vigente = |c: &ClavePosicion| self.abiertas.get(c).map(|(_, u)| *u).filter(|u| u.is_finite());
        let mut upnl = 0.0;
        for (clave, u) in &self.abiertas {
            if !u.1.is_finite() {
                continue;
            }
            let otra = match filas.iter().find(|(c, _)| c == clave).map(|(_, d)| d) {
                Some(DatoPosicion::Abierta { upnl, .. }) if upnl.is_finite() => *upnl,
                Some(DatoPosicion::Cerrada) => 0.0,
                None if completa => 0.0,
                _ => u.1,
            };
            upnl += u.1.min(otra);
        }
        for (clave, dato) in filas {
            if let (DatoPosicion::Abierta { upnl: u, .. }, None) = (dato, vigente(clave)) {
                if u.is_finite() && !self.abiertas.contains_key(clave) {
                    upnl += u.min(0.0);
                }
            }
        }
        let cota = (s + upnl).max(0.0);
        if cota.is_finite() {
            self.techo = Some(self.techo.map_or(cota, |t| t.min(cota)));
        }
    }

    fn evidencia_pos(&self, clave: &ClavePosicion) -> Evidencia {
        self.ev_pos.get(clave).copied().unwrap_or_default()
    }

    /// Veredicto de una posición contra lo observado.
    fn decidir_posicion(
        &self,
        clave: &ClavePosicion,
        dato: &DatoPosicion,
        t: Option<u64>,
        empate: Empate,
    ) -> Result<Veredicto, Rechazo> {
        let observado = self.marcas_pos.contains_key(clave) || self.abiertas.contains_key(clave);
        let igual = match (dato, self.abiertas.get(clave)) {
            (DatoPosicion::Abierta { cantidad, .. }, Some((c, _))) => mismo_saldo(*cantidad, *c),
            (DatoPosicion::Cerrada, None) => observado,
            _ => false,
        };
        let marca = self.marcas_pos.get(clave).copied().flatten();
        decidir(|| format!("posición {} {}", clave.0, clave.1), observado, igual, t, marca, empate)
    }

    /// Aplica según el veredicto. Un `Igual` sólo confirma la cantidad salvo
    /// que el dato sea posterior a la evidencia vigente: marca vigente
    /// ausente, o la misma marca con orden verificable (`posterior`). Así una
    /// fila con marca más vieja, un repetido tras reconectar o una foto
    /// pedida antes de la evidencia no pisan el PnL no realizado más nuevo.
    ///
    /// V4C (F3): en ese caso, si NO hay orden demostrable entre las dos
    /// lecturas del PnL no realizado (`anterior_demostrable == false`; p. ej.
    /// la fila REST trae la marca del último cambio de cantidad, o la marca
    /// la puso la otra fuente), el freno ve la MENOR de las dos: las pérdidas
    /// pasan, las ganancias esperan a una lectura con orden. Si la lectura es
    /// demostrablemente anterior (mismo socket, `E` o `T` menor), se descarta.
    #[allow(clippy::too_many_arguments)]
    fn aplicar_posicion_con(
        &mut self,
        clave: &ClavePosicion,
        dato: &DatoPosicion,
        t: Option<u64>,
        v: &Veredicto,
        posterior: bool,
        anterior_demostrable: bool,
        origen: Option<Origen>,
    ) {
        let marca = self.marcas_pos.get(clave).copied().flatten();
        if matches!(v, Veredicto::Igual) && marca.is_some() && (t < marca || (t == marca && !posterior)) {
            if !anterior_demostrable {
                if let (DatoPosicion::Abierta { upnl, .. }, Some(a)) = (dato, self.abiertas.get_mut(clave)) {
                    if upnl.is_finite() && (*upnl < a.1 || !a.1.is_finite()) {
                        a.1 = *upnl;
                    }
                }
            }
            return;
        }
        if matches!(dato, DatoPosicion::Invalida) {
            return;
        }
        self.aplicar_posicion(clave, dato, t);
        let g = self.generacion;
        let ev = self.ev_pos.entry(clave.clone()).or_default();
        ev.generacion = g;
        if matches!(v, Veredicto::Aplicar) {
            ev.empate_desde = None;
            if t.is_some() {
                ev.origen = origen;
            }
        }
    }

    fn aplicar_posicion(&mut self, clave: &ClavePosicion, dato: &DatoPosicion, t: Option<u64>) {
        match dato {
            DatoPosicion::Abierta { cantidad, upnl } => {
                let cantidad = if cantidad.is_finite() {
                    *cantidad
                } else {
                    self.abiertas.get(clave).map_or(f64::NAN, |(c, _)| *c)
                };
                self.abiertas.insert(clave.clone(), (cantidad, *upnl));
            }
            DatoPosicion::Cerrada => {
                self.abiertas.remove(clave);
            }
            DatoPosicion::Invalida => return,
        }
        let previa = self.marcas_pos.get(clave).copied().flatten();
        self.marcas_pos.insert(clave.clone(), maxima(previa, t));
    }
}

/// Lo que el host escribe cada 60 s (solo medida).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DiagnosticoPuente {
    pub veta: bool,
    /// Por qué veta ahora (`SinSaldo`, `Reconexion`, `PerdidaSocket`,
    /// `Contradiccion`, `SinOrden`, `EvidenciaInvalida`, `EventoIlegible`).
    pub motivo_veto: Option<&'static str>,
    /// Rechazos desde la última toma: (fuente, motivo, cuántos), ordenados.
    pub rechazos: Vec<(&'static str, &'static str, u64)>,
    /// El último rechazo, con fuente, `T`, `E` y motivo.
    pub ultimo_rechazo: Option<String>,
}

type Observador = Box<dyn Fn(bool) + Send + Sync>;
type Publicador = Box<dyn Fn(&Publicacion) -> bool + Send + Sync>;
type PublicadorRelevoF1 = Box<dyn Fn(Ticket, Observacion, bool) -> bool + Send + Sync>;
/// V4F (P1-c): la generación vigente del `SessionToken` del OMS.
type Testigo = Box<dyn Fn() -> u64 + Send + Sync>;
type TestigoCierreV5 = Box<dyn Fn() -> Option<u64> + Send + Sync>;

/// V4E (P1-b, INV-5): lo que el puente entrega a su publicador tras cada
/// cambio, bajo su mutex.
///
/// Contrato del publicador (el host): con `veta`, alzar el veto. Sin `veta` y
/// con `saldo`, es el ALZA: publicar ese saldo dimensionable y DESPUÉS, en la
/// misma llamada, soltar el veto (`Release`); devolver `true` sólo si lo soltó
/// (p. ej. `false` si la sesión OMS ya no es `sesion`: el veto sigue y el
/// puente vuelve a ofrecer el alza en el cambio siguiente). Sin `veta` y sin
/// `saldo`, el veto ya estaba suelto. V4G (INV-B): sin `veta`, `vigente` trae
/// siempre el saldo aceptado y su marca, y el publicador lo entrega al saldo
/// dimensionable en esta misma llamada (o veta si no puede). No debe reentrar
/// en el puente.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Publicacion {
    pub era: u64,
    /// Sesión OMS de la era (P1-c): el publicador sólo publica en ella.
    pub sesion: u64,
    pub veta: bool,
    /// `Some` sólo en el alza.
    pub saldo: Option<f64>,
    /// V4G (INV-B): el saldo aceptado vigente de la era y su marca del exchange, en CADA cambio
    /// en que el puente no veta (también con la admisión ya abierta). El publicador lo entrega al
    /// dimensionable en este mismo paso; si no puede (otra sesión OMS), veta y devuelve `false`,
    /// y el puente lo vuelve a ofrecer en el cambio siguiente.
    pub vigente: Option<(f64, Option<u64>)>,
}

#[path = "puente_cuenta/sombra_f1.rs"]
mod sombra_f1;
pub use sombra_f1::{CambioCarteraF1, DatoCarteraF1, LibroCarteraF1, RevisionCarteraF1};

/// El puente. Un solo `Mutex`: las decisiones de REST y del stream se
/// serializan, y lo publicado sale de la misma sección crítica.
pub struct PuenteCuenta {
    estado: Mutex<Estado>,
    sombra_f1: OnceLock<Box<dyn Fn(CambioCarteraF1) + Send + Sync>>,
    veto_cartera: OnceLock<Box<dyn Fn() + Send + Sync>>,
    uso_cartera_activo: AtomicBool,
    /// V4E: observador de SOLO veto. Recibe `true` en cada cambio en que el
    /// puente veta y nunca `false`: soltar el veto exige publicar antes el
    /// saldo dimensionable (INV-5), y este observador no lo publica.
    veto: OnceLock<Observador>,
    /// V4E (P1-b): el publicador del saldo dimensionable y del veto.
    publicador: OnceLock<Publicador>,
    publicador_relevo_f1: OnceLock<PublicadorRelevoF1>,
    /// V4F (P1-c): testigo de la sesión OMS vigente. Se consulta bajo el mutex
    /// del puente, en el mismo paso que cada escritura ([`Self::vigente`]).
    testigo: OnceLock<Testigo>,
    testigo_cierre_v5: OnceLock<TestigoCierreV5>,
    catalogo_cartera_v5:
        OnceLock<Weak<Mutex<::execution_engine::colateral_index::CatalogoColateral>>>,
    /// V4E: el publicador soltó el veto en su última llamada (sólo se escribe
    /// bajo el mutex de `estado`).
    admitido: AtomicBool,
    /// CAPITAL-UNICO V4J (punto 5): (cuenta de la era vigente, cuenta anunciada
    /// para la era siguiente). Una era de OTRA cuenta no hereda la equity
    /// anterior para el freno. Candado propio (se toma después de `estado`).
    cuentas: Mutex<(Option<u64>, Option<u64>)>,
    observadores_cartera_retirados: AtomicBool,
    /// V4J (punto 5): observador de la equity del freno (la de esta era o la conservada de la
    /// anterior de la MISMA cuenta), llamado bajo el mutex en cada cambio: el host publica la
    /// magnitud del freno y su pico en el mismo paso que el puente la acepta.
    freno: OnceLock<Box<dyn Fn(Option<f64>) + Send + Sync>>,
}

impl std::fmt::Debug for PuenteCuenta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PuenteCuenta").field("estado", &*self.estado()).finish_non_exhaustive()
    }
}

impl Default for PuenteCuenta {
    fn default() -> Self {
        Self::new()
    }
}

impl PuenteCuenta {
    /// Era 1 de la sesión OMS 0, sin saldo observado: veta entradas hasta la
    /// primera lectura.
    pub fn new() -> Self {
        Self::con_sesion(0)
    }

    /// V4E (P1-c): era 1 ligada a la sesión OMS `sesion` (la generación del
    /// `SessionToken` vigente al arrancar).
    pub fn con_sesion(sesion: u64) -> Self {
        Self {
            estado: Mutex::new(Estado {
                era: 1,
                sesion,
                completa: false,
                ..Estado::default()
            }),
            sombra_f1: OnceLock::new(),
            veto: OnceLock::new(),
            veto_cartera: OnceLock::new(),
            uso_cartera_activo: AtomicBool::new(false),
            publicador: OnceLock::new(),
            publicador_relevo_f1: OnceLock::new(),
            testigo: OnceLock::new(),
            testigo_cierre_v5: OnceLock::new(),
            catalogo_cartera_v5: OnceLock::new(),
            admitido: AtomicBool::new(false),
            cuentas: Mutex::new((None, None)),
            observadores_cartera_retirados: AtomicBool::new(false),
            freno: OnceLock::new(),
        }
    }

    /// V4J (punto 5): vincula el observador de la equity del freno (solo el primero vale). Se
    /// llama en seguida con el estado actual y despues en cada cambio, bajo el mutex del puente.
    pub fn vincular_freno(&self, f: impl Fn(Option<f64>) + Send + Sync + 'static) {
        let e = self.estado();
        if self.freno.set(Box::new(f)).is_ok() {
            if let Some(f) = self.freno.get() {
                f(e.observacion().map(|o| o.equity).or(e.anterior));
            }
        }
    }

    /// V4J (punto 5): corre `f` con la equity del freno bajo el mutex del puente: lo que `f`
    /// lea y escriba (la magnitud y el pico del ambito) queda serializado con el relevo y con
    /// cada observacion aceptada. `f` no debe reentrar en el puente.
    pub fn con_equity_del_freno<R>(&self, f: impl FnOnce(Option<f64>) -> R) -> R {
        let e = self.estado();
        f(e.observacion().map(|o| o.equity).or(e.anterior))
    }

    /// CAPITAL-UNICO V4J (punto 5): la cuenta (identidad de venue y clave
    /// pública, la misma que fija el libro) de la era que abra el próximo relevo,
    /// o de la era vigente si aún no tiene. El host la anuncia al arrancar y
    /// dentro del relevo (no toma el mutex de `estado`: se puede llamar desde el
    /// cierre de [`relevar_sesion`](Self::relevar_sesion)).
    pub fn anunciar_cuenta(&self, cuenta: u64) {
        let mut c = self.cuentas.lock().unwrap_or_else(|p| p.into_inner());
        c.1 = Some(cuenta);
        if c.0.is_none() {
            c.0 = Some(cuenta);
        }
    }

    fn estado(&self) -> std::sync::MutexGuard<'_, Estado> {
        self.estado.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// V4F (P1-c): EL punto por el que pasa toda escritura del puente (saldo,
    /// equity del freno, posiciones, veto, socket, generación) y toda
    /// publicación al espejo con [`con_era_vigente`](Self::con_era_vigente).
    /// Se llama con el mutex tomado y la escritura sigue en esa misma sección
    /// crítica: entre comprobar y escribir no hay hueco.
    ///
    /// - `era` debe ser la vigente (`OtraEra`).
    /// - Con testigo vinculado, la sesión OMS vigente debe ser la de la era
    ///   (`OtraSesion { sesion: la de la era, vigente: la del OMS }`). Es la
    ///   ventana entre el relevo del OMS y el cambio de era: ahí nada de la
    ///   sesión anterior escribe. El host la cierra además con
    ///   [`relevar_sesion`](Self::relevar_sesion); el testigo cubre cualquier
    ///   otro relevo.
    fn vigente(&self, e: &Estado, era: u64) -> Result<(), Rechazo> {
        if era != e.era {
            return Err(Rechazo::OtraEra);
        }
        match self.testigo.get() {
            Some(testigo) => {
                let oms = testigo();
                if oms == e.sesion {
                    Ok(())
                } else {
                    Err(Rechazo::OtraSesion {
                        sesion: e.sesion,
                        vigente: oms,
                    })
                }
            }
            None => Ok(()),
        }
    }

    /// V4F (P1-c): vincula el testigo de la sesión OMS (la generación del
    /// `SessionToken` vigente). Corre bajo el mutex del puente (orden de
    /// candados: puente y después la sesión OMS, el mismo del publicador) y no
    /// debe reentrar en él. Sólo el primero vale.
    pub fn vincular_testigo_de_sesion(&self, f: impl Fn() -> u64 + Send + Sync + 'static) {
        let _e = self.estado();
        let _ = self.testigo.set(Box::new(f));
    }

    /// V4F (P1-c): relevo de la sesión OMS y era nueva del puente en un solo
    /// paso, bajo el mutex del puente. `relevo` publica el ejecutor nuevo (en el
    /// host, `OmsSession::paso_transicion`) y devuelve la generación publicada,
    /// o `None` si no publicó. Con `Some(sesion)`, sin soltar el mutex, se abre
    /// la era de esa sesión y nace sin socket privado (como
    /// [`sin_socket`](Self::sin_socket)). Ninguna lectura ni evento de la sesión
    /// anterior se cuela entre el relevo y el cambio de era: espera al mutex y
    /// después encuentra otra era. Devuelve lo de `relevo` y la era nueva.
    /// `relevo` no debe reentrar en el puente.
    pub fn relevar_sesion<R>(&self, relevo: impl FnOnce() -> (R, Option<u64>)) -> (R, Option<u64>) {
        let mut e = self.estado();
        let (r, sesion) = relevo();
        let era = sesion.map(|sesion| {
            let era = self.abrir_era(&mut e, sesion);
            e.relevo_f1_pendiente = self.publicador_relevo_f1.get().is_some();
            self.cerrar_socket(&mut e, "SinSocket");
            self.notificar(&e);
            era
        });
        (r, era)
    }

    fn cerrar_socket(&self, e: &mut Estado, motivo: &'static str) {
        e.socket += 1;
        e.socket_cerrado = true;
        // CARTERA-2b: el corte pudo perder B[]/P[] de la cartera; queda
        // INCOMPLETA hasta la resinc acoplada account + assetIndex.
        e.cartera_corte = true;
        self.cambio_de_cartera(e);
        e.anclar(motivo);
        self.publicar_sombra_f1(e, || match motivo {
            "SinSocket" => DatoCarteraF1::SinSocket,
            _ => DatoCarteraF1::Corte,
        });
    }

    /// El host F1 conserva los efectos del relevo bajo el mismo candado que
    /// la observación y la era. El publicador no debe reentrar en el puente.
    pub fn vincular_relevo_f1(
        &self,
        publicar: impl Fn(Ticket, Observacion, bool) -> bool + Send + Sync + 'static,
    ) {
        let _e = self.estado();
        let _ = self.publicador_relevo_f1.set(Box::new(publicar));
    }

    fn completar_relevo_f1(&self, e: &mut Estado) {
        if !e.relevo_f1_pendiente {
            return;
        }
        if let (Some(publicar), Some(obs)) = (self.publicador_relevo_f1.get(), e.observacion()) {
            if publicar(Self::ticket_bajo(e), obs, e.rechazo_3a) {
                e.relevo_f1_pendiente = false;
            }
        }
    }

    fn notificar(&self, e: &Estado) {
        // V4J (punto 5): la equity del freno se publica en el mismo paso (antes del saldo).
        if let Some(f) = self.freno.get() {
            f(e.observacion().map(|o| o.equity).or(e.anterior));
        }
        let veta = e.veta_entradas();
        if veta {
            if let Some(f) = self.veto.get() {
                f(true);
            }
        }
        let Some(publicar) = self.publicador.get() else {
            return;
        };
        let alza = !veta && !self.admitido.load(Ordering::Relaxed);
        let admite = publicar(&Publicacion {
            era: e.era,
            sesion: e.sesion,
            veta,
            saldo: if alza { e.saldo } else { None },
            vigente: if veta { None } else { e.saldo.map(|s| (s, e.marca_saldo)) },
        });
        self.admitido.store(!veta && admite, Ordering::Relaxed);
    }

    /// V4E: vincula un observador de SOLO veto. Se llama en seguida si el
    /// puente veta, y después en cada cambio en que vete, bajo el mutex del
    /// puente. Nunca recibe `false` (ver [`Publicacion`]). Sólo el primero vale.
    pub fn vincular_veto(&self, f: impl Fn(bool) + Send + Sync + 'static) {
        let e = self.estado();
        if self.veto.set(Box::new(f)).is_ok() && e.veta_entradas() {
            if let Some(f) = self.veto.get() {
                f(true);
            }
        }
    }

    /// V4E (P1-b, INV-5): vincula el publicador del saldo dimensionable y del
    /// veto (contrato en [`Publicacion`]). Se llama en seguida con el estado
    /// actual y después tras cada cambio, bajo el mutex del puente. Sólo el
    /// primero vale.
    pub fn vincular_publicador(&self, f: impl Fn(&Publicacion) -> bool + Send + Sync + 'static) {
        let e = self.estado();
        if self.publicador.set(Box::new(f)).is_ok() {
            self.admitido.store(false, Ordering::Relaxed);
            self.notificar(&e);
        }
    }

    /// V4E (P1-c): sesión OMS de la era vigente.
    pub fn sesion(&self) -> u64 {
        self.estado().sesion
    }

    /// Era vigente (la del streamer que la reciba).
    pub fn era(&self) -> u64 {
        self.estado().era
    }

    /// V4B: número del socket del stream vigente.
    pub fn socket(&self) -> u64 {
        self.estado().socket
    }

    /// Sesión de cuenta nueva (transición): el saldo queda sin observar, la
    /// equity incompleta y las entradas vetadas hasta una lectura aceptada de
    /// esta era. Lo que llegue con otra era se rechaza. La equity de la era
    /// anterior queda sólo como evidencia para el freno. Devuelve la era nueva.
    ///
    /// V4E (P1-c): la era nueva es de la sesión OMS siguiente (la que publica
    /// `replace_executor`: generación + 1). El host usa
    /// [`nueva_era_de_sesion`](Self::nueva_era_de_sesion) con la generación
    /// publicada.
    pub fn nueva_era(&self) -> u64 {
        let mut e = self.estado();
        let sesion = e.sesion + 1;
        self.abrir_era(&mut e, sesion)
    }

    /// V4E (P1-c): como [`nueva_era`](Self::nueva_era), ligada a la sesión OMS
    /// `sesion` (la generación de `ResultadoTransicion::Publicada`).
    pub fn nueva_era_de_sesion(&self, sesion: u64) -> u64 {
        let mut e = self.estado();
        self.abrir_era(&mut e, sesion)
    }

    fn abrir_era(&self, e: &mut Estado, sesion: u64) -> u64 {
        let era = e.era + 1;
        // V4J (punto 5): la equity de la era anterior solo vale como evidencia
        // conservada para el freno de la MISMA cuenta.
        let (misma_cuenta, misma_cuenta_acreditada) = {
            let mut c = self.cuentas.lock().unwrap_or_else(|p| p.into_inner());
            let misma = c.0.is_none() || c.1.is_none() || c.0 == c.1;
            let acreditada = c.0.is_some() && c.0 == c.1;
            if c.1.is_some() {
                c.0 = c.1;
            }
            (misma, acreditada)
        };
        let anterior = if misma_cuenta {
            e.observacion().map(|o| o.equity).or(e.anterior)
        } else {
            None
        };
        let cartera_v5 = e.cartera_v5;
        let conservar_cartera = cartera_v5 && misma_cuenta_acreditada;
        let techo_cartera = e.techo_cartera.filter(|_| conservar_cartera);
        let pico_completo_v5 = e.pico_completo_v5.filter(|_| conservar_cartera);
        let corte_rest_uso = if conservar_cartera {
            e.corte_rest_uso
        } else {
            0
        };
        let barrera_arranque_uso = if conservar_cartera {
            e.barrera_arranque_uso
        } else {
            0
        };
        let corte_stream_uso = if conservar_cartera {
            e.corte_stream_uso
        } else {
            0
        };
        let uso_corte_indeterminado = conservar_cartera && e.uso_corte_indeterminado;
        let conservar_filas = conservar_cartera && self.uso_cartera_activo.load(Ordering::Acquire);
        // En la misma cuenta, la elegibilidad sirve para valorar las filas
        // conservadas. El disponible y su corte deben acreditarse en la era nueva.
        let uso_cartera = if conservar_filas {
            e.uso_cartera.take().map(|previo| DatosUsoCartera {
                elegibilidad: previo.elegibilidad,
                disponible: None,
                total: None,
                solicitado: previo.solicitado,
                corte_margen_ms: 0,
            })
        } else {
            None
        };
        let (saldos_activo, posiciones_cartera) = if conservar_filas {
            (
                std::mem::take(&mut e.saldos_activo),
                std::mem::take(&mut e.posiciones_cartera),
            )
        } else {
            (HashMap::new(), HashMap::new())
        };
        let posiciones_cerradas_uso = if conservar_cartera {
            std::mem::take(&mut e.posiciones_cerradas_uso)
        } else {
            HashMap::new()
        };
        let valores_ultima_completa = if conservar_cartera {
            std::mem::take(&mut e.valores_ultima_completa)
        } else {
            HashMap::new()
        };
        let referencia_wallet = e.referencia_wallet.take().filter(|_| conservar_cartera);
        let cargos_nativos_pendientes = if conservar_cartera {
            std::mem::take(&mut e.cargos_nativos_pendientes)
        } else {
            HashMap::new()
        };
        // El número de socket sigue subiendo: nada de la era anterior coincide.
        let socket = e.socket + 1;
        *e = Estado {
            era,
            sesion,
            socket,
            completa: false,
            anterior,
            ultimo_aviso_margen: e.ultimo_aviso_margen.filter(|_| misma_cuenta),
            fotos_margen_pendientes: if misma_cuenta && e.fotos_margen_pendientes > 0 {
                2
            } else {
                0
            },
            orden_sombra_f1: e.orden_sombra_f1,
            cartera_v5,
            cartera_relevo: conservar_cartera,
            cartera_corte: cartera_v5,
            techo_cartera,
            valores_ultima_completa,
            referencia_wallet,
            pico_completo_v5,
            corte_rest_uso,
            barrera_arranque_uso,
            corte_stream_uso,
            uso_corte_indeterminado,
            uso_cartera,
            uso_pendiente_rest: conservar_filas,
            saldos_activo,
            posiciones_cartera,
            posiciones_cerradas_uso,
            cargos_nativos_pendientes,
            ..Estado::default()
        };
        self.cambio_de_cartera(e);
        self.publicar_sombra_f1(e, || DatoCarteraF1::NuevaEra);
        self.notificar(e);
        era
    }

    /// Ticket de la era vigente: tomarlo ANTES de pedir la lectura.
    pub fn ticket(&self) -> Ticket {
        Self::ticket_bajo(&self.estado())
    }

    fn ticket_bajo(e: &Estado) -> Ticket {
        Ticket {
            era: e.era,
            sesion: e.sesion,
            socket: e.socket,
            generacion: e.generacion,
            revision_cartera: e.revision_cartera,
        }
    }

    pub(crate) fn iniciar_rest_cartera_v5(&self) -> (Ticket, u64) {
        let mut e = self.estado();
        e.orden_solicitud_rest_v5 = e.orden_solicitud_rest_v5.saturating_add(1);
        (Self::ticket_bajo(&e), e.orden_solicitud_rest_v5)
    }

    /// Ticket de `era`, si sigue vigente.
    pub fn ticket_de_era(&self, era: u64) -> Option<Ticket> {
        let e = self.estado();
        (e.era == era).then_some(Ticket {
            era,
            sesion: e.sesion,
            socket: e.socket,
            generacion: e.generacion,
            revision_cartera: e.revision_cartera,
        })
    }

    /// Corre `f` bajo el mutex del puente si `era` sigue vigente: ninguna
    /// transición se cuela entre la comprobación y la publicación.
    ///
    /// V4F (P1-c): con el mismo punto que las escrituras ([`Self::vigente`]):
    /// si la sesión OMS ya no es la de la era, `f` no corre (el espejo no se
    /// escribe con lo de la sesión anterior).
    pub fn con_era_vigente<R>(&self, era: u64, f: impl FnOnce(Option<Observacion>) -> R) -> Option<R> {
        let e = self.estado();
        self.vigente(&e, era).ok().map(|()| f(e.observacion()))
    }

    /// Lectura REST. Entera o nada: si un componente se rechaza, no cambia
    /// nada (salvo, en una contradicción, dejar el empate señalado y las
    /// entradas vetadas).
    ///
    /// V4E (P1-c): equivale a [`observar_rest_de_sesion`](Self::observar_rest_de_sesion)
    /// con la sesión del ticket (quien llama declara que el ejecutor es de esa
    /// sesión). Los caminos de producción usan la forma con testigo.
    pub fn observar_rest<L: FuenteRest + ?Sized>(
        &self,
        ticket: Ticket,
        lectura: &L,
    ) -> Result<Observacion, Rechazo> {
        self.observar_rest_de_sesion(ticket, ticket.sesion, lectura)
    }

    /// V4E (P1-c, INV-6): lectura REST hecha con el ejecutor de la sesión OMS
    /// `sesion` (la generación del `SessionToken` del que salió el ejecutor).
    /// Si no es la sesión de la era vigente, se rechaza bajo el mutex sin tocar
    /// nada ([`Rechazo::OtraSesion`]): ni autoriza ni publica.
    pub fn observar_rest_de_sesion<L: FuenteRest + ?Sized>(
        &self,
        ticket: Ticket,
        sesion: u64,
        lectura: &L,
    ) -> Result<Observacion, Rechazo> {
        self.observar_rest_de_sesion_con_ticket(ticket, sesion, lectura, false, false)
            .map(|(obs, _)| obs)
    }

    pub(crate) fn observar_rest_de_sesion_con_ticket<L: FuenteRest + ?Sized>(
        &self,
        ticket: Ticket,
        sesion: u64,
        lectura: &L,
        cuerpo_f1_completo: bool,
        margen_holgado: bool,
    ) -> Result<(Observacion, Option<Ticket>), Rechazo> {
        let l = lectura.lectura_cuenta();
        let mut e = self.estado();
        if ticket.era != e.era {
            return Err(Rechazo::OtraEra);
        }
        let fuente = "rest";
        if sesion != e.sesion || ticket.sesion != e.sesion {
            let r = Rechazo::OtraSesion {
                sesion,
                vigente: e.sesion,
            };
            e.registrar(fuente, l.tiempo_saldo_ms, None, &r);
            return Err(r);
        }
        // V4F (P1-c): el lote entero se decide aquí, con el testigo del OMS y
        // bajo el mismo mutex que lo escribe. Tras el relevo del OMS, una
        // lectura de la sesión anterior no toca saldo, equity, veto ni espejo.
        if let Err(r) = self.vigente(&e, ticket.era) {
            e.registrar(fuente, l.tiempo_saldo_ms, None, &r);
            return Err(r);
        }
        // V4B: una lectura pedida antes de un corte no cubre los eventos que
        // ese corte pudo perder.
        if ticket.socket != e.socket {
            let r = Rechazo::OtroSocket {
                socket: ticket.socket,
                vigente: e.socket,
            };
            e.registrar(fuente, l.tiempo_saldo_ms, None, &r);
            return Err(r);
        }
        // Puede soltar el veto y resolver un empate: ticket del socket abierto
        // y posterior al último anclaje.
        // V4C (F2): y pedida después del último evento aceptado del stream.
        let anclada = !e.socket_cerrado
            && ticket.generacion >= e.ancla
            && e.ultimo_evento.map_or(true, |g| ticket.generacion > g);
        // V4C (F3): las filas de esta lectura, para la cota del freno si se
        // rechaza.
        let filas: Vec<(ClavePosicion, DatoPosicion)> = l
            .posiciones
            .iter()
            .flatten()
            .map(|(c, p)| (c.clone(), p.dato))
            .collect();
        let completa_l = l.posiciones.is_some();
        // Contradicción de REST: se señala el empate del componente y se veta;
        // el freno ve el saldo menor y el PnL no realizado menor por posición.
        let contradiccion = |e: &mut Estado, r: Rechazo, pos: Option<&ClavePosicion>, t| {
            if matches!(r, Rechazo::Contradiccion { .. }) {
                let g = e.anclar("Contradiccion");
                match pos {
                    None => e.ev_saldo.empate_desde = Some(g),
                    Some(c) => e.ev_pos.entry(c.clone()).or_default().empate_desde = Some(g),
                }
                e.bajar_techo_en_conflicto(Some(l.saldo), &filas, completa_l);
                self.notificar(e);
            }
            e.registrar(fuente, t, None, &r);
            r
        };
        let saldo = match decidir(
            || "saldo".to_string(),
            e.saldo.is_some(),
            e.saldo.is_some_and(|s| mismo_saldo(s, l.saldo)),
            l.tiempo_saldo_ms,
            e.marca_saldo,
            e.ev_saldo.empate_rest(&ticket, anclada),
        ) {
            Ok(v) => v,
            Err(r) => return Err(contradiccion(&mut *e, r, None, l.tiempo_saldo_ms)),
        };
        // V4C (riesgo de F2): con la misma `T` que el último saldo del stream y
        // otro valor, no hay forma de saber si la foto es posterior o una foto
        // atrasada (el saldo intermedio entre dos fills de esa `T`). No se
        // aplica, no cierra el empate ni suelta el veto, y el freno ve el
        // menor de los dos saldos. La cierra una REST que coincida con el
        // stream o una lectura con marca más nueva.
        if let (Some(t), Some((ts, _, vs))) = (l.tiempo_saldo_ms, e.ultimo_saldo_stream) {
            // V4E (INV-7): vale cualquiera de los saldos que el stream entregó
            // con esa `T` (el aceptado o uno rechazado por contradicción).
            if t == ts && Some(t) == e.marca_saldo && !e.saldo_del_stream_en_esa_marca(l.saldo) {
                let r = contradiccion(
                    &mut *e,
                    Rechazo::Contradiccion {
                        componente: "saldo".to_string(),
                        tiempo_ms: t,
                    },
                    None,
                    Some(t),
                );
                e.bajar_techo_en_conflicto(Some(vs.min(l.saldo)), &filas, completa_l);
                self.notificar(&e);
                return Err(r);
            }
        }
        let mut incompleta = l.posiciones.is_none();
        let mut plan: Vec<(ClavePosicion, DatoPosicion, Option<u64>, Veredicto)> = Vec::new();
        if let Some(m) = &l.posiciones {
            for (clave, p) in m {
                if p.dato == DatoPosicion::Invalida {
                    incompleta = true;
                    continue;
                }
                let empate = e.evidencia_pos(clave).empate_rest(&ticket, anclada);
                match e.decidir_posicion(clave, &p.dato, p.tiempo_ms, empate) {
                    Ok(v) => plan.push((clave.clone(), p.dato, p.tiempo_ms, v)),
                    Err(r) => return Err(contradiccion(&mut *e, r, Some(clave), p.tiempo_ms)),
                }
            }
            // Una abierta que la foto completa no trae: cierre sin marca.
            let ausentes: Vec<ClavePosicion> =
                e.abiertas.keys().filter(|c| !m.contains_key(*c)).cloned().collect();
            for clave in ausentes {
                let empate = e.evidencia_pos(&clave).empate_rest(&ticket, anclada);
                match e.decidir_posicion(&clave, &DatoPosicion::Cerrada, None, empate) {
                    Ok(v) => plan.push((clave, DatoPosicion::Cerrada, None, v)),
                    Err(r) => return Err(contradiccion(&mut *e, r, Some(&clave), None)),
                }
            }
        }
        // El techo se toma con la evidencia de ANTES de esta lectura.
        if incompleta {
            e.incompleta("EvidenciaInvalida");
        }
        if let Veredicto::Aplicar = saldo {
            e.saldo = Some(l.saldo);
            e.ev_saldo.generacion = e.generacion;
            e.ev_saldo.empate_desde = None;
        }
        if l.tiempo_saldo_ms.is_some() && l.tiempo_saldo_ms >= e.marca_saldo {
            // V4C (F1): una foto que sólo confirma el saldo con la misma marca
            // no le quita al stream el orden de su socket (el fill siguiente
            // con la misma `T` y `E` mayor sigue aplicando).
            if l.tiempo_saldo_ms > e.marca_saldo || matches!(saldo, Veredicto::Aplicar) {
                e.ev_saldo.origen = Some(Origen::Rest);
            }
            if anclada && ticket.generacion >= e.ev_saldo.empate_desde.unwrap_or(0) {
                // Una foto anclada con el mismo saldo confirma el empate.
                e.ev_saldo.empate_desde = None;
            }
        }
        e.marca_saldo = maxima(e.marca_saldo, l.tiempo_saldo_ms);
        for (clave, dato, t, v) in &plan {
            let ev = e.evidencia_pos(clave);
            // La foto se pidió después de la última escritura de esta posición.
            let posterior = ticket.generacion > ev.generacion || !e.ev_pos.contains_key(clave);
            let marca_antes = e.marcas_pos.get(clave).copied().flatten();
            // V4C (F3): entre una foto REST y la evidencia vigente no hay orden
            // demostrable del PnL no realizado cuando la fila trae marca vieja.
            e.aplicar_posicion_con(clave, dato, *t, v, posterior, false, Some(Origen::Rest));
            let marca = e.marcas_pos.get(clave).copied().flatten();
            if t.is_some() && *t >= marca {
                let ev = e.ev_pos.entry(clave.clone()).or_default();
                // V4C (F1): como en el saldo, confirmar con la misma marca no
                // le quita el origen al stream.
                if *t > marca_antes || matches!(v, Veredicto::Aplicar) {
                    ev.origen = Some(Origen::Rest);
                }
                if anclada && ev.empate_desde.is_some_and(|g| ticket.generacion >= g) {
                    ev.empate_desde = None;
                }
            }
        }
        // Una posición en empate que la foto completa no trae y que el puente
        // tiene cerrada: la foto confirma el cierre.
        if let (Some(m), true) = (&l.posiciones, anclada) {
            let Estado { ev_pos, abiertas, .. } = &mut *e;
            for (clave, ev) in ev_pos.iter_mut() {
                if !m.contains_key(clave)
                    && !abiertas.contains_key(clave)
                    && ev.empate_desde.is_some_and(|g| ticket.generacion >= g)
                {
                    ev.empate_desde = None;
                }
            }
        }
        if incompleta {
            // Con la suma del activo, una posición sin observar tampoco cuenta 0.
            if let Some(u) = l.upnl_del_activo {
                let cota = (l.saldo + u).max(0.0);
                if cota.is_finite() {
                    e.techo = Some(e.techo.map_or(cota, |t| t.min(cota)));
                }
            }
        } else if anclada {
            // V4B: sólo una lectura completa, del socket abierto y pedida
            // después del último anclaje suelta el veto.
            let pendiente = e.ev_saldo.empate_desde.is_some() || e.ev_pos.values().any(|v| v.empate_desde.is_some());
            if !pendiente {
                e.completa = true;
                e.techo = None;
                e.motivo = None;
            }
        }
        // V4D (P1-b): el cero de 3a llega al freno, pero no admite entradas.
        // V4E (INV-2, dictamen de Codex QRA sobre V4D): una REST sin rechazo sólo
        // despeja 3a si su ticket puede soltar el veto (posterior al último
        // anclaje y al último evento aceptado, socket abierto).
        e.rechazo_3a = l.rechazo_arranque.is_some() || (e.rechazo_3a && !anclada);
        let ticket_exacto = Self::ticket_bajo(&e) == ticket;
        let admite_f1 = anclada
            && ticket_exacto
            && e.completa
            && cuerpo_f1_completo
            && !e.cartera_v5
            && !self.uso_cartera_activo();
        if e.relevo_f1_pendiente && !admite_f1 && e.completa {
            // El freno conserva la observación USDT; el publicador del saldo
            // espera la foto que pueda resolver este relevo.
            e.incompleta("EvidenciaInvalida");
        }
        if !self.uso_cartera_activo() {
            let sana = admite_f1 && !e.rechazo_3a && margen_holgado;
            e.foto_de_margen(sana);
        }
        e.generacion += 1;
        let sello_f1 = admite_f1.then(|| Self::ticket_bajo(&e));
        self.notificar(&e);
        if admite_f1 {
            self.completar_relevo_f1(&mut e);
        }
        Ok((e.observacion().expect("saldo recién fijado"), sello_f1))
    }

    /// Evento del stream de la era `era` (socket vigente, sin `E`). `Ok(None)`
    /// = aceptado, pero todavía no hay saldo observado (nada que publicar).
    pub fn observar_stream(&self, era: u64, ev: &EventoStream) -> Result<Option<Observacion>, Rechazo> {
        self.observar_evento(era, None, None, ev, |_| {})
    }

    /// Como [`observar_stream`](Self::observar_stream), y `publicar` corre con
    /// la observación bajo el mismo mutex (no debe reentrar en el puente).
    /// Entero o nada. Un rechazo por contradicción o por falta de marca deja
    /// la equity incompleta (hace falta una lectura REST).
    pub fn observar_stream_y_publicar(
        &self,
        era: u64,
        ev: &EventoStream,
        publicar: impl FnOnce(&Observacion),
    ) -> Result<Option<Observacion>, Rechazo> {
        self.observar_evento(era, None, None, ev, publicar)
    }

    /// V4B: evento del socket `socket` con su hora de evento `E`
    /// (`hora_evento_ms`); `ev.tiempo_ms` lleva la `T`. Un evento de otro
    /// socket se rechaza sin tocar nada.
    pub fn observar_stream_del_socket(
        &self,
        era: u64,
        socket: u64,
        hora_evento_ms: Option<u64>,
        ev: &EventoStream,
        publicar: impl FnOnce(&Observacion),
    ) -> Result<Option<Observacion>, Rechazo> {
        self.observar_evento(era, Some(socket), hora_evento_ms, ev, publicar)
    }

    fn observar_evento(
        &self,
        era: u64,
        socket: Option<u64>,
        hora: Option<u64>,
        ev: &EventoStream,
        publicar: impl FnOnce(&Observacion),
    ) -> Result<Option<Observacion>, Rechazo> {
        let mut e = self.estado();
        let t = ev.tiempo_ms;
        let fuente = "stream";
        // V4F (P1-c): era y testigo de sesión en el mismo paso que la escritura;
        // el `publicar` del evento (espejo del host) tampoco corre si se rechaza.
        match self.vigente(&e, era) {
            Ok(()) => {}
            Err(Rechazo::OtraEra) => return Err(Rechazo::OtraEra),
            Err(r) => {
                e.registrar(fuente, t, hora, &r);
                return Err(r);
            }
        }
        let socket = socket.unwrap_or(e.socket);
        if socket != e.socket || e.socket_cerrado {
            let r = Rechazo::OtroSocket {
                socket,
                vigente: e.socket,
            };
            e.registrar(fuente, t, hora, &r);
            return Err(r);
        }
        // Atrasada (incluida la regresión de `E`) se descarta sin más; una
        // contradicción o un dato sin orden dejan la equity incompleta y un
        // anclaje nuevo; la contradicción además señala el empate.
        let rechazo = |e: &mut Estado, r: Rechazo, pos: Option<&ClavePosicion>| {
            match &r {
                Rechazo::Contradiccion { .. } => {
                    let g = e.anclar("Contradiccion");
                    match pos {
                        None => e.ev_saldo.empate_desde = Some(g),
                        Some(c) => e.ev_pos.entry(c.clone()).or_default().empate_desde = Some(g),
                    }
                    // V4C (F3): el freno ve también las pérdidas del evento rechazado.
                    e.bajar_techo_en_conflicto(ev.saldo, &ev.posiciones, false);
                }
                Rechazo::SinOrden { .. } => {
                    e.anclar("SinOrden");
                }
                _ => {}
            }
            e.registrar(fuente, t, hora, &r);
            r
        };
        let saldo = match ev.saldo {
            Some(s) => match decidir(
                || "saldo".to_string(),
                e.saldo.is_some(),
                e.saldo.is_some_and(|v| mismo_saldo(v, s)),
                t,
                e.marca_saldo,
                e.ev_saldo.empate_stream(socket, hora),
            ) {
                // V4D (P1-d): el saldo aceptado se registra como último saldo
                // del stream sólo cuando el lote entero se aplica (abajo); un
                // lote rechazado por otro componente no deja ese testigo.
                Ok(v) => Some((s, v)),
                Err(r) => {
                    if matches!(r, Rechazo::Contradiccion { .. }) {
                        e.registrar_saldo_stream(t, hora, s, false);
                    }
                    let r = rechazo(&mut *e, r, None);
                    self.notificar(&e);
                    return Err(r);
                }
            },
            None => None,
        };
        let mut incompleta = false;
        let mut veredictos: Vec<Option<(Veredicto, bool, bool)>> = Vec::with_capacity(ev.posiciones.len());
        for (clave, dato) in &ev.posiciones {
            if *dato == DatoPosicion::Invalida {
                incompleta = true;
                veredictos.push(None);
                continue;
            }
            let evidencia = e.evidencia_pos(clave);
            let empate = evidencia.empate_stream(socket, hora);
            // V4C (F3): sólo el mismo socket ordena dos lecturas del stream
            // (`E` menor con la misma `T`, o `T` menor): esa es anterior.
            let marca = e.marcas_pos.get(clave).copied().flatten();
            let mismo_socket = matches!(evidencia.origen, Some(Origen::Stream { socket: s, .. }) if s == socket);
            let anterior = mismo_socket && (empate == Empate::Anterior || (t.is_some() && t < marca));
            match e.decidir_posicion(clave, dato, t, empate) {
                Ok(v) => veredictos.push(Some((v, empate == Empate::Posterior, anterior))),
                Err(r) => {
                    let r = rechazo(&mut *e, r, Some(clave));
                    self.notificar(&e);
                    return Err(r);
                }
            }
        }
        // El techo se toma con la evidencia de ANTES de este evento.
        if incompleta {
            e.anclar("EvidenciaInvalida");
        }
        let empate_saldo = e.ev_saldo.empate_stream(socket, hora);
        match saldo {
            Some((s, Veredicto::Aplicar)) => {
                e.saldo = Some(s);
                // V4D (P1-b): un saldo positivo ya no es el cero de 3a.
                if s > 0.0 {
                    e.rechazo_3a = false;
                }
                e.ev_saldo.generacion = e.generacion;
                e.ev_saldo.empate_desde = None;
                // Sólo un dato que se aplicó hace del stream el origen de la
                // marca; un igual (p. ej. un repetido tras reconectar) no.
                if t.is_some() {
                    e.ev_saldo.origen = con_e_mayor(e.ev_saldo.origen, socket, hora);
                }
            }
            Some((_, Veredicto::Igual)) if t.is_some() && t == e.marca_saldo && empate_saldo == Empate::Posterior => {
                // Duplicado posterior del mismo socket: guarda la `E` mayor.
                e.ev_saldo.origen = con_e_mayor(e.ev_saldo.origen, socket, hora);
            }
            _ => {}
        }
        if let Some((s, _)) = saldo {
            e.registrar_saldo_stream(t, hora, s, true);
            e.marca_saldo = maxima(e.marca_saldo, t);
        }
        for ((clave, dato), v) in ev.posiciones.iter().zip(&veredictos) {
            let Some((v, posterior, anterior)) = v else { continue };
            let origen = con_e_mayor(e.evidencia_pos(clave).origen, socket, hora);
            e.aplicar_posicion_con(clave, dato, t, v, *posterior, *anterior, origen);
            if matches!(v, Veredicto::Igual) && *posterior && t.is_some() {
                e.ev_pos.entry(clave.clone()).or_default().origen = origen;
            }
        }
        // V4C (F2): una REST pedida antes de este evento ya no suelta el veto.
        e.ultimo_evento = Some(e.generacion);
        e.generacion += 1;
        let obs = e.observacion();
        if let Some(o) = &obs {
            publicar(o);
        }
        self.notificar(&e);
        Ok(obs)
    }

    /// Apertura de un socket nuevo del stream de la era `era` (reconexión):
    /// pudo perderse un evento. La evidencia se conserva, la equity queda
    /// incompleta (con techo en la actual) y se vetan las entradas hasta una
    /// REST pedida después de esta apertura. Sube el número de socket: la
    /// procedencia y los tickets del socket anterior dejan de valer. La
    /// reconexión de otra era no toca nada.
    pub fn reconexion(&self, era: u64) -> Result<(), Rechazo> {
        self.abrir_socket(era).map(|_| ())
    }

    /// Como [`reconexion`](Self::reconexion); devuelve el número del socket nuevo.
    pub fn abrir_socket(&self, era: u64) -> Result<u64, Rechazo> {
        let (_, _, socket) = self.abrir_socket_con_testigo(era)?.partes();
        Ok(socket)
    }

    /// Abre exactamente una vez y devuelve la identidad bajo la misma guarda.
    pub(crate) fn abrir_socket_con_testigo(
        &self,
        era: u64,
    ) -> Result<TestigoAperturaSocket, Rechazo> {
        let mut e = self.estado();
        self.vigente(&e, era)?;
        e.socket += 1;
        e.socket_cerrado = false;
        // CARTERA-2b: el socket nuevo abre un hueco en B[]/P[]; la cartera
        // sigue INCOMPLETA hasta la resinc acoplada.
        e.cartera_corte = true;
        e.anclar("Reconexion");
        self.cambio_de_cartera(&mut e);
        self.publicar_sombra_f1(&mut e, || DatoCarteraF1::Reabre);
        self.notificar(&e);
        Ok(TestigoAperturaSocket {
            era: e.era,
            sesion: e.sesion,
            socket: e.socket,
        })
    }

    /// V4B: el socket del stream de la era `era` se perdió (fin del lazo de
    /// lectura). Desde este instante se vetan las entradas; una REST pedida
    /// durante el hueco aplica sus datos (el freno los ve) pero no suelta el
    /// veto: sólo lo hace una REST pedida después de abrir el socket nuevo.
    pub fn perdida_socket(&self, era: u64) -> Result<(), Rechazo> {
        let mut e = self.estado();
        self.vigente(&e, era)?;
        self.cerrar_socket(&mut e, "PerdidaSocket");
        self.notificar(&e);
        Ok(())
    }

    pub(crate) fn perdida_socket_de_apertura(
        &self,
        apertura: &TestigoAperturaSocket,
    ) -> Result<(), Rechazo> {
        let (era, sesion, socket) = apertura.partes();
        let mut e = self.estado();
        self.vigente(&e, era)?;
        if e.sesion != sesion {
            return Err(Rechazo::OtraSesion {
                sesion,
                vigente: e.sesion,
            });
        }
        if e.socket != socket {
            return Err(Rechazo::OtroSocket {
                socket,
                vigente: e.socket,
            });
        }
        self.cerrar_socket(&mut e, "PerdidaSocket");
        self.notificar(&e);
        Ok(())
    }

    /// V4D (P1-a): el streamer de la era `era` arranca y todavía no abrió su
    /// primer socket. Como en [`perdida_socket`](Self::perdida_socket): socket
    /// cerrado, número nuevo (una REST pedida antes no suelta el veto) y
    /// entradas vetadas hasta una REST pedida después de abrirlo. Una REST de
    /// este hueco aplica sus datos al freno. Los cierres no lo consultan.
    pub fn sin_socket(&self, era: u64) -> Result<(), Rechazo> {
        let mut e = self.estado();
        self.vigente(&e, era)?;
        self.cerrar_socket(&mut e, "SinSocket");
        self.notificar(&e);
        Ok(())
    }

    /// V4B: un `ACCOUNT_UPDATE` ilegible del socket vigente: evidencia perdida
    /// sin corte. Equity incompleta y anclaje nuevo; el socket sigue.
    pub fn evidencia_perdida(&self, era: u64) -> Result<(), Rechazo> {
        let mut e = self.estado();
        self.vigente(&e, era)?;
        e.anclar("EventoIlegible");
        if self.uso_cartera_activo.load(Ordering::Acquire) {
            e.cartera_corte = true;
            self.cambio_de_cartera(&mut e);
        }
        self.publicar_sombra_f1(&mut e, || DatoCarteraF1::Ilegible);
        self.notificar(&e);
        Ok(())
    }

    pub(crate) fn aviso_margen(&self, era: u64, socket: u64, hora: Option<u64>) -> bool {
        let mut e = self.estado();
        if self.vigente(&e, era).is_err() || socket != e.socket || e.socket_cerrado {
            return false;
        }
        if let Some(hora) = hora {
            if e.ultimo_aviso_margen
                .is_some_and(|anterior| hora <= anterior)
            {
                return false;
            }
            e.ultimo_aviso_margen = Some(hora);
        }
        e.fotos_margen_pendientes = 2;
        e.anclar("AvisoMargen");
        if self.uso_cartera_activo() {
            self.cambio_de_cartera(&mut e);
        }
        self.notificar(&e);
        true
    }

    pub fn interrumpir_recuperacion_margen(&self, era: u64) {
        let mut e = self.estado();
        if e.era == era {
            e.foto_de_margen(false);
        }
    }

    /// `true` sin saldo observado en esta era o con la equity incompleta.
    pub fn necesita_resincronizar(&self) -> bool {
        self.estado().necesita_lectura()
    }

    /// Decide el próximo GET F1 y fija su ticket en un solo paso. Una entrega
    /// pendiente del ticket actual ya alimenta al consumidor del índice.
    pub fn plan_rest_f1(&self, sesion: u64, en_entrega: Option<Ticket>) -> Option<(Ticket, bool)> {
        let e = self.estado();
        if sesion != e.sesion || self.vigente(&e, e.era).is_err() {
            return None;
        }
        let ticket = Self::ticket_bajo(&e);
        let falta_usdt = e.necesita_lectura();
        let falta_cartera = e.cartera_corte || e.cartera_evidencia_incompleta || e.cartera_relevo;
        if en_entrega == Some(ticket) || !(falta_usdt || falta_cartera || e.relevo_f1_pendiente) {
            return None;
        }
        Some((ticket, falta_cartera))
    }

    /// Comprueba el resultado de una entrega con el mismo testigo que las escrituras.
    pub fn ticket_rest_f1_vigente(&self, ticket: Ticket) -> bool {
        let e = self.estado();
        self.vigente(&e, ticket.era).is_ok() && Self::ticket_bajo(&e) == ticket
    }

    /// Ninguna entrada nueva: sin saldo vigente de la era, saldo cero (V4D)
    /// o equity incompleta.
    /// Los cierres no lo consultan.
    pub fn veta_entradas(&self) -> bool {
        self.estado().veta_entradas()
    }

    /// Saldo nativo de USDT y última marca del venue en una única lectura del puente.
    /// En F2 el capital disponible incluye otros activos y no sirve para esta identidad.
    pub fn saldo_usdt_de_sesion(&self, sesion: u64, arranque: bool) -> Option<(u64, f64, u64)> {
        let e = self.estado();
        self.vigente(&e, e.era).ok()?;
        if sesion != e.sesion {
            return None;
        }
        let (saldo, marca) = if self.uso_cartera_activo() {
            if !arranque
                && (e.uso_pendiente_rest
                    || e.cartera_corte
                    || e.cartera_evidencia_incompleta
                    || e.cartera_relevo)
            {
                return None;
            }
            let fila = e.saldos_activo.get("USDT")?;
            (fila.wallet_balance?, fila.marca_ms?)
        } else {
            if !arranque && e.necesita_lectura() {
                return None;
            }
            (e.saldo?, e.marca_saldo?)
        };
        (saldo.is_finite() && marca > 0).then_some((e.era, saldo, marca))
    }
    /// Lo último de esta era (`None` = sin saldo observado).
    pub fn observacion(&self) -> Option<Observacion> {
        self.estado().observacion()
    }

    /// Equity para el freno: la de esta era o, si aún no hay saldo, la última
    /// de la era anterior (evidencia conservada; `None` si nunca hubo).
    pub fn equity_del_freno(&self) -> Option<f64> {
        let e = self.estado();
        e.observacion().map(|o| o.equity).or(e.anterior)
    }

    /// Posiciones abiertas observadas.
    pub fn posiciones_en_cache(&self) -> usize {
        self.estado().abiertas.len()
    }

    /// Diagnóstico (solo medida): veto y su motivo, rechazos por fuente y
    /// motivo desde la última toma, y el último rechazo. Vacía los contadores.
    pub fn tomar_diagnostico(&self) -> DiagnosticoPuente {
        let mut e = self.estado();
        let mut rechazos: Vec<(&'static str, &'static str, u64)> =
            e.diag.rechazos.drain().map(|((f, m), n)| (f, m, n)).collect();
        rechazos.sort();
        DiagnosticoPuente {
            veta: e.veta_entradas(),
            motivo_veto: e.motivo_veto(),
            rechazos,
            ultimo_rechazo: e.diag.ultimo.take(),
        }
    }

    /// Inserta y valora el frame antes de soltar el catalogo y el puente.
    pub fn observar_indice_cartera_stream(
        &self,
        catalogo: &Mutex<::execution_engine::colateral_index::CatalogoColateral>,
        bytes: &[u8],
        recibido: std::time::Instant,
    ) {
        use ::execution_engine::colateral_index::CatalogoColateral;
        CatalogoColateral::aplicar_frame_ws_y_observar(
            catalogo,
            bytes,
            recibido,
            || {
                (!self.observadores_cartera_retirados.load(Ordering::Acquire))
                    .then(|| self.estado())
            },
            |catalogo, estado| {
                if let Some(mut e) = estado {
                    if e.cartera_v5
                        && !self.observadores_cartera_retirados.load(Ordering::Acquire)
                        && self.sesion_v5_sin_espera(&e)
                    {
                        let _ = self.observacion_cartera_bajo(&mut e, catalogo);
                    }
                }
            },
        );
    }

    // ---- CARTERA-2a (F1 sombra) ----
    // Estas entradas y la lectura actualizan SÓLO el estado por activo. No
    // tocan saldo, equity, marcas, vetos ni publicadores del plano
    // operativo: la observación USDT de hoy queda bit a bit igual.

    /// Aplica una fila de saldo de activo si su marca no es más vieja que
    /// la cacheada (empate: aplica; el valor idéntico es inocuo).
    fn cartera_saldo_reciente(
        &self,
        guardado: Option<&FilaSaldoActivo>,
        marca: Option<u64>,
    ) -> bool {
        match (marca, guardado.and_then(|g| g.marca_ms)) {
            (Some(n), Some(v)) => n >= v,
            _ => true,
        }
    }

    /// Fusiona una fila de saldo sobre la cache del activo: los campos
    /// `None` de la fila NO borran lo cacheado (un `B[]` parcial sólo trae
    /// lo que cambió).
    fn cartera_fusionar_saldo(
        previo: Option<&FilaSaldoActivo>,
        fila: &FilaSaldoActivo,
    ) -> FilaSaldoActivo {
        let base = previo.cloned().unwrap_or_default();
        FilaSaldoActivo {
            wallet_balance: fila.wallet_balance.or(base.wallet_balance),
            margin_available: fila.margin_available.or(base.margin_available),
            cross_wallet: fila.cross_wallet.or(base.cross_wallet),
            balance_change: fila.balance_change.or(base.balance_change),
            marca_ms: fila.marca_ms.or(base.marca_ms),
        }
    }

    /// Aplica una lectura REST completa a la cache de la cartera. La usa la
    /// vía sombra directa y la resinc acoplada ([`aceptar_cartera_rest`]).
    fn cartera_aplicar_rest(e: &mut Estado, lectura: &LecturaCartera) {
        e.saldos_activo.clear();
        for (activo, fila) in &lectura.activos {
            if activo.is_empty() {
                continue;
            }
            e.saldos_activo.insert(activo.clone(), fila.clone());
        }
        match &lectura.posiciones {
            Some(filas) => {
                e.posiciones_cartera.clear();
                let mut invalida = false;
                for f in filas {
                    if f.cantidad.is_none()
                        || (f.cantidad != Some(0.0) && f.upnl.is_none())
                        || f.clave.0.is_empty()
                    {
                        invalida = true;
                    }
                    if f.cantidad == Some(0.0) {
                        continue; // cierre explícito: no queda posición
                    }
                    e.posiciones_cartera.insert(f.clave.clone(), f.clone());
                }
                e.cartera_evidencia_incompleta = invalida;
            }
            None => e.cartera_evidencia_incompleta = true,
        }
    }

    /// La fase se elige antes de la primera lectura.
    pub fn activar_uso_cartera(&self) {
        self.uso_cartera_activo.store(true, Ordering::Release);
    }

    pub(crate) fn uso_cartera_activo(&self) -> bool {
        self.uso_cartera_activo.load(Ordering::Acquire)
    }

    /// Se vincula una sola vez al construir F2. F1 mantiene su publicador USDT.
    pub fn vincular_uso_cartera(&self, vetar: impl Fn() + Send + Sync + 'static) {
        let _ = self.veto_cartera.set(Box::new(vetar));
    }

    fn cambio_de_cartera(&self, e: &mut Estado) {
        let operativa = self.uso_cartera_activo.load(Ordering::Acquire);
        e.revision_cartera = e.revision_cartera.wrapping_add(1);
        if operativa || e.cartera_v5 {
            e.margen_rest_v5 = None;
        }
        if operativa {
            if let Some(vetar) = self.veto_cartera.get() {
                vetar();
            }
        }
    }

    fn registrar_corte_stream_uso(&self, e: &mut Estado, ev: &EventoCartera) {
        if !self.uso_cartera_activo.load(Ordering::Acquire) {
            return;
        }
        e.uso_pendiente_rest = true;
        let marca = ev
            .tiempo_ms
            .into_iter()
            .chain(ev.activos.iter().filter_map(|(_, fila)| fila.marca_ms))
            .chain(ev.posiciones.iter().filter_map(|fila| fila.marca_ms))
            .max();
        if let Some(marca) = marca {
            e.corte_stream_uso = e.corte_stream_uso.max(marca);
        }
    }

    /// En F2 un débito de colateral veta hasta una marca posterior del wallet.
    pub fn observar_comision_nativa_uso(
        &self,
        era: u64,
        socket: u64,
        activo: &str,
        identidad: (&str, u64, u64),
        importe: Option<f64>,
        marca_fill: Option<u64>,
    ) {
        if !self.uso_cartera_activo.load(Ordering::Acquire) {
            return;
        }
        let mut e = self.estado();
        if self.vigente(&e, era).is_err() || socket != e.socket || e.socket_cerrado {
            return;
        }
        let activo = activo.to_ascii_uppercase();
        if e.saldos_activo
            .get(&activo)
            .and_then(|fila| fila.marca_ms)
            .zip(marca_fill)
            .is_some_and(|(saldo, fill)| saldo > fill)
        {
            return;
        }
        let (simbolo, orden, trade) = identidad;
        let clave = (activo, simbolo.to_ascii_uppercase(), orden, trade);
        let anterior = e.cargos_nativos_pendientes.get(&clave);
        let cargo = anterior.map_or(
            CargoNativo {
                importe,
                marca: marca_fill,
            },
            |anterior| CargoNativo {
                importe: anterior.importe.zip(importe).map(|(a, b)| a.max(b)),
                marca: anterior.marca.zip(marca_fill).map(|(a, b)| a.max(b)),
            },
        );
        if anterior != Some(&cargo) {
            e.cargos_nativos_pendientes.insert(clave, cargo);
            if e.uso_cartera
                .as_ref()
                .is_none_or(|datos| Self::cargos_vetan(&e, datos))
            {
                self.cambio_de_cartera(&mut e);
            }
        }
    }

    fn conciliar_comisiones_nativas(e: &mut Estado) {
        let saldos = &e.saldos_activo;
        e.cargos_nativos_pendientes
            .retain(|(activo, _, _, _), cargo| {
                !saldos
                    .get(activo)
                    .and_then(|fila| fila.marca_ms)
                    .zip(cargo.marca)
                    .is_some_and(|(saldo, fill)| saldo > fill)
            });
    }

    fn cargos_vetan(e: &Estado, datos: &DatosUsoCartera) -> bool {
        let mut total: HashMap<&str, f64> = HashMap::new();
        for ((activo, _, _, trade), cargo) in &e.cargos_nativos_pendientes {
            if datos.elegibilidad.get(activo) != Some(&false) || *trade == 0 {
                return true;
            }
            let Some(importe) = cargo.importe else {
                return true;
            };
            let acumulado = total.entry(activo.as_str()).or_default();
            *acumulado += importe;
            // Créditos excluidos no cambian el operativo salvo que el débito alcance deuda.
            if e.saldos_activo
                .get(activo)
                .and_then(|fila| fila.wallet_balance)
                .is_none_or(|wallet| wallet < *acumulado)
            {
                return true;
            }
        }
        false
    }

    pub fn ticket_uso_cartera(
        &self,
        reloj_sincronizado_ms: impl FnOnce() -> u64,
    ) -> TicketCarteraUso {
        let (ticket, orden) = self.iniciar_rest_cartera_v5();
        TicketCarteraUso {
            ticket,
            orden,
            solicitado: std::time::Instant::now(),
            // El ticket ya observa el socket que debe seguir vigente al recibir.
            solicitud_ms: reloj_sincronizado_ms(),
        }
    }

    fn ticket_uso_vigente(
        &self,
        e: &Estado,
        lectura: &TicketCarteraUso,
        sesion: u64,
        arranque: bool,
    ) -> bool {
        let ticket = lectura.ticket;
        self.vigente(e, ticket.era).is_ok()
            && ticket.sesion == sesion
            && sesion == e.sesion
            && ticket.socket == e.socket
            && e.revision_cartera == ticket.revision_cartera
            && (arranque || !e.socket_cerrado)
            && !self.observadores_cartera_retirados.load(Ordering::Acquire)
    }

    /// Una muestra inválida de la consulta vigente invalida también la publicación anterior.
    pub fn rechazar_respuesta_uso_cartera(&self, lectura: &TicketCarteraUso, sesion: u64) {
        let mut e = self.estado();
        if self.ticket_uso_vigente(&e, lectura, sesion, false)
            && lectura.orden >= e.orden_respuesta_rest_v5
        {
            self.vetar_respuesta_uso(&mut e);
        }
    }

    fn vetar_respuesta_uso(&self, e: &mut Estado) {
        e.uso_pendiente_rest = true;
        self.cambio_de_cartera(e);
    }

    fn corte_uso_acreditado(
        e: &Estado,
        cuenta: &::execution_engine::execution_evidence::CuentaUsoCartera,
        cartera: &LecturaCartera,
        corte: u64,
    ) -> bool {
        let Some(posiciones) = cartera.posiciones.as_ref() else {
            return false;
        };
        if e.uso_corte_indeterminado
            || corte <= e.corte_rest_uso
            || corte <= e.barrera_arranque_uso
            || corte <= e.corte_stream_uso
            || cuenta.cuenta.available_balance.is_none()
            || cartera.activos.iter().any(|(nombre, fila)| {
                fila.wallet_balance.is_none()
                    || fila.marca_ms.is_some_and(|marca| marca > corte)
                    || e.saldos_activo.get(nombre).is_some_and(|previa| {
                        previa.marca_ms.is_some_and(|marca| {
                            fila.marca_ms.is_some_and(|recibida| recibida < marca)
                                || (fila.wallet_balance != previa.wallet_balance
                                    && fila.marca_ms.is_none_or(|recibida| recibida <= marca))
                        })
                    })
            })
        {
            return false;
        }
        // La ausencia sola no acredita un cierre ni la desaparición de un pasivo de wallet.
        if e.saldos_activo.iter().any(|(activo, previa)| {
            previa.wallet_balance != Some(0.0)
                && !cartera.activos.iter().any(|(nombre, _)| nombre == activo)
        }) {
            return false;
        }
        let mut claves = HashSet::new();
        for fila in posiciones {
            if fila.clave.0.is_empty()
                || !claves.insert(fila.clave.clone())
                || fila.cantidad.is_none()
                || (fila.cantidad != Some(0.0) && fila.upnl.is_none())
                || fila.marca_ms.is_some_and(|marca| marca > corte)
            {
                return false;
            }
            if fila.cantidad != Some(0.0)
                && e.posiciones_cerradas_uso
                    .get(&fila.clave)
                    .is_some_and(|cierre| fila.marca_ms.is_none_or(|marca| marca <= *cierre))
            {
                return false;
            }
            if let Some(previa) = e.posiciones_cartera.get(&fila.clave) {
                if previa.marca_ms.is_some_and(|marca| {
                    fila.marca_ms.is_some_and(|recibida| recibida < marca)
                        || (fila.cantidad != previa.cantidad
                            && fila.marca_ms.is_none_or(|recibida| recibida <= marca))
                }) {
                    return false;
                }
            }
        }
        e.posiciones_cartera
            .keys()
            .all(|clave| claves.contains(clave))
    }

    /// Registra el respaldo de 4b en el orden de recepción de cuenta, antes del GET de índices.
    /// El corte acreditado es la hora de la petición, y sólo si el llamador comprobó que
    /// saldos, posiciones y disponible son de la misma instantánea (`disponible_cuadra`).
    /// Lo que cambió después de pedirla lleva una marca mayor y la rechaza. El updateTime
    /// de la raíz no la acredita (Binance lo envía a 0); si llega, no puede ser posterior.
    pub fn registrar_respuesta_uso_cartera<'a>(
        &'a self,
        lectura: TicketCarteraUso,
        sesion: u64,
        cuenta: &'a ::execution_engine::execution_evidence::CuentaUsoCartera,
        recepcion_ms: u64,
        corte_snapshot_acreditado_ms: Option<u64>,
    ) -> Result<RespuestaUsoCartera<'a>, String> {
        let cartera = LecturaCartera::from(&cuenta.cuenta);
        let recibido = Instant::now();
        let (marca_ms, total_usd) =
            ::execution_engine::execution_evidence::datos_margen_rest_v5(&cuenta.cuenta);
        let mut e = self.estado();
        if !self.ticket_uso_vigente(&e, &lectura, sesion, false)
            || lectura.orden <= e.orden_respuesta_rest_v5
        {
            return Err("CARTERA_REST_OBSOLETA".into());
        }
        let recepcion_vigente = lectura.solicitud_ms > 0 && recepcion_ms >= lectura.solicitud_ms;
        let corte = corte_snapshot_acreditado_ms.filter(|&corte| {
            recepcion_vigente
                && corte == lectura.solicitud_ms
                && cuenta.corte_cuenta_ms.is_none_or(|raiz| raiz <= corte)
                && Self::corte_uso_acreditado(&e, cuenta, &cartera, corte)
        });
        let muestra = MargenRestV5 {
            ticket: lectura.ticket,
            sesion,
            total_usd,
            marca_ms,
            recibido,
        };
        let Some(corte) = corte else {
            // El respaldo 4b autorizado por marcas de filas sólo actúa sobre
            // la defensa. Un cuerpo sin corte acreditado nunca reemplaza B/P.
            if corte_snapshot_acreditado_ms.is_none()
                && recepcion_vigente
                && marca_ms <= recepcion_ms
                && self.guardar_margen_rest_v5_bajo(&mut e, lectura.orden, muestra)
            {
                self.retener_publicacion_uso(&mut e);
            } else {
                self.vetar_respuesta_uso(&mut e);
            }
            return Err("CARTERA_REST_CORTE_NO_ACREDITADO".into());
        };
        if !self.guardar_margen_rest_v5_bajo(&mut e, lectura.orden, muestra) {
            self.vetar_respuesta_uso(&mut e);
            return Err("CARTERA_REST_OBSOLETA".into());
        }
        self.retener_publicacion_uso(&mut e);
        Ok(RespuestaUsoCartera {
            puente: self,
            lectura,
            cuenta,
            corte,
        })
    }

    fn retener_publicacion_uso(&self, e: &mut Estado) {
        e.uso_pendiente_rest = true;
        if let Some(vetar) = self.veto_cartera.get() {
            vetar();
        }
    }

    /// Aplica la misma respuesta acreditada si sigue vigente al terminar los índices.
    pub fn aceptar_uso_cartera(&self, respuesta: RespuestaUsoCartera<'_>) -> Result<(), String> {
        let RespuestaUsoCartera {
            puente,
            lectura,
            cuenta,
            corte,
        } = respuesta;
        let mut e = self.estado();
        if !std::ptr::eq(self, puente)
            || !self.ticket_uso_vigente(&e, &lectura, lectura.ticket.sesion, false)
            || lectura.orden != e.orden_respuesta_rest_v5
        {
            return Err("CARTERA_REST_OBSOLETA".into());
        }
        self.aplicar_uso_cartera_bajo(&mut e, &lectura, cuenta, Some(corte));
        e.foto_de_margen(cuenta.cuenta.margen_holgado);
        Ok(())
    }

    /// El cuerpo inicial siembra la defensa. Su marca sólo fija una barrera de rechazo.
    pub fn aceptar_semilla_uso_cartera(
        &self,
        lectura: TicketCarteraUso,
        sesion: u64,
        cuenta: &::execution_engine::execution_evidence::CuentaUsoCartera,
        recepcion_ms: u64,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
    ) -> Result<CapitalCartera, String> {
        use ::execution_engine::execution_evidence::RECHAZO_3A_CARTERA;
        let mut e = self.estado();
        if !self.ticket_uso_vigente(&e, &lectura, sesion, true) {
            return Err("CARTERA_REST_OBSOLETA".into());
        }
        if let Some(barrera) = cuenta
            .corte_cuenta_ms
            .filter(|&marca| marca <= recepcion_ms)
        {
            e.barrera_arranque_uso = e.barrera_arranque_uso.max(barrera);
        }
        self.aplicar_uso_cartera_bajo(&mut e, &lectura, cuenta, None);
        let obs = self.observacion_cartera_bajo(&mut e, catalogo);
        let valor = Self::base_operativa(&e, obs.as_ref(), catalogo);
        e.cartera_corte = true;
        e.uso_pendiente_rest = true;
        valor.ok_or_else(|| format!(
            "{RECHAZO_3A_CARTERA}: valoracion incompleta o colateral operable sin acreditar (total={})",
            cuenta.cuenta.total_wallet_balance.map_or_else(|| "N/D".into(), |t| t.to_string())
        ))
    }

    fn aplicar_uso_cartera_bajo(
        &self,
        e: &mut Estado,
        lectura: &TicketCarteraUso,
        cuenta: &::execution_engine::execution_evidence::CuentaUsoCartera,
        corte: Option<u64>,
    ) {
        let cartera = LecturaCartera::from(&cuenta.cuenta);
        let respaldo = e.margen_rest_v5.take();
        self.cambio_de_cartera(e);
        if let Some(corte) = corte {
            for fila in cartera.posiciones.iter().flatten() {
                if fila.cantidad == Some(0.0) && e.posiciones_cartera.contains_key(&fila.clave) {
                    e.posiciones_cerradas_uso
                        .insert(fila.clave.clone(), fila.marca_ms.unwrap_or(corte));
                }
            }
            e.corte_rest_uso = corte;
        }
        Self::cartera_aplicar_rest(e, &cartera);
        Self::conciliar_comisiones_nativas(e);
        e.uso_cartera = Some(DatosUsoCartera {
            elegibilidad: cuenta.elegibilidad.clone(),
            disponible: corte.and(cuenta.cuenta.available_balance),
            total: cuenta.cuenta.total_wallet_balance,
            solicitado: lectura.solicitado,
            corte_margen_ms: corte.map_or(0, |corte| corte.min(lectura.solicitud_ms)),
        });
        e.uso_pendiente_rest = false;
        e.cartera_corte = false;
        if !e.cartera_evidencia_incompleta {
            e.cartera_relevo = false;
        }
        // Sigue siendo un respaldo defensivo, con la edad de recepción de 4b.
        e.margen_rest_v5 = respaldo.map(|mut muestra| {
            muestra.ticket = Self::ticket_bajo(e);
            muestra
        });
    }

    /// Toma la valoracion y entrega la publicacion sin soltar el orden del puente.
    /// El llamador toma primero el catalogo y no reentra en el puente.
    pub fn con_capital_cartera<R>(
        &self,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
        publicar: impl FnOnce(u64, u64, Option<CapitalCartera>) -> R,
    ) -> R {
        let mut e = self.estado();
        let era = e.era;
        let sesion = e.sesion;
        let capital = if self.vigente(&e, era).is_ok()
            && !e.socket_cerrado
            && !self.observadores_cartera_retirados.load(Ordering::Acquire)
        {
            let obs = self.observacion_cartera_bajo(&mut e, catalogo);
            Self::base_operativa(&e, obs.as_ref(), catalogo)
        } else {
            None
        };
        publicar(era, sesion, capital)
    }

    fn base_operativa(
        e: &Estado,
        obs: Option<&ObservacionCartera>,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
    ) -> Option<CapitalCartera> {
        use ::execution_engine::colateral_index::CatalogoColateral;
        const POLVO_3A: f64 = 0.01; // mismo umbral del 3a USDT
        let datos = e.uso_cartera.as_ref()?;
        if e.fotos_margen_pendientes > 0
            || e.uso_pendiente_rest
            || datos.solicitado.elapsed() > CatalogoColateral::ventana_frescura_rest()
        {
            return None;
        }
        if Self::cargos_vetan(e, datos) {
            return None;
        }
        let obs = obs.filter(|o| o.completa)?;
        let saldo = obs.saldo_cartera.filter(|v| v.is_finite())?;
        let equity = obs.equity.filter(|v| v.is_finite())?;
        let usdt = e.saldos_activo.get("USDT")?.wallet_balance?;
        // A-CONF-6: sin evidencia del umbral de auto-exchange no se abre con deuda USDT.
        if usdt < 0.0 {
            return None;
        }
        let saldo_bruto = saldo.min(equity).max(0.0);
        if saldo_bruto == 0.0 {
            let vacia = datos.total.is_some_and(|total| total <= POLVO_3A)
                && e.saldos_activo
                    .values()
                    .all(|a| a.wallet_balance == Some(0.0))
                && e.posiciones_cartera.is_empty();
            if !vacia {
                return None;
            }
        }
        let normalizar = obs.activos.iter().any(|a| {
            a.activo != "USDT"
                && (a.valor_usdt.is_some_and(|v| v < 0.0)
                    || (datos.elegibilidad.get(&a.activo) == Some(&true)
                        && a.valor_usdt.is_some()
                        && (a.saldo != 0.0 || a.equity_nativa != 0.0)))
        });
        let disponible = datos.disponible.and_then(|v| {
            let denominador = if normalizar {
                catalogo.indice_usdt_fresco()?.max(1.0)
            } else {
                1.0
            };
            Some((v / denominador).max(0.0))
        });
        // Solo una marca de saldo aceptada prueba inclusion de cargos. El indice no da esa prueba.
        let marca_saldo = obs
            .activos
            .iter()
            .filter(|a| a.valor_usdt.is_some() && datos.elegibilidad.get(&a.activo) == Some(&true))
            .try_fold(u64::MAX, |menor, a| {
                a.marca_ms.map(|marca| menor.min(marca))
            })
            .filter(|marca| *marca != u64::MAX);
        Some(CapitalCartera {
            saldo_bruto,
            equity,
            disponible,
            marca_saldo,
            corte_margen_ms: datos.corte_margen_ms,
            sesion: e.sesion,
        })
    }

    /// CARTERA-2a: lectura REST COMPLETA de la cartera (assets[] +
    /// positions[]). A diferencia del stream, el REST sí cierra: un activo
    /// cacheado que no aparece en `activos` se retira, y `posiciones:
    /// None` (respuesta sin positions[]) deja la evidencia incompleta.
    /// No devuelve nada ni publica: es estado sombra.
    pub fn observar_cartera_rest(&self, lectura: &LecturaCartera) {
        let mut e = self.estado();
        Self::cartera_aplicar_rest(&mut e, lectura);
        e.revision_cartera = e.revision_cartera.wrapping_add(1);
        if e.cartera_v5 {
            e.margen_rest_v5 = None;
        }
        self.publicar_sombra_f1(&mut e, || DatoCarteraF1::Semilla(lectura.clone()));
    }

    /// CARTERA-2b: lectura REST ACOPLADA de la cartera (account + assetIndex
    /// ya frescos en el catálogo del llamador). Mismas validaciones que la
    /// REST operativa: era, sesión OMS y socket vigente; un ticket previo al
    /// socket nuevo se rechaza ([`Rechazo::OtroSocket`]) y un socket cerrado
    /// también. Sólo con ticket válido la cartera vuelve a COMPLETA (se
    /// apaga [`cartera_corte`](Self::cartera_necesita_resincronizar)).
    /// No toca el plano operativo USDT.
    pub fn aceptar_cartera_rest(
        &self,
        ticket: Ticket,
        sesion: u64,
        lectura: &LecturaCartera,
    ) -> Result<(), Rechazo> {
        self.aceptar_cartera_rest_con_orden(ticket, sesion, lectura, None)
    }

    pub(crate) fn aceptar_cartera_rest_con_orden(
        &self,
        ticket: Ticket,
        sesion: u64,
        lectura: &LecturaCartera,
        orden: Option<u64>,
    ) -> Result<(), Rechazo> {
        let mut e = self.estado();
        if ticket.era != e.era {
            return Err(Rechazo::OtraEra);
        }
        if sesion != e.sesion || ticket.sesion != e.sesion {
            return Err(Rechazo::OtraSesion {
                sesion,
                vigente: e.sesion,
            });
        }
        self.vigente(&e, ticket.era)?;
        if ticket.socket != e.socket || e.socket_cerrado {
            return Err(Rechazo::OtroSocket {
                socket: ticket.socket,
                vigente: e.socket,
            });
        }
        if e.cartera_v5
            && (ticket.revision_cartera != e.revision_cartera
                || orden.is_some_and(|orden| orden != e.orden_respuesta_rest_v5)
                || self.observadores_cartera_retirados.load(Ordering::Acquire))
        {
            return Err(Rechazo::SinOrden {
                componente: "cartera REST".into(),
            });
        }
        Self::cartera_aplicar_rest(&mut e, lectura);
        if e.cartera_v5 {
            e.revision_cartera = e.revision_cartera.wrapping_add(1);
            e.margen_rest_v5 = None;
            if !e.cartera_evidencia_incompleta {
                e.cartera_relevo = false;
            }
        }
        e.cartera_corte = false;
        Ok(())
    }

    fn admite_rest_f1(&self, e: &Estado, sello: Ticket, lectura: &LecturaCartera) -> bool {
        if self.uso_cartera_activo()
            || e.cartera_v5
            || self.vigente(e, sello.era).is_err()
            || e.socket_cerrado
            || Self::ticket_bajo(e) != sello
            || !(e.cartera_corte || e.cartera_evidencia_incompleta || e.cartera_relevo)
        {
            return false;
        }

        // Una marca positiva inaugura el orden de una fila. Si ambas marcas
        // son comparables, un cambio material exige avance estricto.
        let admite = |anterior: Option<u64>, nueva: Option<u64>, igual: bool| match (
            anterior.filter(|&t| t > 0),
            nueva.filter(|&t| t > 0),
        ) {
            (Some(a), Some(n)) => n > a || (n == a && igual),
            (None, Some(_)) => true,
            (_, None) => igual,
        };
        lectura.activos.iter().all(|(activo, fila)| {
            e.saldos_activo.get(activo).is_none_or(|previa| {
                admite(
                    previa.marca_ms,
                    fila.marca_ms,
                    previa.wallet_balance == fila.wallet_balance,
                )
            })
        }) && lectura.posiciones.as_ref().is_some_and(|posiciones| {
            posiciones.iter().all(|fila| {
                e.posiciones_cartera.get(&fila.clave).is_none_or(|previa| {
                    admite(
                        previa.marca_ms,
                        fila.marca_ms,
                        // El precio de marca puede mover el uPnL sin mover la posición.
                        previa.cantidad == fila.cantidad
                            && mismo_margen(
                                &fila.clave.0,
                                previa.margin_asset.as_deref(),
                                fila.margin_asset.as_deref(),
                            ),
                    )
                })
            })
        })
    }

    pub(crate) fn admite_candidato_rest_f1(&self, sello: Ticket, lectura: &LecturaCartera) -> bool {
        self.admite_rest_f1(&self.estado(), sello, lectura)
    }

    pub(crate) fn aceptar_candidato_rest_f1(
        &self,
        sello: Ticket,
        lectura: &LecturaCartera,
        catalogo: &mut ::execution_engine::colateral_index::CatalogoColateral,
        catalogo_rest: Option<::execution_engine::colateral_index::CatalogoColateral>,
        ahora: Instant,
        vigente: impl FnOnce() -> bool,
    ) -> Option<(Option<ObservacionCartera>, Ticket)> {
        let mut e = self.estado();
        if !self.admite_rest_f1(&e, sello, lectura) || !vigente() {
            return None;
        }
        if let Some(nuevo) = catalogo_rest {
            *catalogo = nuevo;
        }
        // Una confirmación sin marca no borra el orden ya acreditado.
        let mut lectura = lectura.clone();
        for (activo, fila) in &mut lectura.activos {
            if fila.marca_ms.is_none_or(|t| t == 0) {
                fila.marca_ms = e
                    .saldos_activo
                    .get(activo)
                    .and_then(|previa| previa.marca_ms);
            }
        }
        for fila in lectura.posiciones.iter_mut().flatten() {
            if fila.marca_ms.is_none_or(|t| t == 0) {
                fila.marca_ms = e
                    .posiciones_cartera
                    .get(&fila.clave)
                    .and_then(|previa| previa.marca_ms);
            }
        }
        Self::cartera_aplicar_rest(&mut e, &lectura);
        e.cartera_corte = false;
        e.cartera_relevo = false;
        self.cambio_de_cartera(&mut e);
        let obs = self.observacion_cartera_bajo_en(&mut e, catalogo, Some(ahora));
        self.publicar_sombra_f1(&mut e, || DatoCarteraF1::Restaura {
            lectura,
            completa: obs.as_ref().is_some_and(|foto| foto.completa),
        });
        Some((obs, Self::ticket_bajo(&e)))
    }

    pub fn activar_cartera_v5(&self) {
        self.estado().cartera_v5 = true;
    }

    pub fn vincular_catalogo_cartera_v5(
        &self,
        catalogo: &Arc<Mutex<::execution_engine::colateral_index::CatalogoColateral>>,
    ) {
        let _ = self.catalogo_cartera_v5.set(Arc::downgrade(catalogo));
    }

    pub(crate) fn guardar_margen_rest_v5(&self, orden: u64, muestra: MargenRestV5) -> bool {
        self.guardar_margen_rest_v5_bajo(&mut self.estado(), orden, muestra)
    }

    fn guardar_margen_rest_v5_bajo(
        &self,
        e: &mut Estado,
        orden: u64,
        mut muestra: MargenRestV5,
    ) -> bool {
        let ticket = muestra.ticket;
        if !e.cartera_v5
            || self.observadores_cartera_retirados.load(Ordering::Acquire)
            || self.vigente(e, ticket.era).is_err()
            || e.sesion != ticket.sesion
            || e.sesion != muestra.sesion
            || e.socket != ticket.socket
            || e.socket_cerrado
            || e.revision_cartera != ticket.revision_cartera
            || orden <= e.orden_respuesta_rest_v5
        {
            return false;
        }
        // Incluso un duplicado avanza el orden de respuesta, pero no su frescura.
        e.orden_respuesta_rest_v5 = orden;
        let previa = e.margen_rest_v5.as_ref().filter(|previa| {
            previa.ticket.socket == ticket.socket
                && previa.ticket.revision_cartera == ticket.revision_cartera
        });
        if muestra.total_usd.is_some()
            && (previa.is_some_and(|previa| previa.marca_ms > muestra.marca_ms)
                || e.saldos_activo
                    .values()
                    .filter_map(|fila| fila.marca_ms)
                    .chain(
                        e.posiciones_cartera
                            .values()
                            .filter_map(|fila| fila.marca_ms),
                    )
                    .any(|marca| marca > muestra.marca_ms))
        {
            return false;
        }
        if let Some(previa) = previa {
            if previa.marca_ms == muestra.marca_ms
                && previa.total_usd.map(f64::to_bits) == muestra.total_usd.map(f64::to_bits)
            {
                return true;
            }
            // Conserva la marca acreditada si la invalidacion no trae updateTime.
            muestra.marca_ms = muestra.marca_ms.max(previa.marca_ms);
        }
        e.margen_rest_v5 = Some(muestra);
        true
    }

    /// CARTERA-2b: `true` mientras la cartera deba resincronizarse de forma
    /// acoplada (socket privado cortado/reconectado o evidencia inválida).
    pub fn cartera_necesita_resincronizar(&self) -> bool {
        let e = self.estado();
        e.fotos_margen_pendientes > 0
            || e.cartera_corte
            || e.cartera_evidencia_incompleta
            || e.uso_pendiente_rest
    }

    /// CARTERA-2b: registra un flujo externo de UN activo (income
    /// `TRANSFER` y demás que cuenta `risk_engine::drawdown::es_flujo_externo`,
    /// crates/risk-engine/src/drawdown.rs). El host lo llamará en
    /// CARTERA-3/4; aquí no hay llamador nuevo. `importe` en unidades
    /// nativas del activo; `tran_id` deduplica (un repetido devuelve `false`
    /// y no cuenta). El flujo se consume en el siguiente paso entre dos
    /// observaciones completas de la cartera.
    pub fn registrar_flujo_externo(
        &self,
        activo: &str,
        importe: f64,
        marca_ms: Option<u64>,
        tran_id: &str,
    ) -> bool {
        if activo.is_empty() || tran_id.is_empty() || !importe.is_finite() {
            return false;
        }
        let mut e = self.estado();
        if !e.cartera_tranids.insert(tran_id.to_string()) {
            return false;
        }
        e.cartera_flujos.push(FlujoExternoCartera {
            activo: activo.to_string(),
            importe,
            marca_ms,
        });
        true
    }

    /// Registra el lote nativo y sus efectos bajo el mismo testigo de era.
    pub fn con_flujos_cartera_v5_de_era<'a, R>(
        &self,
        era: u64,
        flujos: impl IntoIterator<Item = (&'a str, f64, u64, u64)>,
        cobertura: Option<(u64, u64)>,
        publicar: impl FnOnce() -> R,
    ) -> Option<R> {
        let mut e = self.estado();
        self.vigente(&e, era).ok()?;
        if !e.cartera_v5 {
            return None;
        }
        for (activo, importe, marca_ms, id) in flujos {
            if id != 0
                && !activo.is_empty()
                && importe.is_finite()
                && e.cartera_tranids.insert(id.to_string())
            {
                e.cartera_flujos.push(FlujoExternoCartera {
                    activo: activo.to_ascii_uppercase(),
                    importe,
                    marca_ms: Some(marca_ms),
                });
            }
        }
        if let Some((desde, hasta)) = cobertura.filter(|(desde, hasta)| desde <= hasta) {
            let actual = &mut e.cartera_conciliacion.cobertura;
            if actual.is_none_or(|(_, anterior)| hasta >= anterior) {
                *actual = Some((desde, hasta));
            }
        }
        if let Some(mut a) = e.cartera_atrib.take() {
            Self::conciliar_cartera(&mut e, &mut a);
            e.cartera_atrib = Some(a);
        }
        Some(publicar())
    }

    /// CARTERA-2a: `ACCOUNT_UPDATE` completo del stream (TODOS los `B[]` y
    /// `P[]`). Sólo actualiza lo que el evento trae: un activo ausente
    /// CONSERVA su cache. Valida era y socket como el evento operativo
    /// (`socket` = el del socket que entregó el evento); un rechazo no
    /// toca nada. No publica nada (sombra F1).
    pub fn observar_cartera_stream(
        &self,
        era: u64,
        socket: u64,
        ev: &EventoCartera,
    ) -> Result<(), Rechazo> {
        // El freno y el mercado toman los candados en este mismo orden:
        // esperar el catalogo antes de aceptar el evento conserva la
        // version que se valora bajo contencion (CARTERA-4b).
        let catalogo = self
            .catalogo_cartera_v5
            .get()
            .filter(|_| !self.observadores_cartera_retirados.load(Ordering::Acquire))
            .and_then(Weak::upgrade);
        let catalogo = catalogo.as_ref().and_then(|c| c.lock().ok());
        let mut e = self.estado();
        self.vigente(&e, era)?;
        if socket != e.socket || e.socket_cerrado {
            return Err(Rechazo::OtroSocket {
                socket,
                vigente: e.socket,
            });
        }
        let uso = self.uso_cartera_activo();
        if uso {
            match ev.tiempo_ms.filter(|&marca| marca > 0) {
                // Un evento atrasado sólo se descarta si la cartera ya lo refleja: si la
                // lectura acreditada no lo traía, se aplica y se pide otra.
                Some(marca)
                    if (marca < e.corte_stream_uso || marca < e.corte_rest_uso)
                        && !Self::cartera_no_refleja(&e, ev, marca) =>
                {
                    return Ok(());
                }
                None if !ev.activos.is_empty() || !ev.posiciones.is_empty() => {
                    // Sin reloj no se puede ordenar este lote ni usarlo para borrar pérdidas.
                    e.cartera_evidencia_incompleta = true;
                    e.cartera_corte = true;
                    e.uso_corte_indeterminado = true;
                    self.vetar_respuesta_uso(&mut e);
                    return Ok(());
                }
                _ => {}
            }
        }
        self.cartera_aplicar_stream(&mut e, ev, uso);
        self.publicar_sombra_f1(&mut e, || DatoCarteraF1::Stream(ev.clone()));
        Self::conciliar_comisiones_nativas(&mut e);
        self.registrar_corte_stream_uso(&mut e, ev);
        self.cambio_de_cartera(&mut e);
        if e.cartera_v5 {
            // El evento se valora antes de que otro ACCOUNT_UPDATE lo sustituya.
            if let Some(catalogo) = catalogo.as_deref() {
                if !self.observadores_cartera_retirados.load(Ordering::Acquire) {
                    let _ = self.observacion_cartera_bajo(&mut e, catalogo);
                }
            }
        }
        Ok(())
    }

    /// Alguna fila del evento no es más vieja que la guardada y trae otro valor. Una orden
    /// llenada en dos partes da dos eventos con la misma marca: con otro valor, se aplica.
    fn cartera_no_refleja(e: &Estado, ev: &EventoCartera, marca: u64) -> bool {
        ev.activos.iter().any(|(activo, fila)| {
            fila.wallet_balance.is_some()
                && e.saldos_activo.get(activo).is_none_or(|previa| {
                    previa.marca_ms.is_none_or(|m| m <= marca)
                        && previa.wallet_balance != fila.wallet_balance
                })
        }) || ev.posiciones.iter().any(|fila| {
            let previa = e.posiciones_cartera.get(&fila.clave);
            previa
                .and_then(|p| p.marca_ms)
                .or_else(|| e.posiciones_cerradas_uso.get(&fila.clave).copied())
                .is_none_or(|m| m <= marca)
                && previa.map_or(Some(0.0), |p| p.cantidad) != fila.cantidad
        })
    }

    fn cartera_aplicar_stream(&self, e: &mut Estado, ev: &EventoCartera, uso: bool) {
        let marca_fila =
            |marca: Option<u64>| marca.filter(|&marca| !uso || marca > 0).or(ev.tiempo_ms);
        for (activo, fila) in &ev.activos {
            if activo.is_empty() {
                continue;
            }
            let marca = marca_fila(fila.marca_ms);
            if !self.cartera_saldo_reciente(e.saldos_activo.get(activo), marca) {
                continue;
            }
            let mut fusionada = Self::cartera_fusionar_saldo(e.saldos_activo.get(activo), fila);
            fusionada.marca_ms = marca.or(fusionada.marca_ms);
            e.saldos_activo.insert(activo.clone(), fusionada);
        }
        for f in &ev.posiciones {
            if f.cantidad.is_none()
                || (f.cantidad != Some(0.0) && f.upnl.is_none())
                || f.clave.0.is_empty()
            {
                e.cartera_evidencia_incompleta = true;
            }
            let marca = marca_fila(f.marca_ms);
            if uso {
                if e.posiciones_cartera
                    .get(&f.clave)
                    .and_then(|fila| fila.marca_ms)
                    .or_else(|| e.posiciones_cerradas_uso.get(&f.clave).copied())
                    .zip(marca)
                    .is_some_and(|(anterior, nueva)| nueva < anterior)
                {
                    continue;
                }
                if let (Some(0.0), Some(marca)) = (f.cantidad, marca) {
                    e.posiciones_cerradas_uso.insert(f.clave.clone(), marca);
                }
            }
            if f.cantidad == Some(0.0) {
                e.posiciones_cartera.remove(&f.clave);
            } else {
                let mut fila = f.clone();
                fila.marca_ms = if uso {
                    marca
                } else {
                    f.marca_ms
                        .filter(|&t| t > 0)
                        .or(ev.tiempo_ms.filter(|&t| t > 0))
                };
                e.posiciones_cartera.insert(f.clave.clone(), fila);
            }
        }
    }

    /// CARTERA-2a: activo de margen efectivo de una posición de la
    /// cartera: `marginAsset` si viene; si no, el activo cacheado cuyo
    /// nombre es el sufijo del símbolo (misma regla que
    /// [`margen_en_activo`]).
    fn cartera_activo_de_margen(
        &self,
        e: &Estado,
        simbolo: &str,
        margin_asset: Option<&str>,
    ) -> Option<String> {
        match margin_asset {
            Some(m) if !m.is_empty() => Some(m.to_string()),
            _ => e
                .saldos_activo
                .keys()
                .find(|a| margen_en_activo(simbolo, None, a))
                .cloned(),
        }
    }

    /// CARTERA-2a: observación de la cartera completa. `equity` =
    /// `max(0, suma valor_usdt)` de `CatalogoColateral::valor_usdt` por
    /// activo (equity nativo = walletBalance + upnl de sus posiciones).
    /// `completa = false` si falta precio fresco de algún activo, hay una
    /// posición inválida o una posición cuyo margen no tiene saldo
    /// cacheado: entonces `equity` es la estimación con el valor fresco o
    /// el de la última observación completa por activo (CARTERA-2c),
    /// acotada por el techo, y nunca un 0 inventado ni la parte conocida
    /// sola. No toca el plano operativo.
    pub fn observacion_cartera(
        &self,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
    ) -> Option<ObservacionCartera> {
        let mut e = self.estado();
        self.observacion_cartera_bajo(&mut e, catalogo)
    }

    /// Vincula la lectura que permite al cierre comprobar la sesion sin bloquear.
    pub fn vincular_testigo_cierre_v5(&self, f: impl Fn() -> Option<u64> + Send + Sync + 'static) {
        let _ = self.testigo_cierre_v5.set(Box::new(f));
    }

    /// Inhibe las publicaciones de resinc y telemetria sin esperar a su E/S.
    pub fn retirar_observadores_cartera_v5(&self) {
        self.observadores_cartera_retirados
            .store(true, Ordering::Release);
    }

    pub fn observacion_cartera_para_telemetria(
        &self,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
    ) -> Option<(Option<ObservacionCartera>, Ticket)> {
        let mut e = self.estado.try_lock().ok()?;
        if self.observadores_cartera_retirados.load(Ordering::Acquire)
            || !self.sesion_v5_sin_espera(&e)
        {
            return None;
        }
        let ticket = Ticket {
            era: e.era,
            sesion: e.sesion,
            socket: e.socket,
            generacion: e.generacion,
            revision_cartera: e.revision_cartera,
        };
        Some((self.observacion_cartera_bajo(&mut e, catalogo), ticket))
    }

    /// Lee y publica la evidencia patrimonial bajo el mismo candado que el relevo.
    /// El llamador toma primero el catalogo y la funcion no debe reentrar en el puente.
    pub fn con_cartera_del_freno<R>(
        &self,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
        f: impl FnOnce(Option<ObservacionCartera>, Option<f64>, Option<f64>) -> R,
    ) -> R {
        let mut e = self.estado();
        if self.vigente(&e, e.era).is_err() {
            return f(None, None, None);
        }
        self.cartera_del_freno_bajo(&mut e, catalogo, f)
    }

    pub fn intentar_con_cartera_del_freno<R>(
        &self,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
        f: impl FnOnce(Option<ObservacionCartera>, Option<f64>, Option<f64>) -> R,
    ) -> Option<R> {
        let mut e = self.estado.try_lock().ok()?;
        if !self.sesion_v5_sin_espera(&e) {
            return None;
        }
        Some(self.cartera_del_freno_bajo(&mut e, catalogo, f))
    }

    fn sesion_v5_sin_espera(&self, e: &Estado) -> bool {
        self.testigo.get().is_none()
            || self.testigo_cierre_v5.get().and_then(|intentar| intentar()) == Some(e.sesion)
    }

    fn cartera_del_freno_bajo<R>(
        &self,
        e: &mut Estado,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
        f: impl FnOnce(Option<ObservacionCartera>, Option<f64>, Option<f64>) -> R,
    ) -> R {
        let observacion = self.observacion_cartera_bajo(e, catalogo);
        let respaldo = e.margen_rest_v5.as_ref().filter(|m| {
            m.ticket.socket == e.socket && !e.socket_cerrado
                && m.ticket.revision_cartera == e.revision_cartera
                && m.recibido.elapsed()
                    <= ::execution_engine::colateral_index::CatalogoColateral::ventana_frescura_rest()
        }).and_then(|m| {
            let usdt = catalogo.fila_activo("USDT")?;
            if !catalogo.es_fresca(usdt, std::time::Instant::now()) {
                return None;
            }
            let equity = m.total_usd? / usdt.index;
            equity.is_finite().then_some(equity.max(0.0))
        });
        f(observacion, e.pico_completo_v5, respaldo)
    }

    /// Lado bid/ask de la ultima cartera completa al valorar un flujo posterior.
    pub fn signo_para_flujo(&self, activo: &str, marca_flujo: u64) -> Option<f64> {
        let estado = self.estado();
        let atribucion = estado.cartera_atrib.as_ref()?;
        if atribucion.marca_prev? > marca_flujo {
            return None;
        }
        let (saldo, upnl, _) = atribucion.prev.get(activo)?;
        let patrimonio = saldo + upnl;
        patrimonio
            .is_finite()
            .then_some(if patrimonio < 0.0 { -1.0 } else { 1.0 })
    }

    pub fn observacion_cartera_f1_en(
        &self,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
        ahora: Instant,
    ) -> (Option<ObservacionCartera>, Ticket) {
        let mut e = self.estado();
        let obs = self.observacion_cartera_bajo_en(&mut e, catalogo, Some(ahora));
        (obs, Self::ticket_bajo(&e))
    }

    /// Sella B/P, la foto y su envío a la cola en la misma sección crítica.
    /// El host conserva el catálogo fijado durante esta llamada.
    pub fn observacion_cartera_f1_en_y_emitir(
        &self,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
        reloj: impl FnOnce() -> Instant,
        emitir: impl FnOnce(Instant, Option<&ObservacionCartera>, bool, bool),
    ) -> (Option<ObservacionCartera>, Ticket, Instant) {
        let mut e = self.estado();
        let sello = reloj();
        let obs = self.observacion_cartera_bajo_en(&mut e, catalogo, Some(sello));
        emitir(
            sello,
            obs.as_ref(),
            e.cartera_corte,
            e.cartera_evidencia_incompleta,
        );
        (obs, Self::ticket_bajo(&e), sello)
    }

    fn observacion_cartera_bajo(
        &self,
        e: &mut Estado,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
    ) -> Option<ObservacionCartera> {
        self.observacion_cartera_bajo_en(e, catalogo, None)
    }

    fn observacion_cartera_bajo_en(
        &self,
        e: &mut Estado,
        catalogo: &::execution_engine::colateral_index::CatalogoColateral,
        ahora_f1: Option<Instant>,
    ) -> Option<ObservacionCartera> {
        let valorar = |activo: &str, nativo| match ahora_f1 {
            Some(t) => catalogo.valor_usdt_en(activo, nativo, t),
            None => catalogo.valor_usdt(activo, nativo),
        };
        if e.saldos_activo.is_empty() && !e.cartera_relevo {
            return None;
        }
        // PnL no realizado por activo de margen.
        let mut upnl_por_activo: HashMap<String, f64> = HashMap::new();
        let mut pasivo_por_activo: HashMap<String, f64> = HashMap::new();
        let mut con_posicion: HashSet<String> = HashSet::new();
        let mut pos_invalida_activo: HashSet<String> = HashSet::new();
        let uso = self.uso_cartera_activo.load(Ordering::Acquire);
        let usa_activo = |activo: &str| -> Option<bool> {
            if uso {
                e.uso_cartera.as_ref()?.elegibilidad.get(activo).copied()
            } else {
                Some(true)
            }
        };
        let cartera_sin_elegibilidad = uso && e.uso_cartera.is_none();
        let mut invalida = e.cartera_evidencia_incompleta || cartera_sin_elegibilidad;
        let mut pasivo_huerfano = false;
        for (clave, p) in &e.posiciones_cartera {
            let cerrada = p.cantidad == Some(0.0);
            let cant_valida = p.cantidad.is_some_and(|c| c.is_finite());
            if !cant_valida || (!cerrada && p.upnl.is_none()) {
                invalida = true;
            }
            if cerrada {
                continue;
            }
            let margen = self
                .cartera_activo_de_margen(e, &clave.0, p.margin_asset.as_deref())
                .filter(|a| e.saldos_activo.contains_key(a));
            let upnl = p.upnl.filter(|u| u.is_finite());
            if uso && margen.is_none() && (!cant_valida || upnl.is_none_or(|u| u < 0.0)) {
                pasivo_huerfano = true;
            }
            if let Some(ref a) = margen {
                if usa_activo(a).is_none() {
                    invalida = true;
                }
                con_posicion.insert(a.clone());
                if !cant_valida {
                    pos_invalida_activo.insert(a.clone());
                }
            }
            let Some(upnl) = upnl else {
                invalida = true;
                if let Some(a) = margen {
                    pos_invalida_activo.insert(a);
                }
                continue;
            };
            match margen {
                Some(a) => {
                    if uso && upnl < 0.0 {
                        *pasivo_por_activo.entry(a.clone()).or_insert(0.0) += upnl;
                    }
                    *upnl_por_activo.entry(a).or_insert(0.0) += upnl;
                }
                None => invalida = true,
            }
        }
        let mut nombres: Vec<&String> = e.saldos_activo.keys().collect();
        nombres.sort();
        let mut activos_obs = Vec::with_capacity(nombres.len());
        let mut suma = 0.0;
        let mut completo = !invalida && !e.cartera_corte && !e.cartera_relevo;
        let mut credito_patrimonio_sin_permiso = false;
        let mut credito_wallet_sin_permiso = false;
        let mut patrimonio_sin_referencia = false;
        let mut wallet_sin_referencia = false;
        let mut falta_wallet = false;
        // CARTERA-2c (subcaso 2c): activos en cero sin margen; valen 0.0
        // sin cotización y se omiten del snapshot de atribución (sus
        // términos son 0).
        let mut cero_sin_cotizacion: HashSet<String> = HashSet::new();
        // CARTERA-2b: FX_i(t) por activo y E USDT-eq cruda (suma eq*FX),
        // para la atribución sombra. No toca `suma`/`equity` de arriba.
        let mut fx_por_activo: HashMap<String, f64> = HashMap::new();
        let mut e_bruta = 0.0;
        for nombre in nombres {
            let Some(saldo) = e.saldos_activo.get(nombre) else {
                continue;
            };
            let efectivo = usa_activo(nombre);
            if efectivo.is_none() && saldo.wallet_balance != Some(0.0) {
                completo = false;
            }
            let wb = match saldo.wallet_balance {
                Some(w) if w.is_finite() => w,
                _ => {
                    completo = false;
                    falta_wallet = true;
                    continue;
                }
            };
            let upnl = upnl_por_activo.get(nombre).copied().unwrap_or(0.0);
            let pasivo = pasivo_por_activo.get(nombre).copied().unwrap_or(0.0);
            let credito_wallet = efectivo.is_none() && wb > 0.0;
            // En la misma fila se conserva el pasivo sin compensarlo con
            // créditos de permiso desconocido. El wallet se evalúa aparte.
            let credito_patrimonio = efectivo.is_none()
                && wb >= 0.0
                && pasivo == 0.0
                && !pos_invalida_activo.contains(nombre)
                && (credito_wallet || upnl > 0.0);
            if credito_patrimonio {
                credito_patrimonio_sin_permiso = true;
                patrimonio_sin_referencia |= e.techo_cartera.is_none()
                    || e.valores_ultima_completa
                        .get(nombre)
                        .is_some_and(|v| *v > 0.0);
            }
            if credito_wallet {
                credito_wallet_sin_permiso = true;
                wallet_sin_referencia |= e.referencia_wallet.as_ref().is_none_or(|referencia| {
                    referencia.por_activo.get(nombre).is_some_and(|v| *v > 0.0)
                });
            }
            let equity_nativa = wb + upnl;
            // Un activo no habilitado aporta los pasivos observados sin compensarlos
            // con créditos de wallet o PnL que el venue no habilitó como colateral.
            let nativa_valorada = if efectivo == Some(true) {
                equity_nativa
            } else {
                wb.min(0.0) + pasivo
            };
            // CARTERA-2c (subcaso 2c): `wb == 0.0` exacto y sin posiciones
            // abiertas con margen en el activo: vale 0.0 sin pedir
            // cotización y NO invalida la cartera.
            let en_cero = !credito_patrimonio
                && (wb == 0.0 || efectivo != Some(true))
                && nativa_valorada == 0.0
                && !con_posicion.contains(nombre);
            let valor = if en_cero {
                cero_sin_cotizacion.insert(nombre.clone());
                Some(0.0)
            } else if credito_patrimonio || pos_invalida_activo.contains(nombre) {
                None
            } else {
                valorar(nombre, nativa_valorada)
            };
            if valor.is_none() {
                completo = false;
            }
            if let Some(v) = valor {
                if v.is_finite() {
                    suma += v;
                } else {
                    completo = false;
                }
            }
            let precio_efectivo = match (valor, nativa_valorada) {
                (Some(v), eq) if eq != 0.0 && eq.is_finite() => Some(v / eq),
                _ => None,
            };
            // CARTERA-2b: FX_i(t) = el factor de `valor_usdt` para el signo
            // de (wb + upnl); USDT con equity >= 0 vale 1.0 exacto. El
            // activo en cero del subcaso 2c se omite: sus términos son 0
            // y no puede invalidar la cartera.
            if !en_cero {
                let signo = if nativa_valorada < 0.0 { -1.0 } else { 1.0 };
                match valorar(nombre, signo) {
                    Some(v) => {
                        let f = v / signo;
                        if f.is_finite() {
                            fx_por_activo.insert(nombre.clone(), f);
                            if equity_nativa.is_finite() {
                                e_bruta += nativa_valorada * f;
                            }
                        } else {
                            completo = false;
                        }
                    }
                    None => completo = false,
                }
            }
            activos_obs.push(ActivoCarteraObs {
                activo: nombre.clone(),
                saldo: wb,
                upnl,
                equity_nativa,
                valor_usdt: valor,
                precio_efectivo,
                marca_ms: saldo.marca_ms,
            });
        }
        // CARTERA-2c: valores frescos por activo (sólo finitos), para la
        // estimación de la observación incompleta.
        let valores_actuales: HashMap<String, f64> = activos_obs
            .iter()
            .filter_map(|a| {
                a.valor_usdt
                    .filter(|v| v.is_finite())
                    .map(|v| (a.activo.clone(), v))
            })
            .collect();
        if !suma.is_finite() || !e_bruta.is_finite() {
            completo = false;
        }
        let equity = if completo {
            let eq = suma.max(0.0);
            e.techo_cartera = Some(eq);
            if e.cartera_v5 {
                e.pico_completo_v5 = Some(e.pico_completo_v5.map_or(eq, |pico| pico.max(eq)));
            }
            // CARTERA-2c: al cerrar cada observación COMPLETA se guarda el
            // mapa activo -> valor_usdt de los activos valorados (los
            // `cero_sin_cotizacion` no tuvieron cotización real).
            e.valores_ultima_completa = activos_obs
                .iter()
                .filter(|a| !cero_sin_cotizacion.contains(&a.activo))
                .filter_map(|a| a.valor_usdt.map(|v| (a.activo.clone(), v)))
                .collect();
            Some(eq)
        } else if pasivo_huerfano || cartera_sin_elegibilidad || patrimonio_sin_referencia {
            None
        } else {
            // CARTERA-2c: la incompleta NO publica la parte conocida (caída
            // falsa): estima con el valor fresco del activo o, si no lo
            // tiene, con el de la última completa. Si algún activo sin
            // precio fresco tampoco tiene valor previo no hay estimación:
            // equity = techo (o None), nunca un 0 inventado.
            let mut estimacion = Some(if e.cartera_relevo {
                e.valores_ultima_completa
                    .iter()
                    .filter(|(nombre, _)| !e.saldos_activo.contains_key(*nombre))
                    .map(|(_, valor)| *valor)
                    .sum()
            } else {
                0.0
            });
            let mut requiere_valoracion_actual = false;
            for (nombre, saldo) in &e.saldos_activo {
                if uso {
                    let elegible = usa_activo(nombre) == Some(true);
                    let upnl = upnl_por_activo.get(nombre).copied().unwrap_or(0.0);
                    let requiere_valor_actual = !saldo.wallet_balance.is_some_and(|wb| {
                        wb.is_finite() && wb >= 0.0 && (!elegible || (wb + upnl).is_finite())
                    }) || pasivo_por_activo.contains_key(nombre)
                        || pos_invalida_activo.contains(nombre);
                    if !requiere_valor_actual && !elegible {
                        continue;
                    }
                    if requiere_valor_actual {
                        requiere_valoracion_actual = true;
                        // Un valor anterior podría ser de antes de aparecer la deuda.
                        if !valores_actuales.contains_key(nombre) {
                            estimacion = None;
                            break;
                        }
                    }
                }
                match valores_actuales
                    .get(nombre)
                    .or_else(|| e.valores_ultima_completa.get(nombre))
                {
                    Some(v) => estimacion = estimacion.map(|s| s + *v),
                    None => {
                        estimacion = None;
                        if !uso {
                            break;
                        }
                    }
                }
            }
            match (estimacion.filter(|s| s.is_finite()), e.techo_cartera) {
                // Un crédito en un activo nuevo o antes en cero puede explicar
                // la diferencia. La parte conocida debe sostener el techo.
                (Some(est), Some(t)) if credito_patrimonio_sin_permiso && est < t => None,
                (Some(est), Some(t)) => Some(t.min(est.max(0.0))),
                (Some(est), None) => Some(est.max(0.0)),
                (None, _) if requiere_valoracion_actual || credito_patrimonio_sin_permiso => None,
                (None, t) => t,
            }
        };
        // En F2 el signo del wallet elige su propio lado, independiente del PnL.
        let mut valores_wallet = (uso && completo).then(HashMap::new);
        let saldo_cartera =
            if uso && (cartera_sin_elegibilidad || wallet_sin_referencia || falta_wallet) {
                None
            } else {
                activos_obs
                    .iter()
                    .try_fold(0.0, |suma, activo| {
                        if uso {
                            let valor = if activo.saldo == 0.0
                                || (activo.saldo > 0.0 && usa_activo(&activo.activo) != Some(true))
                            {
                                0.0
                            } else {
                                catalogo.valor_usdt(&activo.activo, activo.saldo)?
                            };
                            if let Some(valores) = &mut valores_wallet {
                                valores.insert(activo.activo.clone(), valor);
                            }
                            let total = suma + valor;
                            return total.is_finite().then_some(total);
                        }
                        match fx_por_activo.get(&activo.activo) {
                            Some(fx) => Some(suma + activo.saldo * fx),
                            None if cero_sin_cotizacion.contains(&activo.activo) => Some(suma),
                            None => None,
                        }
                    })
                    .filter(|&saldo| {
                        !credito_wallet_sin_permiso
                            || e.referencia_wallet
                                .as_ref()
                                .is_some_and(|referencia| saldo >= referencia.total)
                    })
            };
        // CARTERA-2b: paso de atribución sólo entre dos completas
        // consecutivas (una incompleta no avanza: la siguiente completa
        // enlaza con la última guardada).
        if completo {
            if uso {
                e.referencia_wallet = saldo_cartera
                    .zip(valores_wallet)
                    .map(|(total, por_activo)| ReferenciaWallet { total, por_activo });
            }
            let marca = activos_obs.iter().filter_map(|a| a.marca_ms).max();
            let snap: Vec<(String, f64, f64, f64)> = activos_obs
                .iter()
                .filter_map(|a| {
                    let fx = *fx_por_activo.get(&a.activo)?;
                    let (saldo, pnl) = if usa_activo(&a.activo) == Some(false) {
                        (
                            a.saldo.min(0.0),
                            pasivo_por_activo.get(&a.activo).copied().unwrap_or(0.0),
                        )
                    } else {
                        (a.saldo, a.upnl)
                    };
                    Some((a.activo.clone(), saldo, pnl, fx))
                })
                .collect();
            let marcas = if e.cartera_v5 {
                activos_obs
                    .iter()
                    .filter_map(|a| a.marca_ms.map(|m| (a.activo.clone(), m)))
                    .collect()
            } else {
                HashMap::new()
            };
            Self::cartera_paso(e, &snap, e_bruta, marca, marcas);
        }
        let (pnl_t, reval, flujo, t0) =
            e.cartera_atrib.as_ref().map_or((0.0, 0.0, 0.0, None), |a| {
                (
                    if e.cartera_v5 && e.cartera_conciliacion.tiene_pendientes() {
                        f64::NAN
                    } else {
                        a.pnl_trading_acum
                    },
                    a.reval_colateral_acum,
                    a.flujo_externo_acum,
                    a.t0_ms,
                )
            });
        let residuo_acum = e.cartera_atrib.as_ref().map(|a| {
            a.e_actual - a.e0 - (a.pnl_trading_acum + a.reval_colateral_acum + a.flujo_externo_acum)
        });
        // MARGEN_LIBRE_CARTERA = suma margin_available_i * FX_i (factor
        // positivo); `None` si algún activo cacheado no lo trae.
        let mut margen_libre_cartera = Some(0.0);
        for (nombre, fila) in &e.saldos_activo {
            let aplica = match (fila.margin_available, valorar(nombre, 1.0)) {
                (Some(ma), Some(fx)) if ma.is_finite() && fx.is_finite() => {
                    margen_libre_cartera = margen_libre_cartera.map(|s| s + ma * fx);
                    true
                }
                _ => false,
            };
            if !aplica {
                margen_libre_cartera = None;
                break;
            }
        }
        Some(ObservacionCartera {
            equity,
            completa: completo,
            techo: e.techo_cartera,
            activos: activos_obs,
            pnl_trading_acum: pnl_t,
            reval_colateral_acum: reval,
            flujo_externo_acum: flujo,
            residuo_acum,
            t0_ms: t0,
            saldo_cartera,
            margen_libre_cartera,
        })
    }

    /// CARTERA-2b: un paso de atribución entre la última observación
    /// COMPLETA guardada y la nueva (`snap` ordenado por activo con
    /// (wb, upnl, FX)). `e_actual` es la E USDT-eq de la nueva. Los flujos
    /// externos pendientes del activo se descuentan del cambio de saldo
    /// (`dwb_trading = dwb - dwb_flujo`). Una lectura repetida sin cambios
    /// no da paso (no cuenta dos veces). Nada de esto alimenta el plano
    /// operativo.
    fn cartera_paso(
        e: &mut Estado,
        snap: &[(String, f64, f64, f64)],
        e_actual: f64,
        marca: Option<u64>,
        marcas: HashMap<String, u64>,
    ) {
        let Some(mut a) = e.cartera_atrib.take() else {
            if e.cartera_v5 {
                e.cartera_conciliacion.inicio_por_activo = marcas.clone();
                e.cartera_conciliacion.marcas = marcas;
            }
            e.cartera_atrib = Some(AtribucionCartera {
                prev: snap
                    .iter()
                    .map(|(n, w, u, f)| (n.clone(), (*w, *u, *f)))
                    .collect(),
                marca_prev: marca,
                t0_ms: marca,
                e0: e_actual,
                e_actual,
                pnl_trading_acum: 0.0,
                reval_colateral_acum: 0.0,
                flujo_externo_acum: 0.0,
            });
            return;
        };
        let cur: HashMap<String, (f64, f64, f64)> = snap
            .iter()
            .map(|(n, w, u, f)| (n.clone(), (*w, *u, *f)))
            .collect();
        if e.cartera_v5 {
            Self::registrar_intervalos_cartera(e, &a.prev, &cur, marcas);
        }
        // Misma lectura otra vez: no hay PnL ni reval nuevos.
        if a.prev.len() == cur.len()
            && cur
                .iter()
                .all(|(n, v)| a.prev.get(n).is_some_and(|p| *p == *v))
        {
            a.e_actual = e_actual;
            if e.cartera_v5 {
                Self::conciliar_cartera(e, &mut a);
            }
            e.cartera_atrib = Some(a);
            return;
        }
        let mut flujos: HashMap<String, f64> = HashMap::new();
        if !e.cartera_v5 {
            // La sombra F1 conserva su atribucion historica.
            e.cartera_flujos.retain(|f| {
                if a.prev.contains_key(&f.activo) || cur.contains_key(&f.activo) {
                    *flujos.entry(f.activo.clone()).or_insert(0.0) += f.importe;
                    false
                } else {
                    true
                }
            });
        }
        let mut nombres: Vec<&String> = a.prev.keys().chain(cur.keys()).collect();
        nombres.sort();
        nombres.dedup();
        let mut pnl = 0.0;
        let mut reval = 0.0;
        let mut flujo = 0.0;
        for n in nombres {
            let en_prev = a.prev.get(n).copied();
            let en_cur = cur.get(n).copied();
            // Un activo ausente en un extremo cuenta con wb = upnl = 0 y
            // el FX del extremo donde está (su contribución es 0 igual).
            let (wb0, up0, fx0) = en_prev.unwrap_or((0.0, 0.0, en_cur.map(|c| c.2).unwrap_or(0.0)));
            let (wb1, up1, fx1) = en_cur.unwrap_or((0.0, 0.0, fx0));
            let dwb_flujo = flujos.get(n).copied().unwrap_or(0.0);
            let dwb_trading = (wb1 - wb0) - dwb_flujo;
            let dupnl = up1 - up0;
            pnl += (dwb_trading + dupnl) * fx0;
            reval += (wb1 + up1) * (fx1 - fx0);
            flujo += dwb_flujo * fx0;
        }
        a.pnl_trading_acum += pnl;
        a.reval_colateral_acum += reval;
        a.flujo_externo_acum += flujo;
        a.e_actual = e_actual;
        a.prev = cur;
        a.marca_prev = marca;
        if e.cartera_v5 {
            Self::conciliar_cartera(e, &mut a);
        }
        e.cartera_atrib = Some(a);
    }

    fn registrar_intervalos_cartera(
        e: &mut Estado,
        anterior: &HashMap<String, (f64, f64, f64)>,
        actual: &HashMap<String, (f64, f64, f64)>,
        marcas: HashMap<String, u64>,
    ) {
        let c = &mut e.cartera_conciliacion;
        for (activo, &(saldo, _, fx)) in anterior {
            let actual = actual.get(activo);
            let cambio = actual.map_or(0.0, |a| a.0) != saldo;
            let intervalo = c.marcas.get(activo).zip(marcas.get(activo));
            match intervalo {
                Some((&desde_ms, &hasta_ms)) if desde_ms < hasta_ms => {
                    c.intervalos.push(IntervaloCartera {
                        activo: activo.clone(),
                        desde_ms,
                        hasta_ms,
                        fx_anterior: fx,
                        pendiente: cambio,
                    });
                }
                _ if cambio => c.incierta = true,
                _ => {}
            }
        }
        if actual
            .iter()
            .any(|(activo, a)| !anterior.contains_key(activo) && a.0 != 0.0)
        {
            c.incierta = true;
        }
        c.marcas = marcas;
    }

    fn conciliar_cartera(e: &mut Estado, a: &mut AtribucionCartera) {
        let c = &mut e.cartera_conciliacion;
        e.cartera_flujos.retain(|f| {
            let Some(marca) = f.marca_ms else {
                c.incierta = true;
                return false;
            };
            if c.inicio_por_activo
                .get(&f.activo)
                .is_some_and(|inicio| marca <= *inicio)
            {
                return false;
            }
            if let Some(i) = c
                .intervalos
                .iter()
                .find(|i| i.activo == f.activo && i.desde_ms < marca && marca <= i.hasta_ms)
            {
                let valor = f.importe * i.fx_anterior;
                if valor.is_finite() {
                    a.pnl_trading_acum -= valor;
                    a.flujo_externo_acum += valor;
                } else {
                    c.incierta = true;
                }
                return false;
            }
            if c.cobertura.is_some_and(|(desde, _)| marca < desde) {
                c.incierta = true;
                return false;
            }
            true
        });
        if let Some((desde, hasta)) = c.cobertura {
            for i in &mut c.intervalos {
                if desde <= i.desde_ms && i.hasta_ms <= hasta {
                    i.pendiente = false;
                }
            }
            c.incierta |= c
                .intervalos
                .iter()
                .any(|i| i.hasta_ms < desde && i.pendiente);
            c.intervalos.retain(|i| i.hasta_ms >= desde);
        }
    }
}

/// Activo de margen de una posición del stream: el campo `ma` si viene; si
/// no, el sufijo del símbolo (USDⓈ-M: `BTCUSDT` → USDT, `BTCUSDC` → USDC).
pub fn margen_en_activo(simbolo: &str, ma: Option<&str>, activo: &str) -> bool {
    match ma {
        Some(m) if !m.is_empty() => m == activo,
        _ => simbolo.ends_with(activo),
    }
}

/// ¿Dicen el mismo activo de margen el stream y la REST? El stream trae `ma`; `/fapi/v2/account` no trae
/// el campo, y callar no es contradecir: vale el sufijo del símbolo.
fn mismo_margen(simbolo: &str, una: Option<&str>, otra: Option<&str>) -> bool {
    fn dice(m: Option<&str>) -> Option<&str> {
        m.filter(|m| !m.is_empty())
    }
    match (dice(una), dice(otra)) {
        (Some(a), Some(b)) => a == b,
        (Some(m), None) | (None, Some(m)) => margen_en_activo(simbolo, None, m),
        (None, None) => true,
    }
}

#[cfg(test)]
mod cartera2a_tests {
    use super::*;

    // Unidad candidata para el módulo existente puente_cuenta::cartera2a_tests.
    #[test]
    fn f7_testigo_no_sigue_socket_actual() {
        use super::{PuenteCuenta, Rechazo};

        let sesion = 7_u64;
        let puente = PuenteCuenta::con_sesion(sesion);
        let era = puente.era();
        let inicial = puente.socket();

        let primero = puente
            .abrir_socket_con_testigo(era)
            .expect("la primera apertura en su era debe entregar un testigo");
        let esperado = (era, sesion, inicial + 1);
        assert_eq!(primero.partes(), esperado);
        {
            let estado = puente.estado();
            assert_eq!(estado.socket, inicial + 1);
            assert!(!estado.socket_cerrado);
            assert!(estado.cartera_corte);
        }

        let segundo = puente
            .abrir_socket(era)
            .expect("el wrapper legacy debe entregar el número de su apertura");
        assert_eq!(segundo, inicial + 2);
        assert_eq!(puente.socket(), segundo);
        assert_eq!(primero.partes(), esperado);

        let rechazo = puente.abrir_socket_con_testigo(era + 1);
        assert!(matches!(rechazo, Err(Rechazo::OtraEra)));
        assert_eq!(puente.socket(), segundo);
        assert_eq!(primero.partes(), esperado);

        puente
            .perdida_socket(era)
            .expect("el corte vigente debe cerrar el socket");
        let cerrado = segundo + 1;
        {
            let estado = puente.estado();
            assert_eq!(estado.socket, cerrado);
            assert!(estado.socket_cerrado);
        }
        puente
            .reconexion(era)
            .expect("el wrapper legacy debe reabrir el socket");
        {
            let estado = puente.estado();
            assert_eq!(estado.socket, cerrado + 1);
            assert!(!estado.socket_cerrado);
            assert!(estado.cartera_corte);
        }
        assert_eq!(primero.partes(), esperado);
    }
    use ::execution_engine::colateral_index::{CatalogoColateral, OrigenPrecio, PrecioColateral};
    use std::time::{Duration, Instant};

    fn catalogo_vacio() -> CatalogoColateral {
        CatalogoColateral::con_ventanas(Duration::from_secs(60), Duration::from_secs(60))
    }

    fn precio(simbolo: &str, activo: &str, index: f64) -> PrecioColateral {
        PrecioColateral {
            simbolo: simbolo.to_string(),
            activo: activo.to_string(),
            index,
            bid_buffer: 0.0,
            ask_buffer: 0.0,
            bid_rate: index,
            ask_rate: index,
            marca_exchange_ms: 1,
            recibido_mono: Instant::now(),
            origen: OrigenPrecio::Mercado,
        }
    }

    fn catalogo_con_pares() -> CatalogoColateral {
        let mut c = catalogo_vacio();
        c.insertar(precio("BTCUSD", "BTC", 50_000.0));
        c.insertar(precio("USDTUSD", "USDT", 1.0));
        c
    }

    fn saldo(wb: f64) -> FilaSaldoActivo {
        FilaSaldoActivo {
            wallet_balance: Some(wb),
            ..FilaSaldoActivo::default()
        }
    }

    fn lectura(usdt: f64, btc: Option<f64>) -> LecturaCartera {
        let mut activos = vec![("USDT".to_string(), saldo(usdt))];
        if let Some(b) = btc {
            activos.push(("BTC".to_string(), saldo(b)));
        }
        LecturaCartera {
            activos,
            posiciones: Some(Vec::new()),
        }
    }

    fn equity_de(o: &ObservacionCartera) -> f64 {
        o.equity.expect("observacion_cartera sin equity")
    }

    /// REST y stream con las mismas marcas y precios dan la misma
    /// EQUITY_CARTERA dentro de `mismo_saldo`.
    #[test]
    fn cartera_rest_ws_coherencia_contract() {
        let catalogo = catalogo_con_pares();
        let p_rest = PuenteCuenta::new();
        p_rest.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        let e_rest = equity_de(&p_rest.observacion_cartera(&catalogo).expect("obs"));

        let p_ws = PuenteCuenta::new();
        let ev = EventoCartera {
            tiempo_ms: Some(1_700_000_000_000),
            activos: vec![
                ("USDT".to_string(), saldo(1_000.0)),
                ("BTC".to_string(), saldo(0.5)),
            ],
            posiciones: Vec::new(),
        };
        p_ws.observar_cartera_stream(1, 0, &ev)
            .expect("stream aceptado");
        let e_ws = equity_de(&p_ws.observacion_cartera(&catalogo).expect("obs"));

        assert!(mismo_saldo(e_rest, e_ws), "REST {e_rest} vs WS {e_ws}");
        // USDT 1000 + BTC 0.5 * 50000 = 26 000 USDT.
        assert!(mismo_saldo(e_rest, 26_000.0));
    }

    /// Un activo no USDT sin assetIndex fresco deja la cartera INCOMPLETA:
    /// el techo se conserva y la equity nunca es un 0 inventado.
    #[test]
    fn cartera_sin_precio_o_descuento_incompleta_contract() {
        // Primero completa: USDT + BTC con precio -> techo = equity completa.
        let p = PuenteCuenta::new();
        p.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        let completa = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(completa.completa);
        let techo = equity_de(&completa);

        // Ahora entra un activo nuevo (ETH) sin precio en el catálogo.
        let mut l2 = lectura(1_000.0, Some(0.5));
        l2.activos.push(("ETH".to_string(), saldo(2.0)));
        p.observar_cartera_rest(&l2);
        let obs = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(
            !obs.completa,
            "ETH sin precio debe dejar la cartera incompleta"
        );
        let eq = equity_de(&obs);
        assert!(eq > 0.0, "nunca un 0 inventado: {eq}");
        assert!(
            eq <= techo,
            "la equity incompleta no supera el techo {techo}: {eq}"
        );
        assert_eq!(obs.techo, Some(techo));
        // El desglose muestra ETH sin valor USDT.
        let eth = obs
            .activos
            .iter()
            .find(|a| a.activo == "ETH")
            .expect("ETH en desglose");
        assert_eq!(eth.valor_usdt, None);
    }

    /// Un ACCOUNT_UPDATE con sólo USDT en B[] no borra el BTC de la cache.
    #[test]
    fn cartera_b_parcial_conserva_cache() {
        let p = PuenteCuenta::new();
        p.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        let ev = EventoCartera {
            tiempo_ms: Some(1_700_000_000_001),
            activos: vec![("USDT".to_string(), saldo(900.0))],
            posiciones: Vec::new(),
        };
        p.observar_cartera_stream(1, 0, &ev)
            .expect("stream aceptado");
        let obs = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        let btc = obs
            .activos
            .iter()
            .find(|a| a.activo == "BTC")
            .expect("BTC conservado");
        assert!(mismo_saldo(btc.saldo, 0.5), "BTC wb={}", btc.saldo);
        let usdt = obs
            .activos
            .iter()
            .find(|a| a.activo == "USDT")
            .expect("USDT");
        assert!(mismo_saldo(usdt.saldo, 900.0));
        // Y el REST posterior sí cierra: sin BTC en la lectura, sale de la cache.
        p.observar_cartera_rest(&lectura(900.0, None));
        let obs2 = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(obs2.activos.iter().all(|a| a.activo != "BTC"));
    }
}

#[cfg(test)]
mod cartera2b_tests {
    use super::*;
    use ::execution_engine::colateral_index::{CatalogoColateral, OrigenPrecio, PrecioColateral};
    use std::time::{Duration, Instant};

    fn catalogo_vacio() -> CatalogoColateral {
        CatalogoColateral::con_ventanas(Duration::from_secs(60), Duration::from_secs(60))
    }

    fn precio_marca(simbolo: &str, activo: &str, index: f64, marca: u64) -> PrecioColateral {
        PrecioColateral {
            simbolo: simbolo.to_string(),
            activo: activo.to_string(),
            index,
            bid_buffer: 0.0,
            ask_buffer: 0.0,
            bid_rate: index,
            ask_rate: index,
            marca_exchange_ms: marca,
            recibido_mono: Instant::now(),
            origen: OrigenPrecio::Mercado,
        }
    }

    /// BTCUSD + USDTUSD con precio `btc` (bid_rate = index, buffers 0).
    fn catalogo_btc(btc: f64) -> CatalogoColateral {
        let mut c = catalogo_vacio();
        c.insertar(precio_marca("BTCUSD", "BTC", btc, 1));
        c.insertar(precio_marca("USDTUSD", "USDT", 1.0, 1));
        c
    }

    fn fila(wb: f64) -> FilaSaldoActivo {
        FilaSaldoActivo {
            wallet_balance: Some(wb),
            ..FilaSaldoActivo::default()
        }
    }

    fn lectura(usdt: f64, btc: Option<f64>) -> LecturaCartera {
        let mut activos = vec![("USDT".to_string(), fila(usdt))];
        if let Some(b) = btc {
            activos.push(("BTC".to_string(), fila(b)));
        }
        LecturaCartera {
            activos,
            posiciones: Some(Vec::new()),
        }
    }

    fn obs(p: &PuenteCuenta, c: &CatalogoColateral) -> ObservacionCartera {
        p.observacion_cartera(c).expect("observacion_cartera")
    }

    /// Suma de |términos| de un paso de atribución, por activo en el orden
    /// dado de `prev`/`cur` ((wb, upnl, fx)); `flujos` = (índice, importe
    /// nativo) de los flujos externos consumidos en el paso. Es la cota del
    /// redondeo: n_pasos * n_activos * EPSILON * suma de esto.
    fn suma_terminos_paso(
        prev: &[(f64, f64, f64)],
        cur: &[(f64, f64, f64)],
        flujos: &[(usize, f64)],
    ) -> f64 {
        let mut s = 0.0;
        let n = prev.len().max(cur.len());
        for i in 0..n {
            let (wb0, up0, fx0) =
                prev.get(i)
                    .copied()
                    .unwrap_or((0.0, 0.0, cur.get(i).map(|c| c.2).unwrap_or(0.0)));
            let (wb1, up1, fx1) = cur.get(i).copied().unwrap_or((0.0, 0.0, fx0));
            let dwf = flujos
                .iter()
                .find(|(j, _)| *j == i)
                .map(|(_, v)| *v)
                .unwrap_or(0.0);
            let eq1 = wb1 + up1;
            for t in [
                wb0 * fx0,
                up0 * fx0,
                wb1 * fx1,
                up1 * fx1,
                (wb1 - wb0 - dwf) * fx0,
                (up1 - up0) * fx0,
                eq1 * (fx1 - fx0),
                dwf * fx0,
            ] {
                s += t.abs();
            }
        }
        s
    }

    /// 7 observaciones completas (6 pasos) con trading, cambio de precio de
    /// BTC y un flujo externo: el residuo acumulado queda dentro de la cota
    /// derivada del redondeo (sin 1e-6 a mano).
    #[test]
    fn cartera_atribucion_cierre_contable_contract() {
        let mut cat = catalogo_btc(50_000.0);
        let p = PuenteCuenta::new();
        // (wb_BTC, upnl=0, fx=index) y (wb_USDT, 0, 1.0); orden BTC, USDT.
        let mut prev = [(0.5, 0.0, 50_000.0), (1_000.0, 0.0, 1.0)];
        let mut suma_terminos = 0.0;
        let mut pasos = 0u64;
        p.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        let o = obs(&p, &cat);
        assert!(o.completa);
        assert_eq!(o.residuo_acum, Some(0.0));

        // Paso 1: trading (-50 USDT, +0.1 BTC).
        p.observar_cartera_rest(&lectura(950.0, Some(0.6)));
        assert!(obs(&p, &cat).completa);
        let cur = [(0.6, 0.0, 50_000.0), (950.0, 0.0, 1.0)];
        suma_terminos += suma_terminos_paso(&prev, &cur, &[]);
        pasos += 1;
        prev = cur;
        // Paso 2: BTC 50000 -> 45000 (-10 %), mismos saldos (sólo reval).
        cat.insertar(precio_marca("BTCUSD", "BTC", 45_000.0, 2));
        p.observar_cartera_rest(&lectura(950.0, Some(0.6)));
        assert!(obs(&p, &cat).completa);
        let cur = [(0.6, 0.0, 45_000.0), (950.0, 0.0, 1.0)];
        suma_terminos += suma_terminos_paso(&prev, &cur, &[]);
        pasos += 1;
        prev = cur;
        // Paso 3: flujo externo USDT +200 (tranId dep-1) y wb 1150.
        assert!(p.registrar_flujo_externo("USDT", 200.0, Some(1), "dep-1"));
        p.observar_cartera_rest(&lectura(1_150.0, Some(0.6)));
        assert!(obs(&p, &cat).completa);
        let cur = [(0.6, 0.0, 45_000.0), (1_150.0, 0.0, 1.0)];
        suma_terminos += suma_terminos_paso(&prev, &cur, &[(1, 200.0)]);
        pasos += 1;
        prev = cur;
        // Paso 4: trading -0.05 BTC.
        p.observar_cartera_rest(&lectura(1_150.0, Some(0.55)));
        assert!(obs(&p, &cat).completa);
        let cur = [(0.55, 0.0, 45_000.0), (1_150.0, 0.0, 1.0)];
        suma_terminos += suma_terminos_paso(&prev, &cur, &[]);
        pasos += 1;
        prev = cur;
        // Paso 5: BTC 45000 -> 48000, mismos saldos.
        cat.insertar(precio_marca("BTCUSD", "BTC", 48_000.0, 3));
        p.observar_cartera_rest(&lectura(1_150.0, Some(0.55)));
        assert!(obs(&p, &cat).completa);
        let cur = [(0.55, 0.0, 48_000.0), (1_150.0, 0.0, 1.0)];
        suma_terminos += suma_terminos_paso(&prev, &cur, &[]);
        pasos += 1;
        prev = cur;
        // Paso 6: trading -50 USDT.
        p.observar_cartera_rest(&lectura(1_100.0, Some(0.55)));
        assert!(obs(&p, &cat).completa);
        let cur = [(0.55, 0.0, 48_000.0), (1_100.0, 0.0, 1.0)];
        suma_terminos += suma_terminos_paso(&prev, &cur, &[]);
        pasos += 1;

        let o = obs(&p, &cat);
        assert!(o.completa);
        let residuo = o.residuo_acum.expect("residuo");
        let cota = pasos as f64 * 2.0 * f64::EPSILON * suma_terminos;
        assert!(
            residuo.abs() <= cota,
            "residuo {residuo} > cota {cota} (suma_terminos {suma_terminos})"
        );
        // Comprobación de coherencia: E(t) - E(t0) = pnl + reval + flujo.
        let e_t = 1_100.0 + 0.55 * 48_000.0;
        let e_t0 = 1_000.0 + 0.5 * 50_000.0;
        let esperado = o.pnl_trading_acum + o.reval_colateral_acum + o.flujo_externo_acum;
        assert!((e_t - e_t0 - esperado).abs() <= cota);
        // El flujo externo quedó en su acumulador, no en el trading.
        assert!(mismo_saldo(o.flujo_externo_acum, 200.0));
        // Las filas de prueba no traen marca: t0 queda None.
        assert_eq!(o.t0_ms, None);
    }

    /// Sin operar ni flujo, un -10 % del precio de BTC mueve sólo
    /// reval_colateral_acum; pnl_trading_acum queda 0.0 exacto (to_bits).
    #[test]
    fn cartera_colateral_cae_sin_operar_contract() {
        let mut cat = catalogo_btc(50_000.0);
        let p = PuenteCuenta::new();
        p.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        assert!(obs(&p, &cat).completa);
        cat.insertar(precio_marca("BTCUSD", "BTC", 45_000.0, 2));
        p.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        let o = obs(&p, &cat);
        assert!(o.completa);
        assert_eq!(o.pnl_trading_acum.to_bits(), 0.0f64.to_bits());
        let prev = [(0.5, 0.0, 50_000.0), (1_000.0, 0.0, 1.0)];
        let cur = [(0.5, 0.0, 45_000.0), (1_000.0, 0.0, 1.0)];
        let cota = 1.0 * 2.0 * f64::EPSILON * suma_terminos_paso(&prev, &cur, &[]);
        let caida = 0.5 * (45_000.0 - 50_000.0);
        assert!(
            (o.reval_colateral_acum - caida).abs() <= cota,
            "reval {} vs caída {caida} (cota {cota})",
            o.reval_colateral_acum
        );
        assert!(o.residuo_acum.unwrap().abs() <= cota);
    }

    /// Depósito USDT: va a flujo_externo_acum, no a pnl_trading_acum; el
    /// mismo tranId dos veces cuenta una.
    #[test]
    fn cartera_flujo_externo_separado_contract() {
        let cat = catalogo_vacio();
        let p = PuenteCuenta::new();
        p.observar_cartera_rest(&lectura(1_000.0, None));
        assert!(obs(&p, &cat).completa);
        assert!(p.registrar_flujo_externo("USDT", 500.0, Some(1), "dep-1"));
        assert!(!p.registrar_flujo_externo("USDT", 500.0, Some(1), "dep-1"));
        p.observar_cartera_rest(&lectura(1_500.0, None));
        let o = obs(&p, &cat);
        assert!(o.completa);
        assert!(
            mismo_saldo(o.flujo_externo_acum, 500.0),
            "flujo {}",
            o.flujo_externo_acum
        );
        assert_eq!(o.pnl_trading_acum.to_bits(), 0.0f64.to_bits());
        let prev = [(1_000.0, 0.0, 1.0)];
        let cur = [(1_500.0, 0.0, 1.0)];
        let cota = 1.0 * 1.0 * f64::EPSILON * suma_terminos_paso(&prev, &cur, &[(0, 500.0)]);
        assert!(o.residuo_acum.unwrap().abs() <= cota);
    }

    /// Cartera sólo USDT con trading: reval == 0.0 exacto y
    /// pnl == E(t) - E(t0) - flujo.
    #[test]
    fn cartera_100_usdt_sin_reval_contract() {
        let cat = catalogo_vacio();
        let p = PuenteCuenta::new();
        p.observar_cartera_rest(&lectura(1_000.0, None));
        assert!(obs(&p, &cat).completa);
        p.observar_cartera_rest(&lectura(950.0, None));
        assert!(obs(&p, &cat).completa);
        p.observar_cartera_rest(&lectura(900.5, None));
        let o = obs(&p, &cat);
        assert!(o.completa);
        assert_eq!(o.reval_colateral_acum.to_bits(), 0.0f64.to_bits());
        let e_t = 900.5;
        let e_t0 = 1_000.0;
        let dif = o.pnl_trading_acum - (e_t - e_t0 - o.flujo_externo_acum);
        let prev = [(950.0, 0.0, 1.0)];
        let cur = [(900.5, 0.0, 1.0)];
        let mut term = suma_terminos_paso(&[(1_000.0, 0.0, 1.0)], &prev, &[]);
        term += suma_terminos_paso(&prev, &cur, &[]);
        let cota = 2.0 * 1.0 * f64::EPSILON * term;
        assert!(
            dif.abs() <= cota,
            "pnl {} dif {dif} cota {cota}",
            o.pnl_trading_acum
        );
    }
}

#[cfg(test)]
mod cartera2c_tests {
    use super::*;
    use ::execution_engine::colateral_index::{CatalogoColateral, OrigenPrecio, PrecioColateral};
    use std::time::{Duration, Instant};

    #[test]
    fn cartera4b_r2_h5_respaldo_caducado_o_repetido_no_se_renueva() {
        let p = PuenteCuenta::new();
        p.activar_cartera_v5();
        let marca_ms = 1;
        let mut cat = catalogo_vacio();
        assert!(cat.insertar(precio("USDTUSD", "USDT", 1.0)));
        let anterior = Instant::now()
            .checked_sub(CatalogoColateral::ventana_frescura_rest() + Duration::from_secs(1))
            .expect("reloj monotono del fixture");
        for recibido in [anterior, Instant::now()] {
            let (ticket, orden) = p.iniciar_rest_cartera_v5();
            assert!(p.guardar_margen_rest_v5(
                orden,
                MargenRestV5 {
                    ticket,
                    sesion: ticket.sesion(),
                    total_usd: Some(100.0),
                    marca_ms,
                    recibido,
                },
            ));
            assert_eq!(
                p.con_cartera_del_freno(&cat, |_, _, respaldo| respaldo),
                None
            );
        }
    }

    #[test]
    fn cartera4b_r3_margen_no_retrocede_marca_ni_cruza_cuenta() {
        let p = PuenteCuenta::new();
        p.activar_cartera_v5();
        p.anunciar_cuenta(7);
        let mut cat = catalogo_vacio();
        assert!(cat.insertar(precio("USDTUSD", "USDT", 1.0)));
        let guardar = |(ticket, orden): (Ticket, u64), marca_ms, total_usd| {
            p.guardar_margen_rest_v5(
                orden,
                MargenRestV5 {
                    ticket,
                    sesion: ticket.sesion(),
                    total_usd,
                    marca_ms,
                    recibido: Instant::now(),
                },
            )
        };
        let margen = || p.con_cartera_del_freno(&cat, |_, _, respaldo| respaldo);
        let previa = p.iniciar_rest_cartera_v5();
        assert!(guardar(previa, 2, Some(500.0)));
        assert!(!guardar(p.iniciar_rest_cartera_v5(), 1, Some(1.0)));
        assert_eq!(margen(), Some(500.0));
        assert!(guardar(p.iniciar_rest_cartera_v5(), 0, None));
        assert!(!guardar(p.iniciar_rest_cartera_v5(), 1, Some(1.0)));
        assert!(margen().is_none());
        let antigua = p.iniciar_rest_cartera_v5();
        p.anunciar_cuenta(8);
        p.nueva_era();
        assert!(guardar(p.iniciar_rest_cartera_v5(), 3, Some(300.0)));
        assert!(!guardar(antigua, 3, None));
        assert_eq!(margen(), Some(300.0));
    }

    fn catalogo_vacio() -> CatalogoColateral {
        CatalogoColateral::con_ventanas(Duration::from_secs(60), Duration::from_secs(60))
    }

    fn precio(simbolo: &str, activo: &str, index: f64) -> PrecioColateral {
        PrecioColateral {
            simbolo: simbolo.to_string(),
            activo: activo.to_string(),
            index,
            bid_buffer: 0.0,
            ask_buffer: 0.0,
            bid_rate: index,
            ask_rate: index,
            marca_exchange_ms: 1,
            recibido_mono: Instant::now(),
            origen: OrigenPrecio::Mercado,
        }
    }

    fn catalogo_con_pares() -> CatalogoColateral {
        let mut c = catalogo_vacio();
        c.insertar(precio("BTCUSD", "BTC", 50_000.0));
        c.insertar(precio("USDTUSD", "USDT", 1.0));
        c
    }

    fn catalogo_solo_usdt() -> CatalogoColateral {
        let mut c = catalogo_vacio();
        c.insertar(precio("USDTUSD", "USDT", 1.0));
        c
    }

    fn saldo(wb: f64) -> FilaSaldoActivo {
        FilaSaldoActivo {
            wallet_balance: Some(wb),
            ..FilaSaldoActivo::default()
        }
    }

    fn lectura(usdt: f64, btc: Option<f64>) -> LecturaCartera {
        let mut activos = vec![("USDT".to_string(), saldo(usdt))];
        if let Some(b) = btc {
            activos.push(("BTC".to_string(), saldo(b)));
        }
        LecturaCartera {
            activos,
            posiciones: Some(Vec::new()),
        }
    }

    fn equity_de(o: &ObservacionCartera) -> f64 {
        o.equity.expect("observacion_cartera sin equity")
    }

    /// CARTERA-2c: con la cartera INCOMPLETA por un activo sin precio
    /// fresco, la equity usa el valor de la última completa para ese
    /// activo: ni la parte conocida sola ni un 0 inventado.
    #[test]
    fn cartera_incompleta_btc_sin_precio_tras_completa() {
        let p = PuenteCuenta::new();
        p.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        let completa = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(completa.completa);
        let techo = equity_de(&completa);
        // USDT 1000 + BTC 0.5 * 50000 = 26 000 USDT.
        assert!(mismo_saldo(techo, 26_000.0));

        // Segunda lectura: BTC sigue en cartera, pero el catálogo ya no
        // trae BTCUSD fresco.
        p.observar_cartera_rest(&lectura(900.0, Some(0.5)));
        let obs = p.observacion_cartera(&catalogo_solo_usdt()).expect("obs");
        assert!(!obs.completa, "BTC sin precio deja la cartera incompleta");
        assert_eq!(obs.techo, Some(techo));
        let eq = equity_de(&obs);
        // estimación = USDT fresco 900 + BTC previo 25000 = 25900, bajo el
        // techo 26000; NO la parte USDT sola (900) ni 0.
        assert!(
            mismo_saldo(eq, 25_900.0),
            "equity {eq} debia ser 25900 (USDT fresco + BTC previo)"
        );
        assert!(!mismo_saldo(eq, 900.0), "no la parte USDT sola: {eq}");
        assert!(eq > 0.0);
        assert!(
            eq <= techo,
            "la incompleta no supera el techo {techo}: {eq}"
        );
    }

    /// CARTERA-2c: si ningún activo sin precio tiene valor previo útil,
    /// no hay estimación y la equity conserva el techo (nunca 0); sin
    /// completa previa ni techo, es None.
    #[test]
    fn cartera_incompleta_sin_ningun_precio_conserva_techo() {
        // Completa previa: fija techo y valores previos de USDT y BTC.
        let p = PuenteCuenta::new();
        p.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        let completa = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(completa.completa);
        let techo = equity_de(&completa);

        // Nuevo activo ETH sin precio y sin valor previo; el catálogo
        // queda vacío de precios no-USDT: no hay estimación posible.
        let mut l = lectura(1_000.0, Some(0.5));
        l.activos.push(("ETH".to_string(), saldo(5.0)));
        p.observar_cartera_rest(&l);
        let obs = p.observacion_cartera(&catalogo_vacio()).expect("obs");
        assert!(!obs.completa);
        let eq = equity_de(&obs);
        // equity = techo conservado, nunca un 0 inventado ni la parte
        // conocida.
        assert!(
            mismo_saldo(eq, techo),
            "sin estimacion la equity conserva el techo {techo}: {eq}"
        );
        assert!(eq > 0.0);

        // Puente sin completa previa: tampoco hay estimación (BTC sin
        // precio ni previo) ni techo -> equity None, nunca 0.
        let p2 = PuenteCuenta::new();
        p2.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        let o2 = p2.observacion_cartera(&catalogo_vacio()).expect("obs");
        assert!(!o2.completa);
        assert!(
            o2.equity.is_none(),
            "sin techo ni estimacion la equity es None: {:?}",
            o2.equity
        );
    }

    /// CARTERA-2c (subcaso 2c): un activo con walletBalance == 0.0 exacto
    /// y sin posiciones con margen vale 0.0 sin cotización y NO invalida
    /// la cartera.
    #[test]
    fn cartera_activo_en_cero_sin_cotizacion_no_invalida() {
        let p = PuenteCuenta::new();
        let mut l = lectura(1_000.0, None);
        // DAI en cero exacto, sin posiciones, y sin DAIUSD en el catálogo.
        l.activos.push(("DAI".to_string(), saldo(0.0)));
        p.observar_cartera_rest(&l);
        let obs = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(
            obs.completa,
            "el activo en cero sin cotizacion no debe invalidar: {:?}",
            obs.activos
        );
        assert!(mismo_saldo(equity_de(&obs), 1_000.0));
        assert!(obs.saldo_cartera.is_some_and(|s| mismo_saldo(s, 1_000.0)));
        let dai = obs
            .activos
            .iter()
            .find(|a| a.activo == "DAI")
            .expect("DAI en desglose");
        assert_eq!(dai.valor_usdt, Some(0.0));
    }

    /// CARTERA-2c: el mismo activo con saldo > 0 y sin cotización SÍ
    /// invalida la cartera.
    #[test]
    fn cartera_activo_con_saldo_sin_cotizacion_invalida() {
        let p = PuenteCuenta::new();
        let mut l = lectura(1_000.0, None);
        l.activos.push(("DAI".to_string(), saldo(5.0)));
        p.observar_cartera_rest(&l);
        let obs = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(
            !obs.completa,
            "DAI con saldo y sin cotizacion debe invalidar la cartera"
        );
        let dai = obs
            .activos
            .iter()
            .find(|a| a.activo == "DAI")
            .expect("DAI en desglose");
        assert_eq!(dai.valor_usdt, None);
        // Sin completa previa ni valor previo de DAI no hay estimación ni
        // techo: equity None, nunca un 0 inventado.
        assert!(
            obs.equity.is_none(),
            "equity sin estimacion ni techo es None: {:?}",
            obs.equity
        );
    }

    /// CARTERA-2c: `wb == 0.0` con posicion abierta (incluida `upnl` ausente
    /// o `NaN`) NO es subcaso 2c: exige cotizacion y no pisa el valor previo
    /// con `0.0` inventado ni con `wb + 0.0`.
    #[test]
    fn cartera_activo_en_cero_con_posicion_abierta_o_upnl_invalido() {
        let p = PuenteCuenta::new();
        let mut l = lectura(1_000.0, None);
        l.activos.push(("DAI".to_string(), saldo(0.0)));
        l.posiciones = Some(vec![FilaPosicionCartera {
            clave: ("BTCDAI".to_string(), "BOTH".to_string()),
            margin_asset: Some("DAI".to_string()),
            cantidad: Some(1.0),
            upnl: Some(0.0),
            marca_ms: None,
        }]);
        p.observar_cartera_rest(&l);
        let obs = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(!obs.completa);
        let dai = obs
            .activos
            .iter()
            .find(|a| a.activo == "DAI")
            .expect("DAI en desglose");
        assert_eq!(dai.valor_usdt, None);
        assert!(obs.equity.is_none());

        // Completa previa con USDT=0.0 + uPnL=500.0 + BTC=0.5 (techo=25500).
        let p2 = PuenteCuenta::new();
        let mut lc = lectura(0.0, Some(0.5));
        lc.posiciones = Some(vec![FilaPosicionCartera {
            clave: ("BTCUSDT".to_string(), "BOTH".to_string()),
            margin_asset: Some("USDT".to_string()),
            cantidad: Some(1.0),
            upnl: Some(500.0),
            marca_ms: None,
        }]);
        p2.observar_cartera_rest(&lc);
        let c = p2.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(c.completa);
        assert!(mismo_saldo(equity_de(&c), 25_500.0));

        // Si BTCUSDT llega con upnl=None, USDT=0.0 no activa en_cero ni cae
        // a 25000.
        let mut li = lectura(0.0, Some(0.5));
        li.posiciones = Some(vec![FilaPosicionCartera {
            clave: ("BTCUSDT".to_string(), "BOTH".to_string()),
            margin_asset: Some("USDT".to_string()),
            cantidad: Some(1.0),
            upnl: None,
            marca_ms: None,
        }]);
        p2.observar_cartera_rest(&li);
        let obs2 = p2.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(!obs2.completa);
        assert!(mismo_saldo(equity_de(&obs2), 25_500.0));
    }

    /// CARTERA-2c: casos limite (activo que estaba en `en_cero` y pasa a
    /// saldo > 0 sin precio; activo retirado en REST; techo como cota
    /// superior cuando la estimacion sube; `wb` no finito).
    #[test]
    fn cartera_incompleta_casos_limite_retiro_cero_techo_y_nan() {
        // 1) DAI estaba en cero sin cotizacion al cerrar la completa; luego
        // USDT baja a 0 y DAI sube a 1000 sin DAIUSD: conserva techo (1000),
        // nunca cae a 0.
        let p = PuenteCuenta::new();
        let mut l0 = lectura(1_000.0, None);
        l0.activos.push(("DAI".to_string(), saldo(0.0)));
        p.observar_cartera_rest(&l0);
        assert!(
            p.observacion_cartera(&catalogo_con_pares())
                .expect("obs")
                .completa
        );
        let mut l1 = lectura(0.0, None);
        l1.activos.push(("DAI".to_string(), saldo(1_000.0)));
        p.observar_cartera_rest(&l1);
        let o1 = p.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(!o1.completa);
        assert!(mismo_saldo(equity_de(&o1), 1_000.0));

        // 2) Activo retirado en REST durante una incompleta no suma su valor
        // viejo; estimacion > techo se acota al techo; wb NaN usa el previo.
        let p2 = PuenteCuenta::new();
        let mut cat = catalogo_con_pares();
        cat.insertar(precio("ETHUSD", "ETH", 3_000.0));
        let mut l2 = lectura(1_000.0, Some(0.5));
        l2.activos.push(("ETH".to_string(), saldo(1.0)));
        p2.observar_cartera_rest(&l2);
        let comp = p2.observacion_cartera(&cat).expect("obs");
        assert!(mismo_saldo(equity_de(&comp), 29_000.0));

        let mut l_sin_btc = lectura(1_000.0, None);
        l_sin_btc.activos.push(("ETH".to_string(), saldo(1.0)));
        p2.observar_cartera_rest(&l_sin_btc);
        let o_ret = p2.observacion_cartera(&catalogo_solo_usdt()).expect("obs");
        assert!(!o_ret.completa);
        assert!(mismo_saldo(equity_de(&o_ret), 4_000.0));

        // Estimacion por encima del techo y wb NaN.
        let p3 = PuenteCuenta::new();
        p3.observar_cartera_rest(&lectura(1_000.0, Some(0.5)));
        assert!(
            p3.observacion_cartera(&catalogo_con_pares())
                .expect("obs")
                .completa
        );
        p3.observar_cartera_rest(&lectura(2_000.0, Some(0.5)));
        let o_techo = p3.observacion_cartera(&catalogo_solo_usdt()).expect("obs");
        assert!(mismo_saldo(equity_de(&o_techo), 26_000.0));
        p3.observar_cartera_rest(&lectura(1_000.0, Some(f64::NAN)));
        let o_nan = p3.observacion_cartera(&catalogo_con_pares()).expect("obs");
        assert!(!o_nan.completa);
        assert!(mismo_saldo(equity_de(&o_nan), 26_000.0));
    }
}

#[cfg(test)]
mod pruebas_cierre_legacy_por_apertura {
    use super::{PuenteCuenta, Rechazo};

    #[test]
    fn salida_tardia_de_a_no_cierra_b_en_misma_era() {
        let puente = PuenteCuenta::con_sesion(7);
        let era = puente.era();
        let a = puente.abrir_socket_con_testigo(era).expect("apertura A");
        let b = puente.abrir_socket_con_testigo(era).expect("apertura B");
        let (_, _, socket_a) = a.partes();
        let (_, _, socket_b) = b.partes();
        assert_eq!(socket_b, socket_a + 1);

        let tardio = puente.perdida_socket_de_apertura(&a);
        assert!(matches!(
            tardio,
            Err(Rechazo::OtroSocket { socket, vigente }) if socket == socket_a && vigente == socket_b
        ));
        {
            let estado = puente.estado();
            assert_eq!(estado.socket, socket_b);
            assert!(!estado.socket_cerrado);
        }

        puente
            .perdida_socket_de_apertura(&b)
            .expect("pérdida de B vigente");
        let estado = puente.estado();
        assert_eq!(estado.socket, socket_b + 1);
        assert!(estado.socket_cerrado);
    }
}

// Insertar como módulo hijo de puente_cuenta.rs en el candidato fijado.
#[cfg(test)]
mod regresiones_cierre_otra_sesion_f7 {
    use super::{PuenteCuenta, Rechazo};

    #[test]
    fn perdida_de_otra_sesion_no_cierra_el_socket_vigente() {
        let puente = PuenteCuenta::con_sesion(7);
        let otro_puente = PuenteCuenta::con_sesion(8);
        let vigente = puente
            .abrir_socket_con_testigo(puente.era())
            .expect("apertura vigente");
        let ajeno = otro_puente
            .abrir_socket_con_testigo(otro_puente.era())
            .expect("apertura de otra sesión");
        let (era, sesion, socket) = vigente.partes();
        let (era_ajena, sesion_ajena, socket_ajeno) = ajeno.partes();
        assert_eq!((era_ajena, socket_ajeno), (era, socket));
        assert_ne!(sesion_ajena, sesion);

        let antes = {
            let estado = puente.estado();
            assert!(!estado.socket_cerrado);
            (
                estado.era,
                estado.sesion,
                estado.socket,
                estado.generacion,
                estado.ancla,
            )
        };

        assert!(matches!(
            puente.perdida_socket_de_apertura(&ajeno),
            Err(Rechazo::OtraSesion {
                sesion: rechazada,
                vigente: aceptada,
            }) if rechazada == sesion_ajena && aceptada == sesion
        ));
        let estado = puente.estado();
        assert_eq!(
            (
                estado.era,
                estado.sesion,
                estado.socket,
                estado.generacion,
                estado.ancla
            ),
            antes
        );
        assert!(!estado.socket_cerrado);
    }
}
