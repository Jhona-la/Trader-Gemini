//! OMS authorization used by the host, including its executor replacement and entry path.
//!
//! A successful regular-open-orders query is not proof that orphan orders are resolved.
//! Session replacement and snapshot application share a short synchronous lock; no network
//! future holds that lock. Admission is checked immediately before each entry transport stage.
//! Revocation cannot retract a request already admitted to the transport or an exchange fill.
mod capital;
pub mod cartera;
mod direccion_seis;

use arc_swap::ArcSwap;
use execution_engine::{
    entry_dispatch::{self, EntryRequest, EntryTransport},
    executor::{ExecutionProvider, OrderExecutor},
    order_registry::TrackedOrder,
    order_types::OrderAck,
    reconciliation::{self, PositionRiskEntry},
};
use god_engine_core::close_accounting::LocalCloseAccounting;
use god_engine_core::entry_reservation::{EntryReservation, ReservationError};
use quantum_arena::{FeeSchedule, GlobalArena, SymbolFees};
use risk_engine::perdida_diaria::FuenteEquityDiaria;
use std::collections::{HashMap, HashSet};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use tokio::sync::Notify;

/// LG-32: consultas REST por refresco para intenciones ausentes de openOrders (peso 1
/// cada una). Una por ranura de entrada del arena; el resto espera al refresco siguiente.
pub const MAX_CONSULTAS_INTENCIONES_AUSENTES: usize =
    quantum_arena::state::MAX_COINS * quantum_arena::position::MAX_SPECTRAL_SLOTS;

/// Motivo con el que la sesión rehúsa sustituir su ejecutor: un transporte de entrada o una
/// ranura local sin confirmar por el exchange siguen siendo de la sesión vigente.
pub const OMS_EXECUTOR_BUSY: &str =
    "OMS_EXECUTOR_BUSY: entry transport or settlement still owns this session";

pub struct OmsSession {
    executors: Arc<ArcSwap<OrderExecutor>>,
    ready: Arc<AtomicBool>,
    state: Mutex<SessionState>,
    quiescent: Notify,
    refresh_serial: tokio::sync::Mutex<()>,
    /// CAPITAL-UNICO V4H (INV-G): lo que el host hace cuando una pasada detecta un cierre que el
    /// exchange aplico sin evento local (pide evidencia perdida al puente: veta hasta una REST
    /// pedida despues). Se llama sin candados del OMS.
    al_cierre_externo: std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>,
    /// DEMO-B: la guarda de perdida diaria del perfil `demo-testnet` (una vez). Veta aperturas en
    /// la entrada del OMS y en cada cruce de la frontera del transporte; nunca cierres.
    guarda_diaria: std::sync::OnceLock<Arc<GuardaDiariaHost>>,
    freno_cartera: std::sync::OnceLock<Arc<cartera::FrenoCartera>>,
    direccion_seis: std::sync::OnceLock<direccion_seis::Seguidor>,
    /// KILL1-b / LOCK1: ultimo resumen no-Stale de la reconciliacion periodica o reactiva.
    ultimo_resumen: Mutex<Option<ResumenReconciliacion>>,
    capital: std::sync::OnceLock<capital::Conciliacion>,
}

/// DEMO-B (especificacion Demo §B.3): la guarda de perdida diaria de una cuenta, compartida por
/// el lazo del inmune (observa equity y pico), el lazo del income (flujos externos), el nucleo
/// (evidencia del roster) y el OMS (decide cada apertura con la equity de ese instante). El
/// estado se persiste de forma atomica en cada transicion (dia abierto o latch).
///
/// CORR-B1 (N1 CODEX2, hallazgo B1): un estado que no se pudo persistir NO esta acreditado. Cada
/// cambio del estado sube `version`; solo una escritura completa (temporal + renombrado) lo
/// acredita (`acreditada`). Mientras no lo este, las aperturas se retienen
/// (`DAY_EQUITY_ND causa=PERSISTENCIA_NO_ACREDITADA`), el error se registra y cada observacion lo
/// reintenta. Un temporal de hoy con el latch puesto (renombrado fallido) manda.
///
/// CORR-B4 (N1 CODEX sobre UNION-AB6, P1-a y P1-b; especificacion de CODEX2):
/// - Admision con cupo. Toda entrada que puede cambiar el estado o perder una observacion
///   (observacion, flujo, decision de apertura con su latch) toma el cupo `en_vuelo` ANTES de leer
///   la fase y lo suelta como ULTIMO efecto (un guard de alcance), tambien al rechazar: primero
///   cuenta el rechazo, despues suelta. Un cupo soltado sin resolver (panico, cancelacion) cuenta
///   como incertidumbre.
/// - Productores registrados (`ProductorDiario`): el inmune y el income. Mientras viven, el cierre
///   no confirma; cada uno publica su ultimo turno y se retira solo (el handle se consume), asi que
///   tampoco queda un intervalo "despues del filtro y antes de entrar" sin cubrir.
/// - Cierre (`cerrar_limpio`): pide el retiro, espera a los productores, cierra la admision (no se
///   reabre), espera los cupos en vuelo y el drenaje de la cola, exige cero rechazos y el estado
///   acreditado, publica el recibo de ESTA generacion y por ultimo la confirmacion en el registro.
///   Si vence el plazo no hay confirmacion. Despues de confirmar ninguna entrada cambia el estado.
/// - Registro de ejecucion con generacion (`.generacion`): al arrancar se instala de forma duradera
///   una generacion nueva ACTIVA (consume la anterior). El arranque solo acepta un dia abierto sin
///   latch si el registro anterior esta CONFIRMADO y el recibo `.cierre` es de esa generacion, de
///   esta cuenta y de este dia y trae exactamente el estado recuperado; si no, el dia queda
///   retenido (`causa=REINICIO_SIN_ACREDITAR`). Un recibo viejo completo no vale: es de otra
///   generacion. Toda la E/S del recibo y del registro pasa por `AlmacenDiario`.
pub struct GuardaDiariaHost {
    guarda: Mutex<risk_engine::perdida_diaria::GuardaDiaria>,
    unidad: risk_engine::drawdown::UnidadPico,
    ruta: std::path::PathBuf,
    cuenta: u64,
    reloj_ms: fn() -> u64,
    ultimo_aviso: Mutex<Option<String>>,
    /// Version del estado en memoria (sube en cada cambio, bajo el mutex de `guarda`).
    version: std::sync::atomic::AtomicU64,
    /// Ultima version escrita por completo en disco.
    acreditada: std::sync::atomic::AtomicU64,
    /// Serializa la E/S de la persistencia (nunca se toma con `guarda` tomado).
    escritor: Mutex<()>,
    /// Ultimo error de persistencia (registro), `None` si la ultima escritura fue completa.
    error_persistencia: Mutex<Option<String>>,
    /// Dia UTC recuperado sin cierre limpio: aperturas retenidas ese dia.
    reinicio_sin_acreditar: Option<u64>,
    /// CORR-B2: donde se escribe el estado, el recibo y el registro (disco real salvo en pruebas).
    almacen: Arc<dyn AlmacenDiario>,
    /// CORR-B2: buzon del persistidor (hilo propio). Con el, el lazo del inmune y el del income
    /// no esperan ni al mutex del estado diario ni al disco.
    persistidor: std::sync::OnceLock<std::sync::mpsc::Sender<MensajeDiario>>,
    /// CORR-B2b: observaciones entregadas al persistidor y aun sin aplicar. Sube ANTES de entregar
    /// al canal y baja solo despues de aplicar la observacion e intentar escribirla.
    pendientes: std::sync::atomic::AtomicU64,
    /// CORR-B4: fase de la admision (`FASE_*`). Solo avanza.
    fase: std::sync::atomic::AtomicU8,
    /// CORR-B4: cupos de admision tomados y aun no soltados (entradas y turnos de productores).
    en_vuelo: std::sync::atomic::AtomicU64,
    /// CORR-B4: productores registrados que aun no se retiraron.
    vivos: std::sync::atomic::AtomicU64,
    /// CORR-B4: rechazos por admision cerrada e incertidumbres (cupo soltado sin resolver). Solo
    /// sube. Con > 0 este proceso no confirma ningun cierre.
    rechazos: std::sync::atomic::AtomicU64,
    /// CORR-B4: el cierre esta esperando quietud (solo entonces los productores avisan).
    esperando: AtomicBool,
    quietud: (Mutex<()>, std::sync::Condvar),
    /// CORR-B4: aviso asincrono del retiro pedido a los productores.
    retiro: Notify,
    /// CORR-B4: generacion de esta ejecucion y si su registro ACTIVA quedo instalado en disco.
    generacion: String,
    activa: AtomicBool,
}

const FASE_ABIERTA: u8 = 0;
const FASE_RETIRANDO: u8 = 1;
const FASE_CERRANDO: u8 = 2;
const FASE_CERRADA: u8 = 3;

/// CORR-B2 / CORR-B4: la E/S del estado diario, del recibo `.cierre` y del registro de ejecucion
/// `.generacion` (inyectable para probar discos detenidos, rotos, parciales o con reemplazo
/// fallido). Por defecto, el disco real.
pub trait AlmacenDiario: Send + Sync {
    fn guardar(
        &self,
        ruta: &std::path::Path,
        estado: &risk_engine::perdida_diaria::EstadoDiario,
    ) -> std::io::Result<()>;
    /// Lee el archivo entero; `Ok(None)` si no existe.
    fn leer(&self, ruta: &std::path::Path) -> std::io::Result<Option<Vec<u8>>> {
        match std::fs::read(ruta) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
    /// Publica `contenido` en `ruta` de forma duradera: temporal propio, `sync_all`, reemplazo y
    /// verificacion por lectura. Si falla, el destino anterior puede seguir intacto.
    fn publicar(&self, ruta: &std::path::Path, contenido: &[u8]) -> std::io::Result<()> {
        publicar_duradero(ruta, contenido)
    }
    /// Si existe `ruta` (consulta de temporales).
    fn existe(&self, ruta: &std::path::Path) -> std::io::Result<bool> {
        ruta.try_exists()
    }
    /// Borra `ruta` (higiene; un fallo no devuelve validez a nada). `Ok` si no existia.
    fn borrar(&self, ruta: &std::path::Path) -> std::io::Result<()> {
        match std::fs::remove_file(ruta) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

/// CORR-B4: el temporal propio de una publicacion (`<ruta>.tmp`, distinto del `.tmp` del estado).
pub fn temporal_de_publicacion(ruta: &std::path::Path) -> std::path::PathBuf {
    let mut s = ruta.as_os_str().to_os_string();
    s.push(".tmp");
    std::path::PathBuf::from(s)
}

/// CORR-B4: temporal + `sync_all` + `rename` (que en Windows reemplaza el destino o falla, por
/// ejemplo por acceso) + verificacion por lectura. La durabilidad del nombre ante un corte de
/// energia (sincronizar la carpeta) no se acredita aqui.
pub fn publicar_duradero(ruta: &std::path::Path, contenido: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(d) = ruta.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = temporal_de_publicacion(ruta);
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(contenido)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, ruta)?;
    if std::fs::read(ruta)? != contenido {
        return Err(std::io::Error::other(
            "publicacion no verificada: el destino no tiene lo escrito",
        ));
    }
    Ok(())
}

/// El disco real: temporal + renombrado (`perdida_diaria::guardar_estado`).
pub struct AlmacenDisco;

impl AlmacenDiario for AlmacenDisco {
    fn guardar(
        &self,
        ruta: &std::path::Path,
        estado: &risk_engine::perdida_diaria::EstadoDiario,
    ) -> std::io::Result<()> {
        risk_engine::perdida_diaria::guardar_estado(ruta, estado)
    }
}

struct AlmacenCartera;

impl AlmacenDiario for AlmacenCartera {
    fn guardar(
        &self,
        ruta: &std::path::Path,
        estado: &risk_engine::perdida_diaria::EstadoDiario,
    ) -> std::io::Result<()> {
        risk_engine::perdida_diaria::guardar_estado_con_unidad(
            ruta,
            estado,
            risk_engine::drawdown::UnidadPico::CarteraV5,
        )
    }
}

/// CORR-B4: el registro de ejecucion (una linea).
fn registro_de_ejecucion(cuenta: u64, generacion: &str, confirmada: bool) -> String {
    let estado = if confirmada { "CONFIRMADA" } else { "ACTIVA" };
    format!("TG_REGISTRO_DIARIO v1 cuenta={cuenta:016x} generacion={generacion} estado={estado}\n")
}

/// CORR-B4: la generacion CONFIRMADA del registro de `cuenta`, si el registro es exactamente uno.
fn generacion_confirmada(bytes: &[u8], cuenta: u64) -> Option<String> {
    let texto = std::str::from_utf8(bytes).ok()?;
    let linea = texto.strip_suffix('\n')?;
    let mut t = linea.split(' ');
    let (a, b, c, g, e) = (t.next()?, t.next()?, t.next()?, t.next()?, t.next()?);
    if t.next().is_some()
        || (a, b) != ("TG_REGISTRO_DIARIO", "v1")
        || c != format!("cuenta={cuenta:016x}")
        || e != "estado=CONFIRMADA"
    {
        return None;
    }
    let g = g.strip_prefix("generacion=")?;
    (!g.is_empty()).then(|| g.to_string())
}

/// CORR-B4: el recibo de cierre de una generacion: cabecera (cuenta, dia, generacion, version del
/// estado) y el estado serializado (su identidad, byte a byte).
fn recibo_de_cierre(
    e: &risk_engine::perdida_diaria::EstadoDiario,
    generacion: &str,
    version: u64,
    unidad: risk_engine::drawdown::UnidadPico,
) -> String {
    format!(
        "TG_CIERRE_DIARIO v1 cuenta={:016x} dia={} generacion={generacion} version={version}\n{}",
        e.cuenta,
        e.dia,
        e.serializar_con_unidad(unidad)
    )
}

/// CORR-B4: el recibo vale para `e` y la generacion confirmada `generacion` (formato exacto).
fn recibo_valido(
    bytes: &[u8],
    e: &risk_engine::perdida_diaria::EstadoDiario,
    generacion: &str,
    unidad: risk_engine::drawdown::UnidadPico,
) -> bool {
    let Ok(texto) = std::str::from_utf8(bytes) else {
        return false;
    };
    let Some((cabecera, cuerpo)) = texto.split_once('\n') else {
        return false;
    };
    let mut t = cabecera.split(' ');
    let campos: Vec<&str> = t.by_ref().take(6).collect();
    if t.next().is_some() || campos.len() != 6 {
        return false;
    }
    let version_ok = campos[5]
        .strip_prefix("version=")
        .is_some_and(|v| v.parse::<u64>().is_ok());
    campos[0] == "TG_CIERRE_DIARIO"
        && campos[1] == "v1"
        && campos[2] == format!("cuenta={:016x}", e.cuenta)
        && campos[3] == format!("dia={}", e.dia)
        && campos[4] == format!("generacion={generacion}")
        && version_ok
        && cuerpo == e.serializar_con_unidad(unidad)
}

/// CORR-B4: una generacion nueva, distinta de la anterior.
fn generacion_nueva(anterior: Option<&str>) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut g = format!("{nanos:x}-{:x}", std::process::id());
    while Some(g.as_str()) == anterior {
        g.push('x');
    }
    g
}

/// CORR-B2: lo que recibe el persistidor.
pub enum MensajeDiario {
    /// Una observacion del lazo del inmune con su instante.
    Observar {
        ahora_ms: u64,
        equity: f64,
        pico: f64,
        global_max_drawdown: f64,
        fuente: FuenteEquityDiaria,
    },
    /// Hay un cambio sin acreditar (latch de la frontera, flujo): escribirlo.
    Persistir,
}

/// Implementacion canonica de operator_lock_exists (god_engine.rs).
/// CORR-B2 (T1): el STOP del operador. `STOP_TRADING.LOCK` en la carpeta de trabajo (`cwd`, ruta
/// relativa si va vacia) o en la del ejecutable.
pub fn candado_del_operador(cwd: &std::path::Path, carpeta_exe: Option<&std::path::Path>) -> bool {
    const ARCHIVO: &str = "STOP_TRADING.LOCK";
    cwd.join(ARCHIVO).exists() || carpeta_exe.is_some_and(|d| d.join(ARCHIVO).exists())
}

/// Causa de la retencion mientras el estado diario no esta escrito por completo.
pub const CAUSA_PERSISTENCIA_NO_ACREDITADA: &str = "PERSISTENCIA_NO_ACREDITADA";
/// Causa de la retencion tras un reinicio sin cierre limpio acreditado.
pub const CAUSA_REINICIO_SIN_ACREDITAR: &str = "REINICIO_SIN_ACREDITAR";
/// CORR-B2b: causa de la retencion mientras el persistidor no aplico una observacion entregada.
pub const CAUSA_OBSERVACION_PENDIENTE: &str = "OBSERVACION_PENDIENTE";
/// CORR-B3/B4: causa del cierre sin confirmar cuando hubo rechazos por admision cerrada o
/// incertidumbres (cupo soltado sin resolver).
pub const CAUSA_CAMBIO_TRAS_SELLO: &str = "CAMBIO_TRAS_SELLO";
/// CORR-B4: la admision esta cerrada (cierre en curso o confirmado): la entrada se rechaza.
pub const CAUSA_ADMISION_CERRADA: &str = "ADMISION_CERRADA";
/// CORR-B4: el cierre no obtuvo la quietud de productores y entradas dentro del plazo.
pub const CAUSA_SIN_QUIETUD: &str = "SIN_QUIETUD";
/// CORR-B4: la generacion de esta ejecucion no quedo instalada en disco (aperturas retenidas).
pub const CAUSA_GENERACION_NO_ACTIVA: &str = "GENERACION_NO_ACTIVA";

/// CORR-B4: plazo de las esperas del cierre diario en el apagado del host. Es el techo de espera
/// del inmune que ya existe (`aplanado_inmune::TECHO_ESPERA_MS`), una cota operativa y NO una
/// latencia medida del drenaje (N/D). La seguridad no depende de el: si vence, no hay
/// confirmacion y el arranque retiene el dia.
pub const PLAZO_CIERRE_DIARIO_MS: u64 = execution_engine::aplanado_inmune::TECHO_ESPERA_MS;

/// Reloj de pared UTC en ms (el dia UTC de la guarda).
pub fn reloj_utc_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// CORR-B4: cupo de admision de una entrada. Se toma ANTES de leer la fase; al soltarse (ultimo
/// efecto) un cupo sin resolver cuenta como incertidumbre.
struct Admision<'a> {
    g: &'a GuardaDiariaHost,
    abierta: bool,
    resuelta: bool,
}

impl Admision<'_> {
    /// Rechazo por admision cerrada: se cuenta y DESPUES se suelta el cupo (al salir).
    fn rechazar(mut self) {
        // AB8 (H3): punto de pausa de las pruebas del modulo, inmediatamente antes de contar (solo
        // existe en las pruebas del modulo: sin espera ni E/S en el camino productivo). Va como
        // `any(test)` porque varios contratos separan la produccion en la primera marca de pruebas.
        // El aviso `non_minimal_cfg` se permite a proposito: `tests/demo_day_loss_contract.rs`
        // (`demo_day_loss_b5_el_veto_solo_esta_en_las_aperturas`) corta `host_oms.rs` en su primera
        // marca de pruebas y busca sus anclas despues de esta linea; con la marca simple aqui, su
        // parte de produccion acabaria antes y esa prueba fallaria.
        #[allow(clippy::non_minimal_cfg)]
        #[cfg(any(test))]
        pruebas_ab8::pausa_antes_de_contar_el_rechazo();
        self.g.rechazos.fetch_add(1, Ordering::SeqCst);
        self.resuelta = true;
    }

    fn completar(mut self) {
        self.resuelta = true;
    }
}

impl Drop for Admision<'_> {
    fn drop(&mut self) {
        if !self.resuelta {
            self.g.rechazos.fetch_add(1, Ordering::SeqCst);
        }
        self.g.en_vuelo.fetch_sub(1, Ordering::SeqCst);
        self.g.avisar_quietud();
    }
}

/// CORR-B4: un productor registrado de la guarda (el lazo del inmune, el del income). Mientras
/// vive, el cierre no se confirma. Se retira al soltarse; tras el retiro ya no puede publicar.
pub struct ProductorDiario {
    g: Arc<GuardaDiariaHost>,
}

impl ProductorDiario {
    /// Abre un turno: el cupo se toma ANTES de leer la fase. Lo admitido en el turno se drena.
    pub fn turno(&self) -> TurnoDiario<'_> {
        TurnoDiario {
            g: &self.g,
            adm: self.g.admitir(),
        }
    }

    /// El cierre pidio el retiro: el productor publica lo que tenga y se suelta.
    pub fn retiro_solicitado(&self) -> bool {
        self.g.fase.load(Ordering::SeqCst) >= FASE_RETIRANDO
    }

    /// Vuelve cuando el cierre pide el retiro (para esperas largas, como el tick del income).
    pub async fn retiro_pedido(&self) {
        loop {
            // `notify_waiters` despierta a un `Notified` creado antes de la llamada.
            let aviso = self.g.retiro.notified();
            if self.retiro_solicitado() {
                return;
            }
            aviso.await;
        }
    }
}

impl Drop for ProductorDiario {
    fn drop(&mut self) {
        self.g.vivos.fetch_sub(1, Ordering::SeqCst);
        self.g.avisar_quietud();
    }
}

/// CORR-B4: el turno de un productor (su cupo). `completar` lo resuelve; soltarlo sin completar
/// (cancelacion, panico) cuenta como incertidumbre y el cierre no se confirma.
pub struct TurnoDiario<'a> {
    g: &'a GuardaDiariaHost,
    adm: Admision<'a>,
}

impl TurnoDiario<'_> {
    /// La observacion del inmune, sin esperar (como `GuardaDiariaHost::observar_sin_esperar`).
    pub fn observar_sin_esperar(&self, equity: f64, pico: f64, global_max_drawdown: f64) -> bool {
        self.observar_cartera_sin_esperar(
            equity,
            pico,
            global_max_drawdown,
            FuenteEquityDiaria::Completa,
        )
    }

    fn observar_cartera_sin_esperar(
        &self,
        equity: f64,
        pico: f64,
        global_max_drawdown: f64,
        fuente: FuenteEquityDiaria,
    ) -> bool {
        let ahora_ms = (self.g.reloj_ms)();
        if !self.adm.abierta {
            self.g.rechazos.fetch_add(1, Ordering::SeqCst);
            return false;
        }
        self.g
            .entregar_observacion(ahora_ms, equity, pico, global_max_drawdown, fuente)
    }

    /// Un flujo externo del income dentro del turno de su pasada.
    pub fn registrar_flujo(
        &self,
        tiempo_ms: u64,
        id: u64,
        activo: &str,
        importe: f64,
    ) -> Result<(), String> {
        if !self.adm.abierta {
            self.g.rechazos.fetch_add(1, Ordering::SeqCst);
            return Err(format!(
                "{CAUSA_ADMISION_CERRADA}: flujo {id} con el cierre diario en curso"
            ));
        }
        self.g
            .registrar_flujo_admitido(tiempo_ms, id, activo, importe)
    }

    pub fn retiro_solicitado(&self) -> bool {
        self.g.fase.load(Ordering::SeqCst) >= FASE_RETIRANDO
    }

    /// El turno termino lo que tenia que publicar.
    pub fn completar(self) {
        self.adm.completar();
    }
}

/// CORR-B4: el paso diario del lazo del inmune (la MISMA funcion que llama el binario): un turno
/// con la observacion de la equity y el pico del paso del freno. Si el cierre pidio el retiro, el
/// productor se suelta despues de publicar (ya no publica mas). Solo atomicos y el canal del
/// persistidor: no espera al mutex diario ni al disco.
pub fn paso_diario_del_inmune(
    productor: &mut Option<ProductorDiario>,
    equity: f64,
    pico: f64,
    global_max_drawdown: f64,
) -> bool {
    paso_diario_cartera_del_inmune(
        productor,
        equity,
        pico,
        global_max_drawdown,
        FuenteEquityDiaria::Completa,
    )
}

pub fn paso_diario_cartera_del_inmune(
    productor: &mut Option<ProductorDiario>,
    equity: f64,
    pico: f64,
    global_max_drawdown: f64,
    fuente: FuenteEquityDiaria,
) -> bool {
    let Some(p) = productor.as_ref() else {
        return false;
    };
    let g = p.turno();
    let entregada = match fuente {
        FuenteEquityDiaria::Completa => g.observar_sin_esperar(equity, pico, global_max_drawdown),
        _ => g.observar_cartera_sin_esperar(equity, pico, global_max_drawdown, fuente),
    };
    let retirar = g.retiro_solicitado();
    g.completar();
    if retirar {
        *productor = None;
    }
    entregada
}

/// AB8 (H1): la vuelta del lazo del inmune ya disparado (`latched`), la MISMA funcion que llama el
/// binario antes de su `continue`. Primero atiende el retiro diario: en esta rama no queda ningun
/// turno guardado entre vueltas (`paso_diario_del_inmune` abre y completa el suyo antes del
/// disparo), asi que el productor se suelta sin publicar otra observacion; lo ya encolado lo drena
/// el cierre (espera de `pendientes`). Despues corre el reintento del aplanado, que no depende del
/// retiro ni de la E/S diaria: el latch, el kill-switch y los reintentos siguen igual.
pub async fn vuelta_del_inmune_disparado<F: std::future::Future<Output = ()>>(
    productor: &mut Option<ProductorDiario>,
    reintento: F,
) {
    if productor
        .as_ref()
        .is_some_and(ProductorDiario::retiro_solicitado)
    {
        *productor = None;
    }
    reintento.await;
}

/// AB8: la cabecera de cada vuelta del lazo del income (la MISMA funcion que llama el binario al
/// empezar la vuelta, tambien tras un `continue`): resuelve el turno de la pasada anterior,
/// atiende el retiro pedido por el cierre (antes y durante la espera del tick) y abre el turno de
/// la pasada nueva antes de la era, del ejecutor y de la consulta REST. `false`: salir del lazo
/// (el productor se retira al soltarse).
pub async fn vuelta_del_income<'p, F: std::future::Future>(
    productor: Option<&'p ProductorDiario>,
    turno: &mut Option<TurnoDiario<'p>>,
    tick: F,
) -> bool {
    if let Some(t) = turno.take() {
        t.completar();
    }
    let Some(p) = productor else {
        tick.await;
        return true;
    };
    if p.retiro_solicitado() {
        return false;
    }
    tokio::select! {
        _ = tick => {}
        _ = p.retiro_pedido() => return false,
    }
    *turno = Some(p.turno());
    true
}

/// Reintento acotado de una pasada completa: aplanar y verificar despues de la ultima mutacion.
pub async fn completar_aplanado<F, Fut>(mut intentar: F) -> Result<(usize, usize), String>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<(usize, usize), String>>,
{
    use execution_engine::aplanado_inmune::{PERIODO_CICLO_INMUNE_MS, TECHO_ESPERA_MS};
    let hasta = tokio::time::Instant::now() + std::time::Duration::from_millis(TECHO_ESPERA_MS);
    loop {
        match tokio::time::timeout_at(hasta, intentar()).await {
            Ok(Ok(conteos)) => return Ok(conteos),
            Ok(Err(e)) => {
                let siguiente = tokio::time::Instant::now()
                    + std::time::Duration::from_millis(PERIODO_CICLO_INMUNE_MS);
                if siguiente >= hasta {
                    return Err(e);
                }
                tokio::time::sleep_until(siguiente).await;
            }
            Err(_) => return Err("SHUTDOWN_APLANADO_SIN_CONFIRMAR_EN_PLAZO".into()),
        }
    }
}

/// Acumula los resultados que debe comprobar el guion antes de aceptar el cierre.
#[derive(Default)]
pub struct ReciboApagado {
    errores: Vec<String>,
}

impl ReciboApagado {
    pub fn registrar<T, E: std::fmt::Display>(
        &mut self,
        paso: &str,
        resultado: Result<T, E>,
    ) -> Option<T> {
        match resultado {
            Ok(valor) => Some(valor),
            Err(error) => {
                self.errores.push(format!("{paso}: {error}"));
                None
            }
        }
    }

    pub fn confirmar(&mut self, paso: &str, confirmado: bool) {
        if !confirmado {
            self.errores.push(paso.to_string());
        }
    }

    /// La guarda del dia acredita la cuenta plana. Un error local conserva su diagnostico.
    /// Si el estado aprendido ya estaba bloqueado al arrancar, no hay escritura que intentar.
    pub fn finalizar_parte_local(
        &mut self,
        cuenta_plana: bool,
        guarda: Option<&GuardaDiariaHost>,
        plazo: std::time::Duration,
        guardar_estado: Option<impl FnOnce() -> std::io::Result<()>>,
    ) {
        if let Some(guardar) = guardar_estado {
            let _ = self.registrar("guardar estado aprendido", guardar());
        }
        if let Some(guarda) = guarda.filter(|_| cuenta_plana) {
            let _ = self.registrar("sellar guarda diaria", guarda.cerrar_limpio(plazo));
        }
    }

    pub fn errores(&self) -> &[String] {
        &self.errores
    }

    pub fn completo(&self) -> bool {
        self.errores.is_empty()
    }

    pub fn codigo(&self) -> i32 {
        if self.completo() {
            0
        } else {
            1
        }
    }
}

/// AB8 (H2): el tramo final del apagado del host, la MISMA funcion que llama el binario: el
/// aplanado (va antes y no depende del cierre diario), el cierre ordenado de la guarda diaria si
/// existe (`cerrar_limpio` con su plazo), lo que el host hace despues (estado aprendido, embudo) y
/// la salida. El binario pasa sus colaboradores reales y `std::process::exit`; las pruebas, otros
/// controlados, con la guarda, el cierre y el almacen reales. `aviso` recibe la linea del cierre.
/// Lo que devuelve `aplanar` (la guarda del aplanado final) sigue vivo hasta la salida.
pub fn apagado_del_host<A, R>(
    aplanar: impl FnOnce() -> A,
    guarda: Option<&GuardaDiariaHost>,
    plazo: std::time::Duration,
    aviso: impl Fn(String),
    despues: impl FnOnce(),
    salir: impl FnOnce() -> R,
) -> R {
    let _aplanado = aplanar();
    if let Some(g) = guarda {
        match g.cerrar_limpio(plazo) {
            Ok(()) => aviso("🛡️ [DIA-UTC] cierre limpio confirmado".to_string()),
            Err(e) => aviso(format!(
                "🛡️ [DIA-UTC] cierre sin confirmar (el arranque del dia retiene): {e}"
            )),
        }
    }
    despues();
    salir()
}

impl GuardaDiariaHost {
    /// Recupera el estado de hoy de `cuenta` desde `ruta` (reinicio: misma base y latch).
    pub fn recuperar(cuenta: u64, ruta: std::path::PathBuf, reloj_ms: fn() -> u64) -> Self {
        Self::recuperar_con_almacen(cuenta, ruta, reloj_ms, Arc::new(AlmacenDisco))
    }

    pub fn recuperar_cartera(cuenta: u64, ruta: std::path::PathBuf, reloj_ms: fn() -> u64) -> Self {
        Self::recuperar_con_unidad(
            cuenta,
            ruta,
            reloj_ms,
            Arc::new(AlmacenCartera),
            risk_engine::drawdown::UnidadPico::CarteraV5,
        )
    }

    /// recuperar con el almacen dado (pruebas de disco detenido, roto o parcial).
    pub fn recuperar_con_almacen(
        cuenta: u64,
        ruta: std::path::PathBuf,
        reloj_ms: fn() -> u64,
        almacen: Arc<dyn AlmacenDiario>,
    ) -> Self {
        Self::recuperar_con_unidad(
            cuenta,
            ruta,
            reloj_ms,
            almacen,
            risk_engine::drawdown::UnidadPico::UsdtV4J,
        )
    }

    fn recuperar_con_unidad(
        cuenta: u64,
        ruta: std::path::PathBuf,
        reloj_ms: fn() -> u64,
        almacen: Arc<dyn AlmacenDiario>,
        unidad: risk_engine::drawdown::UnidadPico,
    ) -> Self {
        use risk_engine::perdida_diaria as pd;
        let ahora = reloj_ms();
        let dia = pd::dia_utc(ahora);
        let mut guarda = pd::GuardaDiaria::recuperar_con_unidad(cuenta, &ruta, ahora, unidad);
        let tmp = ruta.with_extension("tmp");
        let cierre = ruta.with_extension("cierre");
        let registro = ruta.with_extension("generacion");
        // CORR-B1: un renombrado fallido deja el estado nuevo en el temporal. Si es de hoy, de esta
        // cuenta y trae el latch, manda (el latch nunca se pierde por un renombrado).
        if let Ok(Some(t)) = pd::cargar_estado_con_unidad(&tmp, cuenta, dia, unidad) {
            if t.bloqueado && !guarda.estado.as_ref().is_some_and(|e| e.bloqueado) {
                guarda.estado = Some(t);
            }
        }
        // CORR-B4: el registro de la ejecucion anterior y su recibo. Una lectura dudosa no prueba
        // nada (retiene).
        let (confirmada, anterior) = match almacen.leer(&registro) {
            Ok(Some(b)) => (
                generacion_confirmada(&b, cuenta),
                std::str::from_utf8(&b).ok().and_then(|t| {
                    t.split(' ')
                        .find_map(|c| c.strip_prefix("generacion="))
                        .map(str::to_string)
                }),
            ),
            _ => (None, None),
        };
        let mut reinicio_sin_acreditar = None;
        if let Some(e) = guarda.estado.as_ref() {
            if !e.bloqueado {
                let sin_temporal = matches!(almacen.existe(&tmp), Ok(false));
                let limpio = sin_temporal
                    && confirmada.as_deref().is_some_and(|gen| {
                        matches!(almacen.leer(&cierre), Ok(Some(b)) if recibo_valido(&b, e, gen, unidad))
                    });
                if !limpio {
                    reinicio_sin_acreditar = Some(dia);
                }
            }
        }
        // CORR-B4: generacion nueva ACTIVA, duradera, ANTES de admitir actividad: consume la
        // confirmacion anterior (la aceptacion es de un solo uso). Si no queda instalada, el dia
        // abierto sin latch se retiene y las aperturas quedan cerradas hasta instalarla.
        let generacion = generacion_nueva(anterior.as_deref());
        let activa = almacen
            .publicar(
                &registro,
                registro_de_ejecucion(cuenta, &generacion, false).as_bytes(),
            )
            .is_ok();
        if !activa && guarda.estado.as_ref().is_some_and(|e| !e.bloqueado) {
            reinicio_sin_acreditar = Some(dia);
        }
        // Higiene: el recibo anterior ya es de otra generacion; si no se borra, no vale igual.
        let _ = almacen.borrar(&cierre);
        // Lo recuperado se vuelve a escribir antes de acreditarse (version 1, acreditada 0).
        let version = u64::from(guarda.estado.is_some());
        Self {
            guarda: Mutex::new(guarda),
            unidad,
            ruta,
            cuenta,
            reloj_ms,
            ultimo_aviso: Mutex::new(None),
            version: std::sync::atomic::AtomicU64::new(version),
            acreditada: std::sync::atomic::AtomicU64::new(0),
            escritor: Mutex::new(()),
            error_persistencia: Mutex::new(None),
            reinicio_sin_acreditar,
            almacen,
            persistidor: std::sync::OnceLock::new(),
            pendientes: std::sync::atomic::AtomicU64::new(0),
            fase: std::sync::atomic::AtomicU8::new(FASE_ABIERTA),
            en_vuelo: std::sync::atomic::AtomicU64::new(0),
            vivos: std::sync::atomic::AtomicU64::new(0),
            rechazos: std::sync::atomic::AtomicU64::new(0),
            esperando: AtomicBool::new(false),
            quietud: (Mutex::new(()), std::sync::Condvar::new()),
            retiro: Notify::new(),
            generacion,
            activa: AtomicBool::new(activa),
        }
    }

    /// CORR-B4: registra un productor (antes de que pueda publicar). `None` si el cierre ya pidio
    /// el retiro: el contador sube ANTES de leer la fase (pareado SeqCst con el cierre).
    pub fn productor(self: &Arc<Self>) -> Option<ProductorDiario> {
        self.vivos.fetch_add(1, Ordering::SeqCst);
        if self.fase.load(Ordering::SeqCst) != FASE_ABIERTA {
            self.vivos.fetch_sub(1, Ordering::SeqCst);
            self.avisar_quietud();
            return None;
        }
        Some(ProductorDiario {
            g: Arc::clone(self),
        })
    }

    /// CORR-B4: toma el cupo y DESPUES lee la fase.
    fn admitir(&self) -> Admision<'_> {
        self.en_vuelo.fetch_add(1, Ordering::SeqCst);
        let abierta = self.fase.load(Ordering::SeqCst) <= FASE_RETIRANDO;
        Admision {
            g: self,
            abierta,
            resuelta: false,
        }
    }

    /// CORR-B4: despierta al cierre que espera quietud (solo si espera: fuera del apagado, ningun
    /// productor toma este mutex).
    fn avisar_quietud(&self) {
        if self.esperando.load(Ordering::SeqCst) {
            drop(self.quietud.0.lock().unwrap_or_else(|p| p.into_inner()));
            self.quietud.1.notify_all();
        }
    }

    /// CORR-B4: espera hasta `hasta` (reloj monotono del plazo, distinto del reloj UTC diario) a
    /// que se cumpla `cond`.
    fn esperar_hasta(&self, hasta: std::time::Instant, cond: impl Fn(&Self) -> bool) -> bool {
        self.esperando.store(true, Ordering::SeqCst);
        let mut m = self.quietud.0.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if cond(self) {
                return true;
            }
            let ahora = std::time::Instant::now();
            if ahora >= hasta {
                return false;
            }
            m = self
                .quietud
                .1
                .wait_timeout(m, hasta - ahora)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// CORR-B2: lanza el persistidor (una vez). Recibe las observaciones del inmune y los avisos
    /// de cambio; aplica cada observacion (CPU), escribe lo pendiente y reintenta cada segundo
    /// mientras no este acreditado. `aviso` recibe las lineas de telemetria.
    pub fn iniciar_persistidor(self: &Arc<Self>, aviso: Box<dyn Fn(String) + Send>) -> bool {
        let (tx, rx) = std::sync::mpsc::channel::<MensajeDiario>();
        if self.persistidor.set(tx).is_err() {
            return false;
        }
        let guarda = Arc::clone(self);
        std::thread::Builder::new()
            .name("guarda-diaria".into())
            .spawn(move || loop {
                let linea = match rx.recv_timeout(std::time::Duration::from_secs(1)) {
                    Ok(MensajeDiario::Observar {
                        ahora_ms,
                        equity,
                        pico,
                        global_max_drawdown,
                        fuente,
                    }) => {
                        // CORR-B4: una observacion de la cola ya tenia admision: se aplica aunque
                        // la admision se haya cerrado despues (drenaje).
                        let l = guarda.observar_aplicando_con_aviso(
                            ahora_ms,
                            equity,
                            pico,
                            global_max_drawdown,
                            fuente,
                        );
                        // CORR-B2b: aplicada (y su escritura intentada): deja de estar pendiente.
                        guarda.pendientes.fetch_sub(1, Ordering::SeqCst);
                        guarda.avisar_quietud();
                        l
                    }
                    Ok(MensajeDiario::Persistir)
                    | Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if guarda.escrito() && guarda.activa.load(Ordering::SeqCst) {
                            None
                        } else {
                            let p = guarda.persistir_pendiente();
                            guarda.aviso_unico(None, p)
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                };
                if let Some(l) = linea {
                    aviso(l);
                }
            })
            .is_ok()
    }

    /// CORR-B2: la observacion SIN esperar: se entrega al persistidor y vuelve. No toma el mutex
    /// del estado diario ni el del escritor, ni hace E/S. Sin persistidor se descarta (false).
    ///
    /// CORR-B4: con cupo de admision (tomado antes de leer la fase, soltado al final). Con la
    /// admision cerrada la observacion se rechaza y se cuenta: el cierre no se confirma.
    pub fn observar_sin_esperar(&self, equity: f64, pico: f64, global_max_drawdown: f64) -> bool {
        let adm = self.admitir();
        let ahora_ms = (self.reloj_ms)();
        if !adm.abierta {
            adm.rechazar();
            return false;
        }
        let entregada = self.entregar_observacion(
            ahora_ms,
            equity,
            pico,
            global_max_drawdown,
            FuenteEquityDiaria::Completa,
        );
        adm.completar();
        entregada
    }

    /// CORR-B2b: marca pendiente (un atomico) y entrega al persistidor. El llamante tiene cupo.
    fn entregar_observacion(
        &self,
        ahora_ms: u64,
        equity: f64,
        pico: f64,
        global_max_drawdown: f64,
        fuente: FuenteEquityDiaria,
    ) -> bool {
        match self.persistidor.get() {
            Some(tx) => {
                self.pendientes.fetch_add(1, Ordering::SeqCst);
                let entregada = tx
                    .send(MensajeDiario::Observar {
                        ahora_ms,
                        equity,
                        pico,
                        global_max_drawdown,
                        fuente,
                    })
                    .is_ok();
                if !entregada {
                    // Sin consumidor no queda nada pendiente de el.
                    self.pendientes.fetch_sub(1, Ordering::SeqCst);
                    self.avisar_quietud();
                }
                entregada
            }
            None => false,
        }
    }

    /// CORR-B2b: observaciones entregadas al persistidor que aun no aplico.
    pub fn observaciones_pendientes(&self) -> u64 {
        self.pendientes.load(Ordering::SeqCst)
    }

    /// CORR-B4: rechazos por admision cerrada e incertidumbres de este proceso (registro).
    pub fn rechazos_del_cierre(&self) -> u64 {
        self.rechazos.load(Ordering::SeqCst)
    }

    /// CORR-B4: productores registrados aun sin retirar y cupos en vuelo (registro).
    pub fn productores_vivos(&self) -> u64 {
        self.vivos.load(Ordering::SeqCst)
    }

    pub fn cupos_en_vuelo(&self) -> u64 {
        self.en_vuelo.load(Ordering::SeqCst)
    }

    /// CORR-B4: el cierre de esta ejecucion quedo confirmado.
    pub fn cierre_confirmado(&self) -> bool {
        self.fase.load(Ordering::SeqCst) == FASE_CERRADA
    }

    /// Avisa al persistidor de un cambio sin acreditar (si existe).
    fn avisar_cambio(&self) -> bool {
        self.persistidor
            .get()
            .is_some_and(|tx| tx.send(MensajeDiario::Persistir).is_ok())
    }

    /// Aplica `f` al estado bajo su mutex (solo CPU) y sube la version si el estado cambio. El
    /// llamante tiene cupo de admision o es el persistidor aplicando lo ya admitido.
    fn cambiar<R>(&self, f: impl FnOnce(&mut risk_engine::perdida_diaria::GuardaDiaria) -> R) -> R {
        let mut g = self.guarda.lock().unwrap_or_else(|p| p.into_inner());
        let antes = g.estado.clone();
        let r = f(&mut g);
        if g.estado != antes {
            self.version.fetch_add(1, Ordering::AcqRel);
        }
        r
    }

    /// El estado vigente esta escrito por completo en disco, no queda ninguna observacion
    /// entregada sin aplicar (CORR-B2b) y la generacion de esta ejecucion esta instalada (CORR-B4).
    pub fn acreditado(&self) -> bool {
        self.observaciones_pendientes() == 0 && self.escrito() && self.activa.load(Ordering::SeqCst)
    }

    /// El estado aplicado en memoria esta escrito por completo (sin mirar la cola).
    fn escrito(&self) -> bool {
        self.version.load(Ordering::Acquire) == self.acreditada.load(Ordering::Acquire)
    }

    /// Ultimo error de persistencia (registro).
    pub fn error_de_persistencia(&self) -> Option<String> {
        self.error_persistencia
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// CORR-B1: escribe la ultima version del estado si no esta acreditada (reintento). La E/S
    /// corre fuera del mutex del estado, bajo el candado del escritor; solo una escritura completa
    /// acredita la version que se copio. CORR-B4: reintenta tambien instalar la generacion ACTIVA.
    pub fn persistir_pendiente(&self) -> Result<(), String> {
        let _escritor = self.escritor.lock().unwrap_or_else(|p| p.into_inner());
        let activacion = if self.activa.load(Ordering::SeqCst) {
            Ok(())
        } else {
            let registro = self.ruta.with_extension("generacion");
            match self.almacen.publicar(&registro, registro_de_ejecucion(self.cuenta, &self.generacion, false).as_bytes()) {
                Ok(()) => {
                    self.activa.store(true, Ordering::SeqCst);
                    Ok(())
                }
                Err(e) => Err(format!("{CAUSA_PERSISTENCIA_NO_ACREDITADA}: {CAUSA_GENERACION_NO_ACTIVA} ({e}); aperturas retenidas, se reintenta")),
            }
        };
        let (version, estado) = {
            let g = self.guarda.lock().unwrap_or_else(|p| p.into_inner());
            (self.version.load(Ordering::Acquire), g.estado.clone())
        };
        let r = if version == self.acreditada.load(Ordering::Acquire) {
            Ok(())
        } else {
            let r = match estado.as_ref() {
                Some(e) => self.almacen.guardar(&self.ruta, e)
                    .map_err(|e| format!("{CAUSA_PERSISTENCIA_NO_ACREDITADA}: estado diario no persistido ({e}); aperturas retenidas, se reintenta")),
                None => Ok(()),
            };
            if r.is_ok() {
                self.acreditada.fetch_max(version, Ordering::AcqRel);
            }
            r
        };
        let r = r.and(activacion);
        let mut error = self
            .error_persistencia
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        match &r {
            Ok(()) => *error = None,
            Err(e) => *error = Some(e.clone()),
        }
        r
    }

    /// CORR-B1/B4: cierre ordenado. Confirma el dia de esta generacion solo con quietud demostrada:
    /// 1. pide el retiro a los productores y espera a que todos se retiren;
    /// 2. cierra la admision (no se reabre, ni si vence el plazo);
    /// 3. espera los cupos en vuelo y el drenaje de la cola (lo admitido se aplica);
    /// 4. exige cero rechazos e incertidumbres, la generacion ACTIVA y el estado acreditado;
    /// 5. publica el recibo de esta generacion (escrito, sincronizado y verificado) y por ultimo la
    ///    confirmacion en el registro de ejecucion.
    ///
    /// `plazo` acota las esperas de 1 y 3 (reloj monotono). Si vence, o falla cualquier paso, no
    /// hay confirmacion: el registro sigue ACTIVA y el siguiente arranque retiene el dia. Un
    /// reintento es posible (la admision sigue cerrada). Tras `Ok`, nada cambia el estado.
    pub fn cerrar_limpio(&self, plazo: std::time::Duration) -> Result<(), String> {
        let hasta = std::time::Instant::now() + plazo;
        if self.fase.load(Ordering::SeqCst) == FASE_CERRADA {
            return Ok(());
        }
        let _ = self.fase.compare_exchange(
            FASE_ABIERTA,
            FASE_RETIRANDO,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        self.retiro.notify_waiters();
        let retirados = self.esperar_hasta(hasta, |g| g.vivos.load(Ordering::SeqCst) == 0);
        let _ = self.fase.compare_exchange(
            FASE_RETIRANDO,
            FASE_CERRANDO,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        if !retirados {
            return Err(format!(
                "{CAUSA_SIN_QUIETUD}: {} productor(es) sin retirarse en el plazo; sin cierre limpio",
                self.vivos.load(Ordering::SeqCst)
            ));
        }
        // El cupo se lee ANTES que la cola: una entrada entrega a la cola antes de soltar su cupo.
        let quieto = self.esperar_hasta(hasta, |g| {
            g.en_vuelo.load(Ordering::SeqCst) == 0 && g.pendientes.load(Ordering::SeqCst) == 0
        });
        if !quieto {
            let pendientes = self.observaciones_pendientes();
            return Err(if pendientes > 0 {
                format!("{CAUSA_OBSERVACION_PENDIENTE}: {pendientes} observacion(es) sin aplicar en el plazo; sin cierre limpio")
            } else {
                format!(
                    "{CAUSA_SIN_QUIETUD}: {} entrada(s) en vuelo en el plazo; sin cierre limpio",
                    self.cupos_en_vuelo()
                )
            });
        }
        let rechazos = self.rechazos.load(Ordering::SeqCst);
        if rechazos > 0 {
            return Err(format!(
                "{CAUSA_CAMBIO_TRAS_SELLO}: {rechazos} rechazo(s) o incertidumbre(s) con la admision cerrada; sin cierre limpio"
            ));
        }
        self.persistir_pendiente()?;
        let _escritor = self.escritor.lock().unwrap_or_else(|p| p.into_inner());
        let (version, estado) = {
            let g = self.guarda.lock().unwrap_or_else(|p| p.into_inner());
            (self.version.load(Ordering::Acquire), g.estado.clone())
        };
        if !self.escrito() || self.observaciones_pendientes() > 0 {
            return Err(format!(
                "{CAUSA_PERSISTENCIA_NO_ACREDITADA}: cambio posterior sin acreditar"
            ));
        }
        if !self.activa.load(Ordering::SeqCst) {
            return Err(format!("{CAUSA_GENERACION_NO_ACTIVA}: la generacion de esta ejecucion no esta instalada; sin cierre limpio"));
        }
        if let Some(e) = estado {
            self.almacen
                .publicar(
                    &self.ruta.with_extension("cierre"),
                    recibo_de_cierre(&e, &self.generacion, version, self.unidad).as_bytes(),
                )
                .map_err(|e| format!("cierre diario no escrito ({e}); sin cierre limpio"))?;
        }
        self.almacen
            .publicar(
                &self.ruta.with_extension("generacion"),
                registro_de_ejecucion(self.cuenta, &self.generacion, true).as_bytes(),
            )
            .map_err(|e| format!("confirmacion del cierre no escrita ({e}); sin cierre limpio"))?;
        self.fase.store(FASE_CERRADA, Ordering::SeqCst);
        Ok(())
    }

    /// Una observacion del lazo del inmune y el reintento de lo pendiente (sincrona, con cupo).
    pub fn observar(
        &self,
        equity: f64,
        pico: f64,
        global_max_drawdown: f64,
    ) -> (risk_engine::perdida_diaria::Transicion, Result<(), String>) {
        let adm = self.admitir();
        let ahora = (self.reloj_ms)();
        self.observar_admitida(adm, ahora, equity, pico, global_max_drawdown)
    }

    /// `observar` con el instante de la observacion.
    pub fn observar_en(
        &self,
        ahora: u64,
        equity: f64,
        pico: f64,
        global_max_drawdown: f64,
    ) -> (risk_engine::perdida_diaria::Transicion, Result<(), String>) {
        let adm = self.admitir();
        self.observar_admitida(adm, ahora, equity, pico, global_max_drawdown)
    }

    fn observar_admitida(
        &self,
        adm: Admision<'_>,
        ahora: u64,
        equity: f64,
        pico: f64,
        global_max_drawdown: f64,
    ) -> (risk_engine::perdida_diaria::Transicion, Result<(), String>) {
        if !adm.abierta {
            adm.rechazar();
            return (
                risk_engine::perdida_diaria::Transicion::Nada,
                Err(format!(
                    "{CAUSA_ADMISION_CERRADA}: observacion con el cierre diario en curso"
                )),
            );
        }
        let r = self.observar_aplicando(
            ahora,
            equity,
            pico,
            global_max_drawdown,
            FuenteEquityDiaria::Completa,
        );
        adm.completar();
        r
    }

    /// Aplica una observacion ya admitida y escribe lo pendiente.
    fn observar_aplicando(
        &self,
        ahora: u64,
        equity: f64,
        pico: f64,
        global_max_drawdown: f64,
        fuente: FuenteEquityDiaria,
    ) -> (risk_engine::perdida_diaria::Transicion, Result<(), String>) {
        let t = self
            .cambiar(|g| g.observar_con_fuente(ahora, equity, pico, global_max_drawdown, fuente));
        let persistido = self.persistir_pendiente();
        (t, persistido)
    }

    /// `observar` y la linea de telemetria si el estado cambio (una por cambio, no por ciclo).
    pub fn observar_con_aviso(
        &self,
        equity: f64,
        pico: f64,
        global_max_drawdown: f64,
    ) -> Option<String> {
        let adm = self.admitir();
        let ahora = (self.reloj_ms)();
        if !adm.abierta {
            adm.rechazar();
            return Some(format!(
                "{CAUSA_ADMISION_CERRADA}: observacion con el cierre diario en curso"
            ));
        }
        let l = self.observar_aplicando_con_aviso(
            ahora,
            equity,
            pico,
            global_max_drawdown,
            FuenteEquityDiaria::Completa,
        );
        adm.completar();
        l
    }

    fn observar_aplicando_con_aviso(
        &self,
        ahora: u64,
        equity: f64,
        pico: f64,
        global_max_drawdown: f64,
        fuente: FuenteEquityDiaria,
    ) -> Option<String> {
        use risk_engine::perdida_diaria::Transicion;
        let (t, persistido) =
            self.observar_aplicando(ahora, equity, pico, global_max_drawdown, fuente);
        let linea = match &t {
            Transicion::DiaAbierto(p) => Some(format!(
                "DIA_ABIERTO q_D={:.6} h={:.6} f_sizing={:.6} d_duro={:.6} d_unidad={:.10} d_restante={:.10} d_D={:.10} B_D={:.8} USDT",
                p.q_d, p.h, p.f_sizing, p.d_duro, p.d_unidad, p.d_restante, p.d_d, p.b_d
            )),
            Transicion::Bloqueado => Some(format!("{} hasta el siguiente dia UTC acreditado", risk_engine::perdida_diaria::CODIGO_DAY_LOSS_LOCKED)),
            Transicion::SinAncla(c) => Some(format!("{} causa={}: aperturas retenidas", risk_engine::perdida_diaria::CODIGO_DAY_EQUITY_ND, c.nombre())),
            Transicion::RelojRegresivo => Some("RELOJ_REGRESIVO: observacion ignorada, estado conservado".to_string()),
            Transicion::Nada => None,
        };
        self.aviso_unico(linea, persistido)
    }

    /// La linea de telemetria de una transicion y de su persistencia, una vez por cambio de linea.
    fn aviso_unico(&self, linea: Option<String>, persistido: Result<(), String>) -> Option<String> {
        // CORR-B1: el fallo de persistencia se registra aunque no haya transicion (una vez por
        // cambio de linea), y su recuperacion tambien.
        let mut ultimo = self.ultimo_aviso.lock().unwrap_or_else(|p| p.into_inner());
        let fallaba = ultimo
            .as_deref()
            .is_some_and(|l| l.contains(CAUSA_PERSISTENCIA_NO_ACREDITADA));
        let linea = match (linea, persistido) {
            (Some(l), Err(e)) => Some(format!("{l} ({e})")),
            (None, Err(e)) => Some(e),
            (None, Ok(())) if fallaba => {
                Some("PERSISTENCIA_ACREDITADA: estado diario escrito por completo".to_string())
            }
            (l, Ok(())) => l,
        };
        match linea {
            Some(l) if ultimo.as_deref() != Some(l.as_str()) => {
                *ultimo = Some(l.clone());
                Some(l)
            }
            _ => None,
        }
    }

    /// Flujo externo de la cuenta (`/fapi/v1/income`), con su instante del venue (con cupo).
    pub fn registrar_flujo(&self, tiempo_ms: u64, id: u64, activo: &str, importe: f64) -> Result<(), String> {
        let adm = self.admitir();
        if !adm.abierta {
            adm.rechazar();
            return Err(format!(
                "{CAUSA_ADMISION_CERRADA}: flujo {id} con el cierre diario en curso"
            ));
        }
        let r = self.registrar_flujo_admitido(tiempo_ms, id, activo, importe);
        adm.completar();
        r
    }

    pub fn registrar_flujo_cartera(
        &self,
        tiempo_ms: u64,
        flujo: risk_engine::drawdown::FlujoExterno<'_>,
        fx: &risk_engine::drawdown::FxPorActivo,
    ) -> Result<(), String> {
        let adm = self.admitir();
        if !adm.abierta {
            adm.rechazar();
            return Err(format!(
                "{CAUSA_ADMISION_CERRADA}: flujo {} con el cierre diario en curso",
                flujo.id
            ));
        }
        let r = self.persistir_cambio_flujo(|g| g.registrar_flujo_con_fx(tiempo_ms, flujo, fx));
        adm.completar();
        r
    }

    fn registrar_flujo_admitido(
        &self,
        tiempo_ms: u64,
        id: u64,
        activo: &str,
        importe: f64,
    ) -> Result<(), String> {
        self.persistir_cambio_flujo(|g| g.registrar_flujo(tiempo_ms, id, activo, importe))
    }

    fn persistir_cambio_flujo(
        &self,
        cambiar: impl FnOnce(
            &mut risk_engine::perdida_diaria::GuardaDiaria,
        ) -> Result<(), risk_engine::perdida_diaria::CausaNd>,
    ) -> Result<(), String> {
        let r = self.cambiar(cambiar);
        // CORR-B2: con persistidor, el lazo del income (que tambien evalua el FEE-BREAKER) no
        // espera al disco: avisa y sigue; las aperturas quedan retenidas hasta acreditar.
        if !self.acreditado() && self.avisar_cambio() {
            return r.map_err(|c| c.nombre().to_string());
        }
        let p = self.persistir_pendiente();
        r.map_err(|c| c.nombre().to_string()).and(p)
    }

    /// Evidencia del roster (win rate, n) que el nucleo publica; se congela al abrir el dia.
    pub fn publicar_evidencia(&self, evidencia: Vec<(f64, f64)>) {
        self.guarda.lock().unwrap_or_else(|p| p.into_inner()).publicar_evidencia(evidencia);
    }

    /// La decision para una apertura con la equity del freno de este instante. Persiste el latch.
    /// CORR-B4: con cupo de admision, desde antes de leer la fase hasta terminar `cambiar`. Con la
    /// admision cerrada la apertura se veta sin cambiar el estado y el rechazo se cuenta.
    pub fn permite_apertura(&self, arena: &GlobalArena) -> Result<(), String> {
        self.permite_apertura_con_equity(arena, None)
    }

    fn permite_apertura_con_equity(
        &self,
        arena: &GlobalArena,
        equity_actual: Option<f64>,
    ) -> Result<(), String> {
        let adm = self.admitir();
        let ahora = (self.reloj_ms)();
        if !adm.abierta {
            let bloqueado = self
                .guarda
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .estado
                .as_ref()
                .is_some_and(|e| e.bloqueado);
            adm.rechazar();
            return Err(if bloqueado {
                risk_engine::perdida_diaria::CODIGO_DAY_LOSS_LOCKED.to_string()
            } else {
                format!(
                    "{} causa={CAUSA_ADMISION_CERRADA}",
                    risk_engine::perdida_diaria::CODIGO_DAY_EQUITY_ND
                )
            });
        }
        // CORR-B2b: la cola se lee ANTES de decidir. Si estaba vacia, toda observacion entregada
        // antes ya esta aplicada en el estado que se evalua; si no, la apertura se retiene.
        let pendientes = self.observaciones_pendientes();
        let equity =
            equity_actual.unwrap_or_else(|| arena.capital_exchange.load(Ordering::Acquire));
        // CORR-B1: sin E/S aqui (corre bajo el candado de la sesion OMS). Un latch puesto aqui sube
        // la version: queda en memoria (veta ya) y lo escribe el siguiente reintento.
        let decision = self.cambiar(|g| g.permite_apertura(ahora, equity));
        if !self.escrito() {
            // CORR-B2: el persistidor lo escribe ya (sin E/S en este hilo).
            let _ = self.avisar_cambio();
        }
        let r = match decision {
            risk_engine::perdida_diaria::DecisionDiaria::Permitida
                if self.reinicio_sin_acreditar
                    == Some(risk_engine::perdida_diaria::dia_utc(ahora)) =>
            {
                Err(format!(
                    "{} causa={CAUSA_REINICIO_SIN_ACREDITAR}",
                    risk_engine::perdida_diaria::CODIGO_DAY_EQUITY_ND
                ))
            }
            risk_engine::perdida_diaria::DecisionDiaria::Permitida if pendientes > 0 => {
                Err(format!(
                    "{} causa={CAUSA_OBSERVACION_PENDIENTE}",
                    risk_engine::perdida_diaria::CODIGO_DAY_EQUITY_ND
                ))
            }
            risk_engine::perdida_diaria::DecisionDiaria::Permitida if !self.escrito() => {
                Err(format!(
                    "{} causa={CAUSA_PERSISTENCIA_NO_ACREDITADA}",
                    risk_engine::perdida_diaria::CODIGO_DAY_EQUITY_ND
                ))
            }
            risk_engine::perdida_diaria::DecisionDiaria::Permitida
                if !self.activa.load(Ordering::SeqCst) =>
            {
                Err(format!(
                    "{} causa={CAUSA_GENERACION_NO_ACTIVA}",
                    risk_engine::perdida_diaria::CODIGO_DAY_EQUITY_ND
                ))
            }
            risk_engine::perdida_diaria::DecisionDiaria::Permitida => Ok(()),
            risk_engine::perdida_diaria::DecisionDiaria::DayLossLocked => {
                Err(risk_engine::perdida_diaria::CODIGO_DAY_LOSS_LOCKED.to_string())
            }
            risk_engine::perdida_diaria::DecisionDiaria::DayEquityNd(c) => Err(format!(
                "{} causa={}",
                risk_engine::perdida_diaria::CODIGO_DAY_EQUITY_ND,
                c.nombre()
            )),
        };
        adm.completar();
        r
    }

    /// Copia del estado del dia (recibo y pruebas).
    pub fn estado(&self) -> Option<risk_engine::perdida_diaria::EstadoDiario> {
        self.guarda.lock().unwrap_or_else(|p| p.into_inner()).estado.clone()
    }
}

pub fn comprobar_margen_cartera(
    arena: &GlobalArena,
    clave: quantum_arena::dimensionable::ClaveReserva,
    capital: execution_engine::puente_cuenta::CapitalCartera,
) -> Result<(), String> {
    let moneda = arena
        .coins
        .get(clave.coin_id)
        .ok_or("CARTERA_RESERVA_NO_ACREDITADA")?;
    let posicion = moneda
        .positions
        .slots()
        .get(clave.slot)
        .copied()
        .filter(|p| p.is_open() && p.generation.load(Ordering::Acquire) == clave.generation)
        .ok_or("CARTERA_RESERVA_NO_ACREDITADA")?;
    let margen = posicion.margin_used.load(Ordering::Acquire);
    let especificacion = quantum_arena::symbol_registry::try_spec(clave.coin_id)
        .ok_or("CARTERA_MIN_NOTIONAL_NO_ACREDITADO")?;
    let libre = risk_engine::orchestrator::PortfolioOrchestrator::new(arena)
        .margen_cartera_para_orden(
            posicion.is_long.load(Ordering::Acquire),
            especificacion.min_notional,
            Some(clave),
            capital.disponible.ok_or("CARTERA_MARGEN_NO_ACREDITADO")?,
            capital.corte_margen_ms,
            capital.sesion,
        );
    if !margen.is_finite() || margen <= 0.0 || margen > libre {
        return Err("CARTERA_MARGEN_INSUFICIENTE".into());
    }
    Ok(())
}

struct SessionState {
    generation: u64,
    approved_universe: Option<Arc<Vec<String>>>,
    in_flight: usize,
    aumentos_congelados: bool,
}

#[derive(Clone)]
pub struct SessionToken {
    generation: u64,
    executor: Arc<OrderExecutor>,
}

impl SessionToken {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn executor(&self) -> &Arc<OrderExecutor> {
        &self.executor
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotStatus {
    Ready,
    Blocked,
    Stale,
}

/// KILL1-b / LOCK1: resumen compacto del ultimo snapshot de reconciliacion no `Stale`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResumenReconciliacion {
    pub status: SnapshotStatus,
    pub open_positions: usize,
    pub unresolved: usize,
    pub orphan_orders: usize,
    pub unresolved_orders: usize,
    pub pending_regular_orders: usize,
    generacion: u64,
    inicio_exposicion_mono: Option<std::time::Instant>,
}

impl ResumenReconciliacion {
    /// KILL1-b: reconciliacion `Ready`, posterior al disparo, sin ordenes huerfanas,
    /// sin resolver ni pendientes.
    pub fn es_listo_sin_pendientes(&self, desde_mono: std::time::Instant) -> bool {
        self.status == SnapshotStatus::Ready
            && self
                .inicio_exposicion_mono
                .is_some_and(|inicio| inicio >= desde_mono)
            && self.unresolved == 0
            && self.orphan_orders == 0
            && self.unresolved_orders == 0
            && self.pending_regular_orders == 0
    }

    /// LOCK1: reconciliacion `Ready`, posterior al disparo, con 0 posiciones y 0 ordenes.
    pub fn es_limpio_y_listo(&self, desde_mono: std::time::Instant) -> bool {
        self.es_listo_sin_pendientes(desde_mono) && self.open_positions == 0
    }
}

#[derive(Debug)]
pub struct SnapshotOutcome {
    pub status: SnapshotStatus,
    pub adopted: usize,
    pub adjustments: usize,
    pub unresolved: usize,
    pub orphan_orders: usize,
    pub unresolved_orders: usize,
    pub pending_regular_orders: usize,
    pub pruned: usize,
    pub error: Option<String>,
    /// CAPITAL-UNICO V4H (INV-G): la pasada detecto un cierre que el exchange aplico sin evento
    /// local; el libro quedo vetado hasta un saldo pedido despues.
    pub cierre_externo: bool,
}

impl SnapshotOutcome {
    fn empty(status: SnapshotStatus) -> Self {
        Self {
            status,
            adopted: 0,
            adjustments: 0,
            unresolved: 0,
            orphan_orders: 0,
            unresolved_orders: 0,
            pending_regular_orders: 0,
            pruned: 0,
            error: None,
            cierre_externo: false,
        }
    }
}

/// I-12 (Línea I, N48): estado del reintento de la transición del ejecutor del host.
/// A lo sumo un refresco de reintento en curso, y un solo aviso por aplazamiento.
#[derive(Debug, Default)]
pub struct ReintentoTransicion {
    refresco_en_curso: Arc<AtomicBool>,
    aplazamiento_avisado: AtomicBool,
}

/// Testigo de un refresco de reintento en curso. La tarea que corre el refresco lo retiene;
/// al soltarse (al terminar, o si la tarea se cancela o falla) habilita el siguiente intento.
#[derive(Debug)]
#[must_use = "soltar el testigo habilita el siguiente refresco"]
pub struct RefrescoDeReintento {
    refresco_en_curso: Arc<AtomicBool>,
}

impl Drop for RefrescoDeReintento {
    fn drop(&mut self) {
        self.refresco_en_curso.store(false, Ordering::Release);
    }
}

impl ReintentoTransicion {
    pub fn new() -> Self {
        Self::default()
    }

    /// ¿Sigue en curso el refresco de reintento entregado tras un rechazo?
    pub fn refresco_en_curso(&self) -> bool {
        self.refresco_en_curso.load(Ordering::Acquire)
    }

    /// Reserva un refresco. El testigo libera la reserva incluso al cancelar la tarea.
    pub fn tomar_refresco(&self) -> Option<RefrescoDeReintento> {
        (!self.refresco_en_curso.swap(true, Ordering::AcqRel)).then(|| RefrescoDeReintento {
            refresco_en_curso: Arc::clone(&self.refresco_en_curso),
        })
    }

    fn primer_aviso_de_aplazamiento(&self) -> bool {
        !self.aplazamiento_avisado.swap(true, Ordering::AcqRel)
    }

    fn rearmar_aviso(&self) {
        self.aplazamiento_avisado.store(false, Ordering::Release);
    }
}

/// Lo que hizo un paso de la transición del ejecutor del host.
pub enum ResultadoTransicion {
    /// El ejecutor nuevo quedó publicado con esta generación de la sesión.
    Publicada {
        generacion: u64,
        ejecutor: Arc<OrderExecutor>,
    },
    /// Un refresco de reintento sigue en curso: no se construyó ejecutor.
    Esperando,
    /// La sesión sigue ocupada (transporte de entrada o ranura sin confirmar): no se construyó
    /// ejecutor ni se revocó la sesión. `primer_aviso` es verdadero una vez por aplazamiento.
    Ocupada { primer_aviso: bool },
    /// La sustitución rehusó y ya revocó la sesión. Con `Some`, el host corre el refresco
    /// reteniendo el testigo hasta que termine.
    Rechazada {
        motivo: String,
        refresco: Option<RefrescoDeReintento>,
    },
}

impl std::fmt::Debug for ResultadoTransicion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Publicada { generacion, .. } => f
                .debug_struct("Publicada")
                .field("generacion", generacion)
                .finish_non_exhaustive(),
            Self::Esperando => f.write_str("Esperando"),
            Self::Ocupada { primer_aviso } => f
                .debug_struct("Ocupada")
                .field("primer_aviso", primer_aviso)
                .finish(),
            Self::Rechazada { motivo, refresco } => f
                .debug_struct("Rechazada")
                .field("motivo", motivo)
                .field("refresco", &refresco.is_some())
                .finish(),
        }
    }
}

/// Un paso de la transición: su resultado y, si la reserva del tick no se pudo soltar, el
/// motivo (la protección ya quedó marcada sucia para el vigilante).
#[derive(Debug)]
pub struct PasoDeTransicion {
    pub resultado: ResultadoTransicion,
    pub reserva_no_cancelable: Option<ReservationError>,
}

fn exposicion_plana(
    mut cantidades: impl Iterator<Item = f64>,
    regulares: &[OrderAck],
    condicionales: &[execution_engine::order_types::OpenAlgoOrder],
) -> bool {
    cantidades.all(|cantidad| cantidad == 0.0) && regulares.is_empty() && condicionales.is_empty()
}

struct LecturasExposicion {
    posiciones: Result<Vec<PositionRiskEntry>, String>,
    ordenes: Result<Vec<OrderAck>, String>,
    comisiones: Result<FeeSchedule, String>,
    inicio_mono: Option<std::time::Instant>,
}

impl OmsSession {
    pub fn new(executors: Arc<ArcSwap<OrderExecutor>>, ready: Arc<AtomicBool>) -> Self {
        // Demo/Testnet is a live exchange session. Only explicit local paper needs no REST proof.
        ready.store(executors.load().is_paper_trading(), Ordering::Release);
        Self {
            executors,
            ready,
            state: Mutex::new(SessionState {
                generation: 0,
                approved_universe: None,
                in_flight: 0,
                aumentos_congelados: false,
            }),
            quiescent: Notify::new(),
            refresh_serial: tokio::sync::Mutex::new(()),
            al_cierre_externo: std::sync::OnceLock::new(),
            guarda_diaria: std::sync::OnceLock::new(),
            freno_cartera: std::sync::OnceLock::new(),
            direccion_seis: std::sync::OnceLock::new(),
            ultimo_resumen: Mutex::new(None),
            capital: std::sync::OnceLock::new(),
        }
    }

    /// Ultimo resumen de una reconciliacion de la sesion vigente.
    pub fn ultimo_resumen(&self) -> Option<ResumenReconciliacion> {
        let estado = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let resumen = *self
            .ultimo_resumen
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        resumen.filter(|resumen| resumen.generacion == estado.generation)
    }

    fn registrar_resumen(
        &self,
        token: &SessionToken,
        outcome: &SnapshotOutcome,
        open_positions: usize,
        inicio_exposicion_mono: Option<std::time::Instant>,
    ) {
        if outcome.status == SnapshotStatus::Stale {
            return;
        }
        let estado = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.token_is_current(estado.generation, token) {
            return;
        }
        let mut guard = self
            .ultimo_resumen
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some(ResumenReconciliacion {
            status: outcome.status,
            open_positions,
            unresolved: outcome.unresolved,
            orphan_orders: outcome.orphan_orders,
            unresolved_orders: outcome.unresolved_orders,
            pending_regular_orders: outcome.pending_regular_orders,
            generacion: token.generation(),
            inicio_exposicion_mono,
        });
    }

    /// CAPITAL-UNICO V4H (INV-G): vincula la accion del host ante un cierre externo (una vez).
    pub fn vincular_cierre_externo(&self, f: impl Fn() + Send + Sync + 'static) {
        let _ = self.al_cierre_externo.set(Box::new(f));
    }

    /// DEMO-B: vincula la guarda de perdida diaria (una vez; `false` si ya habia una).
    pub fn vincular_guarda_diaria(&self, guarda: Arc<GuardaDiariaHost>) -> bool {
        self.guarda_diaria.set(guarda).is_ok()
    }

    pub fn vincular_freno_cartera(&self, freno: Arc<cartera::FrenoCartera>) -> bool {
        self.freno_cartera.set(freno).is_ok()
    }

    fn equity_cartera_entrada(&self, arena: &GlobalArena) -> Result<Option<f64>, String> {
        self.freno_cartera
            .get()
            .map(|f| f.equity_para_entrada(arena))
            .transpose()
            .map_err(|motivo| format!("OMS_ENTRY_WITHHELD: {motivo}"))
    }

    /// DEMO-B: el veto de la guarda diaria para una apertura (sin guarda: no veta).
    fn veto_diario(&self, arena: &GlobalArena) -> Result<(), String> {
        match self.guarda_diaria.get() {
            Some(g) => g.permite_apertura(arena),
            None => Ok(()),
        }
    }

    fn veto_diario_cartera(&self, arena: &GlobalArena, equity: f64) -> Result<(), String> {
        let guarda = self
            .guarda_diaria
            .get()
            .filter(|g| g.unidad == risk_engine::drawdown::UnidadPico::CarteraV5)
            .ok_or("CARTERA_GUARDA_NO_VINCULADA")?;
        guarda.permite_apertura_con_equity(arena, Some(equity))
    }

    pub fn intentar_generacion(&self) -> Option<u64> {
        self.state.try_lock().ok().map(|estado| estado.generation)
    }

    pub fn snapshot_token(&self) -> SessionToken {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        SessionToken {
            generation: state.generation,
            executor: self.executors.load_full(),
        }
    }

    fn token_is_current(&self, generation: u64, token: &SessionToken) -> bool {
        generation == token.generation && Arc::ptr_eq(&self.executors.load_full(), &token.executor)
    }

    /// Called immediately after the host creates its arena, before any core can use it.
    pub fn initialize_arena(&self, arena: &GlobalArena) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.approved_universe = None;
        let paper = self.executors.load().is_paper_trading();
        self.reset_fee_requirement(arena, paper);
        self.ready.store(paper, Ordering::Release);
    }

    fn reset_fee_requirement(&self, arena: &GlobalArena, paper: bool) {
        arena
            .config
            .entry_publication_paused
            .store(!paper, Ordering::Release);
        arena
            .config
            .observed_fees_required
            .store(!paper, Ordering::Release);
        arena.config.live_fee_schedule.store(None);
    }

    /// Every host executor replacement goes through this operation before publishing the executor.
    pub fn replace_executor(
        &self,
        executor: Arc<OrderExecutor>,
        arena: &GlobalArena,
    ) -> Result<u64, String> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // Also serialize with a core proposal not yet handed to its queued task.
        let _publication = arena
            .config
            .entry_publication_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ready.store(false, Ordering::Release);
        state.approved_universe = None;
        self.reset_fee_requirement(arena, self.executors.load().is_paper_trading());
        arena
            .config
            .entry_publication_paused
            .store(true, Ordering::Release);
        if Self::ocupada_locked(&state, arena) {
            return Err(OMS_EXECUTOR_BUSY.into());
        }
        let next = state
            .generation
            .checked_add(1)
            .ok_or_else(|| "OMS_GENERATION_EXHAUSTED".to_string())?;
        state.generation = next;
        let paper = executor.is_paper_trading();
        self.reset_fee_requirement(arena, paper);
        self.executors.store(executor);
        self.ready.store(paper, Ordering::Release);
        self.quiescent.notify_waiters();
        Ok(next)
    }

    /// El predicado con el que `replace_executor` rehúsa (`OMS_EXECUTOR_BUSY`): una entrada en
    /// transporte o una ranura abierta que el exchange todavía no confirmó.
    fn ocupada_locked(state: &SessionState, arena: &GlobalArena) -> bool {
        state.in_flight > 0
            || arena.coins.iter().any(|coin| {
                coin.positions
                    .slots()
                    .iter()
                    .any(|slot| slot.is_open() && !slot.exchange_confirmed.load(Ordering::Acquire))
            })
    }

    /// I-12: el mismo predicado que `replace_executor`, sin revocar nada. Toma los mismos
    /// candados (la sesión y la puerta de publicación) para leer lo mismo que leería la
    /// sustitución.
    pub fn ocupada(&self, arena: &GlobalArena) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let _publication = arena
            .config
            .entry_publication_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Self::ocupada_locked(&state, arena)
    }

    /// I-12 (Línea I, fila N48 del censo C-F7b): un paso de la transición del ejecutor del
    /// host (fin del calentamiento).
    ///
    /// 1. La propuesta de entrada de este mismo tick se suelta antes que nada: su reserva es
    ///    una ranura abierta sin confirmar, y con ella `replace_executor` rehúsa siempre. Antes
    ///    la sustitución fallaba en cada tick en que el núcleo proponía una entrada, así que la
    ///    transición se aplazaba mientras durara la señal. El tick de la transición no abre
    ///    exposición (tampoco la abría antes: la reserva se cancelaba tras el rechazo).
    /// 2. Con un refresco de reintento en curso no se construye nada (`Esperando`).
    /// 3. Con la sesión ocupada por otra causa no se construye ejecutor ni se revoca nada
    ///    (`Ocupada`): se espera a que termine el transporte o a la reconciliación periódica.
    /// 4. Sólo si la sustitución, con la sesión libre, aun así rehúsa (`Rechazada`) se entrega
    ///    a lo sumo un testigo de refresco; el siguiente intento espera a que se suelte.
    ///
    /// Antes, cada mensaje WS posterior a un rechazo construía otro ejecutor (cliente reqwest
    /// nuevo), revocaba la sesión y encolaba otro `refresh` (instantáneas REST) en
    /// `refresh_serial`, sin cota mientras durara la causa.
    pub fn paso_transicion<F>(
        &self,
        arena: &GlobalArena,
        reserva_del_tick: Option<&EntryReservation>,
        reintento: &ReintentoTransicion,
        construir: F,
    ) -> PasoDeTransicion
    where
        F: FnOnce() -> Arc<OrderExecutor>,
    {
        let reserva_no_cancelable =
            reserva_del_tick.and_then(|reserva| reserva.cancel(arena).err());
        if reserva_no_cancelable.is_some() {
            quantum_arena::protection_health::mark_dirty();
        }
        let resultado = if reintento.refresco_en_curso() {
            ResultadoTransicion::Esperando
        } else if self.ocupada(arena) {
            ResultadoTransicion::Ocupada {
                primer_aviso: reintento.primer_aviso_de_aplazamiento(),
            }
        } else {
            let ejecutor = construir();
            match self.replace_executor(Arc::clone(&ejecutor), arena) {
                Ok(generacion) => {
                    reintento.rearmar_aviso();
                    ResultadoTransicion::Publicada {
                        generacion,
                        ejecutor,
                    }
                }
                Err(motivo) => ResultadoTransicion::Rechazada {
                    motivo,
                    refresco: reintento.tomar_refresco(),
                },
            }
        };
        PasoDeTransicion {
            resultado,
            reserva_no_cancelable,
        }
    }

    pub fn check_entry(&self, token: &SessionToken, arena: &GlobalArena) -> Result<(), String> {
        let equity_f2 = self.equity_cartera_entrada(arena)?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_entry_locked(&mut state, token, arena, equity_f2)
    }

    fn check_entry_locked(
        &self,
        state: &mut SessionState,
        token: &SessionToken,
        arena: &GlobalArena,
        equity_f2: Option<f64>,
    ) -> Result<(), String> {
        if !self.token_is_current(state.generation, token) {
            return Err("OMS_ENTRY_WITHHELD: stale executor session".into());
        }
        if state.aumentos_congelados {
            return Err("OMS_ENTRY_WITHHELD: descuadre de capital USDT".into());
        }
        // DEMO-B: perdida diaria (DAY_LOSS_LOCKED / DAY_EQUITY_ND), antes de cualquier etapa de
        // la apertura. Los cierres no pasan por aqui.
        let diario = match equity_f2 {
            Some(equity) => self.veto_diario_cartera(arena, equity),
            None => self.veto_diario(arena),
        };
        diario.map_err(|motivo| format!("OMS_ENTRY_WITHHELD: {motivo}"))?;
        // CAPITAL-UNICO V3 (P1.2): ninguna entrada hasta tener saldo vigente de
        // la era del puente de la cuenta (y equity completa). Sólo entradas:
        // los cierres no pasan por aquí.
        if arena.capital_incompleto.load(Ordering::Acquire) {
            // V4B: solo medida (el host lo escribe cada 60 s).
            arena.vetos_capital_oms.fetch_add(1, Ordering::Relaxed);
            return Err("OMS_ENTRY_WITHHELD: account balance not current for this session".into());
        }
        let current = self.ready.load(Ordering::Acquire)
            && !arena
                .config
                .entry_publication_paused
                .load(Ordering::Acquire);
        let fee_evidence = if token.executor.is_paper_trading() {
            !arena.config.observed_fees_required.load(Ordering::Acquire)
        } else {
            let universe = quantum_arena::symbols::get_active_universe_ref();
            state
                .approved_universe
                .as_ref()
                .is_some_and(|approved| Arc::ptr_eq(approved, &universe))
                && arena
                    .config
                    .live_fee_schedule
                    .load()
                    .as_ref()
                    .is_some_and(|book| {
                        book.generation() == token.generation
                            && book.rows().len() == universe.len()
                            && !universe.is_empty()
                            && book.rows().iter().zip(universe.iter()).enumerate().all(
                                |(i, (row, symbol))| {
                                    row.symbol.eq_ignore_ascii_case(symbol)
                                        && arena.config.fee_rates_for(i)
                                            == Some((row.maker, row.taker))
                                },
                            )
                    })
        };
        if current && fee_evidence {
            Ok(())
        } else {
            if !token.executor.is_paper_trading() && !fee_evidence {
                state.approved_universe = None;
                self.ready.store(false, Ordering::Release);
                self.reset_fee_requirement(arena, false);
            }
            Err("OMS_ENTRY_WITHHELD: session is stale or unreconciled".into())
        }
    }

    /// Freeze new admission before any potentially slow private query. An old task may
    /// finish its already admitted transport, but cannot submit another entry stage.
    pub fn begin_refresh(&self, token: &SessionToken, arena: &GlobalArena) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.token_is_current(state.generation, token) {
            return false;
        }
        self.ready.store(false, Ordering::Release);
        state.approved_universe = None;
        self.reset_fee_requirement(arena, token.executor.is_paper_trading());
        arena
            .config
            .entry_publication_paused
            .store(true, Ordering::Release);
        true
    }

    /// The callback is synchronous and must not reenter this session. Current zero is a valid
    /// account balance; an old executor's observation never writes the new session's capital.
    pub fn publish_current_balance<F: FnOnce(f64)>(
        &self,
        token: &SessionToken,
        balance: f64,
        publish: F,
    ) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.token_is_current(state.generation, token) && balance.is_finite() && balance >= 0.0 {
            publish(balance);
            true
        } else {
            false
        }
    }

    pub async fn await_quiescence(&self, token: &SessionToken) -> bool {
        loop {
            let notified = self.quiescent.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if !self.token_is_current(state.generation, token) {
                    return false;
                }
                if state.in_flight == 0 {
                    return true;
                }
            }
            notified.await;
        }
    }

    /// CAPITAL-UNICO V4J (punto 1): el validador del cruce de la frontera del transporte. Con el
    /// estado de la sesion tomado y, sin soltarlo, la puerta del libro (el orden de candados de
    /// `replace_executor` y `ocupada`): testigo de la sesion vigente, sesion lista y publicacion no
    /// pausada (un refresco o un relevo), veto del puente y, con reserva, veto del libro, revision
    /// e importe. Los dos candados se sueltan al devolver: ninguno se sostiene durante la red.
    pub fn entrega_vigente(
        &self,
        token: &SessionToken,
        arena: &GlobalArena,
        reserva: Option<quantum_arena::dimensionable::ClaveReserva>,
    ) -> Result<(), String> {
        if arena.cartera_uso.load(Ordering::Acquire) {
            let freno = self
                .freno_cartera
                .get()
                .ok_or("CARTERA_PUBLICADOR_NO_VINCULADO")?;
            return freno.con_uso_para_entrada(arena, |capital| {
                self.entrega_vigente_con_equity(
                    token,
                    arena,
                    reserva,
                    Some(capital.equity),
                    Some(capital),
                )
            });
        }
        if let Some(freno) = self.freno_cartera.get() {
            return freno.con_equity_para_entrada(arena, |equity| {
                self.entrega_vigente_con_equity(token, arena, reserva, Some(equity), None)
            });
        }
        self.entrega_vigente_con_equity(token, arena, reserva, None, None)
    }

    fn entrega_vigente_con_equity(
        &self,
        token: &SessionToken,
        arena: &GlobalArena,
        reserva: Option<quantum_arena::dimensionable::ClaveReserva>,
        equity_f2: Option<f64>,
        capital_cartera: Option<execution_engine::puente_cuenta::CapitalCartera>,
    ) -> Result<(), String> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.token_is_current(state.generation, token) {
            return Err("stale executor session".into());
        }
        if state.aumentos_congelados {
            return Err("OMS_ENTRY_WITHHELD: descuadre de capital USDT".into());
        }
        if !self.ready.load(Ordering::Acquire)
            || arena
                .config
                .entry_publication_paused
                .load(Ordering::Acquire)
        {
            return Err("session is refreshing or unreconciled".into());
        }
        // DEMO-B: la perdida diaria se revalida en cada cruce de la frontera del transporte, con
        // la equity de ese instante (un cruce del suelo en el mismo poll retiene el POST).
        match equity_f2 {
            Some(equity) => self.veto_diario_cartera(arena, equity),
            None => self.veto_diario(arena),
        }?;
        let mut libro = arena
            .config
            .entry_publication_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if quantum_arena::dimensionable::LibroDimensionable::veto_de_admision(arena) {
            return Err("account balance not current for this session".into());
        }
        if let Some(clave) = reserva {
            if !libro.envio_valido_en(arena, clave) {
                return Err("capital revision changed since the decision".into());
            }
        }
        if let Some(capital) = capital_cartera {
            let clave = reserva.ok_or("CARTERA_RESERVA_NO_ACREDITADA")?;
            if !libro.saldo_cartera_sigue_cubierto(capital.saldo_bruto) {
                return Err("CARTERA_SALDO_CAMBIO".into());
            }
            comprobar_margen_cartera(arena, clave, capital)?;
        }
        // CAPITAL-UNICO V4L (L-A1): en el compromiso local (el cliente HTTP, con la solicitud ya
        // construida) la aceptacion se registra AQUI, con la sesion y la puerta aun tomadas: es el
        // mismo paso ordenado por los escritores. Desde aqui el paquete es irrevocable y pertenece
        // a esta revision; nada lo vuelve a comprobar antes de la entrega al transporte.
        entry_dispatch::revalidar_palanca()?;
        if let Some(fase) = quantum_arena::dimensionable::fase_en_compromiso() {
            libro.comprometer(state.generation, reserva, fase);
        }
        drop(libro);
        drop(state);
        Ok(())
    }

    fn admit_transport<'a>(
        &'a self,
        token: &SessionToken,
        arena: &GlobalArena,
    ) -> Result<TransportPermit<'a>, String> {
        let equity_f2 = self.equity_cartera_entrada(arena)?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_entry_locked(&mut state, token, arena, equity_f2)?;
        state.in_flight = state
            .in_flight
            .checked_add(1)
            .ok_or("OMS_IN_FLIGHT_OVERFLOW")?;
        Ok(TransportPermit { session: self })
    }

    /// Held by the complete host task, including post-ack fill attribution, protection and
    /// rollback. Executor replacement cannot move that settlement onto a different account.
    pub fn begin_entry_task(
        self: &Arc<Self>,
        token: &SessionToken,
        arena: &GlobalArena,
    ) -> Result<OwnedEntryPermit, String> {
        let equity_f2 = self.equity_cartera_entrada(arena)?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_entry_locked(&mut state, token, arena, equity_f2)?;
        state.in_flight = state
            .in_flight
            .checked_add(1)
            .ok_or("OMS_IN_FLIGHT_OVERFLOW")?;
        Ok(OwnedEntryPermit {
            session: Arc::clone(self),
        })
    }

    fn release_admission(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight -= 1;
        if state.in_flight == 0 {
            self.quiescent.notify_waiters();
        }
    }

    /// Applies only an observation obtained with the current executor. Stale successes AND
    /// stale errors leave the new session, registry and arena untouched.
    pub fn apply_snapshot(
        &self,
        token: &SessionToken,
        positions: Result<Vec<PositionRiskEntry>, String>,
        orders: Result<Vec<OrderAck>, String>,
        fees: Result<FeeSchedule, String>,
        arena: &GlobalArena,
        now_ms: u64,
    ) -> SnapshotOutcome {
        self.aplicar_y_resumir(
            token,
            LecturasExposicion {
                posiciones: positions,
                ordenes: orders,
                comisiones: fees,
                inicio_mono: None,
            },
            arena,
            now_ms,
        )
    }

    fn aplicar_y_resumir(
        &self,
        token: &SessionToken,
        lecturas: LecturasExposicion,
        arena: &GlobalArena,
        now_ms: u64,
    ) -> SnapshotOutcome {
        let mut open_positions = usize::MAX;
        let outcome = self.apply_snapshot_inner(
            token,
            lecturas.posiciones,
            lecturas.ordenes,
            lecturas.comisiones,
            arena,
            now_ms,
            &mut open_positions,
        );
        self.registrar_resumen(token, &outcome, open_positions, lecturas.inicio_mono);
        self.cortar_capital(token, outcome.status, None);
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_snapshot_inner(
        &self,
        token: &SessionToken,
        positions: Result<Vec<PositionRiskEntry>, String>,
        orders: Result<Vec<OrderAck>, String>,
        fees: Result<FeeSchedule, String>,
        arena: &GlobalArena,
        now_ms: u64,
        open_positions: &mut usize,
    ) -> SnapshotOutcome {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.token_is_current(state.generation, token) {
            return SnapshotOutcome::empty(SnapshotStatus::Stale);
        }
        // Lock order is always session -> publication. Core uses only publication, and
        // rechecks the pause/book under it before publishing a position or debiting capital.
        let mut _publication = arena
            .config
            .entry_publication_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.approved_universe = None;
        self.ready.store(false, Ordering::Release);
        if state.in_flight > 0 {
            self.reset_fee_requirement(arena, token.executor.is_paper_trading());
            let mut outcome = SnapshotOutcome::empty(SnapshotStatus::Blocked);
            outcome.error = Some("OMS_TRANSPORT_STILL_IN_FLIGHT".into());
            return outcome;
        }
        if token.executor.is_paper_trading() {
            *open_positions = 0;
            self.reset_fee_requirement(arena, true);
            self.ready.store(true, Ordering::Release);
            return SnapshotOutcome::empty(SnapshotStatus::Ready);
        }
        self.ready.store(false, Ordering::Release);
        self.reset_fee_requirement(arena, false);
        let (positions, orders, fees) = match (positions, orders, fees) {
            (Ok(positions), Ok(orders), Ok(fees)) => (positions, orders, fees),
            (Err(error), _, _) | (_, Err(error), _) | (_, _, Err(error)) => {
                let mut outcome = SnapshotOutcome::empty(SnapshotStatus::Blocked);
                outcome.error = Some(error);
                return outcome;
            }
        };
        let universe = quantum_arena::symbols::get_active_universe_ref();
        let expected: HashSet<_> = universe.iter().map(|s| s.to_ascii_uppercase()).collect();
        if fees.generation() != token.generation
            || expected.is_empty()
            || expected.len() != universe.len()
            || fees.rows().len() != universe.len()
            || fees
                .rows()
                .iter()
                .zip(universe.iter())
                .any(|(row, symbol)| !row.symbol.eq_ignore_ascii_case(symbol))
        {
            let mut outcome = SnapshotOutcome::empty(SnapshotStatus::Blocked);
            outcome.error = Some("OMS_FEES_INCOMPLETE_OR_WRONG_SESSION".into());
            return outcome;
        }
        *open_positions = positions
            .iter()
            .filter(|p| !p.position_amt.is_finite() || p.position_amt.abs() > 0.0)
            .count();
        // Publish this session's complete symbol schedule before authorization. Global legacy
        // maker/taker scalars are not evidence that every symbol has those account rates.
        arena.config.live_fee_schedule.store(Some(Arc::new(fees)));
        let registry = token.executor.registry();
        // Los ids incluyen las GTX para resolver intenciones. Sólo se eximen del
        // bloqueo las salidas propias que caben juntas en la posición observada.
        let todas = &orders;
        let pendientes;
        let orders = if token.executor.usa_objetivo_paciente() {
            let hedge = token.executor.is_hedge_mode.load(Ordering::SeqCst);
            let mut usadas = HashMap::new();
            pendientes = todas
                .iter()
                .filter(|o| {
                    !o.lado_objetivo(hedge).is_some_and(|largo| {
                        reconciliation::objetivo_respaldado(&positions, o, largo, &mut usadas)
                    })
                })
                .cloned()
                .collect::<Vec<_>>();
            &pendientes
        } else {
            todas
        };
        let report = reconciliation::reconcile_with_orders(&positions, orders, &registry);
        let remote_ids: HashSet<_> = todas.iter().map(|o| o.client_order_id.as_str()).collect();
        // Known resting orders may have no position yet. An active local intent absent
        // from openOrders instead has unknown terminal status: retain it and block entries.
        let unresolved_orders = registry
            .active_orders()
            .iter()
            .filter(|o| !remote_ids.contains(o.client_order_id.as_str()))
            .count();
        // This endpoint lacks a proven pending-entry margin reservation contract. Do not
        // close a flat remote position's local reservation while a resting order may fill.
        // Conditional algo protection is a separate endpoint; no regular order is canceled here.
        if !orders.is_empty() || unresolved_orders > 0 {
            let mut outcome = SnapshotOutcome::empty(SnapshotStatus::Blocked);
            outcome.orphan_orders = report.orphan_remote_orders.len();
            outcome.unresolved_orders = unresolved_orders;
            outcome.pending_regular_orders = orders.len();
            return outcome;
        }
        // I-15: una reserva que espera su llenado bloquea ANTES de reconciliar.
        // Tras una IOC llenada, positionRisk puede tardar en mostrar la
        // posición: con una fila plana, reconcile_arena_checked cerraría la
        // reserva como fantasma, liberaría su margen y el núcleo podría abrir
        // otra entrada encima de la posición real. GLM-210 movió este gate
        // detrás de la reconciliación para curar el bloqueo de la corrida A3,
        // pero aquella ranura no esperaba ningún llenado: el aplanado del
        // sistema inmune le había consumido la confirmación (CL-44b) y ya la
        // había cerrado en el exchange. Esas ranuras (`confirmacion_consumida`)
        // sí pasan a la reconciliación, que las cierra con la fila plana.
        if arena
            .coins
            .iter()
            .any(|coin| coin.positions.slots().iter().any(|p| p.espera_llenado()))
        {
            let mut outcome = SnapshotOutcome::empty(SnapshotStatus::Blocked);
            outcome.error = Some("OMS_UNCONFIRMED_LOCAL_RESERVATION".into());
            return outcome;
        }
        let adopted = report.apply_to_registry_with_rates(&registry, |symbol| {
            quantum_arena::symbols::get_coin_id(symbol)
                .and_then(|ci| arena.config.fee_rates_for(ci))
                .map(|(_, taker)| taker)
        });
        let arena_report = reconciliation::reconcile_arena_checked(&positions, arena, now_ms);
        // CAPITAL-UNICO V4H (INV-G): un cierre que el exchange aplico sin evento local (la
        // reconciliacion cierra una ranura ya plana en el exchange) veta la admision hasta el
        // primer saldo posterior; una moneda plana retira el estimado de su cierre local (ya no
        // llegara fill que lo reemplace) y veta igual. Bajo la misma puerta.
        let mut cierre_externo = arena_report.cierres_externos > 0;
        if cierre_externo {
            _publication.cierre_externo(arena);
        }
        for &coin_id in &arena_report.monedas_planas {
            cierre_externo |= _publication.moneda_plana(arena, coin_id);
        }
        // GLM-210 (A3, 2026-11-06): tras reconciliar, una ranura que SIGUE
        // abierta y sin confirmar bloquea la admisión. Con I-15 sólo puede
        // ser una cuya confirmación consumió el aplanado total y que la fila
        // remota no permitió cerrar (sin fila, o el exchange aún no plano).
        // Su cierre por fila plana es el que curó el bloqueo de la corrida A3
        // (574 snapshots OMS_UNCONFIRMED_LOCAL_RESERVATION seguidos).
        let reserva_no_confirmada = arena.coins.iter().any(|coin| {
            coin.positions
                .slots()
                .iter()
                .any(|p| p.is_open() && !p.exchange_confirmed.load(Ordering::Acquire))
        });
        // Do not manufacture CANCELED acknowledgements merely because no position exists:
        // a regular resting order can be live before it creates a position.
        let pruned = registry.prune_terminated(now_ms.saturating_sub(600_000));
        let ready = arena_report.unresolved.is_empty()
            && report.orphan_remote_orders.is_empty()
            && unresolved_orders == 0
            && !reserva_no_confirmada;
        if ready {
            state.approved_universe = Some(universe);
        }
        arena
            .config
            .entry_publication_paused
            .store(!ready, Ordering::Release);
        self.ready.store(ready, Ordering::Release);
        SnapshotOutcome {
            status: if ready {
                SnapshotStatus::Ready
            } else {
                SnapshotStatus::Blocked
            },
            adopted,
            adjustments: arena_report.adjustments,
            unresolved: arena_report.unresolved.len(),
            orphan_orders: report.orphan_remote_orders.len(),
            unresolved_orders,
            pending_regular_orders: orders.len(),
            pruned,
            error: if reserva_no_confirmada {
                Some("OMS_UNCONFIRMED_LOCAL_RESERVATION".into())
            } else {
                None
            },
            cierre_externo,
        }
    }

    /// El host llama desde el drenaje, con el kill fijo y el vigilante detenido.
    pub async fn aplanar_y_confirmar_apagado(
        &self,
        arena: &GlobalArena,
    ) -> Result<(usize, usize), String> {
        // Un envio que no termina no puede impedir los cierres. Retiene `in_flight`, y con el retiene
        // `refresh_serial` si la conciliacion entro antes: las dos esperas duran un ciclo como mucho.
        // Sin turno o sin quietud se aplana igual, pero la pasada devuelve error y
        // `completar_aplanado` la repite. Un testigo que ya no es de esta sesion no cierra nada: la
        // pasada siguiente toma el vigente.
        let ciclo = std::time::Duration::from_millis(
            execution_engine::aplanado_inmune::PERIODO_CICLO_INMUNE_MS,
        );
        let turno = tokio::time::timeout(ciclo, self.refresh_serial.lock()).await;
        let token = self.snapshot_token();
        if !self.begin_refresh(&token, arena) {
            return Err("SHUTDOWN_OMS_SIN_QUIETUD".into());
        }
        let quieta = match tokio::time::timeout(ciclo, self.await_quiescence(&token)).await {
            Ok(false) => return Err("SHUTDOWN_OMS_SIN_QUIETUD".into()),
            Ok(true) => turno.is_ok(),
            Err(_) => false,
        };
        let executor = token.executor();
        let (canceladas, cerradas) = executor.flatten_all_positions().await?;
        if !quieta {
            return Err("SHUTDOWN_OMS_SIN_QUIETUD".into());
        }
        if !executor.is_paper_trading() {
            let registro = executor.registry();
            if !registro.active_orders().is_empty() {
                let regulares = executor.fetch_all_open_orders().await?;
                executor
                    .resolver_intenciones_ausentes(&regulares, MAX_CONSULTAS_INTENCIONES_AUSENTES)
                    .await;
                if !registro.active_orders().is_empty() {
                    return Err("SHUTDOWN_OMS_INTENCIONES_SIN_RESOLVER".into());
                }
            }
            // Una orden que llene durante los listados debe verse en positionRisk.
            let condicionales = executor.fetch_all_open_algo_orders().await?;
            let regulares = executor.fetch_all_open_orders().await?;
            let positions = executor.fetch_position_risk().await?;
            if !exposicion_plana(
                positions.iter().map(|p| p.position_amt),
                &regulares,
                &condicionales,
            ) {
                return Err("SHUTDOWN_OMS_EXPOSICION_RESIDUAL".into());
            }
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.token_is_current(state.generation, &token) || state.in_flight != 0 {
            return Err("SHUTDOWN_OMS_SESION_O_TRANSPORTE_CAMBIO".into());
        }
        Ok((canceladas, cerradas))
    }

    pub async fn refresh(&self, arena: &GlobalArena) -> SnapshotOutcome {
        // Boot/periodic/transition refreshes must not overlap and publish a ready flag
        // while another pass still holds an older exposure snapshot.
        let _refresh = self.refresh_serial.lock().await;
        let token = self.snapshot_token();
        if !self.begin_refresh(&token, arena) || !self.await_quiescence(&token).await {
            return SnapshotOutcome::empty(SnapshotStatus::Stale);
        }
        if token.executor.is_paper_trading() {
            return self.aplicar_y_resumir(
                &token,
                LecturasExposicion {
                    posiciones: Ok(Vec::new()),
                    ordenes: Ok(Vec::new()),
                    comisiones: Err("local paper scenario".into()),
                    inicio_mono: Some(std::time::Instant::now()),
                },
                arena,
                now_ms(),
            );
        }
        // Position-side assumptions are authorization evidence too. An error leaves
        // the account mode unknown and cannot be repaired by successful fee/position queries.
        if let Err(error) = token.executor.ensure_hedge_mode().await {
            return self.apply_snapshot(
                &token,
                Ok(Vec::new()),
                Ok(Vec::new()),
                Err(format!("OMS_MODE_UNCONFIRMED: {error}")),
                arena,
                now_ms(),
            );
        }
        // Obtain the potentially long per-symbol schedule before the final exposure snapshot.
        let universe = quantum_arena::symbols::get_active_universe_ref();
        let mut rows = Vec::with_capacity(universe.len());
        for symbol in universe.iter() {
            match token.executor.fetch_commission_rate(symbol).await {
                Ok((maker, taker)) => rows.push(SymbolFees {
                    symbol: symbol.to_string(),
                    maker,
                    taker,
                }),
                Err(error) => {
                    return self.apply_snapshot(
                        &token,
                        Ok(Vec::new()),
                        Ok(Vec::new()),
                        Err(format!("OMS_FEES {symbol}: {error}")),
                        arena,
                        now_ms(),
                    );
                }
            }
        }
        let fees = FeeSchedule::new(token.generation, rows).map_err(|e| format!("OMS_FEES: {e:?}"));
        if fees.is_err() {
            return self.apply_snapshot(
                &token,
                Ok(Vec::new()),
                Ok(Vec::new()),
                fees,
                arena,
                now_ms(),
            );
        }
        // La hora de la primera lectura de exposicion impide acreditar una foto vieja
        // aunque la publicacion espere consultas posteriores o un cerrojo del OMS.
        let inicio_exposicion_mono = std::time::Instant::now();
        let positions = token.executor.fetch_position_risk().await;
        if positions.is_err() {
            return self.apply_snapshot(&token, positions, Ok(Vec::new()), fees, arena, now_ms());
        }
        let orders = token.executor.fetch_all_open_orders().await;
        // LG-32: una intención local activa ausente de openOrders se consulta por REST
        // antes de decidir. Sin esto, una orden que el exchange nunca aceptó dejaba
        // `unresolved_orders > 0` para siempre y el OMS no volvía a autorizar entradas.
        if let Ok(abiertas) = &orders {
            token
                .executor
                .resolver_intenciones_ausentes(abiertas, MAX_CONSULTAS_INTENCIONES_AUSENTES)
                .await;
        }
        let outcome = self.aplicar_y_resumir(
            &token,
            LecturasExposicion {
                posiciones: positions,
                ordenes: orders,
                comisiones: fees,
                inicio_mono: Some(inicio_exposicion_mono),
            },
            arena,
            now_ms(),
        );
        // V4H (INV-G): fuera de los candados del OMS y de la puerta (orden puente, sesion, puerta).
        if outcome.cierre_externo {
            if let Some(f) = self.al_cierre_externo.get() {
                f();
            }
        }
        outcome
    }

    pub async fn dispatch_entry<T: EntryTransport>(
        &self,
        token: &SessionToken,
        transport: &T,
        request: &EntryRequest<'_>,
        arena: &GlobalArena,
    ) -> Result<(), String> {
        self.dispatch_entry_reservada(token, transport, request, arena, None).await
    }

    /// CAPITAL-UNICO V4H (INV-F): como [`dispatch_entry`](Self::dispatch_entry), con la reserva
    /// del libro del dimensionable que respalda esta entrada. Justo antes de cada llamada al
    /// exchange el guardia revalida contra el libro: la reserva sigue viva, el libro no veta y
    /// el disponible para ella cubre aun el dimensionable con el que Risk la decidio.
    pub async fn dispatch_entry_reservada<T: EntryTransport>(
        &self,
        token: &SessionToken,
        transport: &T,
        request: &EntryRequest<'_>,
        arena: &GlobalArena,
        reserva: Option<quantum_arena::dimensionable::ClaveReserva>,
    ) -> Result<(), String> {
        if !execution_engine::reparto::del_bot(request.symbol) {
            return Err("OMS_ENTRY_WITHHELD: símbolo fuera del reparto".into());
        }
        entrada_vigente(&token.executor, request.symbol, || Ok(()))?;
        // V4I (INV-E): la orden que respalda la reserva, para atribuirle cada fill del stream.
        // V4J (punto 3): con su cantidad (la misma unidad que la `l` de cada fill).
        if let Some(clave) = reserva {
            arena
                .config
                .entry_publication_gate
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .vincular_orden_con_cantidad(clave, request.client_order_id, request.quantity);
        }
        self.admitir_seis(request)?;
        let guarded = GuardedEntry {
            session: self,
            token,
            transport,
            arena,
            reserva,
        };
        entry_dispatch::dispatch_entry(&guarded, request).await
    }
}

/// Lo que puede cambiar mientras una entrada espera: la moneda se retira, o se llena un cierre y su stop sigue
/// en Binance al precio de antes. Se mira al despachar y en cada entrega, también en la de la hija taker. La
/// `entrega` se decide con los cierres parados: ninguno se anota entre mirarlo y comprometer la orden.
fn entrada_vigente(
    executor: &OrderExecutor,
    simbolo: &str,
    entrega: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    executor.validar_entrada_por_retirada(simbolo)?;
    execution_engine::purga_pendiente::PURGAS_PENDIENTES
        .si_nada_pendiente(simbolo, entrega)
        .unwrap_or_else(|| {
            Err(format!(
                "OMS_ENTRY_WITHHELD: {simbolo} tiene cierres por revisar"
            ))
        })
}

type SettlementSide = (String, bool);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SettlementId {
    symbol: String,
    coin_id: usize,
    slot: usize,
    generation: u64,
}

static SETTLEMENT_SIDES: std::sync::LazyLock<
    Mutex<HashMap<SettlementSide, Arc<tokio::sync::Mutex<()>>>>,
> = std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));
static PENDING_SETTLEMENTS: std::sync::LazyLock<
    Mutex<HashMap<SettlementId, tokio::sync::OwnedMutexGuard<()>>>,
> = std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// A pending guard is owned by this registry, not by the async task stack.
/// Dropping the handle without release therefore cannot open the side early.
pub struct EntrySettlement {
    reservation: EntryReservation,
}

impl EntrySettlement {
    pub async fn acquire(reservation: EntryReservation, is_long: bool) -> Self {
        let side = (reservation.symbol.to_ascii_uppercase(), is_long);
        let lock = {
            let mut sides = SETTLEMENT_SIDES.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(
                sides
                    .entry(side)
                    .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
            )
        };
        let permit = lock.lock_owned().await;
        let id = SettlementId {
            symbol: reservation.symbol.clone(),
            coin_id: reservation.coin_id,
            slot: reservation.slot,
            generation: reservation.generation,
        };
        PENDING_SETTLEMENTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, permit);
        Self { reservation }
    }

    pub fn release(self) {
        Self::release_for(&self.reservation);
    }

    pub fn release_for(reservation: &EntryReservation) -> bool {
        let id = SettlementId {
            symbol: reservation.symbol.clone(),
            coin_id: reservation.coin_id,
            slot: reservation.slot,
            generation: reservation.generation,
        };
        PENDING_SETTLEMENTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id)
            .is_some()
    }
}

pub fn release_confirmed_side(
    arena: &GlobalArena,
    symbol: &str,
    is_long: bool,
    protection_complete: bool,
) -> usize {
    if !protection_complete {
        return 0;
    }
    let mut released = 0;
    PENDING_SETTLEMENTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|id, _| {
            let confirmed = id.symbol.eq_ignore_ascii_case(symbol)
                && arena.coins.get(id.coin_id).is_some_and(|coin| {
                    let position = coin.positions.get_slot(id.slot);
                    position.is_open()
                        && position.generation.load(Ordering::Acquire) == id.generation
                        && position.exchange_confirmed.load(Ordering::Acquire)
                        && position.is_long.load(Ordering::Relaxed) == is_long
                });
            if confirmed {
                released += 1;
            }
            !confirmed
        });
    released
}

pub fn cancel_entry_after_deadline(
    session: &OmsSession,
    token: &SessionToken,
    arena: &GlobalArena,
    reservation: &EntryReservation,
) -> bool {
    if !session.begin_refresh(token, arena) {
        return false;
    }
    quantum_arena::protection_health::mark_dirty();
    match reservation.cancel(arena) {
        Ok(()) => {
            EntrySettlement::release_for(reservation);
            true
        }
        Err(_) => false,
    }
}

pub fn entry_execution_for_host(
    order: Option<&TrackedOrder>,
    paper: bool,
    requested_quantity: f64,
) -> Option<f64> {
    if paper {
        Some(requested_quantity.abs())
    } else {
        execution_engine::ioc_evidence::cantidad_ejecutada_terminal(order)
    }
}

// ap del stream y avgPrice del recibo son medias acumuladas por orden.
// El remanente del maker es otra orden. Hace falta cubrir toda la cantidad confirmada.
fn precio_ejecutado(
    registro: &execution_engine::OrderRegistry,
    simbolo: &str,
    id: &str,
    hija: Option<&str>,
    ejecutada: f64,
) -> Option<f64> {
    let (mut importe, mut cantidad) = (0.0_f64, 0.0_f64);
    for cliente in [Some(id), hija].into_iter().flatten() {
        let o = registro.get(cliente)?;
        if o.symbol != simbolo || o.executed_qty < 0.0 {
            return None;
        }
        if o.executed_qty == 0.0 {
            continue;
        }
        if !(o.avg_price.is_finite() && o.avg_price > 0.0) {
            return None;
        }
        importe += o.avg_price * o.executed_qty;
        cantidad += o.executed_qty;
    }
    let medio = importe / cantidad;
    (cantidad == ejecutada && medio.is_finite() && medio > 0.0).then_some(medio)
}

/// CAPITAL-UNICO V4L (L-A1H): lo que el host hizo con la reserva y el settlement de una entrada
/// tras el resultado del envio. Lo devuelve [`resolver_resultado_de_entrada`], la resolucion que
/// corre el host (`god_engine.rs`) y que las pruebas llaman tal cual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DesenlaceDeEntrada {
    /// Rechazo firme o terminal sin ejecucion: la generacion exacta se cancelo una vez (devuelve
    /// solo lo aun reservado) y su settlement quedo suelto.
    Revertida,
    /// La reserva ya no es cancelable (otra generacion, ya confirmada o ya cancelada): no se toca
    /// nada mas; la proteccion queda sucia.
    ReversionImposible,
    /// Ejecucion acreditada por evidencia terminal de ESTA orden, confirmada con su cantidad.
    /// `envio_ambiguo`: el envio fue ambiguo y la consulta lo resolvio (la proteccion la pone el
    /// vigilante); si no, el host sigue con su bracket.
    Confirmada { ejecutada: f64, envio_ambiguo: bool },
    /// La confirmacion no cuadro con la reserva (otra generacion): se reconcilia.
    ConfirmacionRechazada,
    /// Sin evidencia concluyente (o con evidencia contradictoria): reserva, cargo, settlement y
    /// proteccion se conservan hasta reconciliar. Nada se reenvia.
    Conservada,
    /// El plazo de recuperacion vencio: admision revocada y reserva local cancelada sin certificar.
    CanceladaPorDeadline,
}

/// CAPITAL-UNICO V4L (L-A1H): la reversion de una entrada desde el host. Cancela la generacion
/// EXACTA de la reserva por su mecanismo productivo (`EntryReservation::cancel`, que cancela solo
/// esa generacion, devuelve su margen y quita su reserva del libro bajo la puerta) y, solo si esa
/// cancelacion ocurrio, suelta su settlement. Repetida: la segunda no cancela ni suelta nada.
pub fn revertir_entrada(arena: &GlobalArena, reservation: &EntryReservation) -> bool {
    match reservation.cancel(arena) {
        Ok(()) => {
            EntrySettlement::release_for(reservation);
            true
        }
        Err(_) => {
            quantum_arena::protection_health::mark_dirty();
            false
        }
    }
}

/// V4L (L-A1H, borde de A2): hay evidencia positiva de ejecucion de esta orden (el stream la
/// atribuyo a la reserva, o el registro la vio ejecutar). Un rechazo o un terminal sin ejecucion
/// que lo contradiga no suelta la reserva solo porque el callback del fill llego tarde.
/// El host (`god_engine.rs`, brazos `Revertir` y rechazo firme) y [`resolver_resultado_de_entrada`]
/// lo consultan antes de revertir. En papel no aplica (no hay exchange).
pub fn entrada_con_ejecucion_acreditada(arena: &GlobalArena, executor: &OrderExecutor, reservation: &EntryReservation, client_id: &str) -> bool {
    if executor.is_paper_trading() {
        return false;
    }
    let libro = arena
        .config
        .entry_publication_gate
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .ejecucion_observada(reservation.clave());
    libro
        || executor
            .registry()
            .get(client_id)
            .is_some_and(|o| !(o.executed_qty.is_finite() && o.executed_qty <= 0.0))
}

/// CAPITAL-UNICO V4L (L-A1H): la resolucion PRODUCTIVA del resultado de una entrada del host, con
/// su reserva y su settlement reales. El host la llama con el resultado de
/// [`OmsSession::dispatch_entry_reservada`]; las pruebas, igual.
/// - Ambiguo (o maker sin verificar): proteccion sucia y consulta de ESTA identidad
///   (`resolve_terminal_entry_until`, sin reenvio); el padre no resuelve al hijo maker.
/// - Rechazo firme sin ejecucion: reversion exacta una vez ([`revertir_entrada`]).
/// - `Ok`: la cantidad del terminal de esta orden; sin terminal, la misma consulta.
/// - Con ejecucion acreditada por el stream o el registro, un rechazo o un terminal sin
///   ejecucion no revierte: se conserva hasta reconciliar.
pub async fn resolver_resultado_de_entrada(
    resultado: Result<(), String>,
    session: &OmsSession,
    token: &SessionToken,
    arena: &GlobalArena,
    executor: &OrderExecutor,
    reservation: &EntryReservation,
    client_id: &str,
    cantidad_pedida: f64,
    plazo: std::time::Duration,
) -> DesenlaceDeEntrada {
    use execution_engine::ioc_evidence::DestinoReserva;
    let (mut destino, envio_ambiguo) = match resultado {
        Err(e) if e.starts_with("AMBIGUOUS") || e.starts_with("MAKER_CHASE_UNVERIFIED") => {
            quantum_arena::protection_health::mark_dirty();
            let d = execution_engine::entry_dispatch::resolve_terminal_entry_until(
                executor,
                &reservation.symbol,
                client_id,
                &e,
                plazo,
            )
            .await;
            (d, true)
        }
        Err(_) => (DestinoReserva::Revertir, false),
        Ok(()) => {
            match entry_execution_for_host(executor.registry().get(client_id).as_ref(), executor.is_paper_trading(), cantidad_pedida) {
                Some(ejecutada) => (DestinoReserva::Confirmar { ejecutada }, false),
                None => {
                    quantum_arena::protection_health::mark_dirty();
                    let d = execution_engine::entry_dispatch::resolve_terminal_entry_until(
                        executor,
                        &reservation.symbol,
                        client_id,
                        "AMBIGUOUS: ENTRY_TERMINAL_PENDING",
                        plazo,
                    )
                    .await;
                    (d, false)
                }
            }
        }
    };
    // CAPITAL-UNICO V4M (L-A1H): ruta maker con hija (remanente `mcT_`). El padre no resuelve a la
    // hija ni al reves: cada una se resuelve por SU identidad y su evidencia terminal; solo con las
    // dos terminales se confirma lo ejecutado acreditado (padre + hija). Si alguna sigue sin
    // evidencia (ACK de la hija perdido sin terminal, activa o plazo vencido), se conserva todo.
    let mut marca_margen_compuesto = None;
    let mut remanente = None;
    if !executor.is_paper_trading() {
        // Una hija retenida en la frontera nunca salio (rechazo local: sin orderId ni ejecucion):
        // el remanente quedo retenido y la resolucion previa (conservar) se mantiene.
        let hija_enviada = executor.hija_del_maker(client_id).filter(|h| {
            !executor.registry().get(h).is_some_and(|o| {
                o.status == execution_engine::order_registry::OrderStatus::Rejected && o.order_id == 0 && o.executed_qty == 0.0
            })
        });
        if let Some(hija) = hija_enviada {
            quantum_arena::protection_health::mark_dirty();
            let consultar = |id: String, motivo: &'static str| async move {
                execution_engine::entry_dispatch::resolve_terminal_entry_until(executor, &reservation.symbol, &id, motivo, plazo).await
            };
            let padre = consultar(client_id.to_string(), "AMBIGUOUS: MAKER_PARENT_TERMINAL").await;
            let hijo = consultar(hija.clone(), "AMBIGUOUS: MAKER_CHILD_TERMINAL").await;
            if arena.cartera_uso.load(Ordering::Acquire) {
                marca_margen_compuesto = Some(
                    executor
                        .registry()
                        .marca_terminal(client_id)
                        .zip(executor.registry().marca_terminal(&hija))
                        .map(|(padre, hija)| padre.max(hija)),
                );
            }
            let ejecutada = |d: DestinoReserva| match d {
                DestinoReserva::Confirmar { ejecutada } => Some(ejecutada),
                DestinoReserva::Revertir => Some(0.0),
                _ => None,
            };
            remanente = Some(hija);
            destino = match (ejecutada(padre), ejecutada(hijo)) {
                (Some(p), Some(h)) if p + h > 0.0 => DestinoReserva::Confirmar { ejecutada: p + h },
                (Some(_), Some(_)) => DestinoReserva::Revertir,
                _ => DestinoReserva::Conservar,
            };
        }
    }
    match destino {
        DestinoReserva::Revertir => {
            if entrada_con_ejecucion_acreditada(arena, executor, reservation, client_id) {
                quantum_arena::protection_health::mark_dirty();
                return DesenlaceDeEntrada::Conservada;
            }
            if revertir_entrada(arena, reservation) {
                DesenlaceDeEntrada::Revertida
            } else {
                DesenlaceDeEntrada::ReversionImposible
            }
        }
        DestinoReserva::Confirmar { ejecutada } => {
            let marca = executor.registry().marca_terminal(client_id);
            let confirmacion = if executor.is_paper_trading()
                || !*execution_engine::trade_accounting::PRECIO_REAL_KELLY
            {
                reservation.confirmar_llenado_con_marca(arena, Some(ejecutada), marca)
            } else {
                // Cero es entrada desconocida: en real una media incompleta no enseña.
                let precio = precio_ejecutado(
                    &executor.registry(),
                    &reservation.symbol,
                    client_id,
                    remanente.as_deref(),
                    ejecutada,
                )
                .unwrap_or(0.0);
                reservation.confirmar_llenado_con_precio(
                    arena,
                    Some(ejecutada),
                    marca,
                    Some(precio),
                )
            };
            if confirmacion.is_ok() && arena.cartera_uso.load(Ordering::Acquire) {
                if let Some(marca) = marca_margen_compuesto.unwrap_or(marca) {
                    let _ =
                        reservation.acreditar_margen_confirmado(arena, marca, token.generation());
                }
            }
            match confirmacion {
                Ok(()) => DesenlaceDeEntrada::Confirmada { ejecutada, envio_ambiguo },
                Err(_) => {
                    quantum_arena::protection_health::mark_dirty();
                    DesenlaceDeEntrada::ConfirmacionRechazada
                }
            }
        }
        DestinoReserva::CancelarPorDeadline => {
            let _ = cancel_entry_after_deadline(session, token, arena, reservation);
            DesenlaceDeEntrada::CanceladaPorDeadline
        }
        DestinoReserva::Conservar => {
            quantum_arena::protection_health::mark_dirty();
            DesenlaceDeEntrada::Conservada
        }
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// A local proposal receipt belongs only to the exact event and quantity that produced it.
/// It does not assert that the exchange settled this close.
pub fn matching_local_close(
    receipt: Option<LocalCloseAccounting>,
    event_time_ms: u64,
    quantity: f64,
) -> Option<LocalCloseAccounting> {
    receipt.filter(|r| {
        r.event_time_ms == event_time_ms
            && r.quantity == quantity
            && quantity.is_finite()
            && quantity > 0.0
            && r.entry_price.is_finite()
            && r.entry_price > 0.0
            && r.exit_price.is_finite()
            && r.exit_price > 0.0
            && r.gross_pnl.is_finite()
            && r.entry_fee.is_finite()
            && r.exit_fee.is_finite()
            && r.total_fees().is_finite()
    })
}

/// Binance income is cash flow: negative COMMISSION is a cost, positive is a rebate.
pub fn signed_commission_cost(income: f64) -> Option<f64> {
    income.is_finite().then_some(-income)
}

/// SIGNO-COMISION (pedido 20261117-2355, hallazgo `codex_app_demo_testnet.md` §4): agregado de
/// CUENTA de una pasada del income. Por simbolo llegan sus filas REALIZED_PNL `(t, pnl)`, el
/// funding como FLUJO de caja (+ cobrado, - pagado) y la comision como COSTO
/// (`signed_commission_cost`: + pagada, - rebate). Devuelve `(bruto, flujo_de_costos, filas,
/// ganadoras)` con `flujo_de_costos = funding - costo`, firmado como lo leen el profiler, el
/// breaker de Produccion y el certificado demo (negativo = gasto): `bruto + flujo_de_costos` es
/// el neto, el mismo que el calculo por simbolo (`bruto + funding - costo`). Antes el host sumaba
/// `costo + funding`, y una comision pagada subia el neto.
/// `filas` cuenta filas REALIZED_PNL, no ciclos: un cierre en varios llenados cuenta varias
/// (pendiente separado, documentado en la respuesta del pedido).
pub fn agregado_income_de_cuenta<'a>(
    simbolos: impl IntoIterator<Item = (&'a [(u64, f64)], f64, f64)>,
) -> (f64, f64, u64, u64) {
    let mut bruto = 0.0;
    let mut flujo_de_costos = 0.0;
    let mut filas: u64 = 0;
    let mut ganadoras: u64 = 0;
    for (registros, funding, costo_comision) in simbolos {
        flujo_de_costos += funding - costo_comision;
        for (_, pnl) in registros {
            filas += 1;
            if *pnl > 0.0 {
                ganadoras += 1;
            }
            bruto += pnl;
        }
    }
    (bruto, flujo_de_costos, filas, ganadoras)
}

/// EV neto por fila del certificado demo y del breaker de Produccion. N/D (`None`), nunca 0, sin
/// filas o con bruto, flujo o cociente no finito.
pub fn ev_neto_por_cierre(cierres: u64, bruto: f64, flujo_de_costos: f64) -> Option<f64> {
    if cierres == 0 || !bruto.is_finite() || !flujo_de_costos.is_finite() {
        return None;
    }
    let ev = (bruto + flujo_de_costos) / cierres as f64;
    ev.is_finite().then_some(ev)
}

/// GLM-219: el breaker Prod->Demo con el income de la cuenta (trasladado del bin por
/// SIGNO-COMISION para probarlo sin red). Sin filas no decide; un EV N/D llega como NaN y el
/// orquestador lo trata como no finito (dispara), como antes.
pub fn breaker_de_ingreso(
    orch: &mut god_engine_core::orchestrator::PhaseOrchestrator,
    cierres: u64,
    bruto: f64,
    flujo_de_costos: f64,
) -> bool {
    if cierres == 0 {
        return false;
    }
    orch.registrar_desempeno_prod(cierres, ev_neto_por_cierre(cierres, bruto, flujo_de_costos).unwrap_or(f64::NAN))
}

struct GuardedEntry<'a, T> {
    session: &'a OmsSession,
    token: &'a SessionToken,
    transport: &'a T,
    arena: &'a GlobalArena,
    /// V4H (INV-F): la reserva del libro que respalda esta entrada.
    reserva: Option<quantum_arena::dimensionable::ClaveReserva>,
}

impl<T> GuardedEntry<'_, T> {
    /// V4H (INV-F): la decision sigue siendo la misma revision del capital al enviar.
    fn revalidar_capital(&self) -> Result<(), String> {
        // El veto del PUENTE pudo entrar despues del permiso (el publicador veta antes de
        // esperar la puerta): el libro lo vuelve a mirar aqui, junto al suyo.
        let Some(clave) = self.reserva else { return Ok(()) };
        let valido = self
            .arena
            .config
            .entry_publication_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .envio_valido_en(self.arena, clave);
        if valido {
            Ok(())
        } else {
            Err("OMS_ENTRY_WITHHELD: capital revision changed since the decision".into())
        }
    }
}

struct TransportPermit<'a> {
    session: &'a OmsSession,
}

#[must_use = "retain this permit until the whole entry task, including settlement, finishes"]
pub struct OwnedEntryPermit {
    session: Arc<OmsSession>,
}

impl Drop for OwnedEntryPermit {
    fn drop(&mut self) {
        self.session.release_admission();
    }
}

impl Drop for TransportPermit<'_> {
    fn drop(&mut self) {
        self.session.release_admission();
    }
}

impl<T: EntryTransport> EntryTransport for GuardedEntry<'_, T> {
    fn supports_native_iceberg(&self) -> bool {
        self.transport.supports_native_iceberg()
    }

    async fn configure_leverage(&self, symbol: &str, leverage: u32) -> Result<(), String> {
        let _permit = self.session.admit_transport(self.token, self.arena)?;
        // V4I (INV-F, punto 5c): una propuesta revocada no configura apalancamiento.
        self.revalidar_capital()?;
        // V4J (punto 1): el POST de /leverage tambien cruza la frontera con el validador.
        let frontera = quantum_arena::dimensionable::FronteraDeEnvio::nueva();
        let validar = || self.session.entrega_vigente(self.token, self.arena, self.reserva);
        let mut cambio = std::pin::pin!(async { self.transport.configure_leverage(symbol, leverage).await });
        std::future::poll_fn(|cx| frontera.paso(&validar, || std::future::Future::poll(cambio.as_mut(), cx))).await
    }

    async fn submit_entry(&self, request: &EntryRequest<'_>) -> Result<(), String> {
        // Leverage confirmation may have awaited while OMS was revoked or replaced.
        let _permit = self.session.admit_transport(self.token, self.arena)?;
        self.revalidar_capital()?;
        self.session.admitir_seis(request)?;
        // V4I (INV-F): la frontera es la entrega al transporte, no esta linea. Hasta que el
        // ejecutor entrega su primer POST, una revision vencida al empezar un paso abandona la
        // entrega (0 llamadas). V4J (punto 1): cada cruce de la frontera EJECUTA el validador
        // (`OmsSession::entrega_vigente`: sesion, vetos, revision e importe, bajo la sesion y la
        // puerta), asi que un cambio dentro del mismo `poll`, despues de la revalidacion del
        // inicio del paso, tambien retiene el POST. Los candados se sueltan en el cruce: ninguno
        // durante la red.
        let frontera = quantum_arena::dimensionable::FronteraDeEnvio::nueva();
        let validar = || {
            self.session.revisar_seis(request, frontera.cruzada())?;
            entrada_vigente(&self.token.executor, request.symbol, || {
                self.session
                    .entrega_vigente(self.token, self.arena, self.reserva)
            })
        };
        let mut envio = std::pin::pin!(async { self.transport.submit_entry(request).await });
        std::future::poll_fn(|cx| {
            if !frontera.cruzada() {
                if let Err(e) = self.revalidar_capital() {
                    return std::task::Poll::Ready(Err(e));
                }
            }
            frontera.paso(&validar, || std::future::Future::poll(envio.as_mut(), cx))
        })
        .await
    }
}

/// GLM-216 (bloqueante #2), trasladado por V4M (F8): en demo, persiste el certificado de
/// rentabilidad que la puerta a Produccion exige. Sin cambio de logica respecto del bin.
pub fn persistir_evidencia_demo_en_modo(
    is_demo_mode: bool,
    ruta: &std::path::Path,
    cierres: u64,
    bruto: f64,
    fees: f64,
    wins: u64,
) -> Result<bool, String> {
    if !is_demo_mode {
        return Ok(false);
    }
    let Some(ev_neto_por_trade) = ev_neto_por_cierre(cierres, bruto, fees) else {
        return Ok(false);
    };
    let evidencia = god_engine_core::orchestrator::EvidenciaDemo { cierres, ev_neto_por_trade, wins };
    let texto = serde_json::to_string_pretty(&evidencia).map_err(|e| e.to_string())?;
    std::fs::write(ruta, texto).map_err(|e| e.to_string())?;
    Ok(true)
}

/// CAPITAL-UNICO V4M (F8, dictamen V4L :65-73): el certificado demo se publica con el MISMO testigo
/// de la consulta de income (la era del puente, tomada antes del ejecutor; su ambito es la cuenta y
/// la sesion de esa era). La escritura ocurre bajo el mutex del puente, el mismo del relevo: si el
/// relevo gano, no se escribe nada (`None`). Es una escritura local pequena, no red.
#[allow(clippy::too_many_arguments)]
pub fn certificado_demo_de_era(
    puente: &execution_engine::puente_cuenta::PuenteCuenta,
    era: u64,
    is_demo_mode: bool,
    ruta: &std::path::Path,
    cierres: u64,
    bruto: f64,
    fees: f64,
    wins: u64,
) -> Option<Result<bool, String>> {
    puente.con_era_vigente(era, |_| persistir_evidencia_demo_en_modo(is_demo_mode, ruta, cierres, bruto, fees, wins))
}

/// CAPITAL-UNICO V4K (F8): el registro de los flujos externos de una respuesta del historial de
/// ingresos (`/fapi/v1/income`), el MISMO que corre el lazo del host. Testigo de era: con la era de
/// la consulta vencida (una respuesta retenida que llega despues del relevo) no registra nada y
/// devuelve `None`. El ambito es la cuenta vigente del libro (bajo el mutex del puente y despues la
/// puerta); el activo, el de cada movimiento; un `tranId` repetido (replay) no cuenta otra vez.
/// Solo atribucion: no ajusta pico ni freno (no hay politica de transferencias).
pub fn registrar_flujos_externos_de_era(
    puente: &execution_engine::puente_cuenta::PuenteCuenta,
    era: u64,
    arena: &GlobalArena,
    flujos: &std::sync::Mutex<risk_engine::drawdown::FlujosExternos>,
    entries: &[execution_engine::order_types::IncomeEntry],
) -> Option<Vec<(u64, risk_engine::drawdown::RegistroDeFlujo)>> {
    registrar_flujos_externos_con_fx_de_era(puente, era, arena, flujos, entries, None, None)
}

pub fn registrar_flujos_externos_con_fx_de_era(
    puente: &execution_engine::puente_cuenta::PuenteCuenta,
    era: u64,
    arena: &GlobalArena,
    flujos: &Mutex<risk_engine::drawdown::FlujosExternos>,
    entries: &[execution_engine::order_types::IncomeEntry],
    tasas: Option<&std::collections::HashMap<u64, risk_engine::drawdown::FxPorActivo>>,
    cobertura: Option<(u64, u64)>,
) -> Option<Vec<(u64, risk_engine::drawdown::RegistroDeFlujo)>> {
    let registrar = || {
        let cuenta = arena
            .config
            .entry_publication_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cuenta()
            .unwrap_or(0);
        let mut flujos = flujos.lock().unwrap_or_else(|p| p.into_inner());
        let mut registros = Vec::new();
        for e in entries {
            if risk_engine::drawdown::es_flujo_externo(&e.income_type) {
                // V4L (L-F8): sin identidad nativa (`tranId` 0) no se sintetiza una por tipo y hora:
                // la atribucion queda incierta, sin cifra ni deduplicacion inferidas (id 0).
                if e.tran_id == 0 {
                    registros.push((0, flujos.registrar_sin_identidad(cuenta, e.income)));
                    continue;
                }
                let id = e.tran_id;
                let registro = if let Some(tasas) = tasas {
                    let vacia = risk_engine::drawdown::FxPorActivo::new();
                    flujos.registrar_con_fx(
                        cuenta,
                        risk_engine::drawdown::FlujoExterno {
                            id,
                            activo: &e.asset,
                            importe: e.income,
                        },
                        era,
                        tasas.get(&id).unwrap_or(&vacia),
                    )
                } else {
                    flujos.registrar(cuenta, id, &e.asset, e.income, era)
                };
                registros.push((id, registro));
            }
        }
        registros
    };
    if tasas.is_some() {
        let externos = entries
            .iter()
            .filter(|e| risk_engine::drawdown::es_flujo_externo(&e.income_type));
        let cobertura = cobertura.filter(|_| {
            !externos
                .clone()
                .any(|e| e.tran_id == 0 || e.asset.is_empty() || !e.income.is_finite())
        });
        puente.con_flujos_cartera_v5_de_era(
            era,
            externos.map(|e| (e.asset.as_str(), e.income, e.time, e.tran_id)),
            cobertura,
            registrar,
        )
    } else {
        puente.con_era_vigente(era, |_| registrar())
    }
}

/// CAPITAL-UNICO V4N (F2/F5): el estado del pico que el lazo del inmune lleva de un ciclo al
/// siguiente (antes, variables locales de la tarea del binario).
#[derive(Debug, Clone)]
pub struct PicoDelInmune {
    /// El pico guardado del espacio es ilegible (CL-133): no se sobrescribe.
    pub pico_ilegible: bool,
    /// La marca de la definicion se escribe tras el primer pico guardado.
    pub marca_pendiente: bool,
    pub ruta_pico: std::path::PathBuf,
    pub ruta_marca: std::path::PathBuf,
    /// Ultimo pico persistido en este espacio (0 ⇒ el primer ciclo guarda).
    pub pico_guardado: f64,
}

/// CAPITAL-UNICO V4N (F2/F5): lo que decide un paso del lazo del inmune: la magnitud del freno, su
/// pico, el ambito y la revision del plano en que se escribieron (el testigo con que Risk y el host
/// comparten la decision). `error_de_marca`: la marca de la definicion no se pudo escribir.
#[derive(Debug, Clone, PartialEq)]
pub struct PasoDelFreno {
    pub cap: f64,
    pub pico: f64,
    pub ruta_del_pico: std::path::PathBuf,
    pub ambito: u64,
    pub revision: u64,
    pub error_de_marca: Option<String>,
}

/// CAPITAL-UNICO V4N (F2/F5, dictamen V4L :83 y :118): el paso del host en el ciclo del inmune,
/// el MISMO que llama el binario (antes en linea en `god_engine.rs` y copiado por las pruebas como
/// adaptador). En UN paso bajo el mutex del puente y dentro de UNA escritura del plano: adopta el
/// espacio nuevo del pico si el relevo lo dejo en el buzon (`aplicar_arranque`, la funcion del
/// binario), publica la equity del puente como magnitud del freno (ausencia mientras el pico del
/// ambito esta pendiente), registra el pico y toma la revision que la escritura deja al cerrarse.
/// Fuera del mutex persiste el pico (y la marca tras el primero) salvo pico ilegible. No cambia
/// ningun umbral ni formula: solo traslada el paso.
pub fn paso_del_freno_del_inmune(
    puente: &execution_engine::puente_cuenta::PuenteCuenta,
    arena: &GlobalArena,
    buzon: &Mutex<Option<risk_engine::drawdown::RutasPico>>,
    flujos: &Mutex<risk_engine::drawdown::FlujosExternos>,
    estado: &mut PicoDelInmune,
    aplicar_arranque: impl FnOnce(&GlobalArena, &risk_engine::drawdown::RutasPico, bool) -> (bool, bool),
) -> PasoDelFreno {
    let mut revision = 0u64;
    let (cap, pico, ruta_del_pico, ambito) = puente.con_equity_del_freno(|equity| {
        // V4K (F2): este paso es UNA revision del plano del freno (Risk no combina la equity de
        // este paso con el pico de otro).
        let plano = risk_engine::drawdown::EscrituraDelPlano::abrir(arena);
        let espacio_nuevo = buzon.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(rutas) = espacio_nuevo {
            // V4J (punto 5): nada del ambito anterior mide el pico nuevo.
            arena.capital_exchange.store(f64::NAN, Ordering::Release);
            *flujos.lock().unwrap_or_else(|p| p.into_inner()) = risk_engine::drawdown::FlujosExternos::default();
            (estado.pico_ilegible, estado.marca_pendiente) = aplicar_arranque(arena, &rutas, true);
            estado.ruta_pico = rutas.pico.clone();
            estado.ruta_marca = rutas.marca.clone();
            estado.pico_guardado = 0.0;
        }
        let cap_exchange = equity.unwrap_or(f64::NAN);
        // V4K (F6): con el pico del ambito aun pendiente, la equity no es evidencia lista:
        // ausencia (no escribe pico; el freno la distingue).
        let pendiente = arena.pico_pendiente.load(Ordering::Acquire);
        arena.capital_exchange.store(
            if cap_exchange.is_finite() && !pendiente { cap_exchange } else { f64::NAN },
            Ordering::Release,
        );
        let cap = risk_engine::drawdown::capital_del_freno(arena);
        let pico = risk_engine::drawdown::registrar_pico(&arena.pico_capital, cap);
        // V4L (L-F2): el testigo de este paso es la revision que deja al cerrarse.
        revision = plano.revision_al_cerrar();
        (cap, pico, estado.ruta_pico.clone(), risk_engine::drawdown::ambito_del_plano(arena))
    });
    let error_de_marca = if !estado.pico_ilegible && pico.is_finite() && pico > 0.0 {
        estado.persistir_pico(pico).err()
    } else {
        None
    };
    PasoDelFreno {
        cap,
        pico,
        ruta_del_pico,
        ambito,
        revision,
        error_de_marca,
    }
}

impl PicoDelInmune {
    /// Mantiene el pico anterior cuando falla la escritura y vuelve a intentar la marca
    /// aunque el valor del pico no cambie en el proximo ciclo.
    fn persistir_pico(&mut self, pico: f64) -> Result<(), String> {
        self.persistir_pico_con_unidad(pico, risk_engine::drawdown::UnidadPico::UsdtV4J)
    }

    fn persistir_pico_con_unidad(
        &mut self,
        pico: f64,
        unidad: risk_engine::drawdown::UnidadPico,
    ) -> Result<(), String> {
        if self.pico_ilegible {
            return Err(format!("PICO_ILEGIBLE: {}", self.ruta_pico.display()));
        }
        if !pico.is_finite() || pico <= 0.0 {
            return Err("PICO_SIN_VALOR_ACREDITADO".into());
        }
        if pico > self.pico_guardado {
            risk_engine::drawdown::guardar_pico(&self.ruta_pico, pico)
                .map_err(|e| format!("{}: {e}", self.ruta_pico.display()))?;
            self.pico_guardado = pico;
        }
        if self.marca_pendiente {
            match unidad {
                risk_engine::drawdown::UnidadPico::UsdtV4J => {
                    risk_engine::drawdown::guardar_marca_definicion(&self.ruta_marca)
                }
                risk_engine::drawdown::UnidadPico::CarteraV5 => {
                    risk_engine::drawdown::guardar_marca_definicion_con_unidad(
                        &self.ruta_marca,
                        unidad,
                    )
                }
            }
            .map_err(|e| format!("{}: {e}", self.ruta_marca.display()))?;
            self.marca_pendiente = false;
        }
        Ok(())
    }

    /// Devuelve falso cuando nunca hubo un pico valido. Un archivo ilegible sigue siendo fallo.
    pub fn confirmar_pico_al_apagar(&mut self, pico: f64) -> Result<bool, String> {
        if self.pico_ilegible || (pico.is_finite() && pico > 0.0) {
            self.confirmar_pico(pico).map(|()| true)
        } else {
            Ok(false)
        }
    }

    /// Comprueba los archivos que efectivamente leeria el proximo arranque.
    pub fn confirmar_pico(&mut self, pico: f64) -> Result<(), String> {
        self.persistir_pico(pico)?;
        let leido = std::fs::read_to_string(&self.ruta_pico)
            .map_err(|e| format!("{}: {e}", self.ruta_pico.display()))?;
        if leido.trim().parse::<f64>().ok() != Some(pico)
            || !risk_engine::drawdown::marca_vigente(&self.ruta_marca)
        {
            return Err("PICO_O_MARCA_SIN_ACREDITAR".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod pruebas_ab8 {
    //! AB8 (H3, N1 CODEX sobre AB7): el orden fino del rechazo con la admision cerrada. El punto de
    //! pausa esta DENTRO de `Admision::rechazar`, inmediatamente antes de contar: el codigo sano
    //! todavia posee el cupo ahi; una inversion que libera el cupo antes de contar ya lo solto al
    //! llegar a la misma pausa. La entrada es la real (`observar_sin_esperar`), el cierre es el
    //! real y el oraculo es el almacen y el arranque siguiente con otro objeto (mismo dia).
    use super::*;
    use std::cell::RefCell;
    use std::sync::mpsc;

    type Pausa = (mpsc::Sender<()>, mpsc::Receiver<()>);

    thread_local! {
        static PAUSA: RefCell<Option<Pausa>> = const { RefCell::new(None) };
    }

    /// El punto de pausa: solo en el hilo que la instalo, una vez.
    pub(super) fn pausa_antes_de_contar_el_rechazo() {
        if let Some((avisar, soltar)) = PAUSA.with(|p| p.borrow_mut().take()) {
            let _ = avisar.send(());
            let _ = soltar.recv();
        }
    }

    /// Plazo del arnes (solo detecta un bloqueo; no ordena nada).
    const LARGO: std::time::Duration = std::time::Duration::from_secs(30);
    /// El mismo valor que `GMDD_GEN5` de tests/demo_defensa_sin_esperar_contract.rs:48.
    const GMDD: f64 = 0.50;
    static RELOJ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static SERIE: Mutex<()> = Mutex::new(());

    fn reloj() -> u64 {
        RELOJ.load(Ordering::SeqCst)
    }

    fn carpeta(nombre: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let d =
            std::env::temp_dir().join(format!("tg_ab8_{nombre}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&d).expect("carpeta");
        d
    }

    /// Dia abierto, escrito y acreditado (disco real), con el persistidor lanzado y la admision ya
    /// cerrada por un primer cierre sin confirmar (productor vivo, que despues se retira): registro
    /// ACTIVA, estado acreditado, productores retirados y cola drenada.
    fn admision_cerrada_sin_confirmar(
        cuenta: u64,
        dir: &std::path::Path,
        dia: u64,
    ) -> (Arc<GuardaDiariaHost>, std::path::PathBuf) {
        let corte = dia * risk_engine::perdida_diaria::MS_POR_DIA_UTC;
        RELOJ.store(corte - 1_000, Ordering::SeqCst);
        let ruta = dir.join(format!("perdida_diaria_{cuenta}.txt"));
        let g = Arc::new(GuardaDiariaHost::recuperar(cuenta, ruta.clone(), reloj));
        g.publicar_evidencia(vec![(0.0, 0.0)]);
        let _ = g.observar(100.0, 100.0, GMDD);
        RELOJ.store(corte + 1_000, Ordering::SeqCst);
        let (t, p) = g.observar(100.0, 100.0, GMDD);
        assert!(
            matches!(t, risk_engine::perdida_diaria::Transicion::DiaAbierto(_))
                && p.is_ok()
                && g.acreditado(),
            "{t:?}"
        );
        assert!(g.iniciar_persistidor(Box::new(|_| {})), "persistidor");
        RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
        let productor = g.productor().expect("productor");
        let c0 = g
            .cerrar_limpio(std::time::Duration::ZERO)
            .expect_err("productor vivo: sin confirmar");
        assert!(c0.contains(CAUSA_SIN_QUIETUD), "{c0}");
        drop(productor);
        assert_eq!(
            (
                g.productores_vivos(),
                g.cupos_en_vuelo(),
                g.observaciones_pendientes(),
                g.rechazos_del_cierre()
            ),
            (0, 0, 0, 0)
        );
        assert!(g.acreditado() && !g.cierre_confirmado());
        assert!(registro(&ruta).contains("estado=ACTIVA"), "registro ACTIVA");
        (g, ruta)
    }

    fn registro(ruta: &std::path::Path) -> String {
        std::fs::read_to_string(ruta.with_extension("generacion")).unwrap_or_default()
    }

    fn generacion(ruta: &std::path::Path) -> String {
        registro(ruta)
            .split_whitespace()
            .find_map(|c| c.strip_prefix("generacion="))
            .expect("generacion")
            .to_string()
    }

    /// El arranque siguiente del mismo dia con otro objeto sobre el mismo disco: escribe lo
    /// recuperado y devuelve la decision de apertura con la equity sana.
    fn reinicio(cuenta: u64, ruta: &std::path::Path) -> Result<(), String> {
        let g2 = GuardaDiariaHost::recuperar(cuenta, ruta.to_path_buf(), reloj);
        assert!(
            g2.persistir_pendiente().is_ok() && g2.acreditado(),
            "reinicio: estado recuperado escrito"
        );
        let a = GlobalArena::build_in_own_stack(100.0);
        a.capital_exchange.store(100.0, Ordering::SeqCst);
        g2.permite_apertura(&a)
    }

    /// Rechazo detenido en la pausa, antes de contarse: el cierre de esa ventana no confirma (cupo
    /// vivo), el almacen no tiene recibo ni confirmacion y el arranque retiene, todo observado con
    /// la entrada aun pausada. Al soltarla, el rechazo contado impide el cierre posterior.
    #[test]
    fn ab8_h3_rechazo_pausado_antes_de_contar_con_el_cupo_vivo() {
        let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
        let dir = carpeta("h3_rechazo");
        let cuenta = 181;
        let (g, ruta) = admision_cerrada_sin_confirmar(cuenta, &dir, 20_940);
        let gen = generacion(&ruta);
        let (avisar_tx, avisar_rx) = mpsc::channel::<()>();
        let (soltar_tx, soltar_rx) = mpsc::channel::<()>();
        let ge = Arc::clone(&g);
        let entrada = std::thread::spawn(move || {
            PAUSA.with(|p| *p.borrow_mut() = Some((avisar_tx, soltar_rx)));
            ge.observar_sin_esperar(100.0, 100.0, GMDD)
        });
        avisar_rx
            .recv_timeout(LARGO)
            .expect("rechazo detenido antes de contar");
        // Ventana: el rechazo aun no esta contado.
        let c = g.cerrar_limpio(std::time::Duration::ZERO);
        let registro_ventana = registro(&ruta);
        let recibo_ventana = ruta.with_extension("cierre").exists();
        let arranque_ventana = reinicio(cuenta, &ruta);
        // Efecto primero (observado con la entrada pausada).
        let m = arranque_ventana.expect_err("rechazo pausado sin contar: el arranque debe retener");
        assert!(m.contains(CAUSA_REINICIO_SIN_ACREDITAR), "{m}");
        assert!(
            !registro_ventana.contains("estado=CONFIRMADA") && !recibo_ventana,
            "sin confirmacion en la ventana: {registro_ventana}"
        );
        assert!(
            c.as_ref().is_err_and(|m| m.contains(CAUSA_SIN_QUIETUD)),
            "cupo vivo en la ventana ({c:?})"
        );
        assert!(!g.cierre_confirmado());
        // Despues: se suelta, el rechazo queda contado y el cierre posterior no confirma.
        soltar_tx.send(()).expect("soltar");
        assert!(!entrada.join().expect("entrada"), "rechazada");
        assert_eq!(g.rechazos_del_cierre(), 1);
        let c2 = g
            .cerrar_limpio(LARGO)
            .expect_err("con el rechazo contado no hay confirmacion");
        assert!(c2.contains(CAUSA_CAMBIO_TRAS_SELLO), "{c2}");
        assert!(
            !registro(&ruta).contains(&format!("generacion={gen} estado=CONFIRMADA")),
            "la generacion de g nunca se confirmo"
        );
        assert!(!g.cierre_confirmado());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Control: la misma escena sin rechazo cierra, confirma su generacion y permite el reinicio.
    #[test]
    fn ab8_h3_control_sin_rechazo_confirma_y_permite_el_reinicio() {
        let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
        let dir = carpeta("h3_control");
        let cuenta = 182;
        let (g, ruta) = admision_cerrada_sin_confirmar(cuenta, &dir, 20_941);
        let gen = generacion(&ruta);
        g.cerrar_limpio(LARGO)
            .expect("sin rechazo: cierre confirmado");
        assert!(
            registro(&ruta).contains(&format!("generacion={gen} estado=CONFIRMADA")),
            "{}",
            registro(&ruta)
        );
        let r = reinicio(cuenta, &ruta);
        assert!(r.is_ok(), "control: reinicio permitido ({r:?})");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn kill2_lock_durante_kill_reintenta_purga_regular_despues_de_freno() {
        let intentos = std::cell::Cell::new(0);
        let resultado = completar_aplanado(|| {
            intentos.set(intentos.get() + 1);
            std::future::ready(if intentos.get() == 1 {
                Err("SHUTDOWN_PURGA_PENDIENTE: una regular huerfana".into())
            } else {
                Ok((1, 0))
            })
        })
        .await;
        assert_eq!(resultado, Ok((1, 0)));
        assert_eq!(intentos.get(), 2);
    }

    #[test]
    fn kill2_lock_rechaza_foto_anterior_y_algo_residual() {
        let algo = execution_engine::order_types::OpenAlgoOrder {
            algo_id: 42,
            symbol: "BTCUSDT".into(),
            ..serde_json::from_str("{}").expect("fixture")
        };
        let regular = OrderAck::default();
        assert!(!exposicion_plana([0.0].into_iter(), &[], &[algo]));
        assert!(!exposicion_plana([0.0].into_iter(), &[regular], &[]));
        assert!(!exposicion_plana([f64::NAN].into_iter(), &[], &[]));
        assert!(!exposicion_plana([1.0].into_iter(), &[], &[]));
        assert!(exposicion_plana([0.0].into_iter(), &[], &[]));

        let fuente = include_str!("host_oms.rs");
        let (_, cierre) = fuente
            .split_once("pub async fn aplanar_y_confirmar_apagado(")
            .expect("ancla real del apagado");
        let (cierre, _) = cierre
            .split_once("pub async fn refresh(")
            .expect("ancla real del refresh normal");
        assert!(!cierre.contains("ultimo_resumen"));
        let (aplanado, prueba) = cierre
            .split_once("flatten_all_positions().await?")
            .expect("la prueba sigue a la ultima mutacion");
        assert!(aplanado.contains("await_quiescence"));
        assert!(prueba.contains("fetch_position_risk"));
        assert!(prueba.contains("fetch_all_open_orders"));
        assert!(prueba.contains("fetch_all_open_algo_orders"));
        assert!(prueba.contains("token_is_current"));
    }

    /// Con un envio que no termina, la pasada del apagado no se queda esperando: aplana, no
    /// acredita y deja que se repita. Cuando el envio termina, la misma llamada si acredita.
    #[tokio::test]
    async fn apagado_con_un_envio_colgado_aplana_y_no_acredita() {
        let mut ex = OrderExecutor::new(String::new(), String::new(), true);
        ex.set_paper_trading(true);
        let oms = OmsSession::new(
            Arc::new(ArcSwap::from(Arc::new(ex))),
            Arc::new(AtomicBool::new(false)),
        );
        let arena = GlobalArena::build_in_own_stack(100.0);
        let en_vuelo = |n| {
            oms.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .in_flight = n
        };
        en_vuelo(1);
        let tope = std::time::Duration::from_secs(20);
        let pasada = tokio::time::timeout(tope, oms.aplanar_y_confirmar_apagado(&arena)).await;
        assert_eq!(pasada, Ok(Err("SHUTDOWN_OMS_SIN_QUIETUD".to_string())));
        // La conciliacion periodica se queda con el turno mientras espera al mismo envio.
        let mut conciliacion = Box::pin(oms.refresh(&arena));
        let espera = std::time::Duration::from_millis(50);
        assert!(tokio::time::timeout(espera, &mut conciliacion)
            .await
            .is_err());
        assert!(oms.refresh_serial.try_lock().is_err());
        let pasada = tokio::time::timeout(tope, oms.aplanar_y_confirmar_apagado(&arena)).await;
        assert_eq!(pasada, Ok(Err("SHUTDOWN_OMS_SIN_QUIETUD".to_string())));
        // El envio termina, pero el turno sigue ocupado: aplana y todavia no acredita.
        en_vuelo(0);
        let pasada = tokio::time::timeout(tope, oms.aplanar_y_confirmar_apagado(&arena)).await;
        assert_eq!(pasada, Ok(Err("SHUTDOWN_OMS_SIN_QUIETUD".to_string())));
        drop(conciliacion);
        let pasada = tokio::time::timeout(tope, oms.aplanar_y_confirmar_apagado(&arena)).await;
        assert_eq!(pasada, Ok(Ok((0, 0))));
    }

    #[tokio::test]
    async fn kill2r2_cancelar_refresh_de_latencia_permite_un_reintento() {
        let refrescos = ReintentoTransicion::new();
        let testigo = refrescos.tomar_refresco().expect("primera reserva");
        let (inicio_tx, inicio_rx) = tokio::sync::oneshot::channel();
        let tarea = tokio::spawn(async move {
            let _testigo = testigo;
            let _ = inicio_tx.send(());
            std::future::pending::<()>().await;
        });
        assert!(inicio_rx.await.is_ok());
        assert!(refrescos.tomar_refresco().is_none());
        tarea.abort();
        assert!(tarea.await.is_err_and(|e| e.is_cancelled()));
        assert!(!refrescos.refresco_en_curso());
        let siguiente = refrescos.tomar_refresco();
        assert!(siguiente.is_some());
    }

    #[test]
    fn kill2r2_rearme_rechaza_exposicion_anterior_publicada_despues_y_otro_ejecutor() {
        let crear_ejecutor = || {
            let mut ex = OrderExecutor::new(String::new(), String::new(), true);
            ex.set_paper_trading(true);
            Arc::new(ex)
        };
        let oms = OmsSession::new(
            Arc::new(ArcSwap::from(crear_ejecutor())),
            Arc::new(AtomicBool::new(false)),
        );
        let arena = GlobalArena::build_in_own_stack(100.0);
        let sesion = oms.snapshot_token();
        let dispara = std::time::Instant::now();
        let antes = dispara - std::time::Duration::from_millis(1);
        let lista = SnapshotOutcome::empty(SnapshotStatus::Ready);
        let cuenta = |desde| {
            oms.ultimo_resumen()
                .is_some_and(|r| r.es_listo_sin_pendientes(desde))
        };

        oms.registrar_resumen(&sesion, &lista, 0, Some(antes));
        assert!(!cuenta(dispara));
        oms.registrar_resumen(&sesion, &lista, 0, None);
        assert!(!cuenta(dispara));
        let despues = std::time::Instant::now();
        oms.registrar_resumen(&sesion, &lista, 0, Some(despues));
        assert!(cuenta(dispara));

        assert!(oms.replace_executor(crear_ejecutor(), &arena).is_ok());
        oms.registrar_resumen(&sesion, &lista, 0, Some(despues));
        assert!(!cuenta(dispara));
        oms.registrar_resumen(&oms.snapshot_token(), &lista, 0, Some(despues));
        assert!(cuenta(dispara));
    }

    #[test]
    fn kill1b_lock1_resumen_reconciliacion_exige_ready_sin_pendientes_y_post_disparo() {
        let t0 = std::time::Instant::now();
        let t1 = t0 + std::time::Duration::from_millis(50);
        let limpio = ResumenReconciliacion {
            status: SnapshotStatus::Ready,
            open_positions: 0,
            unresolved: 0,
            orphan_orders: 0,
            unresolved_orders: 0,
            pending_regular_orders: 0,
            generacion: 0,
            inicio_exposicion_mono: Some(t1),
        };
        assert!(limpio.es_listo_sin_pendientes(t0));
        assert!(limpio.es_limpio_y_listo(t0));
        // Anterior al disparo -> no cuenta.
        assert!(!limpio.es_listo_sin_pendientes(t1 + std::time::Duration::from_millis(1)));
        // Con orden pendiente regular -> tampoco cuenta.
        let con_pendiente = ResumenReconciliacion {
            pending_regular_orders: 1,
            ..limpio
        };
        assert!(!con_pendiente.es_listo_sin_pendientes(t0));
        assert!(!con_pendiente.es_limpio_y_listo(t0));
        // Con posicion abierta -> valido solo si es 0 para LOCK1.
        let con_pos = ResumenReconciliacion {
            open_positions: 1,
            ..limpio
        };
        assert!(!con_pos.es_limpio_y_listo(t0));
        // Con Blocked -> nunca cuenta.
        let bloqueado = ResumenReconciliacion {
            status: SnapshotStatus::Blocked,
            ..limpio
        };
        assert!(!bloqueado.es_listo_sin_pendientes(t0));
    }
}
