//! B3.7 — CONTABILIDAD DE CIERRES POR BRACKET (auditoría de disparos, roadmap).
//!
//! POR QUÉ: los cierres TP/SL disparados en el EXCHANGE llegaban como fill
//! + log 💧 y nada más — sin PnL atribuido, sin fees, sin slippage contra el
//! trigger, y SIN alimentar el posterior de Kelly (el risk_envelope sólo
//! aprendía de los cierres del core, la minoría: 10/10 trades del
//! 2026-09-15 cerraron por bracket). Esta pieza cierra el lazo:
//!
//! CÓMO: `on_order_trade_update` reconoce candidatos por tipo o nombre de
//! bracket y junta contexto local de entrada. Esa clasificación no prueba
//! propiedad ni terminalidad. `BracketClose` se entrega a DOS caminos:
//!   1. data/trade_fills.jsonl — serialización validada y escritura asíncrona
//!      sin ACK durable; un registro puede representar un fill parcial.
//!   2. Cola acotada que god_engine drena antes de validar la aritmética y
//!      actualizar estadísticas. Saturación, contexto ausente o invalidez
//!      pueden excluir evidencia; no se garantiza aprender de todos los cierres.
//!
//! HONESTIDAD: si el arena local no tiene la posición (adoptada tras
//! reconexión), entry=0 y pnl_gross=0 — el registro queda como evidencia
//! del disparo (slippage/fees reales) sin inventar PnL; la contabilidad
//! neta del símbolo vive en el exchange (income, ya usada por el
//! fee-breaker B3.6).

use std::sync::LazyLock;
use std::sync::Mutex;

/// Ruta del diario persistente de fills/entradas.
/// CL-48: por entorno (`data/{demo|prod}/`), con la regla del host
/// (`quantum_arena::paths`); se resuelve en el primer uso, tras cargar `.env`.
static FILLS_JOURNAL_PATH: LazyLock<String> =
    LazyLock::new(|| quantum_arena::paths::env_data_path("trade_fills.jsonl"));
/// Ruta del diario de contexto de posiciones (B3.1). CL-48: el MISMO archivo
/// que escribe el host; antes era común a demo y producción, y el respaldo
/// del precio de entrada de un cierre de bracket real podía salir de testnet.
static POSITION_JOURNAL_PATH: LazyLock<String> =
    LazyLock::new(|| quantum_arena::paths::env_data_path("position_journal.jsonl"));

/// Re-crea la carpeta del diario de fills (el disco pudo desaparecer).
fn crear_carpeta_de_fills() {
    if let Some(dir) = std::path::Path::new(FILLS_JOURNAL_PATH.as_str()).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
}

/// Un cierre por pierna de bracket, con todo el contexto disponible.
#[derive(Debug, Clone)]
pub struct BracketClose {
    pub ts_ms: u64,
    pub symbol: String,
    /// La posición que se cerró era long (el fill es SELL).
    pub was_long: bool,
    pub qty: f64,
    /// Precio de entrada conocido por el arena local (0 = desconocido).
    pub entry_price: f64,
    /// Precio reportado de salida; la emergencia legacy puede usar una estimación.
    pub exit_price: f64,
    /// Precio trigger de la pierna (0 si el evento no lo trajo).
    pub stop_price: f64,
    /// Gross PnL: (exit-entry)*qty for long, opposite for short.
    /// Zero may still mean unknown in legacy producers; use numeric validation.
    pub pnl_gross: f64,
    /// Signed costs in one common currency: positive expense, negative rebate.
    /// The record does not yet carry currency or conversion provenance.
    pub fees: f64,
    /// "TP" | "SL" | "TRAIL"
    pub trigger: &'static str,
    /// Slippage del disparo en bps ADVERSOS (positivo = peor que el trigger).
    pub slippage_bps: f64,
}

static PENDING_QUEUE: LazyLock<crossbeam_queue::ArrayQueue<BracketClose>> =
    LazyLock::new(|| crossbeam_queue::ArrayQueue::new(1024));

/// D-701 (DÉCIMA OLA · auditoría integral) — PnL BRUTO DE UN CIERRE, FUENTE ÚNICA.
///
/// Un largo gana cuando sale POR ENCIMA de su entrada y un corto cuando sale por
/// debajo. La contabilidad de brackets lo calculaba como
/// `(entrada − salida)·qty·signo` con `signo = +1` para el largo: el signo
/// quedaba invertido en las DOS direcciones, de modo que cada TP se apuntaba
/// como pérdida y cada SL como ganancia. Estaba latente sólo porque el contexto
/// de entrada nunca llegaba (`entry_price == 0`); en cuanto se cablea, Kelly y
/// el win-rate aprenden justo al revés.
///
/// `reconciliation.rs` ya tenía la fórmula correcta: aquí vive una sola vez y la
/// consumen ambos caminos. El wrapper legacy devuelve 0 ante contexto inválido
/// o aritmética no representable: no distingue esos casos de un cierre plano.
/// Los consumidores de aprendizaje deben usar la API checked y conservar el error.
#[inline]
pub fn gross_pnl(was_long: bool, entry_price: f64, exit_price: f64, qty: f64) -> f64 {
    // Compatibility only: zero is not proof of a breakeven outcome.
    checked_gross_pnl(was_long, entry_price, exit_price, qty).unwrap_or(0.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccountingError {
    InvalidSymbol,
    InvalidQuantity,
    InvalidEntryPrice,
    InvalidExitPrice,
    InvalidStopPrice,
    InvalidGrossPnl,
    InvalidFees,
    InvalidSlippage,
    NonFiniteCalculation,
    Underflow,
    Serialization,
}

/// Arithmetic validation only. Does not attest a fill, its owner or its currency.
pub fn checked_gross_pnl(was_long: bool, entry_price: f64, exit_price: f64, qty: f64)
    -> Result<f64, AccountingError> {
    if !entry_price.is_finite() || entry_price <= 0.0 { return Err(AccountingError::InvalidEntryPrice); }
    if !exit_price.is_finite() || exit_price <= 0.0 { return Err(AccountingError::InvalidExitPrice); }
    if !qty.is_finite() || qty <= 0.0 { return Err(AccountingError::InvalidQuantity); }
    let result = if was_long {
        (exit_price - entry_price) * qty
    } else {
        (entry_price - exit_price) * qty
    };
    if !result.is_finite() { return Err(AccountingError::NonFiniteCalculation); }
    if result == 0.0 && entry_price != exit_price { return Err(AccountingError::Underflow); }
    Ok(result)
}

impl BracketClose {
    /// Reject numeric corruption before statistics/learning. Missing entry (0)
    /// is not breakeven. This does NOT establish provenance or deduplication.
    pub fn checked_numeric_net_pnl(&self) -> Result<f64, AccountingError> {
        self.validate_journal_fields()?;
        checked_gross_pnl(self.was_long, self.entry_price, self.exit_price, self.qty)?;
        let net = self.pnl_gross - self.fees;
        if net.is_finite() { Ok(net) } else { Err(AccountingError::NonFiniteCalculation) }
    }

    fn validate_journal_fields(&self) -> Result<(), AccountingError> {
        if self.symbol.trim().is_empty() { return Err(AccountingError::InvalidSymbol); }
        if !self.qty.is_finite() || self.qty <= 0.0 { return Err(AccountingError::InvalidQuantity); }
        // Zero entry retains diagnostic records from legacy unknown-context producers.
        if !self.entry_price.is_finite() || self.entry_price < 0.0 { return Err(AccountingError::InvalidEntryPrice); }
        if !self.exit_price.is_finite() || self.exit_price <= 0.0 { return Err(AccountingError::InvalidExitPrice); }
        if !self.stop_price.is_finite() || self.stop_price < 0.0 { return Err(AccountingError::InvalidStopPrice); }
        if !self.pnl_gross.is_finite() { return Err(AccountingError::InvalidGrossPnl); }
        if !self.fees.is_finite() { return Err(AccountingError::InvalidFees); }
        if !self.slippage_bps.is_finite() { return Err(AccountingError::InvalidSlippage); }
        if !(self.pnl_gross - self.fees).is_finite() { return Err(AccountingError::NonFiniteCalculation); }
        Ok(())
    }

    /// Pure serializer, preserving the legacy keys without fixed decimal truncation.
    /// Serialization is not durable persistence; zero entry is diagnostic-only.
    pub fn journal_line(&self) -> Result<String, AccountingError> {
        self.validate_journal_fields()?;
        let value = serde_json::json!({
            "ts": self.ts_ms, "sym": self.symbol, "trig": self.trigger,
            "long": self.was_long, "qty": self.qty, "entry": self.entry_price,
            "exit": self.exit_price, "stop": self.stop_price,
            "pnl_gross": self.pnl_gross, "fees": self.fees,
            "net": self.pnl_gross - self.fees, "slip_bps": self.slippage_bps
        });
        serde_json::to_string(&value).map(|s| s + "\n").map_err(|_| AccountingError::Serialization)
    }
}
/// Serializa los tests que tocan la cola global PENDING (cargo test corre
/// los módulos en paralelo dentro del mismo binario).
#[cfg(test)]
pub(crate) static TEST_QUEUE_LOCK: Mutex<()> = Mutex::new(());

/// Reconoce los tres tipos canónicos usados como candidatos a bracket local.
/// El tipo exacto evita coincidencias por substring, pero no demuestra por sí
/// solo reduce-only, propiedad de la posición ni identidad del fill.
pub fn is_closing_bracket_order(order_type: &str) -> bool {
    matches!(order_type, "STOP_MARKET" | "TAKE_PROFIT_MARKET" | "TRAILING_STOP_MARKET")
}

/// Clasifica el trigger por tipo de orden.
pub fn trigger_kind(order_type: &str) -> &'static str {
    if order_type.contains("TAKE_PROFIT") {
        "TP"
    } else if order_type.contains("TRAILING") {
        "TRAIL"
    } else {
        "SL"
    }
}

/// B3.7 (repro demo_v26) — clasificación RESPALDO por clientOrderId.
///
/// El servicio de Algo (migración OCO-F5) puede convertir la pierna
/// condicional disparada en una orden MARKET normal: en ese caso el campo
/// `o` del ORDER_TRADE_UPDATE ya no identifica el cierre y la detección
/// por tipo lo pierde. Las piernas usan una convención de nombres, NO una firma:
///   · watchdog top-up:  "wdTP_<micros>_<intent>" / "wdSL_<micros>_<intent>"
///   · OCO de entrada:   "<base>_TP" / "<base>_TPR" / "<base>_SL" / "<base>_SLR"
/// Los ids de ENTRADA ("cL_", "cS_", "mc_", "iceberg_") y los reduce-only
/// de emergencia (UUID simple, sin guiones bajos) NO matchean — sus cierres
/// los contabiliza el core (o el despacho X-008), no este diario.
pub fn bracket_close_kind_by_client_id(client_order_id: &str) -> Option<&'static str> {
    if client_order_id.starts_with("wdTP_") {
        Some("TP")
    } else if client_order_id.starts_with("wdSL_") {
        Some("SL")
    } else if client_order_id.ends_with("_TPR") || client_order_id.ends_with("_TP") {
        Some("TP")
    } else if client_order_id.ends_with("_SLR") || client_order_id.ends_with("_SL") {
        Some("SL")
    } else {
        None
    }
}

/// MOD1/4-012 (INFORME-14): escritura de diario en hilo de FONDO.
///
/// Los handlers del user-data stream corrían `std::fs` write DENTRO del hilo
/// del WebSocket privado — cada disparo de TP/SL y cada fill de entrada
/// bloqueaba el runtime que debe procesar fills en microsegundos. Ahora las
/// líneas formateadas se envían por un canal mpsc que un hilo dedicado
/// (`trade-fills-io`) drena y escribe. El handle del archivo se abre UNA vez
/// y se conserva (antes se re-abría por línea). PARCHE r1: si el hilo
/// drenador muere, ya NO se cae a escritura síncrona en el hilo del stream:
/// se RELANZA el escritor UNA vez y la línea se reintenta por el canal nuevo;
/// si no queda escritor, la línea se cuenta y se avisa (máx. 1/min) — el fill
/// sigue como evidencia en el Auditor Interno (sink del host) y en la
/// contabilidad del exchange. Esta ruta sigue sin ACK durable y puede perder
/// datos por errores de disco o caída del proceso; la cola de I/O no es
/// acotada.
enum FillsMsg {
    Linea(String),
    Volcar(std::sync::mpsc::Sender<()>),
}

static FILLS_LINE_TX: LazyLock<std::sync::mpsc::Sender<FillsMsg>> = LazyLock::new(|| {
    let (tx, rx) = std::sync::mpsc::channel::<FillsMsg>();
    // Hilo demonio por diseño: el proceso vive mientras el motor viva.
    let spawned = std::thread::Builder::new()
        .name("trade-fills-io".to_string())
        .spawn(move || drain_fills_journal(rx));
    if let Err(ref e) = spawned {
        println!(
                "⚠️ [TRADE-FILLS] no se pudo spawn del hilo de I/O ({}): el escritor se relanzará una vez al primer fill",
                e
            );
    }
    tx
});

/// PARCHE r1: era del escritor de fills. 0 = escritor original, 1 = relanzado.
/// El relevo se publica con Release DESPUÉS de fijar `FILLS_LINE_TX_R1`.
static FILLS_ERA: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sender del escritor relanzado; sólo existe en la era 1.
static FILLS_LINE_TX_R1: std::sync::OnceLock<std::sync::mpsc::Sender<FillsMsg>> =
    std::sync::OnceLock::new();

/// PARCHE r1: 0 = sin relances, 1 = relanzado, 2 = relance agotado o fallido.
static FILLS_RELANCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// PARCHE r1: líneas contadas por escritor muerto sin relance disponible.
pub static FILLS_SIN_ESCRITOR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// PARCHE r1: marca (ms de reloj) del último aviso de línea sin escritor
/// (máx. 1 aviso por minuto).
static FILLS_ULTIMO_AVISO_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn drain_fills_journal(rx: std::sync::mpsc::Receiver<FillsMsg>) {
    use std::io::Write;
    crear_carpeta_de_fills();
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(FILLS_JOURNAL_PATH.as_str())
        .ok();
    while let Ok(msg) = rx.recv() {
        let line = match msg {
            FillsMsg::Linea(line) => line,
            FillsMsg::Volcar(ack) => {
                // File::write_all ya está en el SO; el ack certifica que el
                // canal quedó procesado hasta este punto.
                let _ = ack.send(());
                continue;
            }
        };
        if file.is_none() {
            // Disco/directorio reapareció: reabrir antes de soltar la línea.
            crear_carpeta_de_fills();
            file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(FILLS_JOURNAL_PATH.as_str())
                .ok();
        }
        match file.as_mut() {
            Some(f) => {
                let _ = f.write_all(line.as_bytes());
            }
            None => {
                // Sin handle: escritura directa de emergencia (este hilo es el
                // escritor de fondo, no el hilo del stream).
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(FILLS_JOURNAL_PATH.as_str())
                {
                    let _ = f.write_all(line.as_bytes());
                }
            }
        }
    }
}

/// PARCHE r1: entrega la línea al escritor de la era vigente. `false` = canal
/// muerto (hilo escritor caído). El `send` del canal no acotado nunca bloquea.
fn entregar_linea_al_escritor(line: String) -> bool {
    if FILLS_ERA.load(std::sync::atomic::Ordering::Acquire) == 0 {
        FILLS_LINE_TX.send(FillsMsg::Linea(line)).is_ok()
    } else {
        FILLS_LINE_TX_R1
            .get()
            .is_some_and(|tx| tx.send(FillsMsg::Linea(line)).is_ok())
    }
}

/// PARCHE r1: relanza el hilo escritor UNA sola vez (CAS sobre
/// `FILLS_RELANCE`). Devuelve el sender nuevo si ESTA invocación ganó el
/// relance; `None` si ya se había relanzado o el spawn falló (estado
/// terminal: contar y avisar, nunca escribir en el hilo del stream).
fn relanzar_escritor_fills() -> Option<std::sync::mpsc::Sender<FillsMsg>> {
    if FILLS_RELANCE
        .compare_exchange(
            0,
            1,
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::Relaxed,
        )
        .is_err()
    {
        return None;
    }
    let (tx, rx) = std::sync::mpsc::channel::<FillsMsg>();
    let spawned = std::thread::Builder::new()
        .name("trade-fills-io-r1".to_string())
        .spawn(move || drain_fills_journal(rx));
    match spawned {
        Ok(_join) => {
            let _ = FILLS_LINE_TX_R1.set(tx.clone());
            // Publicar la era DESPUÉS de fijar el sender nuevo.
            FILLS_ERA.store(1, std::sync::atomic::Ordering::Release);
            println!(
                "♻️ [TRADE-FILLS] escritor relanzado (trade-fills-io-r1) tras la caída del canal"
            );
            Some(tx)
        }
        Err(ref e) => {
            FILLS_RELANCE.store(2, std::sync::atomic::Ordering::SeqCst);
            println!(
                "⚠️ [TRADE-FILLS] el relance del escritor falló ({}): las líneas se cuentan y se avisan, sin escritura en el hilo del stream",
                e
            );
            None
        }
    }
}

/// PARCHE r1: línea sin escritor disponible. Se cuenta y se avisa como máximo
/// una vez por minuto; NO se escribe nada aquí (este código corre en el hilo
/// del stream de órdenes). El fill sigue como evidencia en el sink del host
/// (Auditor Interno) y en la contabilidad del exchange.
fn contar_linea_sin_escritor() {
    let n = FILLS_SIN_ESCRITOR.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let ahora_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let ultimo = FILLS_ULTIMO_AVISO_MS.load(std::sync::atomic::Ordering::Relaxed);
    if ahora_ms.saturating_sub(ultimo) >= 60_000
        && FILLS_ULTIMO_AVISO_MS
            .compare_exchange(
                ultimo,
                ahora_ms,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_ok()
    {
        eprintln!(
            "🚨 [TRADE-FILLS] escritor de fills muerto y sin relance: {n} líneas contadas sin escribir; el fill queda como evidencia en el Auditor Interno y en la contabilidad del exchange"
        );
    }
}

/// Envía una línea al hilo de I/O. PARCHE r1: si el escritor murió, se
/// relanza UNA vez y la línea se reintenta por el canal nuevo; si no hay
/// escritor, se cuenta y se avisa. NUNCA escribe en el hilo del llamador.
fn journal_append(line: String) {
    if entregar_linea_al_escritor(line.clone()) {
        return;
    }
    if let Some(tx) = relanzar_escritor_fills() {
        // El escritor acaba de renacer: reintentar la línea que falló.
        let _ = tx.send(FillsMsg::Linea(line));
        return;
    }
    contar_linea_sin_escritor();
}

/// PARCHE r1: drenado del diario de fills para el apagado ordenado: encola un
/// comprobante detrás de todo lo pendiente y espera el ack del escritor de la
/// era vigente. Acotado (5 s de reintento + 5 s de ack): nunca cuelga.
pub fn drenar_diario_de_fills() -> bool {
    let tx: &std::sync::mpsc::Sender<FillsMsg> =
        if FILLS_ERA.load(std::sync::atomic::Ordering::Acquire) == 0 {
            &FILLS_LINE_TX
        } else {
            match FILLS_LINE_TX_R1.get() {
                Some(t) => t,
                None => &FILLS_LINE_TX,
            }
        };
    let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();
    if tx.send(FillsMsg::Volcar(ack_tx)).is_err() {
        return false;
    }
    ack_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .is_ok()
}

/// Registra un cierre: append al diario persistente (hilo de fondo) + cola para Kelly.
pub fn record_bracket_close(rec: BracketClose) {
    // Valid syntax/numbers before either queue. Enqueue is NOT durable commit.
    let line = match rec.journal_line() {
        Ok(line) => line,
        Err(reason) => {
            INVALID_RECORDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!("[ACCOUNTING] rejected invalid close record: {:?}", reason);
            return;
        }
    };
    journal_append(line);
    if let Err(rec) = PENDING_QUEUE.push(rec) {
        // D-710 (DÉCIMA OLA · auditoría integral): el descarte era SILENCIOSO.
        // Cada cierre perdido es una operación que no alimenta el posterior
        // de Kelly ni el win-rate, y la muestra queda censurada sin que nadie
        // pueda saberlo — justo el defecto que esta contabilidad existe para
        // cerrar. Se cuenta y se informa.
        let n = DESCARTADOS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n == 1 || n % 50 == 0 {
            println!(
                "🚨 [CONTABILIDAD] Cola de cierres llena (1024): {} cierres DESCARTADOS — la estadística de Kelly y el win-rate quedan censurados hasta que se drene",
                n
            );
        }
        let _ = rec;
    }
}

/// D-710: cierres perdidos por cola llena. Cualquier valor > 0 invalida la
/// muestra con la que aprende Kelly.
pub static DESCARTADOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Numeric/serialization rejections, separate from queue-capacity losses.
pub static INVALID_RECORDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// D-710: cuántos cierres se han descartado por cola llena desde el arranque.
pub fn cierres_descartados() -> u64 {
    DESCARTADOS.load(std::sync::atomic::Ordering::Relaxed)
}

/// F1-065 (Ola Ω172): Comprueba en nanosegundos (O(1) atómico lock-free) si existen cierres pendientes.
#[inline(always)]
pub fn has_pending_bracket_closes() -> bool {
    !PENDING_QUEUE.is_empty()
}

/// Drena la cola de cierres pendientes de forma lock-free (el host la consume cada tick).
pub fn drain_bracket_closes() -> Vec<BracketClose> {
    if PENDING_QUEUE.is_empty() {
        return Vec::new();
    }
    let mut batch = Vec::with_capacity(PENDING_QUEUE.len());
    while let Some(bc) = PENDING_QUEUE.pop() {
        batch.push(bc);
    }
    batch
}

/// Drena la cola directamente en un buffer reutilizable preasignado para cero asignaciones.
#[inline]
pub fn drain_bracket_closes_into(target: &mut Vec<BracketClose>) {
    while let Some(bc) = PENDING_QUEUE.pop() {
        target.push(bc);
    }
}

/// B3.10 — FILL DE ENTRADA al diario (evidencia, sin cola): con el flag
/// maker se mide la selección adversa de la ruta maker (¿los fills maker
/// entran en peor precio relativo que los taker?) una vez que existan
/// ambas poblaciones. `long` = dirección de la posición ABIERTA.
/// B3.21 — FALLBACK DE CONTEXTO para cierres de bracket: la reconciliación
/// (ciclo 60s) puede consumir la posición local — y poner entry_price=0 —
/// ANTES de que el fill del bracket llegue al stream. El diario de entradas
/// (position_journal.jsonl, B3.1) existe precisamente para cargar ese
/// contexto: devuelve el ÚLTIMO px de entrada registrado para símbolo+lado.
/// MOD1/4-012 (INFORME-14): caché del diario de contexto con firma
/// (mtime, len). Antes, cada disparo de TP/SL re-leía y re-parseaba el
/// position_journal.jsonl COMPLETO dentro del hilo del WebSocket — a 10k
/// entradas eran 10k parses serde bloqueando el procesamiento de fills.
/// Ahora: un `metadata` barato por llamada; sólo si la firma cambió (append
/// nuevo o compactación del host) se re-lee y re-parsea.
struct JournalCache {
    loaded: bool,
    sig: Option<(std::time::SystemTime, u64)>,
    /// (sym, was_long, ts, px) en orden de archivo.
    entries: Vec<(String, bool, u64, f64)>,
}

static JOURNAL_CACHE: LazyLock<Mutex<JournalCache>> = LazyLock::new(|| {
    Mutex::new(JournalCache {
        loaded: false,
        sig: None,
        entries: Vec::new(),
    })
});

pub fn last_journal_entry_px(symbol: &str, was_long: bool) -> Option<f64> {
    let sig = std::fs::metadata(POSITION_JOURNAL_PATH.as_str())
        .ok()
        .and_then(|m| m.modified().ok().map(|t| (t, m.len())));
    let mut cache = JOURNAL_CACHE
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if !cache.loaded || cache.sig != sig {
        let content = std::fs::read_to_string(POSITION_JOURNAL_PATH.as_str()).unwrap_or_default();
        let mut entries = Vec::new();
        for line in content.lines() {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            let sym = v.get("sym").and_then(|x| x.as_str()).unwrap_or("");
            let long = v.get("long").and_then(|x| x.as_bool()).unwrap_or(false);
            let px = v.get("px").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let ts = v.get("ts").and_then(|x| x.as_u64()).unwrap_or(0);
            if px > 0.0 {
                entries.push((sym.to_string(), long, ts, px));
            }
        }
        cache.sig = sig;
        cache.entries = entries;
        cache.loaded = true;
    }
    // Último px por ts (empate → el más tardío en orden de archivo), idéntico
    // a la semántica del escaneo .rev() original.
    let mut best: Option<(u64, f64)> = None;
    for (sym, long, ts, px) in cache.entries.iter() {
        if sym == symbol && *long == was_long && best.map(|(b, _)| *ts >= b).unwrap_or(true) {
            best = Some((*ts, *px));
        }
    }
    best.map(|(_, px)| px)
}

pub fn record_entry_fill(
    ts_ms: u64,
    symbol: &str,
    long: bool,
    qty: f64,
    price: f64,
    is_maker: bool,
    commission: f64,
) {
    match entry_fill_journal_line(ts_ms, symbol, long, qty, price, is_maker, commission) {
        Ok(line) => journal_append(line),
        Err(reason) => {
            INVALID_RECORDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!("[ACCOUNTING] rejected invalid entry record: {:?}", reason);
        }
    }
}

/// Pure entry serializer; signed commission must already have a currency contract.
pub fn entry_fill_journal_line(ts_ms: u64, symbol: &str, long: bool, qty: f64,
    price: f64, is_maker: bool, commission: f64) -> Result<String, AccountingError> {
    if symbol.trim().is_empty() { return Err(AccountingError::InvalidSymbol); }
    if !qty.is_finite() || qty <= 0.0 { return Err(AccountingError::InvalidQuantity); }
    if !price.is_finite() || price <= 0.0 { return Err(AccountingError::InvalidEntryPrice); }
    if !commission.is_finite() { return Err(AccountingError::InvalidFees); }
    let value = serde_json::json!({"kind":"ENTRY", "ts":ts_ms, "sym":symbol,
        "long":long, "qty":qty, "px":price, "maker":is_maker, "fee":commission});
    serde_json::to_string(&value).map(|s| s + "\n").map_err(|_| AccountingError::Serialization)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b3_7_clasifica_triggers_y_piernas() {
        assert!(is_closing_bracket_order("STOP_MARKET"));
        assert!(is_closing_bracket_order("TAKE_PROFIT_MARKET"));
        assert!(is_closing_bracket_order("TRAILING_STOP_MARKET"));
        assert!(!is_closing_bracket_order("MARKET"));
        assert!(!is_closing_bracket_order("LIMIT"));
        assert_eq!(trigger_kind("TAKE_PROFIT_MARKET"), "TP");
        assert_eq!(trigger_kind("TRAILING_STOP_MARKET"), "TRAIL");
        assert_eq!(trigger_kind("STOP_MARKET"), "SL");
    }

    /// B3.7 repro demo_v26: la detección por tipo NO es suficiente si el
    /// servicio Algo convierte la pierna disparada en MARKET — el respaldo
    /// por clientOrderId firmado debe atraparla. Y los cierres de emergencia
    /// (UUID simple) / entradas ("mc_", "cL_", "iceberg_") NO son bracket.
    #[test]
    fn b3_7_repro_respaldo_por_client_id() {
        // El fill real del repro: MARKET reduce-only con UUID simple — NO es
        // bracket (lo cuenta el core vía su despacho X-008).
        let repro_uuid = "01a0a929a0af73c28a7822088668d314";
        assert!(!is_closing_bracket_order("MARKET"));
        assert!(bracket_close_kind_by_client_id(repro_uuid).is_none());
        // Entradas: nunca bracket.
        assert!(bracket_close_kind_by_client_id("mc_1789544472577123").is_none());
        assert!(bracket_close_kind_by_client_id("cL_0123456789abcdef0123456789abcdef").is_none());
        assert!(bracket_close_kind_by_client_id("iceberg_01").is_none());
        // Pierna disparada convertida a MARKET: el id firmado la rescata.
        assert_eq!(
            bracket_close_kind_by_client_id("wdTP_1789544472_0"),
            Some("TP")
        );
        assert_eq!(
            bracket_close_kind_by_client_id("wdSL_1789544472_1"),
            Some("SL")
        );
        assert_eq!(
            bracket_close_kind_by_client_id("CONT_oco_1789544472577_1_TP"),
            Some("TP")
        );
        assert_eq!(
            bracket_close_kind_by_client_id("CONT_oco_1789544472577_2_SLR"),
            Some("SL")
        );
        assert_eq!(bracket_close_kind_by_client_id("CONT_oco_1_1_TPR"), Some("TP"));
        // Canónico por tipo sigue mandando cuando está disponible.
        assert!(is_closing_bracket_order("TAKE_PROFIT_MARKET"));
        assert!(bracket_close_kind_by_client_id("otro_id").is_none());
    }

    #[test]
    fn b3_7_cola_drena_y_vacia() {
        let _guard = TEST_QUEUE_LOCK.lock();
        record_bracket_close(BracketClose {
            ts_ms: 1,
            symbol: "TESTUSDT".into(),
            was_long: true,
            qty: 1.0,
            entry_price: 100.0,
            exit_price: 101.0,
            stop_price: 101.0,
            pnl_gross: 1.0,
            fees: 0.1,
            trigger: "TP",
            slippage_bps: 0.0,
        });
        let drained = drain_bracket_closes();
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].symbol, "TESTUSDT");
        assert!(drain_bracket_closes().is_empty());
    }

    #[test]
    fn d701_el_largo_gana_subiendo_y_el_corto_bajando() {
        // Largo 100 → 110 con 1 unidad: +10. La fórmula anterior daba −10.
        assert!((gross_pnl(true, 100.0, 110.0, 1.0) - 10.0).abs() < 1e-9);
        // Largo 100 → 90: −10.
        assert!((gross_pnl(true, 100.0, 90.0, 1.0) + 10.0).abs() < 1e-9);
        // Corto 100 → 90: +10.
        assert!((gross_pnl(false, 100.0, 90.0, 1.0) - 10.0).abs() < 1e-9);
        // Corto 100 → 110: −10.
        assert!((gross_pnl(false, 100.0, 110.0, 1.0) + 10.0).abs() < 1e-9);
    }

    #[test]
    fn d701_sin_contexto_de_entrada_no_se_inventa_pnl() {
        assert_eq!(gross_pnl(true, 0.0, 110.0, 1.0), 0.0);
        assert_eq!(gross_pnl(true, 100.0, 0.0, 1.0), 0.0);
        assert_eq!(gross_pnl(true, 100.0, 110.0, 0.0), 0.0);
        assert_eq!(gross_pnl(false, f64::NAN, 110.0, 1.0), 0.0);
    }

    #[test]
    fn d701_es_antisimetrico_entre_direcciones() {
        for (e, x, q) in [(100.0, 103.5, 0.25), (58_000.0, 57_100.0, 0.003)] {
            let largo = gross_pnl(true, e, x, q);
            let corto = gross_pnl(false, e, x, q);
            assert!((largo + corto).abs() < 1e-9, "largo {largo} corto {corto}");
        }
    }


    #[test]
    fn d710_la_cola_llena_no_descarta_en_silencio() {
        // B3.x: la cola PENDING es global; los tests que la tocan se serializan.
        let _guard = TEST_QUEUE_LOCK.lock();
        let _ = drain_bracket_closes();
        let antes = cierres_descartados();
        for i in 0..1100u64 {
            record_bracket_close(BracketClose {
                ts_ms: i,
                symbol: "FULLUSDT".into(),
                was_long: true,
                qty: 1.0,
                entry_price: 100.0,
                exit_price: 101.0,
                stop_price: 101.0,
                pnl_gross: 1.0,
                fees: 0.1,
                trigger: "TP",
                slippage_bps: 0.0,
            });
        }
        let descartados = cierres_descartados() - antes;
        let drenados = drain_bracket_closes().len() as u64;
        assert_eq!(drenados + descartados, 1100, "ni se pierden ni se inventan cierres");
        assert!(descartados > 0, "con 1100 cierres y cola de 1024 tiene que haber descartes contados");
    }

    /// PARCHE r1, prueba (a) para fills: N líneas por journal_append llegan
    /// todas y en orden al diario tras el drenado del escritor de fondo.
    #[test]
    fn r1_fills_journal_append_llega_y_en_orden_tras_drenar() {
        let _guard = TEST_QUEUE_LOCK.lock();
        let n = 32usize;
        let lineas: Vec<String> = (0..n).map(|i| format!("{{\"r1\":{}}}\n", i)).collect();
        for l in &lineas {
            journal_append(l.clone());
        }
        assert!(drenar_diario_de_fills(), "el escritor confirma el drenado");
        let contenido = std::fs::read_to_string(FILLS_JOURNAL_PATH.as_str()).unwrap_or_default();
        let finales: Vec<&str> = contenido
            .lines()
            .rev()
            .take(n)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        assert_eq!(finales.len(), n, "llegan todas las líneas");
        for (i, l) in finales.iter().enumerate() {
            assert_eq!(*l, format!("{{\"r1\":{}}}", i), "orden FIFO del canal");
        }
    }

    /// PARCHE r1, prueba (b) para fills: el envío a un canal muerto no
    /// bloquea (vuelve en < 1 ms) y se detecta como error.
    #[test]
    fn r1_fills_envio_a_canal_muerto_no_bloquea() {
        let (tx, rx) = std::sync::mpsc::channel::<FillsMsg>();
        drop(rx);
        let t0 = std::time::Instant::now();
        let entregado = tx.send(FillsMsg::Linea("linea_muerta".into())).is_ok();
        let duracion = t0.elapsed();
        assert!(!entregado, "canal muerto: send devuelve error sin escribir");
        assert!(
            duracion < std::time::Duration::from_millis(1),
            "el send fallido vuelve en < 1 ms (tardó {duracion:?})"
        );
    }

    /// PARCHE r1, prueba (b') para fills: la línea sin escritor se cuenta y
    /// NO se escribe nada desde el hilo del llamador.
    #[test]
    fn r1_fills_linea_sin_escritor_cuenta_y_no_escribe() {
        let _guard = TEST_QUEUE_LOCK.lock();
        let ruta = std::path::Path::new(FILLS_JOURNAL_PATH.as_str());
        let len_antes = std::fs::metadata(ruta).map(|m| m.len()).unwrap_or(0);
        let antes = FILLS_SIN_ESCRITOR.load(std::sync::atomic::Ordering::Relaxed);
        contar_linea_sin_escritor();
        assert_eq!(
            FILLS_SIN_ESCRITOR.load(std::sync::atomic::Ordering::Relaxed),
            antes + 1,
            "el contador de líneas sin escritor sube"
        );
        let len_despues = std::fs::metadata(ruta).map(|m| m.len()).unwrap_or(0);
        assert_eq!(
            len_despues, len_antes,
            "nada se escribió en el hilo del llamador"
        );
    }

    /// PARCHE r1, prueba (c): si el escritor muere, se relanza UNA vez y el
    /// relanzado vive (responde al comprobante de drenado); un segundo
    /// intento ya no relanza.
    #[test]
    fn r1_fills_relanza_el_escritor_una_vez() {
        let _guard = TEST_QUEUE_LOCK.lock();
        let tx_nueva = relanzar_escritor_fills();
        assert!(tx_nueva.is_some(), "el primer relance sí relanza");
        let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();
        tx_nueva
            .as_ref()
            .expect("sender del relance")
            .send(FillsMsg::Volcar(ack_tx))
            .expect("el canal relanzado acepta el comprobante");
        assert!(
            ack_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .is_ok(),
            "el escritor relanzado vive y procesa el canal"
        );
        assert!(
            relanzar_escritor_fills().is_none(),
            "sólo se relanza una vez: el segundo intento cuenta y avisa"
        );
    }
}
