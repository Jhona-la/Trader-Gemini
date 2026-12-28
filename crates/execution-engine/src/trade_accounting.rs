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
//! Sin entrada propia o sin comisión valorable, el diario conserva el fill
//! con neto nulo. El auditor y Kelly exigen el mismo neto comprobado.

use std::sync::LazyLock;
use std::sync::Mutex;

/// El posterior de Kelly puede vetar entradas futuras. Sin activar, se conserva su base anterior.
pub static PRECIO_REAL_KELLY: LazyLock<bool> =
    LazyLock::new(|| std::env::var("TG_KELLY_PRECIO_REAL").as_deref() == Ok("1"));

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
#[derive(Debug, Clone, Default)]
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
    /// Identidad del exchange. Cero significa que falta esa parte.
    pub id_orden: u64,
    pub id_operacion: u64,
    /// Con esta ejecución la orden quedó llena: no vendrán más.
    pub orden_llena: bool,
    /// Total ejecutado que permite detectar trozos ausentes al repetir el diario.
    pub cantidad_acumulada: f64,
    /// Identidad de la LIMIT que puede permanecer en el libro entre ejecuciones.
    pub objetivo_paciente: Option<String>,
    /// Ranura y generación de la entrada, si se conocen.
    pub reserva: Option<(usize, u64)>,
    /// La comisión de salida conserva el signo y la moneda del evento.
    pub comision: Option<f64>,
    pub activo_comision: String,
    pub cambio: Option<crate::colateral_index::CambioComision>,
    pub comision_entrada_usdt: Option<f64>,
    /// "TP" | "SL" | "TRAIL" | "CORE" o diagnóstico de emergencia.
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
pub fn checked_gross_pnl(
    was_long: bool,
    entry_price: f64,
    exit_price: f64,
    qty: f64,
) -> Result<f64, AccountingError> {
    if !entry_price.is_finite() || entry_price <= 0.0 {
        return Err(AccountingError::InvalidEntryPrice);
    }
    if !exit_price.is_finite() || exit_price <= 0.0 {
        return Err(AccountingError::InvalidExitPrice);
    }
    if !qty.is_finite() || qty <= 0.0 {
        return Err(AccountingError::InvalidQuantity);
    }
    let result = if was_long {
        (exit_price - entry_price) * qty
    } else {
        (entry_price - exit_price) * qty
    };
    if !result.is_finite() {
        return Err(AccountingError::NonFiniteCalculation);
    }
    if result == 0.0 && entry_price != exit_price {
        return Err(AccountingError::Underflow);
    }
    Ok(result)
}

impl BracketClose {
    pub fn comision_salida_usdt(&self) -> Option<f64> {
        let importe = self.comision.filter(|c| c.is_finite())?;
        if self.activo_comision.eq_ignore_ascii_case("USDT") {
            return Some(importe);
        }
        let cambio = self.cambio.as_ref()?;
        let coste = importe * cambio.precio_usdt;
        (cambio.precio_usdt.is_finite()
            && cambio.precio_usdt > 0.0
            && !self.activo_comision.is_empty()
            && cambio.activo == self.activo_comision
            && cambio.activo_ms <= self.ts_ms
            && cambio.usdt_ms.is_none_or(|t| t <= self.ts_ms)
            && coste.is_finite()
            && (coste != 0.0 || importe == 0.0))
            .then_some(coste)
    }

    pub fn comisiones_usdt(&self) -> Option<f64> {
        let total = self.comision_entrada_usdt? + self.comision_salida_usdt()?;
        total.is_finite().then_some(total)
    }

    /// Una entrada desconocida o un coste sin valorar no acreditan un resultado.
    pub fn checked_numeric_net_pnl(&self) -> Result<f64, AccountingError> {
        self.validate_journal_fields()?;
        checked_gross_pnl(self.was_long, self.entry_price, self.exit_price, self.qty)?;
        let net = self.pnl_gross - self.comisiones_usdt().ok_or(AccountingError::InvalidFees)?;
        if net.is_finite() {
            Ok(net)
        } else {
            Err(AccountingError::NonFiniteCalculation)
        }
    }

    fn validate_journal_fields(&self) -> Result<(), AccountingError> {
        if self.symbol.trim().is_empty() {
            return Err(AccountingError::InvalidSymbol);
        }
        if !self.qty.is_finite() || self.qty <= 0.0 {
            return Err(AccountingError::InvalidQuantity);
        }
        // Zero entry retains diagnostic records from legacy unknown-context producers.
        if !self.entry_price.is_finite() || self.entry_price < 0.0 {
            return Err(AccountingError::InvalidEntryPrice);
        }
        if !self.exit_price.is_finite() || self.exit_price <= 0.0 {
            return Err(AccountingError::InvalidExitPrice);
        }
        if !self.stop_price.is_finite() || self.stop_price < 0.0 {
            return Err(AccountingError::InvalidStopPrice);
        }
        if !self.pnl_gross.is_finite() {
            return Err(AccountingError::InvalidGrossPnl);
        }
        if self.comision.is_some_and(|c| !c.is_finite())
            || self.comision_entrada_usdt.is_some_and(|c| !c.is_finite())
        {
            return Err(AccountingError::InvalidFees);
        }
        if !self.slippage_bps.is_finite() {
            return Err(AccountingError::InvalidSlippage);
        }
        if self
            .comisiones_usdt()
            .is_some_and(|c| !(self.pnl_gross - c).is_finite())
        {
            return Err(AccountingError::NonFiniteCalculation);
        }
        Ok(())
    }

    /// Pure serializer, preserving the legacy keys without fixed decimal truncation.
    /// Serialization is not durable persistence; zero entry is diagnostic-only.
    pub fn journal_line(&self) -> Result<String, AccountingError> {
        self.validate_journal_fields()?;
        let bruto = (self.entry_price > 0.0).then_some(self.pnl_gross);
        let value = serde_json::json!({
            "ts": self.ts_ms, "sym": self.symbol, "trig": self.trigger,
            "order_id": self.id_orden, "trade_id": self.id_operacion, "reserva": self.reserva,
            "orden_llena": self.orden_llena, "cantidad_acumulada": self.cantidad_acumulada,
            "long": self.was_long, "qty": self.qty, "entry": bruto.map(|_| self.entry_price),
            "exit": self.exit_price, "stop": self.stop_price,
            "comision": self.comision, "activo_comision": self.activo_comision,
            "cambio": self.cambio, "comision_entrada_usdt": self.comision_entrada_usdt,
            "pnl_gross": bruto, "fees": self.comisiones_usdt(),
            "net": self.checked_numeric_net_pnl().ok(), "slip_bps": self.slippage_bps
        });
        serde_json::to_string(&value)
            .map(|s| s + "\n")
            .map_err(|_| AccountingError::Serialization)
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
    matches!(
        order_type,
        "STOP_MARKET" | "TAKE_PROFIT_MARKET" | "TRAILING_STOP_MARKET"
    )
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
/// de emergencia (UUID simple) no se identifican por su nombre. El núcleo
/// asocia su recibo a cada intención antes de enviarla.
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
    // Los cierres locales de emergencia también llegan aquí sin pasar por el stream.
    if !crate::reparto::del_bot(&rec.symbol) {
        return;
    }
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

#[derive(Clone, Copy, Debug, serde::Deserialize, serde::Serialize)]
pub struct EntradaCierre {
    #[serde(rename = "px")]
    pub precio: f64,
    #[serde(rename = "qty", default)]
    pub cantidad: f64,
    pub comision_usdt: Option<f64>,
    pub reserva: Option<(usize, u64)>,
}

impl EntradaCierre {
    pub fn prorrata(self, cantidad: f64) -> Option<f64> {
        let total = self.comision_usdt?;
        let coste = total * (cantidad / self.cantidad);
        (cantidad > 0.0
            && cantidad <= self.cantidad
            && self.cantidad.is_finite()
            && coste.is_finite()
            && (total == 0.0 || coste != 0.0))
            .then_some(coste)
    }
}

#[derive(serde::Deserialize)]
struct FilaEntrada {
    sym: String,
    long: bool,
    ts: u64,
    entrada_ms: Option<u64>,
    oco: Option<String>,
    #[serde(flatten)]
    entrada: EntradaCierre,
    conjunto: Option<ParadaCompartida>,
}

fn buscar_entrada(
    filas: &[FilaEntrada],
    simbolo: &str,
    largo: bool,
    hasta: u64,
    oco: Option<&str>,
) -> Option<EntradaCierre> {
    let oco = if let Some(base) = oco.and_then(|s| s.strip_suffix("_SL")) {
        if let Some(c) = filas
            .iter()
            .filter(|f| f.sym == simbolo && f.long == largo)
            .filter_map(|f| f.conjunto.as_ref())
            .filter(|c| c.desde <= hasta && c.pares.iter().any(|id| id == base))
            .max_by_key(|c| c.desde)
        {
            return Some(c.total);
        }
        Some(base)
    } else {
        oco
    };
    let mut ultima = None;
    let mut marca = 0;
    for f in filas.iter().filter(|f| {
        f.sym == simbolo && f.long == largo && oco.is_none_or(|id| f.oco.as_deref() == Some(id))
    }) {
        let ms = f.entrada_ms.unwrap_or(f.ts);
        if ms == 0 || ms > hasta || ms < marca {
            continue;
        }
        // Dos reservas distintas con la misma marca no determinan una entrada.
        ultima = if ms == marca { None } else { Some(f.entrada) };
        marca = ms;
    }
    ultima.filter(|e| {
        e.precio.is_finite() && e.precio > 0.0 && (oco.is_none() || e.reserva.is_some())
    })
}

fn elegir_entrada(
    posiciones: Option<&quantum_arena::PositionManager>,
    largo: bool,
    hasta: u64,
    reserva: Option<(usize, u64)>,
    diario: impl FnOnce() -> Option<EntradaCierre>,
) -> Option<EntradaCierre> {
    if hasta == 0 {
        return None;
    }
    let mut entrada = None;
    if let Some(posiciones) = posiciones {
        for (ranura, p) in posiciones.slots().into_iter().enumerate() {
            let Some(s) = p.snapshot() else { continue };
            let marca = p
                .marca_fill_entrada_ms
                .load(std::sync::atomic::Ordering::Acquire);
            if reserva.is_some_and(|r| r != (ranura, s.generation))
                || s.is_long != largo
                || s.entry_time_ms == 0
                || s.entry_time_ms.max(marca) > hasta
                || p.generation.load(std::sync::atomic::Ordering::Acquire) != s.generation
            {
                continue;
            }
            if entrada.is_some() {
                return None;
            }
            entrada = Some(EntradaCierre {
                precio: s.precio_contable,
                cantidad: s.quantity,
                comision_usdt: Some(s.entry_fee),
                reserva: Some((ranura, s.generation)),
            });
        }
    }
    entrada
        .or_else(diario)
        .filter(|e| e.precio.is_finite() && e.precio > 0.0)
}

/// La única posición abierta de ese lado, tal como la lleva el núcleo y con su compra ya hecha en Binance. Si no
/// está, hay dos o todavía espera, nada: el diario podría traer una que ya se cerró, y Kelly aprendería el
/// resultado de otra.
pub fn entrada_abierta(
    posiciones: &quantum_arena::PositionManager,
    largo: bool,
) -> Option<EntradaCierre> {
    elegir_entrada(Some(posiciones), largo, u64::MAX, None, || None).filter(|e| {
        e.reserva.is_some_and(|(ranura, _)| {
            (posiciones.get_slot(ranura).exchange_confirmed)
                .load(std::sync::atomic::Ordering::Acquire)
        })
    })
}

pub fn entrada_de_cierre(
    posiciones: Option<&quantum_arena::PositionManager>,
    simbolo: &str,
    largo: bool,
    hasta: u64,
    id: &str,
) -> Option<EntradaCierre> {
    let oco = id
        .rsplit_once('_')
        .map(|(base, _)| base)
        .filter(|s| s.starts_with("CONT_oco_"));
    if let Some(oco) = oco {
        let clave = if id.ends_with("_SL") { id } else { oco };
        let e = entrada_diario(simbolo, largo, hasta, Some(clave))?;
        if e.reserva.is_none() {
            return Some(e);
        }
        return elegir_entrada(posiciones, largo, hasta, e.reserva, || Some(e));
    }
    elegir_entrada(posiciones, largo, hasta, None, || {
        entrada_diario(simbolo, largo, hasta, None)
    })
}

/// MOD1/4-012 (INFORME-14): caché del diario de contexto con firma
/// (mtime, len). Antes, cada disparo de TP/SL re-leía y re-parseaba el
/// position_journal.jsonl COMPLETO dentro del hilo del WebSocket — a 10k
/// entradas eran 10k parses serde bloqueando el procesamiento de fills.
/// Ahora: un `metadata` barato por llamada; sólo si la firma cambió (append
/// nuevo o compactación del host) se re-lee y re-parsea.
struct JournalCache {
    loaded: bool,
    sig: Option<(std::time::SystemTime, u64)>,
    entries: Vec<FilaEntrada>,
}

static JOURNAL_CACHE: LazyLock<Mutex<JournalCache>> = LazyLock::new(|| {
    Mutex::new(JournalCache {
        loaded: false,
        sig: None,
        entries: Vec::new(),
    })
});
// Una generación por ranura, incluidos los intentos del mismo par. No se espera al disco para proteger.
static ALTAS: Mutex<Vec<FilaEntrada>> = Mutex::new(Vec::new());

#[derive(Clone, serde::Deserialize, serde::Serialize)]
pub struct ParadaCompartida {
    pares: Vec<String>,
    desde: u64,
    total: EntradaCierre,
}

pub fn parada_compartida(simbolo: &str, largo: bool, id: &str) -> Option<ParadaCompartida> {
    ALTAS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|f| f.sym == simbolo && f.long == largo && f.oco.as_deref() == Some(id))?
        .conjunto
        .clone()
}

pub fn anticipar_par(
    posiciones: &quantum_arena::PositionManager,
    simbolo: &str,
    largo: bool,
    reserva: (usize, u64),
    id: &str,
    cierre_total: bool,
) {
    use std::sync::atomic::Ordering::Acquire;
    let p = posiciones.get_slot(reserva.0);
    let marca = p.marca_fill_entrada_ms.load(Acquire);
    let Some(s) = p
        .snapshot()
        .filter(|s| s.generation == reserva.1 && s.is_long == largo)
    else {
        return;
    };
    let mut altas = ALTAS.lock().unwrap_or_else(|e| e.into_inner());
    altas.retain(|f| {
        f.sym != simbolo
            || f.entrada
                .reserva
                .is_some_and(|r| r.0 != reserva.0 || (r == reserva && f.oco.as_deref() != Some(id)))
    });
    altas.push(FilaEntrada {
        sym: simbolo.into(),
        long: largo,
        ts: s.entry_time_ms.max(marca),
        entrada_ms: None,
        oco: Some(id.into()),
        entrada: EntradaCierre {
            precio: s.precio_contable,
            cantidad: s.quantity,
            comision_usdt: Some(s.entry_fee),
            reserva: Some(reserva),
        },
        conjunto: None,
    });
    if !cierre_total {
        return;
    }
    let Some((reservas, ms, total)) = confirmadas(posiciones, largo, u64::MAX) else {
        return;
    };
    if reservas.len() > 1 && reservas.contains(&reserva) {
        let pares = altas
            .iter()
            .filter(|f| {
                f.sym == simbolo
                    && f.long == largo
                    && f.entrada.reserva.is_some_and(|r| reservas.contains(&r))
            })
            .filter_map(|f| f.oco.clone())
            .collect();
        if let Some(f) = altas.last_mut() {
            f.conjunto = Some(ParadaCompartida {
                pares,
                desde: ms,
                total,
            });
        }
    }
}

/// Qué ranuras son, cuándo se llenó la última y lo que suman.
type Confirmadas = (Vec<(usize, u64)>, u64, EntradaCierre);

fn confirmadas(
    posiciones: &quantum_arena::PositionManager,
    largo: bool,
    hasta: u64,
) -> Option<Confirmadas> {
    use std::sync::atomic::Ordering::Acquire;

    let mut reservas = Vec::new();
    let (mut coste, mut cantidad, mut comision, mut ms) = (0.0, 0.0, 0.0, 0u64);
    for (i, p) in posiciones.slots().into_iter().enumerate() {
        let Some(s) = p.snapshot() else { continue };
        if s.is_long != largo || !p.exchange_confirmed.load(Acquire) {
            continue;
        }
        let entrada = s.entry_time_ms.max(p.marca_fill_entrada_ms.load(Acquire));
        if entrada > hasta {
            continue;
        }
        ms = ms.max(entrada);
        if p.generation.load(Acquire) != s.generation
            || s.quantity <= 0.0
            || s.precio_contable <= 0.0
        {
            return None;
        }
        reservas.push((i, s.generation));
        cantidad += s.quantity;
        coste += s.precio_contable * s.quantity;
        comision += s.entry_fee;
    }
    if ms == 0 || !cantidad.is_finite() || !coste.is_finite() || !comision.is_finite() {
        return None;
    }
    let total = EntradaCierre {
        precio: coste / cantidad,
        cantidad,
        comision_usdt: Some(comision),
        reserva: None,
    };
    Some((reservas, ms, total))
}

/// Lo que llevaba esa ranura cuando se puso su parada. Cero si no se apuntó.
fn al_ponerla(simbolo: &str, reserva: (usize, u64)) -> f64 {
    let altas = ALTAS.lock().unwrap_or_else(|e| e.into_inner());
    (altas.iter())
        .filter(|f| f.sym == simbolo && f.entrada.reserva == Some(reserva))
        .map(|f| f.entrada.cantidad)
        .fold(0.0, f64::max)
}

fn misma_cantidad(entrada: EntradaCierre, cantidad: f64) -> bool {
    cantidad > 0.0 && (entrada.cantidad - cantidad).abs() <= cantidad * 1e-12
}

pub fn entrada_de_parada(
    posiciones: Option<&quantum_arena::PositionManager>,
    simbolo: &str,
    largo: bool,
    hasta: u64,
    id: &str,
    cantidad: f64,
) -> Option<EntradaCierre> {
    if let Some((reservas, _, mut total)) = posiciones.and_then(|p| confirmadas(p, largo, hasta)) {
        // Una salida distinta pudo retirar una ranura sin cambiar el nombre del SL.
        if let [reserva] = reservas.as_slice() {
            total.reserva = Some(*reserva);
            // La conciliación pudo descontar ya lo que esta parada vendió antes: cabe lo que había al ponerla.
            let cabe = al_ponerla(simbolo, *reserva).max(total.cantidad);
            return (cantidad <= cabe).then_some(total);
        }
        return misma_cantidad(total, cantidad).then_some(total);
    }
    leer_entrada(true, |filas| {
        parada_guardada(filas, simbolo, largo, hasta, id, cantidad)
    })
}

fn parada_guardada(
    filas: &[FilaEntrada],
    simbolo: &str,
    largo: bool,
    hasta: u64,
    id: &str,
    cantidad: f64,
) -> Option<EntradaCierre> {
    let ultima = filas
        .iter()
        .filter(|f| f.sym == simbolo && f.long == largo && f.entrada_ms.unwrap_or(f.ts) <= hasta)
        .max_by_key(|f| f.entrada_ms.unwrap_or(f.ts))?;
    if let Some(c) = &ultima.conjunto {
        if c.desde <= hasta && misma_cantidad(c.total, cantidad) {
            return Some(c.total);
        }
        if id.starts_with("wdSL_") {
            return None;
        }
    }
    buscar_entrada(filas, simbolo, largo, hasta, id.strip_suffix("_SL"))
        .filter(|e| cantidad <= e.cantidad)
}

fn entrada_diario(
    symbol: &str,
    was_long: bool,
    hasta: u64,
    oco: Option<&str>,
) -> Option<EntradaCierre> {
    leer_entrada(oco.is_some(), |filas| {
        buscar_entrada(filas, symbol, was_long, hasta, oco)
    })
}

fn leer_entrada(
    usar_altas: bool,
    buscar: impl Fn(&[FilaEntrada]) -> Option<EntradaCierre>,
) -> Option<EntradaCierre> {
    if usar_altas {
        let altas = ALTAS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = buscar(&altas) {
            return Some(e);
        }
    }
    let sig = std::fs::metadata(POSITION_JOURNAL_PATH.as_str())
        .ok()
        .and_then(|m| m.modified().ok().map(|t| (t, m.len())));
    let mut cache = JOURNAL_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if !cache.loaded || cache.sig != sig {
        let content = std::fs::read_to_string(POSITION_JOURNAL_PATH.as_str()).ok()?;
        cache.entries = content
            .lines()
            .filter_map(|s| serde_json::from_str(s).ok())
            .collect();
        cache.sig = sig;
        cache.loaded = true;
    }
    buscar(&cache.entries)
}

#[derive(Default)]
pub struct ContextoEntrada<'a> {
    pub id_cliente: &'a str,
    pub paredes: Option<crate::paredes::Lectura>,
    pub comision_usdt: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn record_entry_fill(
    ts_ms: u64,
    symbol: &str,
    long: bool,
    qty: f64,
    price: f64,
    is_maker: bool,
    commission: f64,
    contexto: ContextoEntrada<'_>,
) {
    match entry_fill_journal_line(
        ts_ms, symbol, long, qty, price, is_maker, commission, contexto,
    ) {
        Ok(line) => journal_append(line),
        Err(reason) => {
            INVALID_RECORDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!("[ACCOUNTING] rejected invalid entry record: {:?}", reason);
        }
    }
}

/// Pure entry serializer; signed commission must already have a currency contract.
#[allow(clippy::too_many_arguments)]
pub fn entry_fill_journal_line(
    ts_ms: u64,
    symbol: &str,
    long: bool,
    qty: f64,
    price: f64,
    is_maker: bool,
    commission: f64,
    contexto: ContextoEntrada<'_>,
) -> Result<String, AccountingError> {
    if symbol.trim().is_empty() {
        return Err(AccountingError::InvalidSymbol);
    }
    if !qty.is_finite() || qty <= 0.0 {
        return Err(AccountingError::InvalidQuantity);
    }
    if !price.is_finite() || price <= 0.0 {
        return Err(AccountingError::InvalidEntryPrice);
    }
    if !commission.is_finite() {
        return Err(AccountingError::InvalidFees);
    }
    // Positivo si compramos por encima del medio o vendimos por debajo.
    let paredes = contexto.paredes;
    let coste = |cargo: f64| {
        let medio = paredes?.medio;
        let base = medio * qty;
        let diferencia = checked_gross_pnl(long, medio, price, qty).ok()?;
        let pb = (diferencia + cargo) / base * 1e4;
        (base.is_finite() && pb.is_finite()).then_some(pb)
    };
    let value = serde_json::json!({"kind":"ENTRY", "ts":ts_ms, "sym":symbol,
        "long":long, "qty":qty, "px":price, "maker":is_maker, "fee":commission,
        "client_order_id":contexto.id_cliente, "libro_ms":paredes.map(|l| l.instante_ms),
        "medio":paredes.map(|l| l.medio), "spread_pb":paredes.map(|l| l.spread_pb),
        "paredes_compra":paredes.and_then(|l| l.nota(true)),
        "paredes_venta":paredes.and_then(|l| l.nota(false)),
        "nota_paredes":paredes.and_then(|l| l.nota(long)), "coste_pb":coste(0.0),
        "coste_neto_pb":if contexto.comision_usdt { coste(commission) } else { None }
    });
    serde_json::to_string(&value)
        .map(|s| s + "\n")
        .map_err(|_| AccountingError::Serialization)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diario(texto: &str, hasta: u64) -> Option<EntradaCierre> {
        let filas = texto
            .lines()
            .filter_map(|s| serde_json::from_str(s).ok())
            .collect::<Vec<_>>();
        buscar_entrada(&filas, "XUSDT", false, hasta, None)
    }

    #[test]
    fn cuentas_corto_liberado_no_hereda_el_largo() {
        let posiciones = quantum_arena::PositionManager::default();
        posiciones
            .slot_0
            .open(true, 110.0, 1.0, 10.0, 5, 120.0, 90.0);
        posiciones
            .slot_1
            .open(false, 100.0, 1.0, 10.0, 6, 90.0, 110.0);
        let fila = r#"{"sym":"XUSDT","long":false,"ts":6,"px":100,"qty":1,"comision_usdt":0}"#;
        let abierta = elegir_entrada(Some(&posiciones), false, 10, None, || None).unwrap();
        assert_eq!(checked_gross_pnl(false, abierta.precio, 99.0, 1.0), Ok(1.0));
        let _ = posiciones.slot_1.close_with_fee();
        assert!(posiciones.slot_0.is_open() && !posiciones.slot_1.is_open());
        let e = elegir_entrada(Some(&posiciones), false, 10, None, || diario(fila, 10)).unwrap();
        assert_eq!(checked_gross_pnl(false, e.precio, 99.0, 1.0), Ok(1.0)); // Antes +11.
    }

    #[test]
    fn cuentas_reapertura_posterior_y_diario_atrasado() {
        let posiciones = quantum_arena::PositionManager::default();
        posiciones
            .slot_0
            .open(false, 150.0, 1.0, 10.0, 11, 130.0, 160.0);
        let filas = r#"{"sym":"XUSDT","long":false,"ts":11,"px":150,"qty":1}
{"sym":"XUSDT","long":false,"ts":5,"px":100,"qty":1}
{"sym":"XUSDT","long":true,"ts":8,"px":110,"qty":1}
{"sym":"OTRO","long":false,"ts":9,"px":200,"qty":1}
{"sym":"XUSDT","ts":10,"px":300,"qty":1}"#;
        let e = elegir_entrada(Some(&posiciones), false, 10, None, || diario(filas, 10)).unwrap();
        assert_eq!(e.precio, 100.0);
        assert_eq!(e.prorrata(1.0), None); // El diario antiguo no prueba la comisión.
        assert!(diario(filas, 4).is_none());
    }

    /// Una salida de emergencia enseña con la posición que hay abierta o no enseña.
    #[test]
    fn cuentas_la_emergencia_no_toma_una_que_ya_se_cerro() {
        let p = quantum_arena::PositionManager::default();
        p.slot_0
            .open(true, 60_000.0, 0.002, 10.0, 5, 61_000.0, 59_000.0);
        let _ = p.slot_0.close_with_fee();
        assert!(entrada_abierta(&p, true).is_none());
        // Abierta un segundo por delante del reloj del PC: es la que hay.
        p.slot_1.open(
            true,
            59_000.0,
            0.002,
            10.0,
            u64::MAX - 1,
            60_000.0,
            58_000.0,
        );
        // Mientras su compra espera, lo que hay en Binance es de otra.
        assert!(entrada_abierta(&p, true).is_none());
        (p.slot_1.exchange_confirmed).store(true, std::sync::atomic::Ordering::Release);
        assert_eq!(entrada_abierta(&p, true).unwrap().precio, 59_000.0);
        assert!(entrada_abierta(&p, false).is_none());
        p.slot_2
            .open(true, 58_000.0, 0.002, 10.0, 7, 60_000.0, 57_000.0);
        assert!(entrada_abierta(&p, true).is_none());
    }

    #[test]
    fn cuentas_sin_pierna_o_con_dos_candidatas_no_adivina() {
        let p = quantum_arena::PositionManager::default();
        p.slot_0.open(true, 110.0, 1.0, 10.0, 5, 120.0, 90.0);
        assert!(elegir_entrada(Some(&p), false, 10, None, || None).is_none());
        p.slot_1.open(true, 120.0, 1.0, 10.0, 6, 130.0, 90.0);
        assert!(elegir_entrada(Some(&p), true, 10, None, || None).is_none());
    }

    #[test]
    fn parada_total_suma_las_compras_aunque_ya_llegara_la_cuenta_plana() {
        let p = quantum_arena::PositionManager::default();
        for (i, precio) in [100.0, 110.0].into_iter().enumerate() {
            let s = p.get_slot(i);
            s.open(true, precio, 1.0, 10.0, 5 + i as u64, 120.0, 90.0);
            s.exchange_confirmed
                .store(true, std::sync::atomic::Ordering::Release);
            s.entry_fee
                .store(0.25, std::sync::atomic::Ordering::Relaxed);
            anticipar_par(
                &p,
                "DOSUSDT",
                true,
                (i, s.snapshot().unwrap().generation),
                &format!("CONT_oco_{i}"),
                true,
            );
        }
        // Sólo B se dio de alta tras reiniciar.
        let b = (1, p.slot_1.snapshot().unwrap().generation);
        anticipar_par(&p, "REINICIO", true, b, "CONT_oco_b", true);
        for id in ["CONT_oco_viejo_SL", "wdSL_1"] {
            let leer = |q| entrada_de_parada(Some(&p), "REINICIO", true, 7, id, q);
            assert!(leer(1.5).is_none());
            assert_eq!(leer(2.0).unwrap().precio, 105.0);
        }
        let _ = p.slot_1.close_with_fee();
        for id in ["CONT_oco_0_SL", "wdSL_1"] {
            let leer = |q| entrada_de_parada(Some(&p), "DOSUSDT", true, 7, id, q);
            let e = leer(1.0).unwrap();
            assert_eq!((e.precio, e.comision_usdt), (100.0, Some(0.25)));
            // La parada vendió 0,6 y la conciliación los descontó: el último trozo trae el acumulado
            let queda = |q| {
                p.slot_0
                    .quantity
                    .store(q, std::sync::atomic::Ordering::Relaxed)
            };
            queda(0.4);
            assert_eq!(leer(1.0).unwrap().cantidad, 0.4);
            assert!(leer(1.5).is_none());
            queda(1.0);
        }
        let _ = p.slot_0.close_with_fee();
        let leer = |t| entrada_de_cierre(Some(&p), "DOSUSDT", true, t, "CONT_oco_0_SL").unwrap();
        assert_eq!(leer(5).cantidad, 1.0);
        let e = leer(7);
        assert_eq!((e.precio, e.cantidad, e.reserva), (105.0, 2.0, None));
        assert_eq!(e.prorrata(0.5), Some(0.125));
        assert_eq!(e.prorrata(2.0), Some(0.5));
        let conjunto = parada_compartida("DOSUSDT", true, "CONT_oco_1").unwrap();
        let fila = serde_json::from_value(serde_json::json!({
            "sym":"DOSUSDT","long":true,"ts":6,"px":110,"qty":1,"oco":"CONT_oco_1","conjunto":conjunto
        })).unwrap();
        let filas = [fila];
        let e = parada_guardada(&filas, "DOSUSDT", true, 7, "CONT_oco_viejo_SL", 2.0).unwrap();
        assert_eq!(gross_pnl(true, e.precio, 98.0, e.cantidad), -14.0);
        let de_disco = buscar_entrada(&filas, "DOSUSDT", true, 7, Some("CONT_oco_0_SL")).unwrap();
        assert_eq!((de_disco.precio, de_disco.cantidad), (105.0, 2.0));
    }

    /// El caso que debe fallar: con las tres ranuras del mismo lado, la parada que las cierra se queda sin precio de entrada.
    #[test]
    fn una_parada_total_cubre_las_tres_ranuras() {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let p = quantum_arena::PositionManager::default();
        for (i, precio) in [100.0, 110.0, 120.0].into_iter().enumerate() {
            let s = p.get_slot(i);
            s.open(true, precio, 1.0, 10.0, 5 + i as u64, 130.0, 90.0);
            s.exchange_confirmed.store(true, Release);
            s.entry_fee.store(0.25, Relaxed);
        }
        let leer = |q| entrada_de_parada(Some(&p), "TRESUSDT", true, 9, "wdSL_1", q);
        let e = leer(3.0).unwrap();
        assert_eq!(
            (e.precio, e.comision_usdt, e.reserva),
            (110.0, Some(0.75), None)
        );
        assert!(leer(2.0).is_none());
    }

    #[test]
    fn par_ejecutado_antes_del_acuse_y_del_escritor() {
        let p = quantum_arena::PositionManager::default();
        let s = &p.slot_0;
        s.open(true, 100.0, 1.0, 10.0, 5, 105.0, 98.0);
        let generacion = s.snapshot().unwrap().generation;
        anticipar_par(
            &p,
            "RAPIDAUSDT",
            true,
            (0, generacion),
            "CONT_oco_91",
            false,
        );
        let _ = s.close_with_fee();
        let e = entrada_de_cierre(Some(&p), "RAPIDAUSDT", true, 6, "CONT_oco_91_SL").unwrap();
        assert_eq!(
            (e.precio, e.cantidad, e.reserva),
            (100.0, 1.0, Some((0, generacion)))
        );
        assert_eq!(e.prorrata(1.0), Some(0.0));
    }

    #[test]
    fn cuentas_el_diario_exige_la_pareja_de_la_reserva() {
        let filas = [("CONT_oco_1", 100, 1), ("CONT_oco_2", 150, 3)].map(|(id, px, g)| {
            serde_json::from_value(serde_json::json!({
                "sym":"XUSDT","long":false,"ts":g,"px":px,"qty":1,"oco":id,"reserva":[0,g]
            }))
            .unwrap()
        });
        let leer = |id: &str| buscar_entrada(&filas, "XUSDT", false, 5, Some(id));
        let corta = leer("CONT_oco_1").unwrap();
        assert_eq!((corta.precio, corta.reserva), (100.0, Some((0, 1))));
        let p = quantum_arena::PositionManager::default();
        p.slot_0.open(false, 100.0, 1.0, 10.0, 1, 90.0, 110.0);
        let _ = p.slot_0.close_with_fee();
        p.slot_0.open(false, 150.0, 1.0, 10.0, 3, 130.0, 160.0);
        let original = elegir_entrada(Some(&p), false, 5, corta.reserva, || Some(corta)).unwrap();
        assert_eq!(original.precio, 100.0);
        assert!(leer("CONT_oco_3").is_none());
    }

    #[test]
    fn cuentas_dos_parciales_prorratean_una_vez() {
        let e = diario(
            r#"{"sym":"XUSDT","long":false,"ts":2,"px":100,"qty":4,"comision_usdt":0.8}"#,
            3,
        )
        .unwrap();
        assert!((e.prorrata(1.0).unwrap() + e.prorrata(3.0).unwrap() - 0.8).abs() < 1e-12);
        assert_eq!(e.prorrata(5.0), None);
    }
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
        assert_eq!(
            bracket_close_kind_by_client_id("CONT_oco_1_1_TPR"),
            Some("TP")
        );
        // Canónico por tipo sigue mandando cuando está disponible.
        assert!(is_closing_bracket_order("TAKE_PROFIT_MARKET"));
        assert!(bracket_close_kind_by_client_id("otro_id").is_none());
    }

    #[test]
    fn reparto_cierre_local_ajeno_no_llega_a_kelly() {
        let _guard = TEST_QUEUE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::reparto::con_lista_prueba(&["BTCUSDT"], || {
            let antes = PENDING_QUEUE.len();
            record_bracket_close(BracketClose {
                ts_ms: 1,
                symbol: "ETHUSDT".into(),
                was_long: true,
                qty: 1.0,
                entry_price: 100.0,
                exit_price: 98.0,
                pnl_gross: -2.0,
                trigger: "EMERGENCIA",
                ..Default::default()
            });
            assert_eq!(PENDING_QUEUE.len(), antes);
        });
    }

    #[test]
    fn diario_acredita_el_final_y_la_cantidad_de_la_orden() {
        let cierre = BracketClose {
            symbol: "TESTUSDT".into(),
            qty: 0.6,
            exit_price: 101.0,
            orden_llena: true,
            cantidad_acumulada: 1.0,
            ..Default::default()
        };
        let fila: serde_json::Value =
            serde_json::from_str(&cierre.journal_line().unwrap()).unwrap();
        assert_eq!(fila["orden_llena"], true);
        assert_eq!(fila["cantidad_acumulada"], 1.0);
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
            comision: Some(0.1),
            activo_comision: "USDT".into(),
            comision_entrada_usdt: Some(0.0),
            trigger: "TP",
            slippage_bps: 0.0,
            ..Default::default()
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
                comision: Some(0.1),
                activo_comision: "USDT".into(),
                comision_entrada_usdt: Some(0.0),
                trigger: "TP",
                slippage_bps: 0.0,
                ..Default::default()
            });
        }
        let descartados = cierres_descartados() - antes;
        let drenados = drain_bracket_closes().len() as u64;
        assert_eq!(
            drenados + descartados,
            1100,
            "ni se pierden ni se inventan cierres"
        );
        assert!(
            descartados > 0,
            "con 1100 cierres y cola de 1024 tiene que haber descartes contados"
        );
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
