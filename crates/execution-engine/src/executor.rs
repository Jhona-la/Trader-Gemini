use crate::binance_api::{
    sign_payload_to_buffer, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET, SIDE_BUY, SIDE_SELL,
    TIME_IN_FORCE_IOC,
};
use crate::binance_gateway::{contadores_de as contadores, LimitesExchange};
use crate::execution_evidence::{
    classify_close_ack, classify_close_ack_for_intent, CloseEvidenceError, CloseSettlement,
};
use crate::order_types::{FillReport, OrderAck};
use crate::ExecutionPayload;
use arc_swap::{ArcSwap, ArcSwapOption};
use risk_engine::ValidatedOrder;
use signal_engine::SignalType;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::client::{BinanceClient, ZeroAllocBuffer};
use crate::entry_dispatch::{self, Confirmacion};

/// Inverso de un paso de precio o cantidad, ajustado al entero más cercano
/// cuando el paso es una potencia de diez fraccionaria (0,1 … 1e-12).
///
/// D-629 (DÉCIMA OLA): `1/paso` no es exacto para pasos como 1e-5 (da
/// 99999,99999999999). Como `ZeroAllocBuffer::push_f64` imprime la
/// representación mínima de `ryu`, el residuo de `k / inverso` llegaba
/// literalmente al query de la orden y Binance la rechazaba por precisión.
#[inline(always)]
fn exact_inverse(step: f64) -> f64 {
    let inv = 1.0 / step;
    let r = inv.round();
    if r >= 1.0 && (inv - r).abs() <= 1e-6 * r {
        r
    } else {
        inv
    }
}

/// Tolerancia RELATIVA para considerar que un valor escalado ya es múltiplo
/// exacto del paso.
///
/// D-629 (DÉCIMA OLA): el épsilon anterior era ABSOLUTO (1e-9) y se sumaba al
/// valor escalado. Su efecto relativo dependía de la magnitud: con 1.500.000
/// unidades quedaba por debajo de la resolución de f64 y dejaba de corregir
/// nada, de modo que un 2999,9999999 se truncaba a 2999 en algunos símbolos.
const STEP_SNAP_REL_TOL: f64 = 1e-9;

#[inline(always)]
fn snap_floor(scaled: f64) -> f64 {
    let r = scaled.round();
    if (scaled - r).abs() <= STEP_SNAP_REL_TOL * r.abs().max(1.0) {
        r
    } else {
        scaled.floor()
    }
}

#[inline(always)]
fn snap_ceil(scaled: f64) -> f64 {
    let r = scaled.round();
    if (scaled - r).abs() <= STEP_SNAP_REL_TOL * r.abs().max(1.0) {
        r
    } else {
        scaled.ceil()
    }
}

/// D-628 (DÉCIMA OLA): precio límite pasivo que se UNE al mejor nivel del
/// propio lado a partir del precio medio.
///
/// El cálculo anterior desplazaba un tick COMPLETO desde el medio. Con spread
/// de un tick —el régimen dominante en los pares líquidos— eso colocaba la
/// orden un nivel por DETRÁS del mejor bid (compra) o del mejor ask (venta):
/// peor prioridad de cola, menos ejecución y selección adversa en las que sí
/// se llenaban. Desplazar MEDIO tick y redondear hacia el propio lado da:
///
/// ```text
/// spread 1 tick: compra = bid,        venta = ask
/// spread 2 ticks: compra = bid,       venta = ask
/// spread 3 ticks: compra = bid + 1t,  venta = ask − 1t   (dentro del spread)
/// ```
///
/// Sin bid/ask contemporáneos no se puede certificar pasividad localmente.
/// GTX deja al exchange rechazar una orden que tomaría liquidez; ese rechazo
/// no debe eludirse convirtiendo automáticamente la orden a taker.
#[inline(always)]
pub(crate) fn passive_join_price(mid: f64, tick: f64, is_sell: bool) -> f64 {
    if !mid.is_finite() || mid <= 0.0 || !tick.is_finite() || tick <= 0.0 {
        return 0.0;
    }
    let half = 0.5 * tick;
    let target = if is_sell {
        mid + half
    } else {
        (mid - half).max(tick)
    };
    let inv = exact_inverse(tick);
    let scaled = target * inv;
    if is_sell {
        snap_ceil(scaled) / inv
    } else {
        snap_floor(scaled) / inv
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SymbolFilter {
    pub step_size: f64,
    pub tick_size: f64,
    pub min_qty: f64,
    pub min_notional: f64,
    /// Instante de lectura de MIN_NOTIONAL. None si se usó el registro o la reserva local.
    pub minimo_publicado_en: Option<std::time::Instant>,
}

/// F1-105: lo que dura la caché negativa de un símbolo. N33 (CL-197): también
/// la espera tras una descarga de exchangeInfo fallida fuera del freno.
const TTL_CACHE_NEGATIVA: std::time::Duration = std::time::Duration::from_secs(60);

#[inline(always)]
pub fn current_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[inline(always)]
pub fn current_synced_timestamp_ms(arena: Option<&quantum_arena::GlobalArena>) -> u64 {
    let base = current_timestamp_ms() as i64;
    if let Some(a) = arena {
        (base + a.server_time_offset_ms.load(Ordering::Relaxed)) as u64
    } else {
        base as u64
    }
}

impl Default for SymbolFilter {
    fn default() -> Self {
        Self {
            step_size: 0.001,
            tick_size: 0.1,
            min_qty: 0.0,
            min_notional: 5.0,
            minimo_publicado_en: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ActivePosition {
    pub symbol: String,
    pub qty: f64,
    pub entry_price: f64,
    pub is_long: bool,
    /// D-726 (DÉCIMA OLA · auditoría integral): apalancamiento REAL de la
    /// posición, tal y como lo devuelve `/fapi/v2/positionRisk`. Se descartaba
    /// al parsear y el restaurador lo sustituía por el literal 10, de modo que
    /// el margen reconstruido de una posición a 20x era el doble del real.
    /// 0 = el exchange no lo informó.
    pub leverage: f64,
    /// #595 — última modificación reportada por el exchange (`updateTime`):
    /// cota inferior de la edad de la posición. 0 = no informado. La
    /// adopción (FASE 5) la usa como reloj de entrada en vez del arranque
    /// del proceso.
    pub update_time: u64,
}

#[allow(async_fn_in_trait)]
pub trait ExecutionProvider: Send + Sync {
    async fn execute_order(
        &self,
        order: &ValidatedOrder,
        symbol: &str,
        current_price: f64,
        step_size: f64,
    ) -> Result<(), String>;

    async fn execute_raw_qty(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        step_size: f64,
    ) -> Result<(), String> {
        self.execute_raw_qty_with_client_id(symbol, is_long, quantity, step_size, "")
            .await
    }

    async fn execute_raw_qty_with_client_id(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        step_size: f64,
        client_order_id: &str,
    ) -> Result<(), String> {
        let _ = client_order_id;
        self.execute_raw_qty(symbol, is_long, quantity, step_size)
            .await
    }

    async fn execute_limit_order(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        price: f64,
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String>;

    async fn execute_maker_chase(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        price: f64,
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String>;

    /// FASE 8: Immediate-Or-Cancel. Liquidity snipe without exposing to the book.
    /// CL-39: `Ok(())` sólo si la orden ejecutó algo (total o parcial).
    /// Terminal sin ejecución ⇒ `Err("IOC_UNFILLED…")` (no ambiguo); sin
    /// evidencia terminal ⇒ `Err("AMBIGUOUS…")`.
    async fn execute_ioc_order(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        price: f64,
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String>;

    /// FASE 22: Advanced API Exploitation - Iceberg Limit Orders
    /// Oculta volumen real dividiéndolo en icebergQty para evitar ser "cazado" por HFTs institucionales.
    async fn execute_iceberg_limit(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        iceberg_qty: f64,
        price: f64,
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String>;

    /// FASE 13: Reduce-Only Market. Perfectly safe position closing.
    async fn execute_reduce_only_market(
        &self,
        symbol: &str,
        is_long_close: bool, // true if closing a long (so side=SELL)
        quantity: f64,
        step_size: f64,
    ) -> Result<(), String>;

    /// FASE 8: Native Exchange Trailing Stop Market
    async fn execute_exchange_trailing_stop(
        &self,
        symbol: &str,
        is_long: bool, // is_long=true means Buy to close a Short
        quantity: f64,
        activation_price: f64,
        callback_rate: f64, // 0.1 to 5.0 (%)
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String>;

    /// FASE 12: Parallel OCO Tensor Execution
    /// En Binance Futuros, OCO no existe nativamente con un solo endpoint como en Spot.
    /// Se simula enviando simultáneamente un STOP_MARKET y un LIMIT (o TAKE_PROFIT_MARKET)
    /// ambos con reduceOnly=true. El motor interno cancela la otra al llenarse una.
    async fn execute_oco_order(
        &self,
        symbol: &str,
        is_long: bool, // true if closing a long
        quantity: f64,
        take_profit_price: f64,
        stop_loss_price: f64,
        step_size: f64,
        tick_size: f64,
        base_client_id: &str,
    ) -> Result<(), String>;

    async fn cancel_order(&self, symbol: &str, client_order_id: &str) -> Result<(), String>;

    /// Cancela todas las órdenes activas para un símbolo en Binance (ej: OCO TP/SL huérfanos)
    async fn cancel_all_symbol_orders(&self, symbol: &str) -> Result<(), String>;

    /// D-371: Cancela únicamente órdenes OCO de la posición específica (LONG/SHORT)
    async fn cancel_position_oco_orders(
        &self,
        symbol: &str,
        is_long: bool,
    ) -> Result<usize, String> {
        let _ = (symbol, is_long);
        Ok(0)
    }

    /// F1.2/F1.3: consulta el estado REAL de una orden por su clientOrderId.
    /// Fuente de verdad para: resolver timeouts ambiguos, calcular el remanente
    /// tras un cancel en maker-chase, y reconciliación.
    async fn query_order(&self, symbol: &str, client_order_id: &str) -> Result<OrderAck, String> {
        let _ = (symbol, client_order_id);
        Err("query_order no implementado en este provider".to_string())
    }

    async fn fetch_open_positions(&self) -> Result<Vec<ActivePosition>, String>;

    async fn fetch_server_time(&self) -> Result<i64, String>;

    async fn fetch_account_balance(&self) -> Result<f64, String>;

    /// CAPITAL-UNICO V2 — lectura de la cuenta para el puente
    /// ([`crate::puente_cuenta`]): SALDO y, aparte, el PnL no realizado por
    /// posición (EQUITY). Por defecto (simulador): el saldo, sin posiciones.
    async fn fetch_account_lectura(&self) -> Result<crate::puente_cuenta::LecturaCuenta, String> {
        let saldo = self.fetch_account_balance().await?;
        Ok(crate::puente_cuenta::LecturaCuenta {
            saldo,
            tiempo_saldo_ms: None,
            posiciones: Some(std::collections::HashMap::new()),
            rechazo_arranque: None,
            upnl_del_activo: None,
        })
    }

    async fn set_leverage(&self, symbol: &str, leverage: u32) -> Result<(), String>;

    async fn fetch_commission_rate(&self, symbol: &str) -> Result<(f64, f64), String>;

    async fn fetch_exchange_info(&self, symbol: &str) -> Result<f64, String>;

    fn trigger_kill_switch(&self);
}

pub(crate) fn objetivo_paciente_activo() -> bool {
    matches!(std::env::var("TG_OBJETIVO_PACIENTE").as_deref(), Ok("1"))
}

/// El bot y Seis comparten los parsers y el saldo, pero no la vista operativa.
/// Una fila sin identidad o distinta de la consultada no prueba que estemos planos.
fn filas_del_bot<T>(
    mut filas: Vec<T>,
    consultado: Option<&str>,
    simbolo: impl Fn(&T) -> &str,
) -> Result<Vec<T>, String> {
    if crate::reparto::activo() {
        for fila in &filas {
            let s = simbolo(fila);
            if s.is_empty() || s != s.trim() || consultado.is_some_and(|pedido| s != pedido) {
                return Err("REPARTO: símbolo ausente o distinto del solicitado".into());
            }
        }
        filas.retain(|fila| crate::reparto::del_bot(simbolo(fila)));
    }
    Ok(filas)
}

/// También protege órdenes directas, antes de registrar intención o elegir WS/REST.
fn exigir_moneda_del_bot(simbolo: &str) -> Result<(), String> {
    if crate::reparto::del_bot(simbolo) {
        Ok(())
    } else {
        Err(format!("REPARTO: símbolo ajeno al bot {simbolo}"))
    }
}

fn lado_posicion(hedge: bool, largo: bool) -> &'static str {
    match (hedge, largo) {
        (true, true) => "LONG",
        (true, false) => "SHORT",
        (false, _) => "BOTH",
    }
}

/// Un stop de cantidad fija puede quedar grande con el siguiente fill.
/// El cierre total cubre una sola vez el saldo vivo, incluso con quantity=0.
pub fn cobertura_stop_paciente(
    piernas: &[crate::order_types::OpenAlgoOrder],
    simbolo: &str,
    largo: bool,
    hedge: bool,
    saldo: f64,
) -> f64 {
    let posicion = lado_posicion(hedge, largo);
    let cierre = if largo { SIDE_SELL } else { SIDE_BUY };
    if piernas.iter().any(|p| {
        p.cierre_total
            && p.order_type == "STOP_MARKET"
            && p.algo_status == "NEW"
            && p.symbol == simbolo
            && p.position_side == posicion
            && p.lado == cierre
    }) {
        saldo
    } else {
        0.0
    }
}

type TurnoContrato = Arc<tokio::sync::Mutex<Option<Confirmacion>>>;

pub struct OrderExecutor {
    api_secret: ArcSwap<String>,
    client: BinanceClient,
    rate_limit_counter: AtomicUsize,
    last_reset_timestamp: AtomicU64,
    /// N5 (CL-177): uso que reportan las cabeceras del exchange, por contador y
    /// con su propio sello (LG-3: cada uno vale dentro de su ventana).
    /// N26 (I-13): Arc porque el sucesor de una transición en caliente comparte
    /// el del anterior (`sucesor_de`): el uso es de la IP y de la cuenta, y los
    /// cupos del anterior se sueltan en este mismo candado.
    uso_exchange: Arc<std::sync::Mutex<UsoExchange>>,
    kill_switch: AtomicBool,
    /// KILL1-b: latch exclusivo de latencia; permite rearmar en demo/testnet
    /// sin tocar otras causas armadas en `kill_switch`.
    kill_switch_latencia: AtomicBool,
    /// CAPITAL-UNICO V4M (L-A1H): la orden hija (remanente `mcT_`) de cada padre maker, por su
    /// identidad: el host atribuye padre e hija por su evidencia terminal, sin inferirla.
    hijas_maker: std::sync::Mutex<std::collections::HashMap<String, String>>,
    active_leverage: std::sync::Mutex<std::collections::HashMap<String, TurnoContrato>>,
    is_paper_trading: bool,
    /// F1.5: memoria del ciclo de vida de órdenes — compartida con el
    /// user-data stream (F1.6) y la reconciliación (F1.7).
    order_registry: std::sync::Arc<crate::order_registry::OrderRegistry>,
    /// Cache en RAM de filtros de símbolos (tickSize, stepSize, minNotional) O(1) < 5ns
    symbol_filters: ArcSwap<std::collections::HashMap<String, SymbolFilter>>,
    /// F1-105: Caché negativa de símbolos desconocidos/no parseables con TTL (60s)
    negative_symbol_cache: std::sync::RwLock<std::collections::HashMap<String, std::time::Instant>>,
    /// N33 (CL-197): hasta cuándo no sale otra descarga de exchangeInfo tras
    /// una fallida fuera del freno (`descargar_filtros`).
    espera_exchange_info: std::sync::Mutex<Option<std::time::Instant>>,
    /// N20 (CL-188): el MISMO Arc que el reloj del freno 429/418 de `client`
    /// (`FrenoExchange`), para que el ejecutor y los clones de su cliente
    /// decidan con una sola hora sincronizada. El sucesor de una transición en
    /// caliente comparte este mismo Arc con el anterior (`sucesor_de`, N26).
    pub arena: Arc<ArcSwapOption<quantum_arena::GlobalArena>>,
    pub ws: std::sync::Arc<crate::ws_executor::WsExecutor>,
    pub is_hedge_mode: AtomicBool,
    objetivo_paciente: bool,
    turno_objetivo: tokio::sync::Mutex<()>,
    cola_adl: std::sync::Mutex<crate::reconciliation::ColaAdl>,
    /// DINERO-EXACTO r1e: (generacion, cuerpo crudo) de la ultima GET
    /// /fapi/v2/account cuya respuesta llego. `fetch_account_lectura` suma 1
    /// a la generacion y guarda el texto en CADA lectura que llega;
    /// `fetch_saldo_venue` toma el texto solo si la generacion avanzo desde
    /// antes de su llamada, para no duplicar la peticion al venue ni usar el
    /// cuerpo de una lectura anterior.
    ultimo_texto_cuenta: std::sync::Mutex<(u64, String)>,
}

/// FIX M4-C01 (quinta ola, CRITICAL): resultado del lazo de confirmación de
/// órdenes. En la ruta WS, `send_order_payload` retorna Ok(()) cuando el
/// kernel acepta los bytes — SIN ack del exchange. La confirmación real llega
/// por ORDER_TRADE_UPDATE (user-data stream → OrderRegistry) o por consulta
/// REST acotada (NUNCA re-envío: riesgo de duplicación).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderResolution {
    /// El exchange aceptó la orden (NEW/PARTIALLY_FILLED/FILLED con orderId)
    /// o hubo fill real antes de un estado terminal.
    Accepted,
    /// Terminal con cero fills y evidencia de identidad del exchange.
    /// No incluye errores de consulta como -2013 (ausencia no es rechazo).
    Rejected,
    /// Sin verificación concluyente (red caída en ambos planos). El llamador
    /// conserva el estado local; posición agregada no acredita la intención.
    Timeout,
}

/// N26 (I-13): qué hereda el sucesor de una transición en caliente
/// (`OrderExecutor::sucesor_de`).
#[must_use = "dice si el sucesor estrenó freno 429/418 y uso del exchange"]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HerenciaDeCuota {
    /// Comparte con el anterior el freno 429/418, su reloj y el uso del exchange.
    Compartida,
    /// Otra URL base (otro entorno, otro exchange): estrena freno y uso.
    OtraUrl,
    /// El anterior no tiene arena, o tiene otra: estrena freno y uso.
    OtraArena,
    /// El freno del anterior decide con otro reloj que su campo `arena` (alguien
    /// reemplazó ese Arc tras construirlo): estrena freno y uso.
    RelojAjeno,
}

impl HerenciaDeCuota {
    /// Por qué el sucesor estrena freno y uso, o `None` si los comparte.
    pub fn motivo_sin_herencia(self) -> Option<&'static str> {
        match self {
            Self::Compartida => None,
            Self::OtraUrl => Some("otra URL base"),
            Self::OtraArena => Some("el ejecutor anterior no tiene esta arena"),
            Self::RelojAjeno => {
                Some("el freno del ejecutor anterior decide con otro reloj que su arena")
            }
        }
    }
}

/// LG-32: ventana de validez por defecto de Binance para una petición firmada
/// que no envía `recvWindow` (documentación USDⓈ-M Futures, «Timing
/// security»). Ninguna petición del motor envía `recvWindow`.
pub const VENTANA_RECV_BINANCE_MS: u64 = 5_000;
/// LG-32: Binance rechaza un `timestamp` más de 1 000 ms por delante de su
/// propio reloj (misma documentación).
pub const TOLERANCIA_FUTURO_BINANCE_MS: u64 = 1_000;
/// LG-32: GET /fapi/v1/order no encuentra órdenes creadas hace más de 90 días.
pub const HORIZONTE_CONSULTA_ORDEN_MS: u64 = 90 * 86_400_000;
/// LG-32: edad mínima de una intención, en el reloj sincronizado, para que un
/// -2013 pruebe que su orden nunca se ejecutó. Ver [`inexistencia_probada`].
pub const EDAD_MINIMA_INEXISTENCIA_MS: u64 =
    2 * VENTANA_RECV_BINANCE_MS + TOLERANCIA_FUTURO_BINANCE_MS;

/// LG-32: el error de una consulta es el código -2013 («Order does not
/// exist») de Binance. El cliente formatea los errores HTTP como
/// `... body=<json>`; sólo se acepta el código leído del JSON.
pub fn error_es_orden_inexistente(error: &str) -> bool {
    let Some((_, cuerpo)) = error.split_once("body=") else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(cuerpo.trim())
        .ok()
        .and_then(|v| v.get("code").and_then(serde_json::Value::as_i64))
        == Some(-2013)
}

/// LG-32: ¿prueba un -2013 que la orden de una intención creada en
/// `creada_ms` nunca se ejecutó, si la consulta se firmó en `consulta_ms`?
///
/// GET /fapi/v1/order encuentra toda orden con algún fill creada hace menos de
/// 90 días; sólo deja de encontrar las canceladas o expiradas sin fills de más
/// de 3 días. Un -2013 dentro del horizonte significa «ningún fill», salvo que
/// la orden todavía no haya llegado al motor de casamiento:
/// - la petición de la orden se firmó con `timestamp = creada_ms`
///   (`register_intent` recibe el mismo valor), y el gateway sólo la acepta si
///   llega antes de `creada_ms + W` en el reloj de Binance (W = recvWindow);
/// - la consulta fue respondida, así que su `timestamp` no iba más de 1 000 ms
///   por delante: el reloj de Binance al recibirla superaba `consulta_ms − 1 000`.
///
/// Con `consulta_ms − creada_ms ≥ 2W + 1 000`, la consulta llega más de W
/// después del último instante en que la orden pudo aceptarse. Ese W de
/// margen es para el paso del gateway al motor de casamiento: Binance no
/// documenta esa latencia (el -1007 deja el estado «desconocido»), así que es
/// un supuesto, no una garantía; el coste de ampliarlo es sólo esperar más.
pub fn inexistencia_probada(creada_ms: u64, consulta_ms: u64) -> bool {
    let edad = consulta_ms.saturating_sub(creada_ms);
    creada_ms > 0 && edad >= EDAD_MINIMA_INEXISTENCIA_MS && edad < HORIZONTE_CONSULTA_ORDEN_MS
}

/// DINERO-EXACTO r1e: toma el cuerpo del hueco `ultimo_texto_cuenta` solo si
/// su generacion es MAYOR que `generacion_antes`, es decir, solo si una
/// lectura guardo su texto despues de que esta peticion empezo. Si la
/// generacion no avanzo (la peticion fallo antes de guardar, o el texto ya
/// fue tomado) devuelve `None`: nunca el cuerpo de una lectura anterior.
/// Pura: no llama a `get_payload_account` ni a nada de `self`, y el lock no
/// se mantiene a traves de ningun `.await`. Con el lock envenenado no hay
/// panico: se entra al dato envenenado, que solo contiene `(u64, String)`.
fn tomar_texto_si_nuevo(
    hueco: &std::sync::Mutex<(u64, String)>,
    generacion_antes: u64,
) -> Option<String> {
    let mut slot = hueco.lock().unwrap_or_else(|e| e.into_inner());
    if slot.0 > generacion_antes && !slot.1.is_empty() {
        Some(std::mem::take(&mut slot.1))
    } else {
        None
    }
}

pub enum ErrorCuentaUso {
    SinCuerpo(String),
    Cuerpo(String),
}

impl std::fmt::Display for ErrorCuentaUso {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SinCuerpo(motivo) | Self::Cuerpo(motivo) => f.write_str(motivo),
        }
    }
}

tokio::task_local! {
    static REENVIO_APLANADO: crate::PositionRiskEntry;
}

impl OrderExecutor {
    pub fn new(api_key: String, api_secret: String, is_testnet: bool) -> Self {
        let cliente = BinanceClient::new(api_key.clone(), is_testnet);
        Self::armar(
            cliente,
            api_key,
            api_secret,
            is_testnet,
            std::sync::Arc::new(crate::order_registry::OrderRegistry::new()),
            None,
        )
    }

    /// CORR-A2: el UNICO armado del ejecutor, con el cliente HTTP ya construido por el llamante
    /// (heredado: `BinanceClient::new`; perfil sellado: `BinanceClient::try_new`). Los
    /// constructores estrictos (`try_new`, `try_sucesor_de`) llegan aqui sin pasar por los
    /// heredados.
    fn armar(
        cliente: BinanceClient,
        api_key: String,
        api_secret: String,
        is_testnet: bool,
        order_registry: std::sync::Arc<crate::order_registry::OrderRegistry>,
        arena: Option<std::sync::Arc<quantum_arena::GlobalArena>>,
    ) -> Self {
        let reloj = Arc::new(ArcSwapOption::new(arena));
        Self {
            api_secret: ArcSwap::from_pointee(api_secret.clone()),
            client: cliente.con_reloj(Arc::clone(&reloj)),
            rate_limit_counter: AtomicUsize::new(0),
            last_reset_timestamp: AtomicU64::new(0),
            uso_exchange: Arc::new(std::sync::Mutex::new(UsoExchange::default())),
            kill_switch: AtomicBool::new(false),
            kill_switch_latencia: AtomicBool::new(false),
            hijas_maker: std::sync::Mutex::new(std::collections::HashMap::new()),
            active_leverage: Default::default(),
            is_paper_trading: false, // Desacoplado: false por defecto para permitir órdenes reales en Testnet/Mainnet; activar con set_paper_trading(true) si se desea simular
            order_registry,
            symbol_filters: ArcSwap::from_pointee(std::collections::HashMap::new()),
            negative_symbol_cache: std::sync::RwLock::new(std::collections::HashMap::new()),
            espera_exchange_info: std::sync::Mutex::new(None),
            arena: reloj,
            ws: std::sync::Arc::new(crate::ws_executor::WsExecutor::new(
                api_key, api_secret, is_testnet,
            )),
            is_hedge_mode: AtomicBool::new(true),
            objetivo_paciente: objetivo_paciente_activo(),
            turno_objetivo: tokio::sync::Mutex::new(()),
            cola_adl: Default::default(),
            ultimo_texto_cuenta: std::sync::Mutex::new((0, String::new())),
        }
    }

    /// R3.2 / K-06: Constructor para hot-swap de executor (e.g. transición a mainnet).
    /// Preserva el OrderRegistry existente (para no romper la sincronización con el
    /// UserDataStreamer), la arena viva y los componentes compartidos. Estrena freno
    /// 429/418 y uso del exchange: para sustituir un ejecutor vivo, `sucesor_de` (N26).
    pub fn new_with_shared(
        api_key: String,
        api_secret: String,
        is_testnet: bool,
        order_registry: std::sync::Arc<crate::order_registry::OrderRegistry>,
        arena: Option<std::sync::Arc<quantum_arena::GlobalArena>>,
    ) -> Self {
        let cliente = BinanceClient::new(api_key.clone(), is_testnet);
        Self::armar(
            cliente,
            api_key,
            api_secret,
            is_testnet,
            order_registry,
            arena,
        )
    }

    /// N26 (I-13, fila del censo C-F7b): el ejecutor que sustituye a `previo` en
    /// caliente (la transición del host al terminar el calentamiento).
    ///
    /// Con la misma URL base y la misma arena, el sucesor comparte con `previo`
    /// lo que mide el exchange y no el ejecutor:
    /// - el freno 429/418 (`FrenoExchange`: cooldown, racha de 429 y RATE_BRAKE)
    ///   y, con él, su reloj: el campo `arena` es el mismo Arc (CL-188, un solo
    ///   reloj);
    /// - el uso de las cabeceras y las peticiones críticas en vuelo
    ///   (`UsoExchange`): los cupos del anterior que siguen abiertos se sueltan
    ///   en este mismo candado, y los 429/418 de sus rezagados, o de los clones
    ///   de su cliente (el user-data stream, el NTP), frenan también al sucesor.
    ///
    /// Antes (`new_with_shared`) el sucesor estrenaba un freno y un uso a cero
    /// mientras el exchange seguía frenando la IP: durante el Retry-After de un
    /// 429 o el ban de un 418 volvía a enviar, y por encima del 80 % de la cuota
    /// seguía admitiendo lecturas.
    ///
    /// La clave no decide: desde este proceso y con la misma URL, otra clave sale
    /// de la misma IP, y el peso y el 418 son de la IP («The limits on the API
    /// are based on the IPs, not the API keys», Binance, «General Info»). Las
    /// órdenes son de la cuenta: con otra clave las de la otra cuenta se
    /// sobreestiman, lo que frena antes y nunca después.
    ///
    /// Las tres cosas o ninguna. Nunca comparte el limitador local de entradas
    /// ni las cachés (filtros, caché negativa, apalancamiento): son decisiones de
    /// este ejecutor. Conserva siempre el registro de órdenes de `previo`.
    ///
    /// N58: el kill-switch es un latch hasta reiniciar y cruza el cambio en todos
    /// los casos, compartan o no el freno. El sucesor nace armado si lo está
    /// `previo` (su latch propio o el de su arena). Además, como todo ejecutor,
    /// lee en cada entrada el de la arena que recibe (`latch_armado`), así que un
    /// latch que el sistema inmune arme durante el cambio, o el núcleo después,
    /// también lo frena. Sólo frena entradas (`check_rate_limits`); las salidas
    /// siguen pasando (ADR-0015). Antes nacía apagado, y el aviso del sistema
    /// inmune («sigue armado hasta reiniciar») dejaba de ser cierto.
    ///
    /// No toma ningún candado: sólo clona Arcs y lee atómicos. Si la URL o la
    /// arena difieren, o el freno de `previo` no decide con su arena, devuelve lo
    /// mismo que `new_with_shared`, con el kill-switch heredado, y el motivo
    /// (`HerenciaDeCuota`).
    #[must_use = "la herencia dice si el sucesor estrenó freno y uso; el host la registra"]
    pub fn sucesor_de(
        previo: &OrderExecutor,
        api_key: String,
        api_secret: String,
        is_testnet: bool,
        arena: std::sync::Arc<quantum_arena::GlobalArena>,
    ) -> (Self, HerenciaDeCuota) {
        let mut nuevo = Self::new_with_shared(
            api_key,
            api_secret,
            is_testnet,
            previo.registry(),
            Some(Arc::clone(&arena)),
        );
        if previo.tiene_latch_no_latencia() {
            nuevo.kill_switch.store(true, Ordering::SeqCst);
        }
        if previo.tiene_latch_latencia() {
            nuevo.kill_switch_latencia.store(true, Ordering::SeqCst);
        }
        if nuevo.client.get_base_url() != previo.client.get_base_url() {
            return (nuevo, HerenciaDeCuota::OtraUrl);
        }
        if !previo
            .arena
            .load_full()
            .is_some_and(|propia| Arc::ptr_eq(&propia, &arena))
        {
            return (nuevo, HerenciaDeCuota::OtraArena);
        }
        if !nuevo.client.adoptar_freno_de(&previo.client, &previo.arena) {
            return (nuevo, HerenciaDeCuota::RelojAjeno);
        }
        nuevo.arena = Arc::clone(&previo.arena);
        nuevo.uso_exchange = Arc::clone(&previo.uso_exchange);
        (nuevo, HerenciaDeCuota::Compartida)
    }

    /// CORR-A2: la MISMA herencia del relevo que `sucesor_de` (kill-switch, freno 429/418 y uso
    /// del exchange), linea a linea, sobre un sucesor ya armado con el cliente del perfil sellado.
    /// La usa `try_sucesor_de` para no pasar por los constructores heredados. `sucesor_de` conserva
    /// su cuerpo (el contrato N26 lo fija por texto); la igualdad la fijan
    /// `a8_sucesor_sellado_hereda_como_el_heredado_y_rechaza_cabecera_invalida` y
    /// `corr_t1_2_el_sucesor_estricto_nace_armado_y_no_envia`.
    fn sucesor_con(
        previo: &OrderExecutor,
        mut nuevo: Self,
        arena: std::sync::Arc<quantum_arena::GlobalArena>,
    ) -> (Self, HerenciaDeCuota) {
        if previo.tiene_latch_no_latencia() {
            nuevo.kill_switch.store(true, Ordering::SeqCst);
        }
        if previo.tiene_latch_latencia() {
            nuevo.kill_switch_latencia.store(true, Ordering::SeqCst);
        }
        if nuevo.client.get_base_url() != previo.client.get_base_url() {
            return (nuevo, HerenciaDeCuota::OtraUrl);
        }
        if !previo
            .arena
            .load_full()
            .is_some_and(|propia| Arc::ptr_eq(&propia, &arena))
        {
            return (nuevo, HerenciaDeCuota::OtraArena);
        }
        if !nuevo.client.adoptar_freno_de(&previo.client, &previo.arena) {
            return (nuevo, HerenciaDeCuota::RelojAjeno);
        }
        nuevo.arena = Arc::clone(&previo.arena);
        nuevo.uso_exchange = Arc::clone(&previo.uso_exchange);
        (nuevo, HerenciaDeCuota::Compartida)
    }

    /// DEMO-A (A7): el ejecutor del perfil sellado. El cliente HTTP se construye con
    /// `BinanceClient::try_new`: builder (TLS incluido) o cabecera de la llave invalidos
    /// devuelven el error, sin respaldo a `Client::new()` ni cabecera vacia, y sin seguir 3xx.
    pub fn try_new(
        api_key: String,
        api_secret: String,
        is_testnet: bool,
    ) -> Result<Self, crate::client::FalloConstruccionCliente> {
        // CORR-A2: armado directo con el cliente estricto (sin `Self::new` ni `BinanceClient::new`).
        let cliente = BinanceClient::try_new(api_key.clone(), is_testnet)?;
        Ok(Self::armar(
            cliente,
            api_key,
            api_secret,
            is_testnet,
            std::sync::Arc::new(crate::order_registry::OrderRegistry::new()),
            None,
        ))
    }

    /// DEMO-A (A7/A8): `sucesor_de` con el cliente del perfil sellado (sin respaldo). Con la
    /// herencia compartida, el cliente nuevo adopta el mismo freno 429/418 que adopto el sucesor.
    #[must_use = "la herencia dice si el sucesor estrenó freno y uso; el host la registra"]
    pub fn try_sucesor_de(
        previo: &OrderExecutor,
        api_key: String,
        api_secret: String,
        is_testnet: bool,
        arena: std::sync::Arc<quantum_arena::GlobalArena>,
    ) -> Result<(Self, HerenciaDeCuota), crate::client::FalloConstruccionCliente> {
        // CORR-A2: el sucesor se arma con el cliente estricto y recibe la MISMA herencia que
        // `sucesor_de` (`sucesor_con`), sin pasar por `new_with_shared` ni `BinanceClient::new`.
        let cliente = BinanceClient::try_new(api_key.clone(), is_testnet)?;
        let nuevo = Self::armar(
            cliente,
            api_key,
            api_secret,
            is_testnet,
            previo.registry(),
            Some(Arc::clone(&arena)),
        );
        Ok(Self::sucesor_con(previo, nuevo, arena))
    }

    /// Registro de órdenes (F1.5) — para spawn del user-data stream y queries.
    pub fn registry(&self) -> std::sync::Arc<crate::order_registry::OrderRegistry> {
        self.order_registry.clone()
    }

    /// FIX M4-C01: espera la resolución de una orden por clientOrderId.
    /// Invariante: `register_intent` escribe status=New y order_id=0 ANTES del
    /// envío — solo cuenta como confirmación lo que llega DEL exchange:
    /// order_id > 0 (asignado por apply_ack / apply_trade_update) o fills
    /// reales (executed_qty > 0). Intents sin confirmar siguen esperando
    /// hasta el deadline.
    pub async fn await_resolution(
        &self,
        client_order_id: &str,
        timeout_ms: u64,
    ) -> OrderResolution {
        if self.is_paper_trading {
            return OrderResolution::Accepted;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms);
        loop {
            if let Some(o) = self.order_registry.get(client_order_id) {
                if o.executed_qty > 0.0 {
                    return OrderResolution::Accepted;
                }
                let exchange_confirmed = o.order_id > 0;
                match o.status {
                    crate::order_registry::OrderStatus::New
                    | crate::order_registry::OrderStatus::PartiallyFilled
                    | crate::order_registry::OrderStatus::Filled => {
                        if exchange_confirmed {
                            return OrderResolution::Accepted;
                        }
                    }
                    crate::order_registry::OrderStatus::Rejected
                    | crate::order_registry::OrderStatus::Expired
                    | crate::order_registry::OrderStatus::Canceled => {
                        if exchange_confirmed {
                            return OrderResolution::Rejected;
                        }
                    }
                    crate::order_registry::OrderStatus::Unknown => {}
                }
            }
            if std::time::Instant::now() >= deadline {
                return OrderResolution::Timeout;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
    }

    /// Consulta REST sin reenvío. Un error de consulta (incluido -2013) no
    /// prueba rechazo; la evidencia se valida ANTES de escribir el registro.
    pub async fn resolve_via_rest(&self, symbol: &str, client_order_id: &str) -> OrderResolution {
        if self.is_paper_trading {
            return OrderResolution::Accepted;
        }
        let result = self.query_order(symbol, client_order_id).await;
        self.record_query_resolution(
            symbol,
            client_order_id,
            result.as_ref().map_err(String::as_str),
        )
    }

    pub async fn meta_inexistente(&self, simbolo: &str, id: &str) -> bool {
        let respuesta = self.query_order(simbolo, id).await;
        self.record_query_resolution(simbolo, id, respuesta.as_ref().map_err(String::as_str));
        respuesta.is_err_and(|e| error_es_orden_inexistente(&e))
    }

    pub async fn tratos_meta(&self, simbolo: &str, orden: u64) -> Result<String, String> {
        exigir_moneda_del_bot(simbolo)?;
        if !self.usa_objetivo_paciente() || orden == 0 {
            return Err("Meta inactiva o sin orden".into());
        }
        let hora = self.get_synced_timestamp();
        let cupo = self.check_exit_rate_limits(hora, Tramo::Lectura)?;
        let consulta = format!("symbol={simbolo}&orderId={orden}&limit=1000&timestamp={hora}");
        let mut firma = [0; 64];
        sign_payload_to_buffer(&consulta, &self.api_secret.load(), &mut firma);
        let firma = std::str::from_utf8(&firma).map_err(|e| e.to_string())?;
        let base = self.client.get_base_url();
        let url = format!("{base}/fapi/v1/userTrades?{consulta}&signature={firma}");
        let (limits, cuerpo) = self
            .client
            .get_payload(&url)
            .await
            .map_err(|e| cupo.registrar_fallo(&e))?;
        self.update_limits(&limits);
        Ok(cuerpo)
    }

    fn record_query_resolution(
        &self,
        symbol: &str,
        client_order_id: &str,
        result: Result<&OrderAck, &str>,
    ) -> OrderResolution {
        let resolution =
            crate::execution_evidence::classify_query_result(symbol, client_order_id, result);
        if resolution == OrderResolution::Timeout {
            return resolution;
        }
        // CL-191/LG-32: inalcanzable (un error de consulta ya es Timeout
        // arriba), pero sin expect: un error nunca prueba ni rechazo ni
        // ejecución.
        let Ok(ack) = result else {
            return OrderResolution::Timeout;
        };
        if let Some(prior) = self.order_registry.get(client_order_id) {
            if prior.symbol != symbol
                || prior.side != ack.side
                || (prior.order_id != 0 && prior.order_id != ack.order_id)
            {
                return OrderResolution::Timeout;
            }
        }
        self.order_registry
            .apply_ack(ack, self.get_synced_timestamp());
        // A late terminal snapshot with zero fills cannot erase positive
        // cumulative fill evidence already merged from WS/REST.
        if let Some(merged) = self.order_registry.get(client_order_id) {
            if merged.executed_qty.is_finite() && merged.executed_qty > 0.0 {
                return OrderResolution::Accepted;
            }
        }
        resolution
    }

    /// LG-32: aplica la consulta REST de una intención local activa que no
    /// aparece en openOrders. Devuelve `true` si la intención dejó de estar
    /// activa.
    ///
    /// Un ack válido entra por `record_query_resolution` (misma validación de
    /// identidad que el resto de consultas). Un -2013 sólo cierra la
    /// intención si [`inexistencia_probada`] lo permite, y aun así
    /// `mark_local_reject` sólo toca una intención pura: `New`, sin `orderId`
    /// ni ejecución. Cualquier otro error deja la intención como estaba.
    pub fn aplicar_consulta_de_intencion_ausente(
        &self,
        orden: &crate::order_registry::TrackedOrder,
        consulta_ms: u64,
        resultado: Result<&OrderAck, &str>,
    ) -> bool {
        match resultado {
            Ok(_) => {
                self.record_query_resolution(&orden.symbol, &orden.client_order_id, resultado);
            }
            Err(error) => {
                if error_es_orden_inexistente(error)
                    && inexistencia_probada(orden.created_ms, consulta_ms)
                {
                    self.order_registry
                        .mark_local_reject(&orden.client_order_id, consulta_ms);
                }
            }
        }
        self.order_registry
            .get_status(&orden.client_order_id)
            .is_some_and(|s| !s.is_active())
    }

    /// LG-32: consulta por REST, de la más antigua a la más reciente, las
    /// intenciones activas del registro que no están en `abiertas` (la lista
    /// de openOrders recién leída), como mucho `max_consultas`. Devuelve
    /// cuántas dejaron de estar activas.
    ///
    /// Antes nada consultaba estas intenciones: una orden que el exchange
    /// nunca aceptó quedaba activa para siempre y el OMS bloqueaba las
    /// entradas de toda la sesión (estado absorbente).
    pub async fn resolver_intenciones_ausentes(
        &self,
        abiertas: &[OrderAck],
        max_consultas: usize,
    ) -> usize {
        if self.is_paper_trading || max_consultas == 0 {
            return 0;
        }
        let presentes: std::collections::HashSet<&str> = abiertas
            .iter()
            .map(|o| o.client_order_id.as_str())
            .collect();
        let mut ausentes: Vec<crate::order_registry::TrackedOrder> = self
            .order_registry
            .active_orders()
            .into_iter()
            .filter(|o| !presentes.contains(o.client_order_id.as_str()))
            .collect();
        ausentes.sort_by_key(|o| o.created_ms);
        let mut resueltas = 0;
        for orden in ausentes.into_iter().take(max_consultas) {
            // La marca se toma ANTES de consultar: `query_order` firma con un
            // reloj igual o posterior (salvo un ajuste del offset NTP entre
            // las dos lecturas, que cubre el margen W de `inexistencia_probada`),
            // así que la edad no se sobrestima.
            let consulta_ms = self.get_synced_timestamp();
            let resultado = self
                .query_order(&orden.symbol, &orden.client_order_id)
                .await;
            if self.aplicar_consulta_de_intencion_ausente(
                &orden,
                consulta_ms,
                resultado.as_ref().map_err(String::as_str),
            ) {
                resueltas += 1;
            }
        }
        resueltas
    }

    /// FIX M4-C01: gate de confirmación para envíos WS. Retorna Ok(()) SOLO
    /// con confirmación del exchange. Err clasificado para el host:
    /// · "WS_ORDER_REJECTED…" → terminal observado sin fills conocidos.
    /// · "AMBIGUOUS…" → inconcluso: conservar reserva, no certificar posición.
    /// El rollback por reserva/intención en el host sigue siendo necesario.
    /// Latencia happy-path: el ORDER_TRADE_UPDATE del fill llega en <500ms
    /// típicos; el timeout de 8s + 3 queries REST solo corre cuando el
    /// user-data stream falló.
    async fn confirm_ws_dispatch(&self, symbol: &str, client_order_id: &str) -> Result<(), String> {
        let mut resolution = self.await_resolution(client_order_id, 8_000).await;
        if resolution == OrderResolution::Timeout {
            for attempt in 1..=3u64 {
                tokio::time::sleep(std::time::Duration::from_millis(400 * attempt)).await;
                resolution = self.resolve_via_rest(symbol, client_order_id).await;
                if resolution != OrderResolution::Timeout {
                    break;
                }
            }
        }
        match resolution {
            OrderResolution::Accepted => Ok(()),
            OrderResolution::Rejected => Err(format!(
                "WS_ORDER_REJECTED: {} terminal confirmado sin fills conocidos",
                client_order_id
            )),
            OrderResolution::Timeout => Err(format!(
                "AMBIGUOUS: {} sin confirmación concluyente tras WS + 3 consultas REST",
                client_order_id
            )),
        }
    }

    pub fn client(&self) -> &BinanceClient {
        &self.client
    }

    /// CAPITAL-UNICO V4J (punto 1): cruce de la frontera del transporte de una orden con su
    /// intencion ya registrada. Retenida (la entrega ya no vale), la intencion se cierra como un
    /// rechazo local: la orden nunca salio.
    fn cruzar_frontera(&self, client_order_id: &str, timestamp: u64) -> Result<(), String> {
        quantum_arena::dimensionable::cruzar_frontera_de_envio().inspect_err(|_| {
            self.order_registry
                .mark_local_reject(client_order_id, timestamp);
        })
    }

    #[cfg(any(test, feature = "loopback-contract"))]
    pub fn con_base_de_prueba(mut self, base: &str) -> Self {
        self.client = self.client.clone().con_base_de_prueba(base);
        self
    }

    #[cfg(any(test, feature = "loopback-contract"))]
    pub fn con_host_local(mut self, host: &str, puerto: u16) -> Result<Self, reqwest::Error> {
        self.client = self.client.con_host_local(host, puerto)?;
        Ok(self)
    }

    pub fn api_secret(&self) -> String {
        self.api_secret.load().to_string()
    }

    #[inline(always)]
    pub fn get_synced_timestamp(&self) -> u64 {
        if let Some(guard) = self.arena.load_full() {
            current_synced_timestamp_ms(Some(guard.as_ref()))
        } else {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64
        }
    }

    /// No se abre un contrato que deja de cotizar en menos de tres días. Mira el mercado del
    /// ejecutor, incluso tras cambiar de entorno, y su reloj.
    pub fn validar_entrada_por_retirada(&self, simbolo: &str) -> Result<(), String> {
        let testnet = self.client.is_testnet.load(Ordering::Relaxed);
        if quantum_arena::symbol_registry::se_retira(testnet, simbolo, self.get_synced_timestamp())
        {
            return Err(format!(
                "OMS_ENTRY_WITHHELD: {simbolo} se retira en menos de tres días"
            ));
        }
        Ok(())
    }

    /// Consulta firmada de sólo lectura: true=hedge, false=one-way.
    /// No modifica la cuenta ni publica un estado operativo local.
    /// En simulación no existe evidencia remota: devolver error, no asumir modo.
    pub async fn fetch_hedge_mode(&self) -> Result<bool, String> {
        if self.is_paper_trading {
            return Err("POSITION_MODE_UNAVAILABLE_IN_PAPER".to_string());
        }
        let timestamp = self.get_synced_timestamp();
        // N20 (CL-187): una lectura; con el freno o por encima del 80 % no sale.
        let cupo = self.check_exit_rate_limits(timestamp, Tramo::Lectura)?;
        let api_secret = self.api_secret.load();
        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/positionSide/dual?");
        let payload_start = buf.as_str().len();
        buf.push_str("timestamp=");
        buf.push_u64(timestamp);
        let mut sig_buf = [0u8; 64];
        sign_payload_to_buffer(&buf.as_str()[payload_start..], &api_secret, &mut sig_buf);
        buf.push_str("&signature=");
        buf.push_str(unsafe { std::str::from_utf8_unchecked(&sig_buf) });
        let (limits, body) = self.get_payload_account(buf.as_str(), &cupo).await?;
        self.update_limits(&limits);
        #[derive(serde::Deserialize)]
        struct ModeResp {
            #[serde(rename = "dualSidePosition")]
            dual: bool,
        }
        serde_json::from_str::<ModeResp>(&body)
            .map(|mode| mode.dual)
            .map_err(|e| format!("POSITION_MODE_PARSE: {}", e))
    }

    /// F1.11: verifica que la cuenta esté en modo HEDGE (dualSidePosition).
    /// El motor SIEMPRE envía positionSide=LONG/SHORT: con la cuenta en modo
    /// one-way TODA orden falla con -4061 (hallazgo real del ciclo testnet).
    /// Si no está en hedge, la activa (POST firmado /fapi/v1/positionSide/dual).
    pub async fn ensure_hedge_mode(&self) -> Result<bool, String> {
        if self.is_paper_trading {
            return Ok(true);
        }
        let timestamp = self.get_synced_timestamp();
        // N20 (CL-187): el refresco OMS lo consulta cada 60 s; como toda
        // lectura, no sale con el freno ni por encima del 80 %.
        let cupo = self.check_exit_rate_limits(timestamp, Tramo::Lectura)?;
        let api_secret = self.api_secret.load();

        // 1) Modo actual (GET firmado)
        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/positionSide/dual?");
        let payload_start = buf.as_str().len();
        buf.push_str("timestamp=");
        buf.push_u64(timestamp);
        let mut sig_buf = [0u8; 64];
        sign_payload_to_buffer(&buf.as_str()[payload_start..], &api_secret, &mut sig_buf);
        buf.push_str("&signature=");
        buf.push_str(unsafe { std::str::from_utf8_unchecked(&sig_buf) });

        let (limits, body) = self.get_payload_account(buf.as_str(), &cupo).await?;
        self.update_limits(&limits);
        #[derive(serde::Deserialize)]
        struct ModeResp {
            #[serde(rename = "dualSidePosition")]
            dual: bool,
        }
        let mode: ModeResp = serde_json::from_str(&body)
            .map_err(|e| format!("POSITION_MODE_PARSE: {} body={}", e, body))?;
        if mode.dual {
            self.is_hedge_mode.store(true, Ordering::Relaxed);
            return Ok(false); // ya estaba en hedge: no se cambió nada
        }
        if crate::reparto::activo() {
            return Err("REPARTO: se requiere hedge previo en la cuenta compartida".into());
        }

        // 2) Activar hedge (POST firmado dualSidePosition=true)
        let timestamp = self.get_synced_timestamp();
        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/positionSide/dual?");
        let payload_start = buf.as_str().len();
        buf.push_str("dualSidePosition=true&timestamp=");
        buf.push_u64(timestamp);
        let mut sig_buf = [0u8; 64];
        sign_payload_to_buffer(&buf.as_str()[payload_start..], &api_secret, &mut sig_buf);
        buf.push_str("&signature=");
        buf.push_str(unsafe { std::str::from_utf8_unchecked(&sig_buf) });

        // N20 (CL-187): un 429/418 pudo llegar durante el GET; entonces el
        // POST no sale. Su rechazo cae en el brazo Err, donde la cuenta queda
        // como la vio el GET (one-way).
        let activado = match self.check_backoff(timestamp) {
            Ok(()) => self
                .client
                .post_payload(buf.as_str())
                .await
                .map_err(|e| self.registrar_error(&e)),
            Err(e) => Err(e),
        };
        match activado {
            Ok((limits, _)) => {
                self.update_limits(&limits);
                self.is_hedge_mode.store(true, Ordering::Relaxed);
                println!("🔀 [POSITION-MODE] Cuenta migrada a HEDGE (dualSidePosition=true)");
                Ok(true)
            }
            Err(e) => {
                // N-05: Si falla activar hedge (ej. posiciones abiertas en one-way), reflejar la verdad local
                self.is_hedge_mode.store(false, Ordering::Relaxed);
                Err(format!(
                    "No se pudo activar modo hedge: {}. Cuenta permanece en ONE-WAY mode.",
                    e
                ))
            }
        }
    }

    /// F1-027: Cancela órdenes normales y algo brackets de un símbolo específico.
    async fn cancel_symbol_orders_and_brackets(
        &self,
        sym: &str,
        api_secret: &str,
    ) -> (usize, bool) {
        if !crate::reparto::del_bot(sym) {
            return (0, false);
        }
        let mut cancelled = 0usize;
        let mut all_purged = true;
        let ts = self.get_synced_timestamp();
        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/allOpenOrders?");
        let payload_start = buf.as_str().len();
        buf.push_str("symbol=");
        buf.push_str(sym);
        buf.push_str("&timestamp=");
        buf.push_u64(ts);
        let mut sig_buf = [0u8; 64];
        sign_payload_to_buffer(&buf.as_str()[payload_start..], api_secret, &mut sig_buf);
        buf.push_str("&signature=");
        buf.push_str(unsafe { std::str::from_utf8_unchecked(&sig_buf) });
        // N5 (CL-178): durante un 429/418 el DELETE no sale; la purga queda
        // incompleta y el llamador marca la protección sucia. CL-179: cupo
        // crítico, soltado tras la respuesta. CL-182: su cabecera se registra
        // con el cupo vivo, para que el coste no salga del libro antes de
        // entrar en el uso.
        let borrado = match self
            .check_exit_rate_limits(ts, Tramo::Critica(crate::binance_api::COSTE_CANCELACION))
        {
            Ok(cupo) => self
                .client
                .cancel_order_payload(buf.as_str())
                .await
                .map_err(|e| cupo.registrar_fallo(&e))
                .inspect(|limits| self.update_limits(limits)),
            Err(e) => Err(e),
        };
        match borrado {
            Ok(_) => {
                cancelled += 1;
            }
            Err(e) => {
                // Si el error no es "no open orders" (-2011), la purga de órdenes falló
                if !e.contains("-2011") && !e.contains("Unknown order") {
                    all_purged = false;
                }
            }
        }
        match self.cancel_all_algo_open_orders(sym).await {
            Ok(()) => {
                cancelled += 1;
            }
            Err(e) => {
                if !e.contains("no open algo orders") && !e.contains("-2011") {
                    all_purged = false;
                }
            }
        }
        (cancelled, all_purged)
    }

    fn vincular_aplanado(&self, id: &str, p: &crate::PositionRiskEntry) {
        let ranura = self.arena.load_full().and_then(|arena| {
            let i = quantum_arena::symbol_registry::try_index(&p.symbol)?;
            let posiciones = &arena.coins.get(i)?.positions;
            let entrada = crate::trade_accounting::entrada_abierta(posiciones, p.is_long())?;
            let (ranura, _) = entrada.reserva?;
            (entrada.cantidad == p.position_amt.abs()).then_some(ranura)
        });
        self.order_registry.vincular_aplanado(id, p, ranura);
    }

    /// Cierra las posiciones y cancela las ordenes remotas que sigan abiertas.
    pub async fn flatten_all_positions(&self) -> Result<(usize, usize), String> {
        self.aplanar_cuenta(true).await
    }

    /// Cierra posiciones y sus protecciones confirmadas, sin buscar ordenes huerfanas.
    pub async fn flatten_open_positions(&self) -> Result<(usize, usize), String> {
        self.aplanar_cuenta(false).await
    }

    /// Purga los simbolos que tienen ordenes abiertas una vez confirmada la cuenta plana.
    async fn purgar_ordenes_de_cuenta_plana(&self) -> Result<usize, String> {
        if self.is_paper_trading {
            return Ok(0);
        }
        // I-14 (N34): el listado precede a la lectura de posiciones que
        // autoriza el barrido. Un error en cualquier lectura impide purgar.
        let regulares = self.fetch_all_open_orders().await?;
        let condicionales = self.fetch_all_open_algo_orders().await?;
        if self
            .fetch_position_risk()
            .await?
            .iter()
            .any(|p| p.position_amt != 0.0)
        {
            return Err("SHUTDOWN_POSICIONES_RESIDUALES".into());
        }
        let simbolos = simbolos_con_ordenes(regulares, condicionales);
        let api_secret = self.api_secret.load();
        let mut canceladas = 0;
        for simbolo in simbolos {
            let (cantidad, purgada) = self
                .cancel_symbol_orders_and_brackets(&simbolo, &api_secret)
                .await;
            if !purgada {
                return Err(format!("SHUTDOWN_PURGA_PENDIENTE: {simbolo}"));
            }
            canceladas += cantidad;
        }
        Ok(canceladas)
    }

    /// F1-027 (Protocolo X-009): Cierra PRIMERO cada posición abierta para que la protección
    /// siga viva hasta el aterrizaje del cierre; sólo tras confirmación purga los brackets de ese símbolo.
    /// F1-029: Sondeo WS ampliado a 200 ms y COID fresco en fallback REST para evitar -4116 falso.
    /// Con `barrer_huerfanas`, purga también las órdenes de los símbolos sin posición.
    async fn aplanar_cuenta(&self, barrer_huerfanas: bool) -> Result<(usize, usize), String> {
        if self.is_paper_trading {
            return Ok((0, 0));
        }
        let timestamp = self.get_synced_timestamp();
        // N5 (RV14): durante un 429/418 no sale nada del aplanado (tampoco
        // positionRisk, que lo mira); se devuelve el freno aquí, antes de
        // firmar nada y sin anunciar un respaldo de modo que no se usaría.
        self.check_backoff(timestamp)?;
        let api_secret = self.api_secret.load();

        // Modo de la cuenta (dual=hedge) — determina si se envía positionSide.
        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/positionSide/dual?");
        let payload_start = buf.as_str().len();
        buf.push_str("timestamp=");
        buf.push_u64(timestamp);
        let mut sig_buf = [0u8; 64];
        sign_payload_to_buffer(&buf.as_str()[payload_start..], &api_secret, &mut sig_buf);
        buf.push_str("&signature=");
        buf.push_str(unsafe { std::str::from_utf8_unchecked(&sig_buf) });
        // N5 (CL-179): es una lectura. Por encima del 80 % no se pregunta el
        // modo y se usa el registrado (el mismo respaldo que ante un fallo);
        // positionRisk es crítica y sigue.
        let modo = match self.check_exit_rate_limits(timestamp, Tramo::Lectura) {
            Ok(cupo) => self.get_payload_account(buf.as_str(), &cupo).await,
            Err(e) => Err(e),
        };
        let dual_mode_opt = match modo {
            Ok((limits, mode_body)) => {
                self.update_limits(&limits);
                #[derive(serde::Deserialize)]
                struct ModeResp {
                    #[serde(rename = "dualSidePosition")]
                    dual: bool,
                }
                serde_json::from_str::<ModeResp>(&mode_body)
                    .map(|m| m.dual)
                    .ok()
            }
            Err(e) => {
                println!("⚠️ [FLATTEN] No se pudo leer modo de posición (/fapi/v1/positionSide/dual): {}. Se procederá con failover dinámico.", e);
                None
            }
        };
        if crate::reparto::activo() && dual_mode_opt != Some(true) {
            return Err("REPARTO: aplanado sin confirmación de hedge".into());
        }
        // CL-211 (N52): el modo que el exchange acaba de dar es la verdad
        // local, como en `ensure_hedge_mode` y en el reintento de -4061. Antes
        // sólo lo usaba el cierre del aplanado: el reenvío de X-026
        // (`execute_reduce_only_market_internal`) leía el modo registrado, y
        // si estaba viejo salía en el modo contrario (en hedge, reduceOnly
        // sin positionSide: un -4061 y la posición abierta).
        if let Some(d) = dual_mode_opt {
            self.is_hedge_mode.store(d, Ordering::Relaxed);
        }
        let mut dual = dual_mode_opt.unwrap_or(self.is_hedge_mode.load(Ordering::Relaxed));

        let entries = self.fetch_position_risk().await?;
        let open_positions: Vec<_> = entries.iter().filter(|p| p.is_open()).cloned().collect();
        let mut closed = 0usize;
        let mut cancelled = 0usize;
        let mut unclosed_symbols = Vec::new();
        let mut unpurged_symbols = Vec::new();
        let mut cerrados_con_ordenes = std::collections::BTreeSet::new();

        // 1) Cerrar PRIMERO cada posición abierta.
        for p in &open_positions {
            let is_long = p.is_long();
            let mut position_closed = false;
            let mut ws_tras_cierre = None;

            // WS Execution Routing (Zero-TLS overhead) si está conectado
            if self.ws.is_connected() {
                let api_key = self
                    .client
                    .api_key
                    .load()
                    .to_str()
                    .unwrap_or("")
                    .to_string();
                let coid_ws = uuid::Uuid::now_v7().simple().to_string();
                self.vincular_aplanado(&coid_ws, p);
                let ts_ws = self.get_synced_timestamp();
                if let Err(e) = self.ws.send_order_payload(
                    &api_key,
                    &api_secret,
                    &p.symbol,
                    if is_long { "SELL" } else { "BUY" },
                    if dual {
                        Some(if is_long { "LONG" } else { "SHORT" })
                    } else {
                        None
                    },
                    ORDER_TYPE_MARKET,
                    p.position_amt.abs(),
                    None,
                    None,
                    !dual,
                    &coid_ws,
                    ts_ws,
                ) {
                    println!(
                        "⚠️ [WS-EXECUTOR] Failed to send close position order, falling back to REST: {}",
                        e
                    );
                } else {
                    // F1-029: Ventana de confirmación ampliada a 200ms (20×10ms) para acomodar RTT real
                    for _ in 0..20 {
                        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                        if let Some(order) = self.order_registry.get(&coid_ws) {
                            if order.status.is_active() && order.executed_qty == 0.0 {
                                continue;
                            }
                            let tras = tras_ws_de_cierre(
                                &order,
                                if is_long { "SELL" } else { "BUY" },
                                p.position_amt.abs(),
                            );
                            match tras {
                                TrasCierre::Cerrada => {
                                    position_closed = true;
                                    println!(
                                        "🧹 [FLATTEN] {} cerrada por WS (settlement completo)",
                                        p.symbol
                                    );
                                    break;
                                }
                                TrasCierre::Resnapshot { .. } => {
                                    quantum_arena::protection_health::mark_dirty();
                                    ws_tras_cierre = Some(tras);
                                    println!(
                                        "♻️ [FLATTEN] {} WS con settlement residual/desconocido: reconciliación positionRisk antes de reenviar o purgar",
                                        p.symbol
                                    );
                                    break;
                                }
                                TrasCierre::Abierta => {
                                    quantum_arena::protection_health::mark_dirty();
                                    ws_tras_cierre =
                                        Some(TrasCierre::Resnapshot { reenviar: true });
                                    break;
                                }
                            }
                        }
                    }
                    if !position_closed && ws_tras_cierre.is_none() {
                        println!(
                            "⚠️ [FLATTEN] {} despachada por WS SIN confirmación de ejecución: se reintenta por REST con los fail-safes",
                            p.symbol
                        );
                    }
                }
            }

            if !position_closed {
                let tras_cierre;
                if let Some(tras) = ws_tras_cierre {
                    tras_cierre = tras;
                } else {
                    // Fallback a REST tipado con COID fresco independiente del WS (F1-029: evita duplicado -4116)
                    let ts = self.get_synced_timestamp();
                    let coid_rest = uuid::Uuid::now_v7().simple().to_string();
                    self.vincular_aplanado(&coid_rest, p);
                    let mut buf = ZeroAllocBuffer::new();
                    buf.push_str(self.client.get_base_url());
                    buf.push_str("/fapi/v1/order?");
                    let payload_start = buf.as_str().len();
                    buf.push_str("symbol=");
                    buf.push_str(&p.symbol);
                    buf.push_str("&side=");
                    buf.push_str(if is_long { "SELL" } else { "BUY" });
                    if dual {
                        buf.push_str("&positionSide=");
                        buf.push_str(if is_long { "LONG" } else { "SHORT" });
                        buf.push_str("&type=MARKET&newOrderRespType=RESULT&quantity=");
                    } else {
                        buf.push_str(
                            "&type=MARKET&reduceOnly=true&newOrderRespType=RESULT&quantity=",
                        );
                    }
                    buf.push_f64(p.position_amt.abs());
                    buf.push_str("&newClientOrderId=");
                    buf.push_str(&coid_rest);
                    // CL-213 (N46): el clientOrderId del último cierre enviado, para
                    // consultarlo si su respuesta es AMBIGUOUS.
                    let mut coid_enviado = coid_rest;
                    buf.push_str("&timestamp=");
                    buf.push_u64(ts);
                    let mut sig_buf = [0u8; 64];

                    sign_payload_to_buffer(
                        &buf.as_str()[payload_start..],
                        &api_secret,
                        &mut sig_buf,
                    );
                    buf.push_str("&signature=");
                    buf.push_str(unsafe { std::str::from_utf8_unchecked(&sig_buf) });

                    // N5 (CL-178): el cierre no sale durante un 429/418, y cada
                    // respuesta pasa UNA vez por la política de rate-limit (antes
                    // sus 429 no armaban el cooldown y el barrido seguía enviando).
                    // Un rechazo local no lleva -4061 ni -2022: no reintenta.
                    // CL-179: cupo crítico (sale mientras quepa en el límite).
                    // CL-182: la cabecera se registra con el cupo vivo.
                    let mut close_res = match self.check_exit_rate_limits(
                        self.get_synced_timestamp(),
                        Tramo::Critica(crate::binance_api::COSTE_ORDEN),
                    ) {
                        Ok(cupo) => self
                            .client
                            .execute_order_payload_typed(buf.as_str())
                            .await
                            .map_err(|e| cupo.registrar_fallo(&e))
                            .inspect(|(limits, _)| self.update_limits(limits)),
                        Err(e) => Err(e),
                    };
                    // R3.3 / K-16: Fail-safe retry si el exchange rechaza por discrepancia de modo (-4061)
                    if let Err(ref e) = close_res {
                        if modo_rechazado(e) {
                            if crate::reparto::activo() {
                                return Err(format!(
                                    "REPARTO: modo de cierre rechazado en {}",
                                    p.symbol
                                ));
                            }
                            println!(
                            "⚠️ [FLATTEN] Modo rechazado (-4061) para {}. Conmutando modo (dual={}) y reintentando cierre...",
                            p.symbol, !dual
                        );
                            dual = !dual;
                            self.is_hedge_mode.store(dual, Ordering::SeqCst);
                            let ts_retry = self.get_synced_timestamp();
                            let coid_retry = uuid::Uuid::now_v7().simple().to_string();
                            self.vincular_aplanado(&coid_retry, p);
                            let mut retry_buf = ZeroAllocBuffer::new();
                            retry_buf.push_str(self.client.get_base_url());
                            retry_buf.push_str("/fapi/v1/order?");
                            let retry_payload_start = retry_buf.as_str().len();
                            retry_buf.push_str("symbol=");
                            retry_buf.push_str(&p.symbol);
                            retry_buf.push_str("&side=");
                            retry_buf.push_str(if is_long { "SELL" } else { "BUY" });
                            if dual {
                                retry_buf.push_str("&positionSide=");
                                retry_buf.push_str(if is_long { "LONG" } else { "SHORT" });
                                retry_buf
                                    .push_str("&type=MARKET&newOrderRespType=RESULT&quantity=");
                            } else {
                                retry_buf.push_str("&type=MARKET&reduceOnly=true&newOrderRespType=RESULT&quantity=");
                            }
                            retry_buf.push_f64(p.position_amt.abs());
                            retry_buf.push_str("&newClientOrderId=");
                            retry_buf.push_str(&coid_retry);
                            coid_enviado = coid_retry;
                            retry_buf.push_str("&timestamp=");
                            retry_buf.push_u64(ts_retry);
                            let mut retry_sig_buf = [0u8; 64];
                            sign_payload_to_buffer(
                                &retry_buf.as_str()[retry_payload_start..],
                                &api_secret,
                                &mut retry_sig_buf,
                            );
                            retry_buf.push_str("&signature=");
                            retry_buf
                                .push_str(unsafe { std::str::from_utf8_unchecked(&retry_sig_buf) });

                            close_res = match self.check_exit_rate_limits(
                                self.get_synced_timestamp(),
                                Tramo::Critica(crate::binance_api::COSTE_ORDEN),
                            ) {
                                Ok(cupo) => self
                                    .client
                                    .execute_order_payload_typed(retry_buf.as_str())
                                    .await
                                    .map_err(|e| cupo.registrar_fallo(&e))
                                    .inspect(|(limits, _)| self.update_limits(limits)),
                                Err(e) => Err(e),
                            };
                        }
                    }

                    // CL-212 (N49) y F2A: el brazo Ok no da por cerrado cualquier
                    // ACK 2xx legible. `tras_ack_de_cierre` clasifica el settlement;
                    // `prueba_llenado` queda sólo para el texto de diagnóstico.
                    tras_cierre = match close_res {
                        Ok((_, ack)) => {
                            let now = self.get_synced_timestamp();
                            self.order_registry.apply_ack(&ack, now);
                            let cantidad = p.position_amt.abs();
                            let tras = tras_ack_de_cierre(&ack, cantidad);
                            let sin_reenvio = |reenviar: bool| {
                                if reenviar {
                                    ""
                                } else {
                                    " sin reenvío (la orden sigue viva)"
                                }
                            };
                            match tras {
                            TrasCierre::Cerrada => println!(
                                "🧹 [FLATTEN] {} cerrada {} @ ~{} (status {})",
                                p.symbol, cantidad, ack.avg_price, ack.status
                            ),
                            TrasCierre::Resnapshot { reenviar } if ack.prueba_llenado() => println!(
                                "♻️ [X-026] {} cierre PARCIAL (status {}, executedQty {} de {}): re-snapshot fresco{}",
                                p.symbol,
                                ack.status,
                                ack.executed_qty,
                                cantidad,
                                sin_reenvio(reenviar)
                            ),
                            TrasCierre::Resnapshot { reenviar } => println!(
                                "♻️ [X-026] {} ACK sin llenado (status {}, executedQty {}): re-snapshot fresco{}",
                                p.symbol,
                                ack.status,
                                ack.executed_qty,
                                sin_reenvio(reenviar)
                            ),
                            TrasCierre::Abierta => {}
                        }
                            tras
                        }
                        // CL-213 (N46): un cierre AMBIGUOUS (red, 5xx, 408,
                        // -1006/-1007, ACK ilegible) no prueba nada: antes caía al
                        // brazo final («NO cerrada tras reintento», sin reintento)
                        // con la posición quizá ya plana y sus brackets sin purgar.
                        // Primero se consulta su clientOrderId (contrato F1.2 de
                        // client.rs: consulta, nunca reenvío a ciegas). Aceptada:
                        // el re-snapshot sólo confirma (reenviar sería un cierre de
                        // más con el primero aún en cola). Rechazada o sin
                        // respuesta: X-026 con reenvío. Va antes del brazo de
                        // -2022/-4061: un AMBIGUOUS nunca es un rechazo firme.
                        Err(e) if e.starts_with("AMBIGUOUS") => {
                            let resolucion = self.resolve_via_rest(&p.symbol, &coid_enviado).await;
                            let reenviar = resolucion != OrderResolution::Accepted;
                            println!(
                            "♻️ [X-026] {} cierre AMBIGUOUS ({}): consulta {:?}; re-snapshot fresco{}",
                            p.symbol,
                            e,
                            resolucion,
                            if reenviar { "" } else { " sin reenvío (el cierre fue aceptado)" }
                        );
                            TrasCierre::Resnapshot { reenviar }
                        }
                        Err(e) if e.contains("-2022") || e.contains("-4061") => {
                            println!(
                            "♻️ [X-026] {} -2022: re-snapshot fresco (TP pudo llenar entre snapshot y close)…",
                            p.symbol
                        );
                            TrasCierre::Resnapshot { reenviar: true }
                        }
                        Err(e) => {
                            println!(
                            "🚨 [FLATTEN] {} NO cerrada tras reintento: {} — INTERVENCIÓN MANUAL",
                            p.symbol, e
                        );
                            TrasCierre::Abierta
                        }
                    };
                }

                match tras_cierre {
                    TrasCierre::Cerrada => position_closed = true,
                    TrasCierre::Abierta => {}
                    TrasCierre::Resnapshot { reenviar } => {
                        // X-026 (REHAB-3): ReduceOnly rechazado — un TP llenó (o el
                        // modo cambió) ENTRE el snapshot y el close; o el cierre
                        // no llenó (CL-212).
                        // CL-183: un re-snapshot que no respondió (freno 429/418,
                        // cuota del tramo crítico o red) no es «posición plana»:
                        // antes el Err caía a None, se daba por cerrada y se
                        // purgaban los brackets de una posición quizá viva.
                        // CL-210 (N50): la fila fresca es la de ESTA pierna
                        // (símbolo y positionSide). En hedge positionRisk trae
                        // LONG y SHORT del símbolo: buscando sólo por símbolo, el
                        // re-snapshot podía cerrar la otra pierna, dar ésta por
                        // cerrada y purgar los brackets del símbolo con ella viva
                        // (la clase de CL-12). Se empareja el positionSide y no
                        // `is_long()`: en one-way la fila BOTH cuyo signo cambió
                        // entre las dos lecturas sigue siendo la de esta posición.
                        let fresh = self.fetch_position_risk().await.map(|entries| {
                            entries
                                .into_iter()
                                .find(|e2| e2.misma_pierna(p) && e2.is_open())
                        });
                        match fresh {
                            Ok(Some(f)) if reenviar => {
                                let fq = f.position_amt.abs();
                                let step = match self.get_symbol_filter(&p.symbol).await {
                                    Ok(flt) => flt.step_size,
                                    Err(e) => {
                                        println!(
                                            "⚠️ [X-026] {} sin filtro de precisión ({}): qty fresca sin re-cuantizar (paso 1e-9)",
                                            p.symbol, e
                                        );
                                        1e-9
                                    }
                                };
                                let reenvio = self.execute_reduce_only_market(&p.symbol, f.is_long(), fq, step);
                                let retry = REENVIO_APLANADO.scope(f, reenvio).await;
                                match retry {
                                    Ok(()) => {
                                        position_closed = true;
                                        println!("🧹 [X-026] {} cerrada con qty fresca {}", p.symbol, fq);
                                    }
                                    Err(e3) => println!(
                                        "🚨 [X-026] {} sigue ABIERTA (qty {}) tras re-snapshot+retry: {} — INTERVENCIÓN MANUAL",
                                        p.symbol, fq, e3
                                    ),
                                }
                            }
                            Ok(Some(f)) => println!(
                                "🚨 [X-026] {} sigue ABIERTA (qty {}) con su cierre vivo: ni reenvío (sería un cierre de más) ni purga — INTERVENCIÓN MANUAL",
                                p.symbol,
                                f.position_amt.abs()
                            ),
                            Ok(None) => {
                                position_closed = true; // ya no existe con qty>0: estaba plana
                                println!(
                                    "🧹 [X-026] {} ya plana en el exchange (snapshot fresco)",
                                    p.symbol
                                );
                            }
                            Err(e2) => println!(
                                "🚨 [X-026] {} sin re-snapshot ({}): se trata como ABIERTA y sus brackets no se purgan — INTERVENCIÓN MANUAL",
                                p.symbol, e2
                            ),
                        }
                    }
                }
            }

            if position_closed {
                closed += 1;
                cerrados_con_ordenes.insert(p.symbol.as_str());
            } else {
                // F1-027: Si el cierre falló, NO purgar protección (evitar posición desnuda)
                unclosed_symbols.push(p.symbol.clone());
            }
        }

        // En hedge las dos piernas comparten simbolo; conservar sus brackets si alguna sigue viva.
        for simbolo in cerrados_con_ordenes {
            if unclosed_symbols.iter().any(|abierto| abierto == simbolo) {
                continue;
            }
            let (cantidad, purgada) = self
                .cancel_symbol_orders_and_brackets(simbolo, &api_secret)
                .await;
            cancelled += cantidad;
            if !purgada {
                unpurged_symbols.push(simbolo.to_string());
                quantum_arena::protection_health::mark_dirty();
            }
        }

        if !unpurged_symbols.is_empty() {
            println!(
                "⚠️ [FLATTEN] Purga incompleta en {} símbolos (se marcó protection_health dirty): {:?}",
                unpurged_symbols.len(),
                unpurged_symbols
            );
        }

        if unclosed_symbols.is_empty() && unpurged_symbols.is_empty() {
            if barrer_huerfanas {
                cancelled += self.purgar_ordenes_de_cuenta_plana().await?;
            }
            Ok((cancelled, closed))
        } else {
            Err(format!(
                "FLATTEN_INCOMPLETE: posiciones abiertas={unclosed_symbols:?}, purga pendiente={unpurged_symbols:?}"
            ))
        }
    }

    /// F3.5: one reported income page (PnL, commission, funding, other flows).
    /// This is not complete accounting or a trade-outcome certificate.
    /// `income_types`: empty or exactly one type; the endpoint filter is scalar.
    /// `limit`: 1..=1000, validated rather than silently clamped.
    pub async fn fetch_income(
        &self,
        income_types: &[&str],
        start_ms: u64,
        limit: u32,
    ) -> Result<Vec<crate::order_types::IncomeEntry>, String> {
        // A single page is not a coverage certificate. Keep this API for callers
        // requesting one page; decision consumers use fetch_income_paged/window.
        self.fetch_income_page(
            income_types,
            start_ms,
            self.get_synced_timestamp(),
            1,
            limit,
        )
        .await
    }

    async fn fetch_income_page(
        &self,
        income_types: &[&str],
        start_ms: u64,
        end_ms: u64,
        page: u32,
        limit: u32,
    ) -> Result<Vec<crate::order_types::IncomeEntry>, String> {
        let timestamp = self.get_synced_timestamp();
        let query = crate::income_evidence::income_page_query(
            start_ms,
            end_ms,
            page,
            limit,
            income_types,
            timestamp,
        )
        .map_err(|e| format!("INCOME_QUERY: {e:?}"))?;
        if self.is_paper_trading {
            return Ok(Vec::new());
        }
        let cupo = self.check_exit_rate_limits(timestamp, Tramo::Lectura)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/income?");
        let payload_start = buf.as_str().len();
        buf.push_str(&query);

        let mut sig_buf = [0u8; 64];
        sign_payload_to_buffer(
            &buf.as_str()[payload_start..],
            &self.api_secret.load(),
            &mut sig_buf,
        );
        buf.push_str("&signature=");
        buf.push_str(unsafe { std::str::from_utf8_unchecked(&sig_buf) });

        match self.get_payload_account(buf.as_str(), &cupo).await {
            Ok((limits, body)) => {
                self.update_limits(&limits);
                let legado = serde_json::from_str(&body).map_err(|e| {
                    format!(
                        "INCOME_PARSE: {} body={}",
                        e,
                        crate::order_types::truncate(&body, 200)
                    )
                });
                // DINERO-EXACTO r1 (Anexo F): filas exactas del MISMO body, para la caja
                // del certificado de ciclos (el parseo legado que alimenta el freno sigue
                // igual). Solo con body que el legado acepto: un body rechazado no es
                // evidencia. No es el camino de ordenes: es un cuerpo REST ya descargado.
                if legado.is_ok() {
                    crate::fuente_caja::registrar_body(&body);
                }
                legado
            }
            Err(e) => Err(e),
        }
    }

    /// DINERO-EXACTO r1 (Anexo F): el `walletBalance` del activo de margen con
    /// su TEXTO decimal exacto, para el saldo de borde del certificado de
    /// ciclos. El `Err` exterior es fallo de peticion/schema; el interior, el
    /// importe N/D con su causa. Paper no tiene venue: saldo N/D (fail-closed,
    /// nunca un cero inventado). La lectura legada en f64 no cambia.
    pub async fn fetch_saldo_venue(
        &self,
    ) -> Result<
        Result<crate::importe_venue::ImporteVenue, crate::importe_venue::CausaImporteNd>,
        String,
    > {
        if self.is_paper_trading {
            return Ok(Err(crate::importe_venue::CausaImporteNd::Ausente));
        }
        // DINERO-EXACTO r1e: el texto sale de la MISMA peticion que la lectura
        // legada. `fetch_account_lectura` vuelve a contener la peticion entera
        // (cupo `check_exit_rate_limits` con `Tramo::Lectura`, firma y
        // `get_payload_account`, como exigen las guardas de estructura) y, si
        // el cuerpo llega, sube la generacion del hueco y lo guarda. La
        // generacion se lee ANTES de llamar: si la peticion falla antes de
        // guardar (cupo, firma, red, HTTP) la generacion no avanza y el texto
        // de una lectura periodica anterior NUNCA se toma como saldo; se
        // propaga el error de la lectura o se falla cerrado. Carrera aceptada:
        // si otra lectura concurrente guarda DESPUES de leer la generacion, su
        // cuerpo llego despues del inicio de esta peticion y vale.
        let generacion_antes = self
            .ultimo_texto_cuenta
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0;
        let lectura = self.fetch_account_lectura().await;
        let Some(text) = tomar_texto_si_nuevo(&self.ultimo_texto_cuenta, generacion_antes) else {
            return Err(lectura.err().unwrap_or_else(|| {
                "ACCOUNT_EVIDENCE_INVALID: /fapi/v2/account sin cuerpo".to_string()
            }));
        };
        crate::execution_evidence::parse_saldo_venue(&text)
    }

    /// Bounded numbered traversal with a fixed inclusive interval. A short/empty
    /// page establishes observed exhaustion, not an immutable provider snapshot
    /// or completeness beyond provider retention. Paper is explicitly simulated.
    pub async fn fetch_income_window(
        &self,
        income_types: &[&str],
        start_ms: u64,
        end_ms: u64,
        max_pages: u32,
    ) -> Result<crate::income_evidence::IncomeWindow, String> {
        crate::income_evidence::income_page_query(
            start_ms,
            end_ms,
            1,
            1000,
            income_types,
            self.get_synced_timestamp(),
        )
        .map_err(|e| format!("INCOME_QUERY: {e:?}"))?;
        if max_pages == 0 {
            return Err("INCOME_QUERY: InvalidPageBudget".into());
        }
        if self.is_paper_trading {
            return Ok(crate::income_evidence::IncomeWindow {
                start_ms,
                end_ms,
                pages_read: 0,
                coverage: crate::income_evidence::IncomeCoverage::Simulated,
                entries: Vec::new(),
                quarantined: Vec::new(),
                exact_duplicates_dropped: 0,
                transport_error: None,
            });
        }
        crate::income_evidence::collect_income_window(start_ms, end_ms, max_pages, 1000, |page| {
            self.fetch_income_page(income_types, start_ms, end_ms, page, 1000)
        })
        .await
        .map_err(|e| format!("INCOME_EVIDENCE: {e:?}"))
    }

    /// Compatibility API: never expose budget-truncated, stalled or simulated
    /// evidence as an exhausted real window. Existing suspensions are not cleared.
    pub async fn fetch_income_paged(
        &self,
        income_types: &[&str],
        start_ms: u64,
        max_pages: u32,
    ) -> Result<crate::income_evidence::IngresosAgotados, String> {
        self.fetch_income_paged_hasta(
            income_types,
            start_ms,
            self.get_synced_timestamp(),
            max_pages,
        )
        .await
    }

    /// Paginacion agotada con los dos limites explicitos del ledger.
    pub async fn fetch_income_paged_hasta(
        &self,
        income_types: &[&str],
        start_ms: u64,
        end_ms: u64,
        max_pages: u32,
    ) -> Result<crate::income_evidence::IngresosAgotados, String> {
        // CAPITAL-UNICO V4M (D2): las filas sin identidad nativa viajan aparte.
        self.fetch_income_window(income_types, start_ms, end_ms, max_pages)
            .await?
            .into_ingresos_agotados()
            .map_err(|e| format!("INCOME_EVIDENCE: {e:?}"))
    }

    fn consulta_sin_simbolo(&self, ruta: &str, hora: u64) -> Result<ZeroAllocBuffer, String> {
        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str(ruta);
        buf.push_str("?");
        let inicio = buf.as_str().len();
        buf.push_str("timestamp=");
        buf.push_u64(hora);
        let mut firma = [0u8; 64];
        sign_payload_to_buffer(&buf.as_str()[inicio..], &self.api_secret.load(), &mut firma);
        buf.push_str("&signature=");
        buf.push_str(std::str::from_utf8(&firma).map_err(|e| e.to_string())?);
        if buf.is_overflow() {
            return Err("consulta de cuenta demasiado larga".into());
        }
        Ok(buf)
    }

    pub async fn descargar_tramos(&self) -> Result<quantum_arena::mantenimiento::Tablas, String> {
        if self.is_paper_trading {
            return Ok(Default::default());
        }
        let hora = self.get_synced_timestamp();
        let cupo = self.check_exit_rate_limits(hora, Tramo::Lectura)?;
        let buf = self.consulta_sin_simbolo("/fapi/v1/leverageBracket", hora)?;
        // Una petición para todos los símbolos, sin reintento ni gasto de la reserva crítica.
        let (limits, texto) = self
            .client
            .get_payload_with_timeout(buf.as_str(), Some(std::time::Duration::from_secs(5)))
            .await
            .map_err(|e| cupo.registrar_fallo(&e))?;
        self.update_limits(&limits);
        quantum_arena::mantenimiento::leer(&texto)
    }

    pub async fn posiciones_vigilante(
        &self,
    ) -> Result<Vec<crate::reconciliation::PositionRiskEntry>, String> {
        if self.is_paper_trading {
            return Ok(Vec::new());
        }
        let hora = self.get_synced_timestamp();
        let cupo = self.check_exit_rate_limits(
            hora,
            Tramo::Critica(crate::binance_api::COSTE_POSITION_RISK),
        )?;
        let buf = self.consulta_sin_simbolo("/fapi/v3/positionRisk", hora)?;
        let v3 = match self.get_payload_account(buf.as_str(), &cupo).await {
            Ok((limits, texto)) => {
                self.update_limits(&limits);
                let mut cola = self.cola_adl.lock().unwrap_or_else(|p| p.into_inner());
                cola.leer(&texto, |p, q| {
                    if crate::reparto::del_bot(&p.symbol) {
                        let lado = if p.is_long() { "LONG" } else { "SHORT" };
                        eprintln!("[ADL] {} {lado} sube a {q}/4", p.symbol);
                    }
                })
            }
            Err(e) if crate::freno_temporal::es_freno_temporal(&e) => return Err(e),
            Err(e) => Err(e),
        };
        match v3 {
            Ok(filas) => filas_del_bot(filas, None, |p| &p.symbol),
            // La cola del desapalancamiento es sólo un aviso: si la v3 no sirve, se protege con la v2 de siempre.
            Err(e) => {
                eprintln!("[ADL] la lista v3 no sirve, se lee la v2: {e}");
                self.fetch_position_risk().await
            }
        }
    }

    /// F1.7: GET /fapi/v2/positionRisk — posiciones abiertas según el EXCHANGE.
    /// Fuente de verdad para reconciliación al arranque y periódica.
    pub async fn fetch_position_risk(
        &self,
    ) -> Result<Vec<crate::reconciliation::PositionRiskEntry>, String> {
        if self.is_paper_trading {
            return Ok(Vec::new());
        }
        let timestamp = self.get_synced_timestamp();

        let cupo = self.check_exit_rate_limits(
            timestamp,
            Tramo::Critica(crate::binance_api::COSTE_POSITION_RISK),
        )?;

        let buf = self.consulta_sin_simbolo("/fapi/v2/positionRisk", timestamp)?;
        let res = self.get_payload_account(buf.as_str(), &cupo).await;
        match res {
            Ok((limits, body)) => {
                self.update_limits(&limits);
                let filas: Vec<crate::reconciliation::PositionRiskEntry> =
                    serde_json::from_str(&body).map_err(|e| {
                        format!(
                            "POSITION_RISK_PARSE: {} body={}",
                            e,
                            crate::order_types::truncate(&body, 200)
                        )
                    })?;
                let mut vistas = std::collections::HashMap::new();
                for (i, fila) in filas.iter().enumerate() {
                    if !crate::execution_evidence::registrar_pierna(
                        &mut vistas,
                        &fila.symbol,
                        &fila.position_side,
                        fila.position_amt,
                    ) {
                        return Err(format!("POSITION_RISK_PARSE: pierna inválida en fila {i}"));
                    }
                }
                filas_del_bot(filas, None, |p| &p.symbol)
            }
            Err(e) => Err(e),
        }
    }

    pub fn set_paper_trading(&mut self, is_paper: bool) {
        self.is_paper_trading = is_paper;
    }

    /// B1.2-fix: discriminador REAL de papel-vs-exchange. `is_demo_mode` del
    /// orquestador agrupa papel-local y testnet-live; solo el primero debe
    /// saltarse reconciliación/adopción (en testnet las posiciones son
    /// exposición real con brackets reales que el motor DEBE adoptar).
    #[inline(always)]
    pub fn is_paper_trading(&self) -> bool {
        self.is_paper_trading
    }

    #[inline(always)]
    fn update_limits(&self, limits: &crate::client::BinanceRateLimits) {
        let now_ms = self.get_synced_timestamp();
        self.observar_limites(limits, now_ms);
        // F1-005 (Ola Ω150): sólo reinicia consecutive_429 con el cooldown ya
        // expirado (FrenoExchange::exito, CL-188).
        self.client.freno().exito(now_ms);
    }

    /// N5 (CL-177): registra el uso de una respuesta. Sólo los contadores cuya
    /// cabecera llegó, cada uno con su sello: antes un único sello compartido
    /// renovaba la edad de los tres y la última respuesta en llegar pisaba el
    /// valor aunque fuera más vieja (peticiones concurrentes).
    fn observar_limites(&self, limits: &crate::client::BinanceRateLimits, ahora_ms: u64) {
        use crate::binance_api::{VENTANA_ORDENES_10S_MS, VENTANA_ORDENES_1M_MS, VENTANA_PESO_MS};
        let mut uso = self.uso_exchange_bloqueado();
        if let Some(w) = limits.weight_1m {
            uso.peso_1m.observar(w, ahora_ms, VENTANA_PESO_MS);
        }
        if let Some(o) = limits.orders_10s {
            uso.ordenes_10s
                .observar(o, ahora_ms, VENTANA_ORDENES_10S_MS);
        }
        if let Some(o) = limits.orders_1m {
            uso.ordenes_1m.observar(o, ahora_ms, VENTANA_ORDENES_1M_MS);
        }
    }

    /// Un pánico con el candado tomado no deja estado a medias (cada
    /// `observar` escribe muestras enteras), así que se sigue con el valor.
    fn uso_exchange_bloqueado(&self) -> std::sync::MutexGuard<'_, UsoExchange> {
        self.uso_exchange
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// F1.8: política centralizada ante rate limits de Binance.
    /// - 429: cooldown temporal (Retry-After o 60 s por defecto); al tercer 429
    ///   consecutivo, freno temporal RATE_BRAKE (cooldown + 60 s, M4-C02),
    ///   nunca el kill-switch.
    /// - 418: IP baneada → freno temporal RATE_BRAKE por la ventana del ban
    ///   (300 s por defecto), que caduca solo (M4-C02).
    ///
    /// Antes: un SOLO 429 disparaba el kill-switch permanente — el sistema
    /// quedaba muerto hasta reinicio por un freno transitorio del exchange.
    ///
    /// N20 (CL-188): el estado vive en `FrenoExchange`, compartido con los
    /// clones del cliente; éste sigue siendo el único registro de las
    /// respuestas del ejecutor.
    fn handle_rate_limit_error(&self, e: &str) -> String {
        self.client
            .freno()
            .registrar_en(self.client.get_base_url(), e)
    }

    /// N23 (CL-196): el ÚNICO registro de la respuesta fallida de un envío
    /// firmado. Su cabecera de uso entra en los contadores por
    /// `observar_limites` (no por `update_limits`: un rechazo no reinicia la
    /// racha de 429) y su 429/418, que nunca trae cabecera (`ErrorRest`), arma
    /// el freno. Cada respuesta pasa una sola vez, dentro del brazo que tiene
    /// vivo su cupo (CL-182); antes la cabecera se perdía y cinco sitios
    /// registraban el error después de soltarlo.
    fn registrar_error(&self, e: &crate::client::ErrorRest) -> String {
        self.observar_limites(e.limites(), self.get_synced_timestamp());
        self.handle_rate_limit_error(e)
    }

    /// Lector público del kill-switch (B1.3). Hoy sólo lo lee el fee breaker
    /// del host. El vigilante de protección ya no lo mira (CL-44), y el latch
    /// nunca frena salidas ni protección (ADR-0015). Ver `latch_armado`.
    #[inline(always)]
    /// CAPITAL-UNICO V4M (L-A1H): la orden hija (remanente) ligada a un padre maker, si se envio.
    pub fn hija_del_maker(&self, padre: &str) -> Option<String> {
        self.hijas_maker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(padre)
            .cloned()
    }

    pub fn is_kill_switch_active(&self) -> bool {
        self.latch_armado()
    }

    /// CAPITAL-UNICO V4L (L-F6): suelta el latch PROPIO de este ejecutor sucesor cuando lo heredo
    /// (N58) solo por una causa patrimonial de OTRO ambito (otra cuenta o venue). Lo llama
    /// unicamente `aplanado_inmune::relevar_causa_patrimonial`, bajo el mutex del relevo y despues de
    /// comprobar que ninguna causa global (operador, latencia, X-009) lo armo. El latch de la arena
    /// y las causas globales siguen las reglas de N58.
    pub fn soltar_latch_patrimonial_heredado(&self) {
        self.kill_switch.store(false, Ordering::SeqCst);
    }

    /// KILL1-b: arma el latch propio del ejecutor exclusivamente por latencia
    /// (sin tocar `self.kill_switch`, reservado a causas fijas o patrimoniales).
    pub fn trigger_kill_switch_por_latencia(&self) {
        self.kill_switch_latencia.store(true, Ordering::SeqCst);
    }

    /// KILL1-b: suelta unicamente el latch por latencia de este ejecutor tras
    /// verificacion de recuperacion; nunca suelta `self.kill_switch`.
    pub fn soltar_latch_latencia(&self) {
        self.kill_switch_latencia.store(false, Ordering::SeqCst);
    }

    /// KILL1-b: `true` si este ejecutor tiene armado un latch no perteneciente
    /// a latencia (operador, X-009, patrimonial, shutdown o disparo directo).
    pub fn tiene_latch_fijo_propio(&self) -> bool {
        self.kill_switch.load(Ordering::Acquire)
    }

    fn tiene_latch_no_latencia(&self) -> bool {
        self.kill_switch.load(Ordering::Acquire)
            || self.arena.load_full().is_some_and(|arena| {
                arena.kill_switch_active.load(Ordering::Acquire)
                    && (!arena.latch_latencia.load(Ordering::Acquire)
                        || arena.latch_global_fijo.load(Ordering::Acquire)
                        || arena.latch_degradacion.load(Ordering::Acquire)
                        || arena.latch_capital_cero.load(Ordering::Acquire)
                        || arena.latch_patrimonial.load(Ordering::Acquire) != 0)
            })
    }

    fn tiene_latch_latencia(&self) -> bool {
        self.kill_switch_latencia.load(Ordering::Acquire)
            || self
                .arena
                .load_full()
                .is_some_and(|arena| arena.latch_latencia.load(Ordering::Acquire))
    }

    /// N58: el latch que frena las entradas. Es el de este ejecutor o el de su
    /// arena (`GlobalArena::kill_switch_active`), leído en cada consulta. Así un
    /// latch que la arena recibe después de construir el ejecutor también lo
    /// frena: el sistema inmune durante un cambio en caliente, el núcleo con el
    /// capital agotado o la degradación del demonio de evolución. Ninguno se
    /// desarma hasta reiniciar (salvo `kill_switch_latencia` bajo KILL1-b en demo).
    #[inline(always)]
    fn latch_armado(&self) -> bool {
        self.kill_switch.load(Ordering::Relaxed)
            || self.kill_switch_latencia.load(Ordering::Relaxed)
            || self
                .arena
                .load_full()
                .is_some_and(|arena| arena.kill_switch_active.load(Ordering::Acquire))
    }

    #[inline(always)]
    fn check_rate_limits(&self, timestamp_ms: u64) -> Result<Cupo<'_>, String> {
        if self.latch_armado() {
            return Err("KILL SWITCH ACTIVE. Execution blocked.".to_string());
        }
        let cupo = self.check_exit_rate_limits(timestamp_ms, Tramo::Lectura)?;

        // F1-030: Límite local de aceleración aplicado ÚNICAMENTE a la entrada
        // de órdenes nuevas (riesgo creciente), derivado de la capacidad de órdenes
        // del exchange (300 órdenes/10s ≈ 30 ops/s). Las cancelaciones, lecturas y
        // cierres reduce-only nunca son vetadas por este literal local.
        let current_sec = timestamp_ms / 1000;
        let last_reset = self.last_reset_timestamp.load(Ordering::Relaxed);

        if current_sec > last_reset {
            self.last_reset_timestamp
                .store(current_sec, Ordering::Relaxed);
            self.rate_limit_counter.store(1, Ordering::Relaxed);
        } else {
            let ops = self.rate_limit_counter.fetch_add(1, Ordering::Relaxed);
            if ops > 25 {
                return Err("LOCAL RATE LIMIT EXCEEDED. Throttling execution.".to_string());
            }
        }
        Ok(cupo)
    }

    /// N5 (CL-178): los dos frenos que ya puso el exchange, sin cuota. Ninguna
    /// petición que lo consulte (directamente o por `check_exit_rate_limits`)
    /// sale mientras duran, salidas incluidas: Binance pide no enviar durante
    /// el Retry-After de un 429, y seguir enviando acumula 429 hasta el freno
    /// escalado (3 consecutivos) o el ban de IP (418). Las rutas sin ejecutor
    /// lo miran en el cliente: la hora del NTP y el listenKey, que además lo
    /// arman con su 429/418 (CL-189), y la cancelación de la pierna hermana del
    /// user-data stream, que sólo lo mira (CL-190; el resto es la fila N27 del
    /// censo C-F7b). Todo llamador de `get_payload_account` frena antes de
    /// llamarla (CL-187).
    fn check_backoff(&self, timestamp_ms: u64) -> Result<(), String> {
        // N20 (CL-188): el freno de `FrenoExchange` (RATE_BRAKE de M4-C02 y el
        // cooldown post-429 de F1.8), el mismo que ven los clones del cliente.
        self.client
            .freno()
            .comprobar_en(self.client.get_base_url(), timestamp_ms)
    }

    /// CL-3 — EL KILL-SWITCH BLOQUEA LO QUE AUMENTA EL RIESGO, NO LAS SALIDAS.
    ///
    /// F1-030: Presupuestos separados. Las cancelaciones, lecturas y cierres reduce-only
    /// NUNCA se bloquean por un literal local de ops/s. Se rigen por los frenos reales
    /// del exchange (RATE_BRAKE, 429 cooldown) y por la cuota vigente que reporta Binance
    /// (como máximo 2400 de peso/min, 300 órdenes/10 s y 1200/min). Con las críticas
    /// en vuelo, las lecturas frenan por encima del 80 % y las críticas al límite.
    /// Devuelve el cupo de la petición, que el llamador suelta tras la respuesta.
    fn check_exit_rate_limits(&self, timestamp_ms: u64, tramo: Tramo) -> Result<Cupo<'_>, String> {
        self.check_backoff(timestamp_ms)?;
        let mut uso_exchange = self.uso_exchange_bloqueado();
        self.regla_de_cuota(
            &mut uso_exchange,
            timestamp_ms,
            tramo,
            crate::binance_api::CosteBinance::NULO,
        )?;
        // Una crítica admitida entra en el libro de las que están en vuelo
        // hasta que suelte su cupo; una lectura lleva coste nulo.
        if let Tramo::Critica(coste) = tramo {
            for (pendiente, coste) in uso_exchange.en_vuelo.iter_mut().zip(contadores(coste)) {
                *pendiente = pendiente.saturating_add(coste);
            }
        }
        drop(uso_exchange);
        Ok(Cupo { ex: self, tramo })
    }

    /// La regla de admisión de `tramo` con el uso vigente, sin reservar
    /// (N5, CL-179). N24 (CL-200): `propio` es lo que la petición ya tiene en
    /// vuelo, su propia plaza cuando se readmite para un reintento
    /// (`Cupo::readmitir`), que no cuenta contra ella misma; una admisión
    /// nueva pasa `CosteBinance::NULO`.
    fn regla_de_cuota(
        &self,
        uso_exchange: &mut UsoExchange,
        timestamp_ms: u64,
        tramo: Tramo,
        propio: crate::binance_api::CosteBinance,
    ) -> Result<(), String> {
        use crate::binance_api::{VENTANA_ORDENES_10S_MS, VENTANA_ORDENES_1M_MS, VENTANA_PESO_MS};
        let limite = uso_exchange.topes;
        const CONTADOR: [&str; 3] = ["WEIGHT", "ORDERS_10S", "ORDERS_1M"];

        // LG-3: el uso que reporta una cabecera vale sólo dentro de su ventana
        // del exchange (1 min / 10 s). Sin caducidad, una cabecera alta
        // bloqueaba toda petición nueva —también salidas y cancelaciones—
        // antes de enviarla, nunca llegaba la respuesta que la refrescara y el
        // bloqueo era permanente. N5 (CL-177): cada contador con su sello y sin
        // bajar dentro de su ventana por una respuesta tardía.
        let uso = [
            uso_exchange.peso_1m.vigente(timestamp_ms, VENTANA_PESO_MS),
            uso_exchange
                .ordenes_10s
                .vigente(timestamp_ms, VENTANA_ORDENES_10S_MS),
            uso_exchange
                .ordenes_1m
                .vigente(timestamp_ms, VENTANA_ORDENES_1M_MS),
        ];
        // N24 (CL-201): lo que salió sin respuesta cuenta como usado. Los
        // textos lo nombran sólo cuando lo hay.
        let perdido = uso_exchange.sin_respuesta.vigente(timestamp_ms);
        let nota = |k: usize| {
            if perdido[k] == 0 {
                String::new()
            } else {
                format!(" ({} sin respuesta)", perdido[k])
            }
        };

        match tramo {
            Tramo::Lectura => {
                // F1.8: HEADROOM 80% — los contadores de Binance llegan POR RESPUESTA;
                // frenar al 100% ya es tarde (requests en vuelo cruzan el límite).
                // N5 (CL-179): es el techo de entradas y lecturas, y la franja que deja
                // es la reserva del tramo crítico. El 0,8 es el valor heredado, no
                // derivado: la cota del tráfico crítico por ventana está en el censo (N5).
                const HEADROOM: f64 = 0.8;
                for k in 0..3 {
                    let usado = uso[k]
                        .saturating_add(perdido[k])
                        .saturating_add(uso_exchange.en_vuelo[k]);
                    if usado as f64 > limite[k] as f64 * HEADROOM {
                        return Err(format!(
                            "RATE_LIMIT_HEADROOM_{}: {}/{}{}",
                            CONTADOR[k],
                            usado,
                            limite[k],
                            nota(k)
                        ));
                    }
                }
                Ok(())
            }
            Tramo::Critica(coste) => {
                // La regla del exchange (rechaza si usado + coste > límite), con
                // las críticas admitidas y sin respuesta contadas como usadas.
                // CL-181: en un contador donde la petición no gasta (c = 0) sólo
                // la rechaza un uso ya por encima del límite; lo que está en
                // vuelo no le quita un hueco que no ocupa. N24 (CL-201): lo
                // perdido tampoco, porque puede estar ya en la cabecera (la
                // suma sobreestima) y no debe frenar un cierre de peso 0.
                let c = contadores(coste);
                let p = contadores(propio);
                for k in 0..3 {
                    let (usado, pendiente) = if c[k] == 0 {
                        (uso[k], 0)
                    } else {
                        (
                            uso[k].saturating_add(perdido[k]),
                            uso_exchange.en_vuelo[k].saturating_sub(p[k]),
                        )
                    };
                    let total = usado.saturating_add(pendiente).saturating_add(c[k]);
                    if total > limite[k] {
                        return Err(format!(
                            "RATE_LIMIT_EXHAUSTED_{}: {} usado + {} en vuelo + {} > {}{}",
                            CONTADOR[k],
                            usado,
                            pendiente,
                            c[k],
                            limite[k],
                            if c[k] == 0 { String::new() } else { nota(k) }
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    /// Redondea la cantidad a los decimales permitidos (step_size).
    #[inline(always)]
    pub fn round_to_step_size(quantity: f64, step_size: f64) -> f64 {
        // D-629: un paso inválido devuelve 0, que todos los llamadores tratan
        // como «volumen 0» y abortan. Antes devolvía la cantidad sin redondear
        // (paso ≤ 0) o NaN (paso NaN), y ambas llegaban al exchange.
        if !step_size.is_finite() || step_size <= 0.0 || !quantity.is_finite() {
            return 0.0;
        }
        let inv = exact_inverse(step_size);
        snap_floor(quantity * inv) / inv
    }

    /// Contrastar el grid decimal con los dos redondeos que hará execute_ioc_order.
    /// Nunca aumentar el pedido para alcanzar un mínimo.
    pub fn ioc_coincide_con_filtro(
        filtro: SymbolFilter,
        cantidad: f64,
        precio_crudo: f64,
        limite: f64,
        largo: bool,
    ) -> bool {
        if ![filtro.min_notional, filtro.min_qty]
            .iter()
            .all(|m| m.is_finite() && *m > 0.0)
        {
            return false;
        }
        let rejilla = crate::fixed_filter::BinanceFixedFilter::with_limits(
            filtro.tick_size,
            filtro.step_size,
            filtro.tick_size,
            f64::MAX,
            filtro.min_qty,
            f64::MAX,
            filtro.min_notional,
        );
        let Ok(orden) = rejilla.validate_and_quantize(precio_crudo, cantidad, !largo) else {
            return false;
        };
        orden.price == limite
            && orden.price == Self::round_price_to_tick(limite, filtro.tick_size, !largo)
            && orden.qty == Self::round_to_step_size(cantidad, filtro.step_size)
    }

    // FIX #738: Redondeo direccional de precio: ceil para SELL, floor para BUY
    #[inline(always)]
    pub fn round_price_to_tick(price: f64, tick_size: f64, is_sell: bool) -> f64 {
        if !tick_size.is_finite() || tick_size <= 0.0 || !price.is_finite() {
            return 0.0;
        }
        let inv = exact_inverse(tick_size);
        let scaled = price * inv;
        if is_sell {
            snap_ceil(scaled) / inv
        } else {
            snap_floor(scaled) / inv
        }
    }

    /// D-630 (DÉCIMA OLA): redondeo de un STOP de protección.
    ///
    /// Un stop redondeado hacia la entrada queda más ajustado que la distancia
    /// mínima que calcula `risk-engine::tp_sl` —el piso anti-difusivo— y la
    /// posición sale por ruido. Se redondea ALEJÁNDOSE de la entrada: hacia
    /// abajo en un largo, hacia arriba en un corto.
    #[inline(always)]
    pub fn round_stop_away_from_entry(price: f64, tick_size: f64, position_is_long: bool) -> f64 {
        Self::round_price_to_tick(price, tick_size, !position_is_long)
    }

    /// Redondeo de un OBJETIVO, también alejándose de la entrada (hacia arriba
    /// en un largo, hacia abajo en un corto): así el ratio beneficio/riesgo
    /// aplicado nunca queda por debajo del que exige la fricción (D-636).
    #[inline(always)]
    fn round_target_away_from_entry(price: f64, tick_size: f64, position_is_long: bool) -> f64 {
        Self::round_price_to_tick(price, tick_size, position_is_long)
    }

    /// Toma la orden validada por el Risk Engine, calcula el lote de cripto exacto
    /// basado en el precio actual, y construye el payload firmado para enviar a la API.
    pub fn build_payload(
        &self,
        order: &ValidatedOrder,
        symbol: &str,
        current_price: f64,
        step_size: f64,
        tick_size: f64,
    ) -> Option<ExecutionPayload> {
        if !order.volume_usd.is_finite()
            || order.volume_usd <= 0.0
            || !current_price.is_finite()
            || current_price <= 0.0
            || (order.maker_only && (!tick_size.is_finite() || tick_size <= 0.0))
            || !step_size.is_finite()
            || step_size <= 0.0
            || order
                .integer_leverage()
                .filter(|&l| l <= crate::binance_api::MAX_INITIAL_LEVERAGE)
                .is_none()
        {
            return None;
        }

        // Cantidad exacta calculada a partir del margen asignado y el apalancamiento aprobado
        let notional = order.volume_usd * order.leverage;
        if !notional.is_finite() || notional <= 0.0 {
            return None;
        }
        let raw_quantity = notional / current_price;
        if !raw_quantity.is_finite() || raw_quantity <= 0.0 {
            return None;
        }
        let final_quantity = Self::round_to_step_size(raw_quantity, step_size);

        if !final_quantity.is_finite() || final_quantity <= 0.0 {
            return None;
        }

        let side = match order.signal {
            SignalType::Long => SIDE_BUY,
            SignalType::Short => SIDE_SELL,
            SignalType::Flat => return None,
        };

        let arena_guard = self.arena.load_full();
        let timestamp = current_synced_timestamp_ms(arena_guard.as_deref());
        drop(arena_guard);

        // F1.2: identificador idempotente — toda orden lleva newClientOrderId.
        let client_order_id = uuid::Uuid::now_v7().simple().to_string();

        // FASE 19 + F1.4: Órdenes Institucionales y Evasión de Taker Fees.
        // El maker (POST_ONLY) exige timeInForce=GTX Y price en el MISMO query
        // que se firma y se envía. Precio redondeado al tickSize REAL del símbolo
        // (nunca un {:.4} fijo que viola el filtro PRICE_FILTER).
        let (order_type, time_in_force, extra_params) = if order.maker_only {
            let is_sell = side == SIDE_SELL;
            // FIX #791: Offset pasivo seguro para Post-Only (GTX).
            // Si colocamos una orden al precio actual exacto, Binance la rechaza con -5022.
            // Para ser Maker pasivo: BUY debe estar al menos 1 tick por debajo del ask actual,
            // y SELL debe estar al menos 1 tick por encima del bid actual.
            // D-628: unirse al mejor nivel propio (medio tick desde el mid), no
            // quedar un nivel por detrás.
            let final_price = passive_join_price(current_price, tick_size, is_sell);
            // The minimum-tick fallback must not move a BUY above its reference.
            // This checks quote geometry, not passivity against a live book.
            if !final_price.is_finite()
                || final_price <= 0.0
                || (!is_sell && final_price > current_price)
                || (is_sell && final_price < current_price)
            {
                return None;
            }
            let price_dec = crate::fixed_filter::try_count_decimals(tick_size);
            let price_str = price_dec.and_then(|dec| {
                let s = crate::fixed_filter::format_decimal(final_price, dec);
                if !s.is_empty() {
                    Some(s)
                } else {
                    None
                }
            });
            let price_param = if let Some(ref s) = price_str {
                format!("&timeInForce=GTX&price={}", s.as_str())
            } else {
                format!("&timeInForce=GTX&price={}", final_price)
            };
            (
                ORDER_TYPE_LIMIT,
                crate::binance_api::TIME_IN_FORCE_GTX,
                price_param,
            )
        } else {
            (ORDER_TYPE_MARKET, TIME_IN_FORCE_IOC, String::new())
        };

        // D-171: Respetar is_hedge_mode. En One-Way mode, positionSide NO debe enviarse.
        let is_hedge = self.is_hedge_mode.load(Ordering::Relaxed);
        let pos_side_param = if is_hedge {
            if side == SIDE_BUY {
                "&positionSide=LONG"
            } else {
                "&positionSide=SHORT"
            }
        } else {
            ""
        };

        // Cuantización de cantidad exacta en stack ASCII sin residuos float (-1111)
        let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
        let qty_str = qty_dec.and_then(|dec| {
            let s = crate::fixed_filter::format_decimal(final_quantity, dec);
            if !s.is_empty() {
                Some(s)
            } else {
                None
            }
        });
        let qty_param = if let Some(ref s) = qty_str {
            s.as_str().to_string()
        } else {
            final_quantity.to_string()
        };

        // F1.4: query EXACTA que se firma = query EXACTA que se envía.
        let signed_query = format!(
            "symbol={}&side={}{}&type={}&quantity={}{}&newClientOrderId={}&timestamp={}",
            symbol,
            side,
            pos_side_param,
            order_type,
            qty_param,
            extra_params,
            client_order_id,
            timestamp
        );

        // Firmar
        let mut sig_buf = [0u8; 64];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(&signed_query, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) }.to_string();

        Some(ExecutionPayload {
            symbol: symbol.to_string(),
            side: side.to_string(),
            quantity: final_quantity,
            order_type: order_type.to_string(),
            time_in_force: time_in_force.to_string(),
            position_side: if is_hedge {
                if side == SIDE_BUY {
                    "LONG".to_string()
                } else {
                    "SHORT".to_string()
                }
            } else {
                "BOTH".to_string()
            },
            price: if order.maker_only {
                let is_sell = side == SIDE_SELL;
                Some(passive_join_price(current_price, tick_size, is_sell))
            } else {
                None
            },
            reduce_only: false,
            signed_query,
            client_order_id,
            signature,
            timestamp,
        })
    }

    /// GET de clase CUENTA (positionRisk, account, income, commission):
    /// respuestas que escalan con el tamaño de la cuenta y NO pertenecen a
    /// la ruta de órdenes. El timeout HFT global (1.2s) las mataba a
    /// intermitencia. Presupuesto de 5s + 1 reintento, también ante un 2xx
    /// cuyo cuerpo no se pudo leer (N40, CL-203). La ruta de órdenes sigue
    /// con el presupuesto global: ahí la latencia es parte del contrato.
    ///
    /// `cupo` es el de la lectura, que su llamador pidió antes de firmar
    /// (CL-187): el reintento sale con él (N24, CL-200).
    async fn get_payload_account(
        &self,
        url: &str,
        cupo: &Cupo<'_>,
    ) -> Result<(crate::client::BinanceRateLimits, String), String> {
        // N23 (CL-196): cada respuesta pasa una vez por `registrar_error`,
        // también la primera cuando hay reintento (antes su cabecera se perdía).
        let mut res = self
            .client
            .get_payload_with_timeout(url, Some(std::time::Duration::from_secs(5)))
            .await
            .map_err(|e| cupo.registrar_fallo(&e));
        if let Err(ref e) = res {
            if !e.starts_with("HTTP_429_RATE_LIMITED") && !e.starts_with("HTTP_418_IP_BANNED") {
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                // N5 (CL-178): otra petición pudo recibir un 429/418 durante
                // la espera; entonces el reintento no sale y vuelve el error
                // de la primera. N24 (CL-200): el reintento es otra petición
                // al exchange y se readmite en su tramo con el uso de ahora,
                // que ya lleva la cabecera de la primera respuesta (CL-196);
                // antes sólo miraba el freno y salía en la franja del 80 % o
                // sin hueco crítico. Su plaza sigue siendo la de la primera.
                let ahora = self.get_synced_timestamp();
                if cupo.readmitir(ahora).is_ok() {
                    // N41 b (CL-204): firmado de nuevo con la hora de ahora.
                    let refirmada = self.refirmar(url, ahora);
                    res = self
                        .client
                        .get_payload_with_timeout(
                            refirmada.as_deref().unwrap_or(url),
                            Some(std::time::Duration::from_secs(5)),
                        )
                        .await
                        .map_err(|e| cupo.registrar_fallo(&e));
                }
            }
        }
        res
    }

    /// CARTERA-1 (F1 sombra): lectura pública de `GET /fapi/v1/assetIndex`,
    /// el índice de colateral del Multi-Assets Mode. Mismo patrón, firma y
    /// manejo de errores que la lectura de cuenta (`fetch_account_lectura`):
    /// sello de reloj sincronizado, cupo del tramo `Lectura`, URL armada en
    /// `ZeroAllocBuffer`, firma HMAC y `get_payload_account` con su
    /// reintento readmitido. NO se llama desde ningún camino de decisión:
    /// en F1 es sombra y CARTERA-2 lo cablea. Devuelve las filas parseadas
    /// (`crate::colateral_index::PrecioColateral`); el catálogo con sus
    /// ventanas de frescura lo arma quien lo consuma.
    pub async fn obtener_asset_index(
        &self,
    ) -> Result<Vec<crate::colateral_index::PrecioColateral>, String> {
        let timestamp = self.get_synced_timestamp();

        let cupo = self.check_exit_rate_limits(timestamp, Tramo::Lectura)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/assetIndex?");
        let payload_start = buf.as_str().len();

        buf.push_str("timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        // La firma HMAC son 64 dígitos hex ASCII: UTF-8 válido siempre; si
        // aun así fallara, es error de firma, no un pánico (RB-P1).
        let signature =
            std::str::from_utf8(&sig_buf).map_err(|_| "firma HMAC no UTF-8".to_string())?;
        buf.push_str("&signature=");
        buf.push_str(signature);

        match self.get_payload_account(buf.as_str(), &cupo).await {
            Ok((limits, text)) => {
                self.update_limits(&limits);
                crate::colateral_index::parsear_asset_index_rest(&text)
                    .map_err(|e| format!("{e}. Response /fapi/v1/assetIndex: {text}"))
            }
            Err(e) => Err(e),
        }
    }

    async fn fetch_account_texto(&self) -> Result<(String, std::time::Instant), String> {
        let timestamp = self.get_synced_timestamp();

        let cupo = self.check_exit_rate_limits(timestamp, Tramo::Lectura)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v2/account?");
        let payload_start = buf.as_str().len();

        buf.push_str("timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = buf
            .as_str()
            .get(payload_start..)
            .ok_or("ACCOUNT_PAYLOAD_INVALIDO")?;
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = std::str::from_utf8(&sig_buf).map_err(|e| e.to_string())?;
        buf.push_str("&signature=");
        buf.push_str(signature);

        match self.get_payload_account(buf.as_str(), &cupo).await {
            Ok((limits, text)) => {
                let recibido = std::time::Instant::now();
                self.update_limits(&limits);
                // DINERO-EXACTO r1e: cada respuesta que llega sube la
                // generacion y guarda el cuerpo crudo para el saldo exacto
                // del certificado. `fetch_saldo_venue` llama a esta misma
                // lectura y toma este texto solo si la generacion avanzo:
                // una sola peticion al venue y nunca un cuerpo viejo.
                {
                    let mut slot = self
                        .ultimo_texto_cuenta
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    slot.0 = slot.0.wrapping_add(1);
                    slot.1 = text.clone();
                }

                Ok((text, recibido))
            }
            Err(e) => Err(e),
        }
    }

    /// Diferencia una consulta sin cuerpo de una respuesta recibida pero inelegible.
    pub async fn fetch_account_uso_cartera(
        &self,
    ) -> Result<crate::execution_evidence::CuentaUsoCartera, ErrorCuentaUso> {
        let (texto, _) = self
            .fetch_account_texto()
            .await
            .map_err(ErrorCuentaUso::SinCuerpo)?;
        crate::execution_evidence::parse_account_cartera_uso(&texto).map_err(ErrorCuentaUso::Cuerpo)
    }

    /// Una respuesta de cuenta de la que salen ambas lecturas.
    pub async fn fetch_account_cartera_completa(
        &self,
    ) -> Result<
        (
            crate::puente_cuenta::LecturaCuenta,
            Option<crate::execution_evidence::CuentaCartera>,
        ),
        String,
    > {
        self.fetch_account_cartera_con_recepcion()
            .await
            .map(|(lectura, cartera, _)| (lectura, cartera))
    }

    /// Devuelve el sello monotónico de la entrega que produjo ambas lecturas.
    pub async fn fetch_account_cartera_con_recepcion(
        &self,
    ) -> Result<
        (
            crate::puente_cuenta::LecturaCuenta,
            Option<crate::execution_evidence::CuentaCartera>,
            std::time::Instant,
        ),
        String,
    > {
        let (texto, recibido) = self.fetch_account_texto().await?;
        let operativa = Self::parsear_lectura_cuenta(&texto)?;
        let cartera = crate::execution_evidence::parse_account_cartera(&texto).ok();
        Ok((operativa, cartera, recibido))
    }

    /// Lectura de cartera sólo para comparar en la sombra F1: sin lectura operativa ni avisos.
    pub async fn fetch_account_cartera_sombra(
        &self,
    ) -> Result<(crate::execution_evidence::CuentaCartera, std::time::Instant), String> {
        let (texto, recibido) = self.fetch_account_texto().await?;
        crate::execution_evidence::parse_account_cartera(&texto)
            .map(|cartera| (cartera, recibido))
            .map_err(|e| e.to_string())
    }

    fn parsear_lectura_cuenta(text: &str) -> Result<crate::puente_cuenta::LecturaCuenta, String> {
        crate::execution_evidence::parse_account_lectura(text)
            .map(|(c, lectura)| {
                let aviso = c.aviso();
                if let Some(a) = &aviso {
                    println!("⚠️ {a}");
                }
                crate::execution_evidence::publicar_aviso_capital(aviso);
                lectura
            })
            .map_err(|e| format!("{e}. Response /fapi/v2/account: {text}"))
    }

    /// N41 b (CL-204): la URL firmada `url` con `timestamp` = `ahora` y su
    /// firma nueva. El reintento de get_payload_account salía con la misma
    /// URL: tras un plazo de 5 s agotado, su hora ya había pasado el
    /// recvWindow (5 s por defecto; ninguna petición manda otro), y el
    /// exchange la rechazaba con -1021, que tapaba la causa (como la D-02 de
    /// los reintentos de pierna). None si la URL no trae un `timestamp=` de
    /// cifras y una firma al final; entonces sale la misma, como antes.
    fn refirmar(&self, url: &str, ahora: u64) -> Option<String> {
        let inicio = url.find('?')? + 1;
        let fin = url.rfind("&signature=")?;
        if url.get(fin + "&signature=".len()..)?.contains(['&', '#']) {
            return None;
        }
        let consulta = url.get(inicio..fin)?;
        let mut hallada = false;
        let partes: Vec<String> = consulta
            .split('&')
            .map(|p| match p.strip_prefix("timestamp=") {
                Some(cifras)
                    if !hallada
                        && !cifras.is_empty()
                        && cifras.bytes().all(|b| b.is_ascii_digit()) =>
                {
                    hallada = true;
                    format!("timestamp={ahora}")
                }
                _ => p.to_string(),
            })
            .collect();
        if !hallada {
            return None;
        }
        let consulta = partes.join("&");
        let mut firma = [0u8; 64];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(&consulta, &api_secret, &mut firma);
        let firma = std::str::from_utf8(&firma).ok()?;
        Some(format!(
            "{}{}&signature={}",
            url.get(..inicio)?,
            consulta,
            firma
        ))
    }

    pub async fn fetch_all_symbol_filters(
        &self,
    ) -> Result<std::collections::HashMap<String, SymbolFilter>, String> {
        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/exchangeInfo");
        self.descargar_filtros(buf.as_str()).await
    }

    /// La descarga de exchangeInfo desde `url` (RV19-T: separada de la
    /// elección del entorno para probarla contra un servidor local). Su error
    /// sale tal cual: `get_symbol_filter` lo clasifica con `descarga_frenada`.
    async fn descargar_filtros(
        &self,
        url: &str,
    ) -> Result<std::collections::HashMap<String, SymbolFilter>, String> {
        // exchangeInfo pesa MBs: el timeout HFT global (1.2s) lo mata
        // intermitentemente. Presupuesto dedicado + 1 reintento.
        // N20 (CL-184): ni la descarga ni su reintento salen dentro del
        // Retry-After de un 429 ni del freno (3×429 o 418). Sólo el freno,
        // sin el 80 %: los cierres necesitan los filtros.
        self.check_backoff(self.get_synced_timestamp())?;
        // N33 (CL-197): tras una descarga fallida fuera del freno no sale otra
        // durante el TTL de la caché negativa. Sin un exchangeInfo guardado,
        // cada símbolo que no estaba en caché la repetía (hasta unos 20 s con
        // una red lenta), también los del registro, que el paso 4 de
        // `get_symbol_filter` sirve igual sin descarga.
        let espera = *self.espera_exchange_info_bloqueada();
        if espera.is_some_and(|hasta| std::time::Instant::now() < hasta) {
            return Err(format!(
                "EXCHANGE_INFO_EN_ESPERA: la descarga anterior falló hace menos de {} s",
                TTL_CACHE_NEGATIVA.as_secs()
            ));
        }
        // N23 (CL-196): como en get_payload_account, cada respuesta pasa una
        // vez por `registrar_error`.
        let mut res = self
            .client
            .get_payload_with_timeout(url, Some(std::time::Duration::from_secs(10)))
            .await
            .map_err(|e| self.registrar_error(&e));
        if let Err(ref e) = res {
            if !e.starts_with("HTTP_429_RATE_LIMITED") && !e.starts_with("HTTP_418_IP_BANNED") {
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                // Como el reintento de get_payload_account (CL-178).
                if self.check_backoff(self.get_synced_timestamp()).is_ok() {
                    res = self
                        .client
                        .get_payload_with_timeout(url, Some(std::time::Duration::from_secs(10)))
                        .await
                        .map_err(|e| self.registrar_error(&e));
                }
            }
        }
        let resultado = match res {
            Ok((limits, text)) => {
                self.update_limits(&limits);
                self.filtros_de_exchange_info(&text)
            }
            Err(e) => Err(e),
        };
        if let Err(e) = &resultado {
            if !Self::descarga_frenada(e) {
                *self.espera_exchange_info_bloqueada() =
                    Some(std::time::Instant::now() + TTL_CACHE_NEGATIVA);
            }
        }
        resultado
    }

    /// Como `uso_exchange_bloqueado`: un `Option<Instant>` no queda a medias.
    fn espera_exchange_info_bloqueada(
        &self,
    ) -> std::sync::MutexGuard<'_, Option<std::time::Instant>> {
        self.espera_exchange_info
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// N20 (CL-185): los filtros de una respuesta de exchangeInfo. Una que no
    /// trae ninguno utilizable (JSON roto, sin `symbols` o sin un solo
    /// símbolo con paso y tick; un 2xx ilegible ya es un error del cliente
    /// desde CL-203) es un error: antes era un mapa vacío
    /// que get_symbol_filter guardaba encima de la caché buena, y cada símbolo
    /// volvía a descargar exchangeInfo.
    fn filtros_de_exchange_info(
        &self,
        texto: &str,
    ) -> Result<std::collections::HashMap<String, SymbolFilter>, String> {
        let json: serde_json::Value = serde_json::from_str(texto).unwrap_or_default();
        if let Some(filas) = json["symbols"].as_array() {
            // Antes que los filtros: un contrato sin paso o sin tick también tiene fecha.
            quantum_arena::symbol_registry::publicar_entregas(
                self.client.is_testnet.load(Ordering::Relaxed),
                filas
                    .iter()
                    .filter_map(|f| Some((f["symbol"].as_str()?, f["deliveryDate"].as_u64()))),
            );
        }
        if let Ok(lectura) = LimitesExchange::desde_json(&json) {
            // Con el mismo candado que la admisión. Una descarga tardía nunca eleva un tope.
            let mut uso = self.uso_exchange_bloqueado();
            for (tope, publicado) in uso.topes.iter_mut().zip(lectura.limites.como_arreglo()) {
                *tope = (*tope).min(publicado.limite);
            }
        }
        let map = Self::filtros_con_minimo_local(&json, |simbolo| {
            quantum_arena::symbol_registry::try_index(simbolo)
                .and_then(quantum_arena::symbol_registry::try_spec)
                .map(|spec| spec.min_notional)
        });
        if map.is_empty() {
            return Err(format!(
                "EXCHANGE_INFO_SIN_FILTROS: {}",
                crate::order_types::truncate(texto, 200)
            ));
        }
        Ok(map)
    }

    fn filtros_con_minimo_local(
        json: &serde_json::Value,
        minimo_local: impl Fn(&str) -> Option<f64>,
    ) -> std::collections::HashMap<String, SymbolFilter> {
        let lectura = std::time::Instant::now();
        let mut map = std::collections::HashMap::new();
        if let Some(symbols) = json["symbols"].as_array() {
            for sym_info in symbols {
                if let Some(sym) = sym_info["symbol"].as_str() {
                    let mut filter = SymbolFilter::default();
                    // D-631 (DÉCIMA OLA): un paso o tick que no parsea ya
                    // no se sustituye por los de BTCUSDT; el símbolo sólo
                    // entra en el mapa si ambos se leyeron de verdad.
                    let mut step_ok = false;
                    let mut tick_ok = false;
                    if let Some(filters) = sym_info["filters"].as_array() {
                        for f in filters {
                            match f["filterType"].as_str() {
                                Some("LOT_SIZE") => {
                                    filter.min_qty = f["minQty"]
                                        .as_str()
                                        .and_then(|s| s.parse::<f64>().ok())
                                        .filter(|v| v.is_finite() && *v > 0.0)
                                        .unwrap_or(0.0);
                                    if let Some(v) = f["stepSize"]
                                        .as_str()
                                        .and_then(|s| s.parse::<f64>().ok())
                                        .filter(|v| v.is_finite() && *v > 0.0)
                                    {
                                        filter.step_size = v;
                                        step_ok = true;
                                    }
                                }
                                Some("PRICE_FILTER") => {
                                    if let Some(v) = f["tickSize"]
                                        .as_str()
                                        .and_then(|t| t.parse::<f64>().ok())
                                        .filter(|v| v.is_finite() && *v > 0.0)
                                    {
                                        filter.tick_size = v;
                                        tick_ok = true;
                                    }
                                }
                                Some("MIN_NOTIONAL") => {
                                    let dato = &f["notional"];
                                    if let Some(v) = dato
                                        .as_f64()
                                        .or_else(|| dato.as_str()?.parse().ok())
                                        .filter(|v| v.is_finite() && *v > 0.0)
                                    {
                                        filter.min_notional = v;
                                        filter.minimo_publicado_en = Some(lectura);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    if step_ok && tick_ok {
                        if filter.minimo_publicado_en.is_none() {
                            if let Some(v) = minimo_local(sym).filter(|v| v.is_finite() && *v > 0.0)
                            {
                                filter.min_notional = v;
                            }
                        }
                        map.insert(sym.to_string(), filter);
                    }
                }
            }
        }
        map
    }

    /// Filtros reales de precisión de un símbolo.
    ///
    /// D-631 (DÉCIMA OLA): el último recurso era `SymbolFilter::default()` —paso
    /// 0,001 y tick 0,1, los de BTCUSDT— devuelto en silencio. Para un símbolo con
    /// tick 0,00001 eso produce precios cuatro órdenes de magnitud fuera de
    /// escala: el fallo aparecía como un rechazo del exchange en lugar de como el
    /// error de configuración que realmente era, y un cierre de emergencia podía
    /// enviarse con la precisión de otro activo. Ahora un símbolo sin filtro real
    /// es un ERROR que el llamador debe manejar.
    pub async fn get_symbol_filter(&self, symbol: &str) -> Result<SymbolFilter, String> {
        // 1. Caché positiva ArcSwap O(1) < 5ns
        {
            let cache = self.symbol_filters.load();
            if let Some(f) = cache.get(symbol) {
                return Ok(*f);
            }
        }

        // F1-105: 2. Caché negativa con TTL (60s) para evitar que símbolos ausentes o deslistados
        // bloqueen el hilo ~20s re-descargando y re-parseando megabytes de exchangeInfo en cada intento.
        let now = std::time::Instant::now();
        if let Ok(neg_cache) = self.negative_symbol_cache.read() {
            if let Some(ts) = neg_cache.get(symbol) {
                if now.duration_since(*ts) < TTL_CACHE_NEGATIVA {
                    // Fallback rápido al registro de símbolos local si fue añadido dinámicamente
                    if let Some(coin_id) = quantum_arena::symbol_registry::try_index(symbol) {
                        if let Some(spec) = quantum_arena::symbol_registry::try_spec(coin_id) {
                            if spec.step_size.is_finite()
                                && spec.step_size > 0.0
                                && spec.tick_size.is_finite()
                                && spec.tick_size > 0.0
                            {
                                return Ok(SymbolFilter {
                                    step_size: spec.step_size,
                                    tick_size: spec.tick_size,
                                    min_qty: spec.min_qty,
                                    min_notional: spec.min_notional,
                                    minimo_publicado_en: None,
                                });
                            }
                        }
                    }
                    return Err(format!(
                        "filtro de precisión desconocido para {symbol} (en caché negativa TTL 60s): ni exchangeInfo ni el registro de símbolos lo aportan; no se opera con los pasos de otro símbolo"
                    ));
                }
            }
        }

        // 3. Descarga de exchangeInfo y actualización de caché positiva
        let descarga = self.fetch_all_symbol_filters().await;
        let frenada = matches!(&descarga, Err(e) if Self::descarga_frenada(e));
        // I-14: el error del paso 5 empieza por el del freno que paró esta
        // descarga: su rechazo local (RATE_BRAKE, RATE_LIMIT_COOLDOWN) o el
        // 429/418 de la propia respuesta. La cuota no la para (CL-184). Sin
        // él, el vigilante tomaba una descarga frenada por un fallo de
        // lectura y doblaba su espera.
        let freno = match &descarga {
            Err(e) if crate::freno_temporal::es_freno_temporal(e) => Some(e.clone()),
            _ => None,
        };
        if let Ok(filters) = descarga {
            let res = filters.get(symbol).copied();
            self.symbol_filters.store(Arc::new(filters));
            if let Some(f) = res {
                return Ok(f);
            }
        }

        // 4. Fallback al registro local de símbolos
        if let Some(coin_id) = quantum_arena::symbol_registry::try_index(symbol) {
            if let Some(spec) = quantum_arena::symbol_registry::try_spec(coin_id) {
                if spec.step_size.is_finite()
                    && spec.step_size > 0.0
                    && spec.tick_size.is_finite()
                    && spec.tick_size > 0.0
                {
                    // N20 (CL-186): con un exchangeInfo guardado (nunca vacío desde
                    // CL-185) que no trae el símbolo, otra descarga tampoco lo
                    // traería, y antes cada entrada, cierre y auditoría la repetía.
                    // Entra en la caché negativa, cuyo paso 2 sirve este mismo spec
                    // 60 s. Sin mapa guardado no: el fallo de la descarga no prueba
                    // la ausencia.
                    if !self.symbol_filters.load().is_empty() {
                        if let Ok(mut neg_cache) = self.negative_symbol_cache.write() {
                            neg_cache.insert(symbol.to_string(), now);
                        }
                    }
                    return Ok(SymbolFilter {
                        step_size: spec.step_size,
                        tick_size: spec.tick_size,
                        min_qty: spec.min_qty,
                        min_notional: spec.min_notional,
                        minimo_publicado_en: None,
                    });
                }
            }
        }

        // 5. Ni exchangeInfo ni el registro lo aportan. F1-105: caché negativa
        // 60 s, para no repetir en cada llamada una descarga que falla (hasta
        // ~20 s cada una), salvo lo que dice `guarda_ausencia` (CL-192, CL-195).
        if Self::guarda_ausencia(frenada, !self.symbol_filters.load().is_empty()) {
            if let Ok(mut neg_cache) = self.negative_symbol_cache.write() {
                neg_cache.insert(symbol.to_string(), now);
            }
        }

        let desconocido = format!(
            "filtro de precisión desconocido para {symbol}: ni exchangeInfo ni el \
             registro de símbolos lo aportan; no se opera con los pasos de otro símbolo"
        );
        match freno {
            Some(e) => Err(format!("{e}; {desconocido}")),
            None => Err(desconocido),
        }
    }

    /// N20 (CL-195): la descarga de exchangeInfo de esta llamada la paró el
    /// freno o la cuota: su rechazo local (CL-184) o el 429/418 de la propia
    /// respuesta, que `handle_rate_limit_error` devuelve tal cual. N33
    /// (CL-198): también la espera tras una descarga fallida (CL-197), que
    /// vuelve sin red como el freno. Antes no contaba: cada llamada durante
    /// la espera metía en la caché negativa, con su propia hora, un símbolo
    /// cuya ausencia nada había probado, y la entrada sobrevivía a la espera
    /// hasta 60 s más.
    fn descarga_frenada(e: &str) -> bool {
        [
            "RATE_BRAKE",
            "RATE_LIMIT_COOLDOWN",
            "HTTP_429_RATE_LIMITED",
            "HTTP_418_IP_BANNED",
            "EXCHANGE_INFO_EN_ESPERA",
        ]
        .iter()
        .any(|p| e.starts_with(p))
    }

    /// N20 (CL-192, CL-195): si el paso 5 de `get_symbol_filter` guarda en la
    /// caché negativa un símbolo que ni exchangeInfo ni el registro aportan.
    /// No cuando la descarga de esa llamada la paró el freno, la cuota o la
    /// espera de CL-197 (`frenada`) y no hay un exchangeInfo guardado: nada
    /// prueba la ausencia, mientras duren la descarga ya vuelve sin red, y la
    /// entrada sobreviviría al freno o a la espera hasta 60 s. Un mapa guardado (nunca vacío,
    /// CL-185) que no trae el símbolo sí la prueba, como en el paso 4. Otro
    /// fallo de la descarga cuenta como en F1-105, aunque otra petición haya
    /// armado el freno entretanto.
    #[inline]
    fn guarda_ausencia(frenada: bool, hay_mapa: bool) -> bool {
        !frenada || hay_mapa
    }

    /// F1-105: Limpia la caché negativa de filtros de símbolos, y la espera
    /// tras una descarga fallida (N33, CL-197).
    pub fn clear_negative_symbol_cache(&self) {
        if let Ok(mut neg_cache) = self.negative_symbol_cache.write() {
            neg_cache.clear();
        }
        *self.espera_exchange_info_bloqueada() = None;
    }

    /// F1-105: Retorna el tamaño actual de la caché negativa de símbolos.
    pub fn negative_symbol_cache_len(&self) -> usize {
        self.negative_symbol_cache
            .read()
            .map(|c| c.len())
            .unwrap_or(0)
    }

    #[inline(always)]
    pub async fn cancel_all_symbol_orders(&self, symbol: &str) -> Result<(), String> {
        <Self as ExecutionProvider>::cancel_all_symbol_orders(self, symbol).await
    }

    #[inline(always)]
    pub async fn cancel_position_oco_orders(
        &self,
        symbol: &str,
        is_long: bool,
    ) -> Result<usize, String> {
        <Self as ExecutionProvider>::cancel_position_oco_orders(self, symbol, is_long).await
    }
    /// OCO-F5: cancela una orden ALGO (condicional: TP/SL/trailing). Las piernas
    /// del bracket ya NO viven en /fapi/v1/order: cancelarlas por la ruta legacy
    /// devuelve "order does not exist" y deja el trigger vivo en el exchange.
    ///
    /// D-698 (DÉCIMA OLA · auditoría integral): SE CANCELA POR `algoId`.
    /// `fetch_open_algo_orders` ya parsea el identificador numérico que el
    /// exchange asigna (`OpenAlgoOrder::algo_id`) y ningún sitio lo leía: todas
    /// las cancelaciones iban por `clientAlgoId`, el identificador que fija el
    /// cliente. Cuando se conoce el `algoId` (el caso de las purgas, que parten
    /// de la lista abierta del exchange) se usa ése; el `clientAlgoId` queda
    /// como respaldo para las rutas que sólo tienen el identificador propio
    /// —el rollback de un bracket a medio colocar, donde el algoId aún no se
    /// ha leído—.
    #[inline(always)]
    pub async fn cancel_algo_order(
        &self,
        symbol: &str,
        client_algo_id: &str,
    ) -> Result<(), String> {
        self.cancel_algo_order_ids(symbol, 0, client_algo_id).await
    }

    /// D-698: cancela una pierna algo por `algoId` (preferente) o por
    /// `clientAlgoId` cuando el numérico no se conoce (`algo_id == 0`).
    pub async fn cancel_algo_order_ids(
        &self,
        symbol: &str,
        algo_id: u64,
        client_algo_id: &str,
    ) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        if algo_id == 0 && client_algo_id.is_empty() {
            return Err(format!(
                "{}: pierna algo sin algoId ni clientAlgoId — no se puede cancelar",
                symbol
            ));
        }
        if self.is_paper_trading {
            println!(
                "📝 [PAPER TRADING LOCAL] Algo Orden Cancelada: {} en {}",
                if algo_id > 0 {
                    algo_id.to_string()
                } else {
                    client_algo_id.to_string()
                },
                symbol
            );
            return Ok(());
        }

        let timestamp = self.get_synced_timestamp();
        let cupo = self.check_exit_rate_limits(
            timestamp,
            Tramo::Critica(crate::binance_api::COSTE_CANCELACION),
        )?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/algoOrder?");
        let payload_start = buf.as_str().len();
        buf.push_str("symbol=");
        buf.push_str(symbol);
        if algo_id > 0 {
            buf.push_str("&algoId=");
            buf.push_u64(algo_id);
        } else {
            buf.push_str("&clientAlgoId=");
            buf.push_str(client_algo_id);
        }
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.client.cancel_order_payload(buf.as_str()).await;
        match res {
            Ok(limits) => {
                self.update_limits(&limits);
                Ok(())
            }
            Err(e) => Err(cupo.registrar_fallo(&e)),
        }
    }

    /// OCO-F5: purga TODAS las órdenes algo abiertas de un símbolo.
    /// DELETE /fapi/v1/algoOpenOrders — el /fapi/v1/allOpenOrders legacy NO
    /// las toca: un bracket TP/SL sobreviviría a la purga y dispararía un
    /// close fantasma sobre una posición ya aplanada.
    async fn cancel_all_algo_open_orders(&self, symbol: &str) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        if self.is_paper_trading {
            return Ok(());
        }
        let timestamp = self.get_synced_timestamp();
        let cupo = self.check_exit_rate_limits(
            timestamp,
            Tramo::Critica(crate::binance_api::COSTE_CANCELACION),
        )?;

        let mut buf = ZeroAllocBuffer::new();
        // CL-209: la base del entorno sale de `get_base_url` (antes, dos hosts
        // literales: el aplanado no se podía probar contra un servidor local).
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/algoOpenOrders?");
        let payload_start = buf.as_str().len();
        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.client.cancel_order_payload(buf.as_str()).await;
        match res {
            Ok(limits) => {
                self.update_limits(&limits);
                Ok(())
            }
            Err(e) => Err(cupo.registrar_fallo(&e)),
        }
    }

    /// OCO-F5: lista las órdenes algo (TP/SL/trailing) abiertas de un símbolo.
    /// GET /fapi/v1/openAlgoOrders — los brackets NO aparecen en
    /// /fapi/v1/openOrders; sin esto, el motor cree que la posición está
    /// desnuda y re-bracketea infinito.
    /// B2.6: TODAS las algo orders abiertas de la cuenta (sin filtro de
    /// símbolo) — para purgar piernas huérfanas de posiciones ya cerradas.
    pub async fn fetch_all_open_algo_orders(
        &self,
    ) -> Result<Vec<crate::order_types::OpenAlgoOrder>, String> {
        self.fetch_open_algo_orders_inner(None).await
    }

    pub async fn fetch_open_algo_orders(
        &self,
        symbol: &str,
    ) -> Result<Vec<crate::order_types::OpenAlgoOrder>, String> {
        self.fetch_open_algo_orders_inner(Some(symbol)).await
    }

    async fn fetch_open_algo_orders_inner(
        &self,
        symbol: Option<&str>,
    ) -> Result<Vec<crate::order_types::OpenAlgoOrder>, String> {
        if let Some(s) = symbol {
            exigir_moneda_del_bot(s)?;
        }
        if self.is_paper_trading {
            return Ok(Vec::new());
        }
        let timestamp = self.get_synced_timestamp();
        // N5 (CL-179): con símbolo sostiene la protección de una posición
        // (crítica); sin él es el listado de huérfanas (lectura).
        let tramo = match symbol {
            Some(_) => Tramo::Critica(crate::binance_api::COSTE_ALGO_ABIERTAS_SIMBOLO),
            None => Tramo::Lectura,
        };
        let cupo = self.check_exit_rate_limits(timestamp, tramo)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/openAlgoOrders?");
        let payload_start = buf.as_str().len();
        if let Some(s) = symbol {
            buf.push_str("symbol=");
            buf.push_str(s);
            buf.push_str("&");
        }
        buf.push_str("timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.get_payload_account(buf.as_str(), &cupo).await;
        match res {
            Ok((limits, body)) => {
                self.update_limits(&limits);
                let filas: Vec<crate::order_types::OpenAlgoOrder> = serde_json::from_str(&body)
                    .map_err(|e| {
                        format!(
                            "OPEN_ALGO_PARSE: {} body={}",
                            e,
                            crate::order_types::truncate(&body, 200)
                        )
                    })?;
                filas_del_bot(filas, symbol, |o| &o.symbol)
            }
            Err(e) => Err(e),
        }
    }

    /// Átomo 2.6 (Ola Ω217): consulta órdenes abiertas regulares (GET /fapi/v1/openOrders).
    /// Permite al reconciliador OMS detectar órdenes huérfanas en Binance tras reinicio.
    pub async fn fetch_all_open_orders(&self) -> Result<Vec<crate::order_types::OrderAck>, String> {
        self.fetch_open_orders_inner(None).await
    }

    pub async fn fetch_open_orders(
        &self,
        symbol: &str,
    ) -> Result<Vec<crate::order_types::OrderAck>, String> {
        self.fetch_open_orders_inner(Some(symbol)).await
    }

    async fn fetch_open_orders_inner(
        &self,
        symbol: Option<&str>,
    ) -> Result<Vec<crate::order_types::OrderAck>, String> {
        if let Some(s) = symbol {
            exigir_moneda_del_bot(s)?;
        }
        if self.is_paper_trading {
            return Ok(Vec::new());
        }
        let timestamp = self.get_synced_timestamp();
        let cupo = self.check_exit_rate_limits(timestamp, Tramo::Lectura)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/openOrders?");
        let payload_start = buf.as_str().len();
        if let Some(s) = symbol {
            buf.push_str("symbol=");
            buf.push_str(s);
            buf.push_str("&");
        }
        buf.push_str("timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.get_payload_account(buf.as_str(), &cupo).await;
        match res {
            Ok((limits, body)) => {
                self.update_limits(&limits);
                let filas: Vec<OrderAck> = serde_json::from_str(&body).map_err(|e| {
                    format!(
                        "OPEN_ORDERS_PARSE: {} body={}",
                        e,
                        crate::order_types::truncate(&body, 200)
                    )
                })?;
                filas_del_bot(filas, symbol, |o| &o.symbol)
            }
            Err(e) => Err(e),
        }
    }

    async fn tiene_cierre_total(&self, simbolo: &str, largo: bool) -> Result<bool, String> {
        let hedge = self.is_hedge_mode.load(Ordering::SeqCst);
        self.fetch_open_algo_orders(simbolo)
            .await
            .and_then(|p| crate::vigilante::sin_cierres_a_medias(p, largo))
            .map(|p| cobertura_stop_paciente(&p, simbolo, largo, hedge, 1.0) > 0.0)
    }

    pub fn usa_objetivo_paciente(&self) -> bool {
        self.objetivo_paciente && !self.is_paper_trading
    }

    /// Único armado del objetivo regular. En Hedge el par de lados impide abrir.
    fn parametros_objetivo(
        url: &mut ZeroAllocBuffer,
        hedge: bool,
        largo: bool,
        cantidad: f64,
        paso: f64,
        vigencia: &str,
    ) {
        url.push_str(match (hedge, largo) {
            (true, true) => "&side=SELL&positionSide=LONG",
            (true, false) => "&side=BUY&positionSide=SHORT",
            (false, true) => "&side=SELL&reduceOnly=true",
            (false, false) => "&side=BUY&reduceOnly=true",
        });
        url.push_str("&type=LIMIT&timeInForce=");
        url.push_str(vigencia);
        url.push_str("&quantity=");
        url.push_fixed_f64(cantidad, crate::fixed_filter::try_count_decimals(paso));
    }

    /// Entrada, RESTORE y vigilante comparten turno. Devuelve el hueco aún sin TP.
    pub async fn conciliar_objetivo(
        &self,
        simbolo: &str,
        largo: bool,
        pendiente: f64,
        precio: f64,
        filtro: SymbolFilter,
    ) -> Result<f64, String> {
        self.conciliar_meta(simbolo, largo, pendiente, precio, filtro, false)
            .await
    }

    pub async fn conciliar_meta(
        &self,
        simbolo: &str,
        largo: bool,
        pendiente: f64,
        precio: f64,
        filtro: SymbolFilter,
        conservar_precio: bool,
    ) -> Result<f64, String> {
        exigir_moneda_del_bot(simbolo)?;
        if !self.usa_objetivo_paciente() {
            return Err("GTX no habilitada para esta cuenta".into());
        }
        let _turno = self.turno_objetivo.lock().await;
        let hedge = self.is_hedge_mode.load(Ordering::SeqCst);
        let posicion = lado_posicion(hedge, largo);
        let limite = Self::round_target_away_from_entry(precio, filtro.tick_size, largo);
        if !limite.is_finite() || limite <= 0.0 || !pendiente.is_finite() || pendiente <= 0.0 {
            return Err("Precio o cantidad de objetivo inválidos".into());
        }
        if !filtro.min_qty.is_finite()
            || filtro.min_qty <= 0.0
            || !filtro.step_size.is_finite()
            || filtro.step_size <= 0.0
        {
            return Err("LOT_SIZE incompleto".into());
        }

        // Restar antes de redondear, sin la tolerancia de medio lote. Diez decimales como fixed_filter.
        let unidades = |q: f64| {
            crate::importe_venue::importe_de_texto(&q.to_string())
                .ok()
                .and_then(|i| i.valor.en_unidades(10))
                .and_then(|n| u128::try_from(n).ok())
                .ok_or("Cantidad de objetivo no representable")
        };
        let paso = unidades(filtro.step_size)?;
        let (mut releida, mut sospecha) = (false, None);
        let cantidad = 'leer: loop {
            let ordenes = self.fetch_open_orders(simbolo).await?;
            let piernas = self.fetch_open_algo_orders(simbolo).await?;
            // La posición se lee al final, también si hubo fills durante un DELETE.
            let posiciones = self.fetch_position_risk().await?;
            let mut filas = posiciones
                .iter()
                .filter(|p| p.symbol == simbolo && p.position_side == posicion);
            let Some(fila) = filas.next() else {
                return Ok(pendiente);
            };
            if filas.next().is_some() || !fila.is_open() || (fila.position_amt > 0.0) != largo {
                return Ok(pendiente);
            }
            let saldo = fila.position_amt.abs();
            let mut libre = unidades(saldo)?;
            let cierre = if largo { SIDE_SELL } else { SIDE_BUY };
            for p in piernas
                .iter()
                .filter(|p| p.symbol == simbolo && p.position_side == posicion)
            {
                if p.order_type.contains("TAKE_PROFIT")
                    && matches!(p.algo_status.as_str(), "NEW" | "TRIGGERING" | "TRIGGERED")
                {
                    if p.lado.is_empty() || p.quantity <= 0.0 {
                        return Err("TP previo sin lado o cantidad verificable".into());
                    }
                    if p.lado == cierre {
                        libre = libre.saturating_sub(unidades(p.quantity)?);
                    }
                }
            }
            let mut propias = Vec::new();
            for o in ordenes.iter().filter(|o| o.symbol == simbolo) {
                let propia = o.client_order_id.starts_with("wdTP_GTX_");
                if propia && o.lado_objetivo(hedge).is_none() {
                    return Err("Objetivo GTX sin evidencia suficiente".into());
                }
                if !o.is_active() || o.lado_reductor(hedge) != Some(largo) {
                    continue;
                }
                let resto = unidades(o.orig_qty)?
                    .checked_sub(unidades(o.executed_qty)?)
                    .ok_or("Cantidad ejecutada incoherente")?;
                if propia {
                    propias.push((o, resto));
                } else {
                    libre = libre.saturating_sub(resto);
                }
            }
            // Siempre en el mismo orden: qué objetivo sobra no puede depender de cómo los enumere Binance.
            propias.sort_unstable_by_key(|(o, _)| o.order_id);
            let mut cancelada = false;
            for (orden, resto) in propias {
                // Al adoptar sin meta explícita, el precio calculado sólo sirve para cubrir lo que falte.
                if resto <= libre
                    && (conservar_precio || (orden.price - limite).abs() < filtro.tick_size / 2.0)
                {
                    libre -= resto;
                } else if resto > libre && sospecha != Some((orden.order_id, resto, libre)) {
                    // Un trozo llenado entre las órdenes y la posición parece un exceso. Quitar la que
                    // está bien le hace perder su turno en el libro: hace falta que dos lecturas seguidas
                    // digan lo mismo de la misma orden.
                    if sospecha.is_some() {
                        return Err("El exceso del objetivo cambia entre lecturas".into());
                    }
                    sospecha = Some((orden.order_id, resto, libre));
                    continue 'leer;
                } else {
                    if releida {
                        return Err("El libro sigue cambiando tras cancelar el objetivo".into());
                    }
                    self.cancel_order(simbolo, &orden.client_order_id).await?;
                    cancelada = true;
                }
            }
            if cobertura_stop_paciente(&piernas, simbolo, largo, hedge, saldo) == 0.0
                || self.is_hedge_mode.load(Ordering::SeqCst) != hedge
            {
                return Err("Objetivo aplazado hasta confirmar modo y stop completo".into());
            }
            if libre == 0 {
                return Ok(0.0);
            }
            if cancelada {
                releida = true;
                continue;
            }
            let tope = libre.min(unidades(pendiente)?);
            let cantidad = (tope / paso * paso) as f64 / 1e10;
            if cantidad < filtro.min_qty {
                return Ok(tope as f64 / 1e10);
            }
            if unidades(cantidad)? > tope {
                return Err("La conversión del lote excede el saldo".into());
            }
            break cantidad;
        };
        let enviar = |vigencia: &'static str| {
            self.enviar_objetivo(simbolo, largo, hedge, cantidad, limite, filtro, vigencia)
        };
        match enviar(crate::binance_api::TIME_IN_FORCE_GTX).await {
            Err(e) if e.starts_with("REJECTED code=-5022 ") => enviar(TIME_IN_FORCE_IOC).await,
            resultado => resultado,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn enviar_objetivo(
        &self,
        simbolo: &str,
        largo: bool,
        hedge: bool,
        cantidad: f64,
        limite: f64,
        filtro: SymbolFilter,
        vigencia: &str,
    ) -> Result<f64, String> {
        if self.is_hedge_mode.load(Ordering::SeqCst) != hedge {
            return Err("Cambió el modo de posición antes del objetivo".into());
        }
        let instante = self.get_synced_timestamp();
        let cupo =
            self.check_exit_rate_limits(instante, Tramo::Critica(crate::binance_api::COSTE_ORDEN))?;
        let mut url = ZeroAllocBuffer::new();
        url.push_str(self.client.get_base_url());
        url.push_str("/fapi/v1/order?");
        let inicio = url.as_str().len();
        url.push_str("symbol=");
        url.push_str(simbolo);
        Self::parametros_objetivo(&mut url, hedge, largo, cantidad, filtro.step_size, vigencia);
        url.push_str("&price=");
        url.push_fixed_f64(
            limite,
            crate::fixed_filter::try_count_decimals(filtro.tick_size),
        );
        let micros = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| "Reloj inválido")?
            .as_micros();
        // El prefijo protege al SL de la cancelación de hermanas en el stream.
        let ioc = vigencia == TIME_IN_FORCE_IOC;
        let id = format!("wdTP_GTX_{micros}{}", if ioc { "_IOC" } else { "" });
        url.push_str("&newClientOrderId=");
        url.push_str(&id);
        if ioc {
            url.push_str("&newOrderRespType=RESULT");
        }
        url.push_str("&timestamp=");
        url.push_u64(instante);
        let mut firma = [0u8; 64];
        sign_payload_to_buffer(&url.as_str()[inicio..], &self.api_secret.load(), &mut firma);
        url.push_str("&signature=");
        url.push_str(std::str::from_utf8(&firma).map_err(|_| "Firma inválida")?);
        if url.is_overflow() {
            return Err("Objetivo excede el buffer".into());
        }
        let coincide = |a: &OrderAck| {
            (a.price - limite).abs() < filtro.tick_size / 2.0
                && (a.orig_qty - cantidad).abs() < filtro.step_size / 2.0
        };
        if ioc {
            let (limites, cuerpo) = self
                .client
                .execute_order_payload_body(url.as_str())
                .await
                .map_err(|e| cupo.registrar_fallo(&e))?;
            self.update_limits(&limites);
            let resultado = crate::ioc_evidence::clasificar_respuesta_ioc(&cuerpo, simbolo, &id)?;
            let a = resultado.ack();
            if a.order_type != ORDER_TYPE_LIMIT
                || a.vigencia != vigencia
                || a.lado_reductor(hedge) != Some(largo)
                || !coincide(a)
            {
                return Err("IOC sin confirmar, releer posición y órdenes".into());
            }
            return Ok(a.remaining_qty());
        }
        let (limites, acuse) = self
            .client
            .execute_order_payload_typed(url.as_str())
            .await
            .map_err(|e| cupo.registrar_fallo(&e))?;
        self.update_limits(&limites);
        if acuse.client_order_id != id
            || acuse.symbol != simbolo
            || acuse.lado_objetivo(hedge) != Some(largo)
            || !coincide(&acuse)
        {
            return Err("GTX sin confirmación activa, releer posición y órdenes".into());
        }
        Ok(0.0)
    }

    /// Un fill concurrente también puede haber retirado la orden.
    pub async fn cancelar_objetivo(&self, orden: &OrderAck) -> Result<(), String> {
        if !self.usa_objetivo_paciente()
            || orden
                .lado_objetivo(self.is_hedge_mode.load(Ordering::SeqCst))
                .is_none()
        {
            return Err("Orden ajena al objetivo".into());
        }
        if let Err(e) = self
            .cancel_order(&orden.symbol, &orden.client_order_id)
            .await
        {
            if self
                .fetch_open_orders(&orden.symbol)
                .await?
                .iter()
                .any(|o| o.order_id == orden.order_id)
            {
                return Err(e);
            }
        }
        Ok(())
    }

    /// B1.3: pierna ALGO individual (TP o SL) con el esquema validado OCO-F5.
    /// Para top-ups quirúrgicos del watchdog de protección: colocar SOLO el
    /// lado con shortfall — un OCO completo sobre-protegería el lado sano y
    /// el exchange lo rechaza (qty combinada > posición ⇒ -2022).
    #[allow(clippy::too_many_arguments)]
    pub async fn place_algo_leg(
        &self,
        symbol: &str,
        is_long_close: bool,
        order_type: &str, // "STOP_MARKET" | "TAKE_PROFIT_MARKET"
        quantity: f64,
        trigger_price: f64,
        step_size: f64,
        tick_size: f64,
        base_client_id: &str,
        usar_marca: bool,
        refuerzo: bool,
    ) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        // El refuerzo ante la liquidación convive con el cierre total que ya hay: lleva cantidad.
        // El único stop de la posición es de cierre total, también si dispara con la marca.
        let cierre_total = self.usa_objetivo_paciente() && order_type == "STOP_MARKET" && !refuerzo;
        let final_quantity = Self::round_to_step_size(quantity, step_size);
        if cierre_total {
            if !quantity.is_finite() || quantity <= 0.0 {
                return Err("Saldo inválido para el stop".into());
            }
        } else if final_quantity == 0.0 {
            return Err("Volumen 0".to_string());
        }
        // SL se aleja de la entrada redondeando hacia el ruido; TP hacia el
        // objetivo (mismo criterio anti-difusivo D-630/D-636 del OCO).
        let final_trigger = if order_type == "STOP_MARKET" {
            Self::round_stop_away_from_entry(trigger_price, tick_size, is_long_close)
        } else {
            Self::round_target_away_from_entry(trigger_price, tick_size, is_long_close)
        };

        if self.is_paper_trading {
            println!(
                "📝 [PAPER TRADING LOCAL] Pierna algo {} para {} @ {} — local.",
                order_type, symbol, final_trigger
            );
            return Ok(());
        }

        let side = if is_long_close { "SELL" } else { "BUY" };
        let timestamp = self.get_synced_timestamp();
        // CL-20: pierna PROTECTORA, inherentemente reductora (positionSide en
        // hedge, reduceOnly en one-way): el kill-switch no la bloquea (mismo
        // principio que CL-3). Si el aplanado falla, la posición conserva
        // su protección en vez de quedar desnuda. La cuota sigue aplicando.
        let cupo = self.check_exit_rate_limits(
            timestamp,
            Tramo::Critica(crate::binance_api::COSTE_PIERNA_ALGO),
        )?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/algoOrder?");
        let payload_start = buf.as_str().len();
        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&side=");
        buf.push_str(side);
        let is_hedge = self.is_hedge_mode.load(Ordering::Relaxed);
        if is_hedge {
            buf.push_str("&positionSide=");
            buf.push_str(if is_long_close { "LONG" } else { "SHORT" });
        } else if !cierre_total {
            buf.push_str("&reduceOnly=true");
        }
        let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
        let tick_dec = crate::fixed_filter::try_count_decimals(tick_size);
        buf.push_str("&algoType=CONDITIONAL");
        buf.push_str("&type=");
        buf.push_str(order_type);
        if cierre_total {
            buf.push_str("&closePosition=true");
        } else {
            buf.push_str("&quantity=");
            buf.push_fixed_f64(final_quantity, qty_dec);
        }
        buf.push_str("&triggerPrice=");
        buf.push_fixed_f64(final_trigger, tick_dec);
        if usar_marca && order_type == "STOP_MARKET" {
            buf.push_str("&workingType=MARK_PRICE");
        }
        buf.push_str("&clientAlgoId=");
        buf.push_str(base_client_id);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.client.execute_order_payload(buf.as_str()).await;
        match res {
            Ok(limits) => {
                self.update_limits(&limits);
                Ok(())
            }
            Err(e) => {
                let error = cupo.registrar_fallo(&e);
                if !usar_marca
                    || refuerzo
                    || order_type != "STOP_MARKET"
                    || !base_client_id.starts_with("CONT_oco_")
                {
                    return Err(error);
                }
                if !error.starts_with("AMBIGUOUS") {
                    return pierna_ya_existe(&error).then_some(()).ok_or(error);
                }
                drop(cupo);
                let filas = self
                    .fetch_open_algo_orders(symbol)
                    .await
                    .map_err(|_| error.clone())?;
                let puesta = filas.iter().any(|p| {
                    p.client_algo_id == base_client_id
                        && p.symbol == symbol
                        && p.algo_status == "NEW"
                        && p.order_type == order_type
                        && p.lado == side
                        && p.referencia == "MARK_PRICE"
                        && p.position_side == lado_posicion(is_hedge, is_long_close)
                        && (is_hedge || p.solo_reducir)
                        && (p.quantity - final_quantity).abs() < step_size / 2.0
                });
                puesta.then_some(()).ok_or(error)
            }
        }
    }

    /// F1-031: Ejecución MARKET que retorna FillReport tipado con precios y comisiones reales.
    pub async fn execute_raw_qty_with_report(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        step_size: f64,
        client_order_id_param: &str,
    ) -> Result<FillReport, String> {
        let timestamp = self.get_synced_timestamp();
        let _cupo = self.check_rate_limits(timestamp)?;
        self.execute_raw_qty_internal(
            symbol,
            is_long,
            quantity,
            step_size,
            client_order_id_param,
            timestamp,
        )
        .await
    }

    async fn execute_raw_qty_internal(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        step_size: f64,
        client_order_id_param: &str,
        timestamp: u64,
    ) -> Result<FillReport, String> {
        exigir_moneda_del_bot(symbol)?;
        self.validar_entrada_por_retirada(symbol)?;
        if quantity.is_infinite() || quantity.is_nan() || quantity <= 0.0 {
            return Err(
                "SEGURIDAD: quantity inválido (infinito, NaN o <= 0.0). Orden abortada."
                    .to_string(),
            );
        }
        let final_quantity = Self::round_to_step_size(quantity, step_size);
        if !final_quantity.is_finite() || final_quantity <= 0.0 {
            return Err("Volumen 0 despues de round_to_step_size".to_string());
        }

        if self.is_paper_trading {
            println!(
                "📝 [PAPER TRADING LOCAL] Ejecutando raw_qty {} para {}. Cero latencia simulada.",
                final_quantity, symbol
            );
            return Ok(FillReport {
                client_order_id: client_order_id_param.to_string(),
                symbol: symbol.to_string(),
                executed_qty: final_quantity,
                avg_price: 0.0,
                commission: 0.0,
                is_filled: true,
                status: "FILLED".to_string(),
            });
        }

        let side = if is_long { SIDE_BUY } else { SIDE_SELL };

        // F1.2: toda orden market lleva newClientOrderId (idempotencia y trazabilidad).
        let client_order_id = if client_order_id_param.is_empty() {
            uuid::Uuid::now_v7().simple().to_string()
        } else {
            client_order_id_param.to_string()
        };
        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/order?");
        let payload_start = buf.as_str().len();

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&side=");
        buf.push_str(side);
        if self.is_hedge_mode.load(Ordering::Relaxed) {
            buf.push_str("&positionSide=");
            buf.push_str(if is_long { "LONG" } else { "SHORT" });
        }
        buf.push_str("&type=");
        buf.push_str(ORDER_TYPE_MARKET);
        buf.push_str("&quantity=");
        let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
        buf.push_fixed_f64(final_quantity, qty_dec);
        buf.push_str("&newClientOrderId=");
        buf.push_str(&client_order_id);
        // F1-031: Exigir RESULT para conocer avgPrice, executedQty y comisiones reales
        buf.push_str("&newOrderRespType=RESULT");
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        if buf.is_overflow() {
            return Err("SEGURIDAD: query de orden excede el buffer (orden abortada)".to_string());
        }

        // F1.5: registrar la intención antes del envío. CL-47: después de la

        // última salida previa al envío, como la IOC (CL-39b): un buffer
        // desbordado no deja una intención huérfana.
        self.order_registry.register_intent(
            &client_order_id,
            symbol,
            side,
            if is_long { "LONG" } else { "SHORT" },
            ORDER_TYPE_MARKET,
            final_quantity,
            timestamp,
        );

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();

        // WS Execution Routing (Zero-TLS overhead)
        if self.ws.is_connected() {
            let api_key = self
                .client
                .api_key
                .load()
                .to_str()
                .unwrap_or("")
                .to_string();
            // V4J (punto 1): la via WS (stub, inalcanzable) cruza igual antes de su entrega.
            self.cruzar_frontera(&client_order_id, timestamp)?;
            if let Err(e) = self.ws.send_order_payload(
                &api_key,
                &api_secret,
                symbol,
                side,
                if self.is_hedge_mode.load(Ordering::Relaxed) {
                    Some(if is_long { "LONG" } else { "SHORT" })
                } else {
                    None
                },
                ORDER_TYPE_MARKET,
                final_quantity,
                None,
                None,
                false,
                &client_order_id,
                timestamp,
            ) {
                println!(
                    "⚠️ [WS-EXECUTOR] Failed to send raw qty order, falling back to REST: {}",
                    e
                );
            } else {
                // FIX M4-C01: confirmar con el exchange antes de retornar Ok —
                // el write WS no es un ack (ver confirm_ws_dispatch).
                self.confirm_ws_dispatch(symbol, &client_order_id).await?;
                return self
                    .order_registry
                    .get_fill_report(&client_order_id)
                    .ok_or_else(|| "FILL_REPORT_NOT_FOUND_AFTER_WS_CONFIRM".to_string());
            }
        }

        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        // CAPITAL-UNICO V4J (punto 1): frontera del transporte en el ultimo instante antes de la
        // entrega al cliente HTTP (intencion registrada y firma hechas; ninguna espera entre el
        // cruce y la entrega). Retenida, la intencion se cierra (la orden nunca salio).
        self.cruzar_frontera(&client_order_id, timestamp)?;
        let res = self.client.execute_order_payload_typed(buf.as_str()).await;
        match &res {
            Ok((limits, ack)) => {
                self.update_limits(limits);
                self.order_registry.apply_ack(ack, timestamp);
                Ok(FillReport::from_ack(ack))
            }
            Err(e) => {
                // F4-H4: rechazo firme cierra la intención en el OrderRegistry
                if crate::ioc_evidence::error_cierra_la_intencion(e) {
                    self.order_registry
                        .mark_local_reject(&client_order_id, timestamp);
                }
                // N23 (CL-196): un solo registro, con la cabecera de la respuesta.
                Err(self.registrar_error(e))
            }
        }
    }

    pub async fn execute_reduce_only_market_with_reconciliation(
        &self,
        symbol: &str,
        is_long_close: bool,
        quantity: f64,
        step_size: f64,
    ) -> Result<(), String> {
        let first_error = match self
            .execute_reduce_only_market(symbol, is_long_close, quantity, step_size)
            .await
        {
            Ok(()) => return Ok(()),
            Err(error) => error,
        };
        let evidence_unknown =
            first_error.starts_with("CLOSE_RESIDUAL:") || first_error.starts_with("CLOSE_UNKNOWN:");
        if !evidence_unknown {
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            return self
                .execute_reduce_only_market(symbol, is_long_close, quantity, step_size)
                .await
                .map_err(|retry| format!("{first_error} / retry: {retry}"));
        }

        let positions = match self.fetch_position_risk().await {
            Ok(positions) => positions,
            Err(snapshot_error) => {
                quantum_arena::protection_health::mark_dirty();
                return Err(format!("{first_error} / reconciliation: {snapshot_error}"));
            }
        };
        match crate::reconciliation::cantidad_abierta_del_lado(&positions, symbol, is_long_close) {
            Some(remaining) if remaining.is_finite() && remaining > 0.0 => {
                self.execute_reduce_only_market(symbol, is_long_close, remaining, step_size)
                    .await
            }
            Some(_) => {
                quantum_arena::protection_health::mark_dirty();
                Err(format!(
                    "{first_error} / reconciliation: invalid remaining quantity"
                ))
            }
            None => Ok(()),
        }
    }

    /// F1-031: Reduce-Only Market que retorna FillReport para retroalimentación de slippage y comisiones.
    pub async fn execute_reduce_only_market_with_report(
        &self,
        symbol: &str,
        is_long_close: bool,
        quantity: f64,
        step_size: f64,
    ) -> Result<FillReport, String> {
        let timestamp = self.get_synced_timestamp();
        let cupo = self
            .check_exit_rate_limits(timestamp, Tramo::Critica(crate::binance_api::COSTE_ORDEN))?;
        self.execute_reduce_only_market_internal(
            symbol,
            is_long_close,
            quantity,
            step_size,
            timestamp,
            &cupo,
        )
        .await
    }

    async fn execute_reduce_only_market_internal(
        &self,
        symbol: &str,
        is_long_close: bool,
        quantity: f64,
        step_size: f64,
        timestamp: u64,
        cupo: &Cupo<'_>,
    ) -> Result<FillReport, String> {
        exigir_moneda_del_bot(symbol)?;
        let final_quantity = Self::round_to_step_size(quantity, step_size);
        if final_quantity <= 0.0 {
            return Err("Volumen 0 despues de round_to_step_size".to_string());
        }

        if self.is_paper_trading {
            println!("📝 [PAPER TRADING LOCAL] Reduciendo posicion de {} para {}. Cero latencia simulada.", final_quantity, symbol);
            return Ok(FillReport {
                client_order_id: String::new(),
                symbol: symbol.to_string(),
                executed_qty: final_quantity,
                avg_price: 0.0,
                commission: 0.0,
                is_filled: true,
                status: "FILLED".to_string(),
            });
        }

        let side = if is_long_close { SIDE_SELL } else { SIDE_BUY };

        let mut buf = ZeroAllocBuffer::new();
        // CL-209: la base del entorno sale de `get_base_url` (antes, dos hosts
        // literales), como el resto del aplanado.
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/order?");
        let payload_start = buf.as_str().len();

        let is_hedge = self.is_hedge_mode.load(Ordering::Relaxed);
        let pos_side_str = if is_hedge {
            if is_long_close {
                "LONG"
            } else {
                "SHORT"
            }
        } else {
            "BOTH"
        };

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&side=");
        buf.push_str(side);
        if is_hedge {
            buf.push_str("&positionSide=");
            buf.push_str(pos_side_str);
            buf.push_str("&type=");
            buf.push_str(ORDER_TYPE_MARKET);
        } else {
            buf.push_str("&type=");
            buf.push_str(ORDER_TYPE_MARKET);
            buf.push_str("&reduceOnly=true");
        }
        buf.push_str("&quantity=");
        let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
        buf.push_fixed_f64(final_quantity, qty_dec);

        let client_order_id = uuid::Uuid::now_v7().simple().to_string();
        let _ = REENVIO_APLANADO.try_with(|p| self.vincular_aplanado(&client_order_id, p));

        buf.push_str("&newClientOrderId=");
        buf.push_str(&client_order_id);
        // F1-028 / F1-031: Exigir RESULT para conocer executedQty y estado terminal
        buf.push_str("&newOrderRespType=RESULT");
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        if buf.is_overflow() {
            return Err("SEGURIDAD: query de orden excede el buffer (orden abortada)".to_string());
        }

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        // F1-028: Registrar intención antes del despacho
        self.order_registry.register_intent(
            &client_order_id,
            symbol,
            side,
            pos_side_str,
            ORDER_TYPE_MARKET,
            final_quantity,
            timestamp,
        );

        let res = self.client.execute_order_payload_typed(buf.as_str()).await;
        match res {
            Ok((limits, ack)) => {
                self.update_limits(&limits);
                let now = self.get_synced_timestamp();
                let settlement = classify_close_ack_for_intent(
                    &ack,
                    &client_order_id,
                    symbol,
                    side,
                    final_quantity,
                );
                if matches!(
                    &settlement,
                    CloseSettlement::Unknown(CloseEvidenceError::MismatchedIntent)
                ) {
                    quantum_arena::protection_health::mark_dirty();
                    return Err(CloseEvidenceError::MismatchedIntent.to_string());
                }
                self.order_registry.apply_ack(&ack, now);
                match settlement {
                    CloseSettlement::Closed(report) => Ok(report),
                    CloseSettlement::Residual { remaining_qty, .. } => {
                        quantum_arena::protection_health::mark_dirty();
                        Err(CloseEvidenceError::Residual { remaining_qty }.to_string())
                    }
                    CloseSettlement::Unknown(error) => {
                        quantum_arena::protection_health::mark_dirty();
                        Err(error.to_string())
                    }
                }
            }
            Err(e) => {
                if crate::ioc_evidence::error_cierra_la_intencion(&e) {
                    self.order_registry
                        .mark_local_reject(&client_order_id, timestamp);
                }
                Err(cupo.registrar_fallo(&e))
            }
        }
    }
}

impl ExecutionProvider for OrderExecutor {
    fn trigger_kill_switch(&self) {
        self.kill_switch
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Despacha la orden a Binance usando el cliente HTTP hiper-optimizado.
    /// Retorna Ok si se ejecutó correctamente.
    #[inline(always)]
    async fn execute_order(
        &self,
        order: &ValidatedOrder,
        symbol: &str,
        current_price: f64,
        step_size: f64,
    ) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        self.validar_entrada_por_retirada(symbol)?;
        if !current_price.is_finite()
            || current_price <= 0.0
            || !order.volume_usd.is_finite()
            || order.volume_usd <= 0.0
            || !step_size.is_finite()
            || step_size <= 0.0
            || !(order.volume_usd * order.leverage).is_finite()
            || order.signal == SignalType::Flat
        {
            return Err("SEGURIDAD: precio, margen o paso inválido. Orden abortada.".to_string());
        }
        // FMT-214/218: validate before paper success, leverage mutation or IO.
        // Casting fractional L changes collateral semantics without changing N.
        let target_leverage = order
            .integer_leverage()
            .filter(|&l| l <= crate::binance_api::MAX_INITIAL_LEVERAGE)
            .ok_or_else(|| {
                "SEGURIDAD: apalancamiento no entero o fuera del dominio de Binance.".to_string()
            })?;

        if self.is_paper_trading {
            println!("📝 [PAPER TRADING LOCAL] Ejecutando orden de {:?} para {}. No se envió a Testnet API para evitar divergencia de latencia.", order.signal, symbol);
            return Ok(());
        }

        let cambio = self.set_leverage(symbol, target_leverage);
        let turno = entry_dispatch::preparar_palanca(cambio).await?;

        let timestamp = self.get_synced_timestamp();
        let cupo = self.check_rate_limits(timestamp)?;

        let filter = self.get_symbol_filter(symbol).await?;
        // La propia descarga pudo bajar la cuota o armar el freno. No cobrar dos veces la entrada.
        cupo.readmitir(self.get_synced_timestamp())?;
        // Y traer la fecha de retirada que antes no se conocía.
        self.validar_entrada_por_retirada(symbol)?;
        let tick_size = filter.tick_size;

        if let Some(payload) =
            self.build_payload(order, symbol, current_price, step_size, tick_size)
        {
            // F1.5: registrar la intención ANTES del envío (si la red muere, la
            // orden queda referenciada por clientOrderId para resolución).
            self.order_registry.register_intent(
                &payload.client_order_id,
                symbol,
                &payload.side,
                &payload.position_side,
                &payload.order_type,
                payload.quantity,
                payload.timestamp,
            );
            // WS Execution Routing (Zero-TLS overhead)
            if self.ws.is_connected() {
                let api_key = self
                    .client
                    .api_key
                    .load()
                    .to_str()
                    .unwrap_or("")
                    .to_string();
                let api_secret = self.api_secret.load();
                let time_in_force_opt = if payload.time_in_force.is_empty() {
                    None
                } else {
                    Some(payload.time_in_force.as_str())
                };

                if let Err(e) = self.ws.send_order_payload(
                    &api_key,
                    &api_secret,
                    &payload.symbol,
                    &payload.side,
                    Some(&payload.position_side),
                    &payload.order_type,
                    payload.quantity,
                    payload.price,
                    time_in_force_opt,
                    payload.reduce_only,
                    &payload.client_order_id,
                    payload.timestamp,
                ) {
                    println!(
                        "⚠️ [WS-EXECUTOR] Failed to send order, falling back to REST: {}",
                        e
                    );
                } else {
                    // FIX M4-C01: el Ok(()) del write WS sólo significaba
                    // "bytes al buffer del kernel" — SIN ack del exchange.
                    // Confirmar la resolución real antes de prometer éxito
                    // (ORDER_TRADE_UPDATE vía registry; respaldo REST acotado;
                    // NUNCA re-envío — riesgo de duplicación).
                    return self
                        .confirm_ws_dispatch(symbol, &payload.client_order_id)
                        .await;
                }
            }

            // F1.4: se envía EXACTAMENTE la query firmada. Sin reconstrucción (REST Fallback).
            let mut buf = ZeroAllocBuffer::new();
            buf.push_str(self.client.get_base_url());
            buf.push_str("/fapi/v1/order?");
            buf.push_str(&payload.signed_query);
            buf.push_str("&signature=");
            buf.push_str(&payload.signature);

            if buf.is_overflow() {
                // CL-47: la intención ya estaba registrada (la ruta WS la
                // necesita) y esta orden nunca sale: se cierra.
                self.order_registry
                    .mark_local_reject(&payload.client_order_id, payload.timestamp);
                return Err(
                    "SEGURIDAD: query de orden excede el buffer (orden abortada)".to_string(),
                );
            }

            let envio = self.client.execute_order_payload_typed(buf.as_str());
            let res = entry_dispatch::entregar_con_palanca(turno, envio).await;
            match &res {
                Ok((limits, ack)) => {
                    self.update_limits(limits);
                    self.order_registry.apply_ack(ack, payload.timestamp);
                    if !ack.is_filled() && !ack.is_active() {
                        let status_tag = if ack.status.is_empty() {
                            "UNEXPECTED_TERMINAL"
                        } else {
                            &ack.status
                        };
                        println!(
                            "⚠️ [EXECUTION] Orden {} estado final no ejecutable: {} (executed={})",
                            payload.client_order_id, status_tag, ack.executed_qty
                        );
                        return Err(format!(
                            "ORDER_{}: status={}, executed_qty={}",
                            status_tag, status_tag, ack.executed_qty
                        ));
                    }
                    Ok(())
                }
                Err(e) => {
                    // F4-H4: rechazo firme cierra la intención en el OrderRegistry
                    if crate::ioc_evidence::error_cierra_la_intencion(e) {
                        self.order_registry
                            .mark_local_reject(&payload.client_order_id, payload.timestamp);
                    }
                    // N23 (CL-196): un solo registro, con la cabecera de la
                    // respuesta; un 429/418 no es AMBIGUOUS y vuelve tal cual.
                    let e = self.registrar_error(e);
                    // F1.2: error ambiguo (timeout/5xx) — la orden PUEDE existir.
                    // Consultar por clientOrderId ANTES de reportar error: jamás duplicar.
                    if e.starts_with("AMBIGUOUS") {
                        println!(
                            "⏳ [EXECUTION] Timeout ambiguo para {}. Consultando estado real...",
                            payload.client_order_id
                        );
                        if let Ok(ack) = self.query_order(symbol, &payload.client_order_id).await {
                            if ack.is_active() {
                                let _ = self.cancel_order(symbol, &payload.client_order_id).await;
                                println!("🛡️ [EXECUTION] Orden ambigua {} estaba VIVA ({} ejecutado) — cancelada. Sin duplicación.", payload.client_order_id, ack.executed_qty);
                            } else {
                                println!(
                                    "🛡️ [EXECUTION] Orden ambigua {} resuelta: {} (executed={})",
                                    payload.client_order_id, ack.status, ack.executed_qty
                                );
                            }
                        }
                    }
                    Err(e)
                }
            }
        } else {
            Err("No se pudo construir el payload (Volumen 0 o precio inválido)".to_string())
        }
    }

    #[inline(always)]
    async fn execute_raw_qty(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        step_size: f64,
    ) -> Result<(), String> {
        self.execute_raw_qty_with_client_id(symbol, is_long, quantity, step_size, "")
            .await
    }

    #[inline(always)]
    async fn execute_raw_qty_with_client_id(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        step_size: f64,
        client_order_id_param: &str,
    ) -> Result<(), String> {
        let timestamp = self.get_synced_timestamp();
        let _cupo = self.check_rate_limits(timestamp)?;
        self.execute_raw_qty_internal(
            symbol,
            is_long,
            quantity,
            step_size,
            client_order_id_param,
            timestamp,
        )
        .await
        .map(|_| ())
    }

    /// Despacha una orden LIMIT para Market Making.
    #[inline(always)]
    async fn execute_limit_order(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        price: f64,
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        self.validar_entrada_por_retirada(symbol)?;
        let final_quantity = Self::round_to_step_size(quantity, step_size);
        if final_quantity == 0.0 {
            return Err("Volumen 0 despues de round_to_step_size".to_string());
        }

        // FIX #1414: Redondeo direccional de precio (ceil para SELL, floor para BUY)
        let final_price = Self::round_price_to_tick(price, tick_size, !is_long);

        if self.is_paper_trading {
            println!("📝 [PAPER TRADING LOCAL] Ejecutando orden LIMIT de {} para {} @ {}. Cero latencia simulada.", final_quantity, symbol, final_price);
            return Ok(());
        }

        let side = if is_long { SIDE_BUY } else { SIDE_SELL };
        let timestamp = self.get_synced_timestamp();

        let _cupo = self.check_rate_limits(timestamp)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/order?");
        let payload_start = buf.as_str().len();

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&side=");
        buf.push_str(side);
        if self.is_hedge_mode.load(Ordering::Relaxed) {
            buf.push_str("&positionSide=");
            buf.push_str(if is_long { "LONG" } else { "SHORT" });
        }
        buf.push_str("&type=");
        buf.push_str(ORDER_TYPE_LIMIT);
        buf.push_str("&timeInForce=");
        buf.push_str(crate::binance_api::TIME_IN_FORCE_GTX);
        buf.push_str("&quantity=");
        let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
        buf.push_fixed_f64(final_quantity, qty_dec);
        buf.push_str("&price=");
        let tick_dec = crate::fixed_filter::try_count_decimals(tick_size);
        buf.push_fixed_f64(final_price, tick_dec);
        buf.push_str("&newClientOrderId=");
        buf.push_str(client_order_id);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        if buf.is_overflow() {
            return Err("SEGURIDAD: query de orden excede el buffer (orden abortada)".to_string());
        }

        let mut sig_buf = [0u8; 64];

        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();

        // WS Execution Routing (Zero-TLS overhead)
        if self.ws.is_connected() {
            let api_key = self
                .client
                .api_key
                .load()
                .to_str()
                .unwrap_or("")
                .to_string();
            // V4J (punto 1): la via WS (stub, inalcanzable) cruza igual antes de su entrega.
            quantum_arena::dimensionable::cruzar_frontera_de_envio()?;
            if let Err(e) = self.ws.send_order_payload(
                &api_key,
                &api_secret,
                symbol,
                side,
                if self.is_hedge_mode.load(Ordering::Relaxed) {
                    Some(if is_long { "LONG" } else { "SHORT" })
                } else {
                    None
                },
                ORDER_TYPE_LIMIT,
                final_quantity,
                Some(final_price),
                Some(crate::binance_api::TIME_IN_FORCE_GTX),
                false,
                client_order_id,
                timestamp,
            ) {
                println!(
                    "⚠️ [WS-EXECUTOR] Failed to send limit order, falling back to REST: {}",
                    e
                );
            } else {
                return Ok(());
            }
        }

        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        // CAPITAL-UNICO V4J (punto 1): frontera en el ultimo instante antes de la entrega.
        quantum_arena::dimensionable::cruzar_frontera_de_envio()?;
        let res = self.client.execute_order_payload(buf.as_str()).await;
        match &res {
            Ok(limits) => {
                self.update_limits(limits);
                Ok(())
            }
            Err(e) => {
                // F4-H4: rechazo firme cierra la intención en el OrderRegistry
                if crate::ioc_evidence::error_cierra_la_intencion(e) {
                    self.order_registry
                        .mark_local_reject(client_order_id, timestamp);
                }
                // N23 (CL-196): un solo registro, con la cabecera de la respuesta.
                Err(self.registrar_error(e))
            }
        }
    }

    /// GTX, sondeo acotado, cancelación y consulta terminal antes de completar
    /// el remanente como taker. Un resultado incierto no permite otra entrada.
    #[inline(always)]
    async fn execute_maker_chase(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        price: f64,
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        if self.is_paper_trading {
            println!(
                "📝 [PAPER TRADING LOCAL] Ejecutando MAKER_CHASE para {}. Cero latencia simulada.",
                symbol
            );
            return Ok(());
        }

        // 1. Intentar colocar la orden Límite Maker
        let maker_res = self
            .execute_limit_order(
                symbol,
                is_long,
                quantity,
                price,
                step_size,
                tick_size,
                client_order_id,
            )
            .await;
        if let Err(error) = maker_res {
            // The legacy LIMIT transport does not prove non-execution on all
            // error paths. No unconditional full-size MARKET replacement.
            // Even a known rejection needs a typed fallback policy, not Err.
            return Err(format!(
                "MAKER_CHASE_UNVERIFIED: initial maker submission: {error}"
            ));
        }

        // 2. Presupuesto fijo heredado: 100 sondeos de 4ms más scheduling.
        // No es adaptación al espectro temporal ni acredita que 400ms sean
        // inocuos para cualquier intención. La salida temprana es sólo una
        // observación local: todavía se consulta el terminal remoto abajo.
        for _ in 0..100 {
            tokio::time::sleep(std::time::Duration::from_millis(4)).await;
            if let Some(order) = self.order_registry.get(client_order_id) {
                if !order.status.is_active() {
                    break;
                }
            }
        }

        // 3. Solicitar cancelación. Las etiquetas de error legacy sólo ayudan
        // al diagnóstico: ninguna prueba por sí sola ausencia o cancelación.
        // Incluso un DELETE exitoso exige identidad, cantidades válidas y
        // estado terminal en la consulta posterior antes de reemplazar.
        let mut cancel_net_failed = false;
        match self.cancel_order(symbol, client_order_id).await {
            Ok(()) => {}
            Err(e) => {
                let benign = e.contains("-2011")
                    || e.contains("-4002")
                    || e.contains("Unknown order")
                    || e.contains("CANCELLED")
                    || e.contains("CANCELED");
                if benign {
                    println!(
                        "🛡️ [MAKER-CHASE] cancel de {} devolvió etiqueta legacy ({}): no acredita terminal; se exige consulta antes del remanente.",
                        client_order_id, e
                    );
                } else {
                    cancel_net_failed = true;
                    println!(
                        "⚠️ [MAKER-CHASE] cancel de {} falló por RED ({}): la GTX puede seguir VIVA — verificando estado real ANTES de mercadoar el remnant.",
                        client_order_id, e
                    );
                }
            }
        }

        // F1.3 — FIX DOUBLE-FILL: consultar el estado REAL de la orden tras el
        // cancel y mercadear ÚNICAMENTE el remanente (origQty - executedQty).
        // Antes: se mercadeaba la cantidad completa aunque el límite se hubiera
        // llenado parcial o totalmente → posición duplicada (bug crítico de auditoría).
        let executed = match self.query_order(symbol, client_order_id).await {
            Ok(ack) => crate::execution_evidence::terminal_maker_executed_quantity(
                symbol,
                client_order_id,
                &ack,
            )?,
            Err(e) => {
                // Sin estado verificable NO se mercadea nada: a ciegas es el bug
                // original. El remanente se materializa vía reconciliación (F1.7).
                println!("🛑 [MAKER-CHASE] No se pudo verificar estado de {} ({}). Abortando chase SIN market de respaldo para evitar doble-fill.", client_order_id, e);
                if cancel_net_failed {
                    // C-03: el cancel TAMBIÉN falló por red — doble incertidumbre.
                    // El prefijo MAKER_CHASE_UNVERIFIED es el que el host trata en
                    // la rama X-007 (AMBIGUA, god_engine.rs); el token
                    // CANCEL_UNVERIFIED distingue este caso en el forense.
                    return Err(format!("MAKER_CHASE_UNVERIFIED (CANCEL_UNVERIFIED): {}", e));
                }
                return Err(format!("MAKER_CHASE_UNVERIFIED: {}", e));
            }
        };

        let remaining = Self::round_to_step_size((quantity - executed).max(0.0), step_size);
        if executed > 0.0 {
            println!(
                "🛡️ [MAKER-CHASE] {} maker ejecutado {} de {}. Remanente: {}",
                symbol, executed, quantity, remaining
            );
        }
        if remaining <= 0.0 || remaining < step_size {
            // Total o casi total lleno como maker: nada que completar.
            return Ok(());
        }

        // 4. Ejecutar como Taker SOLO el remanente (Market Order). B3.10
        // (auditoría): ID firmado "mcT_" — el remanente taker del maker-chase
        // antes usaba un ID autogenerado y quedaba fuera del diario de fills,
        // sesgando la medición de selección adversa (sólo veíamos los "mc_").
        let mut id_buf = [0u8; 32];
        id_buf[0..4].copy_from_slice(b"mcT_");
        let micros = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros();
        let mut itoa_buf = itoa::Buffer::new();
        let micros_str = itoa_buf.format(micros);
        id_buf[4..4 + micros_str.len()].copy_from_slice(micros_str.as_bytes());
        let remnant_id = std::str::from_utf8(&id_buf[..4 + micros_str.len()]).unwrap_or("mcT_0");
        // V4M (L-A1H): la hija queda ligada a su padre ANTES de enviarse.
        self.hijas_maker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(client_order_id.to_string(), remnant_id.to_string());
        self.order_registry
            .heredar_paredes(client_order_id, remnant_id);
        // CL-46b: el host no resuelve esta orden hija consultando la padre.
        self.execute_raw_qty_with_client_id(symbol, is_long, remaining, step_size, remnant_id)
            .await
            .map_err(|e| crate::ioc_evidence::error_del_remanente(executed, remnant_id, e))
    }

    /// FASE 8: Immediate-Or-Cancel. Intenta llenar limit; si no puede, se cancela automáticamente por Binance.
    #[inline(always)]
    async fn execute_ioc_order(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        price: f64,
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        self.validar_entrada_por_retirada(symbol)?;
        if !quantity.is_finite() || quantity <= 0.0 {
            return Err(
                "SEGURIDAD: quantity inválido (infinito, NaN o <= 0.0). Orden abortada."
                    .to_string(),
            );
        }
        let final_quantity = Self::round_to_step_size(quantity, step_size);
        if final_quantity == 0.0 {
            return Err("Volumen 0".to_string());
        }
        // FIX #1414: Redondeo direccional de precio en órdenes IOC
        let final_price = Self::round_price_to_tick(price, tick_size, !is_long);

        if self.is_paper_trading {
            println!("📝 [PAPER TRADING LOCAL] Ejecutando orden IOC de {} para {} @ {}. Cero latencia simulada.", final_quantity, symbol, final_price);
            return Ok(());
        }

        let side = if is_long { SIDE_BUY } else { SIDE_SELL };
        let timestamp = self.get_synced_timestamp();
        let _cupo = self.check_rate_limits(timestamp)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/order?");
        let payload_start = buf.as_str().len();

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&side=");
        buf.push_str(side);
        if self.is_hedge_mode.load(Ordering::Relaxed) {
            buf.push_str("&positionSide=");
            buf.push_str(if is_long { "LONG" } else { "SHORT" });
        }
        buf.push_str("&type=");
        buf.push_str(ORDER_TYPE_LIMIT);
        buf.push_str("&timeInForce=");
        buf.push_str(TIME_IN_FORCE_IOC);
        buf.push_str("&quantity=");
        let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
        buf.push_fixed_f64(final_quantity, qty_dec);
        buf.push_str("&price=");
        let tick_dec = crate::fixed_filter::try_count_decimals(tick_size);
        buf.push_fixed_f64(final_price, tick_dec);
        buf.push_str("&newClientOrderId=");
        buf.push_str(client_order_id);
        // CL-39: con el ACK por defecto Binance responde `NEW`; con RESULT,
        // el estado TERMINAL de la IOC y su executedQty.
        buf.push_str("&newOrderRespType=RESULT");
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        if buf.is_overflow() {
            return Err("SEGURIDAD: query de orden excede el buffer (orden abortada)".to_string());
        }

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        // CL-39: la intención queda referenciada por clientOrderId justo antes

        // del envío, como en MARKET (F1.5): si la respuesta se pierde, la
        // reconciliación la resuelve por consulta.
        self.order_registry.register_intent(
            client_order_id,
            symbol,
            side,
            if is_long { "LONG" } else { "SHORT" },
            ORDER_TYPE_LIMIT,
            final_quantity,
            timestamp,
        );

        // CL-39: una IOC aceptada NO es un llenado. Antes se devolvía Ok(())
        // ante cualquier 2xx sin leer el cuerpo: una IOC expirada sin
        // ejecución (HTTP 200, EXPIRED, executedQty=0) se confirmaba y dejaba
        // una posición fantasma en el arena; un 5xx o -1007 salía como
        // rechazo y el host revertía una orden que pudo ejecutarse. Ahora
        // decide la evidencia de la propia orden (ver `ioc_evidence`):
        // ejecución > 0 ⇒ Ok; terminal sin ejecución ⇒ IOC_UNFILLED (el host
        // revierte); sin evidencia terminal ⇒ AMBIGUOUS (el host conserva la
        // reserva y reconcilia).
        // CAPITAL-UNICO V4J (punto 1): frontera en el ultimo instante antes de la entrega;
        // retenida, la intencion se cierra (la orden nunca salio).
        self.cruzar_frontera(client_order_id, timestamp)?;
        match self.client.execute_order_payload_body(buf.as_str()).await {
            Ok((limits, body)) => {
                self.update_limits(&limits);
                let resultado =
                    crate::ioc_evidence::clasificar_respuesta_ioc(&body, symbol, client_order_id)?;
                self.order_registry.apply_ack(resultado.ack(), timestamp);
                // Igual que `record_query_resolution`: una instantánea
                // terminal sin ejecución no borra fills ya recibidos por WS.
                if let Some(merged) = self.order_registry.get(client_order_id) {
                    if merged.executed_qty.is_finite() && merged.executed_qty > 0.0 {
                        return Ok(());
                    }
                }
                crate::ioc_evidence::resultado_para_el_host(&resultado, client_order_id)
            }
            Err(e) => {
                // CL-39b: un rechazo firme (la orden nunca existió) cierra la
                // intención; un error ambiguo la deja viva para la consulta.
                if crate::ioc_evidence::error_cierra_la_intencion(&e) {
                    self.order_registry
                        .mark_local_reject(client_order_id, timestamp);
                }
                // N23 (CL-196): un solo registro, con la cabecera de la respuesta.
                Err(self.registrar_error(&e))
            }
        }
    }

    /// FASE 22: Advanced API Exploitation - Iceberg Limit Orders
    #[inline(always)]
    async fn execute_iceberg_limit(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        iceberg_qty: f64,
        price: f64,
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        self.validar_entrada_por_retirada(symbol)?;
        // FMT-220: preserve the API, not an undocumented USD-M capability.
        // This gate precedes paper success, signing, and account/network effects.
        if !crate::binance_api::SUPPORTS_NATIVE_ICEBERG {
            return Err("UNSUPPORTED_NATIVE_ICEBERG: USD-M /fapi/v1/order has no documented icebergQty support".into());
        }
        let final_quantity = Self::round_to_step_size(quantity, step_size);
        if final_quantity == 0.0 {
            return Err("Volumen 0".to_string());
        }

        let final_iceberg_qty = Self::round_to_step_size(iceberg_qty, step_size);
        if final_iceberg_qty == 0.0 {
            return Err("Iceberg Volumen 0".to_string());
        }

        let final_price = Self::round_price_to_tick(price, tick_size, !is_long);

        if self.is_paper_trading {
            println!("📝 [PAPER TRADING LOCAL] Ejecutando orden ICEBERG_LIMIT de {} (Iceberg: {}) para {} @ {}. Cero latencia simulada.", final_quantity, final_iceberg_qty, symbol, final_price);
            return Ok(());
        }

        let side = if is_long { SIDE_BUY } else { SIDE_SELL };
        let timestamp = self.get_synced_timestamp();
        let _cupo = self.check_rate_limits(timestamp)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/order?");
        let payload_start = buf.as_str().len();

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&side=");
        buf.push_str(side);
        if self.is_hedge_mode.load(Ordering::Relaxed) {
            buf.push_str("&positionSide=");
            buf.push_str(if is_long { "LONG" } else { "SHORT" });
        }
        buf.push_str("&type=");
        buf.push_str(ORDER_TYPE_LIMIT);
        buf.push_str("&timeInForce=");
        buf.push_str(crate::binance_api::TIME_IN_FORCE_GTC); // Iceberg requiere GTC
        buf.push_str("&quantity=");
        let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
        buf.push_fixed_f64(final_quantity, qty_dec);
        buf.push_str("&icebergQty=");
        buf.push_fixed_f64(final_iceberg_qty, qty_dec);
        buf.push_str("&price=");
        let tick_dec = crate::fixed_filter::try_count_decimals(tick_size);
        buf.push_fixed_f64(final_price, tick_dec);
        buf.push_str("&newClientOrderId=");
        buf.push_str(client_order_id);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];

        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        // CAPITAL-UNICO V4J (punto 1): frontera en el ultimo instante antes de la entrega.
        quantum_arena::dimensionable::cruzar_frontera_de_envio()?;
        let res = self.client.execute_order_payload(buf.as_str()).await;
        match res {
            Ok(limits) => {
                self.update_limits(&limits);
                Ok(())
            }
            Err(e) => Err(self.registrar_error(&e)),
        }
    }

    /// FASE 13: Reduce-Only Market. Guaranteed to only reduce position, never flip.
    /// F1-028: Ejecución tipada con newOrderRespType=RESULT, register_intent y validación
    /// estricta de executed_qty para prevenir cierres incompletos o ambiguos.
    #[inline(always)]
    async fn execute_reduce_only_market(
        &self,
        symbol: &str,
        is_long_close: bool,
        quantity: f64,
        step_size: f64,
    ) -> Result<(), String> {
        let timestamp = self.get_synced_timestamp();
        let cupo = self
            .check_exit_rate_limits(timestamp, Tramo::Critica(crate::binance_api::COSTE_ORDEN))?;
        self.execute_reduce_only_market_internal(
            symbol,
            is_long_close,
            quantity,
            step_size,
            timestamp,
            &cupo,
        )
        .await
        .map(|_| ())
    }

    /// FASE 8: Native Exchange Trailing Stop Market
    #[inline(always)]
    async fn execute_exchange_trailing_stop(
        &self,
        symbol: &str,
        is_long: bool,
        quantity: f64,
        activation_price: f64,
        callback_rate: f64,
        step_size: f64,
        tick_size: f64,
        client_order_id: &str,
    ) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        let final_quantity = Self::round_to_step_size(quantity, step_size);
        if final_quantity == 0.0 {
            return Err("Volumen 0".to_string());
        }
        let final_price = Self::round_price_to_tick(activation_price, tick_size, is_long);

        // El callbackRate en binance futures debe ser entre 0.1 y 5.
        let safe_callback = callback_rate.clamp(0.1, 5.0);

        if self.is_paper_trading {
            println!("📝 [PAPER TRADING LOCAL] Trailing Stop interceptado para {} @ {}. Se maneja localmente.", symbol, final_price);
            return Ok(());
        }

        // Para cerrar LONG: side = SELL, positionSide = LONG
        // Para cerrar SHORT: side = BUY, positionSide = SHORT
        let side = if is_long { SIDE_SELL } else { SIDE_BUY };
        let timestamp = self.get_synced_timestamp();
        // CL-20: pierna PROTECTORA, inherentemente reductora (positionSide en
        // hedge, reduceOnly en one-way): el kill-switch no la bloquea (mismo
        // principio que CL-3). Si el aplanado falla, la posición conserva
        // su protección en vez de quedar desnuda. La cuota sigue aplicando.
        let cupo = self.check_exit_rate_limits(
            timestamp,
            Tramo::Critica(crate::binance_api::COSTE_PIERNA_ALGO),
        )?;

        let mut buf = ZeroAllocBuffer::new();
        // OCO-F5: TRAILING_STOP_MARKET es tipo condicional — bloqueado en
        // /fapi/v1/order (-4120) desde la migración al servicio de Algo
        // (2025-12-09). activationPrice/callbackRate mantienen sus nombres.
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/algoOrder?");
        let payload_start = buf.as_str().len();

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&side=");
        buf.push_str(&side);
        // R3.1 (consistencia con place_algo_leg/execute_oco_order): en HEDGE,
        // positionSide hace la orden inherentemente reductora; en ONE-WAY,
        // positionSide está prohibido (-4061) y la protección correcta es
        // reduceOnly=true — sin él, un trailing sobre qty desincronizada
        // podría ABRIR/invertir posición en cuentas one-way.
        if self.is_hedge_mode.load(Ordering::Relaxed) {
            buf.push_str("&positionSide=");
            buf.push_str(if is_long { "LONG" } else { "SHORT" });
        } else {
            buf.push_str("&reduceOnly=true");
        }
        buf.push_str("&algoType=CONDITIONAL");
        buf.push_str("&type=TRAILING_STOP_MARKET");
        buf.push_str("&quantity=");
        let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
        buf.push_fixed_f64(final_quantity, qty_dec);
        buf.push_str("&activationPrice=");
        let tick_dec = crate::fixed_filter::try_count_decimals(tick_size);
        buf.push_fixed_f64(final_price, tick_dec);
        buf.push_str("&callbackRate=");
        buf.push_f64(safe_callback);
        buf.push_str("&clientAlgoId=");
        buf.push_str(client_order_id);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.client.execute_order_payload(buf.as_str()).await;
        match res {
            Ok(limits) => {
                self.update_limits(&limits);
                Ok(())
            }
            Err(e) => Err(cupo.registrar_fallo(&e)),
        }
    }

    /// FASE 12: Parallel OCO Tensor Execution
    #[inline(always)]
    async fn execute_oco_order(
        &self,
        symbol: &str,
        is_long_close: bool, // true if closing a long (Side = SELL)
        quantity: f64,
        take_profit_price: f64,
        stop_loss_price: f64,
        step_size: f64,
        tick_size: f64,
        base_client_id: &str,
    ) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        let final_quantity = Self::round_to_step_size(quantity, step_size);
        if final_quantity == 0.0 {
            return Err("Volumen 0".to_string());
        }

        // D-630 (DÉCIMA OLA): ambas piernas usaban la misma dirección de
        // redondeo. Eso dejaba el TP alejándose de la entrada (correcto) y el SL
        // ACERCÁNDOSE a ella (incorrecto: más ajustado que el piso
        // anti-difusivo). La ruta de reintento reutiliza estos dos valores.
        let final_tp =
            Self::round_target_away_from_entry(take_profit_price, tick_size, is_long_close);
        let final_sl = Self::round_stop_away_from_entry(stop_loss_price, tick_size, is_long_close);

        if self.is_paper_trading {
            println!("📝 [PAPER TRADING LOCAL] OCO Limit/Stop interceptada para {} @ TP: {} / SL: {}. Se maneja localmente.", symbol, final_tp, final_sl);
            return Ok(());
        }

        if self.objetivo_paciente {
            let id = format!("{base_client_id}_SL");
            let stop = || {
                self.place_algo_leg(
                    symbol,
                    is_long_close,
                    "STOP_MARKET",
                    quantity,
                    stop_loss_price,
                    step_size,
                    tick_size,
                    &id,
                    false,
                    false,
                )
            };
            // Binance sólo admite un cierre total por lado. Si rechaza el de una segunda entrada en la
            // misma moneda, o se perdió el acuse del primero, manda el que ya está puesto.
            if stop().await.is_err() {
                let puesto = self.tiene_cierre_total(symbol, is_long_close).await;
                if puesto != Ok(true) {
                    if let Err(e) = stop().await {
                        // Sin lectura, el propio rechazo dice que ya hay un cierre total en este sentido.
                        let repetido =
                            trae_codigo(&e, crate::order_types::error_codes::CIERRE_TOTAL_REPETIDO);
                        if !(pierna_ya_existe(&e) || puesto.is_err() && repetido) {
                            return Err(e);
                        }
                    }
                }
            }
            // Tras el ACK del stop, un fallo exclusivo del TP no puede provocar
            // el rollback del SL ni el cierre de emergencia de la entrada.
            let objetivo = match self.get_symbol_filter(symbol).await {
                Ok(filtro) => {
                    self.conciliar_objetivo(symbol, is_long_close, final_quantity, final_tp, filtro)
                        .await
                }
                Err(e) => Err(e),
            };
            if objetivo != Ok(0.0) {
                eprintln!("[TP] {symbol} con stop confirmado y objetivo pendiente: {objetivo:?}");
                quantum_arena::protection_health::mark_dirty();
            }
            return Ok(());
        }

        let side = if is_long_close { SIDE_SELL } else { SIDE_BUY };
        let timestamp = self.get_synced_timestamp();
        // CL-20: pierna PROTECTORA, inherentemente reductora (positionSide en
        // hedge, reduceOnly en one-way): el kill-switch no la bloquea (mismo
        // principio que CL-3). Si el aplanado falla, la posición conserva
        // su protección en vez de quedar desnuda. La cuota sigue aplicando.
        let cupo = self.check_exit_rate_limits(
            timestamp,
            Tramo::Critica(crate::binance_api::COSTE_PIERNA_ALGO.por(2)),
        )?;

        let base_url = self.client.get_base_url();

        // R3.1 — modo de posición condicional: en HEDGE, positionSide LONG/SHORT
        // hace la orden inherentemente reductora (Binance RECHAZA reduceOnly
        // combinado con positionSide). En ONE-WAY, positionSide está prohibido
        // (-4061) y la protección correcta es reduceOnly=true. Antes las
        // piernas enviaban positionSide incondicionalmente: toda cuenta one-way
        // recibía el bracket entero rechazado — posición desnuda.
        let is_hedge = self.is_hedge_mode.load(Ordering::Relaxed);
        let (position_side_q, reduce_only_q) = if is_hedge {
            (
                format!(
                    "&positionSide={}",
                    if is_long_close { "LONG" } else { "SHORT" }
                ),
                String::new(),
            )
        } else {
            (String::new(), "&reduceOnly=true".to_string())
        };

        // 1. Build Stop Loss Order (STOP_MARKET)
        //
        // OCO-F5 (migración Algo Orders, efectiva 2025-12-09): Binance
        // bloqueó los tipos condicionales en /fapi/v1/order con -4120
        // ("Order type not supported for this endpoint"). STOP_MARKET,
        // TAKE_PROFIT_MARKET, STOP, TAKE_PROFIT y TRAILING_STOP_MARKET
        // viven ahora en el servicio de Algo: POST /fapi/v1/algoOrder con
        // algoType=CONDITIONAL, triggerPrice (antes stopPrice) y
        // clientAlgoId (antes newClientOrderId). Esquema validado
        // empíricamente contra testnet — ver src/bin/oco_probe.rs.
        let mut sl_buf = ZeroAllocBuffer::new();
        sl_buf.push_str(base_url);
        sl_buf.push_str("/fapi/v1/algoOrder?");
        let sl_payload_start = sl_buf.as_str().len();
        sl_buf.push_str("symbol=");
        sl_buf.push_str(symbol);
        sl_buf.push_str("&side=");
        sl_buf.push_str(side);
        sl_buf.push_str(&position_side_q);
        sl_buf.push_str(&reduce_only_q);
        sl_buf.push_str("&algoType=CONDITIONAL");
        sl_buf.push_str("&type=STOP_MARKET");
        let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
        let tick_dec = crate::fixed_filter::try_count_decimals(tick_size);
        sl_buf.push_str("&quantity=");
        sl_buf.push_fixed_f64(final_quantity, qty_dec);
        sl_buf.push_str("&triggerPrice=");
        sl_buf.push_fixed_f64(final_sl, tick_dec);
        sl_buf.push_str("&clientAlgoId=");
        sl_buf.push_str(&format!("{}_SL", base_client_id));
        sl_buf.push_str("&timestamp=");
        sl_buf.push_u64(timestamp);

        // 2. Build Take Profit Order (TAKE_PROFIT_MARKET)
        let mut tp_buf = ZeroAllocBuffer::new();
        tp_buf.push_str(base_url);
        tp_buf.push_str("/fapi/v1/algoOrder?");
        let tp_payload_start = tp_buf.as_str().len();
        tp_buf.push_str("symbol=");
        tp_buf.push_str(symbol);
        tp_buf.push_str("&side=");
        tp_buf.push_str(side);
        tp_buf.push_str(&position_side_q);
        tp_buf.push_str(&reduce_only_q);
        tp_buf.push_str("&algoType=CONDITIONAL");
        tp_buf.push_str("&type=TAKE_PROFIT_MARKET");
        tp_buf.push_str("&quantity=");
        tp_buf.push_fixed_f64(final_quantity, qty_dec);
        tp_buf.push_str("&triggerPrice=");
        tp_buf.push_fixed_f64(final_tp, tick_dec);
        tp_buf.push_str("&clientAlgoId=");
        tp_buf.push_str(&format!("{}_TP", base_client_id));
        tp_buf.push_str("&timestamp=");
        tp_buf.push_u64(timestamp);

        let mut confirmed_sl_id: Option<String> = None;
        let mut confirmed_tp_id: Option<String> = None;

        let api_secret = self.api_secret.load();

        let mut sig_buf_sl = [0u8; 64];
        let sl_payload = &sl_buf.as_str()[sl_payload_start..];
        sign_payload_to_buffer(sl_payload, &api_secret, &mut sig_buf_sl);
        sl_buf.push_str("&signature=");
        sl_buf.push_str(unsafe { std::str::from_utf8_unchecked(&sig_buf_sl) });

        let mut sig_buf_tp = [0u8; 64];
        let tp_payload = &tp_buf.as_str()[tp_payload_start..];
        sign_payload_to_buffer(tp_payload, &api_secret, &mut sig_buf_tp);
        tp_buf.push_str("&signature=");
        tp_buf.push_str(unsafe { std::str::from_utf8_unchecked(&sig_buf_tp) });

        // Fire both simultaneously to minimize latency
        let (sl_res, tp_res) = tokio::join!(
            self.client.execute_order_payload(sl_buf.as_str()),
            self.client.execute_order_payload(tp_buf.as_str())
        );
        // N23 (CL-196): el error de cada pierna pasa una vez por
        // `registrar_error`, con su cabecera y el cupo de las dos aún vivo;
        // N24 (CL-201): una pierna sin respuesta deja su coste como usado.
        let mut sl_res =
            sl_res.map_err(|e| cupo.registrar_fallo_de(&e, crate::binance_api::COSTE_PIERNA_ALGO));
        let mut tp_res =
            tp_res.map_err(|e| cupo.registrar_fallo_de(&e, crate::binance_api::COSTE_PIERNA_ALGO));

        if let Ok(limits) = &sl_res {
            self.update_limits(limits);
            confirmed_sl_id = Some(format!("{}_SL", base_client_id));
        }
        if let Ok(limits) = &tp_res {
            self.update_limits(limits);
            confirmed_tp_id = Some(format!("{}_TP", base_client_id));
        }

        // N5 (CL-179): las dos piernas ya respondieron y salen del libro en
        // vuelo antes de los reintentos y cancelaciones, que piden su propio
        // cupo. Las dos dejaron ya su uso: la de 2xx por `update_limits`, la
        // de error por `registrar_error` (N23, CL-196) y la que salió sin
        // respuesta como coste perdido (N24, CL-201), salvo un 429/418, al
        // que gobierna su Retry-After.
        drop(cupo);

        // Reintentar sólo lo que falló. Si falta el SL se retira el TP y
        // decide el host. Si sólo falta el TP, el vigilante lo completa.
        if sl_res.is_err() || tp_res.is_err() {
            let sl_down = sl_res.is_err();
            let tp_down = tp_res.is_err();
            // OCO-F1: antes solo se imprimían los booleanos — el cuerpo real
            // del rechazo de Binance (código -2022/-1111/-4061...) se perdía
            // y el diagnóstico forense era imposible.
            println!(
                "⚠️ [OCO] Pierna(s) fallida(s) (SL={}, TP={}). Reintentando... SL_err={:?} TP_err={:?}",
                sl_down,
                tp_down,
                sl_res.as_ref().err(),
                tp_res.as_ref().err()
            );
            // D-02 — RETRY CON REGENERACIÓN COMPLETA (5º informe): el retry
            // anterior reenviaba el MISMO buffer firmado — timestamp vencido
            // (-1021). Ahora: nuevo timestamp NTP y nueva firma HMAC.
            //
            // LG-6 (Línea G, G040): el reintento conserva el MISMO clientAlgoId.
            // Un error AMBIGUOUS (timeout de red) no prueba que la pierna no
            // exista: con un id nuevo (_SLR/_TPR) el reintento podía dejar dos
            // SL o dos TP de cantidad completa. Con el mismo id, si la primera
            // llegó al exchange el reintento devuelve «id duplicado» (-4116) y
            // eso CONFIRMA la pierna (`pierna_ya_existe`).
            let ts_retry = self.get_synced_timestamp();
            let retry_secret = self.api_secret.load();

            if sl_down {
                let mut rb = ZeroAllocBuffer::new();
                rb.push_str(base_url);
                rb.push_str("/fapi/v1/algoOrder?");
                let rp = rb.as_str().len();
                rb.push_str("symbol=");
                rb.push_str(symbol);
                rb.push_str("&side=");
                rb.push_str(side);
                rb.push_str(&position_side_q);
                rb.push_str(&reduce_only_q);
                let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
                let tick_dec = crate::fixed_filter::try_count_decimals(tick_size);
                rb.push_str("&algoType=CONDITIONAL");
                rb.push_str("&type=STOP_MARKET");
                rb.push_str("&quantity=");
                rb.push_fixed_f64(final_quantity, qty_dec);
                rb.push_str("&triggerPrice=");
                rb.push_fixed_f64(final_sl, tick_dec);
                rb.push_str("&clientAlgoId=");
                rb.push_str(&format!("{}_SL", base_client_id));
                rb.push_str("&timestamp=");
                rb.push_u64(ts_retry);
                let mut rsb = [0u8; 64];
                sign_payload_to_buffer(&rb.as_str()[rp..], &retry_secret, &mut rsb);
                rb.push_str("&signature=");
                rb.push_str(unsafe { std::str::from_utf8_unchecked(&rsb) });
                // N5 (CL-178): si la primera pierna recibió un 429/418, el
                // reintento no sale (seguía enviando dentro del cooldown).
                // CL-179: pide su cupo crítico, soltado tras la respuesta.
                // CL-182: la cabecera se registra con el cupo vivo.
                sl_res = match self.check_exit_rate_limits(
                    self.get_synced_timestamp(),
                    Tramo::Critica(crate::binance_api::COSTE_PIERNA_ALGO),
                ) {
                    Ok(cupo) => self
                        .client
                        .execute_order_payload(rb.as_str())
                        .await
                        .map_err(|e| cupo.registrar_fallo(&e))
                        .inspect(|limits| self.update_limits(limits)),
                    Err(e) => Err(e),
                };
                if let Err(e) = &sl_res {
                    if pierna_ya_existe(e) {
                        // Su cabecera ya entró por `registrar_error` (N23); aquí
                        // sólo el reinicio F1-005 de los 429, como antes.
                        let limits = crate::client::BinanceRateLimits::default();
                        self.update_limits(&limits);
                        sl_res = Ok(limits);
                    }
                }
                if sl_res.is_ok() {
                    confirmed_sl_id = Some(format!("{}_SL", base_client_id));
                }
            }
            if tp_down {
                let mut rb = ZeroAllocBuffer::new();
                rb.push_str(base_url);
                rb.push_str("/fapi/v1/algoOrder?");
                let rp = rb.as_str().len();
                rb.push_str("symbol=");
                rb.push_str(symbol);
                rb.push_str("&side=");
                rb.push_str(side);
                rb.push_str(&position_side_q);
                rb.push_str(&reduce_only_q);
                let qty_dec = crate::fixed_filter::try_count_decimals(step_size);
                let tick_dec = crate::fixed_filter::try_count_decimals(tick_size);
                rb.push_str("&algoType=CONDITIONAL");
                rb.push_str("&type=TAKE_PROFIT_MARKET");
                rb.push_str("&quantity=");
                rb.push_fixed_f64(final_quantity, qty_dec);
                rb.push_str("&triggerPrice=");
                rb.push_fixed_f64(final_tp, tick_dec);
                rb.push_str("&clientAlgoId=");
                rb.push_str(&format!("{}_TP", base_client_id));
                rb.push_str("&timestamp=");
                rb.push_u64(ts_retry);
                let mut rsb = [0u8; 64];
                sign_payload_to_buffer(&rb.as_str()[rp..], &retry_secret, &mut rsb);
                rb.push_str("&signature=");
                rb.push_str(unsafe { std::str::from_utf8_unchecked(&rsb) });
                // N5 (CL-178): si la primera pierna recibió un 429/418, el
                // reintento no sale (seguía enviando dentro del cooldown).
                // CL-179: pide su cupo crítico, soltado tras la respuesta.
                // CL-182: la cabecera se registra con el cupo vivo.
                tp_res = match self.check_exit_rate_limits(
                    self.get_synced_timestamp(),
                    Tramo::Critica(crate::binance_api::COSTE_PIERNA_ALGO),
                ) {
                    Ok(cupo) => self
                        .client
                        .execute_order_payload(rb.as_str())
                        .await
                        .map_err(|e| cupo.registrar_fallo(&e))
                        .inspect(|limits| self.update_limits(limits)),
                    Err(e) => Err(e),
                };
                if let Err(e) = &tp_res {
                    if pierna_ya_existe(e) {
                        // Su cabecera ya entró por `registrar_error` (N23); aquí
                        // sólo el reinicio F1-005 de los 429, como antes.
                        let limits = crate::client::BinanceRateLimits::default();
                        self.update_limits(&limits);
                        tp_res = Ok(limits);
                    }
                }
                if tp_res.is_ok() {
                    confirmed_tp_id = Some(format!("{}_TP", base_client_id));
                }
            }
        }

        if let (Ok(_), Err(error)) = (&sl_res, &tp_res) {
            // No desarmar el stop ni reenviar el par por un fallo del objetivo.
            quantum_arena::protection_health::mark_dirty();
            eprintln!("[TP] {symbol} con stop confirmado y objetivo pendiente: {error}");
            return Ok(());
        }

        if sl_res.is_err() && tp_res.is_err() {
            // OCO-F1: propagar el rechazo EXACTO de cada pierna al caller
            // (el retry del motor y el emergency-close necesitan el código
            // para decidir; el log necesita el cuerpo para el forense).
            let sl_e = sl_res.as_ref().err().cloned().unwrap_or_default();
            let tp_e = tp_res.as_ref().err().cloned().unwrap_or_default();
            return Err(format!(
                "Ambas órdenes OCO fallaron. SL_err: {} | TP_err: {}",
                sl_e, tp_e
            ));
        }
        if sl_res.is_err() || tp_res.is_err() {
            // D-416: Cancelar el client_order_id exacto que fue confirmado en Binance.
            // LG-6 (G040): un fallo de cancelación ya no se informa como
            // cancelado: queda en `pendientes` y marca la protección como sucia
            // para que el vigilante la audite enseguida.
            let mut cancelled_ids = Vec::new();
            let mut pendientes = Vec::new();
            let confirmadas = [
                (sl_res.is_ok(), confirmed_sl_id.as_ref()),
                (tp_res.is_ok(), confirmed_tp_id.as_ref()),
            ];
            for (ok, id) in confirmadas {
                if let (true, Some(id)) = (ok, id) {
                    match self.cancel_algo_order(symbol, id).await {
                        Ok(()) => cancelled_ids.push(id.clone()),
                        Err(e) => pendientes.push(format!("{id}: {e}")),
                    }
                }
            }
            if !pendientes.is_empty() {
                quantum_arena::protection_health::mark_dirty();
            }
            let failed_e = if sl_res.is_err() {
                sl_res.as_ref().err().cloned().unwrap_or_default()
            } else {
                tp_res.as_ref().err().cloned().unwrap_or_default()
            };
            return Err(format!(
                "OCO PARCIAL: pierna fallida tras retry ({}); pierna(s) confirmada(s) [{}] cancelada(s); cancelaciones pendientes [{}]. Posición SIN protección — aplanar o alertar.",
                failed_e,
                cancelled_ids.join(", "),
                pendientes.join(" | ")
            ));
        }
        Ok(())
    }

    /// Cancela una orden activa usando el client_order_id
    #[inline(always)]
    async fn cancel_order(&self, symbol: &str, client_order_id: &str) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        if self.is_paper_trading {
            println!(
                "📝 [PAPER TRADING LOCAL] Orden Cancelada: {} en {}",
                client_order_id, symbol
            );
            return Ok(());
        }

        let timestamp = self.get_synced_timestamp();

        let cupo = self.check_exit_rate_limits(
            timestamp,
            Tramo::Critica(crate::binance_api::COSTE_CANCELACION),
        )?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/order?");
        let payload_start = buf.as_str().len();

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&origClientOrderId=");
        buf.push_str(client_order_id);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.client.cancel_order_payload(buf.as_str()).await;
        match res {
            Ok(limits) => {
                self.update_limits(&limits);
                Ok(())
            }
            Err(e) => Err(cupo.registrar_fallo(&e)),
        }
    }

    /// Cancela todas las órdenes activas en Binance para un símbolo específico
    #[inline(always)]
    async fn cancel_all_symbol_orders(&self, symbol: &str) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        if self.is_paper_trading {
            println!(
                "📝 [PAPER TRADING LOCAL] Todas las órdenes canceladas en {}",
                symbol
            );
            return Ok(());
        }

        let timestamp = self.get_synced_timestamp();
        let cupo = self.check_exit_rate_limits(
            timestamp,
            Tramo::Critica(crate::binance_api::COSTE_CANCELACION),
        )?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/allOpenOrders?");
        let payload_start = buf.as_str().len();

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.client.cancel_order_payload(buf.as_str()).await;
        match res {
            Ok(limits) => {
                self.update_limits(&limits);
            }
            Err(e) => {
                return Err(cupo.registrar_fallo(&e));
            }
        }
        // N5 (CL-179): el DELETE ya respondió; la purga algo pide su cupo.
        drop(cupo);
        // OCO-F5: las órdenes TP/SL condicionales viven en el servicio de
        // Algo y SOBREVIVEN a /fapi/v1/allOpenOrders. Sin esta segunda purga,
        // todo cierre de posición dejaba triggers vivos que disparaban
        // closes fantasmas sobre posiciones ya aplanadas.
        self.cancel_all_algo_open_orders(symbol).await
    }

    /// D-371: Cancela quirúrgicamente únicamente las órdenes OCO asociadas a la posición especificada
    ///
    /// OCO-F5: los brackets son órdenes ALGO que (a) NO aparecen en
    /// /fapi/v1/openOrders ni en el order_registry alimentado por
    /// ORDER_TRADE_UPDATE, y (b) NO se cancelan por DELETE /fapi/v1/order.
    /// La fuente de verdad es /fapi/v1/openAlgoOrders y el cancel es
    /// DELETE /fapi/v1/algoOrder por algoId, filtrando por positionSide.
    #[inline(always)]
    async fn cancel_position_oco_orders(
        &self,
        symbol: &str,
        is_long: bool,
    ) -> Result<usize, String> {
        let open_algo = self.fetch_open_algo_orders(symbol).await?;
        let hedge = self.is_hedge_mode.load(Ordering::SeqCst);
        let mut canceled = 0;
        let mut fallidas: Vec<String> = Vec::new();
        for a in open_algo {
            // D-698: `positionSide` vacío no es «coincide». En modo one-way el
            // exchange no lo informa y sólo existe una posición por símbolo, así
            // que la pierna es nuestra; en modo hedge un vacío es DESCONOCIDO y
            // cancelarlo podía dejar desnuda la posición del lado contrario.
            // I-14 (N34): el vigilante usa el mismo predicado para saber qué
            // piernas canceló una purga pendiente.
            let matches_side = crate::vigilante::pierna_del_lado(&a.position_side, is_long, hedge);
            if a.position_side.is_empty() && hedge {
                fallidas.push(format!(
                    "{} sin positionSide en modo hedge (algoId {}) — no se cancela a ciegas",
                    symbol, a.algo_id
                ));
                continue;
            }
            if matches_side {
                // D-698: el fallo YA NO se traga. Antes `is_ok()` descartaba el
                // error y la función devolvía `Ok(0)`: los tres llamadores
                // (rollback del bracket, purga tras cierre y purga de huérfanas)
                // informaban «brackets purgados» con las piernas vivas, y una
                // pierna vieja disparaba sobre la posición SIGUIENTE.
                match self
                    .cancel_algo_order_ids(symbol, a.algo_id, &a.client_algo_id)
                    .await
                {
                    Ok(()) => canceled += 1,
                    Err(e) => fallidas.push(format!(
                        "{} algoId {} clientAlgoId {}: {}",
                        symbol, a.algo_id, a.client_algo_id, e
                    )),
                }
            }
        }
        if self.usa_objetivo_paciente() {
            for orden in self.fetch_open_orders(symbol).await? {
                if orden.symbol == symbol && orden.lado_objetivo(hedge) == Some(is_long) {
                    match self.cancelar_objetivo(&orden).await {
                        Ok(()) => canceled += 1,
                        Err(e) => fallidas.push(e),
                    }
                }
            }
        }
        if !fallidas.is_empty() {
            return Err(format!(
                "cancelaciones de piernas fallidas ({} ok, {} pendientes): {}",
                canceled,
                fallidas.len(),
                fallidas.join(" · ")
            ));
        }
        Ok(canceled)
    }

    /// F1.2/F1.3: GET /fapi/v1/order por origClientOrderId — estado REAL de la orden.
    /// Fuente de verdad para maker-chase y resolución de timeouts ambiguos.
    async fn query_order(&self, symbol: &str, client_order_id: &str) -> Result<OrderAck, String> {
        exigir_moneda_del_bot(symbol)?;
        if self.is_paper_trading {
            // En paper no hay exchange: fingir orden nueva sin fills.
            return Ok(OrderAck {
                symbol: symbol.to_string(),
                client_order_id: client_order_id.to_string(),
                orig_qty: 0.0,
                executed_qty: 0.0,
                status: "NEW".to_string(),
                ..Default::default()
            });
        }

        let timestamp = self.get_synced_timestamp();

        let cupo = self.check_exit_rate_limits(
            timestamp,
            Tramo::Critica(crate::binance_api::COSTE_CONSULTA_ORDEN),
        )?;

        let mut buf = ZeroAllocBuffer::new();
        // CL-213: la base del entorno sale de `get_base_url` (antes, dos hosts
        // literales), como el resto del aplanado, que ahora consulta su cierre.
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/order?");
        let payload_start = buf.as_str().len();

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&origClientOrderId=");
        buf.push_str(client_order_id);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.client.get_payload(buf.as_str()).await;
        match res {
            Ok((limits, body)) => {
                self.update_limits(&limits);
                crate::execution_evidence::parse_query_order_response(
                    &body,
                    symbol,
                    client_order_id,
                )
            }
            Err(e) => Err(cupo.registrar_fallo(&e)),
        }
    }

    async fn fetch_server_time(&self) -> Result<i64, String> {
        // N20 (CL-187): sólo el freno; pesa 1 y fija el reloj del arranque,
        // que con el freno cae a la hora local (god_engine.rs) y corrige el NTP.
        self.check_backoff(self.get_synced_timestamp())?;
        let base_url = self.client.get_base_url();
        let url = format!("{}/fapi/v1/time", base_url);

        match self.client.get_payload(&url).await {
            Ok((limits, text)) => {
                self.update_limits(&limits);
                if let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) {
                    if let Some(time) = json["serverTime"].as_i64() {
                        return Ok(time);
                    }
                }
                Err(format!("serverTime not found in response. Text: {}", text))
            }
            Err(e) => Err(self.registrar_error(&e)),
        }
    }

    async fn fetch_open_positions(&self) -> Result<Vec<ActivePosition>, String> {
        let timestamp = self.get_synced_timestamp();

        let cupo = self.check_exit_rate_limits(timestamp, Tramo::Lectura)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v2/positionRisk?");
        let payload_start = buf.as_str().len();

        buf.push_str("timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        let res = self.get_payload_account(buf.as_str(), &cupo).await;
        match res {
            Ok((limits, text)) => {
                self.update_limits(&limits);
                let filas = crate::execution_evidence::parse_active_positions(&text)?;
                filas_del_bot(filas, None, |p| &p.symbol)
            }
            Err(e) => Err(e),
        }
    }

    async fn fetch_account_balance(&self) -> Result<f64, String> {
        // CAPITAL-UNICO V2: el SALDO de la misma lectura que usa el puente.
        // V3: el cero de 3a llega al puente, pero aquí sigue fallando cerrado.
        let l = self.fetch_account_lectura().await?;
        match l.rechazo_arranque {
            Some(e) => Err(e),
            None => Ok(l.saldo),
        }
    }

    async fn fetch_account_lectura(&self) -> Result<crate::puente_cuenta::LecturaCuenta, String> {
        let (text, _) = self.fetch_account_texto().await?;
        Self::parsear_lectura_cuenta(&text)
    }

    async fn set_leverage(&self, symbol: &str, leverage: u32) -> Result<(), String> {
        exigir_moneda_del_bot(symbol)?;
        if symbol.is_empty() || !(1..=crate::binance_api::MAX_INITIAL_LEVERAGE).contains(&leverage)
        {
            return Err("SEGURIDAD: símbolo vacío o leverage fuera del dominio USD-M".into());
        }
        if self.is_paper_trading {
            return Ok(());
        }
        let candado = {
            let clave = symbol.to_ascii_uppercase();
            let tabla = self.active_leverage.lock();
            let mut tabla = tabla.map_err(|_| "palancas inaccesibles")?;
            tabla.entry(clave).or_default().clone()
        };
        let mut guardia = candado.lock_owned().await;
        let (conectado, marca) = self.client.testigo_palanca(symbol);
        let previa = guardia.take();
        let vigente = || marca.upgrade().ok_or("cambió la cuenta");
        let confirmar = |mut turno: entry_dispatch::Turno| {
            vigente()?;
            *turno = Some((leverage, marca.clone()));
            let _ = entry_dispatch::TURNO_PALANCA.try_with(|p| p.set(Some(turno)));
            Ok(())
        };
        if conectado && matches!(previa, Some((v, m)) if v == leverage && m.ptr_eq(&marca)) {
            return confirmar(guardia);
        }
        let timestamp = self.get_synced_timestamp();

        let _cupo = self.check_rate_limits(timestamp)?;
        vigente()?.store(leverage, Ordering::Release);

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/leverage?");

        let payload_start = buf.as_str().len();
        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&leverage=");
        buf.push_u64(leverage as u64);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        let api_secret = self.api_secret.load();
        sign_payload_to_buffer(payload, &api_secret, &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        // CAPITAL-UNICO V4J (punto 1): el cambio de apalancamiento que acompana una apertura
        // guardada cruza la misma frontera (sin espera hasta la entrega). Fuera de una entrada
        // guardada cruza siempre.
        quantum_arena::dimensionable::cruzar_frontera_de_envio()?;
        let res = self.client.post_payload(buf.as_str()).await;
        match res {
            Ok((limits, text)) => {
                self.update_limits(&limits);
                crate::binance_api::validate_leverage_confirmation(&text, symbol, leverage)?;
                confirmar(guardia)
            }
            Err(e) => Err(self.registrar_error(&e)),
        }
    }

    async fn fetch_commission_rate(&self, symbol: &str) -> Result<(f64, f64), String> {
        let timestamp = self.get_synced_timestamp();

        let cupo = self.check_exit_rate_limits(timestamp, Tramo::Lectura)?;

        let mut buf = ZeroAllocBuffer::new();
        buf.push_str(self.client.get_base_url());
        buf.push_str("/fapi/v1/commissionRate?");
        let payload_start = buf.as_str().len();

        buf.push_str("symbol=");
        buf.push_str(symbol);
        buf.push_str("&timestamp=");
        buf.push_u64(timestamp);

        let mut sig_buf = [0u8; 64];
        let payload = &buf.as_str()[payload_start..];
        sign_payload_to_buffer(payload, &self.api_secret.load(), &mut sig_buf);
        let signature = unsafe { std::str::from_utf8_unchecked(&sig_buf) };
        buf.push_str("&signature=");
        buf.push_str(signature);

        match self.get_payload_account(buf.as_str(), &cupo).await {
            Ok((limits, text)) => {
                self.update_limits(&limits);
                // A parseable float can still be NaN/Inf. Only a complete,
                // finite observation for this symbol may reach live fee state.
                crate::execution_evidence::parse_commission_rates(&text, symbol)
            }
            Err(e) => Err(e),
        }
    }

    async fn fetch_exchange_info(&self, symbol: &str) -> Result<f64, String> {
        let filter = self.get_symbol_filter(symbol).await?;
        Ok(filter.min_notional)
    }
}

/// LG-6 (Línea G, G040) — ¿EL ERROR DEL REINTENTO PRUEBA QUE LA PIERNA EXISTE?
///
/// El reintento de una pierna OCO reenvía el MISMO `clientAlgoId`. Si el
/// primer envío llegó al exchange (aunque la respuesta se perdiera), el
/// exchange rechaza el duplicado con -4116 («ClientOrderId is duplicated»):
/// eso confirma la pierna. Cualquier otro error, incluido un AMBIGUOUS, no la
/// confirma.
#[inline]
fn pierna_ya_existe(err: &str) -> bool {
    trae_codigo(err, crate::order_types::error_codes::DUPLICATED_ORDER)
}

/// ¿El error trae el código de Binance `codigo`? En las tres formas en que
/// el cliente lo deja: `"code":N` y `"code": N` (cuerpo JSON citado) o
/// `code=N` (`parse_reject_body`). El código debe terminar ahí: -41160 no es
/// -4116.
fn trae_codigo(err: &str, codigo: i64) -> bool {
    let compacto = format!("\"code\":{codigo}");
    let espaciado = format!("\"code\": {codigo}");
    let rechazo = format!("code={codigo}");
    let termina_codigo = |marca: &str| {
        err.match_indices(marca)
            .any(|(i, _)| !err[i + marca.len()..].starts_with(|c: char| c.is_ascii_digit()))
    };
    termina_codigo(&compacto) || termina_codigo(&espaciado) || termina_codigo(&rechazo)
}

/// CL-212 (N49): lo que prueba la respuesta del cierre de una pierna en
/// `aplanar_cuenta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrasCierre {
    /// El ACK prueba que la pierna entera se cerró (`tras_ack_de_cierre`).
    Cerrada,
    /// No se sabe si sigue abierta: X-026 relee positionRisk. Con `reenviar`,
    /// si la pierna sigue abierta se cierra con la cantidad fresca; sin él (el
    /// cierre sigue vivo en el exchange) sólo se confirma si quedó plana.
    Resnapshot { reenviar: bool },
    /// Rechazo o fallo sin re-snapshot: ni cerrada ni purgada.
    Abierta,
}

fn tras_ws_de_cierre(
    order: &crate::order_registry::TrackedOrder,
    side: &str,
    cantidad: f64,
) -> TrasCierre {
    let status = match order.status {
        crate::order_registry::OrderStatus::New => "NEW",
        crate::order_registry::OrderStatus::PartiallyFilled => "PARTIALLY_FILLED",
        crate::order_registry::OrderStatus::Filled => "FILLED",
        crate::order_registry::OrderStatus::Canceled => "CANCELED",
        crate::order_registry::OrderStatus::Expired => "EXPIRED",
        crate::order_registry::OrderStatus::Rejected => "REJECTED",
        crate::order_registry::OrderStatus::Unknown => "UNKNOWN",
    };
    let ack = OrderAck {
        order_id: order.order_id,
        symbol: order.symbol.clone(),
        status: status.to_string(),
        client_order_id: order.client_order_id.clone(),
        orig_qty: order.orig_qty,
        executed_qty: order.executed_qty,
        cum_quote: order.cum_quote,
        avg_price: order.avg_price,
        price: order.last_fill_price,
        side: order.side.clone(),
        order_type: order.order_type.clone(),
        update_time: order.updated_ms,
        fills: Vec::new(),
        ..Default::default()
    };
    match classify_close_ack_for_intent(&ack, &order.client_order_id, &order.symbol, side, cantidad)
    {
        CloseSettlement::Closed(_) => TrasCierre::Cerrada,
        CloseSettlement::Residual { .. } | CloseSettlement::Unknown(_) => TrasCierre::Resnapshot {
            reenviar: !order.status.is_active(),
        },
    }
}

/// CL-212 (N49), I-10 y F2A: sólo un settlement completo y coherente con la
/// pierna cierra. Residual y evidencia desconocida van a X-026: terminal, se
/// reenvía el resto con cantidad fresca; viva, el re-snapshot sólo confirma.
fn tras_ack_de_cierre(ack: &OrderAck, cantidad: f64) -> TrasCierre {
    // La cantidad enviada vuelve del exchange como texto: la tolerancia
    // relativa de 1e-9 cubre el redondeo de ida y vuelta, no un lote.
    let toda = ack.executed_qty.is_finite()
        && cantidad.is_finite()
        && ack.executed_qty >= cantidad * (1.0 - 1e-9);
    match classify_close_ack(ack) {
        CloseSettlement::Closed(_) if toda => TrasCierre::Cerrada,
        CloseSettlement::Closed(_)
        | CloseSettlement::Residual { .. }
        | CloseSettlement::Unknown(_) => TrasCierre::Resnapshot {
            reenviar: !ack.is_active(),
        },
    }
}

/// Cada simbolo con una orden observada se cancela una sola vez, incluso si tiene ambos tipos.
fn simbolos_con_ordenes(
    regulares: Vec<OrderAck>,
    condicionales: Vec<crate::order_types::OpenAlgoOrder>,
) -> std::collections::BTreeSet<String> {
    regulares
        .into_iter()
        .map(|orden| orden.symbol)
        .chain(condicionales.into_iter().map(|orden| orden.symbol))
        .collect()
}

/// R3.3 / K-16: el cierre del aplanado se rechazó por el modo de posición
/// (-4061, o el positionSide/reduceOnly que la cuenta no admite) y se reintenta
/// en el otro. N24 (CL-202): una ejecución desconocida (AMBIGUOUS: red, 5xx,
/// ACK ilegible) no lo es aunque su texto lo nombre (un ACK ilegible cita su
/// cuerpo, y el de un cierre reduce-only trae «reduceOnly»): el cierre pudo
/// ejecutarse, y conmutar por ella el modo de la cuenta lo dejaba mal para
/// las órdenes siguientes y enviaba otro cierre.
/// N41-c (CL-217): el reduceOnly que una cuenta hedge no admite vuelve como
/// -1106 con el parámetro en minúsculas («Parameter 'reduceonly' sent when
/// not required.», texto real en adshao/go-binance#521; Binance documenta
/// «Parameter '%s' sent when not required.» sin fijar la caja). Se buscaba
/// «reduceOnly» literal: el rechazo real no conmutaba y el aplanado, sin
/// leer el modo y con el registrado en one-way, dejaba la pierna abierta.
/// Ahora: el código -1106 y el nombre del parámetro sin mirar la caja. El
/// -2022 («ReduceOnly Order is rejected.») sigue sin conmutar: no es -1106.
#[inline]
fn modo_rechazado(e: &str) -> bool {
    !e.starts_with("AMBIGUOUS")
        && (e.contains("-4061")
            || e.contains("position side")
            || (trae_codigo(e, crate::order_types::error_codes::PARAM_NOT_REQUIRED)
                && nombra_reduce_only(e)))
}

/// ¿El texto nombra el parámetro reduceOnly, en cualquier caja?
#[inline]
fn nombra_reduce_only(e: &str) -> bool {
    e.as_bytes()
        .windows(b"reduceonly".len())
        .any(|w| w.eq_ignore_ascii_case(b"reduceonly"))
}

/// LG-3 (Línea G) — USO DE RATE-LIMIT VIGENTE.
///
/// Las cabeceras `X-MBX-USED-WEIGHT-1M` y `X-MBX-ORDER-COUNT-10S/1M` miden el
/// uso dentro de una ventana fija del exchange. Pasada esa ventana desde la
/// cabecera, el contador del exchange se ha reiniciado al menos una vez: el
/// uso conocido es 0. Un sello ausente (0) o un reloj que retrocede conservan
/// el valor (conservador).
#[inline]
fn uso_vigente(uso: usize, sello_ms: u64, ahora_ms: u64, ventana_ms: u64) -> usize {
    if sello_ms == 0 || ahora_ms < sello_ms {
        return uso;
    }
    if ahora_ms - sello_ms >= ventana_ms {
        0
    } else {
        uso
    }
}

/// N5 (CL-177): una cabecera de uso y el instante (reloj sincronizado, ms) en
/// que llegó. Sello 0 = nunca llegó.
#[derive(Clone, Copy, Debug, Default)]
struct MuestraUso {
    uso: usize,
    sello_ms: u64,
}

impl MuestraUso {
    fn vigente(self, ahora_ms: u64, ventana_ms: u64) -> usize {
        uso_vigente(self.uso, self.sello_ms, ahora_ms, ventana_ms)
    }
}

/// N5 (CL-177): uso de UN contador del exchange.
///
/// Dentro de una ventana el contador del exchange sólo sube, así que una
/// respuesta que llega con menos uso que otra aún vigente puede ser más vieja
/// (las peticiones concurrentes responden en cualquier orden) y no lo rebaja:
/// el uso es el máximo de las muestras vigentes. CL-180: se guardan todas las
/// que aún pueden serlo, con sellos no decrecientes y usos estrictamente
/// decrecientes de delante hacia atrás. Una muestra nueva tapa a las de atrás
/// con uso menor o igual (llegó después y caduca después), y la primera no
/// caducada es la mayor vigente. Antes se guardaban sólo la mayor y la última,
/// y al caducar la mayor se perdía una intermedia más alta que la última.
///
/// Tras un reinicio del contador del exchange la mayor sobreestima hasta su
/// caducidad. Es la elección conservadora, no una imposibilidad: una muestra
/// menor que llega más tarde que la vida máxima de una petición tras la mayor
/// es posterior y prueba el reinicio. No se usa porque esa vida depende de los
/// timeouts del cliente (client.rs) y de un sello de reloj de pared, y la
/// alineación de las ventanas del exchange no está comprobada (censo C-F7b,
/// fila N22).
///
/// PUERTA-REST P1: `pub(crate)` para que la puerta REST única
/// (`binance_gateway::VentanaUso`) herede esta misma lógica de cabeceras en
/// lugar de duplicarla.
#[derive(Clone, Debug, Default)]
pub(crate) struct ContadorExchange {
    muestras: std::collections::VecDeque<MuestraUso>,
}

impl ContadorExchange {
    /// CL-180: red de seguridad de la cola. Los usos guardados son enteros
    /// estrictamente decrecientes y una cabecera 2xx no pasa del límite L de
    /// su contador (el exchange rechaza si usado + coste > L), así que caben a
    /// lo sumo L + 1 por contador (2401, 301 y 1201). La cota es la suma de los
    /// límites por minuto ×2, por encima de cualquiera de ellas: sólo se
    /// alcanza si una cabecera superase su límite.
    const MAX_MUESTRAS: usize =
        2 * (crate::binance_api::LIMITE_PESO_1M + crate::binance_api::LIMITE_ORDENES_1M);

    pub(crate) fn observar(&mut self, uso: usize, ahora_ms: u64, ventana_ms: u64) {
        // CL-180: una muestra llegó a lo sumo ahora. Con un reloj que
        // retrocede, un sello futuro alargaría su vida más allá de su ventana
        // y ninguna respuesta la corregiría; se acota a ahora (conserva el
        // valor, lo conservador). Los sellos futuros son un sufijo.
        for m in self.muestras.iter_mut().rev() {
            if m.sello_ms <= ahora_ms {
                break;
            }
            m.sello_ms = ahora_ms;
        }
        // Las caducadas no aportan nada y son un prefijo (sellos no
        // decrecientes). Una de uso 0 sólo puede ser la última; la saca el
        // pop_back de abajo y vigente() la salta mientras tanto.
        while self
            .muestras
            .front()
            .is_some_and(|m| m.vigente(ahora_ms, ventana_ms) == 0)
        {
            self.muestras.pop_front();
        }
        while self.muestras.back().is_some_and(|m| m.uso <= uso) {
            self.muestras.pop_back();
        }
        if self.muestras.len() >= Self::MAX_MUESTRAS {
            // La de atrás tiene más uso: toma el sello nuevo (sobrestima, lo
            // conservador) en lugar de crecer.
            if let Some(m) = self.muestras.back_mut() {
                m.sello_ms = ahora_ms;
            }
            return;
        }
        self.muestras.push_back(MuestraUso {
            uso,
            sello_ms: ahora_ms,
        });
    }

    pub(crate) fn vigente(&self, ahora_ms: u64, ventana_ms: u64) -> usize {
        self.muestras
            .iter()
            .map(|m| m.vigente(ahora_ms, ventana_ms))
            .find(|&u| u > 0)
            .unwrap_or(0)
    }
}

/// N5 (CL-177): los tres contadores de `exchangeInfo.rateLimits`.
#[derive(Debug)]
struct UsoExchange {
    topes: [usize; 3],
    peso_1m: ContadorExchange,
    ordenes_10s: ContadorExchange,
    ordenes_1m: ContadorExchange,
    /// N5 (CL-179): coste de las peticiones críticas admitidas cuya respuesta
    /// aún no llegó (peso, órdenes 10 s, órdenes 1 min). Su uso no está en
    /// ninguna cabecera todavía.
    en_vuelo: [usize; 3],
    /// N24 (CL-201): coste de las críticas que salieron sin respuesta.
    sin_respuesta: SinRespuesta,
}

impl Default for UsoExchange {
    fn default() -> Self {
        Self {
            topes: LimitesExchange::respaldo_lg12()
                .como_arreglo()
                .map(|v| v.limite),
            peso_1m: ContadorExchange::default(),
            ordenes_10s: ContadorExchange::default(),
            ordenes_1m: ContadorExchange::default(),
            en_vuelo: [0; 3],
            sin_respuesta: SinRespuesta::default(),
        }
    }
}

/// N24 (CL-201): una crítica que salió y no tuvo respuesta (un timeout o una
/// conexión cortada a mitad), y el instante en que se supo. El exchange pudo
/// contarla y ninguna cabecera lo dirá: su coste cuenta como usado hasta que
/// caduca la ventana de cada contador. Contar desde que se supo, y no desde
/// el envío, alarga su vida a lo sumo el plazo de la petición (lo
/// conservador).
#[derive(Clone, Copy, Debug)]
struct MuestraSinRespuesta {
    coste: crate::binance_api::CosteBinance,
    sello_ms: u64,
}

/// N24 (CL-201): las muestras sin respuesta aún vigentes, con sellos no
/// decrecientes. Su uso es la suma de las vigentes en cada contador, y se
/// suma al de las cabeceras: si la petición llegó, una cabecera posterior ya
/// la cuenta y la suma sobreestima (lo conservador); por eso sólo frena en
/// los contadores en los que la petición nueva gasta (CL-181).
#[derive(Debug, Default)]
struct SinRespuesta {
    muestras: std::collections::VecDeque<MuestraSinRespuesta>,
}

impl SinRespuesta {
    /// Red de seguridad de la cola. Cada muestra es una crítica admitida con
    /// lo perdido ya contado en los contadores en los que gasta, así que las
    /// vigentes no suman más que el límite de cada uno: a lo sumo
    /// L_peso + L_órdenes_1m muestras (cada una gasta al menos 1 en alguno).
    /// La cota es ese número ×2, como CL-180: sólo se alcanza si el límite
    /// del exchange crece por exchangeInfo.
    const MAX_MUESTRAS: usize =
        2 * (crate::binance_api::LIMITE_PESO_1M + crate::binance_api::LIMITE_ORDENES_1M);

    /// La ventana más larga: pasada, una muestra no cuenta en ningún contador.
    const VIDA_MS: u64 =
        if crate::binance_api::VENTANA_PESO_MS > crate::binance_api::VENTANA_ORDENES_1M_MS {
            crate::binance_api::VENTANA_PESO_MS
        } else {
            crate::binance_api::VENTANA_ORDENES_1M_MS
        };

    /// Una muestra se supo a lo sumo ahora: con un reloj que retrocede, un
    /// sello futuro alargaría su vida más allá de su ventana, así que se acota
    /// a ahora (conserva el coste). Los sellos futuros son un sufijo. Las
    /// caducadas son un prefijo y salen.
    fn acotar_y_podar(&mut self, ahora_ms: u64) {
        for m in self.muestras.iter_mut().rev() {
            if m.sello_ms <= ahora_ms {
                break;
            }
            m.sello_ms = ahora_ms;
        }
        while self
            .muestras
            .front()
            .is_some_and(|m| ahora_ms.saturating_sub(m.sello_ms) >= Self::VIDA_MS)
        {
            self.muestras.pop_front();
        }
    }

    fn anotar(&mut self, coste: crate::binance_api::CosteBinance, ahora_ms: u64) {
        if coste == crate::binance_api::CosteBinance::NULO {
            return;
        }
        self.acotar_y_podar(ahora_ms);
        if self.muestras.len() >= Self::MAX_MUESTRAS {
            // Se suma a la última, que toma el sello nuevo (sobrestima, lo
            // conservador), en lugar de crecer.
            if let Some(m) = self.muestras.back_mut() {
                m.coste.peso = m.coste.peso.saturating_add(coste.peso);
                m.coste.ordenes = m.coste.ordenes.saturating_add(coste.ordenes);
                m.sello_ms = ahora_ms;
            }
            return;
        }
        self.muestras.push_back(MuestraSinRespuesta {
            coste,
            sello_ms: ahora_ms,
        });
    }

    /// Lo perdido que sigue vigente en cada contador (peso, órdenes 10 s,
    /// órdenes 1 min).
    fn vigente(&mut self, ahora_ms: u64) -> [usize; 3] {
        use crate::binance_api::{VENTANA_ORDENES_10S_MS, VENTANA_ORDENES_1M_MS, VENTANA_PESO_MS};
        self.acotar_y_podar(ahora_ms);
        let mut suma = [0usize; 3];
        for m in &self.muestras {
            let edad = ahora_ms.saturating_sub(m.sello_ms);
            let [peso, ordenes_10s, ordenes_1m] = contadores(m.coste);
            for (k, (ventana, coste)) in [
                (VENTANA_PESO_MS, peso),
                (VENTANA_ORDENES_10S_MS, ordenes_10s),
                (VENTANA_ORDENES_1M_MS, ordenes_1m),
            ]
            .into_iter()
            .enumerate()
            {
                if edad < ventana {
                    suma[k] = suma[k].saturating_add(coste);
                }
            }
        }
        suma
    }
}

/// N5 (CL-179): tramo de cuota de una petición.
///
/// - `Lectura`: entradas y lecturas. Frenan cuando el uso supera 0,8·L, la
///   regla de siempre (F1.8). El 0,8 es la reserva para el tramo crítico.
/// - `Critica(c)`: salidas, protección y lo que las sostiene (positionRisk,
///   cancelaciones, piernas, cierres reduce-only, consulta de una orden
///   ambigua). Pasan mientras uso + en vuelo + c ≤ L en cada contador en el
///   que gastan (c > 0), y uso ≤ L en los demás: la regla del exchange, sin
///   literal. Antes frenaban al 80 % como una
///   lectura, y en la franja (0,8·L, L] el host no podía cerrar ni proteger
///   aunque el exchange lo admitía.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tramo {
    Lectura,
    Critica(crate::binance_api::CosteBinance),
}

/// N5 (CL-179): plaza de una petición crítica en el libro de las que están en
/// vuelo. Al soltarla (respuesta recibida o error) su coste sale del libro;
/// entre medias lo cuentan las demás admisiones críticas, así que N críticas
/// concurrentes no caben juntas en el hueco de una. La cabecera de su
/// respuesta se registra antes de soltarla (CL-182), también la de una
/// respuesta de error (`registrar_fallo`, N23). Sale del libro sin entrar en
/// el uso un 429/418, al que gobierna su Retry-After. Una petición que salió
/// sin respuesta (un timeout, una conexión cortada a mitad) deja su coste como
/// usado hasta que caduca su ventana (`SinRespuesta`, N24, CL-201): antes
/// salía del libro sin entrar en el uso. Las de `Lectura` llevan coste nulo:
/// sólo se admiten por debajo de 0,8·L.
#[must_use = "soltar el cupo antes de la respuesta saca la petición del libro de las que están en vuelo"]
struct Cupo<'a> {
    ex: &'a OrderExecutor,
    tramo: Tramo,
}

impl Cupo<'_> {
    /// Lo que la petición tiene en vuelo: el coste de su tramo crítico, o
    /// nada si es una lectura.
    fn coste(&self) -> crate::binance_api::CosteBinance {
        match self.tramo {
            Tramo::Lectura => crate::binance_api::CosteBinance::NULO,
            Tramo::Critica(coste) => coste,
        }
    }

    /// N24 (CL-200): readmite un reintento de la misma petición. Mira el
    /// freno y la regla de su tramo con el uso de ahora, contando su propia
    /// plaza una sola vez y sin reservar otra: el reintento sale mientras la
    /// primera sigue en el libro, y suelta las dos al soltar el cupo.
    fn readmitir(&self, ahora_ms: u64) -> Result<(), String> {
        self.ex.check_backoff(ahora_ms)?;
        let mut uso = self.ex.uso_exchange_bloqueado();
        self.ex
            .regla_de_cuota(&mut uso, ahora_ms, self.tramo, self.coste())
    }

    /// N24 (CL-201): el registro del error de un envío de esta petición
    /// (`registrar_error`). Si salió y no tuvo respuesta, además anota su
    /// coste como usado: el exchange pudo contarlo y ninguna cabecera lo
    /// dirá. Antes el Drop lo sacaba del libro y no entraba en el uso.
    fn registrar_fallo(&self, e: &crate::client::ErrorRest) -> String {
        self.registrar_fallo_de(e, self.coste())
    }

    /// Lo mismo para un envío de coste `envio` dentro de un cupo mayor (cada
    /// pierna del par OCO), acotado al coste del cupo. Anota y suelta el
    /// candado antes de registrar: nunca anida candados.
    fn registrar_fallo_de(
        &self,
        e: &crate::client::ErrorRest,
        envio: crate::binance_api::CosteBinance,
    ) -> String {
        if e.sin_respuesta() {
            let coste = self.coste();
            let perdido = crate::binance_api::CosteBinance {
                peso: envio.peso.min(coste.peso),
                ordenes: envio.ordenes.min(coste.ordenes),
            };
            let ahora = self.ex.get_synced_timestamp();
            self.ex
                .uso_exchange_bloqueado()
                .sin_respuesta
                .anotar(perdido, ahora);
        }
        self.ex.registrar_error(e)
    }
}

impl std::fmt::Debug for Cupo<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cupo")
            .field("coste", &self.coste())
            .finish()
    }
}

impl Drop for Cupo<'_> {
    fn drop(&mut self) {
        let coste = self.coste();
        if coste == crate::binance_api::CosteBinance::NULO {
            return;
        }
        let mut uso = self.ex.uso_exchange_bloqueado();
        for (pendiente, coste) in uso.en_vuelo.iter_mut().zip(contadores(coste)) {
            *pendiente = pendiente.saturating_sub(coste);
        }
    }
}

// Historical merge fixture only: retains old tests, NOT an operational identity
// contract. New traversal validates IDs and includes asset/trade_id; see
// income_evidence. These legacy tests do not prove pagination completeness.
#[cfg(test)]
type IncomeKey = (u64, u64, u64, String, String);

#[inline]
#[cfg(test)]
fn income_key(e: &crate::order_types::IncomeEntry) -> IncomeKey {
    (
        e.tran_id,
        e.time,
        e.income.to_bits(),
        e.symbol.clone(),
        e.income_type.clone(),
    )
}

/// Fusiona una página de income en el acumulador deduplicando por clave.
/// Devuelve cuántas entradas NUEVAS agregó (0 = puro solapamiento de cursor).
#[cfg(test)]
fn merge_income_page(
    acc: &mut Vec<crate::order_types::IncomeEntry>,
    seen: &mut std::collections::HashSet<IncomeKey>,
    page: Vec<crate::order_types::IncomeEntry>,
) -> usize {
    let mut added = 0;
    for e in page {
        if seen.insert(income_key(&e)) {
            acc.push(e);
            added += 1;
        }
    }
    added
}

#[cfg(test)]
mod tests_lg12 {
    use super::*;

    #[test]
    fn lg12_los_limites_de_peticiones_son_los_del_exchange() {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        use crate::binance_api::{LIMITE_ORDENES_10S, LIMITE_ORDENES_1M, LIMITE_PESO_1M};
        assert_eq!(
            ex.uso_exchange_bloqueado().topes,
            [LIMITE_PESO_1M, LIMITE_ORDENES_10S, LIMITE_ORDENES_1M]
        );
    }

    /// El host ya no reescribe los límites con genes.
    #[test]
    fn lg12_el_host_no_toma_los_limites_del_genoma() {
        let host = include_str!("../../../src/bin/god_engine.rs");
        let gen_peso = ["executor_max_", "weight_1m"].concat();
        let gen_ordenes = ["executor_max_", "orders_10s"].concat();
        assert!(!host.contains(&gen_peso) && !host.contains(&gen_ordenes));
    }
}

#[cfg(test)]
mod tests_lg6 {
    use super::*;

    #[test]
    fn lg6_el_duplicado_confirma_la_pierna_y_lo_ambiguo_no() {
        assert!(pierna_ya_existe(
            r#"Binance API Error: {"code":-4116,"msg":"ClientOrderId is duplicated."}"#
        ));
        assert!(pierna_ya_existe(
            r#"Binance API Error: {"code": -4116, "msg": "x"}"#
        ));
        assert!(pierna_ya_existe(
            "REJECTED code=-4116 msg=Duplicate client order id"
        ));
        assert!(!pierna_ya_existe(
            "AMBIGUOUS: Network Error: operation timed out"
        ));
        assert!(!pierna_ya_existe(
            r#"Binance API Error: {"code":-2021,"msg":"Order would immediately trigger."}"#
        ));
        assert!(!pierna_ya_existe(
            r#"Binance API Error: {"code":-41160,"msg":"otro código"}"#
        ));
    }

    /// El reintento de una pierna OCO conserva el clientAlgoId (no crea
    /// variantes _SLR/_TPR que dupliquen piernas) y la reversión parcial no
    /// descarta el resultado de la cancelación.
    #[test]
    fn lg6_el_reintento_oco_no_crea_ids_nuevos_ni_se_traga_cancelaciones() {
        let src = include_str!("executor.rs");
        let inicio = src
            .find("is_long_close: bool, // true if closing a long (Side = SELL)")
            .expect("execute_oco_order de la implementación");
        let cuerpo = &src[inicio..];
        let fin = cuerpo
            .find("/// Cancela una orden activa usando el client_order_id")
            .expect("fin");
        let cuerpo = &cuerpo[..fin];
        let slr = ["{}_", "SLR"].concat();
        let tpr = ["{}_", "TPR"].concat();
        let descarte = ["let _ = self.", "cancel_algo_order("].concat();
        assert!(
            !cuerpo.contains(&slr),
            "el reintento no debe usar un id _SLR nuevo"
        );
        assert!(
            !cuerpo.contains(&tpr),
            "el reintento no debe usar un id _TPR nuevo"
        );
        assert!(
            !cuerpo.contains(&descarte),
            "la reversión parcial no debe descartar el resultado"
        );
    }
}

#[cfg(test)]
mod tests_lg3 {
    use super::*;

    #[test]
    fn lg3_el_uso_caduca_con_su_ventana() {
        assert_eq!(uso_vigente(2000, 1_000, 1_500, 60_000), 2000);
        assert_eq!(uso_vigente(2000, 1_000, 61_000, 60_000), 0);
        assert_eq!(uso_vigente(250, 1_000, 10_999, 10_000), 250);
        assert_eq!(uso_vigente(250, 1_000, 11_000, 10_000), 0);
        // Sin sello o con reloj regresivo: conservador.
        assert_eq!(uso_vigente(2000, 0, 999_999, 60_000), 2000);
        assert_eq!(uso_vigente(2000, 5_000, 4_000, 60_000), 2000);
    }

    /// Antes: una cabecera de uso alto bloqueaba para siempre las salidas
    /// (headroom 80 %), porque ninguna petición salía y ninguna respuesta
    /// refrescaba el contador. Ahora el bloqueo dura lo que su ventana.
    #[test]
    fn lg3_una_cabecera_alta_no_bloquea_las_salidas_para_siempre() {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        let t0 = 1_700_000_000_000u64;
        ex.observar_limites(&limites(Some(2_100), None, None), t0); // > 0,8·2400
        assert!(
            ex.check_exit_rate_limits(t0 + 1_000, Tramo::Lectura)
                .is_err(),
            "dentro de la ventana frena"
        );
        assert!(
            ex.check_exit_rate_limits(t0 + 60_000, Tramo::Lectura)
                .is_ok(),
            "pasada la ventana libera"
        );
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.observar_limites(&limites(None, Some(250), None), t0); // > 0,8·300
        assert!(ex
            .check_exit_rate_limits(t0 + 5_000, Tramo::Lectura)
            .is_err());
        assert!(ex
            .check_exit_rate_limits(t0 + 10_000, Tramo::Lectura)
            .is_ok());
    }

    pub(super) fn limites(
        weight_1m: Option<usize>,
        orders_10s: Option<usize>,
        orders_1m: Option<usize>,
    ) -> crate::client::BinanceRateLimits {
        crate::client::BinanceRateLimits {
            weight_1m,
            orders_10s,
            orders_1m,
        }
    }
}

#[cfg(test)]
mod tests_n5a {
    use super::tests_lg3::limites;
    use super::*;

    const T0: u64 = 1_700_000_000_000;

    /// RED antes de CL-177: con el último valor en llegar, una respuesta
    /// tardía (100) pisaba el uso de otra posterior (2000) en la misma ventana
    /// y el freno del 80 % se abría con el exchange a 2000 de 2400.
    #[test]
    fn n5a_una_respuesta_tardia_no_rebaja_el_uso() {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.observar_limites(&limites(Some(2_000), None, None), T0);
        ex.observar_limites(&limites(Some(100), None, None), T0 + 1_000);
        let r = ex.check_exit_rate_limits(T0 + 2_000, Tramo::Lectura);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT: 2000/2400")),
            "{r:?}"
        );
        // La mayor caduca con su ventana; la última (100) no frena.
        assert!(ex
            .check_exit_rate_limits(T0 + 60_000, Tramo::Lectura)
            .is_ok());
    }

    /// RED antes de CL-177: con un sello compartido, una cabecera de peso
    /// renovaba la edad de las órdenes de 10 s, que seguían frenando pasada su
    /// ventana.
    #[test]
    fn n5a_cada_contador_caduca_en_su_ventana() {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.observar_limites(&limites(None, Some(250), None), T0);
        ex.observar_limites(&limites(Some(10), None, None), T0 + 9_000);
        let r = ex.check_exit_rate_limits(T0 + 5_000, Tramo::Lectura);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_HEADROOM_ORDERS_10S: 250/300")),
            "{r:?}"
        );
        let r = ex.check_exit_rate_limits(T0 + 12_000, Tramo::Lectura);
        assert!(
            r.is_ok(),
            "las órdenes de 10 s caducan con su ventana: {r:?}"
        );
    }

    /// La última muestra sigue valiendo cuando caduca la mayor, un contador que
    /// sube se registra, una cabecera ausente no toca su contador y, pasada la
    /// ventana de la mayor, una cabecera menor vuelve a mandar.
    #[test]
    fn n5a_la_ultima_vale_tras_la_mayor_y_la_cabecera_ausente_no_toca() {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.observar_limites(&limites(Some(2_000), None, None), T0);
        ex.observar_limites(&limites(Some(1_950), None, None), T0 + 1_000);
        let r = ex.check_exit_rate_limits(T0 + 60_000, Tramo::Lectura);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT: 1950/2400")),
            "{r:?}"
        );
        assert!(ex
            .check_exit_rate_limits(T0 + 61_000, Tramo::Lectura)
            .is_ok());

        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.observar_limites(&limites(Some(100), Some(5), Some(7)), T0);
        ex.observar_limites(&limites(Some(2_100), None, None), T0 + 1_000);
        let r = ex.check_exit_rate_limits(T0 + 1_500, Tramo::Lectura);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT: 2100/2400")),
            "{r:?}"
        );
        {
            let uso = ex.uso_exchange_bloqueado();
            assert_eq!(uso.ordenes_10s.vigente(T0 + 1_500, 10_000), 5);
            assert_eq!(uso.ordenes_1m.vigente(T0 + 1_500, 60_000), 7);
        }
        // Pasada la ventana de la mayor, una cabecera menor vuelve a mandar.
        ex.observar_limites(&limites(Some(50), None, None), T0 + 61_000);
        assert!(ex
            .check_exit_rate_limits(T0 + 61_500, Tramo::Lectura)
            .is_ok());
        assert_eq!(
            ex.uso_exchange_bloqueado()
                .peso_1m
                .vigente(T0 + 61_500, 60_000),
            50
        );
    }

    /// RED antes de CL-180: con sólo la mayor y la última, al caducar la mayor
    /// (2000) quedaba la última (1900 ≤ 1920) y se perdía la intermedia (1950),
    /// aún vigente: la respuesta tardía sí rebajaba el uso.
    #[test]
    fn n5a_la_mayor_vigente_sobrevive_a_otra_mayor_que_caduca() {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.observar_limites(&limites(Some(2_000), None, None), T0);
        ex.observar_limites(&limites(Some(1_950), None, None), T0 + 59_000);
        ex.observar_limites(&limites(Some(1_900), None, None), T0 + 59_500);
        let r = ex.check_exit_rate_limits(T0 + 60_000, Tramo::Lectura);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT: 1950/2400")),
            "{r:?}"
        );
        // Caducada la intermedia, manda la última (1900 ≤ 0,8·2400).
        assert!(ex
            .check_exit_rate_limits(T0 + 119_000, Tramo::Lectura)
            .is_ok());
        assert_eq!(
            ex.uso_exchange_bloqueado()
                .peso_1m
                .vigente(T0 + 119_000, 60_000),
            1900
        );
    }

    /// RED antes de CL-180: con el reloj adelantado 30 s, la mayor quedaba con
    /// un sello futuro y, corregido el reloj, ninguna respuesta menor la
    /// sustituía: frenaba hasta 30 s más allá de su ventana. La siguiente
    /// cabecera de ese contador acota el sello a ahora; sin ella, la muestra
    /// sigue vigente (lo conservador).
    #[test]
    fn n5a_un_sello_futuro_no_alarga_la_ventana() {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.observar_limites(&limites(Some(2_100), None, None), T0 + 30_000);
        ex.observar_limites(&limites(Some(50), None, None), T0);
        let r = ex.check_exit_rate_limits(T0 + 1_000, Tramo::Lectura);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT: 2100/2400")),
            "la mayor conserva su valor: {r:?}"
        );
        let r = ex.check_exit_rate_limits(T0 + 60_000, Tramo::Lectura);
        assert!(
            r.is_ok(),
            "y caduca una ventana después del reloj corregido: {r:?}"
        );
    }

    /// La cola guarda sólo las muestras que aún pueden mandar.
    #[test]
    fn n5a_la_cola_guarda_solo_las_que_pueden_mandar() {
        let mut c = ContadorExchange::default();
        for (i, uso) in [10, 20, 30, 25, 5, 40].into_iter().enumerate() {
            c.observar(uso, T0 + i as u64, 60_000);
        }
        // 40 llegó la última y es la mayor: tapa a todas.
        assert_eq!(c.muestras.len(), 1);
        assert_eq!(c.vigente(T0 + 10, 60_000), 40);
        c.observar(30, T0 + 10, 60_000);
        c.observar(20, T0 + 20, 60_000);
        assert_eq!(c.muestras.len(), 3);
        assert_eq!(c.vigente(T0 + 59_999, 60_000), 40);
        assert_eq!(c.vigente(T0 + 60_005, 60_000), 30);
        assert_eq!(c.vigente(T0 + 60_015, 60_000), 20);
        assert_eq!(c.vigente(T0 + 60_025, 60_000), 0);
        // Caducadas, salen al observar.
        c.observar(1, T0 + 200_000, 60_000);
        assert_eq!(c.muestras.len(), 1);
    }
}

#[cfg(test)]
mod tests_n5b {
    use super::*;

    const CODIGO: &str = include_str!("executor.rs");

    /// Cuerpo de la última `fn {f}(` del archivo (la del impl), sin `expect`.
    fn cuerpo(f: &str) -> &'static str {
        let Some(i) = CODIGO.rfind(&format!("fn {f}(")) else {
            return "";
        };
        let fin = ["\n    pub ", "\n    fn ", "\n    async fn "]
            .iter()
            .filter_map(|m| CODIGO[i + 3..].find(m).map(|k| i + 3 + k))
            .min()
            .unwrap_or(CODIGO.len());
        &CODIGO[i..fin]
    }

    /// Los `n` caracteres anteriores al byte `i` de `c`.
    fn antes(c: &str, i: usize, n: usize) -> &str {
        let ini = c[..i].char_indices().rev().nth(n - 1).map_or(0, |(k, _)| k);
        &c[ini..i]
    }

    /// Los `n` caracteres desde el byte `i` de `c`.
    fn despues(c: &str, i: usize, n: usize) -> &str {
        let fin = c[i..].char_indices().nth(n).map_or(c.len(), |(k, _)| i + k);
        &c[i..fin]
    }

    fn envios(c: &str, llamada: &str) -> Vec<usize> {
        c.match_indices(llamada).map(|(i, _)| i).collect()
    }

    /// `check_backoff` o la admisión por tramo, que lo llama primero (CL-179),
    /// o la readmisión de un reintento con su cupo, que también (CL-200).
    fn frena(texto: &str) -> bool {
        texto.contains("check_backoff(")
            || texto.contains("check_exit_rate_limits(")
            || texto.contains("cupo.readmitir(")
    }

    /// RED antes de CL-178: ningún envío de estas salidas consultaba el
    /// freno 429/418, y los cierres del aplanado no pasaban sus 429 a la
    /// política de rate-limit (el barrido seguía enviando dentro del cooldown).
    #[test]
    fn n5b_las_salidas_respetan_el_freno() {
        let aplanado = cuerpo("aplanar_cuenta");
        let cierres = envios(aplanado, "execute_order_payload_typed(");
        assert_eq!(cierres.len(), 2, "cierre y reintento -4061");
        for i in cierres {
            assert!(frena(antes(aplanado, i, 400)), "cierre sin freno");
            assert!(
                despues(aplanado, i, 200).contains(".map_err(|e| cupo.registrar_fallo(&e))"),
                "el 429 del cierre no arma el cooldown"
            );
        }
        let modos = envios(aplanado, "self.get_payload_account(");
        assert_eq!(modos.len(), 1, "GET de modo");
        for i in modos {
            assert!(frena(antes(aplanado, i, 400)), "modo sin freno");
        }
        // RV14: el freno se devuelve antes de firmar el GET de modo.
        assert!(
            aplanado
                .find("self.check_backoff(timestamp)?;")
                .unwrap_or(usize::MAX)
                < aplanado.find("/fapi/v1/positionSide/dual").unwrap_or(0),
            "el aplanado frenado sale antes de preguntar el modo"
        );

        let purga = cuerpo("cancel_symbol_orders_and_brackets");
        let borrados = envios(purga, ".cancel_order_payload(");
        assert_eq!(borrados.len(), 1);
        assert!(frena(antes(purga, borrados[0], 400)), "DELETE sin freno");

        let oco = cuerpo("execute_oco_order");
        let piernas = envios(oco, ".execute_order_payload(");
        assert_eq!(piernas.len(), 4, "dos piernas y dos reintentos D-02");
        for &i in &piernas[2..] {
            assert!(frena(antes(oco, i, 400)), "reintento D-02 sin freno");
        }

        let cuenta = cuerpo("get_payload_account");
        let lecturas = envios(cuenta, ".get_payload_with_timeout(");
        assert_eq!(lecturas.len(), 2, "lectura y reintento");
        assert!(
            frena(antes(cuenta, lecturas[1], 400)),
            "reintento sin freno"
        );
    }

    /// RED antes de CL-183: en X-026, un re-snapshot que no respondió
    /// (`.ok()`) se leía como «posición plana» y el aplanado purgaba los
    /// brackets de una posición quizá viva.
    #[test]
    fn n5b_un_re_snapshot_sin_respuesta_no_es_posicion_plana() {
        let aplanado = cuerpo("aplanar_cuenta");
        assert!(!aplanado.contains("fetch_position_risk().await.ok()"));
        let x026 = aplanado.split("// X-026 (REHAB-3)").nth(1).unwrap_or("");
        let brazo = x026.split("Err(e2) =>").nth(1).unwrap_or("");
        let brazo = brazo.split("Err(e) =>").next().unwrap_or("");
        assert!(
            brazo.contains("se trata como ABIERTA"),
            "sin brazo de error en X-026"
        );
        assert!(
            !brazo.contains("position_closed = true"),
            "el error no cierra la posición"
        );
    }

    #[test]
    fn kill2r2_purga_solo_simbolos_con_ordenes_remotas_y_sin_duplicados() {
        let regular = |symbol: &str| OrderAck {
            symbol: symbol.to_string(),
            ..OrderAck::default()
        };
        let algo = |symbol: &str| crate::order_types::OpenAlgoOrder {
            symbol: symbol.to_string(),
            ..serde_json::from_str("{}").expect("fixture de orden condicional")
        };
        let regulares = vec![regular("BTCUSDT"), regular("BTCUSDT")];
        let condicionales = vec![algo("BTCUSDT"), algo("SOLUSDT")];
        let objetivos = simbolos_con_ordenes(regulares, condicionales);
        assert_eq!(
            objetivos.into_iter().collect::<Vec<_>>(),
            ["BTCUSDT".to_string(), "SOLUSDT".to_string()]
        );
        assert!(simbolos_con_ordenes(Vec::new(), Vec::new()).is_empty());
    }

    /// El freno de CL-178 es el mismo que ya aplicaban las salidas: el
    /// cooldown de un 429 y el freno escalado, sin cuota ni kill-switch.
    #[test]
    fn n5b_backoff_es_el_cooldown_y_el_freno() {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        let ahora = current_synced_timestamp_ms(None);
        assert!(ex.check_backoff(ahora).is_ok());
        ex.trigger_kill_switch();
        assert!(
            ex.check_backoff(ahora).is_ok(),
            "el kill-switch no frena las salidas"
        );
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let r = ex.check_backoff(ahora);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_COOLDOWN")),
            "{r:?}"
        );
        assert!(ex.check_backoff(ahora + 31_000).is_ok());
        ex.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=120");
        let r = ex.check_backoff(ahora + 31_000);
        assert!(matches!(&r, Err(e) if e.starts_with("RATE_BRAKE")), "{r:?}");
        assert!(ex.check_backoff(ahora + 121_000).is_ok());
    }
}

#[cfg(test)]
mod tests_n5c {
    use super::tests_lg3::limites;
    use super::*;
    use crate::binance_api::{
        COSTE_CANCELACION, COSTE_ORDEN, COSTE_PIERNA_ALGO, COSTE_POSITION_RISK,
    };

    const T0: u64 = 1_700_000_000_000;

    fn ejecutor_con(
        peso: Option<usize>,
        o10: Option<usize>,
        o1m: Option<usize>,
        t: u64,
    ) -> OrderExecutor {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.observar_limites(&limites(peso, o10, o1m), t);
        ex
    }

    fn critica(
        ex: &OrderExecutor,
        t: u64,
        c: crate::binance_api::CosteBinance,
    ) -> Result<(), String> {
        ex.check_exit_rate_limits(t, Tramo::Critica(c))
            .map(|_cupo| ())
    }

    fn info(peso: usize, diez: usize, minuto: usize) -> String {
        serde_json::json!({
            "symbols": [{"symbol":"PRUEBA", "filters":[
                {"filterType":"LOT_SIZE","stepSize":"1"},
                {"filterType":"PRICE_FILTER","tickSize":"1"},
                {"filterType":"MIN_NOTIONAL","notional":"10"}
            ]}],
            "rateLimits": [
                {"rateLimitType":"REQUEST_WEIGHT","interval":"MINUTE","intervalNum":1,"limit":peso},
                {"rateLimitType":"ORDERS","interval":"SECOND","intervalNum":10,"limit":diez},
                {"rateLimitType":"ORDERS","interval":"MINUTE","intervalNum":1,"limit":minuto}
            ]
        })
        .to_string()
    }

    // Con los tres máximos fijos la segunda reserva pasaba (1201 <= 2400).
    #[tokio::test]
    async fn ficha11_una_descarga_y_ni_una_reserva_por_encima_de_1200() {
        use super::tests_n20::{respuesta, respuestas};
        let cabecera = "X-MBX-USED-WEIGHT-1M: 1195\r\n";
        let guion = respuesta("200 OK", cabecera, &info(1200, 150, 600));
        let (url, cuenta, servidor) = respuestas(vec![guion.clone(), guion])
            .await
            .expect("servidor local");
        let ex = ejecutor_con(None, None, None, T0);
        let mapa = ex.descargar_filtros(&url).await;
        servidor.abort();
        assert_eq!(cuenta.load(Ordering::SeqCst), 1);
        assert!(mapa.expect("filtros").contains_key("PRUEBA"));
        let t = ex.get_synced_timestamp();
        let _cupo = ex
            .check_exit_rate_limits(t, Tramo::Critica(COSTE_POSITION_RISK))
            .expect("1200");
        let r = critica(&ex, t, COSTE_CANCELACION);
        assert!(
            matches!(&r, Err(e) if e.contains("1195 usado + 5 en vuelo + 1 > 1200")),
            "{r:?}"
        );
    }

    #[test]
    fn ficha11_menores_en_los_tres_contadores() {
        let ex = ejecutor_con(None, None, None, T0);
        ex.filtros_de_exchange_info(&info(1200, 150, 600))
            .expect("filtros");
        assert_eq!(ex.uso_exchange_bloqueado().topes, [1200, 150, 600]);
    }

    #[test]
    fn ficha11_mayores_no_amplian_la_politica_local() {
        let ex = ejecutor_con(None, None, None, T0);
        ex.filtros_de_exchange_info(&info(6000, 500, 2000))
            .expect("filtros");
        assert_eq!(ex.uso_exchange_bloqueado().topes, [2400, 300, 1200]);
    }

    #[test]
    fn ficha11_repetido_conserva_el_menor_en_ambos_ordenes() {
        for (a, b) in [(900, 1200), (1200, 900)] {
            let ex = ejecutor_con(None, None, None, T0);
            let mut datos: serde_json::Value =
                serde_json::from_str(&info(a, 0, 700)).expect("JSON");
            datos["rateLimits"].as_array_mut().expect("lista").push(serde_json::json!({
                "rateLimitType":"REQUEST_WEIGHT", "interval":"SECOND", "intervalNum":60, "limit":b
            }));
            ex.filtros_de_exchange_info(&datos.to_string())
                .expect("filtros");
            assert_eq!(ex.uso_exchange_bloqueado().topes, [900, 300, 700]);
        }
    }

    #[test]
    fn ficha11_sin_dato_o_con_respuesta_tardia_no_sube() {
        let ex = ejecutor_con(None, None, None, T0);
        let mut datos: serde_json::Value = serde_json::from_str(&info(1, 1, 1)).expect("JSON");
        assert!(datos
            .as_object_mut()
            .expect("objeto")
            .remove("rateLimits")
            .is_some());
        ex.filtros_de_exchange_info(&datos.to_string())
            .expect("filtros");
        assert_eq!(ex.uso_exchange_bloqueado().topes, [2400, 300, 1200]);
        for texto in [info(1200, 150, 600), info(2400, 0, 500), datos.to_string()] {
            ex.filtros_de_exchange_info(&texto).expect("filtros");
        }
        assert_eq!(ex.uso_exchange_bloqueado().topes, [1200, 150, 500]);
    }

    #[test]
    fn ficha11_reserva_proporcional_para_cierre_y_proteccion() {
        let ex = ejecutor_con(Some(960), Some(120), Some(480), T0);
        ex.filtros_de_exchange_info(&info(1200, 150, 600))
            .expect("filtros");
        assert!(ex.check_rate_limits(T0).is_ok());
        ex.observar_limites(&limites(Some(961), None, None), T0);
        assert!(ex.check_rate_limits(T0).is_err());
        assert!(critica(&ex, T0, COSTE_ORDEN).is_ok());
        assert!(critica(&ex, T0, COSTE_PIERNA_ALGO.por(2)).is_ok());
    }

    #[test]
    fn ficha11_la_entrada_revalida_la_cuota_tras_los_filtros() {
        let ex = ejecutor_con(Some(961), None, None, T0);
        let entrada = ex.check_rate_limits(T0).expect("con 2400 cabe");
        ex.filtros_de_exchange_info(&info(1200, 150, 600))
            .expect("filtros");
        assert!(entrada.readmitir(T0).is_err());
        assert_eq!(ex.rate_limit_counter.load(Ordering::Relaxed), 1);
        let cuerpo = super::tests_n20::cuerpo("execute_order");
        let (_, despues) = cuerpo
            .split_once("self.get_symbol_filter(symbol).await?")
            .expect("filtros");
        let (antes, _) = despues.split_once("self.build_payload(").expect("orden");
        assert!(antes.contains("cupo.readmitir("));
    }

    #[test]
    fn ficha11_cada_ventana_de_ordenes_conserva_su_reserva() {
        let ex = ejecutor_con(None, Some(149), Some(599), T0);
        ex.filtros_de_exchange_info(&info(1200, 150, 600))
            .expect("filtros");
        for (edad, ventana) in [(0, "ORDERS_10S"), (10_000, "ORDERS_1M")] {
            assert!(ex.check_rate_limits(T0 + edad).is_err());
            assert!(critica(&ex, T0 + edad, COSTE_ORDEN).is_ok());
            let r = critica(&ex, T0 + edad, COSTE_PIERNA_ALGO.por(2));
            assert!(matches!(&r, Err(e) if e.contains(ventana)), "{r:?}");
        }
        assert!(ex.check_rate_limits(T0 + 60_000).is_ok());
    }

    #[test]
    fn ficha11_una_bajada_se_aplica_al_reintento_sin_perder_el_cupo() {
        let ex = ejecutor_con(Some(1196), None, None, T0);
        let cupo = ex
            .check_exit_rate_limits(T0, Tramo::Critica(COSTE_POSITION_RISK))
            .expect("cabe");
        ex.filtros_de_exchange_info(&info(1200, 150, 600))
            .expect("filtros");
        assert!(cupo.readmitir(T0).is_err());
        assert_eq!(ex.uso_exchange_bloqueado().en_vuelo, [5, 0, 0]);
        drop(cupo);
        assert_eq!(ex.uso_exchange_bloqueado().en_vuelo, [0; 3]);
    }

    #[test]
    fn ficha11_contraste_con_la_puerta_en_vuelo_y_sin_cabecera() {
        use crate::binance_gateway::{CallPriority, Desenlace, PresupuestoPuerta};
        let texto = info(1200, 150, 600);
        let ex = ejecutor_con(Some(960), None, None, T0);
        ex.filtros_de_exchange_info(&texto).expect("filtros");
        let mut puerta = PresupuestoPuerta::nuevo(
            LimitesExchange::desde_exchange_info(&texto)
                .expect("límites")
                .limites,
        );
        puerta.observar(&limites(Some(960), None, None), T0);
        let cupo = ex
            .check_exit_rate_limits(T0, Tramo::Critica(COSTE_CANCELACION))
            .expect("cupo");
        let reserva = puerta
            .admitir(CallPriority::Critica, COSTE_CANCELACION, T0)
            .expect("reserva");
        let comparar = |p: &mut PresupuestoPuerta, t, cabe| {
            assert_eq!(
                p.cabe(CallPriority::Lectura, COSTE_CANCELACION, t).is_ok(),
                cabe
            );
            assert_eq!(ex.check_exit_rate_limits(t, Tramo::Lectura).is_ok(), cabe);
        };
        comparar(&mut puerta, T0, false);
        // Otra respuesta sí informa el peso. La que cierra el cupo no lo trae.
        let cabecera = limites(Some(961), None, None);
        ex.observar_limites(&cabecera, T0);
        puerta.observar(&cabecera, T0);
        let sin_peso = limites(None, None, None);
        ex.observar_limites(&sin_peso, T0);
        puerta.cerrar(reserva, Desenlace::Respuesta(sin_peso), T0);
        drop(cupo);
        comparar(&mut puerta, T0 + 1, false);
        comparar(&mut puerta, T0 + 60_000, true);
    }

    /// RED antes de CL-179: en la franja (0,8·L, L] los cierres reduce-only
    /// frenaban como una lectura (RATE_LIMIT_HEADROOM_*) aunque el exchange
    /// los admitía. Modo papel: la cuota se consulta antes de la rama de papel
    /// y no se toca la red.
    #[tokio::test]
    async fn n5c_cierre_reduce_only_no_se_frena_en_la_franja() {
        let cabeceras = [
            (Some(2_100), None, None),
            (None, Some(250), None),
            (None, None, Some(1_000)),
        ];
        for (peso, o10, o1m) in cabeceras {
            let mut ex = OrderExecutor::new("k".into(), "s".into(), true);
            ex.set_paper_trading(true);
            ex.observar_limites(&limites(peso, o10, o1m), ex.get_synced_timestamp());
            let r =
                ExecutionProvider::execute_reduce_only_market(&ex, "BTCUSDT", true, 0.001, 0.001)
                    .await;
            assert!(r.is_ok(), "{peso:?}/{o10:?}/{o1m:?}: {r:?}");
            let r = ex
                .execute_reduce_only_market_with_report("BTCUSDT", true, 0.001, 0.001)
                .await;
            assert!(r.is_ok(), "{peso:?}/{o10:?}/{o1m:?}: {r:?}");
        }
    }

    /// El tope crítico es el del exchange: pasa mientras usado + coste ≤ L, en
    /// cada contador con su coste; las lecturas siguen en 0,8·L.
    #[test]
    fn n5c_el_tope_critico_es_el_limite_del_exchange() {
        let ex = ejecutor_con(Some(2_395), None, None, T0);
        assert!(
            critica(&ex, T0 + 1, COSTE_POSITION_RISK).is_ok(),
            "2395 + 5 = 2400"
        );
        let ex = ejecutor_con(Some(2_396), None, None, T0);
        let r = critica(&ex, T0 + 1, COSTE_POSITION_RISK);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_EXHAUSTED_WEIGHT: 2396 usado + 0 en vuelo + 5 > 2400")),
            "{r:?}"
        );
        // Una orden no pesa: con el peso en el límite pasa; una cancelación no.
        let ex = ejecutor_con(Some(2_400), None, None, T0);
        assert!(critica(&ex, T0 + 1, COSTE_ORDEN).is_ok());
        assert!(critica(&ex, T0 + 1, COSTE_CANCELACION).is_err());
        // RED antes de CL-218 (N22): la pierna algo tampoco pesa (peso IP 0
        // documentado). Con peso 1 supuesto, el par SL/TP de una posición
        // recién abierta se frenaba aquí aunque el exchange lo admitía.
        assert!(critica(&ex, T0 + 1, COSTE_PIERNA_ALGO).is_ok());
        assert!(
            critica(&ex, T0 + 1, COSTE_PIERNA_ALGO.por(2)).is_ok(),
            "el par OCO"
        );

        let ex = ejecutor_con(None, Some(299), None, T0);
        assert!(critica(&ex, T0 + 1, COSTE_ORDEN).is_ok(), "299 + 1 = 300");
        let ex = ejecutor_con(None, Some(300), None, T0);
        let r = critica(&ex, T0 + 1, COSTE_ORDEN);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_EXHAUSTED_ORDERS_10S")),
            "{r:?}"
        );
        assert!(
            critica(&ex, T0 + 1, COSTE_POSITION_RISK).is_ok(),
            "una lectura no cuenta órdenes"
        );
        assert!(
            critica(&ex, T0 + 10_000, COSTE_ORDEN).is_ok(),
            "caduca con su ventana"
        );
        let ex = ejecutor_con(None, None, Some(1_200), T0);
        let r = critica(&ex, T0 + 1, COSTE_PIERNA_ALGO);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_EXHAUSTED_ORDERS_1M")),
            "{r:?}"
        );
        assert!(critica(&ex, T0 + 60_000, COSTE_PIERNA_ALGO).is_ok());

        // La franja: la lectura frena, la crítica pasa.
        let ex = ejecutor_con(Some(2_100), None, None, T0);
        let r = ex.check_exit_rate_limits(T0 + 1, Tramo::Lectura);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT: 2100/2400")),
            "{r:?}"
        );
        assert!(
            ex.check_rate_limits(T0 + 1).is_err(),
            "las entradas tampoco"
        );
        assert!(critica(&ex, T0 + 1, COSTE_ORDEN).is_ok());
    }

    /// Las críticas admitidas y sin respuesta cuentan como usadas: N
    /// concurrentes no caben juntas en el hueco de una. Soltar el cupo las
    /// saca del libro; las lecturas no entran en él.
    #[test]
    fn n5c_las_criticas_en_vuelo_cuentan() {
        let ex = ejecutor_con(Some(2_390), None, None, T0);
        let primera = ex.check_exit_rate_limits(T0 + 1, Tramo::Critica(COSTE_POSITION_RISK));
        assert!(primera.is_ok());
        let segunda = ex.check_exit_rate_limits(T0 + 1, Tramo::Critica(COSTE_POSITION_RISK));
        assert!(segunda.is_ok(), "2390 + 5 + 5 = 2400");
        let r = critica(&ex, T0 + 1, COSTE_POSITION_RISK);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_EXHAUSTED_WEIGHT: 2390 usado + 10 en vuelo + 5 > 2400")),
            "{r:?}"
        );
        drop(primera);
        assert!(
            critica(&ex, T0 + 1, COSTE_POSITION_RISK).is_ok(),
            "la primera respondió"
        );
        drop(segunda);
        assert_eq!(ex.uso_exchange_bloqueado().en_vuelo, [0, 0, 0]);

        let ex = ejecutor_con(None, Some(298), None, T0);
        let par = ex.check_exit_rate_limits(T0 + 1, Tramo::Critica(COSTE_PIERNA_ALGO.por(2)));
        assert!(par.is_ok(), "298 + 2 = 300");
        assert_eq!(
            ex.uso_exchange_bloqueado().en_vuelo,
            [0, 2, 2],
            "una pierna algo no pesa"
        );
        assert!(
            critica(&ex, T0 + 1, COSTE_ORDEN).is_err(),
            "el par OCO llena la ventana de 10 s"
        );
        drop(par);
        assert_eq!(ex.uso_exchange_bloqueado().en_vuelo, [0, 0, 0]);

        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        let par = ex.check_exit_rate_limits(T0 + 1, Tramo::Critica(COSTE_PIERNA_ALGO.por(2)));
        let lectura = ex.check_exit_rate_limits(T0 + 1, Tramo::Lectura);
        assert!(par.is_ok() && lectura.is_ok());
        assert_eq!(
            ex.uso_exchange_bloqueado().en_vuelo,
            [0, 2, 2],
            "la lectura no entra en el libro"
        );
        drop(lectura);
        assert_eq!(ex.uso_exchange_bloqueado().en_vuelo, [0, 2, 2]);
        drop(par);
        assert_eq!(ex.uso_exchange_bloqueado().en_vuelo, [0, 0, 0]);
    }

    /// RED antes de CL-181: un cierre (peso 0) se rechazaba por el peso que
    /// tenía en vuelo un positionRisk, y un positionRisk (0 órdenes) por el par
    /// OCO en vuelo, aunque el exchange admite los dos: no gastan en ese
    /// contador.
    #[test]
    fn n5c_un_contador_sin_coste_no_frena_por_lo_que_esta_en_vuelo() {
        let ex = ejecutor_con(Some(2_390), None, None, T0);
        let pr = ex.check_exit_rate_limits(T0 + 1, Tramo::Critica(COSTE_POSITION_RISK));
        assert!(pr.is_ok());
        ex.observar_limites(&limites(Some(2_400), None, None), T0 + 2);
        let r = critica(&ex, T0 + 2, COSTE_ORDEN);
        assert!(r.is_ok(), "un cierre no pesa: {r:?}");
        let r = critica(&ex, T0 + 2, COSTE_CANCELACION);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_EXHAUSTED_WEIGHT: 2400 usado + 5 en vuelo + 1 > 2400")),
            "una cancelación sí: {r:?}"
        );
        drop(pr);

        let ex = ejecutor_con(None, Some(298), None, T0);
        let par = ex.check_exit_rate_limits(T0 + 1, Tramo::Critica(COSTE_PIERNA_ALGO.por(2)));
        assert!(par.is_ok());
        ex.observar_limites(&limites(None, Some(300), None), T0 + 2);
        let r = critica(&ex, T0 + 2, COSTE_POSITION_RISK);
        assert!(r.is_ok(), "positionRisk no cuenta órdenes: {r:?}");
        assert!(critica(&ex, T0 + 2, COSTE_ORDEN).is_err());
        drop(par);
    }

    /// El tramo crítico respeta los frenos del exchange y no el kill-switch
    /// (CL-3); las entradas siguen bloqueadas por él.
    #[test]
    fn n5c_frenos_y_kill_switch_en_el_tramo_critico() {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        let ahora = current_synced_timestamp_ms(None);
        ex.trigger_kill_switch();
        assert!(critica(&ex, ahora, COSTE_ORDEN).is_ok());
        assert!(ex.check_exit_rate_limits(ahora, Tramo::Lectura).is_ok());
        assert!(matches!(ex.check_rate_limits(ahora), Err(e) if e.contains("KILL SWITCH")));
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let r = critica(&ex, ahora, COSTE_ORDEN);
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_COOLDOWN")),
            "{r:?}"
        );
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let r = critica(&ex, ahora + 31_000, COSTE_ORDEN);
        assert!(matches!(&r, Err(e) if e.starts_with("RATE_BRAKE")), "{r:?}");
    }

    /// Guarda de fuente: cada ruta lleva su tramo. Críticas: lo que cierra,
    /// protege o sostiene una posición. Lecturas: el resto. El listado algo
    /// es crítico con símbolo y lectura sin él; el barrido de huérfanas pasa
    /// por el de lectura; y los cupos que preceden a otra admisión se sueltan
    /// antes de ella.
    #[test]
    fn n5c_tramos_por_ruta() {
        let codigo = include_str!("executor.rs");
        let cuerpo = |f: &str| -> &str {
            let Some(i) = codigo.rfind(&format!("fn {f}(")) else {
                return "";
            };
            let fin = ["\n    pub ", "\n    fn ", "\n    async fn "]
                .iter()
                .filter_map(|m| codigo[i + 3..].find(m).map(|k| i + 3 + k))
                .min()
                .unwrap_or(codigo.len());
            &codigo[i..fin]
        };
        for f in [
            "fetch_position_risk",
            "posiciones_vigilante",
            "cancel_algo_order_ids",
            "cancel_all_algo_open_orders",
            "place_algo_leg",
            "execute_reduce_only_market_with_report",
            "execute_reduce_only_market",
            "execute_exchange_trailing_stop",
            "execute_oco_order",
            "cancel_order",
            "cancel_all_symbol_orders",
            "query_order",
            "cancel_symbol_orders_and_brackets",
        ] {
            let c = cuerpo(f);
            assert!(c.contains("Tramo::Critica("), "{f} es crítica");
            assert!(
                !c.contains("Tramo::Lectura"),
                "{f} no lee en el tramo de lectura"
            );
        }
        for f in [
            "descargar_tramos",
            "fetch_income_page",
            "fetch_open_orders_inner",
            "fetch_open_positions",
            // La misma peticion abastece la lectura USDT y la cartera operativa.
            "fetch_account_texto",
            "fetch_commission_rate",
            "check_rate_limits",
            "fetch_hedge_mode",
            "ensure_hedge_mode",
        ] {
            let c = cuerpo(f);
            assert!(c.contains("Tramo::Lectura"), "{f} es lectura");
            assert!(!c.contains("Tramo::Critica("), "{f} no es crítica");
        }
        let algo = cuerpo("fetch_open_algo_orders_inner");
        assert!(
            algo.contains(
                "Some(_) => Tramo::Critica(crate::binance_api::COSTE_ALGO_ABIERTAS_SIMBOLO)"
            ),
            "el listado algo de un símbolo es crítico"
        );
        assert!(
            algo.contains("None => Tramo::Lectura"),
            "el listado algo sin símbolo es lectura"
        );
        assert_eq!(
            algo.matches("check_exit_rate_limits(").count(),
            1,
            "una sola admisión"
        );
        assert!(
            algo.contains("self.check_exit_rate_limits(timestamp, tramo)?"),
            "el tramo elegido es el que se admite"
        );
        assert!(cuerpo("fetch_open_algo_orders").contains("inner(Some(symbol))"));
        assert!(cuerpo("fetch_all_open_algo_orders").contains("inner(None)"));

        let aplanado = cuerpo("aplanar_cuenta");
        assert_eq!(
            aplanado
                .matches("Tramo::Critica(crate::binance_api::COSTE_ORDEN)")
                .count(),
            2
        );
        assert!(aplanado.contains("self.purgar_ordenes_de_cuenta_plana().await?"));
        let barrido = cuerpo("purgar_ordenes_de_cuenta_plana");
        assert!(barrido.contains("fetch_all_open_orders()"));
        assert!(barrido.contains("fetch_all_open_algo_orders()"));
        assert!(barrido.contains("simbolos_con_ordenes(regulares, condicionales)"));
        assert!(!barrido.contains("sin_posicion"));
        assert!(barrido.contains("cancel_symbol_orders_and_brackets"));

        let oco = cuerpo("execute_oco_order");
        let suelta = oco.find("drop(cupo);").unwrap_or(usize::MAX);
        assert!(
            suelta < oco.find("if sl_down {").unwrap_or(0),
            "el par OCO sale del libro antes de reintentar"
        );
        let todas = cuerpo("cancel_all_symbol_orders");
        assert!(
            todas.find("drop(cupo);").unwrap_or(usize::MAX)
                < todas.find("self.cancel_all_algo_open_orders(").unwrap_or(0),
            "el DELETE sale del libro antes de la purga algo"
        );
    }

    /// RED antes de CL-182: en los brazos `Ok(_cupo) => envío.await` el cupo
    /// caía al acabar el brazo y la cabecera se registraba después; entre
    /// medias el coste no estaba ni en vuelo ni en el uso y otra admisión
    /// crítica podía ocupar su hueco.
    #[test]
    fn n5c_la_cabecera_se_registra_con_el_cupo_vivo() {
        let codigo = include_str!("executor.rs");
        let cuerpo = |f: &str| -> &str {
            let Some(i) = codigo.rfind(&format!("fn {f}(")) else {
                return "";
            };
            let fin = ["\n    pub ", "\n    fn ", "\n    async fn "]
                .iter()
                .filter_map(|m| codigo[i + 3..].find(m).map(|k| i + 3 + k))
                .min()
                .unwrap_or(codigo.len());
            &codigo[i..fin]
        };
        for (f, n) in [
            ("cancel_symbol_orders_and_brackets", 1),
            ("aplanar_cuenta", 2),
            ("execute_oco_order", 2),
        ] {
            let c = cuerpo(f);
            let brazos: Vec<&str> = c
                .match_indices("Ok(cupo) =>")
                .filter(|&(i, _)| c[i.saturating_sub(200)..i].contains("Tramo::Critica("))
                .map(|(i, _)| c[i..].split("Err(e) => Err(e)").next().unwrap_or(""))
                .collect();
            assert_eq!(brazos.len(), n, "{f}: brazos críticos");
            for b in brazos {
                assert!(
                    b.contains("self.update_limits("),
                    "{f}: cabecera tras soltar el cupo: {b}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests_decima_ola {
    use super::*;

    /// D-628: con spread de 1 y 2 ticks el precio pasivo se une al mejor nivel
    /// propio; con 3 ticks mejora dentro del spread sin cruzarlo.
    #[test]
    fn d628_precio_pasivo_se_une_al_mejor_nivel() {
        let t = 0.1;
        // spread 1 tick
        let (bid, ask) = (60_000.0, 60_000.1);
        let mid = (bid + ask) / 2.0;
        assert!((passive_join_price(mid, t, false) - bid).abs() < 1e-9);
        assert!((passive_join_price(mid, t, true) - ask).abs() < 1e-9);
        // spread 2 ticks
        let (bid, ask) = (60_000.0, 60_000.2);
        let mid = (bid + ask) / 2.0;
        assert!((passive_join_price(mid, t, false) - bid).abs() < 1e-9);
        assert!((passive_join_price(mid, t, true) - ask).abs() < 1e-9);
        // spread 3 ticks: dentro del spread y sin cruzar
        let (bid, ask) = (60_000.0, 60_000.3);
        let mid = (bid + ask) / 2.0;
        let buy = passive_join_price(mid, t, false);
        let sell = passive_join_price(mid, t, true);
        assert!(buy >= bid - 1e-9 && buy < ask - 1e-9);
        assert!(sell <= ask + 1e-9 && sell > bid + 1e-9);
    }

    /// D-629: el redondeo no deja residuo flotante que `ryu` imprima.
    #[test]
    fn d629_redondeo_sin_residuo_flotante() {
        let q = OrderExecutor::round_to_step_size(0.123456, 0.00001);
        assert_eq!(ryu::Buffer::new().format(q), "0.12345");
        let p = OrderExecutor::round_price_to_tick(0.30000000000000004, 0.1, false);
        assert_eq!(ryu::Buffer::new().format(p), "0.3");
    }

    /// D-629: el ajuste a múltiplo exacto es relativo, no absoluto.
    #[test]
    fn d629_redondeo_invariante_de_escala() {
        let casi = 3_000.0 - 3_000.0 * 1e-13;
        assert_eq!(OrderExecutor::round_to_step_size(casi, 1.0), 3_000.0);
        let grande = 1_500_000.0 - 1_500_000.0 * 1e-13;
        assert_eq!(OrderExecutor::round_to_step_size(grande, 1.0), 1_500_000.0);
        // un valor genuinamente por debajo del múltiplo sí se trunca
        assert_eq!(OrderExecutor::round_to_step_size(2_999.5, 1.0), 2_999.0);
    }

    /// D-630: stops y objetivos se redondean ALEJÁNDOSE de la entrada.
    #[test]
    fn d630_stops_y_objetivos_se_alejan_de_la_entrada() {
        let t = 0.1;
        // largo: stop hacia abajo, objetivo hacia arriba
        assert!(
            (OrderExecutor::round_stop_away_from_entry(59_000.05, t, true) - 59_000.0).abs() < 1e-9
        );
        assert!(
            (OrderExecutor::round_target_away_from_entry(61_000.05, t, true) - 61_000.1).abs()
                < 1e-9
        );
        // corto: stop hacia arriba, objetivo hacia abajo
        assert!(
            (OrderExecutor::round_stop_away_from_entry(61_000.05, t, false) - 61_000.1).abs()
                < 1e-9
        );
        assert!(
            (OrderExecutor::round_target_away_from_entry(59_000.05, t, false) - 59_000.0).abs()
                < 1e-9
        );
    }

    /// D-629: pasos o precios inválidos no producen cantidades enviables.
    #[test]
    fn d629_entradas_invalidas_devuelven_cero() {
        assert_eq!(OrderExecutor::round_to_step_size(1.0, 0.0), 0.0);
        assert_eq!(OrderExecutor::round_to_step_size(1.0, f64::NAN), 0.0);
        assert_eq!(
            OrderExecutor::round_price_to_tick(60_000.0, f64::NAN, true),
            0.0
        );
        assert_eq!(passive_join_price(f64::NAN, 0.1, false), 0.0);
    }
}

#[cfg(test)]
mod tests_b3_audit {
    use super::*;
    use crate::order_types::IncomeEntry;

    fn entry(tran: u64, time: u64, sym: &str, itype: &str, income: f64) -> IncomeEntry {
        IncomeEntry {
            symbol: sym.into(),
            income_type: itype.into(),
            income,
            asset: "USDT".into(),
            time,
            tran_id: tran,
            trade_id: String::new(),
        }
    }

    /// B3.6b-aud: el solapamiento del cursor (entradas re-servidas del ms
    /// frontera) se colapsa por tranId — ni se pierden entradas nuevas del
    /// mismo ms ni se duplican las frontera.
    #[test]
    fn b36b_merge_page_dedup_por_tranid() {
        let mut acc = Vec::new();
        let mut seen = std::collections::HashSet::new();
        // Página 1: tres entradas, dos comparten ms=2000.
        let p1 = vec![
            entry(1, 1000, "SOLUSDT", "COMMISSION", -0.01),
            entry(2, 2000, "SOLUSDT", "REALIZED_PNL", -1.2),
            entry(3, 2000, "SOLUSDT", "COMMISSION", -0.01),
        ];
        assert_eq!(merge_income_page(&mut acc, &mut seen, p1), 3);
        assert_eq!(acc.len(), 3);

        // Página 2 (cursor=2000): re-sirve las dos del ms 2000 (dupes) y
        // agrega una nueva del mismo ms 2000 y una posterior.
        let p2 = vec![
            entry(2, 2000, "SOLUSDT", "REALIZED_PNL", -1.2),
            entry(3, 2000, "SOLUSDT", "COMMISSION", -0.01),
            entry(4, 2000, "SOLUSDT", "COMMISSION", -0.02),
            entry(5, 3000, "SOLUSDT", "FUNDING_FEE", 0.004),
        ];
        assert_eq!(merge_income_page(&mut acc, &mut seen, p2), 2);
        assert_eq!(acc.len(), 5);
        // La entrada #4 (mismo ms que las dupes, tranId distinto) sobrevive.
        assert!(acc.iter().any(|e| e.tran_id == 4));
        assert!(acc.iter().any(|e| e.tran_id == 5));
    }

    /// tranId=0 (payload degradado): la tupla completa actúa de clave.
    #[test]
    fn b36b_merge_page_dedup_sin_tranid() {
        let mut acc = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let p1 = vec![entry(0, 1000, "BTCUSDT", "COMMISSION", -0.05)];
        merge_income_page(&mut acc, &mut seen, p1);
        // Idéntica re-servida: dup. Distinta income mismo ms: nueva.
        let p2 = vec![
            entry(0, 1000, "BTCUSDT", "COMMISSION", -0.05),
            entry(0, 1000, "BTCUSDT", "REALIZED_PNL", 3.0),
        ];
        assert_eq!(merge_income_page(&mut acc, &mut seen, p2), 1);
        assert_eq!(acc.len(), 2);
    }
}

#[cfg(test)]
mod tests_m4_c01 {
    use super::*;
    use crate::order_types::OrderAck;

    fn executor() -> OrderExecutor {
        OrderExecutor::new("test_key".to_string(), "test_secret".to_string(), true)
    }

    /// apply_ack se keyea por ack.client_order_id — DEBE coincidir con la clave
    /// de register_intent o el ack aterriza en una entrada separada del registry.
    fn ack(coid: &str, status: &str, order_id: u64, executed: f64) -> OrderAck {
        OrderAck {
            client_order_id: coid.to_string(),
            status: status.to_string(),
            order_id,
            executed_qty: executed,
            ..Default::default()
        }
    }

    /// M4-C01 núcleo: un intent registrado (status=New, order_id=0) NO es una
    /// confirmación del exchange. Antes del fix la ruta WS retornaba Ok(()) en
    /// este punto (fire-and-forget: la orden podía perderse en silencio si la
    /// conexión moría). Ahora debe agotar el deadline y reportar Timeout.
    #[tokio::test]
    async fn m4c01_intent_only_never_confirms() {
        let ex = executor();
        ex.registry()
            .register_intent("c1", "BTCUSDT", "BUY", "LONG", "MARKET", 1.0, 1000);
        assert_eq!(
            ex.await_resolution("c1", 200).await,
            OrderResolution::Timeout
        );
    }

    /// Solo un ack DEL exchange (order_id > 0) resuelve: NEW ⇒ Accepted,
    /// REJECTED ⇒ Rejected.
    #[tokio::test]
    async fn m4c01_exchange_ack_accepts_and_rejects() {
        let ex = executor();
        ex.registry()
            .register_intent("c2", "BTCUSDT", "BUY", "LONG", "MARKET", 1.0, 1000);
        ex.registry().apply_ack(&ack("c2", "NEW", 1234, 0.0), 1100);
        assert_eq!(
            ex.await_resolution("c2", 200).await,
            OrderResolution::Accepted
        );

        ex.registry()
            .register_intent("c3", "BTCUSDT", "BUY", "LONG", "MARKET", 1.0, 1000);
        ex.registry()
            .apply_ack(&ack("c3", "REJECTED", 1235, 0.0), 1100);
        assert_eq!(
            ex.await_resolution("c3", 200).await,
            OrderResolution::Rejected
        );
    }

    /// Fill parcial antes de un terminal ⇒ existe posición real ⇒ Accepted
    /// (executed_qty > 0 domina sobre el estado CANCELED: el remanente cancelado
    /// no borra la qty ya ejecutada que el host debe bracketear).
    #[tokio::test]
    async fn m4c01_partial_fill_before_terminal_is_accepted() {
        let ex = executor();
        ex.registry()
            .register_intent("c4", "BTCUSDT", "BUY", "LONG", "MARKET", 1.0, 1000);
        ex.registry()
            .apply_ack(&ack("c4", "CANCELED", 1236, 0.4), 1100);
        assert_eq!(
            ex.await_resolution("c4", 200).await,
            OrderResolution::Accepted
        );
    }

    /// Paper trading: sin exchange que consultar ⇒ el gate no debe bloquear ni
    /// falsear rechazos. await_resolution y resolve_via_rest cortocircuitan a
    /// Accepted, y confirm_ws_dispatch retorna Ok(()).
    #[tokio::test]
    async fn m4c01_paper_trading_short_circuits() {
        let mut ex = executor();
        ex.set_paper_trading(true);
        assert_eq!(
            ex.await_resolution("whatever", 60_000).await,
            OrderResolution::Accepted
        );
        assert_eq!(
            ex.resolve_via_rest("BTCUSDT", "whatever").await,
            OrderResolution::Accepted
        );
        assert!(ex.confirm_ws_dispatch("BTCUSDT", "whatever").await.is_ok());
    }
}

#[cfg(test)]
mod tests_query_evidence {
    use super::*;

    fn ack(status: &str, qty: f64) -> OrderAck {
        OrderAck {
            symbol: "AUDITUSDT".into(),
            client_order_id: "intent-1".into(),
            side: "BUY".into(),
            order_id: 123,
            orig_qty: 1.0,
            executed_qty: qty,
            status: status.into(),
            ..Default::default()
        }
    }

    #[test]
    fn invalid_or_missing_query_does_not_mutate_the_registry() {
        let ex = OrderExecutor::new("fixture".into(), "fixture".into(), true);
        let mut foreign = ack("NEW", 0.0);
        foreign.symbol = "OTHERUSDT".into();
        for result in [Ok(&foreign), Err("-2013"), Err("network timeout")] {
            assert_eq!(
                ex.record_query_resolution("AUDITUSDT", "intent-1", result),
                OrderResolution::Timeout
            );
        }
        assert_eq!(ex.registry().stats().total, 0);
    }

    #[test]
    fn known_intent_side_and_order_identity_cannot_be_replaced() {
        let ex = OrderExecutor::new("fixture".into(), "fixture".into(), true);
        ex.registry()
            .register_intent("intent-1", "AUDITUSDT", "SELL", "SHORT", "LIMIT", 1.0, 1);
        assert_eq!(
            ex.record_query_resolution("AUDITUSDT", "intent-1", Ok(&ack("NEW", 0.0))),
            OrderResolution::Timeout
        );
        assert_eq!(ex.registry().get("intent-1").unwrap().side, "SELL");
        let mut original = ack("NEW", 0.0);
        original.side = "SELL".into();
        ex.registry().apply_ack(&original, 2);
        original.order_id += 1;
        assert_eq!(
            ex.record_query_resolution("AUDITUSDT", "intent-1", Ok(&original)),
            OrderResolution::Timeout
        );
        assert_eq!(ex.registry().get("intent-1").unwrap().order_id, 123);
    }

    #[test]
    fn stale_zero_fill_terminal_cannot_erase_a_known_partial_fill() {
        let ex = OrderExecutor::new("fixture".into(), "fixture".into(), true);
        let partial = ack("PARTIALLY_FILLED", 0.4);
        assert_eq!(
            ex.record_query_resolution("AUDITUSDT", "intent-1", Ok(&partial)),
            OrderResolution::Accepted
        );
        let stale_terminal = ack("CANCELED", 0.0);
        assert_eq!(
            ex.record_query_resolution("AUDITUSDT", "intent-1", Ok(&stale_terminal)),
            OrderResolution::Accepted
        );
        assert_eq!(ex.registry().get("intent-1").unwrap().executed_qty, 0.4);
    }

    #[test]
    fn valid_terminal_nofill_and_new_keep_different_outcomes() {
        let ex = OrderExecutor::new("fixture".into(), "fixture".into(), true);
        assert_eq!(
            ex.record_query_resolution("AUDITUSDT", "intent-1", Ok(&ack("NEW", 0.0))),
            OrderResolution::Accepted
        );
        assert_eq!(
            ex.record_query_resolution("AUDITUSDT", "intent-1", Ok(&ack("CANCELED", 0.0))),
            OrderResolution::Rejected
        );
    }
}

#[cfg(test)]
mod tests_m4_c02 {
    use super::*;

    fn executor() -> OrderExecutor {
        OrderExecutor::new("test_key".to_string(), "test_secret".to_string(), true)
    }

    /// M4-C02 path #3: el freno por rate-limit debe ser TEMPORAL, no permanente.
    /// Antes: 3×429 (transitorio, ya cubierto por cooldown) llamaba
    /// trigger_kill_switch() → kill_switch latcheado PARA SIEMPRE →
    /// check_rate_limits bloqueaba TODA ejecución (incluido el cierre de
    /// posiciones) hasta reiniciar el proceso → riesgo de liquidación.
    /// Ahora: freno con auto-expiración; el flag permanente NO se arma.
    #[test]
    fn m4c02_rate_brake_is_time_bound_not_permanent() {
        let ex = executor();
        let now = current_synced_timestamp_ms(None);
        for _ in 0..3 {
            ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=1");
        }
        // El kill-switch permanente (incidentes reales) NO se arma por rate-limit.
        assert!(!ex.is_kill_switch_active());
        // Dentro de la ventana (brake ≈ now + 1s + 60s): bloqueado por RATE_BRAKE.
        let blocked = ex.check_rate_limits(now);
        assert!(
            matches!(&blocked, Err(e) if e.starts_with("RATE_BRAKE")),
            "esperado RATE_BRAKE dentro de la ventana, got {:?}",
            blocked
        );
        // Tras la ventana (+120s > 61s): el freno AUTO-EXPIRA (antes: permanente).
        let cleared = ex.check_rate_limits(now + 120_000);
        assert!(
            !matches!(&cleared, Err(e) if e.starts_with("RATE_BRAKE")),
            "el freno no expiró tras la ventana: {:?}",
            cleared
        );
    }

    /// HTTP 418 (IP ban) tampoco debe latchear permanentemente: freno por la
    /// ventana de ban, auto-expira. Si el ban persiste, el próximo 418 re-latchea.
    #[test]
    fn m4c02_http_418_brake_expires() {
        let ex = executor();
        let now = current_synced_timestamp_ms(None);
        ex.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=1");
        assert!(!ex.is_kill_switch_active());
        // ban_s=1 → brake = now + 1s. Dentro: bloqueado.
        assert!(matches!(ex.check_rate_limits(now), Err(e) if e.starts_with("RATE_BRAKE")));
        // +10s: expirado.
        assert!(
            !matches!(ex.check_rate_limits(now + 10_000), Err(e) if e.starts_with("RATE_BRAKE"))
        );
    }
    /// CL-3: tras el kill-switch, las salidas siguen disponibles. Antes
    /// `flatten_all_positions` abortaba en su primera lectura
    /// (`fetch_position_risk`) con «KILL SWITCH ACTIVE».
    #[test]
    fn cl3_el_kill_switch_no_bloquea_las_salidas() {
        let ex = executor();
        let now = current_synced_timestamp_ms(None);
        ex.trigger_kill_switch();
        assert!(ex.is_kill_switch_active());
        assert!(
            matches!(ex.check_rate_limits(now), Err(e) if e.contains("KILL SWITCH")),
            "las entradas deben seguir bloqueadas"
        );
        assert!(ex.check_exit_rate_limits(now, Tramo::Lectura).is_ok());
    }

    /// CL-3: guardia de fuente. Cada ruta de lectura, cancelación o cierre
    /// reduce-only (las que usa `flatten_all_positions` y los cierres del
    /// núcleo) usa la variante que ignora el kill-switch; las de entrada no.
    #[test]
    fn cl3_rutas_de_salida_y_de_entrada() {
        let codigo = include_str!("executor.rs");
        let cuerpo = |f: &str| {
            let i = codigo.rfind(&format!("fn {f}(")).expect(f);
            let fin = ["\n    pub ", "\n    fn ", "\n    async fn "]
                .iter()
                .filter_map(|m| codigo[i + 3..].find(m).map(|k| i + 3 + k))
                .min()
                .unwrap_or(codigo.len());
            &codigo[i..fin]
        };
        for f in [
            "fetch_position_risk",
            "posiciones_vigilante",
            "cancel_all_algo_open_orders",
            "cancel_all_symbol_orders",
            "cancel_order",
            "execute_reduce_only_market",
            "fetch_open_positions",
            // La misma peticion abastece la lectura USDT y la cartera operativa.
            "fetch_account_texto",
            // CL-20: piernas protectoras (reductoras por construcción).
            "place_algo_leg",
            "execute_oco_order",
            "execute_exchange_trailing_stop",
        ] {
            assert!(
                cuerpo(f).contains("check_exit_rate_limits("),
                "{f} debe ignorar el kill-switch"
            );
        }
        for f in [
            "execute_raw_qty_with_client_id",
            "execute_order",
            "set_leverage",
        ] {
            let c = cuerpo(f);
            assert!(
                c.contains("check_rate_limits(") && !c.contains("check_exit_rate_limits("),
                "{f} debe respetar el kill-switch"
            );
        }
    }

    /// F1-005 (Ola Ω150): un 2xx concurrente durante una ventana de cooldown
    /// activa NO debe borrar `consecutive_429`. Solo cuando `now >= cooldown_until_ms`
    /// se restablece el contador a 0.
    #[test]
    fn f1_005_concurrent_2xx_during_cooldown_preserves_consecutive_429() {
        let ex = executor();
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        assert_eq!(ex.client.freno().consecutive_429.load(Ordering::Relaxed), 2);

        // Un 2xx concurrente llega mientras el cooldown de 30s sigue activo:
        ex.update_limits(&crate::client::BinanceRateLimits {
            weight_1m: Some(400),
            orders_10s: Some(5),
            orders_1m: Some(20),
        });
        assert_eq!(
            ex.client.freno().consecutive_429.load(Ordering::Relaxed),
            2,
            "un 2xx concurrente durante cooldown activo no debe borrar consecutive_429"
        );

        // Un tercer 429 en la misma ráfaga activa RATE_BRAKE temporal:
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        assert_eq!(ex.client.freno().consecutive_429.load(Ordering::Relaxed), 3);
        let now = current_synced_timestamp_ms(None);
        assert!(
            matches!(ex.check_rate_limits(now), Err(e) if e.starts_with("RATE_BRAKE")),
            "el 3er 429 debe activar RATE_BRAKE pese al 2xx concurrente intermedio"
        );

        // Una vez expirado el cooldown, un 2xx sano sí restablece consecutive_429 a 0:
        ex.client
            .freno()
            .cooldown_until_ms
            .store(0, Ordering::Relaxed);
        ex.update_limits(&crate::client::BinanceRateLimits {
            weight_1m: Some(100),
            orders_10s: Some(1),
            orders_1m: Some(5),
        });
        assert_eq!(ex.client.freno().consecutive_429.load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
pub(crate) mod tests_n20 {
    use super::*;
    use futures_util::FutureExt;

    const CODIGO: &str = include_str!("executor.rs");

    /// Cuerpo de la última `fn {f}(` del archivo (la del impl), como en tests_n5b.
    pub(crate) fn cuerpo(f: &str) -> &'static str {
        let Some(i) = CODIGO.rfind(&format!("fn {f}(")) else {
            return "";
        };
        let fin = ["\n    pub ", "\n    fn ", "\n    async fn "]
            .iter()
            .filter_map(|m| CODIGO[i + 3..].find(m).map(|k| i + 3 + k))
            .min()
            .unwrap_or(CODIGO.len());
        &CODIGO[i..fin]
    }

    fn ex() -> OrderExecutor {
        OrderExecutor::new("k".into(), "s".into(), true)
    }

    fn rechazo<T: std::fmt::Debug>(r: Option<Result<T, String>>, prefijo: &str) -> bool {
        matches!(r, Some(Err(ref e)) if e.starts_with(prefijo))
    }

    /// RED antes de CL-184: la descarga de exchangeInfo y su reintento no
    /// miraban el freno; con un 418 o dentro del Retry-After de un 429
    /// salían igual (el primer sondeo quedaba esperando a la red). El
    /// rechazo local no cuenta como 429: hacen falta tres reales.
    #[tokio::test]
    async fn cl184_exchange_info_no_sale_dentro_del_freno() {
        let ex = ex();
        ex.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=300");
        let r = ex.fetch_all_symbol_filters().now_or_never();
        assert!(rechazo(r, "RATE_BRAKE"), "con un 418 exchangeInfo no sale");

        let ex = self::ex();
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let r = ex.fetch_all_symbol_filters().now_or_never();
        assert!(
            rechazo(r, "RATE_LIMIT_COOLDOWN"),
            "dentro del Retry-After no sale"
        );
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let ahora = ex.get_synced_timestamp();
        assert!(
            matches!(ex.check_backoff(ahora), Err(ref e) if e.starts_with("RATE_LIMIT_COOLDOWN")),
            "el rechazo local no contó como 429"
        );
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        assert!(matches!(ex.check_backoff(ahora), Err(ref e) if e.starts_with("RATE_BRAKE")));
    }

    /// RED antes de CL-184: ninguno de los dos envíos de exchangeInfo tenía
    /// freno. Sólo el freno, sin el 80 %: los cierres necesitan los filtros.
    #[test]
    fn cl184_los_dos_envios_de_exchange_info_frenan() {
        let c = cuerpo("descargar_filtros");
        let envios: Vec<usize> = c
            .match_indices(".get_payload_with_timeout(")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(envios.len(), 2, "descarga y reintento");
        assert!(
            c[..envios[0]].contains("check_backoff("),
            "freno antes de la descarga"
        );
        assert!(
            c[envios[0]..envios[1]].contains("check_backoff("),
            "freno antes del reintento"
        );
        assert!(
            !c.contains("check_exit_rate_limits("),
            "sin el tramo del 80 %"
        );
    }

    fn filtro_con_minimo(dato: Option<&str>, local: f64) -> SymbolFilter {
        let mut filtros = vec![
            serde_json::json!({"filterType":"LOT_SIZE","stepSize":"1"}),
            serde_json::json!({"filterType":"PRICE_FILTER","tickSize":"0.1"}),
        ];
        if let Some(valor) = dato {
            filtros.push(serde_json::json!({"filterType":"MIN_NOTIONAL","notional":valor}));
        }
        let info = serde_json::json!({"symbols":[{"symbol":"X","filters":filtros}]});
        OrderExecutor::filtros_con_minimo_local(&info, |_| Some(local))["X"]
    }

    #[test]
    fn arranque_minimo_publicado_prevalece_sobre_ambas_copias() {
        for local in [3.0, 10.0] {
            for (dato, valor, piso) in [("5", 5.0, 5.0), ("7", 7.0, 7.0), ("3", 3.0, 5.0)] {
                let f = filtro_con_minimo(Some(dato), local);
                assert!(f.minimo_publicado_en.is_some());
                assert_eq!(f.min_notional, valor);
                assert_eq!(
                    risk_engine::capital_regime::effective_min_notional(f.min_notional),
                    piso
                );
            }
        }
    }

    #[test]
    fn arranque_minimo_ausente_o_ilegible_conserva_el_origen_local() {
        for (local, piso) in [(3.0, 5.0), (10.0, 10.0)] {
            for dato in [None, Some("ilegible")] {
                let f = filtro_con_minimo(dato, local);
                assert!(f.minimo_publicado_en.is_none());
                assert_eq!(f.min_notional, local);
                assert_eq!(
                    risk_engine::capital_regime::effective_min_notional(f.min_notional),
                    piso
                );
            }
        }
    }

    #[test]
    fn arranque_minimo_de_reserva_no_se_presenta_como_publicado() {
        for dato in ["0", "-1", "NaN", "inf"] {
            let f = filtro_con_minimo(Some(dato), f64::NAN);
            assert_eq!(f.min_notional, 5.0);
            assert!(f.minimo_publicado_en.is_none());
        }
    }

    /// RED antes de CL-185: una respuesta 2xx sin filtros utilizables (hasta
    /// CL-203 el cliente devolvía Ok con «TEXT_ERR…» si no pudo leer el
    /// cuerpo) era un mapa vacío, y get_symbol_filter lo guardaba encima de
    /// la caché buena.
    #[test]
    fn cl185_un_exchange_info_sin_filtros_no_es_un_mapa_vacio() {
        let ex = ex();
        for texto in [
            "TEXT_ERR: operation timed out",
            "{}",
            r#"{"symbols":[]}"#,
            r#"{"symbols":[{"symbol":"CL185USDT","filters":[
                {"filterType":"LOT_SIZE","stepSize":"0"},
                {"filterType":"PRICE_FILTER","tickSize":"0.001"}]}]}"#,
        ] {
            let r = ex.filtros_de_exchange_info(texto);
            assert!(
                matches!(r, Err(ref e) if e.starts_with("EXCHANGE_INFO_SIN_FILTROS")),
                "{texto} → {r:?}"
            );
        }
        let bueno = r#"{"symbols":[{"symbol":"CL185USDT","filters":[
            {"filterType":"LOT_SIZE","stepSize":"0.01"},
            {"filterType":"PRICE_FILTER","tickSize":"0.001"},
            {"filterType":"MIN_NOTIONAL","notional":"10"}]}]}"#;
        let mapa = ex.filtros_de_exchange_info(bueno).unwrap_or_default();
        assert_eq!(mapa.len(), 1);
        let f = mapa.get("CL185USDT").copied().unwrap_or_default();
        assert_eq!(
            (f.step_size, f.tick_size, f.min_notional),
            (0.01, 0.001, 10.0)
        );
    }

    /// RED antes de CL-185: la descarga devolvía `Ok(map)` aunque el mapa
    /// estuviera vacío.
    #[test]
    fn cl185_la_descarga_no_devuelve_un_mapa_vacio() {
        let c = cuerpo("descargar_filtros");
        assert!(c.contains("self.filtros_de_exchange_info(&text)"));
        assert!(!c.contains("Ok(map)"));
    }

    /// BTCUSDT y ETHUSDT con los specs exactos de reconciliation.rs
    /// (test_reconcile_arena_phantom_and_adoption): el registro es global y
    /// los tests corren en paralelo; con los mismos valores no se pisan.
    fn registro_btc_eth() {
        use quantum_arena::symbol_registry::SymbolSpec;
        let spec = |symbol: &str, paso: f64, tick: f64| SymbolSpec {
            symbol: symbol.into(),
            step_size: paso,
            tick_size: tick,
            min_qty: paso,
            min_notional: 5.0,
            max_leverage: 50,
            maker_fee: 0.0002,
            taker_fee: 0.0004,
            is_shadow: false,
        };
        quantum_arena::symbol_registry::update_registry(vec![
            spec("BTCUSDT", 0.001, 0.1),
            spec("ETHUSDT", 0.01, 0.01),
        ]);
    }

    /// RED antes de CL-186: un símbolo del registro que el exchangeInfo
    /// guardado no trae salía por el paso 4 sin entrar en ninguna caché, así
    /// que cada entrada, cierre y auditoría volvía a descargar exchangeInfo.
    #[tokio::test]
    async fn cl186_un_simbolo_ausente_de_exchange_info_no_redescarga() {
        registro_btc_eth();
        assert!(
            quantum_arena::symbol_registry::try_index("BTCUSDT").is_some(),
            "el registro de la prueba no tiene BTCUSDT"
        );
        let ex = ex();
        ex.symbol_filters
            .store(Arc::new(std::collections::HashMap::from([(
                "CL186OTROUSDT".to_string(),
                SymbolFilter {
                    min_qty: 1.0,
                    step_size: 1.0,
                    tick_size: 0.01,
                    min_notional: 5.0,
                    ..Default::default()
                },
            )])));
        // El 418 rechaza la descarga sin red (CL-184).
        ex.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=300");
        let r = ex.get_symbol_filter("BTCUSDT").now_or_never();
        assert!(
            matches!(r, Some(Ok(f)) if f.step_size == 0.001 && f.tick_size == 0.1),
            "{r:?}"
        );
        assert_eq!(
            ex.negative_symbol_cache_len(),
            1,
            "entra en la caché negativa"
        );
        // RV16-T: sin freno, otra descarga quedaría esperando a la red (None);
        // un Some en el primer sondeo prueba que la sirve la caché negativa.
        ex.client
            .freno()
            .rate_brake_until_ms
            .store(0, Ordering::Relaxed);
        let r = ex.get_symbol_filter("BTCUSDT").now_or_never();
        assert!(
            matches!(r, Some(Ok(f)) if f.step_size == 0.001 && f.tick_size == 0.1),
            "no redescarga: {r:?}"
        );

        // Sin exchangeInfo guardado el fallo no prueba la ausencia: no se cachea.
        let ex = self::ex();
        ex.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=300");
        let r = ex.get_symbol_filter("BTCUSDT").now_or_never();
        assert!(matches!(r, Some(Ok(f)) if f.step_size == 0.001), "{r:?}");
        assert_eq!(ex.negative_symbol_cache_len(), 0);
    }

    /// El código de producción: lo anterior al primer módulo de pruebas.
    fn produccion() -> &'static str {
        CODIGO.split("#[cfg(test)]").next().unwrap_or("")
    }

    /// RED antes de CL-187: el modo hedge (la consulta del refresco OMS cada
    /// 60 s y la del arranque) y la hora del servidor salían durante el
    /// Retry-After de un 429 o el freno; el primer sondeo esperaba a la red.
    #[tokio::test]
    async fn cl187_modo_hedge_y_hora_no_salen_dentro_del_freno() {
        for (armado, prefijo) in [
            (
                "HTTP_429_RATE_LIMITED retry_after=30",
                "RATE_LIMIT_COOLDOWN",
            ),
            ("HTTP_418_IP_BANNED retry_after=300", "RATE_BRAKE"),
        ] {
            let ex = ex();
            ex.handle_rate_limit_error(armado);
            assert!(
                rechazo(ex.ensure_hedge_mode().now_or_never(), prefijo),
                "{armado}"
            );
            assert!(
                rechazo(ex.fetch_hedge_mode().now_or_never(), prefijo),
                "{armado}"
            );
            let hora = <OrderExecutor as ExecutionProvider>::fetch_server_time(&ex).now_or_never();
            assert!(rechazo(hora, prefijo), "{armado}");
            assert!(
                ex.is_hedge_mode.load(Ordering::Relaxed),
                "sin respuesta no hay evidencia de one-way"
            );
        }
        let ex = ex();
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let _ = ex.ensure_hedge_mode().now_or_never();
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let ahora = ex.get_synced_timestamp();
        assert!(
            matches!(ex.check_backoff(ahora), Err(ref e) if e.starts_with("RATE_LIMIT_COOLDOWN")),
            "el rechazo local no contó como 429"
        );
    }

    /// RED antes de CL-187: por encima del 80 % el modo hedge salía igual.
    #[tokio::test]
    async fn cl187_el_modo_frena_en_la_franja_de_lectura() {
        use super::tests_lg3::limites;
        let ex = ex();
        ex.observar_limites(&limites(Some(2_000), None, None), ex.get_synced_timestamp());
        let esperado = "RATE_LIMIT_HEADROOM_WEIGHT: 2000/2400";
        assert!(rechazo(ex.ensure_hedge_mode().now_or_never(), esperado));
        assert!(rechazo(ex.fetch_hedge_mode().now_or_never(), esperado));
    }

    /// RED antes de CL-187: las dos consultas del modo hedge no miraban el
    /// freno ni registraban la cabecera de su respuesta (`let (_, body)`).
    /// Cada lectura de cuenta frena antes de get_payload_account, que
    /// readmite su reintento con el cupo de la lectura (CL-200); una nueva
    /// sin listar hace fallar el conteo.
    #[test]
    fn cl187_toda_lectura_de_cuenta_frena_y_registra_su_cabecera() {
        let llamada = "self.get_payload_account(";
        let lectores = [
            "fetch_hedge_mode",
            "ensure_hedge_mode",
            "aplanar_cuenta",
            "fetch_income_page",
            "fetch_position_risk",
            "posiciones_vigilante",
            // CARTERA-1: GET /fapi/v1/assetIndex (catalogo de colateral).
            "obtener_asset_index",
            "fetch_open_algo_orders_inner",
            "fetch_open_orders_inner",
            "fetch_open_positions",
            // La misma peticion abastece la lectura USDT y la cartera operativa.
            "fetch_account_texto",
            "fetch_commission_rate",
        ];
        // RV16-T: cada envío lleva su propio freno (entre el envío anterior, o
        // el inicio, y él) y registra su cabecera justo después.
        let mut total = 0;
        for f in lectores {
            let c = cuerpo(f);
            let envios: Vec<usize> = c.match_indices(llamada).map(|(i, _)| i).collect();
            assert!(!envios.is_empty(), "{f} ya no llama a get_payload_account");
            let mut desde = 0;
            for &i in &envios {
                let tramo = &c[desde..i];
                assert!(
                    tramo.contains("check_backoff(") || tramo.contains("check_exit_rate_limits("),
                    "{f}: un envío sin freno propio"
                );
                let fin = (i + 300..=c.len())
                    .find(|&k| c.is_char_boundary(k))
                    .unwrap_or(c.len());
                assert!(
                    c[i..fin].contains("self.update_limits(&limits)"),
                    "{f}: la cabecera no se registra"
                );
                desde = i + llamada.len();
            }
            total += envios.len();
        }
        assert_eq!(
            total,
            produccion().matches(llamada).count(),
            "lector sin listar"
        );
        let modo = cuerpo("ensure_hedge_mode");
        let post = modo.find(".post_payload(");
        assert!(post.is_some(), "ensure_hedge_mode ya no activa el modo");
        let post = post.unwrap_or(0);
        let ini = modo[..post]
            .char_indices()
            .rev()
            .nth(399)
            .map_or(0, |(k, _)| k);
        assert!(
            modo[ini..post].contains("check_backoff("),
            "el POST mira el freno"
        );
        assert!(modo[post..].contains("self.is_hedge_mode.store(false"));
        let hora = cuerpo("fetch_server_time");
        let get = hora.find(".get_payload(");
        assert!(get.is_some(), "fetch_server_time ya no consulta la hora");
        let get = get.unwrap_or(0);
        assert!(
            hora[..get].contains("check_backoff("),
            "la hora mira el freno"
        );
        assert!(
            !hora.contains("Tramo::"),
            "sólo el freno: pesa 1 y fija el reloj"
        );
    }

    /// CL-188 (refactor sin cambio de conducta): el freno 429/418 es uno por
    /// ejecutor y lo comparten los clones de su cliente (stream y NTP), con
    /// el reloj sincronizado del ejecutor. Cada ejecutor nuevo (`new`,
    /// `new_with_shared`) empieza sin él; el sucesor de una transición en
    /// caliente lo comparte con el anterior (`sucesor_de`, N26).
    #[test]
    fn cl188_los_clones_del_cliente_comparten_el_freno_y_el_reloj() {
        let ex = ex();
        let clon = ex.client().clone();
        let ahora = ex.get_synced_timestamp();
        assert!(clon.freno().comprobar(ahora).is_ok());
        ex.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=300");
        assert!(matches!(clon.freno().comprobar(ahora), Err(ref e) if e.starts_with("RATE_BRAKE")));

        let ex = self::ex();
        let clon = ex.client().clone();
        clon.freno()
            .registrar("HTTP_429_RATE_LIMITED retry_after=30");
        clon.clone()
            .freno()
            .registrar("HTTP_429_RATE_LIMITED retry_after=30");
        let ahora = ex.get_synced_timestamp();
        assert!(
            matches!(ex.check_backoff(ahora), Err(ref e) if e.starts_with("RATE_LIMIT_COOLDOWN"))
        );
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        assert!(matches!(ex.check_backoff(ahora), Err(ref e) if e.starts_with("RATE_BRAKE")));

        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        arena
            .server_time_offset_ms
            .store(3_600_000, Ordering::Relaxed);
        let ex = self::ex();
        let clon = ex.client().clone();
        ex.arena.store(Some(arena));
        let esperado = current_timestamp_ms().saturating_add(3_600_000);
        assert!(
            clon.freno().ahora_ms().abs_diff(esperado) < 1_000,
            "un solo reloj"
        );

        let solo = crate::client::BinanceClient::new("k".into(), true);
        assert!(
            solo.freno().comprobar(ahora).is_ok(),
            "un cliente suelto empieza sin freno"
        );

        // RV16-T: `new_with_shared` (también lo que devuelve `sucesor_de` cuando
        // no comparte) comparte su reloj con el freno, y lo sigue si el host
        // cambia la arena.
        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        arena
            .server_time_offset_ms
            .store(-2_000_000, Ordering::Relaxed);
        let ex = OrderExecutor::new_with_shared(
            "k".into(),
            "s".into(),
            true,
            Arc::new(crate::order_registry::OrderRegistry::new()),
            Some(arena),
        );
        let clon = ex.client().clone();
        assert!(clon.freno().ahora_ms().abs_diff(ex.get_synced_timestamp()) < 1_000);
        let otra = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        otra.server_time_offset_ms
            .store(5_000_000, Ordering::Relaxed);
        ex.arena.store(Some(otra));
        let esperado = current_timestamp_ms().saturating_add(5_000_000);
        assert!(
            clon.freno().ahora_ms().abs_diff(esperado) < 1_000,
            "sigue a la arena nueva"
        );
    }

    /// RED antes de CL-189: la hora del NTP y las dos rutas del listenKey
    /// salen por un clon del cliente, sin ejecutor, y no miraban el freno:
    /// con un 418 o dentro del Retry-After de un 429 salían igual (el primer
    /// sondeo quedaba esperando a la red). Sin freno armado salen.
    #[tokio::test]
    async fn cl189_las_rutas_sin_ejecutor_no_salen_dentro_del_freno() {
        for (error, prefijo) in [
            ("HTTP_418_IP_BANNED retry_after=300", "RATE_BRAKE"),
            (
                "HTTP_429_RATE_LIMITED retry_after=30",
                "RATE_LIMIT_COOLDOWN",
            ),
        ] {
            let ex = ex();
            let c = ex.client().clone();
            ex.handle_rate_limit_error(error);
            assert!(
                rechazo(c.fetch_server_time().now_or_never(), prefijo),
                "hora: {error}"
            );
            assert!(
                rechazo(c.create_listen_key().now_or_never(), prefijo),
                "alta: {error}"
            );
            assert!(
                rechazo(c.keep_alive_listen_key().now_or_never(), prefijo),
                "renovación: {error}"
            );
        }
        let c = ex().client().clone();
        assert!(
            !rechazo(c.fetch_server_time().now_or_never(), "RATE_"),
            "sin freno sale"
        );
        assert!(
            !rechazo(c.keep_alive_listen_key().now_or_never(), "RATE_"),
            "sin freno sale"
        );
    }

    /// RED antes de CL-190: la cancelación de la pierna hermana sale del
    /// user-data stream por un clon del cliente y no miraba el freno: dentro
    /// del Retry-After de un 429 o con un 418 salía igual. Su rechazo local,
    /// si vuelve al ejecutor, no cuenta como 429.
    #[tokio::test]
    async fn cl190_la_cancelacion_de_un_clon_no_sale_dentro_del_freno() {
        const URL: &str = "https://testnet.binancefuture.com/fapi/v1/algoOrder\
            ?symbol=BTCUSDT&clientAlgoId=cl190_SL&timestamp=1&signature=0";
        let ex = ex();
        let c = ex.client().clone();
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let e = match c.cancel_order_payload(URL).now_or_never() {
            Some(Err(e)) => e.to_string(),
            _ => String::new(),
        };
        assert!(
            e.starts_with("RATE_LIMIT_COOLDOWN"),
            "dentro del Retry-After no sale: {e}"
        );
        ex.handle_rate_limit_error(&e);
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let ahora = ex.get_synced_timestamp();
        assert!(
            matches!(ex.check_backoff(ahora), Err(ref e) if e.starts_with("RATE_LIMIT_COOLDOWN")),
            "el rechazo local no contó como 429"
        );

        let ex = self::ex();
        ex.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=300");
        let r = ex.client().clone().cancel_order_payload(URL).now_or_never();
        let r = r.map(|r| r.map_err(|e| e.to_string()));
        assert!(rechazo(r, "RATE_BRAKE"), "con un 418 no sale");
    }

    /// RED antes de CL-191: `record_query_resolution` llevaba el único
    /// `.expect` de producción del ejecutor y del cliente (inalcanzable: la
    /// clasificación devuelve Timeout ante un error de consulta). Regla del
    /// proyecto: ni unwrap, ni expect, ni panic en producción.
    #[test]
    fn cl191_ejecutor_y_cliente_sin_unwrap_expect_ni_panic() {
        let cliente = include_str!("client.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap_or("");
        assert!(
            produccion().contains("fn record_query_resolution("),
            "corte de producción"
        );
        assert!(
            cliente.contains("fn cancel_order_payload("),
            "corte de producción"
        );
        for (archivo, codigo) in [("executor.rs", produccion()), ("client.rs", cliente)] {
            for prohibido in [
                ".unwrap()",
                ".expect(",
                "panic!(",
                "unreachable!(",
                "todo!(",
                "unimplemented!(",
            ] {
                assert_eq!(
                    codigo.matches(prohibido).count(),
                    0,
                    "{archivo}: {prohibido}"
                );
            }
        }
    }

    /// RED antes de CL-192: con el freno 429/418 armado, un símbolo sin spec en
    /// el registro entraba en la caché negativa por el rechazo local de la
    /// descarga, y la entrada (60 s) sobrevivía al freno: hasta caducar nadie
    /// volvía a descargar exchangeInfo, aunque el exchange ya lo serviría.
    #[tokio::test]
    async fn cl192_el_freno_no_deja_un_simbolo_en_la_cache_negativa() {
        for error in [
            "HTTP_418_IP_BANNED retry_after=300",
            "HTTP_429_RATE_LIMITED retry_after=30",
        ] {
            let ex = ex();
            ex.handle_rate_limit_error(error);
            let r = ex.get_symbol_filter("CL192SINSPECUSDT").now_or_never();
            assert!(matches!(r, Some(Err(_))), "{error}: {r:?}");
            assert_eq!(
                ex.negative_symbol_cache_len(),
                0,
                "{error}: el freno no prueba la ausencia"
            );
        }
    }

    /// RED antes de CL-195: CL-192 decidía con el freno armado al llegar al
    /// paso 5, no con lo que pasó en la descarga. Con un exchangeInfo completo
    /// guardado que no trae el símbolo la ausencia está probada aunque la
    /// descarga de esta llamada la parase el freno (el criterio de CL-186).
    /// El caso del freno armado por otra petición mientras la descarga caía
    /// por red lo cubren rv18_* (la decisión pura y su cableado).
    #[tokio::test]
    async fn cl195_un_mapa_guardado_prueba_la_ausencia_con_freno() {
        let ex = ex();
        ex.symbol_filters
            .store(Arc::new(std::collections::HashMap::from([(
                "CL195OTROUSDT".to_string(),
                SymbolFilter {
                    min_qty: 1.0,
                    step_size: 1.0,
                    tick_size: 0.01,
                    min_notional: 5.0,
                    ..Default::default()
                },
            )])));
        ex.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=300");
        let r = ex.get_symbol_filter("CL195SINSPECUSDT").now_or_never();
        assert!(matches!(r, Some(Err(_))), "{r:?}");
        assert_eq!(
            ex.negative_symbol_cache_len(),
            1,
            "el mapa guardado prueba la ausencia"
        );
    }

    /// RED antes de I-14 (cuarta revisión): sin spec en el registro y sin
    /// exchangeInfo guardado, la descarga que para el freno daba el texto
    /// genérico del paso 5, y el vigilante lo contaba como un fallo de
    /// lectura (espera doblada) y no como el freno que se libera solo. El
    /// error empieza ahora por el del freno, también tras un 429 respondido.
    #[tokio::test]
    async fn i14_el_filtro_frenado_conserva_el_texto_del_freno() {
        for error in [
            "HTTP_418_IP_BANNED retry_after=300",
            "HTTP_429_RATE_LIMITED retry_after=30",
        ] {
            let ex = ex();
            ex.handle_rate_limit_error(error);
            let r = ex.get_symbol_filter("I14SINSPECUSDT").now_or_never();
            assert!(
                matches!(&r, Some(Err(e)) if crate::freno_temporal::es_freno_temporal(e)
                    && e.contains("filtro de precisión desconocido para I14SINSPECUSDT")),
                "{error}: {r:?}"
            );
            let Some(Err(e)) = r else { return };
            let mut lecturas = crate::vigilante::Lecturas::new();
            lecturas.error("I14SINSPECUSDT", &e);
            let mut reintento = crate::vigilante::ReintentoLectura::new();
            assert_eq!(
                reintento.cerrar(1, 0, &lecturas),
                crate::vigilante::Cierre::Frenada {
                    seguidas: 1,
                    fallo: None
                },
                "{e}"
            );
        }
    }

    /// CL-195: los prefijos que `descarga_frenada` reconoce (el freno, la
    /// cuota y, desde CL-198, la espera de CL-197) y los errores que no
    /// (cuentan como en F1-105). Los textos de los productores reales los
    /// comprueban rv18_los_productores_del_freno_son_descargas_frenadas y, el
    /// de la espera, cl197_tras_una_descarga_fallida_no_sale_otra_durante_el_ttl.
    #[test]
    fn cl195_solo_el_freno_de_la_descarga_no_prueba_nada() {
        for e in [
            "RATE_BRAKE: freno temporal activo hasta 2 (ahora 1)",
            "RATE_LIMIT_COOLDOWN: activo hasta 2 (ahora 1)",
            "HTTP_429_RATE_LIMITED retry_after=30",
            "HTTP_418_IP_BANNED retry_after=300",
            "EXCHANGE_INFO_EN_ESPERA: la descarga anterior falló hace menos de 60 s",
        ] {
            assert!(OrderExecutor::descarga_frenada(e), "{e}");
        }
        for e in [
            "Network Error: operation timed out",
            "EXCHANGE_INFO_SIN_FILTROS: {}",
            "Binance API Error: status=503 body=",
        ] {
            assert!(
                !OrderExecutor::descarga_frenada(e),
                "{e}: cuenta como F1-105"
            );
        }
    }

    /// RV18-T (revisión de CL-195): los textos de los productores del freno
    /// son descargas frenadas: el rechazo local de `check_backoff` (cooldown
    /// tras un 429, freno tras tres 429 y tras un 418) y lo que
    /// `handle_rate_limit_error` devuelve del 429/418 que
    /// `classify_rate_limit_or_ban` saca de la respuesta. Un cambio de
    /// formato en uno de ellos la pone en rojo. El camino entero de la
    /// descarga, con un 429/418 de verdad, lo recorre rv19_*.
    #[test]
    fn rv18_los_productores_del_freno_son_descargas_frenadas() {
        use reqwest::header::{HeaderMap, HeaderValue};
        let mut cab = HeaderMap::new();
        cab.insert("Retry-After", HeaderValue::from_static("30"));
        let e429 = crate::client::classify_rate_limit_or_ban(429, &cab).unwrap_or_default();
        let e418 =
            crate::client::classify_rate_limit_or_ban(418, &HeaderMap::new()).unwrap_or_default();
        assert!(
            e429.starts_with("HTTP_429") && e418.starts_with("HTTP_418"),
            "{e429} / {e418}"
        );

        let ex = ex();
        let ahora = ex.get_synced_timestamp();
        let mut textos = Vec::new();
        for _ in 0..3 {
            textos.push(ex.handle_rate_limit_error(&e429));
            textos.push(ex.check_backoff(ahora).err().unwrap_or_default());
        }
        assert!(textos[1].starts_with("RATE_LIMIT_COOLDOWN"), "{textos:?}");
        assert!(
            textos[5].starts_with("RATE_BRAKE"),
            "el tercer 429 escala: {textos:?}"
        );
        let ex = self::ex();
        textos.push(ex.handle_rate_limit_error(&e418));
        textos.push(
            ex.check_backoff(ex.get_synced_timestamp())
                .err()
                .unwrap_or_default(),
        );
        for t in &textos {
            assert!(
                OrderExecutor::descarga_frenada(t),
                "«{t}» es una descarga frenada"
            );
        }
    }

    /// RV18-T (revisión de CL-195): la decisión del paso 5 entera. Sólo una
    /// descarga frenada sin un exchangeInfo guardado deja el símbolo fuera de
    /// la caché negativa. Un fallo por red, un exchangeInfo sin filtros o un
    /// 5xx cuentan como en F1-105, también cuando otra petición armó el freno
    /// entretanto: la decisión sólo mira lo que devolvió esta descarga.
    #[test]
    fn rv18_la_decision_del_paso_5() {
        for (e, frenada) in [
            ("RATE_BRAKE: freno temporal activo hasta 2 (ahora 1)", true),
            ("RATE_LIMIT_COOLDOWN: activo hasta 2 (ahora 1)", true),
            ("HTTP_429_RATE_LIMITED retry_after=30", true),
            ("HTTP_418_IP_BANNED retry_after=300", true),
            (
                "EXCHANGE_INFO_EN_ESPERA: la descarga anterior falló hace menos de 60 s",
                true,
            ),
            ("Network Error: operation timed out", false),
            ("EXCHANGE_INFO_SIN_FILTROS: {}", false),
            ("Binance API Error: status=503 body=", false),
        ] {
            assert_eq!(OrderExecutor::descarga_frenada(e), frenada, "{e}");
            assert!(
                OrderExecutor::guarda_ausencia(frenada, true),
                "{e}: un mapa guardado prueba la ausencia"
            );
            assert_eq!(
                OrderExecutor::guarda_ausencia(frenada, false),
                !frenada,
                "{e}: sin mapa"
            );
        }
    }

    /// RV18-T (revisión de CL-195): get_symbol_filter decide el paso 5 por la
    /// descarga de esa llamada (`descarga_frenada` sobre su resultado) y por
    /// el mapa guardado (`guarda_ausencia`), nunca por el estado del freno al
    /// llegar al paso 5 (CL-192 llamaba a `check_backoff`).
    #[test]
    fn rv18_get_symbol_filter_decide_por_su_descarga() {
        let c = cuerpo("get_symbol_filter");
        let descarga = "let descarga = self.fetch_all_symbol_filters().await;";
        let frenada = "let frenada = matches!(&descarga, Err(e) if Self::descarga_frenada(e));";
        let decision =
            "if Self::guarda_ausencia(frenada, !self.symbol_filters.load().is_empty()) {";
        for linea in [descarga, frenada, decision] {
            assert_eq!(c.matches(linea).count(), 1, "falta o se repite: {linea}");
        }
        let [a, b, d] = [descarga, frenada, decision].map(|l| c.find(l).unwrap_or(usize::MAX));
        assert!(
            a < b && b < d,
            "descarga, luego su clasificación, luego la decisión"
        );
        assert_eq!(
            c.matches("fetch_all_symbol_filters(").count(),
            1,
            "una sola descarga"
        );
        assert!(
            !c.contains("check_backoff("),
            "el paso 5 no mira el freno de ahora"
        );
        assert_eq!(c.matches("frenada =").count(), 1, "frenada no se reasigna");
        assert_eq!(c.matches("neg_cache.insert(").count(), 2, "pasos 4 y 5");
    }

    /// Un servidor HTTP en loopback que da una respuesta por conexión, en
    /// orden, como tests/exchange_response_contract.rs: sin exchange, claves
    /// ni cuenta. Cuenta las conexiones aceptadas; tras la última respuesta el
    /// puerto se cierra.
    pub(crate) async fn respuestas(
        wires: Vec<String>,
    ) -> Option<(
        String,
        Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    )> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await.ok()?;
        let url = format!("http://{}/fapi/v1/exchangeInfo", oyente.local_addr().ok()?);
        let aceptadas = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cuenta = Arc::clone(&aceptadas);
        let servidor = tokio::spawn(async move {
            for wire in wires {
                let Ok((mut s, _)) = oyente.accept().await else {
                    return;
                };
                cuenta.fetch_add(1, Ordering::SeqCst);
                let mut peticion = [0u8; 4096];
                let _ = s.read(&mut peticion).await;
                let _ = s.write_all(wire.as_bytes()).await;
                let _ = s.shutdown().await;
            }
        });
        Some((url, aceptadas, servidor))
    }

    pub(crate) fn respuesta(estado: &str, cabecera: &str, cuerpo: &str) -> String {
        format!(
            "HTTP/1.1 {estado}\r\n{cabecera}Content-Length: {}\r\nConnection: close\r\n\r\n{cuerpo}",
            cuerpo.len()
        )
    }

    /// `descargar_filtros` contra esas respuestas: su error, el rechazo de
    /// `check_backoff` al volver y las conexiones que llegaron al servidor.
    /// Nunca se cuelga: cada envío tiene su plazo de 10 s, la llamada entera
    /// 30 s, y el servidor se aborta al volver aunque espere otra conexión
    /// (con un proxy del sistema que no deje pasar el loopback, la prueba
    /// queda en rojo con 0 conexiones).
    async fn descarga_contra(wires: Vec<String>) -> (String, Option<String>, usize) {
        let servido = respuestas(wires).await;
        assert!(servido.is_some(), "servidor local");
        let Some((url, aceptadas, servidor)) = servido else {
            return (String::new(), None, 0);
        };
        let ex = ex();
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            ex.descargar_filtros(&url),
        )
        .await;
        servidor.abort();
        let e = match r {
            Ok(Err(e)) => e,
            Ok(Ok(_)) => "Ok".to_string(),
            Err(_) => "PLAZO".to_string(),
        };
        let frenado = ex.check_backoff(ex.get_synced_timestamp()).err();
        (e, frenado, aceptadas.load(Ordering::SeqCst))
    }

    /// RV19-T (cuarta revisión): el 429/418 de la PROPIA descarga recorre el
    /// transporte, el brazo de error de `descargar_filtros` y
    /// `handle_rate_limit_error`, y vuelve como descarga frenada (lo que
    /// clasifica el paso 3 de `get_symbol_filter`), arma el freno y no se
    /// reintenta: la segunda respuesta, un 200, no llega a pedirse. Antes
    /// ninguna prueba recorría ese brazo: añadirle contexto al error
    /// («exchangeInfo: …») dejaba el freno armado pero el símbolo en la caché
    /// negativa 60 s. Un 503 en los dos envíos vuelve con su propio texto,
    /// que no es descarga frenada, y no arma nada (cuenta como en F1-105).
    #[tokio::test]
    async fn rv19_el_429_y_el_418_de_la_descarga_llegan_como_descarga_frenada() {
        let ok = respuesta("200 OK", "", "{}");
        for (primera, freno) in [
            (
                respuesta("429 Too Many Requests", "Retry-After: 30\r\n", ""),
                "RATE_LIMIT_COOLDOWN",
            ),
            (respuesta("418 I'm a teapot", "", ""), "RATE_BRAKE"),
        ] {
            let (e, frenado, conexiones) = descarga_contra(vec![primera, ok.clone()]).await;
            assert!(OrderExecutor::descarga_frenada(&e), "«{e}»");
            assert!(
                frenado.as_deref().is_some_and(|f| f.starts_with(freno)),
                "«{e}»: la propia respuesta arma el freno: {frenado:?}"
            );
            assert_eq!(conexiones, 1, "«{e}»: sin reintento");
        }
        let cinco = respuesta("503 Service Unavailable", "", "");
        let (e, frenado, conexiones) = descarga_contra(vec![cinco.clone(), cinco]).await;
        assert!(e.starts_with("Binance API Error: status=503"), "«{e}»");
        assert!(!OrderExecutor::descarga_frenada(&e), "«{e}»");
        assert_eq!(frenado, None, "un 503 no arma el freno");
        assert_eq!(conexiones, 2, "un 503 se reintenta una vez");
    }

    /// RV20-T (quinta revisión): un 429/418 que llega en el REINTENTO es el
    /// error de la descarga, arma el freno y es descarga frenada. Antes
    /// ninguna prueba servía un segundo envío: quedarse con el primer error
    /// si el reintento también fallaba (`res = segundo.or(res)`) perdía el
    /// 429/418, no armaba el freno y, sin mapa guardado, dejaba el símbolo
    /// 60 s en la caché negativa.
    #[tokio::test]
    async fn rv20_el_429_y_el_418_del_reintento_arman_el_freno() {
        for (segunda, freno) in [
            (
                respuesta("429 Too Many Requests", "Retry-After: 30\r\n", ""),
                "RATE_LIMIT_COOLDOWN",
            ),
            (respuesta("418 I'm a teapot", "", ""), "RATE_BRAKE"),
        ] {
            let primera = respuesta("503 Service Unavailable", "", "");
            let (e, frenado, conexiones) = descarga_contra(vec![primera, segunda]).await;
            assert_eq!(conexiones, 2, "«{e}»: descarga y reintento");
            assert!(OrderExecutor::descarga_frenada(&e), "«{e}»");
            assert!(
                frenado.as_deref().is_some_and(|f| f.starts_with(freno)),
                "«{e}»: el reintento arma el freno: {frenado:?}"
            );
        }
    }

    /// RV19-T: `fetch_all_symbol_filters` sólo elige el entorno y devuelve la
    /// descarga tal cual; el brazo de error de la descarga no envuelve el
    /// texto que clasifica `descarga_frenada`.
    #[test]
    fn rv19_la_descarga_devuelve_su_error_tal_cual() {
        let f = cuerpo("fetch_all_symbol_filters");
        assert_eq!(
            f.matches("self.descargar_filtros(buf.as_str()).await\n    }")
                .count(),
            1,
            "{f}"
        );
        let d = cuerpo("descargar_filtros");
        assert_eq!(d.matches("Err(e) => Err(e),").count(), 1, "{d}");
        assert_eq!(
            d.matches("self.check_backoff(self.get_synced_timestamp())?;")
                .count(),
            1
        );
        // N23 (CL-196): cada respuesta pasa por `registrar_error`, que
        // devuelve su texto tal cual; N33 (CL-197): el único texto propio es
        // el de la espera, que vuelve sin red como el freno (CL-198).
        assert_eq!(d.matches("map_err(").count(), 2, "{d}");
        assert_eq!(
            d.matches(".map_err(|e| self.registrar_error(&e))").count(),
            2,
            "{d}"
        );
        assert_eq!(d.matches("format!(").count(), 1, "{d}");
        assert_eq!(d.matches("\"EXCHANGE_INFO_EN_ESPERA: ").count(), 1, "{d}");
        assert!(OrderExecutor::descarga_frenada(
            "EXCHANGE_INFO_EN_ESPERA: x"
        ));
        for envoltura in ["map_err(", "format!("] {
            assert!(!f.contains(envoltura), "{envoltura}");
        }
    }
}

#[cfg(test)]
mod tests_n23 {
    use super::tests_n20::{cuerpo, respuesta, respuestas};
    use super::*;

    const CODIGO: &str = include_str!("executor.rs");
    const CUERPO_400: &str = r#"{"code":-1102,"msg":"Mandatory parameter was not sent"}"#;
    /// El tramo de positionRisk: con 2 300 de peso su reintento cabe (CL-200,
    /// 2 300 + 5 ≤ 2 400), así que las pruebas de CL-196 siguen fijando la
    /// regla del máximo de la ventana con dos respuestas.
    const PR: Tramo = Tramo::Critica(crate::binance_api::COSTE_POSITION_RISK);

    fn ex() -> OrderExecutor {
        OrderExecutor::new("k".into(), "s".into(), true)
    }

    fn peso(ex: &OrderExecutor) -> usize {
        let ahora = ex.get_synced_timestamp();
        ex.uso_exchange_bloqueado()
            .peso_1m
            .vigente(ahora, crate::binance_api::VENTANA_PESO_MS)
    }

    fn racha(ex: &OrderExecutor) -> usize {
        ex.client().freno().consecutive_429.load(Ordering::SeqCst)
    }

    fn con_peso(estado: &str, peso: usize, extra: &str) -> String {
        respuesta(
            estado,
            &format!("X-MBX-USED-WEIGHT-1M: {peso}\r\n{extra}"),
            CUERPO_400,
        )
    }

    /// `get_payload_account` contra esas respuestas, con el cupo de `tramo`
    /// vivo como en sus llamadores: su error y las conexiones que llegaron.
    /// Nunca se cuelga (cada envío, 5 s; el total, 30 s) y el servidor se
    /// aborta al volver.
    async fn cuenta_contra(
        ex: &OrderExecutor,
        tramo: Tramo,
        wires: Vec<String>,
    ) -> (String, usize) {
        let servido = respuestas(wires).await;
        assert!(servido.is_some(), "servidor local");
        let Some((url, aceptadas, servidor)) = servido else {
            return (String::new(), 0);
        };
        let cupo = ex.check_exit_rate_limits(ex.get_synced_timestamp(), tramo);
        assert!(cupo.is_ok(), "{cupo:?}");
        let Ok(cupo) = cupo else {
            return (String::new(), 0);
        };
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            ex.get_payload_account(&url, &cupo),
        )
        .await;
        servidor.abort();
        let e = match r {
            Ok(Err(e)) => e,
            otro => format!("no es un error: {otro:?}"),
        };
        (e, aceptadas.load(Ordering::SeqCst))
    }

    /// RED antes de CL-196: el error de un envío firmado era un `String` y
    /// la cabecera de uso de su respuesta se perdía. Con dos 400 que dicen
    /// 2 300 de peso (≥ 0,8·2 400) la franja de lecturas seguía abierta. El
    /// reintento llega después con 50: manda el máximo de la ventana
    /// (CL-180), así que también cuenta la cabecera de la PRIMERA respuesta.
    /// Un rechazo no es un 429: la racha no se mueve.
    #[tokio::test]
    async fn cl196_la_cabecera_de_un_rechazo_entra_en_la_cuota() {
        let ex = ex();
        let (e, conexiones) = cuenta_contra(
            &ex,
            PR,
            vec![
                con_peso("400 Bad Request", 2_300, ""),
                con_peso("400 Bad Request", 50, ""),
            ],
        )
        .await;
        assert_eq!(conexiones, 2, "«{e}»: envío y reintento");
        assert!(e.starts_with("Binance API Error: status=400"), "«{e}»");
        assert_eq!(peso(&ex), 2_300, "la cabecera del primer 400 cuenta");
        let ahora = ex.get_synced_timestamp();
        assert!(
            matches!(ex.check_exit_rate_limits(ahora, Tramo::Lectura), Err(ref e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT")),
            "la franja del 80 % lo ve"
        );
        assert_eq!(racha(&ex), 0, "un 400 no cuenta como 429");
    }

    /// RED antes de CL-196: lo mismo en la descarga de exchangeInfo, con un
    /// 503 que trae la cabecera y un reintento que no la trae.
    #[tokio::test]
    async fn cl196_la_cabecera_del_error_de_exchange_info_cuenta() {
        let servido = respuestas(vec![
            con_peso("503 Service Unavailable", 2_300, ""),
            respuesta("503 Service Unavailable", "", ""),
        ])
        .await;
        assert!(servido.is_some(), "servidor local");
        let Some((url, aceptadas, servidor)) = servido else {
            return;
        };
        let ex = ex();
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            ex.descargar_filtros(&url),
        )
        .await;
        servidor.abort();
        assert!(
            matches!(r, Ok(Err(ref e)) if e.starts_with("Binance API Error: status=503")),
            "{r:?}"
        );
        assert_eq!(aceptadas.load(Ordering::SeqCst), 2);
        assert_eq!(peso(&ex), 2_300);
    }

    /// Un 429 arma el freno una sola vez y su cabecera, aunque la traiga,
    /// nunca entra en la cuota: manda su Retry-After. Sin reintento.
    #[tokio::test]
    async fn cl196_un_429_cuenta_una_vez_y_sin_su_cabecera() {
        let ex = ex();
        let (e, conexiones) = cuenta_contra(
            &ex,
            Tramo::Lectura,
            vec![con_peso(
                "429 Too Many Requests",
                2_500,
                "Retry-After: 30\r\n",
            )],
        )
        .await;
        assert_eq!(conexiones, 1, "«{e}»");
        assert!(
            e.starts_with("HTTP_429_RATE_LIMITED retry_after=30"),
            "«{e}»"
        );
        assert_eq!(racha(&ex), 1, "un solo registro del 429");
        assert_eq!(peso(&ex), 0, "la cabecera de un 429 no se registra");
        let ahora = ex.get_synced_timestamp();
        assert!(
            matches!(ex.check_backoff(ahora), Err(ref e) if e.starts_with("RATE_LIMIT_COOLDOWN"))
        );
    }

    /// RED antes de CL-196 (la cabecera del 400): un rechazo y un 429 en el
    /// reintento pasan una vez cada uno por su registro.
    #[tokio::test]
    async fn cl196_rechazo_y_429_del_reintento_cuentan_una_vez_cada_uno() {
        let ex = ex();
        let (e, conexiones) = cuenta_contra(
            &ex,
            PR,
            vec![
                con_peso("400 Bad Request", 2_300, ""),
                con_peso("429 Too Many Requests", 2_500, "Retry-After: 30\r\n"),
            ],
        )
        .await;
        assert_eq!(conexiones, 2, "«{e}»");
        assert!(e.starts_with("HTTP_429_RATE_LIMITED"), "«{e}»");
        assert_eq!(racha(&ex), 1);
        assert_eq!(peso(&ex), 2_300);
    }

    /// RED antes de CL-196: en la producción del ejecutor cada envío firmado
    /// pasa por `registrar_error`, el único que llama a
    /// `handle_rate_limit_error`. Antes había 26 llamadas sueltas, cinco de
    /// ellas fuera del brazo que tenía vivo el cupo.
    #[test]
    fn cl196_cada_envio_firmado_pasa_por_registrar_error() {
        let produccion = CODIGO.split("#[cfg(test)]").next().unwrap_or("");
        assert_eq!(
            produccion.matches("handle_rate_limit_error(").count(),
            2,
            "definición y registrar_error"
        );
        let envios: usize = [
            ".execute_order_payload(",
            ".execute_order_payload_typed(",
            ".execute_order_payload_body(",
            ".cancel_order_payload(",
            ".get_payload_with_timeout(",
            ".get_payload(",
            ".post_payload(",
        ]
        .iter()
        .map(|t| produccion.matches(t).count())
        .sum();
        assert!(envios >= 27, "{envios}");
        // N24 (CL-201): una crítica registra por su cupo, que llama a
        // `registrar_error` una vez.
        let registros = [
            "self.registrar_error(",
            "cupo.registrar_fallo(",
            "cupo.registrar_fallo_de(",
        ]
        .iter()
        .map(|t| produccion.matches(t).count())
        .sum::<usize>();
        assert_eq!(registros, envios, "un registro por envío");
        let f = produccion.find("fn registrar_fallo_de(").unwrap_or(0);
        let fin = produccion[f..]
            .find("\n    }\n")
            .map(|k| f + k)
            .unwrap_or(f);
        assert_eq!(
            produccion[f..fin]
                .matches("self.ex.registrar_error(e)")
                .count(),
            1,
            "{}",
            &produccion[f..fin]
        );
        let r = produccion.find("fn registrar_error(").unwrap_or(0);
        let fin = produccion[r..]
            .find("\n    }\n")
            .map(|k| r + k)
            .unwrap_or(r);
        let cuerpo = &produccion[r..fin];
        assert!(
            cuerpo.contains("self.observar_limites(e.limites(),"),
            "{cuerpo}"
        );
        assert!(
            !cuerpo.contains("update_limits("),
            "un rechazo no reinicia la racha"
        );
    }

    /// RV21-T (revisión de CL-196): un rechazo no reinicia la racha de 429.
    /// La prueba de arriba parte de racha 0, donde un reinicio no se ve, y la
    /// guarda de texto no ve un `freno().exito()` añadido en
    /// `registrar_error`. Aquí la racha es 1 con el cooldown ya caducado
    /// (Retry-After 0), donde un 2xx sí la reinicia (el control del final).
    #[tokio::test]
    async fn rv21_un_rechazo_no_reinicia_la_racha() {
        let ex = ex();
        let (e, _) = cuenta_contra(
            &ex,
            Tramo::Lectura,
            vec![respuesta("429 Too Many Requests", "Retry-After: 0\r\n", "")],
        )
        .await;
        assert!(
            e.starts_with("HTTP_429_RATE_LIMITED retry_after=0"),
            "«{e}»"
        );
        assert_eq!(racha(&ex), 1);
        let (e, conexiones) = cuenta_contra(
            &ex,
            Tramo::Lectura,
            vec![
                con_peso("400 Bad Request", 50, ""),
                con_peso("400 Bad Request", 50, ""),
            ],
        )
        .await;
        assert_eq!(
            conexiones, 2,
            "«{e}»: el cooldown caducó y salen envío y reintento"
        );
        assert!(e.starts_with("Binance API Error: status=400"), "«{e}»");
        assert_eq!(racha(&ex), 1, "un rechazo no reinicia la racha");
        ex.update_limits(&crate::client::BinanceRateLimits::default());
        assert_eq!(
            racha(&ex),
            0,
            "control: con el cooldown caducado un 2xx la reinicia"
        );
    }

    /// RED antes de CL-200 (N24-b): el reintento de `get_payload_account`
    /// sólo miraba el freno (CL-178), no la cuota de su tramo. Con la cabecera
    /// de la primera respuesta ya registrada (CL-196) en 2 398 de peso, el
    /// reintento de un positionRisk (peso 5) no cabe, 2 398 + 5 > 2 400, y
    /// salía igual: el exchange lo rechaza y cuenta otro error de la IP. Con
    /// 2 300 cabe y sale (control). Vuelve el error de la primera.
    #[tokio::test]
    async fn cl200_el_reintento_critico_se_readmite_con_la_cabecera_de_la_primera() {
        for (usado, esperadas) in [(2_398, 1), (2_300, 2)] {
            let ex = ex();
            let (e, conexiones) = cuenta_contra(
                &ex,
                PR,
                vec![
                    con_peso("503 Service Unavailable", usado, ""),
                    con_peso("503 Service Unavailable", 50, ""),
                ],
            )
            .await;
            assert_eq!(conexiones, esperadas, "{usado}: «{e}»");
            assert!(
                e.starts_with("Binance API Error: status=503"),
                "{usado}: «{e}»"
            );
            assert_eq!(peso(&ex), usado, "la primera cabecera cuenta");
        }
    }

    /// RED antes de CL-200 (N24-b): lo mismo en el tramo de lectura (ocho
    /// de las diez llamadas): con 2 000 > 0,8·2 400 su reintento no sale,
    /// como no saldría una lectura nueva; con 1 900 sí.
    #[tokio::test]
    async fn cl200_el_reintento_de_una_lectura_respeta_el_80() {
        for (usado, esperadas) in [(2_000, 1), (1_900, 2)] {
            let ex = ex();
            let (e, conexiones) = cuenta_contra(
                &ex,
                Tramo::Lectura,
                vec![
                    con_peso("503 Service Unavailable", usado, ""),
                    con_peso("503 Service Unavailable", 50, ""),
                ],
            )
            .await;
            assert_eq!(conexiones, esperadas, "{usado}: «{e}»");
            assert!(
                e.starts_with("Binance API Error: status=503"),
                "{usado}: «{e}»"
            );
        }
    }

    fn en_vuelo(ex: &OrderExecutor) -> [usize; 3] {
        ex.uso_exchange_bloqueado().en_vuelo
    }

    /// RED antes de CL-201 (N24-a): una crítica que salió y no tuvo
    /// respuesta soltaba su coste del libro de las que están en vuelo (Drop
    /// del cupo) sin entrar en el uso, aunque el exchange pudo contarla y
    /// ninguna cabecera lo diría. Con 2 390 de peso, un positionRisk y su
    /// reintento perdidos (dos conexiones cerradas sin responder) dejan
    /// 2 400 usados y una cancelación (peso 1) ya no cabe; antes cabía. Un
    /// cierre a mercado (peso 0) sigue saliendo: lo perdido, como lo que está
    /// en vuelo, no frena un contador en el que la petición no gasta (CL-181).
    #[tokio::test]
    async fn cl201_el_coste_sin_respuesta_entra_en_el_uso() {
        use super::tests_lg3::limites;
        use crate::binance_api::{COSTE_CANCELACION, COSTE_ORDEN};
        let ex = ex();
        ex.observar_limites(&limites(Some(2_390), None, None), ex.get_synced_timestamp());
        let (e, conexiones) = cuenta_contra(&ex, PR, vec![String::new(), String::new()]).await;
        assert_eq!(
            conexiones, 2,
            "«{e}»: envío y reintento (2 390 + 5 perdidos + 5 ≤ 2 400)"
        );
        assert!(e.contains("Network Error"), "«{e}»");
        assert_eq!(en_vuelo(&ex), [0, 0, 0], "el cupo soltó su plaza");
        let ahora = ex.get_synced_timestamp();
        let r = ex
            .check_exit_rate_limits(ahora, Tramo::Critica(COSTE_CANCELACION))
            .map(|_cupo| ());
        assert!(
            matches!(r, Err(ref e) if e.starts_with("RATE_LIMIT_EXHAUSTED_WEIGHT: 2400 usado")),
            "{r:?}"
        );
        let r = ex
            .check_exit_rate_limits(ahora, Tramo::Critica(COSTE_ORDEN))
            .map(|_cupo| ());
        assert_eq!(r, Ok(()), "un cierre de peso 0 no lo frena lo perdido");
    }

    /// RED antes de CL-219 (N41-a): lo mismo con dos 504 de una pasarela,
    /// sin cabecera de uso: el exchange pudo contar el positionRisk y su
    /// reintento y ninguna cabecera lo dice. Antes eran «respuestas» y la
    /// cancelación cabía. Con la cabecera (control) manda la cabecera.
    #[tokio::test]
    async fn cl219_un_5xx_sin_cabecera_entra_en_el_uso() {
        use super::tests_lg3::limites;
        use crate::binance_api::COSTE_CANCELACION;
        let sin_cabecera = ex();
        sin_cabecera.observar_limites(
            &limites(Some(2_390), None, None),
            sin_cabecera.get_synced_timestamp(),
        );
        let pasarela = respuesta("504 Gateway Timeout", "", "");
        let (e, conexiones) =
            cuenta_contra(&sin_cabecera, PR, vec![pasarela.clone(), pasarela]).await;
        assert_eq!(conexiones, 2, "«{e}»");
        assert!(e.starts_with("Binance API Error: status=504"), "«{e}»");
        let ahora = sin_cabecera.get_synced_timestamp();
        let r = sin_cabecera
            .check_exit_rate_limits(ahora, Tramo::Critica(COSTE_CANCELACION))
            .map(|_cupo| ());
        assert!(
            matches!(r, Err(ref e) if e.starts_with("RATE_LIMIT_EXHAUSTED_WEIGHT: 2400 usado")),
            "{r:?}"
        );

        let con_cabecera = ex();
        let medida = con_peso("503 Service Unavailable", 2_390, "");
        let (e, conexiones) = cuenta_contra(&con_cabecera, PR, vec![medida.clone(), medida]).await;
        assert_eq!(conexiones, 2, "«{e}»");
        assert_eq!(
            con_cabecera
                .uso_exchange_bloqueado()
                .sin_respuesta
                .muestras
                .len(),
            0,
            "con cabecera no hay perdido"
        );
        let r = con_cabecera
            .check_exit_rate_limits(
                con_cabecera.get_synced_timestamp(),
                Tramo::Critica(COSTE_CANCELACION),
            )
            .map(|_cupo| ());
        assert_eq!(r, Ok(()), "2 390 medidos + 1 ≤ 2 400");
    }

    /// RED antes de CL-201 (N24-a): con 2 395 de peso el positionRisk cabe
    /// justo (2 400); perdido, su reintento ya no (2 395 + 5 + 5 > 2 400) y
    /// no sale. Antes salía: el primero no contaba.
    #[tokio::test]
    async fn cl201_sin_respuesta_y_sin_hueco_no_hay_reintento() {
        use super::tests_lg3::limites;
        let ex = ex();
        ex.observar_limites(&limites(Some(2_395), None, None), ex.get_synced_timestamp());
        let (e, conexiones) = cuenta_contra(&ex, PR, vec![String::new(), String::new()]).await;
        assert_eq!(conexiones, 1, "«{e}»");
        assert!(e.contains("Network Error"), "«{e}»");
    }

    /// CL-201: una crítica contra un puerto que rechaza la conexión no llegó
    /// al exchange y no deja nada perdido: con 2 395 de peso la cancelación
    /// sigue cabiendo (con un solo positionRisk anotado ya no cabría).
    #[tokio::test]
    async fn cl201_sin_conexion_no_hay_coste_perdido() {
        use super::tests_lg3::limites;
        let enchufe = tokio::net::TcpSocket::new_v4().ok();
        let direccion = enchufe.as_ref().and_then(|e| {
            e.bind(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
                .ok()?;
            e.local_addr().ok()
        });
        assert!(direccion.is_some(), "puerto ligado sin escuchar");
        let Some(direccion) = direccion else { return };
        let ex = ex();
        ex.observar_limites(&limites(Some(2_395), None, None), ex.get_synced_timestamp());
        let cupo = ex.check_exit_rate_limits(ex.get_synced_timestamp(), PR);
        assert!(cupo.is_ok());
        let Ok(cupo) = cupo else { return };
        let url = format!("http://{direccion}/fapi/v2/positionRisk");
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            ex.get_payload_account(&url, &cupo),
        )
        .await;
        drop(cupo);
        assert!(
            matches!(r, Ok(Err(ref e)) if e.contains("Network Error")),
            "{r:?}"
        );
        assert_eq!(ex.uso_exchange_bloqueado().sin_respuesta.muestras.len(), 0);
        let r = ex
            .check_exit_rate_limits(
                ex.get_synced_timestamp(),
                Tramo::Critica(crate::binance_api::COSTE_CANCELACION),
            )
            .map(|_cupo| ());
        assert_eq!(r, Ok(()));
        drop(enchufe);
    }

    /// CL-201: el cupo anota lo perdido sólo con un error que salió sin
    /// respuesta, por el coste de su envío dentro del cupo (una pierna del
    /// par OCO), y lo perdido sobrevive al Drop del cupo. Un 429, un fallo al
    /// conectar o una lectura (coste nulo) no anotan nada.
    #[test]
    fn cl201_el_cupo_anota_lo_que_salio_sin_respuesta() {
        use crate::binance_api::COSTE_PIERNA_ALGO;
        use crate::client::ErrorRest;
        let ex = ex();
        let t = ex.get_synced_timestamp();
        let perdido = |ex: &OrderExecutor| {
            ex.uso_exchange_bloqueado()
                .sin_respuesta
                .vigente(ex.get_synced_timestamp())
        };
        let red = |salio| ErrorRest::de_red("AMBIGUOUS: Network Error: x".to_string(), salio);

        let lectura = ex.check_exit_rate_limits(t, Tramo::Lectura);
        assert!(lectura.is_ok());
        let Ok(lectura) = lectura else { return };
        let texto = lectura.registrar_fallo(&red(true));
        assert_eq!(texto, "AMBIGUOUS: Network Error: x", "el texto no cambia");
        drop(lectura);
        assert_eq!(perdido(&ex), [0, 0, 0], "una lectura no tiene coste");

        let par = ex.check_exit_rate_limits(t, Tramo::Critica(COSTE_PIERNA_ALGO.por(2)));
        assert!(par.is_ok());
        let Ok(par) = par else { return };
        let _ = par.registrar_fallo_de(&red(false), COSTE_PIERNA_ALGO);
        assert_eq!(perdido(&ex), [0, 0, 0], "no llegó a conectar");
        let _ = par.registrar_fallo_de(
            &ErrorRest::sin_cabecera("HTTP_429_RATE_LIMITED retry_after=0"),
            COSTE_PIERNA_ALGO,
        );
        assert_eq!(perdido(&ex), [0, 0, 0], "un 429 lo gobierna su Retry-After");
        let _ = par.registrar_fallo_de(&red(true), COSTE_PIERNA_ALGO);
        assert_eq!(perdido(&ex), [0, 1, 1], "una pierna perdida");
        assert_eq!(en_vuelo(&ex), [0, 2, 2]);
        drop(par);
        assert_eq!(en_vuelo(&ex), [0, 0, 0]);
        assert_eq!(perdido(&ex), [0, 1, 1], "lo perdido sobrevive al cupo");

        // RV23-T: con la hora de ahora; el 429 de arriba armó un cooldown
        // hasta su propio milisegundo, que `t` puede no alcanzar.
        let pr = ex.check_exit_rate_limits(ex.get_synced_timestamp(), PR);
        assert!(pr.is_ok(), "{pr:?}");
        let Ok(pr) = pr else { return };
        let _ = pr.registrar_fallo_de(
            &red(true),
            crate::binance_api::CosteBinance {
                peso: 9,
                ordenes: 9,
            },
        );
        drop(pr);
        assert_eq!(
            perdido(&ex),
            [5, 1, 1],
            "acotado al coste del cupo (peso 5, órdenes 0)"
        );
    }

    /// CL-201: lo perdido, como lo que está en vuelo, no frena un contador
    /// en el que la petición no gasta (CL-181): con 2 398 de peso en la
    /// cabecera y 10 perdidos (2 408 > 2 400) un cierre a mercado (peso 0)
    /// sale, porque la cabecera puede contar ya lo perdido y sólo un uso de
    /// cabecera por encima del límite lo para; una cancelación (peso 1) no.
    #[test]
    fn cl201_un_contador_sin_coste_no_frena_por_lo_perdido() {
        use super::tests_lg3::limites;
        use crate::binance_api::{COSTE_CANCELACION, COSTE_ORDEN};
        use crate::client::ErrorRest;
        let ex = ex();
        let t = ex.get_synced_timestamp();
        let perdida = ErrorRest::de_red("Network Error: x".to_string(), true);
        for _ in 0..2 {
            let cupo = ex.check_exit_rate_limits(t, PR);
            assert!(cupo.is_ok(), "{cupo:?}");
            if let Ok(cupo) = cupo {
                let _ = cupo.registrar_fallo(&perdida);
            }
        }
        ex.observar_limites(&limites(Some(2_398), None, None), t);
        let cierre = ex
            .check_exit_rate_limits(t, Tramo::Critica(COSTE_ORDEN))
            .map(|_cupo| ());
        assert_eq!(cierre, Ok(()), "peso 0: 2 398 ≤ 2 400");
        let r = ex
            .check_exit_rate_limits(t, Tramo::Critica(COSTE_CANCELACION))
            .map(|_cupo| ());
        assert_eq!(
            r,
            Err("RATE_LIMIT_EXHAUSTED_WEIGHT: 2408 usado + 0 en vuelo + 1 > 2400 (10 sin respuesta)".to_string())
        );
    }

    /// CL-201: la caducidad de lo perdido por contador (10 s las órdenes de
    /// 10 s, 60 s el peso y las de 1 min), un reloj que retrocede (el sello
    /// futuro se acota a ahora: vive a lo sumo una ventana), el coste nulo y
    /// el tope de la cola.
    #[test]
    fn cl201_lo_perdido_caduca_con_su_ventana() {
        use crate::binance_api::CosteBinance;
        const T: u64 = 1_700_000_000_000;
        // Un coste en los tres contadores (CL-218: ya no es el de la pierna
        // algo, que no pesa).
        let tres = CosteBinance {
            peso: 1,
            ordenes: 1,
        };
        let mut l = SinRespuesta::default();
        l.anotar(CosteBinance::NULO, T);
        assert_eq!(l.muestras.len(), 0, "el coste nulo no se anota");
        l.anotar(tres, T);
        assert_eq!(l.vigente(T), [1, 1, 1]);
        assert_eq!(l.vigente(T + 9_999), [1, 1, 1]);
        assert_eq!(l.vigente(T + 10_000), [1, 0, 1]);
        assert_eq!(l.vigente(T + 59_999), [1, 0, 1]);
        assert_eq!(l.vigente(T + 60_000), [0, 0, 0]);
        assert_eq!(l.muestras.len(), 0, "la caducada sale");

        let mut l = SinRespuesta::default();
        l.anotar(tres, T + 3_600_000);
        assert_eq!(l.vigente(T), [1, 1, 1], "el reloj retrocedió una hora");
        assert_eq!(
            l.vigente(T + 60_000),
            [0, 0, 0],
            "vive una ventana desde ahora, no una hora más"
        );

        let mut l = SinRespuesta::default();
        let peso = CosteBinance {
            peso: 1,
            ordenes: 0,
        };
        for _ in 0..SinRespuesta::MAX_MUESTRAS {
            l.anotar(peso, T);
        }
        l.anotar(peso, T + 1);
        assert_eq!(l.muestras.len(), SinRespuesta::MAX_MUESTRAS, "no crece");
        assert_eq!(
            l.vigente(T + 1)[0],
            SinRespuesta::MAX_MUESTRAS + 1,
            "suma en la última"
        );
        assert_eq!(
            l.vigente(T + 60_000)[0],
            2,
            "la última tomó el sello nuevo con las dos"
        );
    }

    /// CL-201: ninguna función que pida un cupo crítico, o que reciba uno,
    /// registra su error sin él: lo perdido sólo lo anota el cupo.
    #[test]
    fn cl201_las_criticas_registran_por_su_cupo() {
        let produccion = CODIGO.split("#[cfg(test)]").next().unwrap_or("");
        let mut inicios: Vec<usize> = [
            "\n    fn ",
            "\n    async fn ",
            "\n    pub fn ",
            "\n    pub async fn ",
            "\n    pub(crate) fn ",
            "\n    pub(crate) async fn ",
        ]
        .iter()
        .flat_map(|m| produccion.match_indices(m).map(|(i, _)| i))
        .collect();
        inicios.sort_unstable();
        inicios.push(produccion.len());
        let mut criticas = 0;
        for w in inicios.windows(2) {
            let f = &produccion[w[0]..w[1]];
            if f.contains("Tramo::Critica(") || f.contains("cupo: &Cupo<") {
                criticas += 1;
                let nombre = f.lines().nth(1).unwrap_or("");
                assert!(!f.contains("self.registrar_error("), "{nombre}");
            }
        }
        assert!(criticas >= 15, "{criticas}");
    }

    /// CL-202 (N24): el reintento de modo del aplanado (R3.3 / K-16) sólo
    /// sale ante un rechazo firme por el modo. Antes buscaba «reduceOnly» en
    /// cualquier texto, y el error de red de un cierre one-way sin respuesta
    /// lo traía en la URL: conmutaba `is_hedge_mode` y enviaba otro cierre.
    /// Con los textos reales del transporte: la red y un ACK ilegible que
    /// cita «reduceOnly» no conmutan; el -4061 y el -1106 firmes sí.
    #[tokio::test]
    async fn cl202_una_ejecucion_desconocida_no_conmuta_el_modo() {
        let consulta = "?symbol=BTCUSDT&side=SELL&type=MARKET&reduceOnly=true\
                        &newOrderRespType=RESULT&quantity=0.002&timestamp=1&signature=ab";
        let ack = r#"{"orderId":"x","symbol":"BTCUSDT","reduceOnly":true}"#;
        for (wire, clase) in [
            (String::new(), "AMBIGUOUS: Network Error"),
            (respuesta("200 OK", "", ack), "AMBIGUOUS: ACK_PARSE_ERROR"),
        ] {
            let servido = respuestas(vec![wire]).await;
            assert!(servido.is_some(), "servidor local");
            let Some((url, _, servidor)) = servido else {
                return;
            };
            let ex = ex();
            let r = tokio::time::timeout(
                std::time::Duration::from_secs(20),
                ex.client()
                    .execute_order_payload_typed(&format!("{url}{consulta}")),
            )
            .await;
            servidor.abort();
            let e = r.ok().and_then(|r| r.err());
            assert!(
                e.as_ref().is_some_and(|e| e.starts_with(clase)),
                "{clase}: {e:?}"
            );
            assert!(
                e.as_ref().is_some_and(|e| !modo_rechazado(e)),
                "{clase} no conmuta: {e:?}"
            );
        }
        assert!(!modo_rechazado(
            "AMBIGUOUS: Network Error: x reduceOnly position side -4061"
        ));
        for firme in [
            "REJECTED code=-4061 msg=Order's position side does not match user's setting.",
            "REJECTED code=-4061 msg=?",
            r#"Binance API Error: {"code":-4061,"msg":"Order's position side does not match user's setting."}"#,
            "REJECTED code=-1106 msg=Parameter 'reduceOnly' sent when not required.",
            // CL-217 (N41-c): el texto real lleva el parámetro en minúsculas.
            "REJECTED code=-1106 msg=Parameter 'reduceonly' sent when not required.",
            r#"Binance API Error: {"code":-1106,"msg":"Parameter 'reduceonly' sent when not required."}"#,
        ] {
            assert!(modo_rechazado(firme), "{firme}");
        }
        for otro in [
            "REJECTED code=-2022 msg=ReduceOnly Order is rejected.",
            "RATE_LIMIT_COOLDOWN: 429 activo",
            // CL-217: un -1106 de otro parámetro no habla del modo, ni otro
            // código que empiece por -1106.
            "REJECTED code=-1106 msg=Parameter 'newOrderRespType' sent when not required.",
            "REJECTED code=-11060 msg=Parameter 'reduceonly' sent when not required.",
        ] {
            assert!(!modo_rechazado(otro), "{otro}");
        }
    }

    /// CL-202: el aplanado decide el reintento de modo por `modo_rechazado`,
    /// una sola vez, sin otra búsqueda de «reduceOnly» en el error.
    #[test]
    fn cl202_el_aplanado_conmuta_el_modo_solo_por_un_rechazo() {
        let c = cuerpo("aplanar_cuenta");
        assert_eq!(c.matches("if modo_rechazado(e) {").count(), 1);
        assert!(!c.contains(r#"e.contains("reduceOnly")"#));
        assert_eq!(c.matches("dual = !dual;").count(), 1);
    }

    /// RED antes de CL-201 (N24-a): lo perdido también lo ven las lecturas y
    /// las entradas. Con 1 915 de peso y 10 perdidos, el uso es 1 925 > 0,8·L.
    #[tokio::test]
    async fn cl201_la_franja_de_lectura_ve_lo_perdido() {
        use super::tests_lg3::limites;
        let ex = ex();
        ex.observar_limites(&limites(Some(1_915), None, None), ex.get_synced_timestamp());
        let (e, conexiones) = cuenta_contra(&ex, PR, vec![String::new(), String::new()]).await;
        assert_eq!(conexiones, 2, "«{e}»");
        let r = ex
            .check_exit_rate_limits(ex.get_synced_timestamp(), Tramo::Lectura)
            .map(|_cupo| ());
        assert!(
            matches!(r, Err(ref e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT: 1925/2400")),
            "{r:?}"
        );
    }

    /// CL-200: al readmitirse, una crítica cuenta su propia plaza una sola
    /// vez (sigue en vuelo) y no reserva otra; las demás críticas en vuelo sí
    /// cuentan. Con dos positionRisk admitidos en 2 390 (2 390 + 5 + 5 =
    /// 2 400) el reintento de uno cabe justo; contar dos veces su plaza lo
    /// rechazaría (2 405). Con un uso de 2 391 ya no cabe, y vuelve a caber
    /// al soltar la otra.
    #[test]
    fn cl200_readmitir_cuenta_su_plaza_una_vez() {
        use super::tests_lg3::limites;
        let ex = ex();
        let t = ex.get_synced_timestamp();
        ex.observar_limites(&limites(Some(2_390), None, None), t);
        let a = ex.check_exit_rate_limits(t, PR);
        let b = ex.check_exit_rate_limits(t, PR);
        assert!(a.is_ok() && b.is_ok(), "{a:?} {b:?}");
        let (Ok(a), Ok(b)) = (a, b) else { return };
        assert_eq!(
            a.readmitir(t),
            Ok(()),
            "2 390 + 5 ajenos + 5 propios = 2 400"
        );
        assert_eq!(en_vuelo(&ex), [10, 0, 0], "readmitir no reserva");
        ex.observar_limites(&limites(Some(2_391), None, None), t);
        assert!(
            matches!(a.readmitir(t), Err(ref e) if e == "RATE_LIMIT_EXHAUSTED_WEIGHT: 2391 usado + 5 en vuelo + 5 > 2400"),
            "{:?}",
            a.readmitir(t)
        );
        drop(b);
        assert_eq!(a.readmitir(t), Ok(()), "sin la otra: 2 391 + 0 + 5");
        drop(a);
        assert_eq!(en_vuelo(&ex), [0, 0, 0]);
    }

    /// CL-200: la readmisión aplica la misma regla que la admisión. Una
    /// lectura, al 80 %; en un contador donde la crítica no gasta (las órdenes
    /// de positionRisk) sólo la para un uso ya por encima del límite
    /// (CL-181); y el freno.
    #[test]
    fn cl200_readmitir_aplica_la_regla_de_su_tramo_y_el_freno() {
        use super::tests_lg3::limites;
        let readmite = |tramo: Tramo, limites: crate::client::BinanceRateLimits| {
            let ex = ex();
            let t = ex.get_synced_timestamp();
            let cupo = ex.check_exit_rate_limits(t, tramo);
            assert!(cupo.is_ok(), "{cupo:?}");
            ex.observar_limites(&limites, t);
            cupo.and_then(|cupo| cupo.readmitir(t))
        };
        assert_eq!(
            readmite(Tramo::Lectura, limites(Some(1_920), None, None)),
            Ok(()),
            "1 920 = 0,8·2 400"
        );
        let r = readmite(Tramo::Lectura, limites(Some(1_921), None, None));
        assert!(
            matches!(r, Err(ref e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT")),
            "{r:?}"
        );
        assert_eq!(
            readmite(PR, limites(None, None, Some(1_200))),
            Ok(()),
            "las órdenes no paran a quien no las gasta"
        );
        let r = readmite(PR, limites(None, None, Some(1_201)));
        assert!(
            matches!(r, Err(ref e) if e.starts_with("RATE_LIMIT_EXHAUSTED_ORDERS_1M")),
            "{r:?}"
        );

        let ex = ex();
        let t = ex.get_synced_timestamp();
        let cupo = ex.check_exit_rate_limits(t, PR);
        assert!(cupo.is_ok());
        let Ok(cupo) = cupo else { return };
        let _ = ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let r = cupo.readmitir(t);
        assert!(
            matches!(r, Err(ref e) if e.starts_with("RATE_LIMIT_COOLDOWN")),
            "{r:?}"
        );
    }

    /// CL-200: el reintento de `get_payload_account` sale sólo si el cupo de
    /// la lectura se readmite, y cada llamador le pasa el suyo.
    #[test]
    fn cl200_el_reintento_de_cuenta_pasa_por_readmitir() {
        let c = cuerpo("get_payload_account");
        assert!(c.contains("cupo: &Cupo<'_>"), "{c}");
        let envios: Vec<usize> = c
            .match_indices(".get_payload_with_timeout(")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(envios.len(), 2, "lectura y reintento");
        assert_eq!(c.matches("cupo.readmitir(").count(), 1);
        let r = c.find("cupo.readmitir(").unwrap_or(usize::MAX);
        assert!(
            envios[0] < r && r < envios[1],
            "el reintento se readmite antes de salir"
        );
        assert!(!c.contains("check_backoff("), "readmitir ya mira el freno");
        let produccion = CODIGO.split("#[cfg(test)]").next().unwrap_or("");
        let llamadas = produccion.matches("self.get_payload_account(").count();
        assert_eq!(llamadas, 12);
        assert_eq!(
            produccion
                .matches("self.get_payload_account(buf.as_str(), &cupo)")
                .count(),
            llamadas
        );
    }

    /// RV21-T (revisión de CL-196): el error de las dos piernas del par OCO y
    /// el del DELETE de `cancel_all_symbol_orders` se registran antes de
    /// soltar su cupo con nombre (CL-182). Antes sólo lo fijaba el orden de
    /// las líneas: bajar el registro tras `drop(cupo)` dejaba todo en verde.
    /// Y cada brazo crítico `Ok(cupo) =>` registra su 2xx y su error.
    #[test]
    fn rv21_el_error_se_registra_con_el_cupo_vivo() {
        for (f, registros) in [
            (
                "execute_oco_order",
                &[
                    "let mut sl_res =\n            sl_res.map_err(|e| cupo.registrar_fallo_de(&e, crate::binance_api::COSTE_PIERNA_ALGO));",
                    "let mut tp_res =\n            tp_res.map_err(|e| cupo.registrar_fallo_de(&e, crate::binance_api::COSTE_PIERNA_ALGO));",
                    "if let Ok(limits) = &sl_res {\n            self.update_limits(limits);",
                    "if let Ok(limits) = &tp_res {\n            self.update_limits(limits);",
                ][..],
            ),
            (
                "cancel_all_symbol_orders",
                &["self.update_limits(&limits);", "return Err(cupo.registrar_fallo(&e));"][..],
            ),
        ] {
            let c = cuerpo(f);
            assert_eq!(c.matches("drop(cupo);").count(), 1, "{f}");
            let suelta = c.find("drop(cupo);").unwrap_or(0);
            for r in registros {
                assert_eq!(c.matches(r).count(), 1, "{f}: falta o se repite {r}");
                assert!(c.find(r).unwrap_or(usize::MAX) < suelta, "{f}: {r} tras soltar el cupo");
            }
        }
        for (f, n) in [
            ("cancel_symbol_orders_and_brackets", 1),
            ("aplanar_cuenta", 2),
            ("execute_oco_order", 2),
        ] {
            let c = cuerpo(f);
            let brazos: Vec<&str> = c
                .match_indices("Ok(cupo) =>")
                .filter(|&(i, _)| c[i.saturating_sub(200)..i].contains("Tramo::Critica("))
                .map(|(i, _)| c[i..].split("Err(e) => Err(e)").next().unwrap_or(""))
                .collect();
            assert_eq!(brazos.len(), n, "{f}: brazos críticos");
            for b in brazos {
                assert!(
                    b.contains("cupo.registrar_fallo(&e)"),
                    "{f}: error tras soltar el cupo: {b}"
                );
                assert!(
                    b.contains("self.update_limits("),
                    "{f}: 2xx tras soltar el cupo: {b}"
                );
            }
        }
    }

    /// Un 200 que se corta antes de su Content-Length, con esa cabecera.
    fn cortado(cabecera: &str) -> String {
        format!(
            "HTTP/1.1 200 OK\r\n{cabecera}Content-Length: 100\r\nConnection: close\r\n\r\n[{{\"x\""
        )
    }

    /// RED antes de CL-203 (N40): un 2xx de una lectura de cuenta cuyo cuerpo
    /// no se pudo leer salía como Ok con «TEXT_ERR: …», sin el reintento que
    /// get_payload_account tiene justo para eso; su cabecera la registraba el
    /// llamador con update_limits, que además reiniciaba la racha de 429 (el
    /// peso sólo es rojo antes porque esta prueba no tiene llamador). Ahora es
    /// un error, get_payload_account registra su cabecera (registrar_fallo,
    /// sin reiniciar la racha), el reintento sale y su respuesta vale.
    #[tokio::test]
    async fn cl203_la_cuenta_reintenta_un_2xx_ilegible() {
        let servido = respuestas(vec![
            cortado("X-MBX-USED-WEIGHT-1M: 2300\r\n"),
            respuesta("200 OK", "X-MBX-USED-WEIGHT-1M: 50\r\n", "[]"),
        ])
        .await;
        assert!(servido.is_some(), "servidor local");
        let Some((url, aceptadas, servidor)) = servido else {
            return;
        };
        let ex = ex();
        let cupo = ex.check_exit_rate_limits(ex.get_synced_timestamp(), PR);
        assert!(cupo.is_ok(), "{cupo:?}");
        let Ok(cupo) = cupo else { return };
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            ex.get_payload_account(&url, &cupo),
        )
        .await;
        servidor.abort();
        assert!(
            matches!(r, Ok(Ok((_, ref cuerpo))) if cuerpo == "[]"),
            "{r:?}"
        );
        assert_eq!(aceptadas.load(Ordering::SeqCst), 2, "lectura y reintento");
        drop(cupo);
        assert_eq!(
            peso(&ex),
            2_300,
            "get_payload_account registra la cabecera del 2xx ilegible"
        );
    }

    /// RED antes de CL-203: en el tramo de lecturas, la cabecera de ese 2xx
    /// (2 300 > 0,8·2 400) cierra el reintento, y vuelve su propio error.
    #[tokio::test]
    async fn cl203_el_2xx_ilegible_cuenta_para_readmitir() {
        let ex = ex();
        let (e, conexiones) = cuenta_contra(
            &ex,
            Tramo::Lectura,
            vec![
                cortado("X-MBX-USED-WEIGHT-1M: 2300\r\n"),
                respuesta("200 OK", "X-MBX-USED-WEIGHT-1M: 50\r\n", "[]"),
            ],
        )
        .await;
        assert!(
            e.starts_with("HTTP 200 unreadable response body: "),
            "«{e}»"
        );
        assert_eq!(
            conexiones, 1,
            "«{e}»: la franja del 80 % no deja reintentar"
        );
        assert_eq!(peso(&ex), 2_300);
    }

    /// Como `respuestas`, y guarda la línea de cada petición.
    async fn respuestas_anotadas(
        wires: Vec<String>,
    ) -> Option<(
        String,
        Arc<std::sync::Mutex<Vec<String>>>,
        tokio::task::JoinHandle<()>,
    )> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await.ok()?;
        let base = format!("http://{}", oyente.local_addr().ok()?);
        let lineas = Arc::new(std::sync::Mutex::new(Vec::new()));
        let anotadas = Arc::clone(&lineas);
        let servidor = tokio::spawn(async move {
            for wire in wires {
                let Ok((mut s, _)) = oyente.accept().await else {
                    return;
                };
                let mut peticion = [0u8; 4096];
                let n = s.read(&mut peticion).await.unwrap_or(0);
                let texto = String::from_utf8_lossy(&peticion[..n]);
                let linea = texto.lines().next().unwrap_or("").to_string();
                anotadas
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(linea);
                let _ = s.write_all(wire.as_bytes()).await;
                let _ = s.shutdown().await;
            }
        });
        Some((base, lineas, servidor))
    }

    /// La consulta firmada con la clave de `ex()`, como la firman los lectores.
    fn firmada(consulta: &str) -> String {
        let mut firma = [0u8; 64];
        sign_payload_to_buffer(consulta, "s", &mut firma);
        format!("{consulta}&signature={}", String::from_utf8_lossy(&firma))
    }

    /// RED antes de CL-204 (N41 b): el reintento de get_payload_account salía
    /// con la misma URL firmada. Tras un plazo de 5 s agotado su hora ya pasó
    /// el recvWindow (5 s por defecto) y el exchange la rechaza con -1021. El
    /// reintento lleva la hora de ahora y la firma de esa consulta; lo demás,
    /// igual y en el mismo orden.
    #[tokio::test]
    async fn cl204_el_reintento_de_cuenta_sale_firmado_de_nuevo() {
        let servido = respuestas_anotadas(vec![
            respuesta("500 Internal Server Error", "", "{}"),
            respuesta("200 OK", "", "[]"),
        ])
        .await;
        assert!(servido.is_some(), "servidor local");
        let Some((base, lineas, servidor)) = servido else {
            return;
        };
        let ex = ex();
        let vieja = ex.get_synced_timestamp().saturating_sub(6_000);
        let url = format!(
            "{base}/fapi/v2/positionRisk?{}",
            firmada(&format!("symbol=BTCUSDT&timestamp={vieja}"))
        );
        let cupo = ex.check_exit_rate_limits(ex.get_synced_timestamp(), PR);
        assert!(cupo.is_ok(), "{cupo:?}");
        let Ok(cupo) = cupo else { return };
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            ex.get_payload_account(&url, &cupo),
        )
        .await;
        servidor.abort();
        assert!(
            matches!(r, Ok(Ok((_, ref cuerpo))) if cuerpo == "[]"),
            "{r:?}"
        );
        let lineas = lineas
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(lineas.len(), 2, "{lineas:?}");
        let ruta = |l: &str| l.split(' ').nth(1).unwrap_or("").to_string();
        assert_eq!(
            ruta(&lineas[0]),
            url.trim_start_matches(&base),
            "la primera sale tal cual"
        );
        let segunda = ruta(&lineas[1]);
        let consulta = segunda.trim_start_matches("/fapi/v2/positionRisk?");
        let sin_firma = consulta.split("&signature=").next().unwrap_or("");
        let hora: u64 = sin_firma
            .strip_prefix("symbol=BTCUSDT&timestamp=")
            .and_then(|t| t.parse().ok())
            .unwrap_or(0);
        assert!(hora >= vieja + 6_000, "«{segunda}»: la hora de ahora");
        assert_eq!(
            consulta,
            firmada(sin_firma),
            "«{segunda}»: firma de la consulta nueva"
        );
    }

    /// CL-204: `refirmar` sólo cambia la hora y la firma, y no toca una URL
    /// que no sabe firmar (entonces el reintento sale con la misma).
    #[test]
    fn cl204_refirmar_solo_cambia_la_hora_y_la_firma() {
        let ex = ex();
        let url = format!(
            "http://h/fapi/v1/income?{}",
            firmada("incomeType=FUNDING_FEE&timestamp=1&limit=1000")
        );
        assert_eq!(
            ex.refirmar(&url, 42).as_deref(),
            Some(
                format!(
                    "http://h/fapi/v1/income?{}",
                    firmada("incomeType=FUNDING_FEE&timestamp=42&limit=1000")
                )
                .as_str()
            )
        );
        for sin in [
            "http://h/fapi/v2/positionRisk",
            "http://h/fapi/v2/positionRisk?timestamp=1",
            "http://h/fapi/v2/positionRisk?symbol=X&signature=ab",
            "http://h/fapi/v2/positionRisk?timestamp=&signature=ab",
            "http://h/fapi/v2/positionRisk?timestamp=1a&signature=ab",
            "http://h/fapi/v2/positionRisk?xtimestamp=1&signature=ab",
            // RV24: con algo tras la firma, refirmar lo perdía.
            "http://h/fapi/v1/income?timestamp=1&signature=ab&limit=5",
            "http://h/fapi/v1/income?timestamp=1&signature=ab#x",
        ] {
            assert_eq!(ex.refirmar(sin, 42), None, "{sin}");
        }
    }
}

#[cfg(test)]
mod tests_n33 {
    use super::tests_n20::{respuesta, respuestas};
    use super::*;
    use futures_util::FutureExt;

    fn ex() -> OrderExecutor {
        OrderExecutor::new("k".into(), "s".into(), true)
    }

    /// Dos llamadas a `descargar_filtros` contra esas respuestas: sus dos
    /// resultados y las conexiones que llegaron. Nunca se cuelga.
    async fn dos_descargas(
        ex: &OrderExecutor,
        wires: Vec<String>,
    ) -> (Result<(), String>, Result<(), String>, usize) {
        let servido = respuestas(wires).await;
        assert!(servido.is_some(), "servidor local");
        let Some((url, aceptadas, servidor)) = servido else {
            return (Ok(()), Ok(()), 0);
        };
        let plazo = std::time::Duration::from_secs(30);
        let mut r = Vec::new();
        for _ in 0..2 {
            r.push(
                match tokio::time::timeout(plazo, ex.descargar_filtros(&url)).await {
                    Ok(Ok(_)) => Ok(()),
                    Ok(Err(e)) => Err(e),
                    Err(_) => Err("PLAZO".to_string()),
                },
            );
        }
        servidor.abort();
        let segunda = r.pop().unwrap_or(Ok(()));
        let primera = r.pop().unwrap_or(Ok(()));
        (primera, segunda, aceptadas.load(Ordering::SeqCst))
    }

    fn empieza(r: &Result<(), String>, prefijo: &str) -> bool {
        matches!(r, Err(e) if e.starts_with(prefijo))
    }

    /// RED antes de CL-197: tras una descarga de exchangeInfo fallida fuera
    /// del freno (503 y su reintento), la siguiente llamada volvía a salir.
    /// Ahora espera el TTL de la caché negativa sin red.
    #[tokio::test]
    async fn cl197_tras_una_descarga_fallida_no_sale_otra_durante_el_ttl() {
        let cinco = respuesta("503 Service Unavailable", "", "");
        let ex = ex();
        let (primera, segunda, conexiones) = dos_descargas(&ex, vec![cinco.clone(); 4]).await;
        assert!(
            empieza(&primera, "Binance API Error: status=503"),
            "{primera:?}"
        );
        assert!(empieza(&segunda, "EXCHANGE_INFO_EN_ESPERA"), "{segunda:?}");
        assert_eq!(conexiones, 2, "sólo la primera descarga y su reintento");
        let e = segunda.err().unwrap_or_default();
        assert!(
            OrderExecutor::descarga_frenada(&e),
            "la espera vuelve sin red, como el freno (CL-198): {e}"
        );
    }

    /// Un 429 que ya caducó (Retry-After 0) no deja la espera: lo cubre el
    /// freno, y la siguiente descarga sale.
    #[tokio::test]
    async fn cl197_la_descarga_frenada_no_deja_espera() {
        let ex = ex();
        let (primera, segunda, conexiones) = dos_descargas(
            &ex,
            vec![
                respuesta("429 Too Many Requests", "Retry-After: 0\r\n", ""),
                respuesta("200 OK", "", "{}"),
            ],
        )
        .await;
        assert!(empieza(&primera, "HTTP_429_RATE_LIMITED"), "{primera:?}");
        assert!(
            empieza(&segunda, "EXCHANGE_INFO_SIN_FILTROS"),
            "sale y responde: {segunda:?}"
        );
        assert_eq!(conexiones, 2);
    }

    /// RED antes de CL-197: con la espera armada y sin un exchangeInfo
    /// guardado, `get_symbol_filter` vuelve sin red (antes la llamada quedaba
    /// esperando otra descarga). RED antes de CL-198: un símbolo sin spec
    /// entraba en la caché negativa con la hora de esa llamada, sin que
    /// ninguna descarga probara su ausencia, y la entrada sobrevivía a la
    /// espera hasta 60 s más (hasta unos 2·TTL sin descargar). Ahora queda
    /// fuera, como con el freno (CL-195). `clear_negative_symbol_cache` borra
    /// también la espera: la descarga siguiente llega al servidor local
    /// (RV21-T: antes lo comprobaba con una petición a testnet que quedaba
    /// pendiente).
    #[tokio::test]
    async fn cl197_get_symbol_filter_no_descarga_durante_la_espera() {
        let cinco = respuesta("503 Service Unavailable", "", "");
        let servido = respuestas(vec![cinco.clone(), cinco, respuesta("200 OK", "", "{}")]).await;
        assert!(servido.is_some(), "servidor local");
        let Some((url, aceptadas, servidor)) = servido else {
            return;
        };
        let ex = ex();
        let plazo = std::time::Duration::from_secs(30);
        let primera = tokio::time::timeout(plazo, ex.descargar_filtros(&url)).await;
        assert!(
            matches!(primera, Ok(Err(ref e)) if e.starts_with("Binance API Error: status=503")),
            "{primera:?}"
        );
        let r = ex.get_symbol_filter("CL197SINSPECUSDT").now_or_never();
        assert!(
            matches!(r, Some(Err(ref e)) if e.starts_with("filtro de precisión desconocido")),
            "vuelve sin red: {r:?}"
        );
        assert_eq!(
            ex.negative_symbol_cache_len(),
            0,
            "la espera no prueba la ausencia"
        );
        ex.clear_negative_symbol_cache();
        let tercera = tokio::time::timeout(plazo, ex.descargar_filtros(&url)).await;
        servidor.abort();
        assert!(
            matches!(tercera, Ok(Err(ref e)) if e.starts_with("EXCHANGE_INFO_SIN_FILTROS")),
            "sin la espera vuelve a descargar: {tercera:?}"
        );
        assert_eq!(aceptadas.load(Ordering::SeqCst), 3);
    }

    /// RV21-T (revisión de CL-197): un 2xx sin filtros utilizables (un JSON
    /// sin símbolos) también deja la espera, y no se reintenta. Ninguna prueba
    /// lo fijaba: armar la espera sólo por un error del transporte quedaba
    /// en verde. Un cuerpo que se corta es, desde CL-203 (N40), un error del
    /// transporte: se reintenta una vez y luego deja la espera (antes llegaba
    /// como «TEXT_ERR…» y no se reintentaba).
    #[tokio::test]
    async fn rv21_un_2xx_sin_filtros_deja_la_espera() {
        let cortado =
            "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{\"symbols\""
                .to_string();
        for (primera, texto, envios) in [
            (
                respuesta("200 OK", "", "{}"),
                "EXCHANGE_INFO_SIN_FILTROS",
                1,
            ),
            (cortado, "HTTP 200 unreadable response body: ", 2),
        ] {
            let ex = ex();
            let (r1, r2, conexiones) =
                dos_descargas(&ex, vec![primera.clone(), primera.clone(), primera]).await;
            assert!(empieza(&r1, texto), "{r1:?}");
            assert!(empieza(&r2, "EXCHANGE_INFO_EN_ESPERA"), "{r2:?}");
            assert_eq!(conexiones, envios, "{r1:?}: sin segunda descarga");
        }
    }

    /// RED antes de CL-203 (N40): un exchangeInfo cuyo cuerpo se corta (pesa
    /// MBs: es su fallo probable) no se reintentaba y armaba la espera de
    /// 60 s; ahora el reintento sale y, si lo sirve, no queda espera.
    #[tokio::test]
    async fn cl203_un_exchange_info_cortado_se_reintenta() {
        let cortado =
            "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{\"symbols\""
                .to_string();
        let bueno = r#"{"symbols":[{"symbol":"CL203USDT","filters":[
            {"filterType":"LOT_SIZE","stepSize":"0.01"},
            {"filterType":"PRICE_FILTER","tickSize":"0.001"}]}]}"#;
        let servido = respuestas(vec![cortado, respuesta("200 OK", "", bueno)]).await;
        assert!(servido.is_some(), "servidor local");
        let Some((url, aceptadas, servidor)) = servido else {
            return;
        };
        let ex = ex();
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            ex.descargar_filtros(&url),
        )
        .await;
        servidor.abort();
        assert!(
            matches!(r, Ok(Ok(ref mapa)) if mapa.contains_key("CL203USDT")),
            "{r:?}"
        );
        assert_eq!(aceptadas.load(Ordering::SeqCst), 2, "descarga y reintento");
        assert!(ex.espera_exchange_info_bloqueada().is_none(), "sin espera");
    }

    /// RV21-T (revisión de CL-197): dentro del freno con la espera armada la
    /// descarga vuelve con el texto del freno, que es la causa: `check_backoff`
    /// va antes que la espera.
    #[tokio::test]
    async fn rv21_el_freno_va_antes_que_la_espera() {
        let cinco = respuesta("503 Service Unavailable", "", "");
        let ex = ex();
        let (primera, segunda, _) = dos_descargas(&ex, vec![cinco.clone(), cinco]).await;
        assert!(
            empieza(&primera, "Binance API Error: status=503"),
            "{primera:?}"
        );
        assert!(empieza(&segunda, "EXCHANGE_INFO_EN_ESPERA"), "{segunda:?}");
        ex.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let r = ex
            .descargar_filtros("http://127.0.0.1:9/fapi/v1/exchangeInfo")
            .now_or_never();
        assert!(
            matches!(r, Some(Err(ref e)) if e.starts_with("RATE_LIMIT_COOLDOWN")),
            "{r:?}"
        );
    }
}

#[cfg(test)]
mod tests_lote18 {
    //! Lote 18 (N46, N49, N50): el aplanado de emergencia de extremo a extremo
    //! contra un servidor local (costura CL-209). Cada prueba sirve una
    //! respuesta por conexión, en orden, anota la línea de petición de cada
    //! una y deja respuestas de sobra tras la última esperada: un envío de más
    //! (una guarda ensanchada) se ve en la bitácora en vez de fallar en silencio.
    use super::tests_n20::respuesta;
    use super::*;

    type Bitacora = Arc<std::sync::Mutex<Vec<String>>>;

    pub(super) async fn servidor(
        wires: Vec<String>,
    ) -> Option<(String, Bitacora, tokio::task::JoinHandle<()>)> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await.ok()?;
        let base = format!("http://{}", oyente.local_addr().ok()?);
        let bitacora: Bitacora = Arc::new(std::sync::Mutex::new(Vec::new()));
        let notas = Arc::clone(&bitacora);
        let h = tokio::spawn(async move {
            for wire in wires {
                let Ok((mut s, _)) = oyente.accept().await else {
                    return;
                };
                let mut peticion = [0u8; 8192];
                let n = s.read(&mut peticion).await.unwrap_or(0);
                let linea = String::from_utf8_lossy(&peticion[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_string();
                let wire = con_coid(wire, &linea);
                if let Ok(mut v) = notas.lock() {
                    v.push(linea);
                }
                let _ = s.write_all(wire.as_bytes()).await;
                let _ = s.shutdown().await;
            }
        });
        Some((base, bitacora, h))
    }

    /// Contesta `una` a las rutas que contienen `ruta` y `otra` a las demás, las veces que haga falta.
    async fn servidor_por_ruta(
        ruta: &'static str,
        una: String,
        otra: String,
    ) -> (String, Bitacora, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", oyente.local_addr().unwrap());
        let bitacora = Bitacora::default();
        let notas = Arc::clone(&bitacora);
        let h = tokio::spawn(async move {
            while let Ok((mut s, _)) = oyente.accept().await {
                let mut peticion = [0u8; 8192];
                let n = s.read(&mut peticion).await.unwrap_or(0);
                let linea = String::from_utf8_lossy(&peticion[..n]).into_owned();
                let contesta = if linea.contains(ruta) { &una } else { &otra };
                let _ = s.write_all(contesta.as_bytes()).await;
                let _ = s.shutdown().await;
                notas.lock().unwrap().push(linea);
            }
        });
        (base, bitacora, h)
    }

    #[tokio::test]
    async fn margen_un_get_firmado_sin_simbolo_y_una_sola_lectura_del_vigilante() {
        let tabla = r#"[{"symbol":"ETHUSDT","brackets":[
            {"notionalFloor":0,"notionalCap":1000,"maintMarginRatio":0.01,"cum":0}]}]"#;
        let v3 = r#"[{"symbol":"BTCUSDT","positionSide":"LONG","positionAmt":"2","entryPrice":"100",
            "markPrice":"102","liquidationPrice":"80","updateTime":123,"adl":3}]"#;
        let (base, notas, tarea) = servidor(vec![ok(tabla), ok(v3)]).await.unwrap();
        let ex = ejecutor(&base, true);
        assert_eq!(ex.descargar_tramos().await.unwrap().len(), 1);
        let filas = ex.posiciones_vigilante().await.unwrap();
        let p = &filas[0];
        assert_eq!(
            (
                p.position_amt,
                p.entry_price,
                p.liquidation_price,
                p.update_time
            ),
            (2.0, 100.0, 80.0, 123)
        );
        tarea.abort();
        let notas = notas.lock().unwrap();
        assert_eq!(notas.len(), 2);
        for (peticion, ruta) in notas
            .iter()
            .zip(["/fapi/v1/leverageBracket", "/fapi/v3/positionRisk"])
        {
            assert!(peticion.starts_with(&format!("GET {ruta}?timestamp=")));
            assert!(peticion.contains("&signature=") && !peticion.contains("symbol="));
        }
    }

    /// Si la lista v3 no existe o no se entiende, el vigilante sigue con la v2. Un 429 no se insiste.
    #[tokio::test]
    async fn margen_sin_la_v3_el_vigilante_lee_la_v2() {
        let v2 = ok(
            r#"[{"symbol":"BTCUSDT","positionSide":"LONG","positionAmt":"2",
            "entryPrice":"100","leverage":"1","updateTime":123}]"#,
        );
        let no_existe = respuesta(
            "404 Not Found",
            "",
            r#"{"code":-5000,"msg":"Path invalid"}"#,
        );
        let limite = respuesta("429 Too Many Requests", "Retry-After: 7\r\n", "{}");
        for (v3, sale) in [(no_existe, true), (ok("{}"), true), (limite, false)] {
            // Un GET firmado puede repetirse una vez: el servidor contesta lo mismo a toda la ruta v3.
            let (base, notas, tarea) = servidor_por_ruta("/fapi/v3/", v3, v2.clone()).await;
            let ex = ejecutor(&base, true);
            let filas = ex.posiciones_vigilante().await;
            tarea.abort();
            let pide_v2 = notas
                .lock()
                .unwrap()
                .iter()
                .any(|l| l.contains("/fapi/v2/positionRisk"));
            assert_eq!((filas.is_ok_and(|f| f.len() == 1), pide_v2), (sale, sale));
        }
    }

    #[tokio::test]
    async fn margen_tramos_respetan_el_cupo_de_lectura() {
        let ex = ejecutor("http://127.0.0.1:9", true);
        ex.observar_limites(
            &crate::client::BinanceRateLimits {
                weight_1m: Some(2400),
                orders_10s: None,
                orders_1m: None,
            },
            ex.get_synced_timestamp(),
        );
        assert!(
            matches!(ex.descargar_tramos().await, Err(e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT"))
        );
    }

    #[tokio::test]
    async fn r_rest_f1_intervalo_de_ingresos_con_fin_explicito_y_cuarentena() {
        let inicio = 100;
        let fin = 200;
        for con_huerfana in [false, true] {
            let mut filas = vec![serde_json::json!({
                "asset": "USDT", "incomeType": "TRANSFER", "income": "1",
                "time": inicio, "tranId": 1
            })];
            if con_huerfana {
                filas.push(serde_json::json!({
                    "asset": "USDT", "incomeType": "TRANSFER", "income": "2",
                    "time": fin, "tranId": 0
                }));
            }
            let cuerpo = serde_json::to_string(&filas).unwrap();
            let (base, bitacora, tarea) = servidor(vec![respuesta("200 OK", "", &cuerpo)])
                .await
                .expect("servidor local");
            let executor =
                OrderExecutor::new("k".into(), "s".into(), true).con_base_de_prueba(&base);
            let resultado = tokio::time::timeout(
                std::time::Duration::from_secs(30),
                executor.fetch_income_paged_hasta(&[], inicio, fin, 1),
            )
            .await;
            tarea.abort();

            let agotada = resultado
                .expect("plazo de loopback")
                .expect("consulta agotada");
            assert_eq!(
                agotada.intervalo_observado(),
                Some((inicio, fin, !con_huerfana))
            );
            assert_eq!(agotada.entries.len(), 1);
            assert_eq!(agotada.entries[0].tran_id, 1);
            assert_eq!(agotada.sin_identidad.len(), con_huerfana as usize);
            assert_eq!(
                agotada.sin_identidad.first().map(|fila| fila.tran_id),
                con_huerfana.then_some(0),
            );
            let peticiones = bitacora.lock().unwrap();
            assert_eq!(peticiones.len(), 1);
            assert!(peticiones[0].starts_with(&format!(
                "GET /fapi/v1/income?startTime={inicio}&endTime={fin}&page=1&"
            )));
        }
    }

    /// Una respuesta con `{COID}` recibe el id de la orden enviada o consultada.
    fn con_coid(wire: String, linea: &str) -> String {
        if !wire.contains("{COID}") {
            return wire;
        }
        let coid = linea
            .split("origClientOrderId=")
            .nth(1)
            .and_then(|r| r.split(['&', ' ']).next())
            .or_else(|| {
                linea
                    .split("newClientOrderId=")
                    .nth(1)
                    .and_then(|r| r.split(['&', ' ']).next())
            })
            .unwrap_or("");
        let Some((cabecera, cuerpo)) = wire.split_once("\r\n\r\n") else {
            return wire;
        };
        let cuerpo = cuerpo.replace("{COID}", coid);
        let cabecera: Vec<&str> = cabecera
            .split("\r\n")
            .filter(|l| !l.starts_with("Content-Length:"))
            .collect();
        format!(
            "{}\r\nContent-Length: {}\r\n\r\n{cuerpo}",
            cabecera.join("\r\n"),
            cuerpo.len()
        )
    }

    pub(super) fn ok(cuerpo: &str) -> String {
        respuesta("200 OK", "Content-Type: application/json\r\n", cuerpo)
    }

    #[tokio::test]
    async fn censo_posiciones_el_lector_no_confunde_ausencia_con_cero() {
        let falta = ok(r#"[{"symbol":"BTCUSDT","positionSide":"LONG"}]"#);
        let respuestas = vec![
            falta,
            filas(&[("LONG", "-1")]),
            filas(&[("LONG", "1"), ("LONG", "1")]),
            filas(&[("BOTH", "0"), ("SHORT", "-1")]),
            filas(&[("LONG", "0"), ("SHORT", "-0.01")]),
            ok("[]"),
        ];
        let (base, _, tarea) = servidor(respuestas).await.expect("servidor local");
        let lector = ejecutor(&base, true);
        for caso in ["sin cantidad", "signo", "duplicada", "modos mezclados"] {
            let lectura = lector.fetch_position_risk().await;
            assert!(
                matches!(&lectura, Err(e) if e.starts_with("POSITION_RISK_PARSE:")),
                "{caso}: {lectura:?}"
            );
        }
        let validas = lector.fetch_position_risk().await.expect("dos lados");
        assert_eq!(validas.len(), 2);
        assert!(!validas[0].is_open());
        assert!(validas[1].is_open() && !validas[1].is_long());
        assert!(lector
            .fetch_position_risk()
            .await
            .expect("lista vacía")
            .is_empty());
        tarea.abort();
    }

    fn modo(dual: bool) -> String {
        ok(&format!(r#"{{"dualSidePosition":{dual}}}"#))
    }

    pub(super) fn filas(filas: &[(&str, &str)]) -> String {
        let cuerpo: Vec<String> = filas
            .iter()
            .map(|(lado, cantidad)| {
                format!(
                    r#"{{"symbol":"BTCUSDT","positionSide":"{lado}","positionAmt":"{cantidad}"}}"#
                )
            })
            .collect();
        ok(&format!("[{}]", cuerpo.join(",")))
    }

    pub(super) fn llenada(lado: &str, cantidad: &str) -> String {
        ack_para("{COID}", "BTCUSDT", lado, "FILLED", cantidad, cantidad)
    }

    fn ack_para(
        coid: &str,
        symbol: &str,
        lado: &str,
        estado: &str,
        orig_qty: &str,
        executed_qty: &str,
    ) -> String {
        ok(&format!(
            r#"{{"orderId":7,"symbol":"{symbol}","status":"{estado}","clientOrderId":"{coid}","origQty":"{orig_qty}","executedQty":"{executed_qty}","avgPrice":"60000","side":"{lado}","type":"MARKET"}}"#
        ))
    }

    fn ack_cierre(lado: &str, estado: &str, ejecutada: &str) -> String {
        ok(&format!(
            r#"{{"orderId":8,"symbol":"BTCUSDT","status":"{estado}","clientOrderId":"c","origQty":"0.010","executedQty":"{ejecutada}","avgPrice":"0","side":"{lado}","type":"MARKET"}}"#
        ))
    }

    /// La consulta GET /fapi/v1/order de la orden del aplanado: su estado y su
    /// ejecución sobre origQty 0.020, con el clientOrderId que se consultó.
    fn consulta(lado: &str, estado: &str, ejecutada: &str) -> String {
        ok(&format!(
            r#"{{"orderId":9,"symbol":"BTCUSDT","status":"{estado}","clientOrderId":"{{COID}}","origQty":"0.020","executedQty":"{ejecutada}","avgPrice":"60000","side":"{lado}","type":"MARKET"}}"#
        ))
    }

    fn ambigua() -> String {
        respuesta("502 Bad Gateway", "", "")
    }

    mod pruebas_palanca {
        use super::*;
        use crate::entry_dispatch::{dispatch_entry, EntryRequest, EntryRoute};
        use crate::user_data_stream::UserDataStreamer;

        const BAJADA: &[u8] = br#"{"e":"ACCOUNT_CONFIG_UPDATE","ac":{"s":"BTCUSDT","l":2}}"#;

        fn pedido(id: &str, palanca: u32) -> EntryRequest<'_> {
            EntryRequest {
                symbol: "BTCUSDT",
                is_long: true,
                quantity: 0.01,
                step_size: 0.001,
                tick_size: 0.1,
                leverage: palanca,
                client_order_id: id,
                route: EntryRoute::Ioc { price: 60000.0 },
            }
        }

        fn confirmacion(palanca: u32) -> String {
            ok(&format!(r#"{{"symbol":"BTCUSDT","leverage":{palanca}}}"#))
        }

        fn orden() -> String {
            llenada("BUY", "0.010")
        }

        fn abrir(ex: &OrderExecutor) -> UserDataStreamer {
            let canal = UserDataStreamer::new(ex.client().clone(), ex.registry());
            canal.primer_socket_abierto();
            canal
        }

        fn comprobar(log: &Bitacora, esperado: &[&str]) {
            let peticiones = log.lock().unwrap();
            let mut pasos = Vec::new();
            for p in peticiones.iter() {
                if p.starts_with("POST /fapi/v1/leverage?symbol=BTCUSDT&leverage=") {
                    pasos.push(
                        p.split("leverage=")
                            .nth(1)
                            .unwrap()
                            .split('&')
                            .next()
                            .unwrap(),
                    );
                } else {
                    assert!(p.starts_with("POST /fapi/v1/order?symbol=BTCUSDT&"));
                    assert!(p.contains("&quantity=0.010&"));
                    pasos.push(
                        p.split("newClientOrderId=")
                            .nth(1)
                            .unwrap()
                            .split('&')
                            .next()
                            .unwrap(),
                    );
                }
            }
            assert_eq!(pasos, esperado);
        }

        #[tokio::test]
        async fn misma_palanca_se_reutiliza_y_otra_exige_confirmacion() {
            let (base, log, h) = servidor(vec![
                confirmacion(5),
                orden(),
                orden(),
                confirmacion(7),
                orden(),
            ])
            .await
            .unwrap();
            let ex = ejecutor(&base, true);
            let canal = abrir(&ex);
            dispatch_entry(&ex, &pedido("a", 5)).await.unwrap();
            canal.dispatch(br#"{"e":"ACCOUNT_CONFIG_UPDATE","ac":{"s":"ETHUSDT","l":2}}"#);
            dispatch_entry(&ex, &pedido("b", 5)).await.unwrap();
            dispatch_entry(&ex, &pedido("c", 7)).await.unwrap();
            comprobar(&log, &["5", "a", "b", "7", "c"]);
            h.abort();
        }

        // Volver a borrar la marca al confirmar hace que la segunda pida la palanca otra vez.
        #[tokio::test]
        async fn el_eco_que_llega_tarde_no_borra_la_confirmacion() {
            let (base, log, h) = servidor(vec![confirmacion(5), orden(), orden()])
                .await
                .unwrap();
            let ex = ejecutor(&base, true);
            let canal = abrir(&ex);
            dispatch_entry(&ex, &pedido("a", 5)).await.unwrap();
            canal.dispatch(br#"{"e":"ACCOUNT_CONFIG_UPDATE","ac":{"s":"BTCUSDT","l":5}}"#);
            dispatch_entry(&ex, &pedido("b", 5)).await.unwrap();
            comprobar(&log, &["5", "a", "b"]);
            h.abort();
        }

        #[tokio::test]
        async fn una_bajada_externa_obliga_a_reponer_antes_de_entrar() {
            let (base, log, h) = servidor(vec![
                confirmacion(5),
                orden(),
                confirmacion(5),
                orden(),
                orden(),
            ])
            .await
            .unwrap();
            let ex = ejecutor(&base, true);
            let canal = abrir(&ex);
            dispatch_entry(&ex, &pedido("antes", 5)).await.unwrap();
            canal.dispatch(BAJADA);
            let despues = dispatch_entry(&ex, &pedido("despues", 5)).await;
            comprobar(&log, &["5", "antes", "5", "despues"]);
            despues.unwrap();
            dispatch_entry(&ex, &pedido("repite", 5)).await.unwrap();
            comprobar(&log, &["5", "antes", "5", "despues", "repite"]);
            h.abort();
        }

        #[tokio::test]
        async fn sin_canal_no_se_reutiliza_y_reconectar_no_revive_la_palanca() {
            let (base, log, h) = servidor(vec![
                confirmacion(5),
                confirmacion(5),
                confirmacion(5),
                confirmacion(5),
                confirmacion(5),
                confirmacion(5),
            ])
            .await
            .unwrap();
            let ex = ejecutor(&base, true);
            for _ in 0..2 {
                ex.set_leverage("BTCUSDT", 5).await.unwrap();
            }
            let canal = abrir(&ex);
            ex.set_leverage("BTCUSDT", 5).await.unwrap();
            ex.set_leverage("BTCUSDT", 5).await.unwrap();
            comprobar(&log, &["5", "5", "5"]);
            canal.dispatch(br#"{"e":"listenKeyExpired"}"#);
            for _ in 0..2 {
                ex.set_leverage("BTCUSDT", 5).await.unwrap();
            }
            canal.primer_socket_abierto();
            ex.set_leverage("BTCUSDT", 5).await.unwrap();
            comprobar(&log, &["5", "5", "5", "5", "5", "5"]);
            h.abort();
        }

        #[tokio::test]
        async fn cambio_dudoso_borra_la_anterior_y_no_autoriza_ninguna_orden() {
            for fallo in [ambigua(), ok("{}"), confirmacion(4)] {
                let (base, log, h) =
                    servidor(vec![confirmacion(5), fallo, confirmacion(5), orden()])
                        .await
                        .unwrap();
                let ex = ejecutor(&base, true);
                let _canal = abrir(&ex);
                ex.set_leverage("BTCUSDT", 5).await.unwrap();
                let e = dispatch_entry(&ex, &pedido("dudosa", 7)).await.unwrap_err();
                assert!(e.starts_with("ENTRY_LEVERAGE_UNCONFIRMED"));
                dispatch_entry(&ex, &pedido("recuperada", 5)).await.unwrap();
                comprobar(&log, &["5", "7", "5", "recuperada"]);
                h.abort();
            }
        }

        #[tokio::test]
        async fn ioc_sin_llenado_no_es_una_duda_de_palanca() {
            let expirada = ack_para("{COID}", "BTCUSDT", "BUY", "EXPIRED", "0.010", "0");
            let (base, log, h) = servidor(vec![confirmacion(5), expirada, orden()])
                .await
                .unwrap();
            let ex = ejecutor(&base, true);
            let _canal = abrir(&ex);
            let e = dispatch_entry(&ex, &pedido("expira", 5)).await.unwrap_err();
            assert!(e.starts_with("IOC_UNFILLED"));
            dispatch_entry(&ex, &pedido("sigue", 5)).await.unwrap();
            comprobar(&log, &["5", "expira", "sigue"]);
            h.abort();
        }

        #[tokio::test]
        async fn eco_del_cambio_en_curso_requiere_el_http_y_un_aviso_posterior_invalida() {
            use quantum_arena::dimensionable::{fijar_barrera_de_compromiso, FronteraDeEnvio};
            let (base, log, h) = servidor(vec![confirmacion(2), confirmacion(2)])
                .await
                .unwrap();
            let ex = ejecutor(&base, true);
            let canal = Arc::new(abrir(&ex));
            let eco = canal.clone();
            fijar_barrera_de_compromiso(Some(Box::new(move || eco.dispatch(BAJADA))));
            let frontera = FronteraDeEnvio::nueva();
            let mut cambio = std::pin::pin!(ex.set_leverage("BTCUSDT", 2));
            let resultado = std::future::poll_fn(|cx| {
                frontera.paso(&|| Ok(()), || {
                    std::future::Future::poll(cambio.as_mut(), cx)
                })
            })
            .await;
            fijar_barrera_de_compromiso(None);
            resultado.unwrap();
            ex.set_leverage("BTCUSDT", 2).await.unwrap();
            comprobar(&log, &["2"]);
            // Otro aviso con la misma no cambia nada. Con otra, hay que volver a pedirla
            canal.dispatch(BAJADA);
            ex.set_leverage("BTCUSDT", 2).await.unwrap();
            comprobar(&log, &["2"]);
            canal.dispatch(br#"{"e":"ACCOUNT_CONFIG_UPDATE","ac":{"s":"BTCUSDT","l":3}}"#);
            ex.set_leverage("BTCUSDT", 2).await.unwrap();
            comprobar(&log, &["2", "2"]);
            h.abort();
        }

        #[tokio::test]
        async fn una_orden_ambigua_tambien_invalida() {
            let (base, log, h) = servidor(vec![confirmacion(5), ambigua(), confirmacion(5)])
                .await
                .unwrap();
            let ex = ejecutor(&base, true);
            let _canal = abrir(&ex);
            let e = dispatch_entry(&ex, &pedido("duda", 5)).await.unwrap_err();
            assert!(e.starts_with("AMBIGUOUS"));
            ex.set_leverage("BTCUSDT", 5).await.unwrap();
            comprobar(&log, &["5", "duda", "5"]);
            h.abort();
        }

        #[tokio::test]
        async fn dos_lados_simultaneos_comparten_turno_por_contrato() {
            for segunda in [5, 7] {
                let mut respuestas = vec![confirmacion(5), orden()];
                if segunda == 7 {
                    respuestas.push(confirmacion(7));
                }
                respuestas.push(llenada("SELL", "0.010"));
                let (base, log, h) = servidor(respuestas).await.unwrap();
                let ex = ejecutor(&base, true);
                let _canal = abrir(&ex);
                let a = pedido("larga", 5);
                let b = EntryRequest {
                    is_long: false,
                    ..pedido("corta", segunda)
                };
                let (uno, dos) =
                    tokio::join!(biased; dispatch_entry(&ex, &a), dispatch_entry(&ex, &b));
                uno.unwrap();
                dos.unwrap();
                if segunda == 5 {
                    comprobar(&log, &["5", "larga", "corta"]);
                } else {
                    comprobar(&log, &["5", "larga", "7", "corta"]);
                }
                h.abort();
            }
        }

        #[tokio::test]
        async fn una_respuesta_en_vuelo_no_resucita_la_palanca_revocada() {
            use quantum_arena::dimensionable::{fijar_barrera_de_compromiso, FronteraDeEnvio};
            let (base, log, h) = servidor(vec![confirmacion(5), confirmacion(5), orden()])
                .await
                .unwrap();
            let ex = ejecutor(&base, true);
            let canal = abrir(&ex);
            fijar_barrera_de_compromiso(Some(Box::new(move || canal.dispatch(BAJADA))));
            let frontera = FronteraDeEnvio::nueva();
            let p = pedido("retenida", 5);
            let mut envio = std::pin::pin!(dispatch_entry(&ex, &p));
            let resultado = std::future::poll_fn(|cx| {
                frontera.paso(&|| Ok(()), || std::future::Future::poll(envio.as_mut(), cx))
            })
            .await;
            fijar_barrera_de_compromiso(None);
            assert!(resultado.is_err());
            comprobar(&log, &["5"]);
            assert!(ex.registry().active_orders().is_empty());
            dispatch_entry(&ex, &pedido("nueva", 5)).await.unwrap();
            comprobar(&log, &["5", "5", "nueva"]);
            h.abort();
        }
    }

    fn inexistente() -> String {
        respuesta(
            "400 Bad Request",
            "Content-Type: application/json\r\n",
            r#"{"code":-2013,"msg":"Order does not exist."}"#,
        )
    }

    fn rechazo_2022() -> String {
        respuesta(
            "400 Bad Request",
            "Content-Type: application/json\r\n",
            r#"{"code":-2022,"msg":"ReduceOnly Order is rejected."}"#,
        )
    }

    pub(super) fn purgada() -> String {
        ok(r#"{"code":200,"msg":"The operation of cancel all open order is done."}"#)
    }

    /// El ejecutor de las pruebas, con sus rutas sobre `base`, el modo
    /// registrado `hedge` y el filtro de BTCUSDT en caché (paso 0.001).
    pub(super) fn ejecutor(base: &str, hedge: bool) -> OrderExecutor {
        let mut ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.client = ex.client.clone().con_base_de_prueba(base);
        ex.is_hedge_mode.store(hedge, Ordering::SeqCst);
        let mut filtros = std::collections::HashMap::new();
        filtros.insert(
            "BTCUSDT".to_string(),
            SymbolFilter {
                step_size: 0.001,
                tick_size: 0.1,
                min_qty: 0.001,
                min_notional: 5.0,
                ..Default::default()
            },
        );
        ex.symbol_filters.store(Arc::new(filtros));
        ex
    }

    // La lista de prueba es local al hilo. El runtime se queda en ese hilo y usa
    // el mismo servidor HTTP local que las pruebas de cierre de emergencia.
    fn probar_reparto(prueba: impl std::future::Future<Output = ()>) {
        crate::reparto::con_lista_prueba(&["BTCUSDT"], || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime")
                .block_on(prueba);
        });
    }

    #[test]
    fn reparto_arranque_con_55_posiciones_de_seis() {
        probar_reparto(async {
            let cartera = (0..55)
                .map(|i| {
                    serde_json::json!({
                        "symbol": format!("C{i}USDT"), "positionSide": "LONG", "positionAmt": "1",
                        "entryPrice": "10", "leverage": "1", "updateTime": 123
                    })
                })
                .collect::<Vec<_>>();
            let foto = serde_json::to_string(&cartera).unwrap();
            let (base, _, h) = servidor(vec![ok(&foto), ok(&foto), ok(&foto)])
                .await
                .unwrap();
            let ex = ejecutor(&base, true);
            assert!(ex.fetch_open_positions().await.unwrap().is_empty());
            assert!(ex.fetch_position_risk().await.unwrap().is_empty());
            assert!(ex.posiciones_vigilante().await.unwrap().is_empty());
            h.abort();
        });
    }

    #[test]
    fn reparto_kill_cierra_y_purga_solo_lo_propio() {
        probar_reparto(async {
            let inicio = ok(concat!(
                r#"[{"symbol":"ETHUSDT","positionSide":"SHORT","positionAmt":"-1"},"#,
                r#"{"symbol":"BTCUSDT","positionSide":"LONG","positionAmt":"0.010"}]"#
            ));
            let wires = vec![
                modo(true),
                inicio,
                llenada("SELL", "0.010"),
                purgada(),
                purgada(),
                ok(r#"[{"symbol":"ETHUSDT","orderId":7,"status":"NEW"}]"#),
                ok(r#"[{"symbol":"ETHUSDT","algoId":8,"algoStatus":"NEW"}]"#),
                ok(r#"[{"symbol":"ETHUSDT","positionSide":"SHORT","positionAmt":"-1"}]"#),
            ];
            let (r, peticiones) = aplanar_con(wires, true, true).await;
            assert_eq!(r, Some(Ok((2, 1))));
            assert_eq!(peticiones.len(), 8);
            assert!(peticiones[2].starts_with("POST ") && peticiones[2].contains("side=SELL"));
            assert!(peticiones[3..5].iter().all(|p| p.starts_with("DELETE ")));
            assert!(peticiones[2..5]
                .iter()
                .all(|p| p.contains("symbol=BTCUSDT&")));
            assert!(peticiones.iter().all(|p| !p.contains("ETHUSDT")));
        });
    }

    #[test]
    fn reparto_ordenes_normales_y_condicionales_mezcladas() {
        probar_reparto(async {
            let wires = vec![
                ok(r#"[{"symbol":"ETHUSDT","orderId":1},{"symbol":"BTCUSDT","orderId":2}]"#),
                ok(r#"[{"symbol":"BTCUSDT","algoId":3},{"symbol":"ETHUSDT","algoId":4}]"#),
                ok(r#"[{"algoId":5}]"#),
                ok(r#"[{"symbol":"ETHUSDT","orderId":6}]"#),
            ];
            let (base, _, h) = servidor(wires).await.unwrap();
            let ex = ejecutor(&base, true);
            let regulares = ex.fetch_all_open_orders().await.unwrap();
            let algo = ex.fetch_all_open_algo_orders().await.unwrap();
            assert_eq!((regulares.len(), regulares[0].order_id), (1, 2));
            assert_eq!((algo.len(), algo[0].algo_id), (1, 3));
            assert!(ex.fetch_all_open_algo_orders().await.is_err());
            assert!(ex.fetch_open_orders("BTCUSDT").await.is_err());
            h.abort();
        });
    }

    #[test]
    fn reparto_bloquea_envios_directos_antes_de_la_red() {
        probar_reparto(async {
            let (base, log, h) = servidor(vec![ok("{}")]).await.unwrap();
            let ex = ejecutor(&base, true);
            let s = "ETHUSDT";
            for r in [
                ex.execute_raw_qty(s, true, 1.0, 0.001).await,
                ex.execute_reduce_only_market(s, false, 1.0, 0.001).await,
                ex.set_leverage(s, 5).await,
                ex.cancel_order(s, "ajena").await,
                ex.cancel_algo_order_ids(s, 8, "").await,
                ex.cancel_all_symbol_orders(s).await,
                ex.cancel_position_oco_orders(s, true).await.map(|_| ()),
            ] {
                assert!(matches!(r, Err(e) if e.starts_with("REPARTO:")));
            }
            h.abort();
            assert!(log.lock().unwrap().is_empty());
            assert!(ex.registry().active_orders().is_empty());
        });
    }

    #[test]
    fn reparto_modo_global_solo_se_consulta() {
        probar_reparto(async {
            let (base, log, h) = servidor(vec![modo(false), modo(true), ok("{}")])
                .await
                .unwrap();
            let ex = ejecutor(&base, true);
            assert!(ex.ensure_hedge_mode().await.is_err());
            assert_eq!(ex.ensure_hedge_mode().await, Ok(false));
            assert!(ex.flatten_all_positions().await.is_err());
            h.abort();
            let peticiones = log.lock().unwrap();
            assert_eq!(peticiones.len(), 3);
            assert!(peticiones
                .iter()
                .all(|p| p.starts_with("GET /fapi/v1/positionSide/dual?")));
        });
    }

    #[test]
    fn reparto_rechazo_de_modo_no_reintenta_en_one_way() {
        probar_reparto(async {
            let rechazo = respuesta(
                "400 Bad Request",
                "Content-Type: application/json\r\n",
                r#"{"code":-4061,"msg":"position side"}"#,
            );
            let wires = vec![modo(true), filas(&[("LONG", "0.010")]), rechazo, purgada()];
            let (resultado, peticiones) = aplanar(wires, true).await;
            assert!(matches!(resultado, Some(Err(e)) if e.starts_with("REPARTO:")));
            assert_eq!(peticiones.len(), 3);
            assert!(peticiones[2].contains("positionSide=LONG"));
        });
    }

    #[tokio::test]
    async fn retirada_dos_horas_veta_el_alta_sin_otro_get() {
        let s = "CONTRATODOSHUSDT";
        let info = serde_json::json!({"symbols":[{
            "symbol":s, "deliveryDate":current_timestamp_ms() + 7_200_000,
            "filters":[{"filterType":"LOT_SIZE","stepSize":"0.001"},
                       {"filterType":"PRICE_FILTER","tickSize":"0.1"}]
        }]});
        let (base, peticiones, h) = servidor(vec![ok(&info.to_string()), ok("{}")])
            .await
            .unwrap();
        let ex = ejecutor(&base, true);
        let filtro = ex.get_symbol_filter(s).await.unwrap();
        let r = ex.execute_raw_qty(s, true, 1.0, filtro.step_size).await;
        h.abort();
        assert!(matches!(r, Err(e) if e.starts_with("OMS_ENTRY_WITHHELD:")));
        assert!(ex.registry().active_orders().is_empty());
        let log = peticiones.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(log[0].starts_with("GET /fapi/v1/exchangeInfo"));
    }

    /// La fecha llega con los filtros, a mitad de la propia orden: no sale.
    #[tokio::test]
    async fn retirada_que_se_conoce_a_mitad_de_la_orden() {
        let s = "CONTRATOFRIOUSDT";
        let info = serde_json::json!({"symbols":[{
            "symbol":s, "deliveryDate":current_timestamp_ms() + 7_200_000,
            "filters":[{"filterType":"LOT_SIZE","stepSize":"0.001"},
                       {"filterType":"PRICE_FILTER","tickSize":"0.1"}]
        }]});
        let palanca = ok(r#"{"symbol":"CONTRATOFRIOUSDT","leverage":1}"#);
        let (base, peticiones, h) = servidor(vec![palanca, ok(&info.to_string()), ok("{}")])
            .await
            .unwrap();
        let ex = ejecutor(&base, true);
        let canal = crate::UserDataStreamer::new(ex.client().clone(), ex.registry());
        canal.primer_socket_abierto();
        ex.set_leverage(s, 1).await.unwrap();
        let orden = ValidatedOrder {
            signal: SignalType::Long,
            volume_usd: 100.0,
            leverage: 1.0,
            maker_only: false,
            tp_target: 0.0,
            sl_target: 0.0,
            fee_buffer_multiplier: 1.0,
            tau_ms: 60_000.0,
        };
        let r = ex.execute_order(&orden, s, 100.0, 0.001).await;
        h.abort();
        assert!(
            matches!(&r, Err(e) if e.starts_with("OMS_ENTRY_WITHHELD:")),
            "{r:?}"
        );
        assert!(ex.registry().active_orders().is_empty());
        let log = peticiones.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert!(log[0].starts_with("POST /fapi/v1/leverage?"));
        assert!(log[1].starts_with("GET /fapi/v1/exchangeInfo"));
    }

    #[test]
    fn retirada_un_filtro_incompleto_no_pierde_su_fecha() {
        let ex = ejecutor("http://127.0.0.1:1", true);
        let info = r#"{"symbols":[
            {"symbol":"SOLOFECHAUSDT","deliveryDate":456,"filters":[]},
            {"symbol":"SOLOPASOUSDT","filters":[
                {"filterType":"LOT_SIZE","stepSize":"0.01"},
                {"filterType":"PRICE_FILTER","tickSize":"0.001"}]}
        ]}"#;
        assert_eq!(ex.filtros_de_exchange_info(info).unwrap().len(), 1);
        assert!(ex.validar_entrada_por_retirada("SOLOFECHAUSDT").is_err());
        assert!(ex.validar_entrada_por_retirada("SOLOPASOUSDT").is_ok());
    }

    const OBJETIVO: &str = r#"{"symbol":"BTCUSDT","orderId":8,"clientOrderId":"wdTP_GTX_1234567890123456","type":"LIMIT","timeInForce":"GTX","reduceOnly":true,"positionSide":"BOTH","side":"SELL","price":"60000.1","origQty":"0.010","executedQty":"0.004","status":"PARTIALLY_FILLED"}"#;

    fn parcial(posicion: &str) -> String {
        OBJETIVO
            .replace("BOTH", posicion)
            .replace("SELL", if posicion == "SHORT" { "BUY" } else { "SELL" })
            .replace("true", if posicion == "BOTH" { "true" } else { "false" })
    }

    fn aceptada(posicion: &str, cantidad: &str, precio: &str) -> String {
        ok(&parcial(posicion)
            .replace("wdTP_GTX_1234567890123456", "{COID}")
            .replace("PARTIALLY_FILLED", "NEW")
            .replace("0.004", "0.000")
            .replace("0.010", cantidad)
            .replace("60000.1", precio))
    }

    fn pierna(posicion: &str, tipo: &str, cantidad: &str) -> String {
        let lado = if posicion == "SHORT" { "BUY" } else { "SELL" };
        format!(
            r#"{{"symbol":"BTCUSDT","algoStatus":"NEW","positionSide":"{posicion}","side":"{lado}","orderType":"{tipo}","quantity":"{cantidad}"}}"#
        )
    }

    fn stop_total(posicion: &str) -> String {
        pierna(posicion, "STOP_MARKET", "0").replace('}', r#","closePosition":true}"#)
    }

    fn foto(posicion: &str, saldo: &str, ordenes: &str) -> Vec<String> {
        let mut stop = stop_total(posicion);
        if saldo.starts_with('-') {
            stop = stop.replace("SELL", "BUY");
        }
        vec![
            ok(&format!("[{ordenes}]")),
            ok(&format!("[{stop}]")),
            filas(&[(posicion, saldo)]),
        ]
    }

    async fn probar_par(
        paciente: bool,
        hedge: bool,
        largo: bool,
        respuestas: Vec<String>,
    ) -> (bool, Vec<String>) {
        let (base, notas, tarea) = servidor(respuestas).await.unwrap();
        let mut ex = ejecutor(&base, hedge);
        ex.objetivo_paciente = paciente;
        let stop = if largo { 58999.99 } else { 61000.01 };
        let envio =
            ex.execute_oco_order("BTCUSDT", largo, 0.010, 60000.01, stop, 0.001, 0.1, "par");
        let resultado = tokio::time::timeout(std::time::Duration::from_secs(10), envio)
            .await
            .unwrap();
        tarea.abort();
        let peticiones = notas.lock().unwrap().clone();
        (resultado.is_ok(), peticiones)
    }

    #[tokio::test]
    async fn f2_dos_rechazos_del_objetivo_conservan_el_stop() {
        let (base, notas, tarea) =
            servidor_por_ruta("type=TAKE_PROFIT_MARKET", rechazo_2022(), ok("{}")).await;
        let mut ex = ejecutor(&base, false);
        ex.objetivo_paciente = false;
        let resultado = ex
            .execute_oco_order("BTCUSDT", true, 0.005, 101.0, 99.0, 0.001, 0.1, "f2")
            .await;
        tarea.abort();
        let peticiones = notas.lock().unwrap();
        let veces = |tipo: &str| peticiones.iter().filter(|p| p.contains(tipo)).count();
        assert_eq!(veces("type=STOP_MARKET"), 1);
        assert_eq!(veces("type=TAKE_PROFIT_MARKET"), 2);
        assert_eq!(veces("DELETE "), 0, "se retiró la protección viva");
        assert!(
            resultado.is_ok(),
            "el host repetiría todo el par: {resultado:?}"
        );
    }

    async fn conciliar(
        hedge: bool,
        precio: f64,
        mut respuestas: Vec<String>,
    ) -> (Result<f64, String>, Vec<String>) {
        respuestas.push(ok("{}")); // Delata una petición de más.
        let (base, notas, tarea) = servidor(respuestas).await.unwrap();
        let mut ex = ejecutor(&base, hedge);
        ex.objetivo_paciente = true;
        let filtro = ex.get_symbol_filter("BTCUSDT").await.unwrap();
        let envio = ex.conciliar_objetivo("BTCUSDT", true, 0.010, precio, filtro);
        let resultado = tokio::time::timeout(std::time::Duration::from_secs(10), envio)
            .await
            .unwrap();
        tarea.abort();
        let peticiones = notas.lock().unwrap().clone();
        (resultado, peticiones)
    }

    #[tokio::test]
    async fn paciente_exige_reduce_only_en_el_post_real_y_stop_primero() {
        for (largo, saldo, lado, precio) in [
            (true, "0.010", "SELL", "60000.1"),
            (false, "-0.010", "BUY", "60000.0"),
        ] {
            let mut r = vec![ok("{}")];
            r.extend(foto("BOTH", saldo, ""));
            r.push(aceptada("BOTH", "0.010", precio).replace("SELL", lado));
            let (bien, p) = probar_par(true, false, largo, r).await;
            assert!(bien);
            assert_eq!(p.len(), 5);
            assert!(p[0].contains("type=STOP_MARKET&closePosition=true&triggerPrice="));
            assert!(!p[0].contains("quantity=") && !p[0].contains("reduceOnly="));
            assert!(p[0].contains(&format!("side={lado}&algoType=CONDITIONAL")));
            assert!(p[4].starts_with(&format!("POST /fapi/v1/order?symbol=BTCUSDT&side={lado}&")));
            assert!(p[4].split('&').any(|par| par == "reduceOnly=true"));
            assert!(!p[4].contains("positionSide="));
            assert!(p[4].contains(&format!("type=LIMIT&timeInForce=GTX&quantity=0.010&price={precio}&newClientOrderId=wdTP_GTX_")));
            assert!(!p[4].contains("triggerPrice"));
        }
    }

    #[tokio::test]
    async fn paciente_hedge_nunca_abre_en_el_post_real() {
        for (largo, posicion, saldo, cierre, precio) in [
            (
                true,
                "LONG",
                "0.010",
                ["side=SELL", "positionSide=LONG"],
                "60000.1",
            ),
            (
                false,
                "SHORT",
                "-0.010",
                ["side=BUY", "positionSide=SHORT"],
                "60000.0",
            ),
        ] {
            let mut r = vec![ok("{}")];
            r.extend(foto(posicion, saldo, ""));
            r.push(aceptada(posicion, "0.010", precio));
            r.push(ok("{}"));
            let (bien, p) = probar_par(true, true, largo, r).await;
            assert!(bien);
            assert_eq!(p.len(), 5);
            assert!(p[0].contains("type=STOP_MARKET&closePosition=true&triggerPrice="));
            assert!(!p[0].contains("quantity="));
            assert!(p[4].starts_with("POST /fapi/v1/order?"));
            assert!(p[4].contains(&format!(
                "type=LIMIT&timeInForce=GTX&quantity=0.010&price={precio}&"
            )));
            for post in [&p[0], &p[4]] {
                let campos: Vec<_> = post
                    .split('&')
                    .filter(|s| {
                        s.starts_with("side=")
                            || s.starts_with("positionSide=")
                            || s.starts_with("reduceOnly=")
                    })
                    .collect();
                assert_eq!(campos, cierre);
            }
        }
    }

    #[tokio::test]
    async fn paciente_sin_stop_no_hay_objetivo() {
        let (bien, p) = probar_par(
            true,
            true,
            true,
            vec![rechazo_2022(), ok("[]"), rechazo_2022(), ok("{}")],
        )
        .await;
        assert!(!bien);
        assert_eq!(p.len(), 3);
        assert!(p[1].starts_with("GET /fapi/v1/openAlgoOrders?"));
        assert!([&p[0], &p[2]]
            .iter()
            .all(|l| l.contains("type=STOP_MARKET") && l.contains("clientAlgoId=par_SL")));
    }

    #[tokio::test]
    async fn paciente_segunda_entrada_vale_el_cierre_total_que_ya_hay() {
        let otro = respuesta(
            "400 Bad Request",
            "",
            r#"{"code":-4130,"msg":"An open stop or take profit order with GTE and closePosition in the direction is existing."}"#,
        );
        for (posicion, vale) in [("LONG", true), ("SHORT", false)] {
            let mut r = vec![otro.clone(), ok(&format!("[{}]", stop_total(posicion)))];
            if vale {
                r.extend(foto("LONG", "0.010", ""));
                r.push(aceptada("LONG", "0.010", "60000.1"));
            } else {
                r.push(otro.clone());
            }
            r.push(ok("{}"));
            let (bien, p) = probar_par(true, true, true, r).await;
            assert_eq!(bien, vale, "el stop de la otra pierna no cubre ésta");
            let stops = p.iter().filter(|l| l.contains("type=STOP_MARKET")).count();
            assert_eq!(stops, if vale { 1 } else { 2 });
            assert_eq!(p.iter().any(|l| l.contains("timeInForce=GTX")), vale);
        }
    }

    /// La lectura que lo comprobaba falla: vale lo que dice el rechazo, y nadie cierra la entrada.
    #[tokio::test]
    async fn paciente_sin_lectura_vale_el_rechazo_de_cierre_total_repetido() {
        let otro = respuesta(
            "400 Bad Request",
            "",
            r#"{"code":-4130,"msg":"An open stop or take profit order with GTE and closePosition in the direction is existing."}"#,
        );
        let caida = respuesta("400 Bad Request", "", r#"{"code":-1000,"msg":"x"}"#);
        let mut r = vec![otro.clone(), caida.clone(), caida, otro]; // la lectura se repite una vez
        r.extend(foto("LONG", "0.010", ""));
        r.push(aceptada("LONG", "0.010", "60000.1"));
        r.push(ok("{}"));
        let (bien, p) = probar_par(true, true, true, r).await;
        assert!(bien);
        assert!(p[1].starts_with("GET /fapi/v1/openAlgoOrders?"));
        assert!(p.iter().any(|l| l.contains("timeInForce=GTX")));
    }

    fn cruce() -> String {
        respuesta(
            "400 Bad Request",
            "",
            r#"{"code":-5022,"msg":"GTX_ORDER_REJECT"}"#,
        )
    }

    fn acuse_ioc(posicion: &str, estado: &str, ejecutada: &str) -> String {
        aceptada(posicion, "0.010", "60000.1")
            .replace("GTX", "IOC")
            .replace("NEW", estado)
            .replace("0.000", ejecutada)
    }

    #[tokio::test]
    async fn paciente_cruce_no_revierte_stop_ni_persigue_el_precio() {
        let mut r = vec![ok("{}")];
        r.extend(foto("LONG", "0.010", ""));
        r.push(cruce());
        r.push(acuse_ioc("LONG", "FILLED", "0.010"));
        r.push(ok("{}"));
        let (bien, p) = probar_par(true, true, true, r).await;
        assert!(bien);
        assert_eq!(p.len(), 6);
        assert!(p[4].contains("timeInForce=GTX"));
        assert!(p[5].contains(
            "side=SELL&positionSide=LONG&type=LIMIT&timeInForce=IOC&quantity=0.010&price=60000.1&"
        ));
        assert!(p[5].contains("newClientOrderId=wdTP_GTX_"));
        assert!(p[5].contains("_IOC&newOrderRespType=RESULT&"));
        assert!(!p.iter().any(|l| l.contains("&type=MARKET")));
        assert!(!p[5].contains("reduceOnly="));
    }

    #[tokio::test]
    async fn paciente_parcial_no_admite_stop_fijo_de_entrada() {
        let mut r = foto("BOTH", "0.006", OBJETIVO);
        let fijo = pierna("BOTH", "STOP_MARKET", "0.010");
        r[1] = ok(&format!("[{fijo}]"));
        let (resultado, p) = conciliar(false, 60000.01, r).await;
        assert!(resultado.is_err(), "0.010 de stop fijo sobre 0.006");
        assert_eq!(p.len(), 3);
        assert!(p.iter().all(|l| l.starts_with("GET ")));
    }

    #[tokio::test]
    async fn paciente_cierre_manual_de_la_mitad_conserva_el_stop() {
        let entera = parcial("LONG")
            .replace("0.004", "0.000")
            .replace("PARTIALLY_FILLED", "NEW");
        // El exceso se confirma con otra lectura antes de quitar nada.
        let mut r = foto("LONG", "0.005", &entera);
        r.extend(foto("LONG", "0.005", &entera));
        r.push(purgada());
        r.extend(foto("LONG", "0.005", ""));
        r.push(aceptada("LONG", "0.005", "60000.1"));
        let (resultado, p) = conciliar(true, 60000.01, r).await;
        assert_eq!(resultado, Ok(0.0));
        assert_eq!(p.len(), 11);
        assert!(p[6].starts_with("DELETE /fapi/v1/order?"));
        assert!(p[10].contains("timeInForce=GTX&quantity=0.005&"));
    }

    /// 0,010 en el libro. Se llenan 0,004 después de leer las órdenes y antes de leer la posición.
    #[tokio::test]
    async fn paciente_un_trozo_entre_las_dos_lecturas_no_quita_el_objetivo() {
        let entera = parcial("LONG")
            .replace("0.004", "0.000")
            .replace("PARTIALLY_FILLED", "NEW");
        let mut r = foto("LONG", "0.006", &entera);
        r.extend(foto("LONG", "0.006", &parcial("LONG")));
        let (resultado, p) = conciliar(true, 60000.01, r).await;
        assert_eq!(resultado, Ok(0.0));
        assert_eq!(p.len(), 6);
        assert!(p.iter().all(|l| l.starts_with("GET ")));
    }

    /// Dos lecturas que no dicen lo mismo de la misma orden no confirman nada: se deja para otra vuelta.
    #[tokio::test]
    async fn paciente_dos_excesos_distintos_no_quitan_ningun_objetivo() {
        let entera = parcial("LONG")
            .replace("0.004", "0.000")
            .replace("PARTIALLY_FILLED", "NEW");
        let otra = entera
            .replace("\"orderId\":8", "\"orderId\":9")
            .replace("1234567890123456", "1234567890123457")
            .replace("0.010", "0.006");
        // Con una orden, dos trozos seguidos. Con dos, se llena entera la primera y luego parte de la otra.
        for (antes, despues) in [
            (entera.clone(), parcial("LONG")),
            (format!("{entera},{otra}"), otra),
        ] {
            let mut r = foto("LONG", "0.006", &antes);
            r.extend(foto("LONG", "0.004", &despues));
            let (resultado, p) = conciliar(true, 60000.01, r).await;
            assert!(resultado.is_err());
            assert_eq!(p.len(), 6);
            assert!(p.iter().all(|l| l.starts_with("GET ")), "{p:?}");
        }
    }

    /// Dos objetivos de 0,006 sobre 0,010, y cada lectura los trae en otro orden: sobra siempre el último.
    #[tokio::test]
    async fn paciente_un_exceso_se_quita_aunque_cambie_el_orden_de_la_lista() {
        let uno = parcial("LONG")
            .replace("0.004", "0.000")
            .replace("PARTIALLY_FILLED", "NEW")
            .replace("0.010", "0.006");
        let otro = uno
            .replace("\"orderId\":8", "\"orderId\":9")
            .replace("1234567890123456", "1234567890123457");
        let mut r = foto("LONG", "0.010", &format!("{uno},{otro}"));
        r.extend(foto("LONG", "0.010", &format!("{otro},{uno}")));
        r.push(purgada());
        r.extend(foto("LONG", "0.010", &uno));
        r.push(aceptada("LONG", "0.004", "60000.1"));
        let (resultado, p) = conciliar(true, 60000.01, r).await;
        assert_eq!(resultado, Ok(0.0));
        assert_eq!(p.len(), 11);
        assert!(p[6].starts_with("DELETE /fapi/v1/order?") && p[6].contains("1234567890123457"));
        assert!(p[10].contains("timeInForce=GTX&quantity=0.004&"));
    }

    #[test]
    fn paciente_stop_total_cubre_exactamente_el_saldo_una_vez() {
        for (hedge, posicion) in [(false, "BOTH"), (true, "LONG"), (true, "SHORT")] {
            let largo = posicion != "SHORT";
            let total = stop_total(posicion);
            let fijo = pierna(posicion, "STOP_MARKET", "0.010");
            let piernas: Vec<crate::order_types::OpenAlgoOrder> =
                serde_json::from_str(&format!("[{fijo},{total},{total}]")).unwrap();
            for saldo in [0.010, 0.006, 0.005, 0.0] {
                let cobertura = |n: usize, lado| {
                    cobertura_stop_paciente(&piernas[..n], "BTCUSDT", lado, hedge, saldo)
                };
                assert_eq!(cobertura(3, largo), saldo);
                assert_eq!(cobertura(1, largo), 0.0);
                assert_eq!(cobertura(3, !largo), 0.0);
            }
        }
    }

    #[tokio::test]
    async fn una_caida_no_es_un_menos_2013() {
        let (base, _, tarea) = servidor(vec![inexistente(), ambigua()]).await.unwrap();
        let ex = ejecutor(&base, false);
        assert!(ex.meta_inexistente("BTCUSDT", "wdTP_GTX_7").await);
        assert!(!ex.meta_inexistente("BTCUSDT", "wdTP_GTX_7").await);
        tarea.abort();
    }

    #[tokio::test]
    async fn tratos_de_una_meta_tras_un_corte() {
        let (base, notas, tarea) = servidor(vec![ambigua(), ok("[]")]).await.unwrap();
        let mut ex = ejecutor(&base, false);
        ex.objetivo_paciente = false;
        assert!(ex.tratos_meta("BTCUSDT", 7).await.is_err());
        ex.objetivo_paciente = true;
        assert!(ex.tratos_meta("BTCUSDT", 7).await.is_err());
        assert_eq!(ex.tratos_meta("BTCUSDT", 7).await.unwrap(), "[]");
        tarea.abort();
        let peticiones = notas.lock().unwrap();
        assert_eq!(peticiones.len(), 2);
        assert!(peticiones[1].starts_with("GET /fapi/v1/userTrades?symbol=BTCUSDT&orderId=7&"));
    }

    #[tokio::test]
    async fn parada_ajustada_con_acuse_perdido_consulta_su_identidad() {
        let parada = r#"[{"symbol":"BTCUSDT","clientAlgoId":"CONT_oco_7_SL","algoStatus":"NEW","positionSide":"BOTH","side":"SELL","orderType":"STOP_MARKET","workingType":"MARK_PRICE","reduceOnly":true,"quantity":"0.006","triggerPrice":"58000"}]"#;
        let duplicada = respuesta("400 Bad Request", "", r#"{"code":-4116,"msg":"duplicada"}"#);
        let (base, notas, tarea) =
            servidor(vec![ambigua(), ok("[]"), ambigua(), ok(parada), duplicada])
                .await
                .unwrap();
        let mut ex = ejecutor(&base, false);
        ex.objetivo_paciente = false;
        let poner = |id: &'static str, precio| {
            ex.place_algo_leg(
                "BTCUSDT",
                true,
                "STOP_MARKET",
                0.006,
                precio,
                0.001,
                0.1,
                id,
                true,
                false,
            )
        };
        assert!(poner("CONT_oco_7_SL", 58000.0).await.is_err());
        assert!(poner("CONT_oco_7_SL", 58000.1).await.is_ok());
        assert!(poner("CONT_oco_7_SL", 58000.1).await.is_ok());
        tarea.abort();
        let p = notas.lock().unwrap();
        assert!(p[1].starts_with("GET /fapi/v1/openAlgoOrders?"));
        assert!(p[3].starts_with("GET /fapi/v1/openAlgoOrders?"));
        assert!(p[2].contains("triggerPrice=58000.1&"));
    }

    #[tokio::test]
    async fn paciente_reponer_stop_respeta_el_modo_y_el_precio() {
        // El único stop es de cierre total, dispare con lo que dispare. Sólo el refuerzo lleva cantidad.
        for (paciente, saldo, marca, refuerzo, campo) in [
            (false, 0.006, false, false, "quantity=0.006"),
            (true, 0.006, false, false, "closePosition=true"),
            (true, 0.0007, false, false, "closePosition=true"),
            (true, 0.006, true, false, "closePosition=true"),
            (true, 0.006, true, true, "quantity=0.006"),
        ] {
            let (base, notas, tarea) = servidor(vec![ok("{}")]).await.unwrap();
            let mut ex = ejecutor(&base, false);
            ex.objetivo_paciente = paciente;
            ex.place_algo_leg(
                "BTCUSDT",
                true,
                "STOP_MARKET",
                saldo,
                58000.01,
                0.001,
                0.1,
                "wdSL_1_1",
                marca,
                refuerzo,
            )
            .await
            .unwrap();
            tarea.abort();
            let p = notas.lock().unwrap();
            let con_marca = if marca { "workingType=MARK_PRICE&" } else { "" };
            assert!(p[0].contains(&format!(
                "type=STOP_MARKET&{campo}&triggerPrice=58000.0&{con_marca}clientAlgoId=wdSL_1_1&"
            )));
            let con_cantidad = campo.starts_with("quantity");
            assert_eq!(p[0].contains("reduceOnly=true"), con_cantidad);
            assert_eq!(p[0].contains("quantity="), con_cantidad);
        }
    }

    #[tokio::test]
    async fn paciente_tras_ioc_vacia_vuelve_a_gtx_con_saldo_fresco() {
        let mut r = foto("BOTH", "0.010", "");
        r.extend([cruce(), acuse_ioc("BOTH", "EXPIRED", "0.000")]);
        r.extend(foto("BOTH", "0.006", ""));
        r.push(aceptada("BOTH", "0.006", "60000.1"));
        let (base, notas, tarea) = servidor(r).await.unwrap();
        let mut ex = ejecutor(&base, false);
        ex.objetivo_paciente = true;
        let filtro = ex.get_symbol_filter("BTCUSDT").await.unwrap();
        let vuelta = || ex.conciliar_objetivo("BTCUSDT", true, 0.010, 60000.01, filtro);
        assert_eq!(vuelta().await, Ok(0.010));
        assert_eq!(vuelta().await, Ok(0.0));
        tarea.abort();
        let p = notas.lock().unwrap();
        assert_eq!(p.len(), 9);
        assert!(p[4].contains("timeInForce=IOC"));
        assert!(p[7].contains("positionRisk?"));
        assert!(p[8].contains("timeInForce=GTX&quantity=0.006&"));
    }

    #[tokio::test]
    async fn paciente_ioc_one_way_solo_descuenta_lo_ejecutado() {
        for (estado, ejecutada, hueco) in [
            ("FILLED", "0.010", 0.0),
            ("EXPIRED", "0.004", 0.006),
            ("EXPIRED", "0.000", 0.010),
        ] {
            let mut r = foto("BOTH", "0.010", "");
            r.extend([cruce(), acuse_ioc("BOTH", estado, ejecutada)]);
            let (resultado, p) = conciliar(false, 60000.01, r).await;
            assert_eq!(resultado, Ok(hueco));
            assert_eq!(p.len(), 5);
            assert!(p[3].contains("timeInForce=GTX&quantity=0.010&price=60000.1&"));
            assert!(p[4].contains("side=SELL&reduceOnly=true&type=LIMIT&timeInForce=IOC&quantity=0.010&price=60000.1&"));
            assert!(!p[4].contains("positionSide="));
        }
    }

    #[tokio::test]
    async fn paciente_ioc_cierra_el_corto_sin_invertirlo() {
        for (hedge, posicion, campo) in [
            (false, "BOTH", "reduceOnly=true"),
            (true, "SHORT", "positionSide=SHORT"),
        ] {
            let mut r = vec![ok("{}")];
            r.extend(foto(posicion, "-0.010", ""));
            r.extend([cruce(), rechazo_2022(), ok("{}")]);
            let (bien, p) = probar_par(true, hedge, false, r).await;
            assert!(bien);
            assert_eq!(p.len(), 6);
            assert!(p[5].contains(&format!(
                "side=BUY&{campo}&type=LIMIT&timeInForce=IOC&quantity=0.010&price=60000.0&"
            )));
        }
    }

    #[tokio::test]
    async fn paciente_ioc_no_se_repite_ni_se_supone_cobrada() {
        for fallo in [
            cruce(),
            ambigua(),
            ok("{}"),
            acuse_ioc("SHORT", "FILLED", "0.010"),
        ] {
            let mut r = foto("LONG", "0.010", "");
            r.extend([cruce(), fallo]);
            let (resultado, p) = conciliar(true, 60000.01, r).await;
            assert!(resultado.is_err());
            assert_eq!(p.len(), 5);
            assert!(p[4].contains("type=LIMIT&timeInForce=IOC"));
        }
    }

    #[tokio::test]
    async fn paciente_solo_el_rechazo_firme_5022_autoriza_ioc() {
        for fallo in [
            respuesta("502 Bad Gateway", "", r#"{"code":-5022,"msg":"incierto"}"#),
            respuesta("400 Bad Request", "", r#"{"code":-50220,"msg":"otro"}"#),
        ] {
            let mut r = foto("LONG", "0.010", "");
            r.push(fallo);
            let (resultado, p) = conciliar(true, 60000.01, r).await;
            assert!(resultado.is_err());
            assert_eq!(p.len(), 4);
            assert!(p[3].contains("timeInForce=GTX"));
        }
    }

    #[tokio::test]
    async fn paciente_apagado_conserva_el_par_original() {
        for (hedge, campo) in [(false, "reduceOnly=true"), (true, "positionSide=LONG")] {
            let (bien, p) =
                probar_par(false, hedge, true, vec![ok("{}"), ok("{}"), ok("{}")]).await;
            assert!(bien);
            assert_eq!(p.len(), 2);
            assert!(p.iter().all(|l| l.starts_with(&format!(
                "POST /fapi/v1/algoOrder?symbol=BTCUSDT&side=SELL&{campo}&algoType=CONDITIONAL&"
            ))));
            assert!(p.iter().any(|l| l.contains("type=TAKE_PROFIT_MARKET&quantity=0.010&triggerPrice=60000.1&clientAlgoId=par_TP&timestamp=")));
            assert!(p.iter().any(|l| l.contains("type=STOP_MARKET&quantity=0.010&triggerPrice=58999.9&clientAlgoId=par_SL&timestamp=")));
        }
    }

    #[tokio::test]
    async fn al_adoptar_no_se_mueve_la_meta_que_ya_cubre_el_saldo() {
        let (base, notas, tarea) = servidor(foto("BOTH", "0.006", OBJETIVO)).await.unwrap();
        let mut ex = ejecutor(&base, false);
        ex.objetivo_paciente = true;
        let filtro = ex.get_symbol_filter("BTCUSDT").await.unwrap();
        let hueco = ex
            .conciliar_meta("BTCUSDT", true, 0.006, 61000.0, filtro, true)
            .await;
        tarea.abort();
        assert_eq!(hueco, Ok(0.0));
        assert_eq!(notas.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn paciente_reinicio_con_parcial_conserva_la_cola() {
        for (hedge, posicion) in [(false, "BOTH"), (true, "LONG")] {
            let (hueco, p) =
                conciliar(hedge, 60000.01, foto(posicion, "0.006", &parcial(posicion))).await;
            assert_eq!(hueco, Ok(0.0));
            assert_eq!(p.len(), 3);
            assert!(p.iter().all(|l| l.starts_with("GET ")));
        }
    }

    #[tokio::test]
    async fn paciente_mover_relee_el_saldo_despues_de_cancelar() {
        let mut r = foto("BOTH", "0.006", OBJETIVO);
        r.push(purgada());
        r.extend(foto("BOTH", "0.005", ""));
        r.push(aceptada("BOTH", "0.005", "60010.0"));
        let (hueco, p) = conciliar(false, 60010.0, r).await;
        assert_eq!(hueco, Ok(0.0));
        assert_eq!(p.len(), 8);
        assert!(
            p[3].starts_with("DELETE /fapi/v1/order?symbol=BTCUSDT&origClientOrderId=wdTP_GTX_")
        );
        assert!(p[6].contains("positionRisk?"));
        assert!(p[7].contains("quantity=0.005&price=60010.0&"));
    }

    #[tokio::test]
    async fn paciente_sin_minimo_o_sin_lectura_no_publica() {
        for valida in [true, false] {
            let mut r = foto("LONG", "0.001", "");
            if !valida {
                r[0] = ok("ilegible");
            }
            r.push(ok("{}"));
            let (base, notas, tarea) = servidor(r).await.unwrap();
            let mut ex = ejecutor(&base, true);
            ex.objetivo_paciente = true;
            let mut filtro = ex.get_symbol_filter("BTCUSDT").await.unwrap();
            filtro.min_qty = 0.002;
            let resultado = ex
                .conciliar_objetivo("BTCUSDT", true, 0.001, 60000.0, filtro)
                .await;
            tarea.abort();
            if valida {
                assert_eq!(resultado, Ok(0.001));
            } else {
                assert!(resultado.is_err());
            }
            assert!(notas.lock().unwrap().iter().all(|l| l.starts_with("GET ")));
        }
    }

    #[tokio::test]
    async fn paciente_purga_solo_la_salida_propia_del_lado_cerrado() {
        let propia = parcial("LONG");
        let ajena = propia.replace("wdTP_GTX_", "manual_");
        let opuesta = parcial("SHORT").replace("12345678", "87654321");
        let abiertas = ok(&format!("[{propia},{ajena},{opuesta}]"));
        let (base, notas, tarea) = servidor(vec![ok("[]"), abiertas, purgada(), purgada()])
            .await
            .unwrap();
        let mut ex = ejecutor(&base, true);
        ex.objetivo_paciente = true;
        assert_eq!(ex.cancel_position_oco_orders("BTCUSDT", true).await, Ok(1));
        tarea.abort();
        let p = notas.lock().unwrap();
        assert_eq!(p.len(), 3);
        assert!(p[2].contains("/order?symbol=BTCUSDT&origClientOrderId=wdTP_GTX_1234567890123456&"));
    }

    #[tokio::test]
    async fn paciente_si_el_stop_desaparecio_no_publica() {
        let mut r = foto("LONG", "0.010", "");
        r[1] = ok("[]");
        let (resultado, p) = conciliar(true, 60000.01, r).await;
        assert!(resultado.is_err());
        assert_eq!(p.len(), 3);
    }

    #[tokio::test]
    async fn paciente_no_duplica_si_falla_el_delete() {
        let mut r = foto("LONG", "0.006", &parcial("LONG"));
        r.push(inexistente());
        let (resultado, p) = conciliar(true, 61000.0, r).await;
        assert!(resultado.is_err());
        assert_eq!(p.len(), 4);
        assert!(p[3].starts_with("DELETE /fapi/v1/order?"));
    }

    #[test]
    fn paciente_no_cuenta_una_entrada_ni_una_orden_terminal() {
        let mut orden: OrderAck = serde_json::from_str(OBJETIVO).unwrap();
        assert_eq!(orden.lado_objetivo(false), Some(true));
        orden.side = "BUY".into();
        assert_eq!(orden.lado_objetivo(false), Some(false));
        orden.solo_reducir = false;
        assert_eq!(orden.lado_objetivo(false), None);
        orden.solo_reducir = true;
        orden.status = "CANCELED".into();
        assert_eq!(orden.lado_objetivo(false), None);
    }

    #[test]
    fn paciente_hedge_rechaza_aperturas_incluso_con_id_propio() {
        for (posicion, apertura, largo) in [("LONG", "BUY", true), ("SHORT", "SELL", false)] {
            let mut orden: OrderAck = serde_json::from_str(&parcial(posicion)).unwrap();
            assert_eq!(orden.lado_objetivo(true), Some(largo));
            assert_eq!(orden.lado_objetivo(false), None);
            orden.side = apertura.into();
            assert_eq!(orden.lado_objetivo(true), None);
        }
    }

    #[test]
    fn paciente_hedge_dos_gtx_no_comparten_el_mismo_saldo() {
        let posiciones = vec![crate::reconciliation::PositionRiskEntry {
            symbol: "BTCUSDT".into(),
            position_side: "LONG".into(),
            position_amt: 0.010,
            ..Default::default()
        }];
        let mut usadas = std::collections::HashMap::new();
        let mut orden: OrderAck = serde_json::from_str(&parcial("LONG")).unwrap();
        assert!(crate::reconciliation::objetivo_respaldado(
            &posiciones,
            &orden,
            true,
            &mut usadas
        ));
        orden.client_order_id = "wdTP_GTX_9876543210987654".into();
        orden.order_id += 1;
        assert!(!crate::reconciliation::objetivo_respaldado(
            &posiciones,
            &orden,
            true,
            &mut usadas
        ));
    }

    #[tokio::test]
    async fn paciente_hedge_descuenta_algoritmica_y_resto_solo_del_lado() {
        let ambas = format!(
            "{},{}",
            parcial("SHORT").replace("12345678", "87654321"),
            parcial("LONG")
        );
        let mut r = foto("LONG", "0.010", &ambas);
        let stop = stop_total("LONG");
        let tp = pierna("LONG", "TAKE_PROFIT_MARKET", "0.002");
        let otro = pierna("SHORT", "TAKE_PROFIT_MARKET", "0.050");
        r[1] = ok(&format!("[{stop},{tp},{otro}]"));
        r[2] = filas(&[("SHORT", "-0.050"), ("LONG", "0.010")]);
        r.push(aceptada("LONG", "0.002", "60000.1"));
        let (resultado, p) = conciliar(true, 60000.01, r).await;
        assert_eq!(resultado, Ok(0.0));
        assert_eq!(p.len(), 4);
        assert!(p[3].contains("quantity=0.002&"));
    }

    #[tokio::test]
    async fn paciente_hedge_reserva_otra_salida_sin_cancelarla() {
        let otra = parcial("LONG")
            .replace("wdTP_GTX_", "manual_")
            .replace("GTX", "GTC");
        let mut r = foto("LONG", "0.010", &otra);
        r.push(aceptada("LONG", "0.004", "60000.1"));
        let (resultado, p) = conciliar(true, 60000.01, r).await;
        assert_eq!(resultado, Ok(0.0));
        assert_eq!(p.len(), 4);
        assert!(p[3].starts_with("POST ") && p[3].contains("quantity=0.004&"));
    }

    #[tokio::test]
    async fn paciente_hedge_un_tp_sin_cantidad_no_autoriza_otro() {
        let mut r = foto("LONG", "0.010", "");
        let stop = stop_total("LONG");
        let tp = pierna("LONG", "TAKE_PROFIT_MARKET", "0");
        r[1] = ok(&format!("[{stop},{tp}]"));
        let (resultado, p) = conciliar(true, 60000.01, r).await;
        assert!(resultado.is_err());
        assert_eq!(p.len(), 3);
    }

    #[tokio::test]
    async fn paciente_hedge_baja_manual_recorta_y_relee_antes_de_reponer() {
        let mut r = foto("LONG", "0.004", &parcial("LONG"));
        r.extend(foto("LONG", "0.004", &parcial("LONG")));
        r.push(purgada());
        r.extend(foto("LONG", "0.0037", ""));
        r.push(aceptada("LONG", "0.003", "60000.1"));
        let (resultado, p) = conciliar(true, 60000.01, r).await;
        assert_eq!(resultado, Ok(0.0));
        assert_eq!(p.len(), 11);
        assert!(p[6].starts_with("DELETE /fapi/v1/order?"));
        assert!(p[7].contains("/openOrders?") && p[8].contains("/openAlgoOrders?"));
        assert!(p[9].contains("/positionRisk?"));
        assert!(p[10].contains("positionSide=LONG&type=LIMIT&timeInForce=GTX&quantity=0.003&"));
    }

    #[tokio::test]
    async fn paciente_hedge_plana_tras_cancelar_no_usa_el_corto() {
        let mut r = foto("LONG", "0.006", &parcial("LONG"));
        r.push(purgada());
        r.extend(foto("SHORT", "-0.030", ""));
        let (_, p) = conciliar(true, 61000.0, r).await;
        assert_eq!(p.len(), 7);
        assert!(p[3].starts_with("DELETE "));
        assert!(!p.iter().any(|l| l.starts_with("POST ")));
    }

    #[tokio::test]
    async fn paciente_hedge_otra_pierna_o_apertura_no_acreditan_stop() {
        for stop in [
            stop_total("SHORT"),
            stop_total("LONG").replace("SELL", "BUY"),
            pierna("LONG", "STOP_MARKET", "0.009"),
            stop_total("LONG").replace("NEW", "TRIGGERED"),
            stop_total("LONG").replace("BTCUSDT", "ETHUSDT"),
            stop_total("BOTH"),
            stop_total("LONG").replace("STOP_MARKET", "TRAILING_STOP_MARKET"),
        ] {
            let mut r = foto("LONG", "0.010", "");
            r[1] = ok(&format!("[{stop}]"));
            let (resultado, p) = conciliar(true, 60000.01, r).await;
            assert!(resultado.is_err());
            assert_eq!(p.len(), 3);
        }
    }

    #[tokio::test]
    async fn paciente_hedge_exceso_rechazado_no_reintenta_ni_toca_el_stop() {
        let insuficiente = respuesta(
            "400 Bad Request",
            "",
            r#"{"code":-2024,"msg":"Position is not sufficient."}"#,
        );
        for rechazo in [insuficiente, rechazo_2022()] {
            let mut r = foto("LONG", "0.010", "");
            r.push(rechazo);
            let (resultado, p) = conciliar(true, 60000.01, r).await;
            assert!(resultado.is_err());
            assert_eq!(p.len(), 4);
            assert!(p[3].starts_with("POST /fapi/v1/order?"));
        }
    }

    #[tokio::test]
    async fn paciente_hedge_tp_previo_completo_retira_gtx_sobrante() {
        let mut r = foto("LONG", "0.006", &parcial("LONG"));
        let tp = pierna("LONG", "TAKE_PROFIT_MARKET", "0.006");
        r[1] = ok(&format!("[{tp}]"));
        r.extend(r.clone());
        r.push(purgada());
        let (_, p) = conciliar(true, 60000.01, r).await;
        assert_eq!(p.len(), 7);
        assert!(p[6].starts_with("DELETE /fapi/v1/order?"));
    }

    /// El aplanado contra `wires`: su resultado y las líneas de petición que
    /// llegaron. Nunca se cuelga (plazo de 60 s y el servidor se aborta).
    pub(super) async fn aplanar(
        wires: Vec<String>,
        hedge: bool,
    ) -> (Option<Result<(usize, usize), String>>, Vec<String>) {
        aplanar_con(wires, hedge, false).await
    }

    /// Las pruebas de ACK se limitan a las posiciones. La purga posterior se prueba aparte.
    async fn aplanar_con(
        wires: Vec<String>,
        hedge: bool,
        barrer: bool,
    ) -> (Option<Result<(usize, usize), String>>, Vec<String>) {
        let servido = servidor(wires).await;
        assert!(servido.is_some(), "servidor local");
        let Some((base, bitacora, h)) = servido else {
            return (None, Vec::new());
        };
        let ex = ejecutor(&base, hedge);
        let aplanado = async {
            if barrer {
                ex.flatten_all_positions().await
            } else {
                ex.flatten_open_positions().await
            }
        };
        let r = tokio::time::timeout(std::time::Duration::from_secs(60), aplanado)
            .await
            .ok();
        h.abort();
        let lineas = bitacora.lock().map(|v| v.clone()).unwrap_or_default();
        (r, lineas)
    }

    #[tokio::test]
    async fn f2a_reduce_only_rejects_ack_from_another_intent() {
        for (coid, symbol, side, quantity) in [
            ("otro-coid", "BTCUSDT", "SELL", "0.010"),
            ("{COID}", "ETHUSDT", "SELL", "0.010"),
            ("{COID}", "BTCUSDT", "BUY", "0.010"),
            ("{COID}", "BTCUSDT", "SELL", "0.020"),
        ] {
            let served = servidor(vec![ack_para(
                coid, symbol, side, "FILLED", quantity, quantity,
            )])
            .await;
            assert!(served.is_some(), "servidor local");
            let Some((base, log, handle)) = served else {
                return;
            };
            let ex = ejecutor(&base, true);
            let result = ex
                .execute_reduce_only_market("BTCUSDT", true, 0.010, 0.001)
                .await;
            handle.abort();
            assert!(
                matches!(result, Err(ref error) if error.starts_with("CLOSE_UNKNOWN")),
                "ACK aceptado con identidad ajena: {coid} {symbol} {side} {quantity}: {result:?}"
            );
            let lines = log.lock().map(|v| v.clone()).unwrap_or_default();
            assert_eq!(lines.len(), 1, "sin reenvío: {lines:#?}");
            let sent_coid = lines[0]
                .split("newClientOrderId=")
                .nth(1)
                .and_then(|rest| rest.split(['&', ' ']).next())
                .unwrap_or("");
            let intent = ex.registry().get(sent_coid).unwrap_or_else(|| {
                panic!("intención original ausente tras ACK ajeno: {sent_coid}")
            });
            assert_eq!(intent.order_id, 0, "el ACK ajeno no pisa la identidad");
            assert_eq!(intent.executed_qty, 0.0, "el ACK ajeno no pisa fills");
        }
    }

    #[test]
    fn f2a_ws_terminal_partial_requires_resnapshot_not_close() {
        for status in ["EXPIRED", "CANCELED"] {
            let registry = crate::order_registry::OrderRegistry::new();
            registry.apply_ack(
                &OrderAck {
                    order_id: 7,
                    symbol: "BTCUSDT".into(),
                    client_order_id: "ws-close".into(),
                    side: "SELL".into(),
                    order_type: "MARKET".into(),
                    status: status.into(),
                    orig_qty: 0.010,
                    executed_qty: 0.004,
                    ..Default::default()
                },
                1,
            );
            let order = registry.get("ws-close").expect("tracked WS order");
            assert_eq!(
                tras_ws_de_cierre(&order, "SELL", 0.010),
                TrasCierre::Resnapshot { reenviar: true },
                "terminal parcial {status} no puede cerrar ni purgar"
            );
        }
    }

    #[tokio::test]
    async fn f2a_residual_snapshot_failure_stops_without_retry() {
        let served = servidor(vec![
            ack_para("{COID}", "BTCUSDT", "SELL", "EXPIRED", "0.010", "0.004"),
            respuesta("500 Internal Server Error", "", "{}"),
        ])
        .await;
        assert!(served.is_some(), "servidor local");
        let Some((base, log, handle)) = served else {
            return;
        };
        let ex = ejecutor(&base, false);
        let result = ex
            .execute_reduce_only_market_with_reconciliation("BTCUSDT", true, 0.010, 0.001)
            .await;
        handle.abort();
        assert!(
            result.is_err(),
            "snapshot fallido no puede cerrar: {result:?}"
        );
        let lines = log.lock().map(|v| v.clone()).unwrap_or_default();
        assert_eq!(
            lines.len(),
            2,
            "cierre y snapshot, sin reenvío/purga: {lines:#?}"
        );
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.contains("/fapi/v1/order?"))
                .count(),
            1,
            "ningún segundo cierre con la cantidad anterior: {lines:#?}"
        );
        assert!(
            lines
                .iter()
                .all(|line| !line.contains("openAlgoOrders") && !line.contains("allOpenOrders")),
            "ninguna purga sin posición plana probada: {lines:#?}"
        );
    }

    #[tokio::test]
    async fn f2a_residual_retries_only_proven_remainder() {
        let served = servidor(vec![
            ack_para("{COID}", "BTCUSDT", "SELL", "EXPIRED", "0.010", "0.004"),
            filas(&[("BOTH", "0.006")]),
            llenada("SELL", "0.006"),
        ])
        .await;
        assert!(served.is_some(), "servidor local");
        let Some((base, log, handle)) = served else {
            return;
        };
        let ex = ejecutor(&base, false);
        let result = ex
            .execute_reduce_only_market_with_reconciliation("BTCUSDT", true, 0.010, 0.001)
            .await;
        handle.abort();
        assert!(
            result.is_ok(),
            "remanente comprobado debe cerrar: {result:?}"
        );
        let lines = log.lock().map(|v| v.clone()).unwrap_or_default();
        assert_eq!(lines.len(), 3, "parcial, snapshot y remanente: {lines:#?}");
        assert!(lines[0].contains("quantity=0.01"), "{lines:#?}");
        assert!(lines[2].contains("quantity=0.006"), "{lines:#?}");
    }

    #[tokio::test]
    async fn f2a_residual_flat_stops_without_second_close() {
        let served = servidor(vec![
            ack_para("{COID}", "BTCUSDT", "SELL", "EXPIRED", "0.010", "0.004"),
            filas(&[("BOTH", "0")]),
        ])
        .await;
        assert!(served.is_some(), "servidor local");
        let Some((base, log, handle)) = served else {
            return;
        };
        let ex = ejecutor(&base, false);
        let result = ex
            .execute_reduce_only_market_with_reconciliation("BTCUSDT", true, 0.010, 0.001)
            .await;
        handle.abort();
        assert!(result.is_ok(), "posición plana comprobada: {result:?}");
        let lines = log.lock().map(|v| v.clone()).unwrap_or_default();
        assert_eq!(
            lines.len(),
            2,
            "sin segundo cierre cuando ya está plana: {lines:#?}"
        );
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.contains("/fapi/v1/order?"))
                .count(),
            1,
            "{lines:#?}"
        );
    }

    /// I-10: sólo un llenado completo cierra la pierna. RED antes de I-10 en
    /// los dos parciales (se daban por cerrados).
    #[test]
    fn i10_solo_un_llenado_completo_cierra_la_pierna() {
        let ack = |status: &str, executed_qty: f64| OrderAck {
            order_id: 7,
            symbol: "BTCUSDT".into(),
            client_order_id: "i10-close".into(),
            side: "SELL".into(),
            order_type: "MARKET".into(),
            status: status.to_string(),
            executed_qty,
            orig_qty: 0.010,
            ..Default::default()
        };
        let reenvio = TrasCierre::Resnapshot { reenviar: true };
        let espera = TrasCierre::Resnapshot { reenviar: false };
        assert_eq!(
            tras_ack_de_cierre(&ack("FILLED", 0.010), 0.010),
            TrasCierre::Cerrada
        );
        assert_eq!(
            tras_ack_de_cierre(&ack("FILLED", 0.0), 0.010),
            reenvio,
            "FILLED sin executedQty positivo es evidencia desconocida, no un cierre"
        );
        assert_eq!(
            tras_ack_de_cierre(&ack("EXPIRED", 0.010), 0.010),
            TrasCierre::Cerrada,
            "terminal con toda la cantidad ejecutada"
        );
        assert_eq!(
            tras_ack_de_cierre(&ack("EXPIRED", 0.006), 0.010),
            reenvio,
            "expirado con llenado parcial: se reenvía el resto"
        );
        assert_eq!(
            tras_ack_de_cierre(&ack("PARTIALLY_FILLED", 0.004), 0.010),
            espera,
            "parcial y viva: puede llenar el resto, sólo se confirma"
        );
        assert_eq!(tras_ack_de_cierre(&ack("EXPIRED", 0.0), 0.010), reenvio);
        assert_eq!(tras_ack_de_cierre(&ack("NEW", 0.0), 0.010), espera);
        assert_eq!(
            tras_ack_de_cierre(&ack("EXPIRED", f64::NAN), 0.010),
            reenvio,
            "una cantidad no finita no prueba nada"
        );
        assert_eq!(
            tras_ack_de_cierre(&ack("EXPIRED", 0.006), f64::NAN),
            reenvio,
            "sin cantidad finita no se sabe si cerró toda la pierna"
        );
    }

    /// RED antes de I-10: el EXPIRED con 0.006 de 0.010 se daba por cerrado y
    /// se purgaban los brackets con 0.004 abiertos (5 peticiones). Ahora va a
    /// X-026 y cierra el resto con la cantidad fresca antes de purgar.
    #[tokio::test]
    async fn i10_un_cierre_expirado_con_llenado_parcial_reenvia_el_resto() {
        let mut wires = vec![
            modo(false),
            filas(&[("BOTH", "0.010")]),
            ack_cierre("SELL", "EXPIRED", "0.006"),
            filas(&[("BOTH", "0.004")]),
            llenada("SELL", "0.004"),
            purgada(),
            purgada(),
        ];
        wires.extend((0..3).map(|_| llenada("SELL", "0.010")));
        let (r, lineas) = aplanar(wires, false).await;
        assert!(matches!(r, Some(Ok((2, 1)))), "{r:?} {lineas:#?}");
        assert_eq!(lineas.len(), 7, "{lineas:#?}");
        assert!(
            lineas[3].contains("positionRisk"),
            "re-snapshot: {lineas:#?}"
        );
        assert!(
            lineas[4].contains("side=SELL&type=MARKET&reduceOnly=true&quantity=0.004"),
            "{lineas:#?}"
        );
        assert!(
            lineas[5].contains("allOpenOrders") && lineas[6].contains("algoOpenOrders"),
            "{lineas:#?}"
        );
    }

    /// RED antes de I-10: el PARTIALLY_FILLED se daba por cerrado y se
    /// purgaban los brackets. Ahora el re-snapshot ve 0.006 abiertos con el
    /// cierre vivo: ni reenvío ni purga, y el aplanado queda incompleto (el
    /// inmune lo reintenta).
    #[tokio::test]
    async fn i10_un_cierre_parcial_vivo_no_se_da_por_cerrado() {
        let mut wires = vec![
            modo(true),
            filas(&[("LONG", "0.010")]),
            ack_cierre("SELL", "PARTIALLY_FILLED", "0.004"),
            filas(&[("LONG", "0.006")]),
        ];
        wires.extend((0..3).map(|_| purgada()));
        let (r, lineas) = aplanar(wires, true).await;
        assert!(
            matches!(r, Some(Err(ref e)) if e.starts_with("FLATTEN_INCOMPLETE")),
            "{r:?} {lineas:#?}"
        );
        assert_eq!(lineas.len(), 4, "{lineas:#?}");
        assert!(
            lineas[3].contains("positionRisk"),
            "re-snapshot: {lineas:#?}"
        );
    }

    #[tokio::test]
    async fn kill2r2_aplanado_repite_la_purga_fallida_sin_cancelar_simbolos_planos() {
        let planas = || {
            ok(concat!(
                r#"[{"symbol":"BTCUSDT","positionSide":"BOTH","positionAmt":"0"},"#,
                r#"{"symbol":"ETHUSDT","positionSide":"BOTH","positionAmt":"0"}]"#
            ))
        };
        let ordenes = || {
            ok(r#"[{"orderId":7,"clientOrderId":"pendiente","symbol":"BTCUSDT","status":"NEW"}]"#)
        };
        let intento = |cancelacion| {
            [
                modo(false),
                planas(),
                ordenes(),
                ok("[]"),
                planas(),
                cancelacion,
                purgada(),
            ]
        };
        let wires = intento(respuesta(
            "400 Bad Request",
            "Content-Type: application/json\r\n",
            r#"{"code":-2010,"msg":"fallo local de cancelacion"}"#,
        ))
        .into_iter()
        .chain(intento(purgada()))
        .collect();
        let (base, bitacora, servidor) = servidor(wires).await.expect("servidor local");
        let ex = ejecutor(&base, false);
        let ambos = tokio::time::timeout(
            std::time::Duration::from_millis(crate::aplanado_inmune::TECHO_ESPERA_MS),
            async {
                let primero = ex.flatten_all_positions().await;
                let segundo = ex.flatten_all_positions().await;
                (primero, segundo)
            },
        )
        .await;
        servidor.abort();
        let _ = servidor.await;
        let (primero, segundo) = ambos.expect("plazo");
        assert!(matches!(primero, Err(e) if e.contains("SHUTDOWN_PURGA_PENDIENTE: BTCUSDT")));
        assert_eq!(segundo, Ok((2, 0)));
        let lineas = bitacora.lock().expect("bitacora");
        let borrados: Vec<_> = lineas
            .iter()
            .filter(|linea| linea.starts_with("DELETE "))
            .collect();
        assert_eq!(borrados.len(), 4, "{lineas:#?}");
        assert!(
            borrados
                .iter()
                .all(|linea| linea.contains("symbol=BTCUSDT")),
            "{lineas:#?}"
        );
        assert_eq!(
            lineas.iter().filter(|l| l.contains("/openOrders?")).count(),
            2
        );
        assert_eq!(
            lineas
                .iter()
                .filter(|l| l.contains("/openAlgoOrders?"))
                .count(),
            2
        );
    }

    /// CL-209: la costura lleva al servidor local las dos rutas del aplanado
    /// que tenían el host literal, y sin ella la base es la del entorno.
    #[tokio::test]
    async fn cl209_la_costura_lleva_el_aplanado_al_servidor_local() {
        let sin = OrderExecutor::new("k".into(), "s".into(), true);
        assert_eq!(
            sin.client.get_base_url(),
            crate::client::BINANCE_TESTNET_URL
        );
        let servido = servidor(vec![purgada(), llenada("SELL", "0.010")]).await;
        assert!(servido.is_some(), "servidor local");
        let Some((base, bitacora, h)) = servido else {
            return;
        };
        let ex = ejecutor(&base, true);
        assert_eq!(ex.client.get_base_url(), base);
        let algo = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            ex.cancel_all_algo_open_orders("BTCUSDT"),
        )
        .await;
        let cierre = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            ex.execute_reduce_only_market("BTCUSDT", true, 0.01, 0.001),
        )
        .await;
        h.abort();
        assert!(matches!(algo, Ok(Ok(()))), "{algo:?}");
        assert!(matches!(cierre, Ok(Ok(()))), "{cierre:?}");
        let lineas = bitacora.lock().map(|v| v.clone()).unwrap_or_default();
        assert_eq!(lineas.len(), 2, "{lineas:?}");
        assert!(
            lineas[0].contains("/fapi/v1/algoOpenOrders?symbol=BTCUSDT"),
            "{lineas:?}"
        );
        assert!(
            lineas[1].contains("/fapi/v1/order?symbol=BTCUSDT&side=SELL&positionSide=LONG"),
            "{lineas:?}"
        );
    }

    /// RED antes de CL-210 (N50): en hedge con las dos piernas abiertas, el
    /// -2022 del cierre del SHORT lleva al re-snapshot de X-026, cuya lectura
    /// fresca trae primero el LONG. Buscando sólo por símbolo se reenviaba un
    /// SELL LONG con la cantidad del LONG y el SHORT se daba por cerrado. Con
    /// el emparejamiento por positionSide el reenvío es BUY SHORT con la
    /// cantidad fresca del SHORT, y el LONG se cierra después con la suya.
    #[tokio::test]
    async fn cl210_x026_en_hedge_reenvia_la_misma_pierna() {
        hedge_dos_piernas(true).await;
    }

    /// RED antes de CL-211 (N52): con el modo registrado viejo (one-way) y el
    /// exchange diciendo hedge, el cierre del aplanado salía en hedge pero el
    /// reenvío de X-026 en one-way (reduceOnly sin positionSide: en la cuenta
    /// real, un -4061 y la pierna abierta). El aplanado registra el modo que
    /// acaba de leer y el reenvío sale con la pierna.
    #[tokio::test]
    async fn cl211_x026_sale_en_el_modo_que_el_aplanado_acaba_de_leer() {
        hedge_dos_piernas(false).await;
    }

    /// Hedge con las dos piernas abiertas (SHORT primero) y el -2022 del
    /// SHORT; la lectura fresca de X-026 trae primero el LONG. `registrado`
    /// es el modo que el ejecutor creía antes de aplanar.
    async fn hedge_dos_piernas(registrado: bool) {
        let mut wires = vec![
            modo(true),
            filas(&[("SHORT", "-0.020"), ("LONG", "0.010")]),
            rechazo_2022(),
            filas(&[("LONG", "0.010"), ("SHORT", "-0.015")]),
            llenada("BUY", "0.015"),
            llenada("SELL", "0.010"),
            purgada(),
            purgada(),
        ];
        wires.extend((0..3).map(|_| llenada("SELL", "0.010")));
        let (r, lineas) = aplanar(wires, registrado).await;
        assert!(matches!(r, Some(Ok((2, 2)))), "{r:?} {lineas:#?}");
        assert_eq!(lineas.len(), 8, "un barrido por simbolo: {lineas:#?}");
        let reenvio = &lineas[4];
        assert!(reenvio.contains("/fapi/v1/order?"), "{reenvio}");
        assert!(
            reenvio.contains("side=BUY&positionSide=SHORT"),
            "la pierna del -2022: {reenvio}"
        );
        assert!(
            reenvio.contains("quantity=0.015"),
            "la cantidad fresca del SHORT: {reenvio}"
        );
        assert!(
            !reenvio.contains("reduceOnly"),
            "hedge no lleva reduceOnly: {reenvio}"
        );
        assert!(
            lineas[5].contains("side=SELL&positionSide=LONG"),
            "{lineas:#?}"
        );
    }

    /// CL-210, variante one-way: la fila BOTH cuyo signo cambió entre las dos
    /// lecturas sigue siendo la de la posición. Un emparejamiento por
    /// `is_long()` la daría por «ya plana» y purgaría sus brackets con ella
    /// abierta; el de positionSide la cierra con su lado y cantidad frescos.
    #[tokio::test]
    async fn cl210_x026_en_one_way_no_da_por_plana_la_fila_both_que_cambio_de_signo() {
        let mut wires = vec![
            modo(false),
            filas(&[("BOTH", "0.010")]),
            rechazo_2022(),
            filas(&[("BOTH", "-0.005")]),
            llenada("BUY", "0.005"),
            purgada(),
            purgada(),
        ];
        wires.extend((0..3).map(|_| llenada("BUY", "0.005")));
        let (r, lineas) = aplanar(wires, false).await;
        assert!(matches!(r, Some(Ok((2, 1)))), "{r:?} {lineas:#?}");
        assert_eq!(lineas.len(), 7, "{lineas:#?}");
        let reenvio = &lineas[4];
        assert!(
            reenvio.contains("side=BUY&type=MARKET&reduceOnly=true&quantity=0.005"),
            "{reenvio}"
        );
        assert!(!reenvio.contains("positionSide"), "{reenvio}");
    }

    #[test]
    fn cl210_misma_pierna_empareja_simbolo_y_lado_sin_mirar_el_signo() {
        let fila = |s: &str, l: &str, q: f64| crate::reconciliation::PositionRiskEntry {
            symbol: s.into(),
            position_side: l.into(),
            position_amt: q,
            ..Default::default()
        };
        let short = fila("BTCUSDT", "SHORT", -0.02);
        assert!(short.misma_pierna(&fila("BTCUSDT", "SHORT", -0.01)));
        assert!(short.misma_pierna(&fila("BTCUSDT", " short ", 0.0)));
        assert!(
            !short.misma_pierna(&fila("BTCUSDT", "LONG", 0.01)),
            "la otra pierna"
        );
        assert!(
            !short.misma_pierna(&fila("ETHUSDT", "SHORT", -0.02)),
            "otro símbolo"
        );
        let both = fila("BTCUSDT", "BOTH", 0.01);
        assert!(
            both.misma_pierna(&fila("BTCUSDT", "BOTH", -0.005)),
            "el signo no cuenta"
        );
    }

    /// RED antes de CL-212 (N49): el brazo Ok del cierre daba por cerrado un
    /// ACK EXPIRED con executedQty 0 y purgaba los brackets (5 peticiones, la
    /// última una cancelación). Ahora un ACK terminal sin llenado va a X-026:
    /// la pierna sigue abierta en la lectura fresca y se cierra con su
    /// cantidad, y sólo después se purga.
    #[tokio::test]
    async fn cl212_un_expired_sin_llenado_va_a_x026_y_se_cierra_con_la_cantidad_fresca() {
        let mut wires = vec![
            modo(false),
            filas(&[("BOTH", "0.010")]),
            ack_cierre("SELL", "EXPIRED", "0"),
            filas(&[("BOTH", "0.010")]),
            llenada("SELL", "0.010"),
            purgada(),
            purgada(),
        ];
        wires.extend((0..3).map(|_| llenada("SELL", "0.010")));
        let (r, lineas) = aplanar(wires, false).await;
        assert!(matches!(r, Some(Ok((2, 1)))), "{r:?} {lineas:#?}");
        assert_eq!(lineas.len(), 7, "{lineas:#?}");
        assert!(
            lineas[3].contains("positionRisk"),
            "re-snapshot: {lineas:#?}"
        );
        assert!(
            lineas[4].contains("side=SELL&type=MARKET&reduceOnly=true&quantity=0.010"),
            "{lineas:#?}"
        );
        assert!(
            lineas[5].contains("allOpenOrders") && lineas[6].contains("algoOpenOrders"),
            "{lineas:#?}"
        );
    }

    /// CL-212: el mismo EXPIRED con la pierna ya plana en la lectura fresca se
    /// da por cerrado y se purga, sin reenvío.
    #[tokio::test]
    async fn cl212_un_expired_con_la_pierna_ya_plana_se_cierra_sin_reenvio() {
        let mut wires = vec![
            modo(false),
            filas(&[("BOTH", "0.010")]),
            ack_cierre("SELL", "EXPIRED", "0"),
            filas(&[("BOTH", "0")]),
            purgada(),
            purgada(),
        ];
        wires.extend((0..3).map(|_| llenada("SELL", "0.010")));
        let (r, lineas) = aplanar(wires, false).await;
        assert!(matches!(r, Some(Ok((2, 1)))), "{r:?} {lineas:#?}");
        assert_eq!(lineas.len(), 6, "{lineas:#?}");
        assert!(
            lineas[4].contains("allOpenOrders") && lineas[5].contains("algoOpenOrders"),
            "{lineas:#?}"
        );
    }

    /// CL-212: un ACK NEW sin llenar es un cierre vivo que todavía puede
    /// llenar. Con la pierna abierta en la lectura fresca no se reenvía (sería
    /// un cierre de más) ni se purga: el aplanado queda incompleto.
    #[tokio::test]
    async fn cl212_un_cierre_vivo_sin_llenar_no_se_reenvia_ni_se_purga() {
        let mut wires = vec![
            modo(true),
            filas(&[("LONG", "0.010")]),
            ack_cierre("SELL", "NEW", "0"),
            filas(&[("LONG", "0.010")]),
        ];
        wires.extend((0..3).map(|_| llenada("SELL", "0.010")));
        let (r, lineas) = aplanar(wires, true).await;
        assert!(
            matches!(&r, Some(Err(e)) if e.starts_with("FLATTEN_INCOMPLETE")),
            "{r:?} {lineas:#?}"
        );
        assert_eq!(lineas.len(), 4, "ni reenvío ni purga: {lineas:#?}");
    }

    /// RED antes de CL-213 (N46): un cierre AMBIGUOUS (aquí un 502) caía al
    /// brazo final, «NO cerrada tras reintento», con la posición ya plana y
    /// sus brackets sin purgar (FLATTEN_INCOMPLETE en 3 peticiones). Ahora se
    /// consulta su clientOrderId: FILLED es aceptada, el re-snapshot confirma
    /// que quedó plana, se purga y no se reenvía nada.
    #[tokio::test]
    async fn cl213_un_cierre_ambiguo_aceptado_se_confirma_sin_reenvio() {
        let mut wires = vec![
            modo(false),
            filas(&[("BOTH", "0.020")]),
            ambigua(),
            consulta("SELL", "FILLED", "0.020"),
            filas(&[("BOTH", "0")]),
            purgada(),
            purgada(),
        ];
        wires.extend((0..3).map(|_| llenada("SELL", "0.020")));
        let (r, lineas) = aplanar(wires, false).await;
        assert!(matches!(r, Some(Ok((2, 1)))), "{r:?} {lineas:#?}");
        assert_eq!(lineas.len(), 7, "{lineas:#?}");
        assert!(
            lineas[3].contains("/fapi/v1/order?symbol=BTCUSDT&origClientOrderId="),
            "{lineas:#?}"
        );
        let enviado = lineas[2]
            .split("newClientOrderId=")
            .nth(1)
            .and_then(|r| r.split('&').next());
        let consultado = lineas[3]
            .split("origClientOrderId=")
            .nth(1)
            .and_then(|r| r.split('&').next());
        assert!(
            enviado.is_some() && enviado == consultado,
            "se consulta el cierre enviado: {lineas:#?}"
        );
        assert!(lineas[4].contains("positionRisk"), "{lineas:#?}");
    }

    /// CL-213: aceptada y todavía NEW (el cierre sigue en cola) con la pierna
    /// abierta: ni reenvío (sería un cierre de más) ni purga.
    #[tokio::test]
    async fn cl213_un_cierre_ambiguo_aceptado_y_en_cola_no_se_reenvia() {
        let mut wires = vec![
            modo(false),
            filas(&[("BOTH", "0.020")]),
            ambigua(),
            consulta("SELL", "NEW", "0"),
            filas(&[("BOTH", "0.020")]),
        ];
        wires.extend((0..3).map(|_| llenada("SELL", "0.020")));
        let (r, lineas) = aplanar(wires, false).await;
        assert!(
            matches!(&r, Some(Err(e)) if e.starts_with("FLATTEN_INCOMPLETE")),
            "{r:?} {lineas:#?}"
        );
        assert_eq!(lineas.len(), 5, "ni reenvío ni purga: {lineas:#?}");
    }

    /// CL-213 en hedge con dos piernas: el cierre del SHORT sale AMBIGUOUS y
    /// su consulta da -2013 (sin prueba de rechazo ni de ejecución: Timeout).
    /// X-026 reenvía la MISMA pierna con su cantidad fresca (CL-210) aunque la
    /// lectura fresca traiga primero el LONG, y el LONG se cierra después.
    #[tokio::test]
    async fn cl213_un_cierre_ambiguo_sin_respuesta_va_a_x026_con_su_pierna() {
        let mut wires = vec![
            modo(true),
            filas(&[("SHORT", "-0.020"), ("LONG", "0.010")]),
            ambigua(),
            inexistente(),
            filas(&[("LONG", "0.010"), ("SHORT", "-0.020")]),
            llenada("BUY", "0.020"),
            llenada("SELL", "0.010"),
            purgada(),
            purgada(),
        ];
        wires.extend((0..3).map(|_| llenada("SELL", "0.010")));
        let (r, lineas) = aplanar(wires, true).await;
        assert!(matches!(r, Some(Ok((2, 2)))), "{r:?} {lineas:#?}");
        assert_eq!(lineas.len(), 9, "{lineas:#?}");
        let reenvio = &lineas[5];
        assert!(reenvio.contains("side=BUY&positionSide=SHORT"), "{reenvio}");
        assert!(
            reenvio.contains("quantity=0.020") && !reenvio.contains("reduceOnly"),
            "{reenvio}"
        );
        assert!(
            lineas[6].contains("side=SELL&positionSide=LONG"),
            "{lineas:#?}"
        );
    }

    /// CL-213, la carrera: sin respuesta de la consulta, el reenvío de X-026
    /// recibe -2022 (el primer cierre llenó entretanto). La pierna no se da
    /// por cerrada ni se purga: queda para la reconciliación.
    #[tokio::test]
    async fn cl213_la_carrera_con_el_cierre_en_cola_no_purga() {
        let mut wires = vec![
            modo(true),
            filas(&[("SHORT", "-0.020")]),
            ambigua(),
            inexistente(),
            filas(&[("SHORT", "-0.020")]),
            rechazo_2022(),
        ];
        wires.extend((0..3).map(|_| purgada()));
        let (r, lineas) = aplanar(wires, true).await;
        assert!(
            matches!(&r, Some(Err(e)) if e.starts_with("FLATTEN_INCOMPLETE")),
            "{r:?} {lineas:#?}"
        );
        assert_eq!(lineas.len(), 6, "sin purga tras el -2022: {lineas:#?}");
    }
}

#[cfg(test)]
mod tests_lote20 {
    //! Lote 20 (N41-c): el reintento de modo del aplanado ante el -1106 real.
    use super::tests_lote18::{aplanar, filas, llenada, ok, purgada};
    use super::tests_n20::respuesta;

    /// El rechazo de Binance al reduceOnly en una cuenta hedge, con el texto
    /// real (adshao/go-binance#521): el parámetro en minúsculas.
    fn rechazo_1106() -> String {
        respuesta(
            "400 Bad Request",
            "Content-Type: application/json\r\n",
            r#"{"code":-1106,"msg":"Parameter 'reduceonly' sent when not required."}"#,
        )
    }

    /// RED antes de CL-217: con el modo ilegible el aplanado usa el
    /// registrado (one-way) y la cuenta es hedge. El cierre sale con
    /// reduceOnly y Binance lo rechaza con -1106 en minúsculas; el reintento
    /// de modo (R3.3 / K-16) buscaba «reduceOnly» literal, no salía, y la
    /// pierna quedaba abierta (FLATTEN_INCOMPLETE). Ahora conmuta, cierra la
    /// pierna con su positionSide y sólo después purga.
    #[tokio::test]
    async fn cl217_el_1106_real_de_la_cuenta_hedge_conmuta_y_cierra() {
        let mut wires = vec![
            ok("{}"),
            filas(&[("LONG", "0.010")]),
            rechazo_1106(),
            llenada("SELL", "0.010"),
            purgada(),
            purgada(),
        ];
        wires.extend((0..3).map(|_| llenada("SELL", "0.010")));
        let (r, lineas) = aplanar(wires, false).await;
        assert!(matches!(r, Some(Ok((2, 1)))), "{r:?} {lineas:#?}");
        assert_eq!(lineas.len(), 6, "ni un envío de más: {lineas:#?}");
        assert!(
            lineas[2].contains("side=SELL&type=MARKET&reduceOnly=true"),
            "el cierre en el modo registrado: {lineas:#?}"
        );
        assert!(
            lineas[3].contains("side=SELL&positionSide=LONG&type=MARKET")
                && !lineas[3].contains("reduceOnly"),
            "el reintento en hedge: {lineas:#?}"
        );
        assert!(
            lineas[4].contains("allOpenOrders") && lineas[5].contains("algoOpenOrders"),
            "{lineas:#?}"
        );
    }
}

#[cfg(test)]
mod tests_lote19 {
    //! Lote 19 (N53, CL-216): las rutas REST del ejecutor y del stream de
    //! usuario sacan su host de `BinanceClient::get_base_url`, la única fuente
    //! del entorno (producción o testnet); antes unas veinte lo escribían a
    //! mano en un `if is_testnet`, así que la costura de CL-209 no las
    //! alcanzaba y un cambio de host había que repetirlo en cada una.
    use super::tests_lote18::{ejecutor, ok, servidor};
    use super::*;

    /// La parte de producción de un archivo: hasta su primer `#[cfg(test)]`.
    fn produccion(fuente: &str) -> &str {
        fuente.split("#[cfg(test)]").next().unwrap_or(fuente)
    }

    #[test]
    fn cl216_ningun_host_rest_escrito_a_mano_en_produccion() {
        // El corte debe dejar dentro lo último de producción: un módulo de
        // pruebas intercalado antes dejaría el resto del archivo sin vigilar.
        for (nombre, fuente, ultimo) in [
            (
                "executor.rs",
                include_str!("executor.rs"),
                "impl Drop for Cupo<",
            ),
            (
                "user_data_stream.rs",
                include_str!("user_data_stream.rs"),
                "fn escribir_linea_captura_uds(",
            ),
        ] {
            let prod = produccion(fuente);
            assert!(prod.len() < fuente.len(), "{nombre}: sin corte de pruebas");
            assert!(
                prod.contains(ultimo),
                "{nombre}: pruebas antes de `{ultimo}`"
            );
            for host in ["fapi.binance.com", "testnet.binancefuture.com"] {
                let lineas: Vec<&str> = prod.lines().filter(|l| l.contains(host)).collect();
                assert!(
                    lineas.is_empty(),
                    "{nombre}: host {host} escrito a mano en vez de get_base_url: {lineas:?}"
                );
            }
        }
    }

    /// La primera línea de petición que recibe el servidor local al llamar
    /// `llamada` sobre un ejecutor apuntado a él, y su resultado.
    async fn primera_peticion<R, F, Fut>(cuerpo: &str, llamada: F) -> (Option<R>, String)
    where
        F: FnOnce(OrderExecutor) -> Fut,
        Fut: std::future::Future<Output = R>,
    {
        let servido = servidor(vec![ok(cuerpo)]).await;
        assert!(servido.is_some(), "servidor local");
        let Some((base, bitacora, h)) = servido else {
            return (None, String::new());
        };
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            llamada(ejecutor(&base, false)),
        )
        .await
        .ok();
        h.abort();
        let linea = bitacora
            .lock()
            .map(|v| v.first().cloned().unwrap_or_default())
            .unwrap_or_default();
        (r, linea)
    }

    #[tokio::test]
    async fn cl216_el_apalancamiento_sale_por_la_base_del_cliente() {
        let (r, linea) = primera_peticion(
            r#"{"leverage":5,"maxNotionalValue":"1000000","symbol":"BTCUSDT"}"#,
            |ex| async move { ex.set_leverage("BTCUSDT", 5).await },
        )
        .await;
        assert!(
            linea.starts_with("POST /fapi/v1/leverage?symbol=BTCUSDT&leverage=5&timestamp="),
            "{linea}"
        );
        assert_eq!(r, Some(Ok(())));
    }

    #[tokio::test]
    async fn cl216_la_comision_sale_por_la_base_del_cliente() {
        let (r, linea) = primera_peticion(
            r#"{"symbol":"BTCUSDT","makerCommissionRate":"0.0002","takerCommissionRate":"0.0004"}"#,
            |ex| async move { ex.fetch_commission_rate("BTCUSDT").await },
        )
        .await;
        assert!(
            linea.starts_with("GET /fapi/v1/commissionRate?symbol=BTCUSDT&timestamp="),
            "{linea}"
        );
        assert!(r.as_ref().is_some_and(|x| x.is_ok()), "{r:?}");
    }
}

/// N26 (I-13, Línea I): el sucesor de una transición en caliente comparte con el
/// ejecutor anterior el freno 429/418, su reloj y el uso del exchange
/// (`OrderExecutor::sucesor_de`). RED antes de I-13: el sucesor se construía con
/// `new_with_shared`, que estrena un freno y un uso a cero. El mutante que dice
/// `Compartida` sin compartir nada falla `check_backoff`, la franja del 80 % y el
/// libro de las críticas en vuelo.
#[cfg(test)]
mod tests_n26 {
    use super::tests_lg3::limites;
    use super::tests_lote18::servidor;
    use super::tests_n20::respuesta;
    use super::*;
    use crate::binance_api::COSTE_POSITION_RISK;
    use crate::client::ErrorRest;

    const T0: u64 = 1_700_000_000_000;

    /// El ejecutor del arranque, con la arena que le inyecta el host
    /// (god_engine.rs: `exec.load().arena.store(Some(Arc::clone(&arena_real)))`).
    fn previo_con(arena: &Arc<quantum_arena::GlobalArena>) -> OrderExecutor {
        let ex = OrderExecutor::new("k".into(), "s".into(), true);
        ex.arena.store(Some(Arc::clone(arena)));
        ex
    }

    fn arena() -> Arc<quantum_arena::GlobalArena> {
        quantum_arena::GlobalArena::build_in_own_stack(100.0)
    }

    /// El sucesor con la misma URL, la misma clave y la misma arena. Sólo mira
    /// lo que dice: la identidad de los Arc la comprueba
    /// `n26_comparte_las_tres_cosas_o_ninguna`, para que el mutante falle por la
    /// conducta y no aquí.
    fn sucesor(previo: &OrderExecutor, arena: &Arc<quantum_arena::GlobalArena>) -> OrderExecutor {
        let (nuevo, herencia) =
            OrderExecutor::sucesor_de(previo, "k".into(), "s2".into(), true, Arc::clone(arena));
        assert_eq!(herencia, HerenciaDeCuota::Compartida);
        assert_eq!(herencia.motivo_sin_herencia(), None);
        nuevo
    }

    fn en_vuelo(ex: &OrderExecutor) -> [usize; 3] {
        ex.uso_exchange_bloqueado().en_vuelo
    }

    fn frenado(ex: &OrderExecutor, prefijo: &str) -> bool {
        matches!(ex.check_backoff(ex.get_synced_timestamp()), Err(ref e) if e.starts_with(prefijo))
    }

    #[test]
    fn n26_el_sucesor_hereda_el_freno_del_anterior() {
        for (armado, prefijo) in [
            ("HTTP_418_IP_BANNED retry_after=300", "RATE_BRAKE"),
            (
                "HTTP_429_RATE_LIMITED retry_after=30",
                "RATE_LIMIT_COOLDOWN",
            ),
        ] {
            let arena = arena();
            let previo = previo_con(&arena);
            previo.handle_rate_limit_error(armado);
            let nuevo = sucesor(&previo, &arena);
            assert!(
                frenado(&nuevo, prefijo),
                "{armado}: el exchange sigue frenando la IP"
            );
            let t = nuevo.get_synced_timestamp();
            assert!(
                matches!(nuevo.check_rate_limits(t), Err(ref e) if e.starts_with(prefijo)),
                "{armado}: tampoco entra"
            );
            let critica = nuevo
                .check_exit_rate_limits(t, Tramo::Critica(COSTE_POSITION_RISK))
                .map(|_cupo| ());
            assert!(
                matches!(&critica, Err(e) if e.starts_with(prefijo)),
                "{armado}: ni sale una crítica: {critica:?}"
            );
        }

        // La racha de 429 es de la IP: dos del anterior y uno del sucesor
        // escalan al freno (M4-C02), como tres del mismo ejecutor.
        let arena = arena();
        let previo = previo_con(&arena);
        previo.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        previo.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        let nuevo = sucesor(&previo, &arena);
        nuevo.handle_rate_limit_error("HTTP_429_RATE_LIMITED retry_after=30");
        assert!(frenado(&nuevo, "RATE_BRAKE"));
    }

    /// Los clones del cliente anterior (el user-data stream y el NTP los toman
    /// con `client().clone()` antes del cambio) siguen vivos tras él. Un 418 que
    /// recibe uno de ellos por su ruta real (la hora del NTP: `freno_de_respuesta`)
    /// frena también al sucesor, y el del sucesor los frena a ellos.
    #[tokio::test]
    async fn n26_un_418_de_un_clon_del_anterior_frena_al_sucesor() {
        let servido = servidor(vec![respuesta(
            "418 I'm a teapot",
            "Retry-After: 300\r\n",
            "",
        )])
        .await;
        assert!(servido.is_some(), "servidor local");
        let Some((base, bitacora, h)) = servido else {
            return;
        };
        let arena = arena();
        let previo = previo_con(&arena);
        let clon = previo.client().clone().con_base_de_prueba(&base);
        let nuevo = sucesor(&previo, &arena);
        drop(previo);
        assert!(
            nuevo.check_backoff(nuevo.get_synced_timestamp()).is_ok(),
            "sin freno armado sale"
        );
        let r = tokio::time::timeout(std::time::Duration::from_secs(10), clon.fetch_server_time())
            .await;
        h.abort();
        assert!(
            matches!(&r, Ok(Err(e)) if e.starts_with("FRENO_ARMADO: HTTP_418_IP_BANNED retry_after=300")),
            "{r:?}"
        );
        assert!(
            frenado(&nuevo, "RATE_BRAKE"),
            "el 418 del clon frena al sucesor"
        );
        // El NTP del sucesor sale de un clon de su cliente (god_engine.rs): ese
        // clon tampoco sale, y lo decide antes de tocar la red.
        let propio = futures_util::FutureExt::now_or_never(
            nuevo
                .client()
                .clone()
                .con_base_de_prueba(&base)
                .fetch_server_time(),
        );
        assert!(
            matches!(&propio, Some(Err(e)) if e.starts_with("RATE_BRAKE")),
            "{propio:?}"
        );
        let lineas = bitacora.lock().map(|v| v.clone());
        assert!(
            matches!(&lineas, Ok(v) if v.len() == 1 && v[0].starts_with("GET /fapi/v1/time")),
            "una sola petición, la del clon del anterior: {lineas:?}"
        );

        let arena = self::arena();
        let previo = previo_con(&arena);
        let clon = previo.client().clone();
        let nuevo = sucesor(&previo, &arena);
        nuevo.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=300");
        assert!(
            matches!(clon.freno().comprobar_ahora(), Err(ref e) if e.starts_with("RATE_BRAKE"))
        );
    }

    /// El uso de las cabeceras es de la IP y de la cuenta: por encima del 80 %
    /// el sucesor tampoco admite lecturas, y lo que observa uno lo ve el otro.
    #[test]
    fn n26_el_sucesor_hereda_el_uso_del_exchange() {
        let arena = arena();
        let previo = previo_con(&arena);
        previo.observar_limites(&limites(Some(2_100), None, None), T0); // > 0,8·2400
        let nuevo = sucesor(&previo, &arena);
        let r = nuevo
            .check_exit_rate_limits(T0 + 1_000, Tramo::Lectura)
            .map(|_cupo| ());
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_HEADROOM_WEIGHT: 2100/2400")),
            "{r:?}"
        );
        assert!(
            nuevo
                .check_exit_rate_limits(T0 + 60_000, Tramo::Lectura)
                .is_ok(),
            "pasada la ventana libera"
        );

        let arena = self::arena();
        let previo = previo_con(&arena);
        let nuevo = sucesor(&previo, &arena);
        nuevo.observar_limites(&limites(None, Some(250), None), T0); // > 0,8·300
        assert!(previo
            .check_exit_rate_limits(T0 + 5_000, Tramo::Lectura)
            .is_err());
    }

    /// Una crítica del anterior que sigue en vuelo durante el cambio cuenta en
    /// el sucesor hasta que llega su respuesta (su cupo se suelta en el mismo
    /// candado), y no deja una plaza fantasma después. Lo que una crítica del
    /// anterior perdió sin respuesta (N24, CL-201) también cuenta en el sucesor.
    #[test]
    fn n26_una_plaza_critica_del_anterior_cuenta_en_el_sucesor_hasta_soltarse() {
        let arena = arena();
        let previo = previo_con(&arena);
        previo.observar_limites(&limites(Some(2_390), None, None), T0);
        let cupo_previo =
            previo.check_exit_rate_limits(T0 + 1, Tramo::Critica(COSTE_POSITION_RISK));
        assert!(cupo_previo.is_ok());
        let nuevo = sucesor(&previo, &arena);
        assert_eq!(
            en_vuelo(&nuevo),
            [5, 0, 0],
            "la plaza del anterior está en el libro"
        );
        let propia = nuevo.check_exit_rate_limits(T0 + 1, Tramo::Critica(COSTE_POSITION_RISK));
        assert!(propia.is_ok(), "2390 + 5 + 5 = 2400");
        let r = nuevo
            .check_exit_rate_limits(T0 + 1, Tramo::Critica(COSTE_POSITION_RISK))
            .map(|_cupo| ());
        assert!(
            matches!(&r, Err(e) if e.starts_with("RATE_LIMIT_EXHAUSTED_WEIGHT: 2390 usado + 10 en vuelo + 5 > 2400")),
            "{r:?}"
        );
        drop(cupo_previo);
        assert_eq!(
            en_vuelo(&nuevo),
            [5, 0, 0],
            "la respuesta del anterior soltó su plaza"
        );
        drop(propia);
        assert_eq!(en_vuelo(&nuevo), [0, 0, 0]);
        assert_eq!(en_vuelo(&previo), [0, 0, 0], "sin plazas fantasma");

        let arena = self::arena();
        let previo = previo_con(&arena);
        let nuevo = sucesor(&previo, &arena);
        let cupo = previo.check_exit_rate_limits(
            previo.get_synced_timestamp(),
            Tramo::Critica(COSTE_POSITION_RISK),
        );
        let Ok(cupo) = cupo else {
            panic!("la crítica del anterior se admite: {cupo:?}");
        };
        let texto = cupo.registrar_fallo(&ErrorRest::de_red(
            "AMBIGUOUS: Network Error: x".into(),
            true,
        ));
        assert_eq!(texto, "AMBIGUOUS: Network Error: x");
        drop(cupo);
        let ahora = nuevo.get_synced_timestamp();
        assert_eq!(
            nuevo.uso_exchange_bloqueado().sin_respuesta.vigente(ahora),
            [5, 0, 0]
        );
    }

    /// Las tres cosas o ninguna: con la misma URL y la misma arena, el mismo Arc
    /// del freno, del reloj y del uso, también con otra clave (la misma IP); con
    /// otra URL, otra arena, o un freno del anterior que decide con otro reloj que
    /// su arena, ninguna, y lo dice. El registro de órdenes se conserva siempre, y
    /// el kill-switch del anterior cruza en todos los casos (N58).
    #[test]
    fn n26_comparte_las_tres_cosas_o_ninguna() {
        let arena = arena();
        let previo = previo_con(&arena);
        let nuevo = sucesor(&previo, &arena);
        assert!(nuevo.client().mismo_freno(previo.client()));
        assert!(Arc::ptr_eq(&nuevo.arena, &previo.arena));
        assert!(Arc::ptr_eq(&nuevo.uso_exchange, &previo.uso_exchange));
        assert!(Arc::ptr_eq(&nuevo.registry(), &previo.registry()));
        // El sucesor del sucesor vuelve a compartir: el invariante sobrevive.
        let tercero = sucesor(&nuevo, &arena);
        assert!(tercero.client().mismo_freno(previo.client()));
        // Otra clave con la misma URL sale de la misma IP: el peso y el 418 son de
        // la IP (Binance, «General Info»), así que comparte freno y uso. Las
        // órdenes son de la cuenta: las de la otra se sobreestiman, lo conservador.
        let (otra_clave, herencia) = OrderExecutor::sucesor_de(
            &previo,
            "otra".into(),
            "s2".into(),
            true,
            Arc::clone(&arena),
        );
        assert_eq!(herencia, HerenciaDeCuota::Compartida);
        assert!(otra_clave.client().mismo_freno(previo.client()));
        assert!(Arc::ptr_eq(&otra_clave.arena, &previo.arena));
        assert!(Arc::ptr_eq(&otra_clave.uso_exchange, &previo.uso_exchange));
        // Desde aquí la arena pedida va adelantada: el sucesor que no comparte
        // decide con ella, no con el reloj del anterior ni con el de pared.
        arena
            .server_time_offset_ms
            .store(4_000_000, Ordering::Relaxed);

        let mut previos: Vec<(OrderExecutor, &str, bool, HerenciaDeCuota)> = Vec::new();
        for (clave, testnet, arena_previo, esperado) in [
            (
                "k",
                false,
                Some(Arc::clone(&arena)),
                HerenciaDeCuota::OtraUrl,
            ),
            ("k", true, Some(self::arena()), HerenciaDeCuota::OtraArena),
            ("k", true, None, HerenciaDeCuota::OtraArena),
        ] {
            let previo = OrderExecutor::new("k".into(), "s".into(), true);
            previo.arena.store(arena_previo);
            previos.push((previo, clave, testnet, esperado));
        }
        // El campo público `arena` reemplazado tras construir: su freno decide con
        // otro reloj, y adoptarlo daría dos relojes.
        let mut ajeno = OrderExecutor::new("k".into(), "s".into(), true);
        ajeno.arena = Arc::new(ArcSwapOption::new(Some(Arc::clone(&arena))));
        previos.push((ajeno, "k", true, HerenciaDeCuota::RelojAjeno));
        for (previo, clave, testnet, esperado) in previos {
            // Un baneo de 10 h: dura más que el adelanto de 4 000 s de la arena
            // pedida, así que un sucesor que compartiera el freno seguiría frenado
            // con el reloj de esa arena.
            previo.handle_rate_limit_error("HTTP_418_IP_BANNED retry_after=36000");
            previo.observar_limites(&limites(Some(2_100), None, None), T0);
            previo.trigger_kill_switch();
            let (nuevo, herencia) = OrderExecutor::sucesor_de(
                &previo,
                clave.into(),
                "s2".into(),
                testnet,
                Arc::clone(&arena),
            );
            assert_eq!(herencia, esperado);
            assert!(herencia.motivo_sin_herencia().is_some(), "{esperado:?}");
            assert!(
                nuevo.is_kill_switch_active(),
                "{esperado:?}: el kill-switch cruza aunque no comparta el freno"
            );
            assert!(!nuevo.client().mismo_freno(previo.client()), "{esperado:?}");
            assert!(!Arc::ptr_eq(&nuevo.arena, &previo.arena), "{esperado:?}");
            assert!(
                !Arc::ptr_eq(&nuevo.uso_exchange, &previo.uso_exchange),
                "{esperado:?}"
            );
            let t_sucesor = nuevo.get_synced_timestamp();
            assert!(
                previo.check_backoff(t_sucesor).is_err(),
                "{esperado:?}: con el reloj del sucesor el anterior sigue frenado"
            );
            assert!(nuevo.check_backoff(t_sucesor).is_ok(), "{esperado:?}");
            assert!(
                nuevo
                    .check_exit_rate_limits(T0 + 1_000, Tramo::Lectura)
                    .is_ok(),
                "{esperado:?}"
            );
            assert!(
                nuevo
                    .arena
                    .load_full()
                    .is_some_and(|propia| Arc::ptr_eq(&propia, &arena)),
                "{esperado:?}: el sucesor lleva la arena pedida"
            );
            let reloj = current_timestamp_ms().saturating_add(4_000_000);
            for (quien, ms) in [
                ("sucesor", nuevo.get_synced_timestamp()),
                ("freno del sucesor", nuevo.client().freno().ahora_ms()),
            ] {
                assert!(
                    ms.abs_diff(reloj) < 1_000,
                    "{esperado:?}: {quien} decide con la arena pedida"
                );
            }
            assert!(
                Arc::ptr_eq(&nuevo.registry(), &previo.registry()),
                "el registro siempre se conserva"
            );
        }
    }

    /// N58: el kill-switch es un latch hasta reiniciar (el aviso del sistema
    /// inmune lo promete: «sigue armado hasta reiniciar»). Cruza el cambio en
    /// caliente, del anterior o de la arena que recibe el sucesor. Sólo frena las
    /// entradas: las salidas siguen pasando (ADR-0015). Antes el sucesor nacía con
    /// el suyo apagado y su `check_rate_limits` volvía a dejar entrar.
    #[test]
    fn n26_el_kill_switch_cruza_el_cambio() {
        let t = T0 + 1;
        let arena = arena();
        let previo = previo_con(&arena);
        previo.trigger_kill_switch();
        let nuevo = sucesor(&previo, &arena);
        assert!(nuevo.is_kill_switch_active(), "el del anterior");
        assert!(matches!(nuevo.check_rate_limits(t), Err(ref e) if e.starts_with("KILL SWITCH")));
        let salida = nuevo
            .check_exit_rate_limits(t, Tramo::Critica(COSTE_POSITION_RISK))
            .map(|_cupo| ());
        assert!(salida.is_ok(), "las salidas siguen: {salida:?}");

        // El núcleo arma sólo el de la arena con el capital agotado (lib.rs): el
        // latch propio del anterior está apagado, y el sucesor sigue frenado.
        let arena = self::arena();
        arena.kill_switch_active.store(true, Ordering::SeqCst);
        let previo = previo_con(&arena);
        assert!(!previo.kill_switch.load(Ordering::SeqCst));
        let nuevo = sucesor(&previo, &arena);
        assert!(nuevo.is_kill_switch_active(), "el de la arena");
        assert!(matches!(nuevo.check_rate_limits(t), Err(ref e) if e.starts_with("KILL SWITCH")));

        // Lo mismo en una rama que no comparte (otra URL), con un anterior sin
        // arena: el sucesor lee la que recibe.
        let previo = OrderExecutor::new("k".into(), "s".into(), true);
        let (nuevo, herencia) =
            OrderExecutor::sucesor_de(&previo, "k".into(), "s2".into(), false, Arc::clone(&arena));
        assert_eq!(herencia, HerenciaDeCuota::OtraUrl);
        assert!(
            nuevo.is_kill_switch_active(),
            "el de la arena, sin compartir"
        );
        assert!(matches!(nuevo.check_rate_limits(t), Err(ref e) if e.starts_with("KILL SWITCH")));

        // Sin ninguno armado, el sucesor nace libre.
        let arena = self::arena();
        let previo = previo_con(&arena);
        let nuevo = sucesor(&previo, &arena);
        assert!(!nuevo.is_kill_switch_active());
        assert!(nuevo.check_rate_limits(t).is_ok());
    }

    /// N58 (de la revisión): el sistema inmune corre en otra tarea y puede
    /// dispararse entre `sucesor_de` y la publicación. Arma la arena y el
    /// ejecutor que aún ve publicado, el anterior. El sucesor ya construido
    /// también queda frenado, porque lee el latch de su arena en cada entrada.
    /// Antes, con la copia sólo al construir, se publicaba sin latch.
    #[test]
    fn n26_un_latch_de_la_arena_posterior_al_cambio_frena_al_sucesor() {
        let t = T0 + 1;
        let arena = arena();
        let previo = previo_con(&arena);
        let nuevo = sucesor(&previo, &arena);
        assert!(nuevo.check_rate_limits(t).is_ok(), "libre al construirse");
        // El inmune (god_engine.rs): primero la arena, luego el ejecutor publicado.
        arena.kill_switch_active.store(true, Ordering::Relaxed);
        previo.trigger_kill_switch();
        assert!(nuevo.is_kill_switch_active());
        assert!(matches!(nuevo.check_rate_limits(t), Err(ref e) if e.starts_with("KILL SWITCH")));
        let salida = nuevo
            .check_exit_rate_limits(t, Tramo::Critica(COSTE_POSITION_RISK))
            .map(|_cupo| ());
        assert!(salida.is_ok(), "las salidas siguen: {salida:?}");
        // Cualquier ejecutor con esa arena, no sólo el sucesor.
        let otro = previo_con(&arena);
        assert!(otro.is_kill_switch_active());
    }

    #[test]
    fn kill1b_latch_latencia_cruza_relevo_y_se_suelta_sin_tocar_otra_causa() {
        let t = T0 + 1;
        let arena = self::arena();
        let previo = previo_con(&arena);
        arena.latch_latencia.store(true, Ordering::SeqCst);
        arena.kill_switch_active.store(true, Ordering::SeqCst);
        previo.trigger_kill_switch_por_latencia();
        let nuevo = sucesor(&previo, &arena);
        assert!(nuevo.is_kill_switch_active());
        assert!(!nuevo.tiene_latch_fijo_propio());
        assert!(matches!(nuevo.check_rate_limits(t), Err(ref e) if e.starts_with("KILL SWITCH")));

        // Si otra causa fija también disparó (`trigger_kill_switch()`), soltar latencia no la desarma.
        nuevo.trigger_kill_switch();
        nuevo.soltar_latch_latencia();
        assert!(nuevo.tiene_latch_fijo_propio());
        assert!(nuevo.is_kill_switch_active());
    }

    /// El limitador local de entradas y las cachés son de cada ejecutor: el
    /// sucesor nunca los hereda.
    #[test]
    fn n26_no_hereda_limitador_ni_caches() {
        let t = T0 + 1;
        let arena = self::arena();
        let previo = previo_con(&arena);
        let agotado = (0..100).any(|_| {
            matches!(previo.check_rate_limits(t), Err(ref e) if e.starts_with("LOCAL RATE LIMIT"))
        });
        assert!(agotado, "el limitador local del anterior se agota");
        let ahora = std::time::Instant::now();
        previo
            .symbol_filters
            .store(Arc::new(std::collections::HashMap::from([(
                "BTCUSDT".to_string(),
                SymbolFilter::default(),
            )])));
        previo.client.canal_palancas(true);
        let (_, marca) = previo.client.testigo_palanca("BTCUSDT");
        previo.active_leverage.lock().unwrap().insert(
            "BTCUSDT".into(),
            Arc::new(tokio::sync::Mutex::new(Some((5, marca)))),
        );
        if let Ok(mut cache) = previo.negative_symbol_cache.write() {
            cache.insert("N26USDT".to_string(), ahora);
        }
        *previo.espera_exchange_info_bloqueada() = Some(ahora);
        assert_eq!(previo.negative_symbol_cache_len(), 1, "cachés llenas");
        let nuevo = sucesor(&previo, &arena);
        assert!(
            nuevo.check_rate_limits(t).is_ok(),
            "el sucesor estrena su limitador"
        );
        assert!(nuevo.symbol_filters.load().is_empty());
        assert!(nuevo.active_leverage.lock().unwrap().is_empty());
        assert!(!nuevo.client.testigo_palanca("BTCUSDT").0);
        assert_eq!(nuevo.negative_symbol_cache_len(), 0);
        assert!(nuevo.espera_exchange_info_bloqueada().is_none());
    }

    /// Un solo reloj (CL-188, RV16-T): el freno compartido sigue a la arena del
    /// sucesor, que es el mismo Arc que la del anterior.
    #[test]
    fn n26_el_freno_compartido_sigue_el_reloj_del_sucesor() {
        let arena = arena();
        let previo = previo_con(&arena);
        let clon = previo.client().clone();
        let nuevo = sucesor(&previo, &arena);
        let otra = self::arena();
        otra.server_time_offset_ms
            .store(5_000_000, Ordering::Relaxed);
        nuevo.arena.store(Some(otra));
        let esperado = current_timestamp_ms().saturating_add(5_000_000);
        for (quien, ms) in [
            ("sucesor", nuevo.get_synced_timestamp()),
            ("freno del sucesor", nuevo.client().freno().ahora_ms()),
            ("rezagados del anterior", previo.get_synced_timestamp()),
            ("clones del anterior", clon.freno().ahora_ms()),
        ] {
            assert!(ms.abs_diff(esperado) < 1_000, "{quien}");
        }
    }

    /// Guarda de fuente: `sucesor_de` no toma ningún candado (se llama entre el
    /// `ocupada` y el `replace_executor` de `paso_transicion`, que toman la sesión
    /// y la puerta de publicación), hereda el kill-switch antes de cualquier
    /// salida (N58) y adopta las tres cosas sólo tras sus tres comprobaciones.
    #[test]
    fn n26_sucesor_de_no_toma_candados_y_comprueba_antes_de_compartir() {
        let produccion = include_str!("executor.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap_or("");
        let inicio = produccion.find("    pub fn sucesor_de(");
        assert!(inicio.is_some(), "corte de producción");
        let resto = &produccion[inicio.unwrap_or(0)..];
        let fin = resto.find("\n    }\n").map_or(resto.len(), |i| i + 6);
        let cuerpo = &resto[..fin];
        for prohibido in [".lock(", "_bloqueado(", ".write(", ".read("] {
            assert!(
                !cuerpo.contains(prohibido),
                "sucesor_de no toma candados: {prohibido}"
            );
        }
        let adopta = cuerpo.find("adoptar_freno_de(").unwrap_or(0);
        let latch = cuerpo.find("nuevo.kill_switch.store(true");
        let primera_salida = cuerpo.find("return (");
        assert!(
            latch.is_some_and(|l| primera_salida.is_some_and(|r| l < r)),
            "el kill-switch cruza en todas las ramas"
        );
        assert!(
            !cuerpo.contains("api_key.load()"),
            "la clave no decide: la cuota del peso y el 418 son de la IP"
        );
        for comprobacion in ["get_base_url()", "load_full()"] {
            let i = cuerpo.find(comprobacion);
            assert!(
                i.is_some_and(|i| i < adopta),
                "{comprobacion} antes de adoptar"
            );
        }
        let uso = cuerpo.find("nuevo.uso_exchange = Arc::clone(&previo.uso_exchange);");
        assert!(
            uso.is_some_and(|i| i > adopta),
            "el uso sólo tras adoptar el freno"
        );
    }
}

#[cfg(test)]
mod tests_dinero_r1e {
    use super::tomar_texto_si_nuevo;
    use std::sync::Mutex;

    /// (a) Un texto de una generacion anterior no se toma: la generacion no
    /// avanzo desde generacion_antes, asi que el cuerpo viejo queda intacto.
    #[test]
    fn r1e_texto_de_generacion_anterior_no_se_toma() {
        let hueco = Mutex::new((7u64, "cuerpo viejo".to_string()));
        assert_eq!(tomar_texto_si_nuevo(&hueco, 7), None);
        let slot = hueco.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(slot.0, 7);
        assert_eq!(slot.1, "cuerpo viejo");
    }

    /// (b) Un texto nuevo se toma una vez y la segunda llamada da None: el
    /// take deja el cuerpo vacio aunque la generacion siga mayor.
    #[test]
    fn r1e_texto_nuevo_se_toma_una_sola_vez() {
        let hueco = Mutex::new((8u64, "cuerpo nuevo".to_string()));
        assert_eq!(
            tomar_texto_si_nuevo(&hueco, 7),
            Some("cuerpo nuevo".to_string())
        );
        assert_eq!(tomar_texto_si_nuevo(&hueco, 7), None);
        let slot = hueco.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(slot.0, 8);
        assert!(slot.1.is_empty());
    }

    /// (c) Con el lock envenenado no hay panico: se entra al dato y la
    /// decision por generacion sigue valiendo.
    #[test]
    fn r1e_lock_envenenado_no_paniquea() {
        let hueco = Mutex::new((3u64, "poison".to_string()));
        let envenenado = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guardia = hueco.lock().unwrap_or_else(|e| e.into_inner());
            panic!("envenenar a proposito");
        }));
        assert!(envenenado.is_err());
        assert_eq!(tomar_texto_si_nuevo(&hueco, 2), Some("poison".to_string()));
        assert_eq!(tomar_texto_si_nuevo(&hueco, 3), None);
    }
}
