//! REGISTRO DE ÓRDENES (F1.5) — Máquina de estados del ciclo de vida de órdenes.
//!
//! QUÉ: memoria viva de TODA orden emitida: NEW → PARTIALLY_FILLED → FILLED /
//!      CANCELED / EXPIRED / REJECTED, con fills acumulados, avgPrice y comisiones.
//! POR QUÉ: sin esto los fills parciales y los acks eran invisibles (auditoría F1);
//!          maker-chase y reconciliación necesitan saber CUÁNTO se ejecutó realmente.
//! FUENTES: (1) OrderAck de REST (POST/GET), (2) ORDER_TRADE_UPDATE del user-data
//!          stream (F1.6). Ambos convergen aquí — única fuente de verdad local.
//! CONTENCIÓN: bloqueo corto por orden; NO está en el tick-path del motor de señales,
//!          solo en el camino de ejecución (decenas de ops/seg máx).

use crate::order_types::{FillReport, OrderAck};
use crate::PositionRiskEntry;
use std::collections::{hash_map::Entry, HashMap};
use std::sync::RwLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderStatus {
    New,
    PartiallyFilled,
    Filled,
    Canceled,
    Expired,
    Rejected,
    /// Estado no reconocido — se conserva el último conocido y se alerta.
    Unknown,
}

impl OrderStatus {
    pub fn parse(s: &str) -> OrderStatus {
        match s.trim().to_ascii_uppercase().as_str() {
            "NEW" => OrderStatus::New,
            "PARTIALLY_FILLED" => OrderStatus::PartiallyFilled,
            "FILLED" => OrderStatus::Filled,
            "CANCELED" => OrderStatus::Canceled,
            "EXPIRED" | "EXPIRED_IN_MATCH" => OrderStatus::Expired,
            "REJECTED" => OrderStatus::Rejected,
            _ => OrderStatus::Unknown,
        }
    }

    /// La orden puede seguir ejecutándose (decisiones de chase/cancel dependen de esto).
    pub fn is_active(self) -> bool {
        matches!(self, OrderStatus::New | OrderStatus::PartiallyFilled)
    }

    /// R3.4: Jerarquía monotónica del ciclo de vida de la orden.
    /// Impide que acks desordenados o eventos WS tardíos degraden un estado terminal o más avanzado.
    #[inline(always)]
    pub fn lifecycle_rank(self) -> u8 {
        match self {
            OrderStatus::Unknown => 0,
            OrderStatus::New => 1,
            OrderStatus::PartiallyFilled => 2,
            OrderStatus::Filled
            | OrderStatus::Canceled
            | OrderStatus::Expired
            | OrderStatus::Rejected => 3,
        }
    }

    /// Conservative merge, not a total ordering of exchange events. Filled is
    /// absorbing; another terminal label must not overwrite it on late arrival.
    /// Conflicts between other terminal labels retain the first known state.
    /// Event-time and identity conflict resolution remain separate contracts.
    fn merge(self, incoming: Self) -> Self {
        if self == Self::Filled || incoming == Self::Unknown {
            self
        } else if incoming == Self::Filled {
            incoming
        } else if self.lifecycle_rank() == 3 {
            self
        } else if incoming.lifecycle_rank() >= self.lifecycle_rank() {
            incoming
        } else {
            self
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrackedOrder {
    pub client_order_id: String,
    pub symbol: String,
    pub side: String,
    pub position_side: String,
    pub order_type: String,
    pub orig_qty: f64,
    pub executed_qty: f64,
    pub avg_price: f64,
    pub cum_quote: f64,
    pub total_commission: f64,
    pub ack_commission: f64,
    pub ws_commission: f64,
    /// MOD1/4-015 (INFORME-14): comisión por tradeId — la UNIÓN REST∪WS.
    /// REST y WS tienen cobertura de fills DISJUNTA en la práctica (WS pierde
    /// eventos en reconexiones; los GET traen snapshots): max(ack, ws)
    /// sub-contaba ~43% cuando cada canal veía fills distintos. El tradeId
    /// deduplica el solapamiento SIN perder la cobertura disjunta.
    pub fees_by_trade: HashMap<u64, f64>,
    /// Comisión de fills cuyo payload vino SIN tradeId (degradado), por canal:
    /// sin id no hay dedup exacto, se conserva el max() histórico.
    pub ack_fee_no_id: f64,
    pub ws_fee_no_id: f64,
    pub status: OrderStatus,
    pub order_id: u64,
    pub created_ms: u64,
    pub updated_ms: u64,
    /// Último fill (qty) — para detección de fills en vivo.
    pub last_fill_qty: f64,
    pub last_fill_price: f64,
    /// CAPITAL-UNICO V4G: marca del exchange (ms) del último fill conocido: la mayor entre la `T`
    /// de los fills del stream y el `updateTime` del ack con cantidad ejecutada. 0 = desconocida.
    /// El libro del dimensionable quita la comisión reservada de esta orden cuando el puente
    /// acepta un saldo con marca igual o mayor (ese saldo ya la incluye).
    pub marca_fill_ms: u64,
}

impl TrackedOrder {
    #[inline(always)]
    pub fn remaining_qty(&self) -> f64 {
        (self.orig_qty - self.executed_qty).max(0.0)
    }

    /// MOD1/4-015 (INFORME-14): total = Σ(comisiones por tradeId deduplicadas)
    /// + max(por-canalsin-id). La unión por tradeId recupera los fills de
    /// cobertura DISJUNTA entre REST y WS que el max(ack, ws) anterior
    /// descartaba (sub-cuenta ~43%); el max() sólo sobrevive para payloads
    /// degradados sin tradeId, donde no existe clave de dedup.
    /// That unidentified max/absolute-value heuristic does not establish exact
    /// REST/WS overlap or preserve native no-ID rebates. Labeled adoption
    /// estimates use a separate path and are not independent fill evidence.
    fn recompute_total_commission(&mut self) {
        let by_id: f64 = self.fees_by_trade.values().sum();
        self.total_commission = by_id + self.ack_fee_no_id.max(self.ws_fee_no_id);
    }

    /// F1-031: Proyección de la orden a un informe estructurado de ejecución.
    pub fn to_fill_report(&self) -> FillReport {
        FillReport {
            client_order_id: self.client_order_id.clone(),
            symbol: self.symbol.clone(),
            executed_qty: self.executed_qty,
            avg_price: self.avg_price,
            commission: self.total_commission,
            is_filled: self.status == OrderStatus::Filled,
            status: format!("{:?}", self.status),
        }
    }
}

/// Helper para deducir el lado Hedge/One-Way de órdenes adoptadas (#556)
/// FIX #737 & #1501: Detección exhaustiva de lado de posición Hedge Mode
pub fn infer_position_side(client_order_id: &str, side: &str) -> String {
    let upper = client_order_id.to_uppercase();

    // Explicit position side markers take priority
    if upper.contains("_L_")
        || upper.contains("LONG")
        || upper.contains("SCALP_L")
        || upper.contains("SWING_L")
        || upper.contains("POS_L")
    {
        return "LONG".to_string();
    }
    if upper.contains("_S_")
        || upper.contains("SHORT")
        || upper.contains("SCALP_S")
        || upper.contains("SWING_S")
        || upper.contains("POS_S")
    {
        return "SHORT".to_string();
    }

    // FIX #737: Close-position markers invert the side→positionSide mapping
    // A BUY that closes a position is closing a SHORT (not opening a LONG)
    // A SELL that closes a position is closing a LONG (not opening a SHORT)
    let is_close_order = upper.contains("CLOSE")
        || upper.contains("_TP_")
        || upper.contains("_SL_")
        || upper.ends_with("_TP")
        || upper.ends_with("_SL")
        || upper.contains("EXIT")
        || upper.contains("TRAIL")
        || upper.starts_with("RED_")
        || upper.contains("RED_");

    if is_close_order {
        if side.eq_ignore_ascii_case("BUY") {
            return "SHORT".to_string(); // Closing SHORT position
        } else if side.eq_ignore_ascii_case("SELL") {
            return "LONG".to_string(); // Closing LONG position
        }
    }

    // Default: opening orders follow the natural mapping
    if side.eq_ignore_ascii_case("BUY") {
        "LONG".to_string()
    } else if side.eq_ignore_ascii_case("SELL") {
        "SHORT".to_string()
    } else {
        "BOTH".to_string()
    }
}

/// Evento normalizado de ORDER_TRADE_UPDATE (WS privado de Binance).
#[derive(Debug, Clone)]
pub struct TradeUpdate {
    pub client_order_id: String,
    pub symbol: String,
    pub side: String,
    pub position_side: String,
    pub order_type: String,
    pub execution_type: String,
    pub order_id: u64,
    pub status: OrderStatus,
    pub orig_qty: f64,
    pub cumulative_filled_qty: f64,
    pub last_filled_qty: f64,
    pub last_filled_price: f64,
    pub avg_price: f64,
    pub commission: f64,
    pub commission_asset: String,
    /// tradeId del exchange (`t` en ORDER_TRADE_UPDATE): deduplica el mismo
    /// fill reportado por REST y WS sin perder la cobertura disjunta
    /// (MOD1/4-015). 0 = payload degradado.
    pub trade_id: u64,
    pub trade_time_ms: u64,
}

#[derive(Debug, Default)]
pub struct RegistryStats {
    pub total: usize,
    pub active: usize,
    pub filled: usize,
    pub partially_filled: usize,
    pub canceled: usize,
    pub rejected: usize,
    pub expired: usize,
    pub unknown_status: usize,
}

tokio::task_local! {
    /// Sólo durante el despacho del cierre del núcleo y sus reintentos.
    pub static CIERRE_LOCAL: Option<crate::trade_accounting::EntradaCierre>;
}
/// Sólo ejecuciones nuevas del stream de esta cuenta. No altera las reservas ni alimenta a Kelly.
#[derive(Clone, Copy, Default)]
pub struct ResumenEjecuciones {
    pub bruto: f64,
    pub comisiones: f64,
    pub aplanadas: usize,
}

type Aplanado = (std::time::Instant, PositionRiskEntry, Option<usize>, f64);

#[derive(Default)]
struct RegistryState {
    resumen: ResumenEjecuciones,
    aplanados: HashMap<String, Aplanado>,
    by_client: HashMap<String, TrackedOrder>,
    // Clave Binance → cliente para la purga y si ya llegó precio por WS.
    ws_trades: HashMap<(String, u64, u64), (String, bool)>,
    entradas_cierre: HashMap<String, Option<crate::trade_accounting::EntradaCierre>>,
    // CAPITAL-UNICO V4I (INV-E): marca (T) del evento terminal de cada orden en el stream.
    // Cubre toda su ejecucion; el updateTime de un ACK acumulado no se guarda aqui.
    marcas_terminales: HashMap<String, u64>,
    // Mismo ciclo de vida que la orden, incluidos parciales WS tras el ACK.
    paredes: HashMap<String, (String, bool, crate::paredes::Lectura)>,
}

pub struct OrderRegistry {
    orders: RwLock<RegistryState>,
    /// CAPITAL-UNICO V4J (punto 1): observador de cada intencion registrada, para las pruebas
    /// de la frontera del transporte (una barrera determinista entre el registro de la intencion
    /// y la entrega). Produccion no lo fija.
    observador_de_intencion: std::sync::OnceLock<Box<dyn Fn(&str) + Send + Sync>>,
}

impl Default for OrderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl OrderRegistry {
    pub fn new() -> Self {
        Self {
            orders: RwLock::new(RegistryState::default()),
            observador_de_intencion: std::sync::OnceLock::new(),
        }
    }

    /// Sólo vincula el UUID con la pierna leída. No crea una orden activa ni acredita un fill.
    pub fn vincular_aplanado(&self, id: &str, p: &PositionRiskEntry, ranura: Option<usize>) {
        let mut mapa = self.orders.write().unwrap_or_else(|e| e.into_inner());
        let dato = (std::time::Instant::now(), p.clone(), ranura, 0.0);
        mapa.aplanados.insert(id.to_owned(), dato);
    }

    pub(crate) fn precio_aplanado(&self, u: &TradeUpdate) -> Option<(f64, Option<usize>, bool)> {
        let mut mapa = self.orders.write().unwrap_or_else(|e| e.into_inner());
        let terminal = mapa.by_client.get(&u.client_order_id)?.status == OrderStatus::Filled;
        let (_, p, ranura, vista) = mapa.aplanados.get_mut(&u.client_order_id)?;
        (p.symbol == u.symbol
            && u.order_type == "MARKET"
            && u.side == if p.is_long() { "SELL" } else { "BUY" }
            && (u.position_side == "BOTH"
                || u.position_side == if p.is_long() { "LONG" } else { "SHORT" })
            && u.orig_qty > 0.0
            && u.orig_qty <= p.position_amt.abs()
            && u.last_filled_qty <= u.cumulative_filled_qty
            && u.cumulative_filled_qty <= u.orig_qty)
            .then(|| {
                *vista += u.last_filled_qty;
                let completa = (*vista - u.orig_qty).abs() <= u.orig_qty * 1e-12;
                (p.entry_price, *ranura, completa && terminal)
            })
    }

    pub(crate) fn sumar_ejecucion(&self, bruto: f64, comision: Option<f64>, aplanada: bool) {
        let mut mapa = self.orders.write().unwrap_or_else(|e| e.into_inner());
        mapa.resumen.bruto += bruto;
        mapa.resumen.comisiones += comision.unwrap_or(f64::NAN);
        mapa.resumen.aplanadas += usize::from(aplanada);
    }

    pub fn resumen_ejecuciones(&self) -> ResumenEjecuciones {
        let mapa = self.orders.read().unwrap_or_else(|e| e.into_inner());
        mapa.resumen
    }

    /// V4J: fija el observador de intenciones (solo el primero vale; ver el campo).
    pub fn observar_intenciones(&self, f: impl Fn(&str) + Send + Sync + 'static) {
        let _ = self.observador_de_intencion.set(Box::new(f));
    }

    pub fn guardar_paredes(
        &self,
        orden: &crate::entry_dispatch::EntryRequest<'_>,
        lectura: crate::paredes::Lectura,
    ) {
        let mut estado = self.orders.write().unwrap_or_else(|p| p.into_inner());
        estado.paredes.insert(
            orden.client_order_id.to_owned(),
            (orden.symbol.to_owned(), orden.is_long, lectura),
        );
    }

    pub fn heredar_paredes(&self, padre: &str, hija: &str) {
        let mut estado = self.orders.write().unwrap_or_else(|p| p.into_inner());
        if let Some(contexto) = estado.paredes.get(padre).cloned() {
            estado.paredes.insert(hija.to_owned(), contexto);
        }
    }

    pub fn paredes_de_entrada(
        &self,
        id: &str,
        simbolo: &str,
        lado: &str,
    ) -> Option<crate::paredes::Lectura> {
        let estado = self.orders.read().unwrap_or_else(|p| p.into_inner());
        let (s, compra, lectura) = estado.paredes.get(id)?;
        (s == simbolo && lado.eq_ignore_ascii_case(if *compra { "BUY" } else { "SELL" }))
            .then_some(*lectura)
    }

    /// Registra la intención ANTES del envío (si el POST muere en red, la orden
    /// queda referenciada por clientOrderId para query de resolución).
    pub fn register_intent(
        &self,
        client_order_id: &str,
        symbol: &str,
        side: &str,
        position_side: &str,
        order_type: &str,
        quantity: f64,
        now_ms: u64,
    ) {
        // FIX #1500: Acceso resiliente a RwLock libre de pánicos por envenenamiento
        let mut map = self.orders.write().unwrap_or_else(|p| p.into_inner());
        map.by_client
            .entry(client_order_id.to_string())
            .or_insert_with(|| TrackedOrder {
                client_order_id: client_order_id.to_string(),
                symbol: symbol.to_string(),
                side: side.to_string(),
                position_side: position_side.to_string(),
                order_type: order_type.to_string(),
                orig_qty: quantity,
                executed_qty: 0.0,
                avg_price: 0.0,
                cum_quote: 0.0,
                total_commission: 0.0,
                ack_commission: 0.0,
                ws_commission: 0.0,
                fees_by_trade: HashMap::new(),
                ack_fee_no_id: 0.0,
                ws_fee_no_id: 0.0,
                status: OrderStatus::New,
                order_id: 0,
                created_ms: now_ms,
                updated_ms: now_ms,
                last_fill_qty: 0.0,
                last_fill_price: 0.0,
                marca_fill_ms: 0,
            });
        if let Ok(entrada) = CIERRE_LOCAL.try_with(|e| *e) {
            map.entradas_cierre
                .insert(client_order_id.to_owned(), entrada);
        }
        drop(map);
        if let Some(f) = self.observador_de_intencion.get() {
            f(client_order_id);
        }
    }

    /// CL-39b: un rechazo FIRME del exchange (la orden nunca existió) cierra
    /// la intención registrada antes del envío; sin esto quedaba en `New`
    /// para siempre (nadie la purga) y la reconciliación la reportaba en cada
    /// ciclo. Sólo toca una intención local pura: `New`, sin `order_id` ni
    /// ejecución. Una orden que el exchange ya reconoció no se toca.
    pub fn mark_local_reject(&self, client_order_id: &str, now_ms: u64) -> bool {
        let mut map = self.orders.write().unwrap_or_else(|p| p.into_inner());
        match map.by_client.get_mut(client_order_id) {
            Some(o) if o.status == OrderStatus::New && o.order_id == 0 && o.executed_qty == 0.0 => {
                o.status = OrderStatus::Rejected;
                o.updated_ms = now_ms;
                true
            }
            _ => false,
        }
    }

    /// Aplica un ack REST (respuesta de POST o GET /fapi/v1/order).
    pub fn apply_ack(&self, ack: &OrderAck, now_ms: u64) {
        self.apply_ack_internal(ack, None, now_ms);
    }

    /// A current-rate adoption estimate is not an independently identified fill.
    /// Keep its sign under the same write lock, outside native REST/WS dedup.
    /// No automatic historical-fee correction is implied by this synthetic ID.
    pub fn adopt_estimated_ack(&self, ack: &OrderAck, estimated_fee: f64, now_ms: u64) -> bool {
        if !estimated_fee.is_finite()
            || !ack.client_order_id.starts_with("adopted_")
            || ack.order_type != "ADOPTED_ESTIMATE"
            || ack.order_id != 0
            || ack.status != "FILLED"
            || !matches!(ack.side.as_str(), "BUY" | "SELL")
            || ack.symbol.is_empty()
            || !ack.executed_qty.is_finite()
            || ack.executed_qty <= 0.0
            || ack.orig_qty != ack.executed_qty
            || !ack.avg_price.is_finite()
            || ack.avg_price <= 0.0
            || !ack.cum_quote.is_finite()
            || ack.cum_quote != ack.executed_qty * ack.avg_price
            || ack.fills.len() != 1
            || ack.fills.iter().any(|fill| {
                fill.trade_id != 0
                    || fill.qty != ack.executed_qty
                    || fill.price != ack.avg_price
                    || fill.commission != estimated_fee
            })
        {
            return false;
        }
        self.apply_ack_internal(ack, Some(estimated_fee), now_ms)
    }

    fn apply_ack_internal(&self, ack: &OrderAck, estimated_fee: Option<f64>, now_ms: u64) -> bool {
        let mut map = self.orders.write().unwrap_or_else(|p| p.into_inner());
        let pos_side = infer_position_side(&ack.client_order_id, &ack.side);
        let entry = map
            .by_client
            .entry(ack.client_order_id.clone())
            .or_insert_with(|| TrackedOrder {
                client_order_id: ack.client_order_id.clone(),
                symbol: ack.symbol.clone(),
                side: ack.side.clone(),
                position_side: pos_side.clone(),
                order_type: ack.order_type.clone(),
                orig_qty: ack.orig_qty,
                executed_qty: 0.0,
                avg_price: 0.0,
                cum_quote: 0.0,
                total_commission: 0.0,
                ack_commission: 0.0,
                ws_commission: 0.0,
                fees_by_trade: HashMap::new(),
                ack_fee_no_id: 0.0,
                ws_fee_no_id: 0.0,
                status: OrderStatus::New,
                order_id: 0,
                created_ms: now_ms,
                updated_ms: now_ms,
                last_fill_qty: 0.0,
                last_fill_price: 0.0,
                marca_fill_ms: 0,
            });
        if estimated_fee.is_some()
            && (entry.order_id != 0
                || entry.order_type != "ADOPTED_ESTIMATE"
                || !entry.fees_by_trade.is_empty()
                || entry.ws_fee_no_id != 0.0
                || !entry.symbol.eq_ignore_ascii_case(&ack.symbol)
                || (entry.executed_qty > 0.0 && entry.executed_qty != ack.executed_qty)
                || (entry.avg_price > 0.0 && entry.avg_price != ack.avg_price))
        {
            return false;
        }
        if entry.position_side.is_empty() {
            entry.position_side = pos_side;
        }
        // Invariantes: executed_qty y avg_price del exchange son la verdad.
        // Quantity, average and quote describe the same cumulative observation.
        // A smaller cumulative snapshot cannot supply a newer average/notional.
        if ack.executed_qty.is_finite() && ack.executed_qty > 0.0 && ack.update_time > 0 {
            entry.marca_fill_ms = entry.marca_fill_ms.max(ack.update_time);
        }
        if ack.executed_qty.is_finite() && ack.executed_qty >= entry.executed_qty {
            if ack.avg_price.is_finite() && ack.avg_price > 0.0 {
                entry.avg_price = ack.avg_price;
            } else if ack.executed_qty > entry.executed_qty
                && *crate::trade_accounting::PRECIO_REAL_KELLY
            {
                let media = ack.cum_quote / ack.executed_qty;
                entry.avg_price = if media.is_finite() && media > 0.0 {
                    media
                } else {
                    0.0
                };
            }
            entry.executed_qty = ack.executed_qty;
            if ack.cum_quote.is_finite() && ack.cum_quote > 0.0 {
                entry.cum_quote = ack.cum_quote;
            }
        }
        if ack.order_id > 0 {
            entry.order_id = ack.order_id;
        }
        if let Some(estimate) = estimated_fee {
            // No-ID native max/abs heuristics do not apply to this labeled estimate.
            entry.ack_commission = estimate;
            entry.ack_fee_no_id = estimate;
            entry.total_commission = estimate;
        } else {
            // R3.4: Deduplicación REST vs WS — un ack REST trae la comisión acumulada en fills.
            let fills_commission: f64 = ack.fills.iter().map(|f| f.commission).sum();
            if fills_commission.is_finite() && fills_commission > entry.ack_commission {
                entry.ack_commission = fills_commission;
            }
            // MOD1/4-015 (INFORME-14): además del canal acumulado, cada fill con
            // tradeId entra al mapa de unión — deduplica el solapamiento con WS y
            // conserva los fills que SOLO este canal vio.
            let mut no_id_sum = 0.0f64;
            for f in &ack.fills {
                if f.trade_id != 0 {
                    if f.commission.is_finite() {
                        entry.fees_by_trade.insert(f.trade_id, f.commission);
                    }
                } else {
                    no_id_sum += f.commission.abs();
                }
            }
            if no_id_sum > entry.ack_fee_no_id {
                entry.ack_fee_no_id = no_id_sum;
            }
            entry.recompute_total_commission();
        }

        // R3.4: Monotonic status guard — impedir que acks tardíos o de retries degraden estados terminales
        let new_status = OrderStatus::parse(&ack.status);
        entry.status = entry.status.merge(new_status);
        entry.updated_ms = now_ms;
        true
    }

    /// Aplica un ORDER_TRADE_UPDATE del user-data stream.
    /// Los eventos WS llegan por fill: acumular comisión, no sobrescribirla.
    pub fn apply_trade_update(&self, u: &TradeUpdate, now_ms: u64) {
        let _ = self.apply_trade_update_for_accounting(u, now_ms);
    }

    /// Fill nuevo, origen en el núcleo y recibo de la entrada atribuible.
    pub(crate) fn apply_trade_update_for_accounting(
        &self,
        u: &TradeUpdate,
        now_ms: u64,
    ) -> (bool, bool, Option<crate::trade_accounting::EntradaCierre>) {
        let mut map = self.orders.write().unwrap_or_else(|p| p.into_inner());
        let RegistryState {
            by_client,
            ws_trades,
            marcas_terminales,
            entradas_cierre,
            ..
        } = &mut *map;
        if matches!(
            u.status,
            OrderStatus::Filled | OrderStatus::Canceled | OrderStatus::Expired
        ) && u.trade_time_ms > 0
        {
            let m = marcas_terminales
                .entry(u.client_order_id.clone())
                .or_insert(0);
            *m = (*m).max(u.trade_time_ms);
        }
        // FIX #1303: Priorizar posición explícita del Exchange si está disponible
        let pos_side = if !u.position_side.is_empty() {
            u.position_side.clone()
        } else {
            infer_position_side(&u.client_order_id, &u.side)
        };
        let entry = by_client
            .entry(u.client_order_id.clone())
            .or_insert_with(|| TrackedOrder {
                client_order_id: u.client_order_id.clone(),
                symbol: u.symbol.clone(),
                side: u.side.clone(),
                position_side: pos_side.clone(),
                order_type: u.order_type.clone(),
                orig_qty: u.orig_qty,
                executed_qty: 0.0,
                avg_price: 0.0,
                cum_quote: 0.0,
                total_commission: 0.0,
                ack_commission: 0.0,
                ws_commission: 0.0,
                fees_by_trade: HashMap::new(),
                ack_fee_no_id: 0.0,
                ws_fee_no_id: 0.0,
                status: OrderStatus::New,
                order_id: u.order_id,
                created_ms: now_ms,
                updated_ms: now_ms,
                last_fill_qty: 0.0,
                last_fill_price: 0.0,
                marca_fill_ms: 0,
            });
        let recibo = entradas_cierre.get(&u.client_order_id);
        let entrada = recibo.copied().flatten().filter(|e| {
            entry.symbol == u.symbol
                && entry.side == u.side
                && entry.order_type == u.order_type
                && (entry.order_id == 0 || u.order_id == 0 || entry.order_id == u.order_id)
                && u.orig_qty == entry.orig_qty
                && entry.orig_qty <= e.cantidad
                && u.last_filled_qty <= entry.orig_qty
                && u.cumulative_filled_qty <= entry.orig_qty
        });
        if entry.position_side.is_empty() {
            entry.position_side = pos_side;
        }
        if u.order_id > 0 {
            entry.order_id = u.order_id;
        }
        if u.cumulative_filled_qty.is_finite() && u.cumulative_filled_qty >= entry.executed_qty {
            if u.avg_price.is_finite() && u.avg_price > 0.0 {
                entry.avg_price = u.avg_price;
            } else if u.cumulative_filled_qty > entry.executed_qty
                && *crate::trade_accounting::PRECIO_REAL_KELLY
            {
                // Sin ap sólo se puede reconstruir la media si no falta ningún trozo.
                let antes = entry.executed_qty;
                let total = u.cumulative_filled_qty;
                entry.avg_price = if (antes + u.last_filled_qty - total).abs()
                    <= total * f64::EPSILON
                    && (antes == 0.0 || entry.avg_price > 0.0)
                    && u.last_filled_price.is_finite()
                    && u.last_filled_price > 0.0
                {
                    (antes * entry.avg_price + u.last_filled_qty * u.last_filled_price) / total
                } else {
                    0.0
                };
            }
            entry.executed_qty = u.cumulative_filled_qty;
        } else {
            // Fill desordenado (WS llega antes que un ack viejo): conservar el máximo.
            println!(
                "⚠️ [REGISTRY] TradeUpdate con cumulativeFilled {} < conocido {} para {}",
                u.cumulative_filled_qty, entry.executed_qty, u.client_order_id
            );
        }
        let valid_fee =
            u.last_filled_qty.is_finite() && u.last_filled_qty > 0.0 && u.commission.is_finite();
        let priced_fill = u.last_filled_price.is_finite() && u.last_filled_price > 0.0;
        let (book_fee, new_fill) = if !valid_fee {
            (false, false)
        } else if u.trade_id == 0 || u.order_id == 0 {
            (true, priced_fill)
        } else {
            match ws_trades.entry((u.symbol.clone(), u.order_id, u.trade_id)) {
                Entry::Vacant(first) => {
                    first.insert((u.client_order_id.clone(), priced_fill));
                    (true, priced_fill)
                }
                Entry::Occupied(mut seen) => {
                    let journal = priced_fill && !seen.get().1;
                    seen.get_mut().1 |= priced_fill;
                    (false, journal)
                }
            }
        };
        // R3.4: Comisión acumulativa por fill WS + deduplicación con ACK REST
        if book_fee {
            // MOD1/4-015 (INFORME-14): fill con tradeId → unión por id (el
            // mismo fill que REST ya reportó SOBRESCRIBE, no duplica; un fill
            // que REST NO vio se SUMA — antes el max() lo descartaba).
            if u.trade_id != 0 {
                entry.ws_commission += u.commission;
                entry.fees_by_trade.insert(u.trade_id, u.commission);
            } else if u.commission > 0.0 {
                // Degraded no-ID observations retain the historical heuristic.
                // Their exact overlap and signed rebates are still unresolved.
                entry.ws_commission += u.commission;
                entry.ws_fee_no_id += u.commission.abs();
            }
        }
        entry.recompute_total_commission();

        if u.execution_type.is_empty() || u.execution_type == "TRADE" || u.last_filled_qty > 0.0 {
            entry.last_fill_qty = u.last_filled_qty;
            entry.last_fill_price = u.last_filled_price;
        }
        if u.last_filled_qty.is_finite() && u.last_filled_qty > 0.0 && u.trade_time_ms > 0 {
            entry.marca_fill_ms = entry.marca_fill_ms.max(u.trade_time_ms);
        }

        // R3.4: Monotonic status guard — impedir que actualizaciones WS desordenadas degraden estados terminales
        entry.status = entry.status.merge(u.status);
        entry.updated_ms = now_ms;
        (new_fill, recibo.is_some(), entrada)
    }

    /// CAPITAL-UNICO V4I (INV-E): la marca del evento terminal de la orden en el stream, la unica
    /// que cubre toda su ejecucion para el libro del dimensionable.
    pub fn marca_terminal(&self, client_order_id: &str) -> Option<u64> {
        self.orders
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .marcas_terminales
            .get(client_order_id)
            .copied()
            .filter(|m| *m > 0)
    }

    pub fn get(&self, client_order_id: &str) -> Option<TrackedOrder> {
        self.orders
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .by_client
            .get(client_order_id)
            .cloned()
    }

    /// F1-031: Obtiene el informe de ejecución real de una orden conocida.
    pub fn get_fill_report(&self, client_order_id: &str) -> Option<FillReport> {
        self.get(client_order_id).map(|o| o.to_fill_report())
    }

    pub fn get_status(&self, client_order_id: &str) -> Option<OrderStatus> {
        self.orders
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .by_client
            .get(client_order_id)
            .map(|o| o.status)
    }

    /// Todas las órdenes vivas en el registro global (para reconciliación O(N)).
    pub fn active_orders(&self) -> Vec<TrackedOrder> {
        let map = self.orders.read().unwrap_or_else(|p| p.into_inner());
        map.by_client
            .values()
            .filter(|o| o.status.is_active())
            .cloned()
            .collect()
    }

    pub fn stats(&self) -> RegistryStats {
        let map = self.orders.read().unwrap_or_else(|p| p.into_inner());
        let mut s = RegistryStats::default();
        s.total = map.by_client.len();
        for o in map.by_client.values() {
            match o.status {
                OrderStatus::New | OrderStatus::PartiallyFilled => s.active += 1,
                OrderStatus::Filled => s.filled += 1,
                OrderStatus::Canceled => s.canceled += 1,
                OrderStatus::Rejected => s.rejected += 1,
                OrderStatus::Expired => s.expired += 1,
                OrderStatus::Unknown => s.unknown_status += 1,
            }
            if o.status == OrderStatus::PartiallyFilled {
                s.partially_filled += 1;
            }
        }
        s
    }

    /// Purga órdenes terminadas con `updated_ms` estrictamente anterior al timestamp de corte `cutoff_timestamp_ms`.
    pub fn prune_terminated(&self, cutoff_timestamp_ms: u64) -> usize {
        let mut map = self.orders.write().unwrap_or_else(|p| p.into_inner());
        let RegistryState {
            by_client,
            ws_trades,
            marcas_terminales,
            entradas_cierre,
            paredes,
            aplanados,
            ..
        } = &mut *map;
        aplanados.retain(|_, (t, ..)| t.elapsed().as_secs() < 3600);
        let before = by_client.len();
        by_client.retain(|_, o| o.status.is_active() || o.updated_ms >= cutoff_timestamp_ms);
        ws_trades.retain(|_, (cliente, _)| by_client.contains_key(cliente));
        entradas_cierre.retain(|cliente, _| by_client.contains_key(cliente));
        marcas_terminales.retain(|client_id, _| by_client.contains_key(client_id));
        paredes.retain(|id, (_, _, l)| {
            by_client.contains_key(id) || l.instante_ms as u64 >= cutoff_timestamp_ms
        });
        before - by_client.len()
    }

    /// Identifica órdenes activas que han excedido su tiempo de vida máximo
    /// (stale timeout) y las marca de estado DESCONOCIDO.
    /// FIX #613: Evalúa tanto updated_ms como created_ms para no tocar
    /// órdenes activas que siguen recibiendo fills.
    ///
    /// TRIAJE B (GLM 107) — FAIL-CLOSED, no fabricación: un timeout LOCAL
    /// es AUSENCIA DE EVIDENCIA, no una expiración del exchange. Antes se
    /// escribía `OrderStatus::Expired` — un estado del wire ("EXPIRED" del
    /// exchange, rank terminal 3) — con dos daños: (i) el terminal
    /// fabricado ABSORBÍA evidencia real tardía (`merge` retiene el rank
    /// mayor: un ack posterior con PARTIALLY_FILLED no podía aterrizar);
    /// (ii) `await_resolution` convertía el silencio en `Rejected`
    /// (riesgo de re-entrada si la orden seguía viva allá). Con `Unknown`
    /// (rank 0, merge lo deja pasar) la evidencia real SIEMPRE aterriza, y
    /// `await_resolution` ya maneja Unknown correctamente: sigue esperando
    /// → Timeout → `resolve_via_rest` consulta la verdad por REST.
    /// Superficie auxiliar (0 call-sites de producción) ⇒ sin oráculo.
    /// Cancel-and-reconcile para órdenes acked enmudecidas (llamadas REST
    /// activas) tocaría conducta viva — ola futura con oráculo si el
    /// consejo la pide.
    pub fn cleanup_stale_orders(&self, max_active_age_ms: u64, now_ms: u64) -> Vec<TrackedOrder> {
        let mut map = self.orders.write().unwrap_or_else(|p| p.into_inner());
        let mut stale = Vec::new();
        for order in map.by_client.values_mut() {
            if order.status.is_active()
                && now_ms.saturating_sub(order.updated_ms) > max_active_age_ms
                && now_ms.saturating_sub(order.created_ms) > max_active_age_ms
            {
                order.status = OrderStatus::Unknown;
                order.updated_ms = now_ms;
                stale.push(order.clone());
            }
        }
        stale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f2_un_aplanado_exige_orden_lado_y_suma_de_parciales() {
        let registro = OrderRegistry::new();
        let posicion = PositionRiskEntry {
            symbol: "VETUSDT".into(),
            position_side: "SHORT".into(),
            position_amt: -1187.0,
            entry_price: 0.004311,
            ..Default::default()
        };
        let mut actualizacion = TradeUpdate {
            client_order_id: "ajena".into(),
            symbol: posicion.symbol.clone(),
            side: "BUY".into(),
            position_side: "SHORT".into(),
            order_type: "MARKET".into(),
            execution_type: "TRADE".into(),
            order_id: 123,
            status: OrderStatus::Filled,
            orig_qty: 1187.0,
            cumulative_filled_qty: 1187.0,
            last_filled_qty: 187.0,
            last_filled_price: 0.004259,
            avg_price: 0.004259,
            commission: 0.0003,
            commission_asset: "USDT".into(),
            trade_id: 2,
            trade_time_ms: 3,
        };
        registro.vincular_aplanado("propia", &posicion, Some(0));
        assert_eq!(registro.precio_aplanado(&actualizacion), None);
        actualizacion.client_order_id = "propia".into();
        registro.apply_trade_update(&actualizacion, 3);
        actualizacion.side = "SELL".into();
        assert_eq!(registro.precio_aplanado(&actualizacion), None);
        actualizacion.side = "BUY".into();
        assert_eq!(
            registro.precio_aplanado(&actualizacion),
            Some((0.004311, Some(0), false))
        );
        actualizacion.trade_id = 1;
        actualizacion.last_filled_qty = 1000.0;
        actualizacion.cumulative_filled_qty = 1000.0;
        actualizacion.status = OrderStatus::PartiallyFilled;
        registro.apply_trade_update(&actualizacion, 4);
        assert_eq!(
            registro.precio_aplanado(&actualizacion),
            Some((0.004311, Some(0), true))
        );
    }

    /// CL-39b: el rechazo firme cierra sólo una intención local pura; la
    /// purga de terminales la retira después.
    #[test]
    fn cl39b_el_rechazo_firme_cierra_solo_la_intencion_local() {
        let r = OrderRegistry::new();
        r.register_intent("ioc-1", "BTCUSDT", "BUY", "LONG", "LIMIT", 1.0, 1_000);
        assert!(r.mark_local_reject("ioc-1", 2_000));
        assert_eq!(r.get_status("ioc-1"), Some(OrderStatus::Rejected));
        assert!(r.active_orders().is_empty());
        assert_eq!(r.prune_terminated(3_000), 1);

        // Una orden que el exchange ya reconoció (order_id) no se toca.
        r.register_intent("ioc-2", "BTCUSDT", "BUY", "LONG", "LIMIT", 1.0, 1_000);
        r.apply_ack(
            &OrderAck {
                order_id: 7,
                ..ack("ioc-2", "NEW", 0.0, 0.0)
            },
            1_500,
        );
        assert!(!r.mark_local_reject("ioc-2", 2_000));
        assert_eq!(r.get_status("ioc-2"), Some(OrderStatus::New));
        assert!(!r.mark_local_reject("desconocida", 2_000));
    }

    fn ack(id: &str, status: &str, executed: f64, avg: f64) -> OrderAck {
        OrderAck {
            client_order_id: id.to_string(),
            symbol: "BTCUSDT".into(),
            status: status.to_string(),
            side: "BUY".into(),
            order_type: "LIMIT".into(),
            orig_qty: 2.0,
            executed_qty: executed,
            avg_price: avg,
            cum_quote: executed * avg,
            ..Default::default()
        }
    }

    #[test]
    fn lifecycle_partial_to_filled_via_ws() {
        let reg = OrderRegistry::new();
        reg.register_intent("o1", "BTCUSDT", "BUY", "LONG", "LIMIT", 2.0, 1000);
        reg.apply_ack(&ack("o1", "PARTIALLY_FILLED", 0.5, 60000.0), 1100);

        let o = reg.get("o1").unwrap();
        assert_eq!(o.status, OrderStatus::PartiallyFilled);
        assert!((o.executed_qty - 0.5).abs() < 1e-12);

        // WS: segundo fill de 0.5 con comisión 0.0001 y cierre FILLED
        reg.apply_trade_update(
            &TradeUpdate {
                client_order_id: "o1".into(),
                symbol: "BTCUSDT".into(),
                side: "BUY".into(),
                position_side: "LONG".into(),
                order_type: "LIMIT".into(),
                execution_type: "TRADE".into(),
                order_id: 42,
                status: OrderStatus::Filled,
                orig_qty: 2.0,
                cumulative_filled_qty: 1.0,
                last_filled_qty: 0.5,
                last_filled_price: 60100.0,
                avg_price: 60050.0,
                commission: 0.0001,
                commission_asset: "BNB".into(),
                trade_id: 0,
                trade_time_ms: 1200,
            },
            1200,
        );
        let o = reg.get("o1").unwrap();
        assert_eq!(o.status, OrderStatus::Filled);
        assert!((o.executed_qty - 1.0).abs() < 1e-12);
        assert!((o.avg_price - 60050.0).abs() < 1e-12);
        assert!((o.total_commission - 0.0001).abs() < 1e-12);
    }

    #[test]
    fn orphan_ws_update_adopts_order() {
        let reg = OrderRegistry::new();
        reg.apply_trade_update(
            &TradeUpdate {
                client_order_id: "huérfana".into(),
                symbol: "ETHUSDT".into(),
                side: "SELL".into(),
                position_side: "SHORT".into(),
                order_type: "STOP_MARKET".into(),
                execution_type: "TRADE".into(),
                order_id: 7,
                status: OrderStatus::Filled,
                orig_qty: 1.0,
                cumulative_filled_qty: 1.0,
                last_filled_qty: 1.0,
                last_filled_price: 3000.0,
                avg_price: 3000.0,
                commission: 0.0002,
                commission_asset: "USDT".into(),
                trade_id: 0,
                trade_time_ms: 1,
            },
            1,
        );
        let o = reg
            .get("huérfana")
            .expect("evento WS de orden desconocida se adopta");
        assert_eq!(o.status, OrderStatus::Filled);
        assert_eq!(o.order_id, 7);
    }

    #[test]
    fn stale_ack_does_not_regress_executed_qty() {
        let reg = OrderRegistry::new();
        reg.apply_ack(&ack("o2", "PARTIALLY_FILLED", 1.0, 60000.0), 100);
        // Ack REST viejo llega tarde con menos ejecutado: no debe regresar.
        reg.apply_ack(&ack("o2", "PARTIALLY_FILLED", 0.5, 59000.0), 200);
        let o = reg.get("o2").unwrap();
        assert!(
            (o.executed_qty - 1.0).abs() < 1e-12,
            "executed_qty no debe regresar"
        );
    }

    #[test]
    fn stats_and_prune() {
        let reg = OrderRegistry::new();
        reg.apply_ack(&ack("a", "FILLED", 1.0, 1.0), 100);
        reg.apply_ack(&ack("b", "CANCELED", 0.0, 0.0), 100);
        reg.apply_ack(&ack("c", "NEW", 0.0, 0.0), 100);
        let s = reg.stats();
        assert_eq!((s.total, s.active, s.filled, s.canceled), (3, 1, 1, 1));
        assert_eq!(reg.prune_terminated(500), 2);
        assert_eq!(reg.stats().total, 1);
    }

    #[test]
    fn test_cleanup_stale_orders() {
        let reg = OrderRegistry::new();
        reg.register_intent("o_active", "BTCUSDT", "BUY", "LONG", "LIMIT", 1.0, 1000);
        reg.register_intent("o_stale", "BTCUSDT", "BUY", "LONG", "LIMIT", 1.0, 100);

        // A t=2000 ms, con max_age=500 ms, ambas edades (100 y 1000) superan
        // el umbral: ambas pasan a Unknown (TRIAJE B/GLM 107: timeout local
        // = estado DESCONOCIDO, no fabrica expiración del exchange).
        let stale = reg.cleanup_stale_orders(500, 2000);
        assert_eq!(stale.len(), 2);
        assert_eq!(reg.get("o_stale").unwrap().status, OrderStatus::Unknown);
        assert_eq!(reg.get("o_active").unwrap().status, OrderStatus::Unknown);
        // La evidencia real tardía NO es absorbida: un ack PARTIALLY_FILLED
        // posterior aterriza sobre el Unknown (rank 0 lo deja pasar) — el
        // contrato que el Expired fabricado (rank 3) violaba.
        reg.apply_ack(&ack("o_stale", "PARTIALLY_FILLED", 1.0, 60000.0), 2100);
        assert_eq!(
            reg.get("o_stale").unwrap().status,
            OrderStatus::PartiallyFilled,
            "el ack real tardío aterriza sobre el timeout"
        );
    }

    #[test]
    fn test_r34_monotonic_lifecycle_guard() {
        let reg = OrderRegistry::new();
        reg.register_intent("m1", "BTCUSDT", "BUY", "LONG", "LIMIT", 1.0, 100);

        // Advance to FILLED via WS
        reg.apply_trade_update(
            &TradeUpdate {
                client_order_id: "m1".into(),
                symbol: "BTCUSDT".into(),
                side: "BUY".into(),
                position_side: "LONG".into(),
                order_type: "LIMIT".into(),
                execution_type: "TRADE".into(),
                order_id: 99,
                status: OrderStatus::Filled,
                orig_qty: 1.0,
                cumulative_filled_qty: 1.0,
                last_filled_qty: 1.0,
                last_filled_price: 65000.0,
                avg_price: 65000.0,
                commission: 0.05,
                commission_asset: "USDT".into(),
                trade_id: 0,
                trade_time_ms: 200,
            },
            200,
        );
        let o = reg.get("m1").unwrap();
        assert_eq!(o.status, OrderStatus::Filled);

        // A delayed REST ack arrives with status NEW or PARTIALLY_FILLED: must NOT regress
        reg.apply_ack(&ack("m1", "PARTIALLY_FILLED", 0.5, 65000.0), 300);
        let o = reg.get("m1").unwrap();
        assert_eq!(
            o.status,
            OrderStatus::Filled,
            "Status FILLED must not regress to PARTIALLY_FILLED"
        );

        reg.apply_ack(&ack("m1", "NEW", 0.0, 0.0), 350);
        let o = reg.get("m1").unwrap();
        assert_eq!(
            o.status,
            OrderStatus::Filled,
            "Status FILLED must not regress to NEW"
        );
    }

    #[test]
    fn test_r34_fee_deduplication() {
        let reg = OrderRegistry::new();
        reg.register_intent("f1", "BTCUSDT", "BUY", "LONG", "LIMIT", 2.0, 100);

        // REST ack arrives with fills totaling 0.04 commission
        let mut ack_msg = ack("f1", "PARTIALLY_FILLED", 1.0, 60000.0);
        ack_msg.fills = vec![crate::order_types::Fill {
            price: 60000.0,
            qty: 1.0,
            commission: 0.04,
            commission_asset: "USDT".into(),
            trade_id: 1,
        }];
        reg.apply_ack(&ack_msg, 200);

        let o = reg.get("f1").unwrap();
        assert!((o.ack_commission - 0.04).abs() < 1e-12);
        assert!((o.ws_commission - 0.0).abs() < 1e-12);
        assert!((o.total_commission - 0.04).abs() < 1e-12);

        // WS stream sends individual fill with 0.04 commission for the same fill: total should remain 0.04 (max), NOT 0.08
        reg.apply_trade_update(
            &TradeUpdate {
                client_order_id: "f1".into(),
                symbol: "BTCUSDT".into(),
                side: "BUY".into(),
                position_side: "LONG".into(),
                order_type: "LIMIT".into(),
                execution_type: "TRADE".into(),
                order_id: 101,
                status: OrderStatus::PartiallyFilled,
                orig_qty: 2.0,
                cumulative_filled_qty: 1.0,
                last_filled_qty: 1.0,
                last_filled_price: 60000.0,
                avg_price: 60000.0,
                commission: 0.04,
                commission_asset: "USDT".into(),
                trade_id: 1,
                trade_time_ms: 205,
            },
            205,
        );

        let o = reg.get("f1").unwrap();
        assert!((o.ack_commission - 0.04).abs() < 1e-12);
        assert!((o.ws_commission - 0.04).abs() < 1e-12);
        assert!(
            (o.total_commission - 0.04).abs() < 1e-12,
            "Double counting prevented via max(ack, ws)"
        );

        // A second fill arrives on WS with additional 0.03 commission
        reg.apply_trade_update(
            &TradeUpdate {
                client_order_id: "f1".into(),
                symbol: "BTCUSDT".into(),
                side: "BUY".into(),
                position_side: "LONG".into(),
                order_type: "LIMIT".into(),
                execution_type: "TRADE".into(),
                order_id: 101,
                status: OrderStatus::Filled,
                orig_qty: 2.0,
                cumulative_filled_qty: 2.0,
                last_filled_qty: 1.0,
                last_filled_price: 60100.0,
                avg_price: 60050.0,
                commission: 0.03,
                commission_asset: "USDT".into(),
                trade_id: 2,
                trade_time_ms: 210,
            },
            210,
        );

        let o = reg.get("f1").unwrap();
        assert!((o.ws_commission - 0.07).abs() < 1e-12);
        assert!((o.total_commission - 0.07).abs() < 1e-12);
    }

    /// MOD1/4-015 (INFORME-14): REST y WS con cobertura DISJUNTA de fills —
    /// el ack REST vio el fill A (0.04) y el stream WS sólo reportó el fill B
    /// (0.03). La comisión real es 0.07; el max(ack, ws) anterior devolvía
    /// 0.04 (sub-cuenta del 43% del fee real). La unión por tradeId la recupera.
    #[test]
    fn test_mod1_4_015_disjoint_fill_coverage_sums() {
        let reg = OrderRegistry::new();
        reg.register_intent("d1", "BTCUSDT", "BUY", "LONG", "LIMIT", 2.0, 100);

        // REST: fill A (tradeId 1) con comisión 0.04 — WS no lo vio (gap de
        // reconexión del stream privado).
        let mut ack_msg = ack("d1", "PARTIALLY_FILLED", 1.0, 60000.0);
        ack_msg.fills = vec![crate::order_types::Fill {
            price: 60000.0,
            qty: 1.0,
            commission: 0.04,
            commission_asset: "USDT".into(),
            trade_id: 1,
        }];
        reg.apply_ack(&ack_msg, 200);

        // WS: fill B (tradeId 2) con comisión 0.03 — REST no lo trajo.
        reg.apply_trade_update(
            &TradeUpdate {
                client_order_id: "d1".into(),
                symbol: "BTCUSDT".into(),
                side: "BUY".into(),
                position_side: "LONG".into(),
                order_type: "LIMIT".into(),
                execution_type: "TRADE".into(),
                order_id: 101,
                status: OrderStatus::Filled,
                orig_qty: 2.0,
                cumulative_filled_qty: 2.0,
                last_filled_qty: 1.0,
                last_filled_price: 60100.0,
                avg_price: 60050.0,
                commission: 0.03,
                commission_asset: "USDT".into(),
                trade_id: 2,
                trade_time_ms: 210,
            },
            210,
        );

        let o = reg.get("d1").unwrap();
        assert!(
            (o.total_commission - 0.07).abs() < 1e-12,
            "la unión REST∪WS por tradeId debe sumar la cobertura disjunta (0.07), no max() (0.04)"
        );
    }
}
