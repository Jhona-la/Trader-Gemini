// Alias de la propia biblioteca: puente_cuenta.rs nombra colateral_index y
// execution_evidence con `::execution_engine::...` para compilar tambien
// cuando los contratos capital_* lo montan suelto con #[path] (alli
// `crate::` es la prueba, no esta biblioteca).
extern crate self as execution_engine;

pub mod adversarial_gate;
pub mod aplanado_inmune;
pub mod binance_api;
pub mod binance_gateway;
pub mod client;
pub mod colateral_index;
pub mod dynamic_symbols;
pub mod entry_dispatch;
pub mod execution_evidence;
pub mod executor;
pub mod fixed_filter;
pub mod freno_temporal;
pub mod fuente_caja;
pub mod fuente_fills;
pub mod importe_venue;
pub mod income_evidence;
pub mod ioc_evidence;
pub mod ntp;
pub mod order_registry;
pub mod order_types;
pub mod paredes;
pub mod puente_cuenta;
pub mod purga_pendiente;
pub mod reconciliation;
pub mod reconexion_ws;
pub mod reparto;
pub mod resincronizar_cuenta;
pub mod router;
pub mod simulator;
pub mod trade_accounting;
pub mod user_data_stream;
pub mod vigilante;
pub mod ws_executor;

pub use adversarial_gate::{
    AdversarialClearance, AdversarialTrapReason, RedTeamPreTradeGate, DEFAULT_HOSTILE_THRESHOLD,
};
pub use dynamic_symbols::DynamicSymbolSelector;
pub use executor::OrderResolution;
pub use fixed_filter::{BinanceFixedFilter, FilterRejectReason, QuantizedOrder, StackAsciiString};
pub use ntp::start_ntp_synchronizer;
pub use order_registry::{OrderRegistry, OrderStatus, TrackedOrder};
pub use order_types::{Fill, FillReport, OrderAck};
pub use reconciliation::{reconcile, PositionRiskEntry, ReconciliationReport};
pub use router::{AdverseSelectionGuard, FifoQueueMetrics, OrderViability, QuantumOrderRouter};
pub use user_data_stream::{AccountSink, RemotePosition, UserDataStreamer};

#[derive(Debug, Clone)]
pub struct ExecutionPayload {
    pub symbol: String,
    pub side: String,
    pub quantity: f64,
    pub order_type: String,
    pub time_in_force: String,
    pub position_side: String,
    pub price: Option<f64>,
    pub reduce_only: bool,
    /// F1.4: query EXACTA que se firmó. El envío SIEMPRE es base_url + signed_query
    /// + "&signature=" + signature. Invariante: se envía lo que se firma — elimina
    /// la clase completa de bugs "firmar una cosa, enviar otra".
    pub signed_query: String,
    /// F1.2: identificador idempotente de la orden (UUIDv7) para deduplicación
    /// y consulta post-timeout.
    pub client_order_id: String,
    pub signature: String,
    pub timestamp: u64,
}
