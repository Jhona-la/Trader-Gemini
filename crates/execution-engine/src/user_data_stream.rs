//! USER-DATA STREAM (F1.6) — WebSocket privado de Binance: fills en tiempo real.
//!
//! QUÉ: conexión a wss://fstream.binance.com/ws/<listenKey> con keepalive (30 min)
//!      y reconexión con backoff exponencial.
//! POR QUÉ: ORDER_TRADE_UPDATE entrega cada fill en el instante (sin polling REST);
//!          ACCOUNT_UPDATE entrega balances/posiciones — la verdad del exchange.
//! CÓMO: los eventos convergen en OrderRegistry (F1.5) y en un AccountSink
//!      implementado por el host (god_engine) para actualizar capital del arena.
//!      Este crate NO depende de quantum-arena: separación ejecución/motor
//!      (el archivo original era un fantasma que jamás compiló por esa dependencia).

use crate::client::BinanceClient;
use crate::order_registry::{OrderRegistry, OrderStatus, TradeUpdate};
use crate::puente_cuenta::TestigoAperturaSocket;
use futures_util::StreamExt;
use serde::Deserialize;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_tungstenite::connect_async;
use url::Url;

/// DEMO-A (recibo sellado del arranque): las bases del WS privado que usa `start` por venue y
/// los hosts publicos canonicos del feed USD-M por venue. Viven aqui (archivo de la lista blanca
/// del escaner P5 por sus hosts WS) para que el contrato de arranque no escriba hosts.
pub const WS_PRIVADO_TESTNET: &str = "wss://stream.binancefuture.com/ws";
pub const WS_PRIVADO_MAINNET: &str = "wss://fstream.binance.com/ws";
pub const HOST_FEED_TESTNET_USDM: &str = "stream.binancefuture.com";
pub const HOST_FEED_MAINNET_USDM: &str = "fstream.binance.com";

/// Posición reportada por el exchange (ACCOUNT_UPDATE / positionRisk).
#[derive(Debug, Clone, Default)]
pub struct RemotePosition {
    pub symbol: String,
    /// Con signo: positivo long, negativo short.
    pub position_amt: f64,
    pub entry_price: f64,
    pub unrealized_pnl: f64,
    pub isolated_wallet: f64,
    pub position_side: String,
}

/// V4E (socket abierto y mudo): vigencia de un listenKey sin keepalive, DATO DEL
/// EXCHANGE (Binance USDⓈ-M Futures, user data streams: un listenKey vale 60
/// minutos; `client.rs`, `keep_alive_listen_key`: "expira a los 60 min"). El
/// servidor manda además un ping cada 3 min (dato del exchange, comentario del
/// lazo de lectura). Un socket que en toda la vigencia de un listenKey no
/// entrega ni un frame, ni siquiera ese ping, está mudo: se trata como perdido
/// (`perdida_socket`: veto de entradas y reconexión). No es un plazo propio.
pub const VIGENCIA_LISTEN_KEY: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// V4E: lo que entrega el socket en el siguiente intento de lectura.
#[derive(Debug, PartialEq)]
pub enum SiguienteFrame<T> {
    Mensaje(T),
    /// El socket terminó.
    Fin,
    /// Ningún frame dentro del plazo.
    Mudo,
}

/// V4E: siguiente frame de `lector`, o [`SiguienteFrame::Mudo`] si no llega
/// ninguno en `plazo`.
pub async fn siguiente_frame<S>(
    lector: &mut S,
    plazo: std::time::Duration,
) -> SiguienteFrame<S::Item>
where
    S: futures_util::Stream + Unpin,
{
    match tokio::time::timeout(plazo, lector.next()).await {
        Ok(Some(m)) => SiguienteFrame::Mensaje(m),
        Ok(None) => SiguienteFrame::Fin,
        Err(_) => SiguienteFrame::Mudo,
    }
}

/// Vínculo emitido por el venue entre una protección Algo y la orden nacida
/// en el motor de cruce. Un vínculo no acredita que la orden se haya ejecutado.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct VinculoOrdenAlgo {
    #[serde(rename = "s", alias = "symbol")]
    pub symbol: String,
    #[serde(rename = "caid", alias = "clientAlgoId")]
    pub client_algo_id: String,
    #[serde(
        rename = "aid",
        alias = "algoId",
        deserialize_with = "id_nativo_positivo"
    )]
    pub algo_id: u64,
    #[serde(
        rename = "ai",
        alias = "actualOrderId",
        deserialize_with = "id_nativo_positivo"
    )]
    pub actual_order_id: u64,
}

impl VinculoOrdenAlgo {
    /// Correlaciona la orden nativa. La cantidad y el estado se cotejan aparte.
    pub fn coincide_con_orden(&self, symbol: &str, order_id: u64) -> bool {
        self.symbol == symbol && self.actual_order_id == order_id
    }
}

fn id_nativo_positivo<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Id {
        Numero(u64),
        Texto(String),
    }

    let id = match Id::deserialize(deserializer)? {
        Id::Numero(numero) => Some(numero),
        Id::Texto(texto)
            if !texto.is_empty() && texto.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            texto.parse::<u64>().ok()
        }
        Id::Texto(_) => None,
    };
    id.filter(|&numero| numero != 0)
        .ok_or_else(|| serde::de::Error::custom("identificador nativo ausente o inválido"))
}

fn parsear_vinculo_orden_algo(texto: &str) -> Option<VinculoOrdenAlgo> {
    #[derive(Deserialize)]
    struct Evento {
        e: String,
        #[serde(rename = "o")]
        orden: VinculoOrdenAlgo,
    }

    // Se parsea el texto original. Deserialize rechaza una clave repetida o
    // dos alias del mismo campo antes de que Value pueda perder el conflicto.
    let evento = serde_json::from_str::<Evento>(texto).ok()?;
    if evento.e != "ALGO_UPDATE"
        || evento.orden.symbol.is_empty()
        || evento.orden.client_algo_id.is_empty()
        || evento.orden.symbol.chars().any(char::is_whitespace)
        || evento.orden.client_algo_id.chars().any(char::is_whitespace)
    {
        return None;
    }
    Some(evento.orden)
}

/// Procedencia creada exclusivamente por un alta exitosa del reader privado.
pub struct OrigenReaderF7 {
    pid: u32,
    apertura: TestigoAperturaSocket,
}

impl OrigenReaderF7 {
    fn desde_apertura(apertura: TestigoAperturaSocket) -> Self {
        Self {
            pid: std::process::id(),
            apertura,
        }
    }

    /// Tupla (PID, era, sesión OMS, socket de la apertura).
    pub fn partes(&self) -> (u32, u64, u64, u64) {
        let (era, sesion, socket) = self.apertura.partes();
        (self.pid, era, sesion, socket)
    }
}

struct ReaderConOrigen<R> {
    read: R,
    origen: Option<OrigenReaderF7>,
}

fn abrir_y_dividir<S, W, R>(
    stream: S,
    alta: impl FnOnce() -> Option<TestigoAperturaSocket>,
    dividir: impl FnOnce(S) -> (W, R),
) -> (W, ReaderConOrigen<R>) {
    let apertura = alta();
    let (write, read) = dividir(stream);
    (
        write,
        ReaderConOrigen {
            read,
            origen: apertura.map(OrigenReaderF7::desde_apertura),
        },
    )
}

/// Interfaz del host para eventos de cuenta. El motor implementa esto para
/// actualizar su estado (capital, posiciones) con la verdad del exchange.
pub trait AccountSink: Send + Sync {
    /// CAPITAL-UNICO V2: el SALDO (`walletBalance` de USDT), sin PnL no
    /// realizado. Alimenta el arena y el tamaño. Cero real se publica; un
    /// evento sin saldo de USDT no llama aquí.
    fn on_capital(&self, usdt_saldo: f64);
    /// DEMO_TEL T2 (QRA-TELEMETRIA-DEMO, T3): el mismo saldo aceptado con la
    /// revisión con la que el puente lo aceptó (sólo para registro). Por
    /// defecto es `on_capital`: un sink que no lo implementa no cambia.
    fn on_capital_aceptado(&self, usdt_saldo: f64, _revision: &RevisionSaldo) {
        self.on_capital(usdt_saldo);
    }
    /// CAPITAL-UNICO V2: la EQUITY (saldo + PnL no realizado de las posiciones
    /// con margen en USDT), observación aparte para el freno y las guardas con
    /// posición abierta. Siempre llega junto a un `on_capital` coherente.
    fn on_equity(&self, _usdt_equity: f64) {}
    fn on_positions(&self, positions: &[RemotePosition]);
    /// F412/F413/F271 (Sol, censo C-F7b §3): cierre confirmado por el
    /// exchange, con PnL bruto y comisiones reales del fill. Es la fuente
    /// INDEPENDIENTE del Auditor Interno: a diferencia del cierre interno
    /// del núcleo (mismo bloque, mismo predicado), este registro nace del
    /// user-data stream con dedupe por trade_id en el OrderRegistry.
    fn on_bracket_close(&self, close: &crate::trade_accounting::BracketClose);
    /// Sólo se informa cuando el evento trae el vínculo nativo inequívoco.
    fn on_algo_order_link(&self, _vinculo: &VinculoOrdenAlgo) {}

    /// Vínculo con procedencia de un reader. El sink legado recibe una sola vez.
    fn on_algo_order_link_con_origen(&self, vinculo: &VinculoOrdenAlgo, _origen: &OrigenReaderF7) {
        self.on_algo_order_link(vinculo);
    }
}

/// DEMO_TEL T2: la revisión de un saldo aceptado por el puente: fuente, era y
/// socket del puente, marca `T` del componente y hora `E` del evento.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RevisionSaldo {
    pub fuente: &'static str,
    pub era: u64,
    pub socket: u64,
    pub marca_ms: Option<u64>,
    pub hora_evento_ms: Option<u64>,
}

struct NoopSink;
impl AccountSink for NoopSink {
    fn on_capital(&self, _usdt: f64) {}
    fn on_positions(&self, _p: &[RemotePosition]) {}
    fn on_bracket_close(&self, _c: &crate::trade_accounting::BracketClose) {}
}

use std::sync::atomic::{AtomicBool, Ordering};

/// V4B: el streamer aún no abrió un socket propio.
const SIN_SOCKET: u64 = u64::MAX;

// Sólo para un frame que ya se iba a descartar. Recupera la identidad
// utilizable sin introducir una ejecución incompleta en la contabilidad.
fn cierre_ilegible(text: &str, pendientes: &crate::purga_pendiente::PurgasPendientes) {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(text) {
        let o = &v["o"];
        if let (Some("FILLED"), Some(s)) = (o["X"].as_str(), o["s"].as_str()) {
            if !s.trim().is_empty() && crate::reparto::del_bot(s) {
                pendientes.revisar(
                    s,
                    lado_cerrado(
                        o["ps"].as_str().unwrap_or_default(),
                        o["S"].as_str().unwrap_or_default(),
                        o["R"].as_bool().unwrap_or(false),
                    ),
                );
            }
        }
    }
}

fn lado_cerrado(ps: &str, lado: &str, reducir: bool) -> Option<bool> {
    match (ps, lado) {
        ("LONG", "SELL") => Some(true),
        ("SHORT", "BUY") => Some(false),
        ("BOTH", "SELL") if reducir => Some(true),
        ("BOTH", "BUY") if reducir => Some(false),
        _ => None,
    }
}

/// El alta ALGO no conserva una pareja de IDs nativos propios. Un nombre,
/// incluso en el registro, no acredita propiedad. Sólo el vigilante conoce
/// las posiciones que siguen vivas. Devuelve si hay que adelantar su lectura.
fn revisar_hermana(
    u: &TradeUpdate,
    nuevo: bool,
    reduce_only: bool,
    pendientes: &crate::purga_pendiente::PurgasPendientes,
) -> bool {
    if u.status != OrderStatus::Filled {
        // Una GTX parcial puede necesitar reajuste, nunca retirar el stop.
        return u.client_order_id.starts_with("wdTP_GTX_")
            && (nuevo || !u.status.is_active())
            && crate::executor::objetivo_paciente_activo();
    }
    // El registro deduplica sólo fills valorados con ambos IDs.
    if !nuevo
        && u.order_id != 0
        && u.trade_id != 0
        && u.last_filled_qty.is_finite()
        && u.last_filled_qty > 0.0
        && u.last_filled_price.is_finite()
        && u.last_filled_price > 0.0
        && u.commission.is_finite()
    {
        return false;
    }
    if u.symbol.trim().is_empty() {
        return true;
    }
    let ps = u.position_side.as_str();
    let lado = u.side.as_str();
    if !reduce_only && matches!((ps, lado), ("LONG", "BUY") | ("SHORT", "SELL")) {
        return false;
    }
    pendientes.revisar(&u.symbol, lado_cerrado(ps, lado, reduce_only));
    true
}

/// F1.6: stream privado. `start()` es infinito (diseñado para tokio::spawn).
pub struct UserDataStreamer {
    client: BinanceClient,
    registry: Arc<OrderRegistry>,
    ejecutor: Option<Arc<crate::executor::OrderExecutor>>,
    sink: Arc<dyn AccountSink>,
    /// CAPITAL-UNICO V2: saldo, equity, caché de PnL no realizado y frescura
    /// (`puente_cuenta`). Por defecto, uno propio; el host le pasa el suyo.
    puente: Arc<crate::puente_cuenta::PuenteCuenta>,
    /// Era del puente con la que nació este streamer (cuenta).
    era: u64,
    expired_flag: Arc<AtomicBool>,
    arena: Option<Arc<quantum_arena::GlobalArena>>,
    catalogo: Option<Arc<std::sync::Mutex<crate::colateral_index::CatalogoColateral>>>,
    /// X-011 (REHAB-4): bandera de apagado — sin ella, el streamer de la era
    /// demo seguía vivo tras la transición a mainnet y sus ACCOUNT_UPDATE de
    /// TESTNET pisaban el capital real del plano compartido.
    shutdown: Option<Arc<AtomicBool>>,
    /// V4B: socket del puente que este streamer tiene abierto. `u64::MAX`
    /// = ninguno propio todavía (`dispatch` sin `start`): vale el vigente.
    socket: std::sync::atomic::AtomicU64,
}

impl UserDataStreamer {
    pub fn new(client: BinanceClient, registry: Arc<OrderRegistry>) -> Self {
        Self {
            client,
            registry,
            ejecutor: None,
            sink: Arc::new(NoopSink),
            puente: Arc::new(crate::puente_cuenta::PuenteCuenta::new()),
            era: 1,
            expired_flag: Arc::new(AtomicBool::new(false)),
            arena: None,
            catalogo: None,
            shutdown: None,
            socket: std::sync::atomic::AtomicU64::new(SIN_SOCKET),
        }
    }

    /// X-011: registra la bandera de apagado (el spawn devuelve control; el
    /// llamador conserva el Arc y lo activa al reemplazar este streamer).
    pub fn with_shutdown(mut self, flag: Arc<AtomicBool>) -> Self {
        self.shutdown = Some(flag);
        self
    }

    pub fn con_ejecutor(mut self, ejecutor: Arc<crate::executor::OrderExecutor>) -> Self {
        self.ejecutor = Some(ejecutor);
        self
    }

    pub fn with_sink(mut self, sink: Arc<dyn AccountSink>) -> Self {
        self.sink = sink;
        self
    }

    /// CAPITAL-UNICO V2: puente de la cuenta compartido con el host (REST del
    /// arranque y de la resincronización). El streamer toma la era vigente.
    pub fn with_puente(mut self, puente: Arc<crate::puente_cuenta::PuenteCuenta>) -> Self {
        self.era = puente.era();
        self.puente = puente;
        self
    }

    /// El puente de la cuenta de este streamer.
    pub fn puente(&self) -> &Arc<crate::puente_cuenta::PuenteCuenta> {
        &self.puente
    }

    pub fn con_catalogo(
        mut self,
        catalogo: Arc<std::sync::Mutex<crate::colateral_index::CatalogoColateral>>,
    ) -> Self {
        self.catalogo = Some(catalogo);
        self
    }
    pub fn with_arena(mut self, arena: Arc<quantum_arena::GlobalArena>) -> Self {
        self.arena = Some(arena);
        self
    }

    /// Loop principal: listenKey → connect WebSocket → lee frames → reintenta
    /// en desconexión. Diseñado para ejecutarse en `tokio::spawn`.
    pub async fn start(&self) {
        // También cubre el abandono del futuro y el apagado cooperativo.
        struct Cierre<'a>(&'a BinanceClient);
        impl Drop for Cierre<'_> {
            fn drop(&mut self) {
                self.0.canal_palancas(false);
            }
        }
        let _cierre = Cierre(&self.client);
        // V4D (P1-a): antes de cualquier espera, el puente sabe que esta era
        // todavía no tiene socket privado abierto.
        self.sin_socket_todavia();
        let is_testnet = self
            .client
            .is_testnet
            .load(std::sync::atomic::Ordering::Relaxed);
        let base_ws = if is_testnet {
            "wss://stream.binancefuture.com/ws"
        } else {
            "wss://fstream.binance.com/ws"
        };

        let mut captura = CapturaUds::desde_entorno(is_testnet);

        // I-11 (N56): la espera entre reconexiones vuelve a cero con el primer
        // mensaje recibido, no al obtener el listenKey (REST): antes, un WS que
        // fallaba con el REST sano se reabría cada 500 ms.
        let mut espera = crate::reconexion_ws::EsperaReconexion::usuario();
        // MOD1/4-009: distingue la PRIMERA conexión de las reconexiones —
        // el catch-up sólo aplica tras un gap (desconexión previa).
        let mut connected_once = false;
        loop {
            // X-011: apagado cooperativo — el streamer reemplazado muere en la
            // PRÓXIMA iteración (nunca spawnea listenKeys de credenciales viejas).
            if let Some(flag) = &self.shutdown {
                if flag.load(std::sync::atomic::Ordering::Acquire) {
                    println!("🔌 [USER-STREAM] Apagado cooperativo (reemplazado por transición).");
                    return;
                }
            }
            let listen_key = match self.client.create_listen_key().await {
                Ok(k) if !k.is_empty() => k,
                Ok(_) => {
                    let jitter_ms = (std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.subsec_nanos() as u64)
                        .unwrap_or(42)
                        % 200)
                        + 50;
                    let pausa = espera.fallo(None) + std::time::Duration::from_millis(jitter_ms);
                    println!(
                        "⚠️ [USER-STREAM] listenKey vacío; reintentando en {}ms...",
                        pausa.as_millis()
                    );
                    tokio::time::sleep(pausa).await;
                    continue;
                }
                Err(e) => {
                    let jitter_ms = (std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.subsec_nanos() as u64)
                        .unwrap_or(42)
                        % 200)
                        + 50;
                    let pausa = espera.fallo(None) + std::time::Duration::from_millis(jitter_ms);
                    println!(
                        "⚠️ [USER-STREAM] create_listen_key falló: {}; reintentando en {}ms...",
                        e,
                        pausa.as_millis()
                    );
                    tokio::time::sleep(pausa).await;
                    continue;
                }
            };

            let ws_url = format!("{}/{}", base_ws, listen_key);
            let url = match Url::parse(&ws_url) {
                Ok(u) => u,
                Err(e) => {
                    println!("❌ [USER-STREAM] URL inválida {}: {}", ws_url, e);
                    break;
                }
            };

            println!("🔌 [USER-STREAM] Conectando a {}", ws_url);
            let Some(host) = url.host_str() else { return };
            quantum_arena::freno_binance::esperar(host).await;
            let (_write, mut reader) = match connect_async(url.as_str()).await {
                Ok((stream, _)) => {
                    println!("✅ [USER-STREAM] Conectado. Escuchando fills y updates de cuenta.");
                    // MOD1/4-009 (DEC-14): tras RE-conectar hay un gap de
                    // eventos perdidos (fills, ACCOUNT_UPDATE, ALGO_UPDATE)
                    // que jamás llegarán por este stream — catch-up mínimo.
                    abrir_y_dividir(
                        stream,
                        || {
                            let apertura = if connected_once {
                                self.reconcile_after_reconnect()
                            } else {
                                self.primer_socket_abierto_con_testigo()
                            };
                            connected_once = true;
                            apertura
                        },
                        |stream| stream.split(),
                    )
                }
                Err(e) => {
                    // I-11: un 429/418 al abrir el WS trae Retry-After.
                    let pausa =
                        espera.fallo(crate::reconexion_ws::espera_pedida_por_error(host, &e));
                    println!(
                        "⚠️ [USER-STREAM] Conexión falló: {}; reintentando en {}ms...",
                        e,
                        pausa.as_millis()
                    );
                    tokio::time::sleep(pausa).await;
                    continue;
                }
            };

            // Tarea paralela de keepalive (PUT listenKey cada 25 min).
            let client_clone = self.client.clone();
            let keepalive_handle = tokio::spawn(async move {
                loop {
                    tokio::time::sleep(tokio::time::Duration::from_secs(25 * 60)).await;
                    if let Err(e) = client_clone.keep_alive_listen_key().await {
                        client_clone.canal_palancas(false);
                        println!("⚠️ [USER-STREAM] keep_alive_listen_key falló: {}", e);
                    } else {
                        println!("💓 [USER-STREAM] listenKey refrescado.");
                    }
                }
            });

            loop {
                // V4E (socket abierto y mudo): sin un solo frame durante la
                // vigencia de un listenKey, el socket cuenta como perdido.
                let msg = match siguiente_frame(&mut reader.read, VIGENCIA_LISTEN_KEY).await {
                    SiguienteFrame::Mensaje(m) => m,
                    SiguienteFrame::Fin => break,
                    SiguienteFrame::Mudo => {
                        println!(
                            "⚠️ [USER-STREAM] Socket mudo: ningún frame (ni el ping del servidor) en {} s, la vigencia de un listenKey; se trata como perdido.",
                            VIGENCIA_LISTEN_KEY.as_secs()
                        );
                        break;
                    }
                };
                // X-011: muerte inmediata (no en la próxima reconexión) — un
                // frame del streamer viejo puede pisar el capital del nuevo.
                if let Some(flag) = &self.shutdown {
                    if flag.load(Ordering::Acquire) {
                        println!("🔌 [USER-STREAM] Apagado inmediato por reemplazo.");
                        let _ = keepalive_handle.abort();
                        return;
                    }
                }
                if self.expired_flag.swap(false, Ordering::Relaxed) {
                    println!("🔄 [USER-STREAM] listenKeyExpired: cerrando sesión para renovación inmediata.");
                    break;
                }
                match msg {
                    Ok(tokio_tungstenite::tungstenite::Message::Text(text)) => {
                        espera.datos_recibidos();
                        self.route_event_con_captura(
                            &text,
                            captura.as_mut(),
                            reader.origen.as_ref(),
                        );
                        // D-198: Salida inmediata tras procesar listenKeyExpired para no colgar en read.next()
                        if self.expired_flag.swap(false, Ordering::Relaxed) {
                            println!("🔄 [USER-STREAM] listenKeyExpired recibido y procesado: cerrando WebSocket inmediatamente para renovación.");
                            break;
                        }
                    }
                    Ok(tokio_tungstenite::tungstenite::Message::Ping(_)) => {
                        // Tungstenite responde auto-PONG. I-11: el ping de
                        // Binance (cada 3 min en una cuenta quieta) también
                        // prueba que el servidor está sano.
                        espera.datos_recibidos();
                    }
                    Ok(tokio_tungstenite::tungstenite::Message::Close(frame)) => {
                        println!("⚠️ [USER-STREAM] Servidor cerró conexión: {:?}", frame);
                        break;
                    }
                    Err(e) => {
                        println!("⚠️ [USER-STREAM] Error de lectura: {}", e);
                        break;
                    }
                    _ => {}
                }
            }

            keepalive_handle.abort();
            // V4B (contrato qra_capital_v4b): el veto de entradas se activa al
            // PERDER el socket, no al reconectar. Desde aquí hasta una REST
            // pedida después de abrir el socket nuevo, ninguna entrada pasa; una
            // REST del hueco aplica sus datos al freno pero no suelta el veto.
            if let Err(e) = self.perdida_legacy_de_reader(&reader) {
                println!(
                    "🔌 [UDS] Pérdida del socket de la era {} ignorada por el puente: {e}",
                    self.era
                );
            }
            // I-11: tras el corte, la escalera (una conexión que no entregó
            // nada sigue subiendo; una que sí, empieza en el primer escalón).
            let pausa = espera.fallo(None);
            println!(
                "🔌 [USER-STREAM] Desconectado. Reanudando en {}ms...",
                pausa.as_millis()
            );
            tokio::time::sleep(pausa).await;
        }
    }

    /// MOD1/4-009 (DEC-14) — catch-up tras reconexión. El loop de `start()`
    /// re-crea el listenKey SIN re-consultar openOrders/estado del exchange:
    /// todo ORDER_TRADE_UPDATE caído en el gap se pierde para siempre y los
    /// fills no se journalean (B3.7/B3.10 agujereados justo en tormenta de
    /// red). Este crate NO tiene acceso al executor, así que no puede
    /// disparar la reconciliación REST completa; lo que SÍ puede garantizar
    /// es que el gap se detecte lo antes posible:
    ///   1. `protection_dirty` → el watchdog B2.6 del host audita y
    ///      re-bracketea en ≤5s en vez de esperar su ciclo completo (60s).
    ///   2. `cached_positions` se limpia → durante el gap no llegaron los
    ///      ACCOUNT_UPDATE de cierre: el cache habría seguido reportando
    ///      posiciones ya cerradas y equidad falsa hasta el próximo update.
    ///   CAPITAL-UNICO V2: la caché vive en el puente; tras la reconexión la
    ///   equity queda incompleta (no sube sobre la última completa) hasta que
    ///   el host resincroniza por REST.
    /// V4D (P1-a): primer paso de [`start`](Self::start), antes de cualquier
    /// espera. Hasta el primer handshake no hay socket privado: el puente veta
    /// las entradas nuevas (una REST de arranque llega al freno, pero no
    /// suelta el veto). Los cierres no lo consultan.
    pub fn sin_socket_todavia(&self) {
        self.client.canal_palancas(false);
        if let Err(e) = self.puente.sin_socket(self.era) {
            println!(
                "🔌 [UDS] Arranque sin socket de la era {} ignorado por el puente: {e}",
                self.era
            );
        }
    }

    /// V4D (P1-a): el primer handshake abre el socket en el puente (número
    /// nuevo y anclaje): una REST pedida antes no suelta el veto, y la
    /// siguiente REST completa, ya del socket abierto, sí.
    pub fn primer_socket_abierto(&self) {
        let _ = self.primer_socket_abierto_con_testigo();
    }

    fn primer_socket_abierto_con_testigo(&self) -> Option<TestigoAperturaSocket> {
        match self.puente.abrir_socket_con_testigo(self.era) {
            Ok(apertura) => {
                self.client.canal_palancas(true);
                let (_, _, socket) = apertura.partes();
                self.socket.store(socket, Ordering::Release);
                Some(apertura)
            }
            Err(e) => {
                println!(
                    "🔌 [UDS] Apertura del primer socket de la era {} ignorada por el puente: {e}",
                    self.era
                );
                self.client.canal_palancas(false);
                self.socket.store(self.puente.socket(), Ordering::Release);
                None
            }
        }
    }

    fn perdida_legacy_de_reader<R>(
        &self,
        reader: &ReaderConOrigen<R>,
    ) -> Result<(), crate::puente_cuenta::Rechazo> {
        self.client.canal_palancas(false);
        match reader.origen.as_ref() {
            Some(origen) => self.puente.perdida_socket_de_apertura(&origen.apertura),
            None => self.puente.perdida_socket(self.era),
        }
    }

    fn reconcile_after_reconnect(&self) -> Option<TestigoAperturaSocket> {
        // V3 (P1.2): con la era de este streamer; la de una era vieja no
        // toca la caché de la vigente.
        let apertura = self.puente.abrir_socket_con_testigo(self.era);
        self.client.canal_palancas(apertura.is_ok());
        if let Err(e) = &apertura {
            println!(
                "🔌 [UDS] Reconexión de la era {} ignorada por el puente: {e}",
                self.era
            );
        }
        // V4B: conservar el registro legacy. Esta muestra no da procedencia F7.
        self.socket.store(self.puente.socket(), Ordering::Release);
        quantum_arena::protection_health::mark_dirty();
        println!("🔄 [UDS] Reconectado — reconciliation pendiente: el watchdog de 60s cubrirá el gap (protection_dirty forzará auditoría en ≤5s)");
        apertura.ok()
    }

    /// Rutea según bytes crudos del WebSocket.
    pub fn dispatch(&self, bytes: &[u8]) {
        let text = std::str::from_utf8(bytes).unwrap_or("");
        self.route_event(text);
    }

    /// Rutea según el campo `e` (tipo de evento).
    pub(crate) fn route_event(&self, text: &str) {
        self.route_event_con_captura(text, None, None);
    }

    fn route_event_con_captura(
        &self,
        text: &str,
        captura: Option<&mut CapturaUds>,
        origen_reader: Option<&OrigenReaderF7>,
    ) {
        #[derive(Deserialize)]
        struct EventType {
            #[serde(default)]
            e: String,
            #[serde(default)]
            ac: serde_json::Value,
        }
        let Ok(ev) = serde_json::from_str::<EventType>(text) else {
            self.client.aviso_palanca(&serde_json::Value::Null);
            return;
        };
        match ev.e.as_str() {
            "ACCOUNT_CONFIG_UPDATE" | "" => self.client.aviso_palanca(&ev.ac),
            "ORDER_TRADE_UPDATE" => self.on_order_trade_update(text),
            "MARGIN_CALL" => {
                let aviso = serde_json::from_str::<serde_json::Value>(text).unwrap_or_default();
                let hora = aviso["E"].as_u64();
                let socket = match origen_reader
                    .map_or_else(|| self.socket.load(Ordering::Acquire), |r| r.partes().3)
                {
                    SIN_SOCKET => self.puente.socket(),
                    s => s,
                };
                if self.puente.aviso_margen(self.era, socket, hora) {
                    let piernas = aviso["p"].as_array().map_or(0, Vec::len);
                    eprintln!(
                        "[MARGIN_CALL] E={} posiciones={piernas} entradas suspendidas",
                        aviso["E"]
                    );
                }
            }
            "ACCOUNT_UPDATE" => {
                if let Some(captura) = captura {
                    captura.registrar(text);
                }
                self.on_account_update(text);
            }
            "ALGO_UPDATE" => self.on_algo_update(text, origen_reader),
            "listenKeyExpired" => self.on_listen_key_expired(),
            _ => {}
        }
    }

    /// B1.1: ciclo de vida de los brackets TP/SL (órdenes ALGO, migración
    /// 2025-12-09). Hasta ahora este evento caía en `_ => {}`: el motor era
    /// ciego a cancelaciones/expiraciones/rechazos de sus propias
    /// protecciones y la posición quedaba desnuda sin ninguna señal local.
    ///
    /// Estados: NEW | TRIGGERING | TRIGGERED | FINISHED | CANCELED |
    /// REJECTED | EXPIRED. Los TERMINALES marcan `protection_dirty` para que
    /// el watchdog del motor audite y re-bracketee en su próximo ciclo.
    ///
    /// Parseo defensivo por Value con alias corto/largo: el payload exacto
    /// del WS no está documentado inline y no se puede asumir el naming.
    fn on_algo_update(&self, text: &str, origen_reader: Option<&OrigenReaderF7>) {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(text) else {
            return;
        };
        // Esquema REAL (verificado en vivo 2026-09-15, evento BNBUSDT):
        // {"e":"ALGO_UPDATE","E":...,"o":{"caid","aid","at","o","s","S",
        //  "ps","f","q","X","ai","tp",...}} — payload envuelto en "o" con
        // nombres cortos (caid=clientAlgoId, o=orderType, X=algoStatus).
        let scope = v.get("o").unwrap_or(&v);
        let pick = |keys: &[&str]| -> String {
            for k in keys {
                if let Some(s) = scope.get(k).and_then(|x| x.as_str()) {
                    return s.to_string();
                }
            }
            String::new()
        };
        let symbol = pick(&["s", "symbol"]);
        if !crate::reparto::del_bot(&symbol) {
            return;
        }
        let client_algo_id = pick(&["caid", "clientAlgoId", "c"]);
        let order_type = pick(&["o", "orderType"]);
        let algo_status = pick(&["X", "algoStatus"]);
        if symbol.is_empty() && algo_status.is_empty() && client_algo_id.is_empty() {
            // Nada reconocible: registrar crudo para el forense del esquema.
            // LG-28: cortar en frontera de carácter (un símbolo no ASCII en
            // el byte 240 hacía `&text[..240]` entrar en pánico), y escribir sin
            // `println!`, que aborta si stdout falla (disco lleno con la salida
            // redirigida a un log).
            let mut fin = text.len().min(240);
            while !text.is_char_boundary(fin) {
                fin -= 1;
            }
            {
                use std::io::Write as _;
                let _ = writeln!(
                    std::io::stdout().lock(),
                    "📮 [ALGO-UPDATE] payload no reconocido: {}",
                    &text[..fin]
                );
            }
            return;
        }
        match algo_status.as_str() {
            "CANCELED" | "EXPIRED" | "REJECTED" => {
                println!(
                    "⚠️ [ALGO-UPDATE] {} {} {} TERMINAL ({}) — protección posiblemente revocada",
                    symbol, order_type, client_algo_id, algo_status
                );
                quantum_arena::protection_health::mark_dirty();
            }
            "FINISHED" => {
                // La pierna disparó y llenó/canceló en el matching engine:
                // la posición correspondiente debió cerrarse (o quedó
                // parcial). Auditar igual — el fill llegó por ORDER_TRADE_UPDATE.
                println!(
                    "✅ [ALGO-UPDATE] {} {} {} FINISHED — disparo completado",
                    symbol, order_type, client_algo_id
                );
                quantum_arena::protection_health::mark_dirty();
            }
            "TRIGGERING" | "TRIGGERED" => {
                println!(
                    "🔥 [ALGO-UPDATE] {} {} {} {} — salida en curso",
                    symbol, order_type, client_algo_id, algo_status
                );
            }
            _ => {} // NEW y transiciones internas: silencio (spam por bracket)
        }
        if let Some(vinculo) = parsear_vinculo_orden_algo(text) {
            match origen_reader {
                Some(origen) => self.sink.on_algo_order_link_con_origen(&vinculo, origen),
                None => self.sink.on_algo_order_link(&vinculo),
            }
        }
    }

    fn on_listen_key_expired(&self) {
        self.client.canal_palancas(false);
        println!(
            "🚨 [USER-STREAM] listenKeyExpired recibido de Binance! Forzando renovación inmediata."
        );
        self.expired_flag.store(true, Ordering::Relaxed);
    }

    fn on_order_trade_update(&self, text: &str) {
        #[derive(Deserialize)]
        struct OrderPayload {
            #[serde(rename = "s")]
            symbol: String,
            #[serde(rename = "c")]
            client_order_id: String,
            #[serde(rename = "S")]
            side: String,
            #[serde(rename = "o")]
            order_type: String,
            #[serde(rename = "X")]
            order_status: String,
            #[serde(rename = "x", default)]
            execution_type: String,
            #[serde(rename = "i", default)]
            order_id: u64,
            /// V4J (punto 2): `l` y `z` se leen como decimal (cadena de fills exacta en 1e-8).
            #[serde(rename = "l", default)]
            last_filled_qty: Option<serde_json::Value>,
            #[serde(rename = "z", default)]
            cumulative_filled_qty: Option<serde_json::Value>,
            /// DINERO-EXACTO r1 (Anexo F): `L` se lee como `Value` crudo (como V4J hizo con
            /// `l`, `z` y `n`): el f64 del camino existente sale de `numero_del_evento` (la
            /// MISMA conversion que hacia `string_or_f64`) y el texto exacto del precio
            /// alimenta la fuente por fill. Un solo parseo del evento, sin releerlo.
            #[serde(rename = "L", default)]
            last_filled_price: Option<serde_json::Value>,
            #[serde(rename = "ap", default)]
            #[serde(deserialize_with = "crate::order_types::string_or_f64")]
            avg_price: f64,
            /// CAPITAL-UNICO V4J (punto 2): ausente, ilegible y cero explicito se distinguen.
            #[serde(rename = "n", default)]
            commission: Option<serde_json::Value>,
            #[serde(rename = "N")]
            commission_asset: Option<String>,
            /// MOD1/4-015: tradeId del exchange — deduplica el mismo fill
            /// reportado por REST y WS en el OrderRegistry.
            #[serde(rename = "t", default)]
            trade_id: u64,
            /// CAPITAL-UNICO V4H (INV-G): reduce-only y PnL realizado del fill.
            #[serde(rename = "R", default)]
            reduce_only: bool,
            /// DINERO-EXACTO r1 (Anexo F): `rp` como `Value` crudo, igual que `L`: el f64
            /// del libro dimensionable sale de `numero_del_evento` y el texto exacto
            /// alimenta la fuente por fill del certificado.
            #[serde(rename = "rp", default)]
            realized_profit: Option<serde_json::Value>,
            /// CAPITAL-UNICO V4J (punto 2): `T` ausente no descarta el frame (el cargo no se
            /// pierde); ausente o 0, el fill no lleva marca (nunca prueba inclusion por marca).
            #[serde(rename = "T", default)]
            trade_time_ms: Option<u64>,
            #[serde(rename = "ps", default)]
            position_side: String,
            #[serde(rename = "q")]
            #[serde(deserialize_with = "crate::order_types::string_or_f64", default)]
            orig_qty: f64,
            /// Precio trigger de la pierna (stops/algo); "0" si no aplica.
            #[serde(
                rename = "sp",
                default,
                deserialize_with = "crate::order_types::string_or_f64"
            )]
            stop_price: f64,
            /// ¿El fill fue maker? (fill pasivo — medición B3.10 de
            /// selección adversa de la ruta maker).
            #[serde(rename = "m", default)]
            is_maker: bool,
        }
        #[derive(Deserialize)]
        struct Event {
            #[allow(dead_code)]
            #[serde(rename = "E")]
            event_time_ms: u64,
            o: OrderPayload,
        }
        let Ok(ev) = serde_json::from_str::<Event>(text) else {
            cierre_ilegible(text, &crate::purga_pendiente::PURGAS_PENDIENTES);
            quantum_arena::protection_health::mark_dirty();
            return;
        };
        let o = ev.o;
        // V4J (punto 2): la marca del fill (T > 0) y su comision tal como llegaron.
        let marca_fill = o.trade_time_ms.filter(|t| *t > 0);
        let comision_leida = numero_del_evento(o.commission.as_ref());
        // Se retiene antes de publicar el fill al registro de ejecución, tanto en
        // entradas como en cierres. El libro USDT de F1 conserva su clasificación.
        if o.execution_type.eq_ignore_ascii_case("TRADE")
            && comision_leida.is_none_or(|importe| importe > 0.0)
        {
            if let Some(activo) = o
                .commission_asset
                .as_deref()
                .map(str::trim)
                .filter(|activo| !activo.is_empty() && !activo.eq_ignore_ascii_case("USDT"))
            {
                let socket = match self.socket.load(Ordering::Acquire) {
                    u64::MAX => self.puente.socket(),
                    socket => socket,
                };
                self.puente.observar_comision_nativa_uso(
                    self.era,
                    socket,
                    activo,
                    (&o.symbol, o.order_id, o.trade_id),
                    comision_leida,
                    marca_fill,
                );
            }
        }
        // DINERO-EXACTO r1 (Anexo F): vistas f64 de `L` y `rp` desde el Value crudo. Es la
        // misma conversion (parse::<f64> del texto / as_f64 del numero) que hacia
        // `string_or_f64`: el camino de ordenes no cambia su costo ni su resultado con
        // entradas validas.
        // M1 (r1b): con `string_or_f64` un `L` o `rp` PRESENTE e ilegible fallaba el parseo
        // y el evento se descartaba entero. r1 lo degrado a un 0.0 inventado; aqui vuelve a
        // descartarse, contado. Ausente sigue valiendo 0.0: es el `default` de siempre.
        let Some(last_filled_price_f64) = numero_o_ausente(o.last_filled_price.as_ref()) else {
            EVENTOS_CON_IMPORTE_ILEGIBLE.fetch_add(1, Ordering::Relaxed);
            cierre_ilegible(text, &crate::purga_pendiente::PURGAS_PENDIENTES);
            quantum_arena::protection_health::mark_dirty();
            return;
        };
        let Some(rp_f64) = numero_o_ausente(o.realized_profit.as_ref()) else {
            EVENTOS_CON_IMPORTE_ILEGIBLE.fetch_add(1, Ordering::Relaxed);
            cierre_ilegible(text, &crate::purga_pendiente::PURGAS_PENDIENTES);
            quantum_arena::protection_health::mark_dirty();
            return;
        };
        let update = TradeUpdate {
            client_order_id: o.client_order_id,
            symbol: o.symbol,
            side: o.side,
            position_side: o.position_side,
            order_type: o.order_type,
            execution_type: o.execution_type,
            order_id: o.order_id,
            status: OrderStatus::parse(&o.order_status),
            orig_qty: o.orig_qty,
            cumulative_filled_qty: numero_del_evento(o.cumulative_filled_qty.as_ref())
                .unwrap_or(0.0),
            last_filled_qty: numero_del_evento(o.last_filled_qty.as_ref()).unwrap_or(0.0),
            last_filled_price: last_filled_price_f64,
            avg_price: if o.avg_price > 0.0 || *crate::trade_accounting::PRECIO_REAL_KELLY {
                o.avg_price
            } else {
                last_filled_price_f64
            },
            commission: comision_leida.unwrap_or(0.0),
            commission_asset: o.commission_asset.clone().unwrap_or_default(),
            trade_id: o.trade_id,
            trade_time_ms: o.trade_time_ms.unwrap_or(0),
        };
        // DINERO-EXACTO r1 (Anexo F): fuente por fill con identidad (simbolo, orderId,
        // tradeId) e importes exactos. Solo `x == TRADE` produce fila de fill; los
        // importes salen del MISMO parseo de arriba, sin tocar el camino de ordenes.
        // D1 (r1b): aqui solo se encola (`try_send`, sin cerrojo); registra un hilo de fondo.
        if update.execution_type.eq_ignore_ascii_case("TRADE") {
            let fill = crate::fuente_fills::FillExacto {
                simbolo: update.symbol.clone(),
                order_id: update.order_id,
                trade_id: update.trade_id,
                lado: update.side.clone(),
                pierna: update.position_side.clone(),
                is_maker: o.is_maker,
                tiempo_ms: update.trade_time_ms,
                qty: crate::importe_venue::importe_venue(o.last_filled_qty.as_ref()),
                precio: crate::importe_venue::importe_venue(o.last_filled_price.as_ref()),
                comision: crate::importe_venue::importe_venue(o.commission.as_ref()),
                activo_comision: update.commission_asset.clone(),
                rp: crate::importe_venue::importe_venue(o.realized_profit.as_ref()),
            };
            crate::fuente_fills::encolar(fill);
        }
        // El certificado de cuenta y los cargos nativos conservan todos los fills.
        // Sólo las órdenes propias llegan al registro, Kelly, reservas y cancelación OCO.
        let propia = crate::reparto::del_bot(&update.symbol);
        // V4J (punto 2): la comision para el libro. `N` explicito de otro activo: atribuida sin
        // restar del USDT. `n` ausente o ilegible: desconocida. Sin `N`, la convencion de V4I
        // (USDT) solo con una cifra valida.
        // V4J (punto 2, revision previa de Codex): sin `N` (ausente o vacio) el activo del cargo
        // no esta atribuido: desconocida, como la cifra ausente o ilegible.
        let comision_libro = match (comision_leida, o.commission_asset.as_deref().map(str::trim)) {
            (None, _) | (_, None) | (_, Some("")) => {
                quantum_arena::dimensionable::ComisionDeFill::Desconocida
            }
            (Some(c), Some(a)) if a.eq_ignore_ascii_case("USDT") => {
                quantum_arena::dimensionable::ComisionDeFill::Activo(c)
            }
            (Some(_), Some(_)) => quantum_arena::dimensionable::ComisionDeFill::OtroActivo,
        };
        let cantidad_e8 = decimal_e8(o.last_filled_qty.as_ref());
        let acumulado_e8 = decimal_e8(o.cumulative_filled_qty.as_ref());
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(o.trade_time_ms.unwrap_or(0));
        let (new_fill, del_nucleo, recibo) = if propia {
            self.registry
                .apply_trade_update_for_accounting(&update, now)
        } else {
            (false, false, None)
        };
        if new_fill {
            // B3.7 (repro demo_v26): el log ahora incluye tipo + id de
            // cliente — sin ellos, un fill de cierre no-matcheado era
            // indiagnosticable desde el log (el caso BNBUSDT).
            println!(
                "💧 [FILL] {} {} {} {} @ {} (acum {}/{} status {:?})",
                update.symbol,
                update.side,
                update.order_type,
                update.client_order_id,
                update.last_filled_price,
                update.cumulative_filled_qty,
                update.orig_qty,
                update.status
            );
            println!(
                "DEMO_TEL event=FILL ts={} symbol={} side={} price={:.6} qty={:.6} cum_qty={:.6} client_order_id={} trade_id={} is_maker={} status={:?}",
                update.trade_time_ms, update.symbol, update.side, update.last_filled_price, update.last_filled_qty, update.cumulative_filled_qty, update.client_order_id, update.trade_id, o.is_maker, update.status
            );
        }
        // B3.7 — CONTABILIDAD DE CIERRES POR BRACKET: todo fill de pierna de
        // salida (STOP_MARKET/TAKE_PROFIT_MARKET — convención-independiente)
        // produce un registro con PnL, fees pro-rata y slippage adverso vs el
        // trigger, al diario data/trade_fills.jsonl y a la cola que el host
        // drena para alimentar a Kelly. Antes: los cierres por disparo no
        // generaban contabilidad ni aprendizaje (10/10 cierres del
        // 2026-09-15 fueron por bracket — el risk_envelope sólo veía los del
        // core, que fueron cero).
        //
        // B3.7 (repro demo_v26): el servicio de Algo puede convertir la
        // pierna disparada en orden MARKET — el respaldo por clientOrderId
        // firmado (wdTP_/wdSL_/<base>_TP/_SL/_TPR/_SLR) mantiene la detección.
        // El UUID de un MARKET por sí solo no prueba que lo enviara el núcleo.
        let close_kind = if new_fill {
            if crate::trade_accounting::is_closing_bracket_order(&update.order_type) {
                Some(crate::trade_accounting::trigger_kind(&update.order_type))
            } else {
                crate::trade_accounting::bracket_close_kind_by_client_id(&update.client_order_id)
            }
        } else {
            None
        };
        let mut salida = new_fill
            .then(|| self.registry.precio_aplanado(&update))
            .flatten()
            .map(|(precio, ranura, completa)| ("FLATTEN", precio, ranura, completa));
        let mut cargo_usdt = comision_leida.filter(|&n| {
            update.commission_asset.eq_ignore_ascii_case("USDT")
                || (n == 0.0 && !update.commission_asset.trim().is_empty())
        });
        let mut entrada_propia = false;
        if let Some(trigger) = close_kind.or((new_fill && del_nucleo).then_some("CORE")) {
            let was_long = update.side.eq_ignore_ascii_case("SELL");
            let pierna = update.position_side.as_str();
            let lado_valido = (was_long || update.side.eq_ignore_ascii_case("BUY"))
                && (pierna.is_empty()
                    || pierna == "BOTH"
                    || pierna == if was_long { "LONG" } else { "SHORT" });
            let id = update.client_order_id.as_str();
            let total = (id.starts_with("wdSL_")
                || id.starts_with("CONT_oco_") && id.ends_with("_SL"))
                && crate::executor::objetivo_paciente_activo();
            let activa = self
                .ejecutor
                .as_ref()
                .filter(|_| total && self.arena.is_none())
                .and_then(|e| e.arena.load_full());
            let posiciones = self.arena.as_ref().or(activa.as_ref()).and_then(|arena| {
                let i = quantum_arena::symbol_registry::try_index(&update.symbol)?;
                Some(&arena.coins.get(i)?.positions)
            });
            let entrada = if !lado_valido {
                None
            } else if del_nucleo {
                recibo // Un recibo ambiguo nunca se sustituye por una nueva ocupante.
            } else if total {
                // Una parada de cierre total también cubre compras posteriores a su creación.
                let cantidad = if update.status == OrderStatus::Filled {
                    update.cumulative_filled_qty
                } else {
                    update.orig_qty.max(update.cumulative_filled_qty)
                };
                crate::trade_accounting::entrada_de_parada(
                    posiciones,
                    &update.symbol,
                    was_long,
                    update.trade_time_ms,
                    id,
                    cantidad,
                )
            } else {
                crate::trade_accounting::entrada_de_cierre(
                    posiciones,
                    &update.symbol,
                    was_long,
                    limite_entrada(&update.client_order_id, update.trade_time_ms),
                    &update.client_order_id,
                )
            };
            let entry_price = entrada.map_or(0.0, |e| e.precio);
            let qty = update.last_filled_qty;
            // La conciliación de cada minuto ya descontó de la ranura los trozos anteriores de esta orden. Si es
            // la única abierta de su lado, basta con que quepa este trozo. En lo demás manda el acumulado.
            let unica = !del_nucleo
                && entrada.and_then(|e| e.reserva).zip(posiciones).is_some_and(
                    |((ranura, generacion), p)| {
                        let mut abiertas = p.slots().into_iter().enumerate().filter(|(_, s)| {
                            s.is_open() && s.is_long.load(Ordering::Relaxed) == was_long
                        });
                        matches!((abiertas.next(), abiertas.next()), (Some((i, s)), None)
                            if i == ranura && s.generation.load(Ordering::Acquire) == generacion)
                    },
                );
            let a_cubrir = if unica {
                qty
            } else {
                update.cumulative_filled_qty
            };
            // D-701: fuente única del PnL bruto. La fórmula que había aquí
            // —`(entrada − salida)·qty·signo` con `signo = +1` para el largo—
            // invertía el signo en AMBAS direcciones: cada TP se apuntaba como
            // pérdida y cada SL como ganancia. Sin contexto de entrada (ni local
            // ni de diario) devuelve 0: evidencia del disparo sin PnL inventado.
            let pnl_gross = crate::trade_accounting::gross_pnl(
                was_long,
                entry_price,
                update.last_filled_price,
                qty,
            );
            let slippage_bps = if o.stop_price > 0.0 {
                let adverse = if was_long {
                    o.stop_price - update.last_filled_price // vender más abajo = peor
                } else {
                    update.last_filled_price - o.stop_price // comprar más arriba = peor
                };
                (adverse / o.stop_price) * 10_000.0
            } else {
                0.0
            };
            let activo_comision = update.commission_asset.trim().to_ascii_uppercase();
            let cambio = match (&self.catalogo, activo_comision.as_str(), marca_fill) {
                (_, "USDT" | "", _) => None,
                (_, activo, Some(t)) if update.symbol.strip_suffix("USDT") == Some(activo) => {
                    Some(crate::colateral_index::CambioComision {
                        activo: activo.to_owned(),
                        precio_usdt: update.last_filled_price,
                        activo_ms: t,
                        usdt_ms: None,
                    })
                }
                (Some(cat), activo, Some(t)) => cat
                    .try_lock()
                    .ok()
                    .and_then(|c| c.cambio_comision(activo, t)),
                _ => None,
            };
            let cierre = crate::trade_accounting::BracketClose {
                ts_ms: update.trade_time_ms,
                symbol: update.symbol.clone(),
                was_long,
                qty,
                entry_price,
                exit_price: update.last_filled_price,
                stop_price: o.stop_price,
                pnl_gross,
                id_orden: update.order_id,
                id_operacion: update.trade_id,
                orden_llena: update.status == OrderStatus::Filled,
                cantidad_acumulada: update.cumulative_filled_qty,
                objetivo_paciente: (update.client_order_id.starts_with("wdTP_GTX_")
                    && !update.client_order_id.ends_with("_IOC"))
                .then(|| update.client_order_id.clone()),
                reserva: entrada.and_then(|e| e.reserva),
                comision: comision_leida,
                activo_comision,
                cambio,
                comision_entrada_usdt: entrada
                    .filter(|e| a_cubrir <= e.cantidad)
                    .and_then(|e| e.prorrata(qty)),
                trigger,
                slippage_bps,
            };
            if lado_valido {
                salida = Some((trigger, entry_price, cierre.reserva.map(|r| r.0), false));
                cargo_usdt = cargo_usdt.or_else(|| cierre.comision_salida_usdt());
            }
            crate::trade_accounting::record_bracket_close(cierre.clone());
            // F412/F413/F271 (Sol, censo C-F7b §3): el cierre confirmado por
            // el exchange alimenta el canal independiente del Auditor
            // Interno vía el sink del host. Se notifica DESPUÉS del diario
            // (mismo evento, una sola vez por trade_id gracias al dedupe
            // del registry en apply_trade_update).
            self.sink.on_bracket_close(&cierre);
        } else if new_fill
            && (update.client_order_id.starts_with("cL_")
                || update.client_order_id.starts_with("cS_")
                || update.client_order_id.starts_with("mc_")
                // B3.10 (auditoría): remanente taker del maker-chase.
                || update.client_order_id.starts_with("mcT_"))
        {
            // B3.10 — FILL DE ENTRADA al diario: entradas taker ("cL_"/"cS_",
            // FIX -4015) y maker-chase ("mc_"). El flag maker habilita la
            // medición de selección adversa de la ruta maker.
            crate::trade_accounting::record_entry_fill(
                update.trade_time_ms,
                &update.symbol,
                update.side.eq_ignore_ascii_case("BUY"),
                update.last_filled_qty,
                update.last_filled_price,
                o.is_maker,
                update.commission,
                crate::trade_accounting::ContextoEntrada {
                    id_cliente: &update.client_order_id,
                    paredes: self.registry.paredes_de_entrada(
                        &update.client_order_id,
                        &update.symbol,
                        &update.side,
                    ),
                    comision_usdt: update.symbol.ends_with("USDT")
                        && matches!(
                            &comision_libro,
                            quantum_arena::dimensionable::ComisionDeFill::Activo(_)
                        ),
                },
            );
            entrada_propia = true;
        }
        if entrada_propia || salida.is_some() {
            // DEMO_TEL T2: el tradeId nativo del mismo fill (une con FILL e income);
            // si el evento no lo trajo (`t` ausente = 0), AUSENTE, nunca un sustituto.
            let alcance = if entrada_propia { "ENTRADA" } else { "SALIDA" };
            let cargo = comision_leida.map_or_else(|| "AUSENTE".to_owned(), |n| format!("{n:.8}"));
            let fee_trade_id = if update.trade_id == 0 {
                "AUSENTE".to_string()
            } else {
                update.trade_id.to_string()
            };
            let fee_asset = if update.commission_asset.is_empty() {
                "AUSENTE"
            } else {
                update.commission_asset.as_str()
            };
            println!(
                "DEMO_TEL event=TRADE_FEE ts={} symbol={} client_order_id={} trade_id={} fee={} fee_asset={} is_maker={} alcance={}",
                update.trade_time_ms, update.symbol, update.client_order_id, fee_trade_id, cargo, fee_asset, o.is_maker, alcance
            );
            let identificada = update.trade_id != 0 && update.order_id != 0;
            let mut bruto = 0.0;
            let mut aplanada = false;
            if let Some((motivo, precio, ranura, completa)) = salida {
                let largo = update.side == "SELL";
                let (ultimo, cantidad) = (update.last_filled_price, update.last_filled_qty);
                let calculo =
                    crate::trade_accounting::checked_gross_pnl(largo, precio, ultimo, cantidad);
                bruto = numero_del_evento(o.realized_profit.as_ref())
                    .or(calculo.ok())
                    .unwrap_or(f64::NAN);
                if identificada && precio.is_finite() && precio > 0.0 && bruto.is_finite() {
                    let slot = ranura.map_or_else(|| "AUSENTE".to_owned(), |i| i.to_string());
                    println!(
                        "DEMO_TEL event=TRADE_CLOSE ts={} close_id={} symbol={} slot={} dir={} entry_price={:.6} exit_price={:.6} gross_pnl={:.6} reason={} origen=REAL",
                        update.trade_time_ms, update.trade_id, update.symbol, slot,
                        if largo { "LONG" } else { "SHORT" }, precio, ultimo, bruto, motivo
                    );
                    aplanada = completa;
                }
            }
            if !identificada {
                cargo_usdt = None;
                bruto = f64::NAN;
            }
            self.registry.sumar_ejecucion(bruto, cargo_usdt, aplanada);
        }

        // CAPITAL-UNICO V4H (INV-G): todo fill que cierra posicion llega al libro del
        // dimensionable como debito exacto (comision - PnL realizado, con su `T`); un
        // credito no suma. Una liquidacion o un ADL (lo origina el exchange) veta ademas
        // la admision hasta el saldo siguiente.
        // Los cierres ajenos de USDT afectan al mismo saldo. El libro deduplica por moneda y trato.
        let externo = update.client_order_id.starts_with("autoclose")
            || update.client_order_id.starts_with("adl_autoclose");
        let cierre_ajeno = !propia
            && update.symbol.ends_with("USDT")
            && (update.execution_type.eq_ignore_ascii_case("TRADE")
                || externo && update.execution_type.eq_ignore_ascii_case("CALCULATED"))
            && (o.reduce_only
                || rp_f64 != 0.0
                || externo
                || lado_cerrado(&update.position_side, &update.side, false).is_some()
                || crate::trade_accounting::is_closing_bracket_order(&update.order_type));
        if cierre_ajeno || new_fill && (o.reduce_only || close_kind.is_some() || rp_f64 != 0.0) {
            // V4J (punto 2): otra moneda no resta del USDT; una comision desconocida no tiene
            // importe que retener: veto hasta una REST pedida despues (como un cierre externo).
            let comision_desconocida = matches!(
                comision_libro,
                quantum_arena::dimensionable::ComisionDeFill::Desconocida
            );
            let comision_usdt =
                if !comision_desconocida && update.commission_asset.eq_ignore_ascii_case("USDT") {
                    update.commission
                } else {
                    0.0
                };
            let indice = quantum_arena::symbol_registry::try_index(&update.symbol);
            let veta_cierre = externo || comision_desconocida || indice.is_none();
            let terminal = matches!(
                update.status,
                OrderStatus::Filled | OrderStatus::Canceled | OrderStatus::Expired
            );
            if let Some(arena) = self.arena.as_deref() {
                if indice.is_some() || cierre_ajeno {
                    // V4I (punto 5b): testigo y candado en el mismo paso. Bajo el mutex del
                    // puente, con la era de este socket y la sesion OMS vigentes (orden puente,
                    // puerta); un evento de la sesion anterior no escribe el libro.
                    let aplicado = self.puente.con_era_vigente(self.era, |_| {
                        let mut libro = arena
                            .config
                            .entry_publication_gate
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if let Some(coin_id) = indice {
                            libro.fill_de_cierre(
                                arena,
                                coin_id,
                                update.trade_id,
                                comision_usdt - rp_f64,
                                update.trade_time_ms,
                                terminal,
                            );
                        }
                        if veta_cierre {
                            libro.cierre_externo(arena);
                        }
                        drop(libro);
                    });
                    // INV-G: el veto del libro se suelta solo con una REST pedida despues de esto
                    // (el puente veta hasta entonces). Sin la puerta tomada (orden puente, puerta).
                    if veta_cierre && aplicado.is_some() {
                        let _ = self.puente.evidencia_perdida(self.era);
                    }
                }
            }
        }
        if !propia {
            return;
        }

        // CAPITAL-UNICO V4I (INV-E): cada fill de una entrada llega al libro por su identidad
        // (`trade_id`) con su comision REAL en USDT (otra moneda no carga el USDT); el evento
        // terminal de la orden aporta la marca que cubre toda su ejecucion. Un ACK acumulado no
        // la aporta. El padre maker (`mc_`) no la aporta: su remanente (`mcT_`) es otra orden.
        let coid = update.client_order_id.as_str();
        let es_entrada = coid.starts_with("cL_")
            || coid.starts_with("cS_")
            || coid.starts_with("mc_")
            || coid.starts_with("mcT_");
        let orden_terminal = matches!(
            update.status,
            OrderStatus::Filled | OrderStatus::Canceled | OrderStatus::Expired
        );
        if es_entrada && (new_fill || orden_terminal) {
            if let Some(arena) = self.arena.as_deref() {
                if let Some(coin_id) = quantum_arena::symbol_registry::try_index(&update.symbol) {
                    // V4J (puntos 2 y 3): con su cantidad (`l`) y la comision tal como llego;
                    // sin `T` el fill no lleva marca. Una comision desconocida sin reserva veta
                    // hasta una REST pedida despues (el libro lo devuelve).
                    let cantidad =
                        Some(update.last_filled_qty).filter(|q| q.is_finite() && *q > 0.0);
                    let aplicado = self.puente.con_era_vigente(self.era, |_| {
                        let mut libro = arena
                            .config
                            .entry_publication_gate
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let mut veta = false;
                        // Un evento sin ejecucion (`l` = 0: NEW, CANCELED, EXPIRED) no es un fill.
                        if new_fill && cantidad_e8 != Some(0) {
                            let fill = quantum_arena::dimensionable::FillDelStream {
                                trade_id: update.trade_id,
                                cantidad,
                                cantidad_e8,
                                acumulado_e8,
                                comision: comision_libro,
                                marca: marca_fill,
                            };
                            veta = libro.fill_de_entrada_del_stream(arena, coin_id, coid, &fill);
                        }
                        if let (true, false, Some(t)) =
                            (orden_terminal, coid.starts_with("mc_"), marca_fill)
                        {
                            libro.marca_de_orden_con_acumulado(
                                arena,
                                coin_id,
                                coid,
                                t,
                                acumulado_e8,
                            );
                        }
                        veta
                    });
                    if aplicado == Some(true) {
                        let _ = self.puente.evidencia_perdida(self.era);
                    }
                }
            }
        }

        if revisar_hermana(
            &update,
            new_fill,
            o.reduce_only,
            &crate::purga_pendiente::PURGAS_PENDIENTES,
        ) {
            quantum_arena::protection_health::mark_dirty();
        }
    }

    fn on_account_update(&self, text: &str) {
        #[derive(Deserialize)]
        struct Balance {
            #[serde(rename = "a")]
            asset: String,
            #[serde(rename = "wb")]
            #[serde(deserialize_with = "crate::order_types::string_or_f64_opt", default)]
            wallet_balance: Option<f64>,
            /// CARTERA-2a: `cw` (cross wallet balance) y `bc` (balance
            /// change) si vienen; la sombra los conserva, el plano
            /// operativo no los usa.
            #[serde(rename = "cw")]
            #[serde(deserialize_with = "crate::order_types::string_or_f64_opt", default)]
            cross_wallet: Option<f64>,
            #[serde(rename = "bc")]
            #[serde(deserialize_with = "crate::order_types::string_or_f64_opt", default)]
            balance_change: Option<f64>,
        }
        #[derive(Deserialize)]
        struct Position {
            #[serde(rename = "s")]
            symbol: String,
            /// V3 (P1.3): ausente o ilegible no es cero (un cero cerraría la
            /// posición): se lee aparte con [`numero_del_evento`].
            #[serde(rename = "pa", default)]
            position_amt: Option<serde_json::Value>,
            #[serde(rename = "ep")]
            #[serde(deserialize_with = "crate::order_types::string_or_f64", default)]
            entry_price: f64,
            /// V3 (P1.3): ausente o ilegible no es cero (borraría la pérdida abierta).
            #[serde(rename = "up", default)]
            unrealized_pnl: Option<serde_json::Value>,
            #[serde(rename = "iw")]
            #[serde(deserialize_with = "crate::order_types::string_or_f64", default)]
            isolated_wallet: f64,
            #[serde(rename = "ps", default)]
            position_side: String,
            /// Activo de margen de la posición, si el evento lo trae.
            #[serde(rename = "ma", default)]
            margin_asset: Option<String>,
        }
        #[derive(Deserialize)]
        struct AccountData {
            #[serde(default, rename = "B")]
            balances: Vec<Balance>,
            #[serde(default, rename = "P")]
            positions: Vec<Position>,
        }
        #[derive(Deserialize)]
        struct Event {
            #[serde(rename = "E", default)]
            event_time: Option<u64>,
            #[serde(rename = "T", default)]
            transaction_time: Option<u64>,
            a: AccountData,
        }
        let mut ev = match serde_json::from_str::<Event>(text) {
            Ok(ev) => ev,
            Err(e) => {
                // V3 (P1.3): un ACCOUNT_UPDATE ilegible es evidencia perdida:
                // la equity queda incompleta y se vetan las entradas hasta
                // resincronizar por REST.
                eprintln!("⚠️ [CAPITAL] ACCOUNT_UPDATE ilegible ({e}): equity incompleta hasta resincronizar");
                // V4B: sin corte del socket: evidencia perdida y anclaje nuevo.
                let _ = self.puente.evidencia_perdida(self.era);
                return;
            }
        };
        // La cuenta plana puede llegar antes que FILLED. Vetar antes de publicar el saldo.
        let paciente = crate::executor::objetivo_paciente_activo();
        if paciente {
            let dual = self
                .ejecutor
                .as_ref()
                .is_some_and(|e| e.is_hedge_mode.load(Ordering::SeqCst));
            for p in &ev.a.positions {
                let lado = p.position_side.as_str();
                if (matches!(lado, "LONG" | "SHORT") || !dual && matches!(lado, "BOTH" | ""))
                    && numero_del_evento(p.position_amt.as_ref()) == Some(0.0)
                    && crate::reparto::del_bot(&p.symbol)
                {
                    // BOTH se purga por símbolo, como en vigilante::lado_de_la_purga.
                    crate::purga_pendiente::PURGAS_PENDIENTES
                        .anotar(&p.symbol, p.position_side != "SHORT");
                }
            }
        }

        // CAPITAL-UNICO V2 (decisión 1 del coordinador; P1.1 y P1.4 de Codex
        // QRA): SALDO y EQUITY por separado, a través del puente de la cuenta.
        // Antes se publicaba `wb + uPnL` (de TODAS las posiciones cacheadas,
        // de cualquier activo) como el capital: con wb 100 y uPnL −60, REST
        // leía 100 y el stream 40.
        let activo = crate::execution_evidence::ACTIVO_DE_MARGEN;
        let filas: Vec<&Balance> = ev.a.balances.iter().filter(|b| b.asset == activo).collect();
        if filas.len() > 1 {
            // Mismo criterio que REST (`parse_account_capital`): USDT repetido
            // no es evidencia de saldo. El evento no cambia el capital.
            eprintln!("🚨 [CAPITAL] ACCOUNT_UPDATE con {activo} repetido en B[]: descartado para el capital");
            // V4D (P2, regresiones de parser): el lote se pierde entero (saldo
            // y posiciones); como un evento ilegible, es evidencia perdida sin
            // corte: equity incompleta, entradas vetadas y REST de recuperación.
            let _ = self.puente.evidencia_perdida(self.era);
        } else {
            // Ausente (sin fila o sin `wb`) no es cero; negativo o no finito no
            // es un saldo con que operar (REST tampoco lo acepta).
            let saldo = filas
                .first()
                .and_then(|b| b.wallet_balance)
                .filter(|wb| wb.is_finite() && *wb >= 0.0);
            let posiciones =
                ev.a.positions
                    .iter()
                    .filter(|p| {
                        crate::puente_cuenta::margen_en_activo(
                            &p.symbol,
                            p.margin_asset.as_deref(),
                            activo,
                        )
                    })
                    .map(|p| {
                        let lado = if p.position_side.is_empty() {
                            "BOTH".to_string()
                        } else {
                            p.position_side.clone()
                        };
                        // V3 (P1.3): cantidad o PnL ausente o no finito = dato
                        // inválido (equity incompleta), nunca un cierre ni un cero.
                        let cantidad = numero_del_evento(p.position_amt.as_ref());
                        let upnl = numero_del_evento(p.unrealized_pnl.as_ref());
                        let dato = match (cantidad, upnl) {
                            (Some(c), _) if c.abs() <= 1e-8 => {
                                crate::puente_cuenta::DatoPosicion::Cerrada
                            }
                            (Some(c), Some(u)) => crate::puente_cuenta::DatoPosicion::Abierta {
                                cantidad: c,
                                upnl: u,
                            },
                            _ => crate::puente_cuenta::DatoPosicion::Invalida,
                        };
                        ((p.symbol.clone(), lado), dato)
                    })
                    .collect();
            // V4B: se conservan las dos marcas: `T` ordena el componente y `E`,
            // dentro del mismo socket, desempata dos eventos con la misma `T`.
            let hora_evento = ev.event_time.filter(|t| *t > 0);
            let evento = crate::puente_cuenta::EventoStream {
                tiempo_ms: ev.transaction_time.or(ev.event_time).filter(|t| *t > 0),
                saldo,
                posiciones,
            };
            let socket = match self.socket.load(Ordering::Acquire) {
                SIN_SOCKET => self.puente.socket(),
                s => s,
            };
            // V3 (P1.2): la publicación sale de la misma sección crítica que
            // la decisión del puente: una transición no se cuela en medio.
            let sink = &self.sink;
            let con_saldo = evento.saldo.is_some();
            // DEMO_TEL T2: la revisión aceptada viaja al sink sólo para el registro.
            let revision = RevisionSaldo {
                fuente: "WS",
                era: self.era,
                socket,
                marca_ms: evento.tiempo_ms,
                hora_evento_ms: hora_evento,
            };
            let r = self.puente.observar_stream_del_socket(
                self.era,
                socket,
                hora_evento,
                &evento,
                |obs| {
                    // Una actualización sólo de posiciones no cambia el saldo:
                    // se publica la equity con el saldo que ya había.
                    if con_saldo {
                        sink.on_capital_aceptado(obs.saldo, &revision);
                    }
                    sink.on_equity(obs.equity);
                },
            );
            if let Err(e) = r {
                // V4B: fuente, T, E y motivo (el host además lo resume cada 60 s).
                println!(
                    "⚠️ [CAPITAL] ACCOUNT_UPDATE no aplicado: fuente=stream socket={socket} T={} E={} motivo={}: {e}",
                    evento.tiempo_ms.map_or_else(|| "N/D".to_string(), |t| t.to_string()),
                    hora_evento.map_or_else(|| "N/D".to_string(), |t| t.to_string()),
                    e.motivo()
                );
            }
        }

        // CARTERA-2a (F1 sombra): TODOS los B[] y P[] del evento van al
        // canal de cartera del puente. No pasa por el filtro USDT ni por
        // on_capital/on_equity: ésos quedan exactamente igual. Un rechazo
        // de la sombra (otra era/socket) no afecta al plano operativo.
        {
            use crate::puente_cuenta::{EventoCartera, FilaPosicionCartera, FilaSaldoActivo};
            let activos_cartera =
                ev.a.balances
                    .iter()
                    .map(|b| {
                        (
                            b.asset.clone(),
                            FilaSaldoActivo {
                                wallet_balance: b.wallet_balance,
                                margin_available: None,
                                cross_wallet: b.cross_wallet,
                                balance_change: b.balance_change,
                                marca_ms: None,
                            },
                        )
                    })
                    .collect();
            let posiciones_cartera =
                ev.a.positions
                    .iter()
                    .map(|p| {
                        let lado = if p.position_side.is_empty() {
                            "BOTH".to_string()
                        } else {
                            p.position_side.clone()
                        };
                        FilaPosicionCartera {
                            clave: (p.symbol.clone(), lado),
                            margin_asset: p.margin_asset.clone(),
                            cantidad: numero_del_evento(p.position_amt.as_ref()),
                            upnl: numero_del_evento(p.unrealized_pnl.as_ref()),
                            marca_ms: None,
                        }
                    })
                    .collect();
            let tiempo_ms = if self.puente.uso_cartera_activo() {
                ev.transaction_time
                    .filter(|t| *t > 0)
                    .or(ev.event_time.filter(|t| *t > 0))
            } else {
                ev.transaction_time.or(ev.event_time).filter(|t| *t > 0)
            };
            let evento_cartera = EventoCartera {
                tiempo_ms,
                activos: activos_cartera,
                posiciones: posiciones_cartera,
            };
            let socket_cartera = match self.socket.load(Ordering::Acquire) {
                SIN_SOCKET => self.puente.socket(),
                s => s,
            };
            let _ = self
                .puente
                .observar_cartera_stream(self.era, socket_cartera, &evento_cartera);
        }

        // Ambos cálculos de equity necesitan incluso las pérdidas de posiciones ajenas.
        // Filtrar sólo la vista operativa, antes de purgar protecciones o avisar al host.
        if crate::reparto::activo() {
            ev.a.positions
                .retain(|p| crate::reparto::del_bot(&p.symbol));
        }
        if !ev.a.positions.is_empty() {
            if paciente {
                quantum_arena::protection_health::mark_dirty();
            }
            let positions: Vec<RemotePosition> = ev
                .a
                .positions
                .iter()
                .map(|p| RemotePosition {
                    symbol: p.symbol.clone(),
                    // Sólo para el log del host (`on_positions`); el capital
                    // no sale de aquí.
                    position_amt: numero_del_evento(p.position_amt.as_ref()).unwrap_or(0.0),
                    entry_price: if p.entry_price.is_finite() && p.entry_price >= 0.0 {
                        p.entry_price
                    } else {
                        0.0
                    },
                    unrealized_pnl: numero_del_evento(p.unrealized_pnl.as_ref()).unwrap_or(0.0),
                    isolated_wallet: if p.isolated_wallet.is_finite() && p.isolated_wallet >= 0.0 {
                        p.isolated_wallet
                    } else {
                        0.0
                    },
                    position_side: p.position_side.clone(),
                })
                .collect();
            self.sink.on_positions(&positions);
        }
    }
}

/// V3 (P1.3): número de un campo del evento; `None` si falta, está vacío, no
/// es numérico o no es finito (nunca un cero inventado).
/// CAPITAL-UNICO V4J (punto 2): un decimal del stream (`"0.005"` o `0.005`) en unidades de
/// 1e-8, exacto: sin signo, hasta 8 cifras decimales (mas cifras distintas de cero: `None`).
fn decimal_e8(v: Option<&serde_json::Value>) -> Option<i64> {
    let texto = match v? {
        serde_json::Value::String(s) => s.trim().to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        _ => return None,
    };
    let (entero, fraccion) = texto.split_once('.').unwrap_or((texto.as_str(), ""));
    if entero.is_empty()
        || !entero.bytes().all(|b| b.is_ascii_digit())
        || !fraccion.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let (cifras, resto) = fraccion.split_at(fraccion.len().min(8));
    if resto.bytes().any(|b| b != b'0') {
        return None;
    }
    let mut frac = cifras.to_string();
    while frac.len() < 8 {
        frac.push('0');
    }
    entero
        .parse::<i64>()
        .ok()?
        .checked_mul(100_000_000)?
        .checked_add(frac.parse::<i64>().ok()?)
}

/// La marca de creación es local. Sólo una GTX en reposo admite desfase y nunca más allá del trato.
pub fn limite_entrada(id: &str, trato_ms: u64) -> u64 {
    let marca = if let Some(s) = id.strip_prefix("wdTP_GTX_") {
        Some(s.strip_suffix("_IOC").unwrap_or(s))
    } else {
        ["wdTP_", "wdSL_"]
            .into_iter()
            .find_map(|prefijo| id.strip_prefix(prefijo))
            .and_then(|s| s.split_once('_').map(|(marca, _)| marca))
    };
    // El host emite micros Unix. Los identificadores antiguos o ajenos no datan la entrada.
    let creacion = marca
        .filter(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<u64>().ok());
    creacion.map_or(trato_ms, |micros| {
        let margen = if id.starts_with("wdTP_GTX_") && !id.ends_with("_IOC") {
            500
        } else {
            0
        };
        trato_ms.min((micros / 1_000).saturating_add(margen))
    })
}

fn numero_del_evento(v: Option<&serde_json::Value>) -> Option<f64> {
    match v? {
        serde_json::Value::String(s) => s.trim().parse::<f64>().ok(),
        serde_json::Value::Number(n) => n.as_f64(),
        _ => None,
    }
    .filter(|x| x.is_finite())
}

/// M1 (r1b): vista f64 de un importe del evento que viaja como `Value` crudo (`L`,
/// `rp`). Ausente => 0.0, el `default` de serde que el campo siempre tuvo. Presente
/// e ilegible => `None`: el llamador descarta el evento, igual que cuando el campo
/// se leia con `string_or_f64` y su parseo fallaba. Nunca un 0.0 inventado.
fn numero_o_ausente(v: Option<&serde_json::Value>) -> Option<f64> {
    match v {
        None => Some(0.0),
        Some(_) => numero_del_evento(v),
    }
}

/// M1 (r1b): eventos ORDER_TRADE_UPDATE descartados por traer `L` o `rp` presente
/// e ilegible (antes de r1 se perdia el evento sin dejar rastro). Solo lo lee el
/// host para publicarlo (M2).
static EVENTOS_CON_IMPORTE_ILEGIBLE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// M1 (r1b): eventos descartados desde el arranque por `L` o `rp` ilegible.
pub fn eventos_con_importe_ilegible() -> u64 {
    EVENTOS_CON_IMPORTE_ILEGIBLE.load(Ordering::Relaxed)
}

// La primera muestra acredita A-CONF-5. Varias dejan evidencia si llegan
// actualizaciones distintas al arrancar, sin convertir el UDS en un diario.
const CAPTURA_UDS_EVENTOS: usize = 8;
// Cota de la copia diagnostica por evento. El ruteo conserva el frame original
// incluso si la copia supera el limite.
const CAPTURA_UDS_BYTES_POR_EVENTO: usize = 256 * 1024;
const SEGUNDOS_POR_MINUTO: u64 = 60;
const MINUTOS_POR_HORA: u128 = 60;
const HORAS_POR_DIA: u128 = 24;

#[derive(serde::Serialize)]
struct EventoCapturaUds {
    recibido_unix_ms: u128,
    texto: String,
}

struct CapturaUds {
    // None como mensaje marca un frame demasiado grande, sin copiar su texto.
    emisor: Option<SyncSender<Option<EventoCapturaUds>>>,
    restantes: usize,
}

impl CapturaUds {
    fn desde_entorno(is_testnet: bool) -> Option<Self> {
        if !is_testnet {
            return None;
        }
        let carpeta = std::env::var_os("DEMO_CAPTURA_UDS")?;
        let carpeta = std::path::PathBuf::from(carpeta);
        if !carpeta.is_absolute() {
            let _ = writeln!(
                io::stderr().lock(),
                "[CAPTURA-UDS] DEMO_CAPTURA_UDS requiere una carpeta absoluta."
            );
            return None;
        }
        let (captura, receptor) = Self::canal();
        let escritor = std::thread::Builder::new()
            .name("captura-uds".into())
            .spawn(move || {
                if let Err(error) = guardar_captura_uds(&carpeta, receptor) {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "[CAPTURA-UDS] Error de escritura ({:?}).",
                        error.kind()
                    );
                }
            });
        if let Err(error) = escritor {
            let _ = writeln!(
                io::stderr().lock(),
                "[CAPTURA-UDS] Error al iniciar el escritor ({:?}).",
                error.kind()
            );
            return None;
        }
        Some(captura)
    }

    fn canal() -> (Self, Receiver<Option<EventoCapturaUds>>) {
        let (emisor, receptor) = mpsc::sync_channel(CAPTURA_UDS_EVENTOS);
        (
            Self {
                emisor: Some(emisor),
                restantes: CAPTURA_UDS_EVENTOS,
            },
            receptor,
        )
    }

    fn registrar(&mut self, texto: &str) {
        let Some(emisor) = &self.emisor else {
            return;
        };
        let evento = (texto.len() <= CAPTURA_UDS_BYTES_POR_EVENTO).then(|| EventoCapturaUds {
            recibido_unix_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duracion| duracion.as_millis()),
            texto: texto.to_owned(),
        });
        // Un solo productor y tantos lugares como eventos: la cola nunca
        // necesita esperar a que el escritor libere espacio.
        self.restantes -= 1;
        if emisor.try_send(evento).is_err() || self.restantes == 0 {
            self.emisor = None;
        }
    }
}

fn guardar_captura_uds(
    carpeta: &Path,
    receptor: Receiver<Option<EventoCapturaUds>>,
) -> io::Result<()> {
    let mut eventos = receptor.into_iter().filter_map(|evento| {
        if evento.is_none() {
            let _ = writeln!(
                io::stderr().lock(),
                "[CAPTURA-UDS] ACCOUNT_UPDATE supera la cota de {} bytes.",
                CAPTURA_UDS_BYTES_POR_EVENTO
            );
        }
        evento
    });
    let Some(primero) = eventos.next() else {
        return Ok(());
    };
    let minutos = primero.recibido_unix_ms / Duration::from_secs(SEGUNDOS_POR_MINUTO).as_millis();
    let hora = (minutos / MINUTOS_POR_HORA) % HORAS_POR_DIA;
    let minuto = minutos % MINUTOS_POR_HORA;
    let ruta = carpeta.join(format!("aconf5_account_update_{hora:02}{minuto:02}.jsonl"));
    let mut archivo = File::create_new(ruta)?;
    for evento in std::iter::once(primero).chain(eventos) {
        escribir_linea_captura_uds(&mut archivo, &evento)?;
    }
    Ok(())
}

fn escribir_linea_captura_uds(
    archivo: &mut impl Write,
    evento: &EventoCapturaUds,
) -> io::Result<()> {
    let mut linea = serde_json::to_vec(evento).map_err(io::Error::other)?;
    linea.push(b'\n');
    archivo.write_all(&linea)
}

#[cfg(test)]
mod pruebas_binding_reader_f7 {
    use super::{abrir_y_dividir, OrigenReaderF7};
    use crate::puente_cuenta::{PuenteCuenta, Rechazo};
    use std::cell::Cell;

    #[test]
    fn conserva_lector_y_testigo_por_apertura() {
        let sesion = 7;
        let puente = PuenteCuenta::con_sesion(sesion);
        let era = puente.era();
        let inicial = puente.socket();
        let conectar = |stream| {
            let pasos = Cell::new(0);
            let par = abrir_y_dividir(
                stream,
                || {
                    assert_eq!(pasos.replace(1), 0);
                    Some(puente.abrir_socket_con_testigo(era).expect("alta vigente"))
                },
                |partes| {
                    assert_eq!(pasos.replace(2), 1);
                    partes
                },
            );
            assert_eq!(pasos.get(), 2);
            par
        };

        let (write_a, lector_a) = conectar(("write-A", "frame-A"));
        let (write_b, lector_b) = conectar(("write-B", "frame-B"));
        let pid = std::process::id();
        assert_eq!((write_a, lector_a.read), ("write-A", "frame-A"));
        assert_eq!((write_b, lector_b.read), ("write-B", "frame-B"));
        assert_eq!(
            lector_a.origen.as_ref().map(OrigenReaderF7::partes),
            Some((pid, era, sesion, inicial + 1)),
        );
        assert_eq!(
            lector_b.origen.as_ref().map(OrigenReaderF7::partes),
            Some((pid, era, sesion, inicial + 2)),
        );
        assert_eq!(puente.socket(), inicial + 2);
    }

    #[test]
    fn fallback_conserva_reader_sin_reetiquetar() {
        let puente = PuenteCuenta::con_sesion(7);
        let era = puente.era();
        let vigente = puente.abrir_socket(era).expect("alta legacy vigente");
        let (write, lector) = abrir_y_dividir(
            ("write-fallback", "frame-fallback"),
            || match puente.abrir_socket_con_testigo(era + 1) {
                Err(Rechazo::OtraEra) => None,
                _ => panic!("el alta ajena debía devolver OtraEra"),
            },
            |partes| partes,
        );
        assert_eq!((write, lector.read), ("write-fallback", "frame-fallback"));
        assert!(lector.origen.is_none());
        assert_eq!(puente.socket(), vigente);
    }
}

#[cfg(test)]
mod pruebas_vinculo_orden_algo {
    use super::*;

    #[derive(Default)]
    struct Captura(std::sync::Mutex<Vec<VinculoOrdenAlgo>>);

    impl AccountSink for Captura {
        fn on_capital(&self, _: f64) {}
        fn on_positions(&self, _: &[RemotePosition]) {}
        fn on_bracket_close(&self, _: &crate::trade_accounting::BracketClose) {}

        fn on_algo_order_link(&self, vinculo: &VinculoOrdenAlgo) {
            self.0.lock().unwrap().push(vinculo.clone());
        }
    }

    #[test]
    fn reparto_solo_vincula_algos_propias() {
        crate::reparto::con_lista_prueba(&["BTCUSDT"], || {
            let sink = Arc::new(Captura::default());
            let streamer = UserDataStreamer::new(
                BinanceClient::new("fixture".into(), true),
                Arc::new(OrderRegistry::new()),
            )
            .with_sink(sink.clone());
            for simbolo in ["ETHUSDT", "BTCUSDT"] {
                let ev = serde_json::json!({"e":"ALGO_UPDATE","o":{
                    "s":simbolo,"caid":"wdTP_7","aid":7,"ai":8,"X":"TRIGGERED"
                }});
                streamer.dispatch(ev.to_string().as_bytes());
            }
            let vinculos = sink.0.lock().unwrap();
            assert_eq!(vinculos.len(), 1);
            assert_eq!(vinculos[0].symbol, "BTCUSDT");
        });
    }

    #[test]
    fn algo_update_entrega_id_nativo_exacto_al_sink() {
        let sink = Arc::new(Captura::default());
        let streamer = UserDataStreamer::new(
            BinanceClient::new("fixture".into(), true),
            Arc::new(OrderRegistry::new()),
        )
        .with_sink(sink.clone());
        streamer.dispatch(
            br#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":2148719,"ai":"9007199254740993","X":"TRIGGERED"}}"#,
        );
        assert_eq!(
            sink.0.lock().unwrap().as_slice(),
            &[VinculoOrdenAlgo {
                symbol: "BTCUSDT".into(),
                client_algo_id: "bot_TP".into(),
                algo_id: 2148719,
                actual_order_id: 9007199254740993,
            }]
        );
    }

    #[test]
    fn algo_update_omite_ausencias_y_no_infiere_desde_otro_id() {
        for evento in [
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"X":"NEW"}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","ai":"102"}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"ai":""}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"ai":0}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"ai":null}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"i":102}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","c":"bot_TP","aid":71,"ai":"102"}}"#,
        ] {
            assert!(parsear_vinculo_orden_algo(evento).is_none(), "{evento}");
        }
    }

    #[test]
    fn algo_update_rechaza_alias_conflictivos_y_claves_repetidas() {
        for evento in [
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"algoId":72,"ai":"102"}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"ai":"102","actualOrderId":"103"}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"ai":"102","ai":"103"}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"ai":"18446744073709551616"}}"#,
            r#"{"e":"ALGO_UPDATE","o":{"s":"BTCUSDT","caid":"bot_TP","aid":71,"ai":102.0}}"#,
        ] {
            assert!(parsear_vinculo_orden_algo(evento).is_none(), "{evento}");
        }
    }

    #[test]
    fn algo_update_solo_corresponde_a_la_orden_real_del_mismo_simbolo() {
        let vinculo = parsear_vinculo_orden_algo(
            r#"{"e":"ALGO_UPDATE","o":{"symbol":"BTCUSDT","clientAlgoId":"bot_TP","algoId":"71","actualOrderId":102}}"#,
        )
        .unwrap();

        assert!(vinculo.coincide_con_orden("BTCUSDT", 102));
        assert!(!vinculo.coincide_con_orden("BTCUSDT", 103));
        assert!(!vinculo.coincide_con_orden("BTCUSDT", 71));
        assert!(!vinculo.coincide_con_orden("ETHUSDT", 102));
    }
}

#[cfg(test)]
mod pruebas_captura_uds {
    use super::*;

    #[test]
    fn cola_captura_los_primeros_eventos_en_orden_sin_consumidor() {
        let (mut captura, receptor) = CapturaUds::canal();
        for numero in 0..=CAPTURA_UDS_EVENTOS {
            captura.registrar(&numero.to_string());
        }
        let eventos: Vec<_> = receptor
            .try_iter()
            .flatten()
            .map(|evento| evento.texto)
            .collect();
        let esperados: Vec<_> = (0..CAPTURA_UDS_EVENTOS)
            .map(|numero| numero.to_string())
            .collect();
        assert_eq!(eventos, esperados);
        assert!(captura.emisor.is_none());
    }

    #[test]
    fn descarta_frame_grande_y_conserva_texto_y_hora_en_una_linea(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (mut captura, receptor) = CapturaUds::canal();
        captura.registrar(&"x".repeat(CAPTURA_UDS_BYTES_POR_EVENTO + 1));
        assert!(receptor.try_recv()?.is_none());

        let texto = " {\n  \"e\": \"ACCOUNT_UPDATE\", \"a\": {\"B\": [], \"P\": []}\n} ";
        captura.registrar(texto);
        let evento = receptor.try_recv()?.ok_or("falta ACCOUNT_UPDATE")?;
        let mut salida = Vec::new();
        escribir_linea_captura_uds(&mut salida, &evento)?;
        assert_eq!(salida.split(|&byte| byte == b'\n').count(), 2);
        assert_eq!(salida.last(), Some(&b'\n'));
        let linea: serde_json::Value = serde_json::from_slice(&salida)?;
        assert_eq!(
            linea.get("texto").and_then(serde_json::Value::as_str),
            Some(texto)
        );
        assert_eq!(
            linea
                .get("recibido_unix_ms")
                .and_then(serde_json::Value::as_u64),
            Some(u64::try_from(evento.recibido_unix_ms)?)
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_order_trade_update_event() {
        // Estructura real de Binance (campos como string).
        let raw = r#"{"e":"ORDER_TRADE_UPDATE","E":1700000000000,"o":{"s":"BTCUSDT","c":"myId123","S":"BUY","o":"LIMIT","f":"GTX","q":"2.0","p":"60000","ap":"60050","sp":"0","X":"PARTIALLY_FILLED","i":99,"l":"0.5","z":"0.5","L":"60050","n":"0.0001","N":"BNB","T":1700000000000,"t":7,"m":false}}"#;
        #[derive(Deserialize)]
        struct Raw {
            #[serde(rename = "c")]
            client_order_id: String,
            #[serde(rename = "s")]
            symbol: String,
            #[serde(rename = "S")]
            side: String,
            #[serde(rename = "o")]
            order_type: String,
            #[serde(rename = "X")]
            order_status: String,
            #[serde(rename = "i")]
            order_id: u64,
            #[serde(rename = "q")]
            #[serde(deserialize_with = "crate::order_types::string_or_f64", default)]
            orig_qty: f64,
            #[serde(rename = "z")]
            #[serde(deserialize_with = "crate::order_types::string_or_f64", default)]
            cumulative_filled_qty: f64,
            #[serde(rename = "l")]
            #[serde(deserialize_with = "crate::order_types::string_or_f64", default)]
            last_filled_qty: f64,
        }
        // El evento real envuelve los datos en "o": {...} (igual que el parser de producción).
        #[derive(Deserialize)]
        struct Event {
            o: Raw,
        }
        let v: Raw = serde_json::from_str::<Event>(raw)
            .expect("parse WS event")
            .o;
        assert_eq!(v.client_order_id, "myId123");
        assert_eq!(v.symbol, "BTCUSDT");
        assert_eq!(v.side, "BUY");
        assert_eq!(v.order_type, "LIMIT");
        assert_eq!(v.orig_qty, 2.0);
        assert_eq!(v.order_status, "PARTIALLY_FILLED");
        assert!((v.cumulative_filled_qty - 0.5).abs() < 1e-12);
        assert!((v.last_filled_qty - 0.5).abs() < 1e-12);
        assert_eq!(v.order_id, 99);
    }

    #[test]
    fn account_update_routes_to_sink() {
        use std::sync::atomic::AtomicU64;
        let raw = r#"{"e":"ACCOUNT_UPDATE","a":{"B":[{"a":"USDT","wb":"105.25"}],"P":[{"s":"BTCUSDT","pa":"0.002","ep":"60000","up":"1.5","iw":"0"}]}}"#;
        struct Cap(AtomicU64, AtomicU64);
        impl AccountSink for Cap {
            fn on_capital(&self, usdt: f64) {
                self.0.store(
                    (usdt * 100.0).round() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            fn on_equity(&self, usdt: f64) {
                self.1.store(
                    (usdt * 100.0).round() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            fn on_positions(&self, _p: &[RemotePosition]) {}
            fn on_bracket_close(&self, _c: &crate::trade_accounting::BracketClose) {}
        }
        let sink = Arc::new(Cap(AtomicU64::new(0), AtomicU64::new(0)));
        let streamer = UserDataStreamer::new(
            BinanceClient::new("k".into(), true),
            Arc::new(OrderRegistry::new()),
        )
        .with_sink(sink.clone());
        streamer.dispatch(raw.as_bytes());
        // CAPITAL-UNICO V2 (P1.1 de Codex QRA): el puente del saldo lleva sólo
        // el `wb` de USDT (antes 106.75 = wb + uPnL); la equity va aparte.
        assert_eq!(sink.0.load(std::sync::atomic::Ordering::Relaxed), 10525);
        assert_eq!(sink.1.load(std::sync::atomic::Ordering::Relaxed), 10675);
    }

    #[test]
    fn account_update_with_zero_balance_routes_to_sink_and_does_not_invent_missing_field() {
        use std::sync::atomic::{AtomicBool, AtomicU64};

        struct CapTrack {
            called: AtomicBool,
            val_bits: AtomicU64,
        }
        impl AccountSink for CapTrack {
            fn on_capital(&self, usdt: f64) {
                self.called
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                self.val_bits
                    .store(usdt.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
            fn on_positions(&self, _p: &[RemotePosition]) {}
            fn on_bracket_close(&self, _c: &crate::trade_accounting::BracketClose) {}
        }

        // 1. Cero observado explícito: "wb": "0.0" debe emitir on_capital(0.0)
        let sink_zero = Arc::new(CapTrack {
            called: AtomicBool::new(false),
            val_bits: AtomicU64::new(f64::NAN.to_bits()),
        });
        let streamer_zero = UserDataStreamer::new(
            BinanceClient::new("k".into(), true),
            Arc::new(OrderRegistry::new()),
        )
        .with_sink(sink_zero.clone());
        let raw_zero = r#"{"e":"ACCOUNT_UPDATE","a":{"B":[{"a":"USDT","wb":"0.0"}],"P":[]}}"#;
        streamer_zero.dispatch(raw_zero.as_bytes());
        assert!(
            sink_zero.called.load(std::sync::atomic::Ordering::Relaxed),
            "on_capital DEBE llamarse cuando Binance reporta wb=0.0"
        );
        let val_zero = f64::from_bits(
            sink_zero
                .val_bits
                .load(std::sync::atomic::Ordering::Relaxed),
        );
        assert_eq!(val_zero, 0.0);

        // 2. Campo "wb" ausente: NO debe inventar un 0.0 silencioso ni emitir on_capital
        let sink_missing = Arc::new(CapTrack {
            called: AtomicBool::new(false),
            val_bits: AtomicU64::new(f64::NAN.to_bits()),
        });
        let streamer_missing = UserDataStreamer::new(
            BinanceClient::new("k".into(), true),
            Arc::new(OrderRegistry::new()),
        )
        .with_sink(sink_missing.clone());
        let raw_missing = r#"{"e":"ACCOUNT_UPDATE","a":{"B":[{"a":"USDT"}],"P":[]}}"#;
        streamer_missing.dispatch(raw_missing.as_bytes());
        assert!(
            !sink_missing
                .called
                .load(std::sync::atomic::Ordering::Relaxed),
            "on_capital NO debe llamarse si el campo 'wb' está ausente (sin fabricación de cero)"
        );
    }

    #[test]
    fn test_dispatch_order_trade_update_to_registry() {
        let registry = Arc::new(OrderRegistry::new());
        registry.register_intent("ORD_101", "BTCUSDT", "BUY", "LONG", "LIMIT", 1.0, 1000);

        let streamer =
            UserDataStreamer::new(BinanceClient::new("key".into(), true), registry.clone());

        let trade_event = r#"{"e":"ORDER_TRADE_UPDATE","E":1700000000000,"o":{"s":"BTCUSDT","c":"ORD_101","S":"BUY","ps":"LONG","o":"LIMIT","f":"GTC","q":"1.0","p":"50000","ap":"50000","sp":"0","X":"FILLED","i":10101,"l":"1.0","z":"1.0","L":"50000","n":"0.0001","N":"USDT","T":1700000000000,"t":1,"m":false}}"#;
        streamer.dispatch(trade_event.as_bytes());

        let order = registry.get("ORD_101");
        assert_eq!(order.map(|o| o.status), Some(OrderStatus::Filled));
    }

    /// Serializa las pruebas de este binario que tocan el deposito global de
    /// `fuente_fills` (mismo patron que `TEST_QUEUE_LOCK` de trade_accounting).
    static FUENTE_FILLS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[derive(Default)]
    struct VistaOperativa {
        posiciones: std::sync::Mutex<Vec<Vec<String>>>,
        cierre: AtomicBool,
    }

    impl AccountSink for VistaOperativa {
        fn on_capital(&self, _: f64) {}
        fn on_positions(&self, filas: &[RemotePosition]) {
            self.posiciones
                .lock()
                .unwrap()
                .push(filas.iter().map(|p| p.symbol.clone()).collect());
        }
        fn on_bracket_close(&self, _: &crate::trade_accounting::BracketClose) {
            self.cierre.store(true, Ordering::Relaxed);
        }
    }

    #[test]
    fn reparto_posiciones_propias_y_equity_comun() {
        crate::reparto::con_lista_prueba(&["BTCUSDT"], || {
            let sink = Arc::new(VistaOperativa::default());
            let streamer = UserDataStreamer::new(
                BinanceClient::new("fixture".into(), true),
                Arc::new(OrderRegistry::new()),
            )
            .with_sink(sink.clone());
            streamer.dispatch(
                br#"{"e":"ACCOUNT_UPDATE","T":100,"E":101,"a":{
                "B":[{"a":"USDT","wb":"1650"}],
                "P":[{"s":"ETHUSDT","ps":"SHORT","pa":"-1","up":"-11"},
                     {"s":"BTCUSDT","ps":"LONG","pa":"1","up":"3"}]
            }}"#,
            );
            let obs = streamer.puente().observacion().unwrap();
            assert_eq!((obs.saldo, obs.equity), (1650.0, 1642.0));
            // Un cierre ajeno tampoco debe publicar una lista vacía como cierre del bot.
            streamer.dispatch(
                br#"{"e":"ACCOUNT_UPDATE","T":102,"E":103,"a":{
                "P":[{"s":"ETHUSDT","ps":"SHORT","pa":"0","up":"0"}]
            }}"#,
            );
            assert_eq!(streamer.puente().observacion().unwrap().equity, 1653.0);
            let vistas = sink.posiciones.lock().unwrap();
            assert_eq!(vistas.len(), 1);
            assert_eq!(vistas[0], ["BTCUSDT"]);
        });
    }

    fn en_proceso_aparte(nombre: &str, modos: &[&str]) -> bool {
        if std::env::var_os("TG_PRUEBA_AISLADA").is_some() {
            return false;
        }
        for modo in modos {
            let prueba = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("--exact")
                .arg(format!("user_data_stream::tests::{nombre}"))
                .arg("--test-threads=1")
                .env("TG_PRUEBA_AISLADA", "1")
                .env("TG_OBJETIVO_PACIENTE", *modo)
                .output()
                .unwrap();
            assert!(
                prueba.status.success()
                    && String::from_utf8_lossy(&prueba.stdout).contains("1 passed")
            );
        }
        true
    }

    #[test]
    fn perdida_ajena_descuenta_una_vez_sin_tocar_ordenes() {
        if en_proceso_aparte("perdida_ajena_descuenta_una_vez_sin_tocar_ordenes", &["0"]) {
            return;
        }
        crate::reparto::con_lista_prueba(&["BTCUSDT"], || {
            quantum_arena::symbols::update_dynamic_universe(vec!["ETHUSDT".into()]);
            let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
            let registro = Arc::new(OrderRegistry::new());
            let flujo =
                UserDataStreamer::new(BinanceClient::new(String::new(), true), registro.clone())
                    .with_arena(arena.clone());
            let puerta = &arena.config.entry_publication_gate;
            {
                let mut libro = puerta.lock().unwrap();
                libro.fijar_parte_inicial(0.5).unwrap();
                libro.activar(&arena);
                libro.saldo_aceptado(&arena, 100.0, Some(100));
            }
            let evento = br#"{"e":"ORDER_TRADE_UPDATE","E":200,"o":{"s":"ETHUSDT","c":"ajena","S":"SELL","ps":"LONG","o":"MARKET","x":"TRADE","X":"FILLED","i":7,"t":11,"l":"1","z":"1","q":"1","L":"80","n":"0","N":"USDT","rp":"-20","T":200}}"#;
            for _ in 0..2 {
                flujo.dispatch(evento);
                assert_eq!(puerta.lock().unwrap().dimensionable(), Some(30.0));
                assert!(registro.get("ajena").is_none());
            }
            puerta
                .lock()
                .unwrap()
                .saldo_aceptado(&arena, 80.0, Some(201));
            assert_eq!(puerta.lock().unwrap().dimensionable(), Some(40.0));
            let liquidacion = std::str::from_utf8(evento)
                .unwrap()
                .replace("ajena", "autoclose-7")
                .replace("\"TRADE\"", "\"CALCULATED\"");
            flujo.dispatch(liquidacion.as_bytes());
            assert!(puerta.lock().unwrap().vetado());
        });
    }

    #[test]
    fn reparto_fill_ajeno_solo_deja_evidencia_de_cuenta() {
        let _fuente = FUENTE_FILLS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::reparto::con_lista_prueba(&["BTCUSDT"], || {
            let sink = Arc::new(VistaOperativa::default());
            let registro = Arc::new(OrderRegistry::new());
            let streamer =
                UserDataStreamer::new(BinanceClient::new("fixture".into(), true), registro.clone())
                    .with_sink(sink.clone());
            streamer.dispatch(
                br#"{"e":"ORDER_TRADE_UPDATE","E":1790000000001,"o":{
                "s":"ETHUSDT","c":"wdTP_71","S":"SELL","ps":"LONG","o":"TAKE_PROFIT_MARKET",
                "x":"TRADE","X":"FILLED","i":71,"t":73,"q":"1","l":"1","z":"1",
                "L":"3200","n":"0.25","N":"USDT","rp":"2","T":1790000000000
            }}"#,
            );
            assert!(registro.get("wdTP_71").is_none());
            assert!(!sink.cierre.load(Ordering::Relaxed));
            let filas = crate::fuente_fills::ventana(1_789_999_999_999, 1_790_000_000_001);
            assert!(filas
                .iter()
                .any(|f| f.simbolo == "ETHUSDT" && f.order_id == 71 && f.trade_id == 73));
        });
    }

    #[test]
    fn reparto_orden_ajena_no_cancela_identificador_local() {
        crate::reparto::con_lista_prueba(&["BTCUSDT"], || {
            let registro = Arc::new(OrderRegistry::new());
            let streamer =
                UserDataStreamer::new(BinanceClient::new("fixture".into(), true), registro.clone());
            streamer.dispatch(
                br#"{"e":"ORDER_TRADE_UPDATE","E":10,"o":{
                "s":"BTCUSDT","c":"misma","S":"BUY","o":"LIMIT","X":"NEW","i":10
            }}"#,
            );
            streamer.dispatch(
                br#"{"e":"ORDER_TRADE_UPDATE","E":11,"o":{
                "s":"ETHUSDT","c":"misma","S":"BUY","o":"LIMIT","X":"CANCELED","i":20
            }}"#,
            );
            let orden = registro.get("misma").unwrap();
            assert_eq!((orden.order_id, orden.status), (10, OrderStatus::New));
        });
    }

    /// DINERO-EXACTO r1 (Anexo F): un ORDER_TRADE_UPDATE con `x == TRADE`
    /// deja en la fuente por fill un registro con identidad (simbolo, orderId,
    /// tradeId) e importes EXACTOS (texto decimal del venue, sin f64), y el
    /// replay identico no duplica.
    #[test]
    fn order_trade_update_trade_registra_fill_exacto_en_la_fuente() {
        let _g = FUENTE_FILLS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);
        // Esquema real de BNBUSDT (2026-09-15) con `x` explicito y decimales largos.
        let ev = r#"{"e":"ORDER_TRADE_UPDATE","E":1789544472795,"o":{"s":"BNBUSDT","c":"cL_1","S":"BUY","ps":"LONG","o":"MARKET","f":"GTC","q":"4.37","p":"0","ap":"711.1","sp":"0","X":"FILLED","i":2643726644,"l":"4.37","z":"4.37","L":"711.1","n":"1.24300280","N":"USDT","T":1789544472795,"t":168334583,"x":"TRADE","m":false,"rp":"0.00000001"}}"#;
        crate::fuente_fills::limpiar_para_tests();
        streamer.dispatch(ev.as_bytes());
        let filas = crate::fuente_fills::ventana(1_789_544_472_000, 1_789_544_473_000);
        assert_eq!(filas.len(), 1, "el fill TRADE se registra");
        let f = &filas[0];
        assert_eq!(
            (f.simbolo.as_str(), f.order_id, f.trade_id),
            ("BNBUSDT", 2_643_726_644, 168_334_583),
            "identidad del fill"
        );
        assert_eq!(f.qty.as_ref().unwrap().valor.texto(), "4.37");
        assert_eq!(f.precio.as_ref().unwrap().valor.texto(), "711.1");
        assert_eq!(
            (
                f.comision.as_ref().unwrap().valor.texto().as_str(),
                f.comision.as_ref().unwrap().original.as_str()
            ),
            ("1.2430028", "1.24300280"),
            "el valor es exacto y la cadena original se conserva tal como llego"
        );
        assert_eq!(f.activo_comision, "USDT");
        assert_eq!(
            f.rp.as_ref().unwrap().valor.texto(),
            "0.00000001",
            "una unidad en la octava cifra, exacta"
        );
        assert_eq!(
            (f.lado.as_str(), f.pierna.as_str(), f.is_maker),
            ("BUY", "LONG", false)
        );
        // Replay identico: no agrega fila.
        streamer.dispatch(ev.as_bytes());
        assert_eq!(
            crate::fuente_fills::ventana(1_789_544_472_000, 1_789_544_473_000).len(),
            1
        );
        crate::fuente_fills::limpiar_para_tests();
    }

    /// DINERO-EXACTO r1: un evento sin ejecucion TRADE (`x` ausente o NEW) NO
    /// registra fill en la fuente.
    #[test]
    fn order_trade_update_sin_ejecucion_trade_no_registra_fuente() {
        let _g = FUENTE_FILLS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);
        let ev = r#"{"e":"ORDER_TRADE_UPDATE","E":1700000000000,"o":{"s":"BTCUSDT","c":"ORD_101","S":"BUY","ps":"LONG","o":"LIMIT","f":"GTC","q":"1.0","p":"50000","ap":"50000","sp":"0","X":"FILLED","i":10101,"l":"1.0","z":"1.0","L":"50000","n":"0.0001","N":"USDT","T":1700000000000,"t":1,"m":false,"x":"NEW"}}"#;
        crate::fuente_fills::limpiar_para_tests();
        streamer.dispatch(ev.as_bytes());
        assert_eq!(
            crate::fuente_fills::total(),
            0,
            "sin x=TRADE no hay fila de fill"
        );
        crate::fuente_fills::limpiar_para_tests();
    }

    /// Evento ORDER_TRADE_UPDATE de prueba con `x == TRADE`, marca y simbolo propios
    /// de estas pruebas, y `L` / `rp` a la carta.
    fn evento_trade(precio: &str, rp: &str) -> String {
        format!(
            r#"{{"e":"ORDER_TRADE_UPDATE","E":1700000777000,"o":{{"s":"M1USDT","c":"ORD_M1","S":"BUY","ps":"LONG","o":"LIMIT","f":"GTC","q":"1.0","p":"1000","ap":"0","sp":"0","X":"FILLED","i":10101,"l":"1.0","z":"1.0","L":"{precio}","n":"0.0001","N":"USDT","T":1700000777000,"t":1,"m":false,"x":"TRADE","rp":"{rp}"}}}}"#
        )
    }

    /// M1 (r1b): `L` presente e ilegible descarta el evento ENTERO, como antes de r1
    /// (`string_or_f64` fallaba el parseo): la fuente exacta no ve el fill, el libro
    /// nunca recibe un precio 0.0 inventado y el descarte se cuenta. Control: el
    /// mismo evento con `L` legible si deja fill, con su precio exacto.
    #[test]
    fn order_trade_update_con_precio_ilegible_se_descarta() {
        let _g = FUENTE_FILLS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);
        crate::fuente_fills::limpiar_para_tests();
        let antes = eventos_con_importe_ilegible();
        streamer.dispatch(evento_trade("abc", "0").as_bytes());
        assert!(
            eventos_con_importe_ilegible() > antes,
            "el evento descartado se cuenta"
        );
        assert!(
            crate::fuente_fills::ventana(1_700_000_777_000, 1_700_000_777_001).is_empty(),
            "un evento descartado no deja fill exacto"
        );
        // Control: mismo evento con `L` legible.
        streamer.dispatch(evento_trade("1000", "0").as_bytes());
        let filas = crate::fuente_fills::ventana(1_700_000_777_000, 1_700_000_777_001);
        assert_eq!(filas.len(), 1, "el control si se registra");
        assert_eq!(filas[0].precio.as_ref().unwrap().valor.texto(), "1000");
        crate::fuente_fills::limpiar_para_tests();
    }

    /// M1 (r1b): `rp` presente e ilegible tambien descarta el evento (mismo criterio).
    /// Control: `rp` AUSENTE no es un importe ilegible; el fill entra con `rp` N/D
    /// (`Ausente`), nunca con un 0.0.
    #[test]
    fn order_trade_update_con_rp_ilegible_se_descarta() {
        let _g = FUENTE_FILLS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);
        crate::fuente_fills::limpiar_para_tests();
        let antes = eventos_con_importe_ilegible();
        streamer.dispatch(evento_trade("1000", "abc").as_bytes());
        assert!(
            eventos_con_importe_ilegible() > antes,
            "el evento descartado se cuenta"
        );
        assert!(
            crate::fuente_fills::ventana(1_700_000_777_000, 1_700_000_777_001).is_empty(),
            "un evento descartado no deja fill exacto"
        );
        // Control: mismo evento sin la clave `rp` (va al final del objeto `o`).
        let sin_rp = evento_trade("1000", "0").replace(r#","rp":"0""#, "");
        streamer.dispatch(sin_rp.as_bytes());
        let filas = crate::fuente_fills::ventana(1_700_000_777_000, 1_700_000_777_001);
        assert_eq!(filas.len(), 1, "`rp` ausente no descarta");
        assert_eq!(
            filas[0].rp,
            Err(crate::importe_venue::CausaImporteNd::Ausente)
        );
        crate::fuente_fills::limpiar_para_tests();
    }

    #[test]
    fn test_listen_key_expired_triggers_flag() {
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);
        assert!(!streamer.expired_flag.load(Ordering::Relaxed));
        let expired_event = r#"{"e":"listenKeyExpired","E":1700000000000}"#;
        streamer.dispatch(expired_event.as_bytes());
        assert!(streamer.expired_flag.load(Ordering::Relaxed));
    }

    /// MOD1/4-009: tras una reconexión hay un gap de ACCOUNT_UPDATE — el
    /// cache de posiciones debe vaciarse (no reportar posiciones cerradas
    /// durante el gap) y debe marcarse protection_dirty para que el
    /// watchdog audite en ≤5s en vez de 60s.
    #[test]
    fn test_reconcile_after_reconnect_clears_cache_and_marks_dirty() {
        quantum_arena::protection_health::clear_dirty();
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);
        streamer.dispatch(
            br#"{"e":"ACCOUNT_UPDATE","a":{"B":[{"a":"USDT","wb":"100"}],"P":[{"s":"BTCUSDT","pa":"1","up":"1.5","ps":"BOTH"},{"s":"ETHUSDT","pa":"1","up":"-0.4","ps":"BOTH"}]}}"#,
        );
        assert_eq!(streamer.puente().posiciones_en_cache(), 2);

        let _ = streamer.reconcile_after_reconnect();

        // V3 (P1.3): la evidencia se conserva (marcada incompleta), no se borra.
        assert_eq!(
            streamer.puente().posiciones_en_cache(),
            2,
            "la evidencia anterior se conserva como incompleta"
        );
        assert!(streamer.puente().necesita_resincronizar());
        assert!(
            quantum_arena::protection_health::is_dirty(),
            "protection_dirty debe marcarse para forzar la auditoría en ≤5s"
        );

        quantum_arena::protection_health::clear_dirty();
    }

    #[test]
    fn cuenta_plana_antes_del_aviso_de_la_meta() {
        if en_proceso_aparte("cuenta_plana_antes_del_aviso_de_la_meta", &["0", "1"]) {
            return;
        }
        let modo = std::env::var("TG_OBJETIVO_PACIENTE").unwrap();
        let p = &crate::purga_pendiente::PURGAS_PENDIENTES;
        let flujo = UserDataStreamer::new(
            BinanceClient::new(String::new(), true),
            Arc::new(OrderRegistry::new()),
        );
        flujo.dispatch(br#"{"e":"ACCOUNT_UPDATE","a":{"P":[{"s":"X","ps":"BOTH","pa":"0"},{"s":"Z","ps":"","pa":"0"},{"s":"Y","ps":"BOTH","pa":"1"}]}}"#);
        p.fin_revision(p.inicio_revision());
        assert!(!p.bloquea_entrada("Y"));
        assert_eq!(p.si_nada_pendiente("X", || ()), (modo == "0").then_some(()));
        assert_eq!(p.resolver("X", true), modo == "1");
        assert_eq!(p.resolver("Z", true), modo == "1");
        assert!(!p.bloquea_entrada("X"));
        let ejecutor = Arc::new(crate::executor::OrderExecutor::new(
            String::new(),
            String::new(),
            true,
        ));
        ejecutor.is_hedge_mode.store(true, Ordering::SeqCst);
        let flujo = flujo.con_ejecutor(ejecutor);
        flujo.dispatch(br#"{"e":"ACCOUNT_UPDATE","a":{"P":[{"s":"X","ps":"BOTH","pa":"0"},{"s":"X","ps":"LONG","pa":"20"},{"s":"Z","ps":"","pa":"0"},{"s":"Y","ps":"SHORT","pa":"0"}]}}"#);
        p.fin_revision(p.inicio_revision());
        assert!(!p.bloquea_entrada("X") && !p.bloquea_entrada("Z"));
        assert_eq!(p.resolver("Y", false), modo == "1");
    }

    /// B1.1: un ALGO_UPDATE terminal debe marcar protection_dirty (posición
    /// posiblemente desnuda) y uno de disparo NO debe marcarlo. Esquema REAL
    /// verificado en vivo: payload envuelto en "o" con nombres cortos.
    #[test]
    fn test_algo_update_terminal_marks_protection_dirty() {
        // La bandera es de todo el proceso y otras pruebas la levantan: ésta corre en uno suyo.
        if std::env::var_os("TG_PRUEBA_SOLA").is_none() {
            let sola = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "user_data_stream::tests::test_algo_update_terminal_marks_protection_dirty",
                ])
                .env("TG_PRUEBA_SOLA", "1")
                .output()
                .unwrap();
            let dice = String::from_utf8_lossy(&sola.stdout);
            assert!(sola.status.success() && dice.contains("1 passed"), "{dice}");
            return;
        }
        quantum_arena::protection_health::clear_dirty();
        let prev_events = quantum_arena::protection_health::terminal_events_seen();
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);

        // Disparo en curso: no marca (la salida ya está corriendo).
        let triggering = r#"{"e":"ALGO_UPDATE","E":1700000000000,"o":{"caid":"wdTP_1","o":"TAKE_PROFIT_MARKET","s":"BTCUSDT","X":"TRIGGERING"}}"#;
        streamer.dispatch(triggering.as_bytes());
        assert!(!quantum_arena::protection_health::is_dirty());

        // Cancelación de pierna: marca — la posición puede haber quedado desnuda.
        let canceled = r#"{"e":"ALGO_UPDATE","E":1700000000001,"o":{"caid":"wdTP_1","o":"TAKE_PROFIT_MARKET","s":"BTCUSDT","X":"CANCELED"}}"#;
        streamer.dispatch(canceled.as_bytes());
        assert!(quantum_arena::protection_health::is_dirty());
        assert_eq!(
            quantum_arena::protection_health::terminal_events_seen() - prev_events,
            1,
            "debe registrar exactamente 1 nuevo evento terminal visto"
        );

        quantum_arena::protection_health::clear_dirty();
    }

    /// LG-28: un ALGO_UPDATE no reconocido de más de 240 bytes con un carácter
    /// de varios bytes cruzando el byte 240 se registra sin entrar en pánico
    /// (antes `&text[..240]`; con panic = "abort", el proceso moría).
    #[test]
    fn lg28_algo_update_no_reconocido_corta_en_frontera_de_caracter() {
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);
        let prefijo = r#"{"e":"ALGO_UPDATE","E":1700000000000,"o":{"zz":""#;
        let relleno = "a".repeat(239 - prefijo.len());
        let texto = format!("{prefijo}{relleno}\u{5e01}\u{5e01}\u{5e01}\"}}}}");
        assert!(
            texto.len() > 240 && !texto.is_char_boundary(240),
            "el corte cae dentro de un carácter"
        );
        assert!(
            serde_json::from_str::<serde_json::Value>(&texto).is_ok(),
            "JSON válido"
        );
        streamer.dispatch(texto.as_bytes());
    }

    #[test]
    fn cuentas_clave_ws_independiente_del_cliente_y_precio_del_propio_par() {
        use crate::trade_accounting::{drain_bracket_closes, TEST_QUEUE_LOCK};
        let _guard = TEST_QUEUE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let flujo = UserDataStreamer::new(
            BinanceClient::new(String::new(), true),
            Arc::new(OrderRegistry::new()),
        );
        let _ = drain_bracket_closes();
        for (cliente, orden) in [("a_TP", 8), ("a_TP", 9), ("copia_TP", 8)] {
            let ev = serde_json::json!({"e":"ORDER_TRADE_UPDATE","E":101,
                "o":{"s":"BNBUSDT","c":cliente,"S":"BUY","ps":"SHORT","o":"MARKET",
                "X":"PARTIALLY_FILLED","i":orden,"q":"2","l":"1","z":"1","L":"300",
                "n":"0.01","N":"BNB","T":100,"t":7}});
            flujo.dispatch(ev.to_string().as_bytes());
        }
        let filas = drain_bracket_closes();
        assert_eq!(filas.iter().map(|c| c.id_orden).collect::<Vec<_>>(), [8, 9]);
        assert_eq!(filas[0].comision_salida_usdt(), Some(3.0));
        assert_eq!(filas[0].cambio.as_ref().unwrap().activo_ms, 100);
    }

    #[tokio::test]
    async fn cuentas_el_recibo_local_espera_el_fill_y_admite_sus_parciales() {
        use crate::trade_accounting::{EntradaCierre, TEST_QUEUE_LOCK};
        let registro = Arc::new(OrderRegistry::new());
        let entrada = EntradaCierre {
            precio: 100.0,
            cantidad: 2.0,
            comision_usdt: Some(0.4),
            reserva: Some((1, 7)),
        };
        crate::order_registry::CIERRE_LOCAL
            .scope(Some(entrada), async {
                registro.register_intent("local", "PARUSDT", "BUY", "SHORT", "MARKET", 2.0, 100);
            })
            .await;
        let _guard = TEST_QUEUE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let flujo = UserDataStreamer::new(BinanceClient::new(String::new(), true), registro);
        for (id, ms, acumulado) in [(11, 110, 1), (12, 111, 2), (11, 5_111, 1)] {
            let evento = serde_json::json!({"e":"ORDER_TRADE_UPDATE","E":ms,
                "o":{"s":"PARUSDT","c":"local","S":"BUY","ps":"SHORT","o":"MARKET",
                "X":"PARTIALLY_FILLED","i":9,"q":"2","l":"1","z":acumulado,"L":"99",
                "n":"0.1","N":"USDT","T":ms,"t":id}});
            flujo.dispatch(evento.to_string().as_bytes());
        }
        let cierres: Vec<_> = crate::trade_accounting::drain_bracket_closes()
            .into_iter()
            .filter(|c| c.symbol == "PARUSDT")
            .collect();
        assert_eq!(cierres.len(), 2);
        for c in cierres {
            assert_eq!(
                (c.id_orden, c.reserva, c.trigger),
                (9, Some((1, 7)), "CORE")
            );
            assert!((c.checked_numeric_net_pnl().unwrap() - 0.7).abs() < 1e-12);
        }
    }
    /// B3.7 repro demo_v26 (orden testnet 2643726644): el fill que cerró el
    /// SHORT BNBUSDT era un MARKET reduce-only con UUID simple. Sin una
    /// intención vinculada, por el UUID solo no se atribuye al núcleo.
    #[test]
    fn test_b37_repro_reduce_only_uuid_no_es_bracket() {
        let _guard = crate::trade_accounting::TEST_QUEUE_LOCK.lock();
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);
        let ev = r#"{"e":"ORDER_TRADE_UPDATE","E":1789544472795,"o":{"s":"BNBUSDT","c":"01a0a929a0af73c28a7822088668d314","S":"BUY","ps":"SHORT","o":"MARKET","f":"GTC","q":"4.37","p":"0","ap":"711.1","sp":"0","X":"FILLED","i":2643726644,"l":"4.37","z":"4.37","L":"711.1","n":"1.24300280","N":"USDT","T":1789544472795,"t":168334583,"m":false}}"#;
        streamer.dispatch(ev.as_bytes());
        let drained = crate::trade_accounting::drain_bracket_closes();
        assert!(
            drained.iter().all(|bc| bc.symbol != "BNBUSDT"),
            "un UUID sin recibo no demuestra una salida del núcleo"
        );
    }

    /// B3.7 respaldo: si el servicio Algo convierte la pierna disparada en
    /// MARKET, el clientOrderId firmado (wdTP_) mantiene la contabilidad.
    #[test]
    fn test_b37_fill_market_con_id_firmado_si_es_bracket() {
        let _guard = crate::trade_accounting::TEST_QUEUE_LOCK.lock();
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry);
        let ev = r#"{"e":"ORDER_TRADE_UPDATE","E":1789544472795,"o":{"s":"REPRO7USDT","c":"wdTP_1789544472_0","S":"BUY","ps":"SHORT","o":"MARKET","f":"GTC","q":"4.37","p":"0","ap":"711.1","sp":"711.0","X":"FILLED","i":99,"l":"4.37","z":"4.37","L":"711.1","n":"1.24","N":"USDT","T":1789544472795,"t":1,"m":false}}"#;
        streamer.dispatch(ev.as_bytes());
        let drained = crate::trade_accounting::drain_bracket_closes();
        let hit = drained
            .iter()
            .find(|bc| bc.symbol == "REPRO7USDT")
            .expect("la pierna convertida a MARKET debe encolar BracketClose vía clientOrderId");
        assert_eq!(hit.trigger, "TP");
        assert!(!hit.was_long, "BUY cierra SHORT");
    }

    /// F412/F413/F271 (Sol, censo C-F7b §3): el cierre confirmado por el
    /// exchange se notifica al sink del host — fuente independiente del
    /// Auditor Interno (canal host → core).
    #[test]
    fn test_bracket_close_routes_to_sink() {
        let _guard = crate::trade_accounting::TEST_QUEUE_LOCK.lock();
        use std::sync::Mutex;
        struct Captura(Mutex<Vec<crate::trade_accounting::BracketClose>>);
        impl AccountSink for Captura {
            fn on_capital(&self, _u: f64) {}
            fn on_positions(&self, _p: &[RemotePosition]) {}
            fn on_bracket_close(&self, c: &crate::trade_accounting::BracketClose) {
                self.0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(c.clone());
            }
        }
        let sink = Arc::new(Captura(Mutex::new(Vec::new())));
        let registry = Arc::new(OrderRegistry::new());
        let streamer = UserDataStreamer::new(BinanceClient::new("key".into(), true), registry)
            .with_sink(sink.clone());
        let ev = r#"{"e":"ORDER_TRADE_UPDATE","E":1789544472795,"o":{"s":"BTCUSDT","c":"wdTP_1789544472_0","S":"SELL","ps":"LONG","o":"TAKE_PROFIT_MARKET","f":"GTC","q":"0.5","p":"0","ap":"61000","sp":"60000","X":"FILLED","i":99,"l":"0.5","z":"0.5","L":"61000","n":"0.02","N":"USDT","T":1789544472795,"t":42,"m":false}}"#;
        streamer.dispatch(ev.as_bytes());
        let capturados = sink.0.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            capturados.len(),
            1,
            "el cierre por bracket debe notificarse al sink una vez"
        );
        let c = &capturados[0];
        assert_eq!(c.symbol, "BTCUSDT");
        assert!(c.was_long, "SELL cierra LONG");
        assert!(
            (c.exit_price - 61000.0).abs() < 1e-9,
            "precio de salida del fill"
        );
        assert_eq!(c.comision_salida_usdt(), Some(0.02));
        assert_eq!((c.id_orden, c.id_operacion), (99, 42));
        assert_eq!(c.trigger, "TP");
    }

    #[test]
    fn qra_private_fill_preserves_zero_and_rebate_in_registry_and_sink() {
        let _guard = crate::trade_accounting::TEST_QUEUE_LOCK.lock();
        struct Capture(std::sync::Mutex<Vec<crate::trade_accounting::BracketClose>>);
        impl AccountSink for Capture {
            fn on_capital(&self, _: f64) {}
            fn on_positions(&self, _: &[RemotePosition]) {}
            fn on_bracket_close(&self, close: &crate::trade_accounting::BracketClose) {
                self.0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(close.clone());
            }
        }
        for commission in [0.0, -0.02, 0.02] {
            let sink = Arc::new(Capture(std::sync::Mutex::new(Vec::new())));
            let registry = Arc::new(OrderRegistry::new());
            let streamer = UserDataStreamer::new(
                BinanceClient::new("offline-contract".into(), true),
                registry.clone(),
            )
            .with_sink(sink.clone());
            let event = serde_json::json!({
                "e":"ORDER_TRADE_UPDATE", "E":1789544472795_u64,
                "o":{"s":"QRAREBATEUSDT","c":"qra_signed_TP","S":"SELL","ps":"LONG",
                    "o":"TAKE_PROFIT_MARKET","f":"GTC","q":"0.5","p":"0","ap":"100",
                    "sp":"100","X":"FILLED","i":99,"l":"0.5","z":"0.5","L":"100",
                    "n":commission.to_string(),"N":"USDT","T":1789544472795_u64,"t":42,"m":true}
            });
            streamer.dispatch(event.to_string().as_bytes());
            let order = registry
                .get("qra_signed_TP")
                .expect("private event enters registry");
            assert_eq!(order.total_commission, commission);
            let closes = sink.0.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(closes.len(), 1);
            assert_eq!(closes[0].comision_salida_usdt(), Some(commission));
        }
    }
}

#[cfg(test)]
mod regresiones_cierre_fallback_uds_f7 {
    use super::{abrir_y_dividir, BinanceClient, OrderRegistry, UserDataStreamer};
    use crate::puente_cuenta::{PuenteCuenta, Rechazo};
    use std::sync::Arc;

    fn streamer_local(puente: &Arc<PuenteCuenta>) -> UserDataStreamer {
        UserDataStreamer::new(
            BinanceClient::new("fixture".into(), true),
            Arc::new(OrderRegistry::new()),
        )
        .with_puente(Arc::clone(puente))
    }

    #[tokio::test]
    async fn palanca_se_olvida_al_perder_el_lector_y_no_se_hereda_al_reconectar() {
        use crate::executor::{tests_n20, ExecutionProvider, OrderExecutor};
        let ok = tests_n20::respuesta("200 OK", "", r#"{"symbol":"BTCUSDT","leverage":5}"#);
        let (url, cuenta, tarea) = tests_n20::respuestas(vec![ok; 5]).await.unwrap();
        let base = url.strip_suffix("/fapi/v1/exchangeInfo").unwrap();
        let ex = OrderExecutor::new(String::new(), String::new(), false).con_base_de_prueba(base);
        let canal = UserDataStreamer::new(ex.client().clone(), ex.registry());
        let lector = abrir_y_dividir(
            (),
            || canal.primer_socket_abierto_con_testigo(),
            |()| ((), ()),
        )
        .1;
        for esperadas in [1, 3, 4] {
            for _ in 0..2 {
                ex.set_leverage("BTCUSDT", 5).await.unwrap();
            }
            assert_eq!(cuenta.load(std::sync::atomic::Ordering::SeqCst), esperadas);
            match esperadas {
                1 => canal.perdida_legacy_de_reader(&lector).unwrap(),
                3 => assert!(canal.reconcile_after_reconnect().is_some()),
                _ => {}
            }
        }
        tarea.abort();
    }

    /// El caso que motiva F7: el lector A termina tarde, con B ya abierto.
    #[test]
    fn perdida_tardia_de_un_reader_con_testigo_no_cierra_el_socket_nuevo() {
        let puente = Arc::new(PuenteCuenta::con_sesion(7));
        let streamer = streamer_local(&puente);
        let conectar = || {
            let alta = || streamer.primer_socket_abierto_con_testigo();
            abrir_y_dividir((), alta, |()| ((), ())).1
        };
        let reader_a = conectar();
        let socket_a = puente.socket();
        let reader_b = conectar();
        let socket_b = puente.socket();
        assert!(reader_a.origen.is_some() && reader_b.origen.is_some());
        assert_eq!(socket_b, socket_a + 1);

        assert_eq!(
            streamer.perdida_legacy_de_reader(&reader_a),
            Err(Rechazo::OtroSocket {
                socket: socket_a,
                vigente: socket_b
            })
        );
        assert_eq!(puente.socket(), socket_b, "B sigue siendo el vigente");

        streamer
            .perdida_legacy_de_reader(&reader_b)
            .expect("la pérdida de B sí se aplica");
        assert_eq!(puente.socket(), socket_b + 1);
        assert!(puente.veta_entradas(), "sin socket no hay entradas");
    }

    #[test]
    fn reader_sin_testigo_de_era_vigente_aplica_la_perdida_legacy() {
        let puente = Arc::new(PuenteCuenta::con_sesion(7));
        let streamer = streamer_local(&puente);
        puente
            .abrir_socket_con_testigo(puente.era())
            .expect("socket abierto para la pérdida legacy");
        let socket = puente.socket();
        let (_, reader) = abrir_y_dividir((), || None, |()| ((), ()));
        assert!(reader.origen.is_none());

        streamer
            .perdida_legacy_de_reader(&reader)
            .expect("la pérdida legacy pertenece a la era vigente");
        assert_eq!(puente.socket(), socket + 1);
    }

    #[test]
    fn reader_sin_testigo_de_era_saliente_no_cierra_el_socket_nuevo() {
        let puente = Arc::new(PuenteCuenta::con_sesion(7));
        let saliente = streamer_local(&puente);
        let era_saliente = puente.era();
        let (_, era_nueva) = puente.relevar_sesion(|| ((), Some(8)));
        let era_nueva = era_nueva.expect("relevo a una nueva era");
        assert_ne!(era_nueva, era_saliente);
        puente
            .abrir_socket_con_testigo(era_nueva)
            .expect("socket nuevo de la era vigente");
        let socket_nuevo = puente.socket();

        let (_, reader) = abrir_y_dividir(
            (),
            || {
                assert!(matches!(
                    puente.abrir_socket_con_testigo(era_saliente),
                    Err(Rechazo::OtraEra)
                ));
                None
            },
            |()| ((), ()),
        );
        assert!(reader.origen.is_none());
        assert!(matches!(
            saliente.perdida_legacy_de_reader(&reader),
            Err(Rechazo::OtraEra)
        ));
        assert_eq!(puente.socket(), socket_nuevo);
    }
}

#[cfg(test)]
mod pruebas_hermanas {
    use super::*;
    use crate::order_types::OpenAlgoOrder;
    use crate::purga_pendiente::PurgasPendientes;
    use crate::reconciliation::PositionRiskEntry;
    use crate::vigilante::es_huerfana;

    fn fill(ps: &str, lado: &str, id: &str) -> TradeUpdate {
        TradeUpdate {
            symbol: "X".into(),
            side: lado.into(),
            position_side: ps.into(),
            client_order_id: id.into(),
            order_type: "MARKET".into(),
            execution_type: "TRADE".into(),
            status: OrderStatus::Filled,
            orig_qty: 1.0,
            last_filled_qty: 1.0,
            cumulative_filled_qty: 1.0,
            last_filled_price: 10.0,
            avg_price: 10.0,
            commission: 0.0,
            commission_asset: "USDT".into(),
            order_id: 81,
            trade_id: 22,
            trade_time_ms: 3,
        }
    }

    #[test]
    fn la_meta_no_toma_una_compra_posterior_a_su_creacion() {
        let inicio = 1_700_000_000_000;
        for id in [
            "wdTP_GTX_1700000000000123_IOC",
            "wdTP_1700000000000123_0",
            "wdSL_1700000000000123_0",
        ] {
            let mut u = fill("LONG", "SELL", id);
            u.trade_time_ms = inicio + 2000;
            assert_eq!(limite_entrada(id, u.trade_time_ms), inicio, "{id}");
            u.trade_time_ms = inicio.saturating_sub(1);
            assert_eq!(limite_entrada(id, u.trade_time_ms), u.trade_time_ms);
        }
        assert_eq!(limite_entrada("wdTP_GTX_1234", 3), 3);
        let id = "wdTP_GTX_1700000000000123";
        let p = quantum_arena::PositionManager::default();
        for (i, ms) in [350, 2_000].into_iter().enumerate() {
            p.get_slot(i)
                .open(true, 100.0 + i as f64, 1.0, 10.0, inicio + ms, 105.0, 98.0);
        }
        let hasta = limite_entrada(id, inicio + 9_000);
        let e = crate::trade_accounting::entrada_de_cierre(Some(&p), "X", true, hasta, id).unwrap();
        assert_eq!(e.precio, 100.0);
        assert_eq!(limite_entrada(id, inicio + 100), inicio + 100);
    }

    fn pendiente(u: &TradeUpdate, reduce: bool, largo: Option<bool>) {
        let p = PurgasPendientes::new();
        assert!(revisar_hermana(u, true, reduce, &p));
        assert!(p.revisando("X", largo));
        assert!(p.bloquea_entrada("X"));
        assert!(!p.bloquea_entrada("Y"));
        assert!(p.pendientes().is_empty(), "no autoriza borrar todo el lado");
    }

    fn protege(ps: &str, id: &str, amt: f64) {
        let stop = OpenAlgoOrder {
            symbol: "X".into(),
            algo_id: 25,
            position_side: ps.into(),
            client_algo_id: id.into(),
            order_type: "STOP_MARKET".into(),
            ..Default::default()
        };
        let posicion = PositionRiskEntry {
            symbol: "X".into(),
            position_amt: amt,
            position_side: ps.into(),
            ..Default::default()
        };
        assert!(!es_huerfana(&stop, &[posicion]));
        assert!(es_huerfana(&stop, &[]));
    }

    #[test]
    fn largo_cerrado_o_con_saldo() {
        pendiente(&fill("LONG", "SELL", "a_TP"), false, Some(true));
        protege("LONG", "a_SL", 0.5);
    }

    #[test]
    fn corto_cerrado_no_quita_el_sl_del_largo() {
        pendiente(&fill("SHORT", "BUY", "a_TPR"), false, Some(false));
        // Antes strip_suffix("_TPR") fabricaba a_SL y a_SLR.
        protege("LONG", "a_SL", 1.0);
    }

    #[test]
    fn prefijo_comun_no_cruza_los_dos_lados() {
        let p = PurgasPendientes::new();
        for (ps, lado, id) in [("LONG", "SELL", "a_TPR"), ("SHORT", "BUY", "a_SLR")] {
            assert!(revisar_hermana(&fill(ps, lado, id), true, false, &p));
        }
        assert!(p.revisando("X", Some(true)) && p.revisando("X", Some(false)));
        assert!(p.pendientes().is_empty());
        protege("SHORT", "a_SL", -1.0);
        protege("LONG", "a_SLR", 1.0);
    }

    #[test]
    fn manual_con_nombre_del_bot_no_autoriza_baja() {
        let mut u = fill("LONG", "SELL", "wdTP_15");
        u.order_type = "LIMIT".into();
        pendiente(&u, false, Some(true));
        protege("SHORT", "wdSL_15", -1.0);
    }

    #[test]
    fn both_solo_atribuye_direccion_con_reduccion() {
        let u = fill("BOTH", "BUY", "wdSL_16");
        pendiente(&u, true, Some(false));
        pendiente(&u, false, None);
        pendiente(&fill("BOTH", "SELL", "a_SL"), true, Some(true));
        protege("BOTH", "wdSL_17", 1.0);
        protege("BOTH", "wdSL_18", -1.0);
    }

    #[test]
    fn parcial_no_retira_proteccion() {
        let p = PurgasPendientes::new();
        let mut u = fill("LONG", "SELL", "a_TP");
        u.status = OrderStatus::PartiallyFilled;
        assert!(!revisar_hermana(&u, true, false, &p));
        assert!(!p.bloquea_entrada("X"));
        protege("LONG", "a_SL", 0.5);
    }

    #[test]
    fn repetido_no_reabre_la_revision() {
        let p = PurgasPendientes::new();
        let reg = OrderRegistry::new();
        let u = fill("SHORT", "BUY", "a_TP");
        let nuevo = |t| reg.apply_trade_update_for_accounting(&u, t).0;
        assert!(revisar_hermana(&u, nuevo(10), false, &p));
        p.fin_revision(p.inicio_revision());
        assert!(!revisar_hermana(&u, nuevo(11), false, &p));
        assert!(!p.bloquea_entrada("X"));
    }

    #[test]
    fn hermana_ausente_basta_una_revision_completa() {
        let p = PurgasPendientes::new();
        assert!(revisar_hermana(
            &fill("LONG", "SELL", "wdTP_GTX_9"),
            true,
            false,
            &p
        ));
        assert!(p.bloquea_entrada("X"));
        let turno = p.inicio_revision();
        assert!(p.pendientes().is_empty());
        p.fin_revision(turno);
        assert!(!p.bloquea_entrada("X"));
    }

    #[test]
    fn sin_lado_no_inventa_y_sin_simbolo_solo_avisa() {
        let mut u = fill("", "BUY", "a_TP");
        pendiente(&u, false, None);
        u.symbol.clear();
        let p = PurgasPendientes::new();
        assert!(revisar_hermana(&u, true, false, &p));
        assert_eq!(p.inicio_revision(), 0);
    }

    #[test]
    fn entrada_hedge_no_es_cierre_aunque_imite_el_nombre() {
        let p = PurgasPendientes::new();
        assert!(!revisar_hermana(
            &fill("LONG", "BUY", "a_SL"),
            true,
            false,
            &p
        ));
        assert_eq!(p.inicio_revision(), 0);
    }

    #[test]
    fn falta_el_id_pero_se_conoce_la_pierna() {
        let p = PurgasPendientes::new();
        cierre_ilegible(r#"{"o":{"X":"FILLED","s":"X","ps":"SHORT","S":"BUY"}}"#, &p);
        assert!(p.revisando("X", Some(false)));
        assert!(p.pendientes().is_empty());
    }
}
