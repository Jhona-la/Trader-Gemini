//! Feed Spot-Futuro en Tiempo Real para Binance Spot (Defecto C-02, Ola Ω57).
//!
//! Alimenta en tiempo de ejecución:
//! 1. `GlobalArena::update_spot_data` (spot_bid, spot_ask, spot_bid_qty, spot_ask_qty por moneda)
//! 2. `OmniscientRegistry` con claves `{SYM}_spot_bid`, `{SYM}_spot_ask`, `{SYM}_spot_mid`
//! 3. `OmniState::binance_spot` y `OmniState::spot_futures_arb_spread`
//!
//! Permite que el motor `statarb_ou_engines[coin_id]` en `god-engine-core` observe pares
//! spot-futuro en tiempo físico real y contraste la reversión de la base (CL-97: prueba
//! por nodo, madura tras 8·τ_k de pares; C-F5b: la prueba a la escala de decisión, tras
//! 33·τ_k), y que publique `statarb_ou_zscore`, `statarb_half_life_ms` y `statarb_beta`.

use futures_util::StreamExt;
use quantum_arena::GlobalArena;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::interval;
use tokio_tungstenite::connect_async;

/// Intervalo canónico de sondeo REST como red de seguridad (1000 ms).
pub const SPOT_REST_POLL_INTERVAL_MS: u64 = 1_000;

/// URL base de la API REST de Binance Spot (pública, sin autenticación).
pub const BINANCE_SPOT_REST_BASE: &str = "https://api.binance.com";

/// URL base del WebSocket de Binance Spot (pública, sin autenticación).
pub const BINANCE_SPOT_WS_BASE: &str = "wss://stream.binance.com:9443";

/// Parsea el payload JSON de `/api/v3/ticker/bookTicker` (array o objeto único).
pub fn parse_rest_book_tickers(json_str: &str) -> Vec<(String, f64, f64, f64, f64)> {
    let mut results = Vec::new();
    let Ok(val) = serde_json::from_str::<Value>(json_str) else {
        return results;
    };

    if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(entry) = extract_ticker_entry(item) {
                results.push(entry);
            }
        }
    } else if let Some(entry) = extract_ticker_entry(&val) {
        results.push(entry);
    }

    results
}

fn extract_ticker_entry(item: &Value) -> Option<(String, f64, f64, f64, f64)> {
    use crate::cero_dato::cantidad;
    let sym = item.get("symbol")?.as_str()?.to_ascii_uppercase();
    let b_str = item.get("bidPrice")?.as_str()?;
    let a_str = item.get("askPrice")?.as_str()?;
    let bq_str = item.get("bidQty")?.as_str()?;
    let aq_str = item.get("askQty")?.as_str()?;

    let bid = cantidad(b_str)?;
    let ask = cantidad(a_str)?;
    // F1-091 — una cantidad ilegible es DESCONOCIDA, no cero. Antes
    // `.unwrap_or(0.0)` conservaba el tick con un lado del libro en 0: el
    // spread, la profundidad y cualquier medida de liquidez posterior leían
    // «libro vacío» cuando la verdad era «no pude leer el tamaño». Un tick que
    // no se puede leer completo se descarta entero.
    let bid_qty = cantidad(bq_str)?;
    let ask_qty = cantidad(aq_str)?;

    Some((sym, bid, ask, bid_qty, ask_qty))
}

/// Parsea el payload de WebSocket de Binance Spot `@bookTicker`.
/// Admite tanto stream directo como combined stream (`{"stream":"...","data":{...}}`).
pub fn parse_ws_book_ticker(json_str: &str) -> Option<(String, f64, f64, f64, f64)> {
    use crate::cero_dato::cantidad;
    let val: Value = serde_json::from_str(json_str).ok()?;
    let data = if let Some(d) = val.get("data") {
        d
    } else {
        &val
    };

    let sym = data.get("s")?.as_str()?.to_ascii_uppercase();
    let b_str = data.get("b")?.as_str()?;
    let a_str = data.get("a")?.as_str()?;
    let bq_str = data.get("B")?.as_str()?;
    let aq_str = data.get("A")?.as_str()?;

    let bid = cantidad(b_str)?;
    let ask = cantidad(a_str)?;
    // F1-091 — igual que en el ticker REST: un tamaño ilegible descarta el
    // frame completo en lugar de fabricar un lado del libro en cero.
    let bid_qty = cantidad(bq_str)?;
    let ask_qty = cantidad(aq_str)?;

    Some((sym, bid, ask, bid_qty, ask_qty))
}

/// Aplica una actualización de precio spot al Arena, Registry y OmniState.
pub fn apply_spot_tick(
    arena: &GlobalArena,
    omni_state: &crate::omni_multiplexer::OmniState,
    coin_id: usize,
    symbol: &str,
    bid: f64,
    ask: f64,
    bid_qty: f64,
    ask_qty: f64,
) {
    if !bid.is_finite() || !ask.is_finite() || bid <= 0.0 || ask <= 0.0 {
        return;
    }

    // 1. Arena principal y tensor
    arena.update_spot_data(coin_id, bid, ask, bid_qty, ask_qty);

    // 2. Publicación con ámbito en el registro
    let spot_mid = (bid + ask) * 0.5;
    arena.registry.set_scoped(symbol, "spot_bid", bid);
    arena.registry.set_scoped(symbol, "spot_ask", ask);
    arena.registry.set_scoped(symbol, "spot_mid", spot_mid);

    // 3. Si es BTC (o coin_id == 0), actualizar OmniState
    if coin_id == 0 || symbol == "BTCUSDT" {
        omni_state
            .binance_spot
            .store(spot_mid.to_bits(), Ordering::Relaxed);
        let fut_bits = omni_state.binance_futures.load(Ordering::Relaxed);
        let fut_mid = f64::from_bits(fut_bits);
        if fut_mid > 0.0 && fut_mid.is_finite() {
            let basis = (fut_mid - spot_mid) / spot_mid;
            omni_state
                .spot_futures_arb_spread
                .store(basis.to_bits(), Ordering::Relaxed);
        }
    }
}

/// CL-123 — par de spot de un contrato de futuros USDⓈ-M y el factor que pasa
/// su precio a la escala del contrato. Los contratos `1000X` (mil unidades
/// por contrato, p. ej. `1000SHIBUSDT`) cotizan en spot como `X`: su precio de
/// contrato es 1 000 veces el de spot. El resto se llama igual en los dos
/// mercados.
pub fn par_spot(simbolo_futuro: &str) -> (String, f64) {
    let s = simbolo_futuro.to_ascii_uppercase();
    match s.strip_prefix("1000") {
        Some(resto) if !resto.is_empty() => (resto.to_string(), 1000.0),
        _ => (s, 1.0),
    }
}

/// Moneda del roster a la que va un par de spot: (coin_id, factor de escala,
/// símbolo de futuros).
pub type DestinoSpot = (usize, f64, String);

/// CL-123: aplica un tick del par de spot a su moneda, en la escala del
/// contrato de futuros (precios × factor, cantidades ÷ factor) y con el
/// símbolo de futuros, que es el del registro.
pub fn aplicar_tick_de_spot(
    arena: &GlobalArena,
    omni_state: &crate::omni_multiplexer::OmniState,
    destino: &DestinoSpot,
    bid: f64,
    ask: f64,
    bid_qty: f64,
    ask_qty: f64,
) {
    let (coin_id, escala, simbolo) = destino;
    apply_spot_tick(
        arena,
        omni_state,
        *coin_id,
        simbolo,
        bid * escala,
        ask * escala,
        bid_qty / escala,
        ask_qty / escala,
    );
}

/// CORR-A1 (N1 CODEX2, hallazgo A1): la decisión del feed Spot para el venue del perfil sellado.
///
/// En un perfil Testnet el Spot NO arranca. Motivo (quién consume el dato): el spot solo alimenta
/// la base futuro-spot de StatArb, el sesgo del spread y el z VECM del núcleo
/// (`god-engine-core/src/lib.rs`, CL-79 y F1-050), que tratan el spot ausente como «sin dato»
/// (abstención, igual que el backtest, que no tiene spot). El Spot de producción está prohibido en
/// Testnet (ningún transporte del perfil sale a un host de producción), y el Spot de Testnet es un
/// libro sandbox sin relación de precio con el libro USDⓈ-M de Testnet: emparejarlos fabricaría
/// una base F−S falsa. Por eso no hay host canónico Spot para Testnet: se desactiva.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecisionSpot {
    /// Arranca REST y WS contra estas bases (sin barra final).
    Activo { rest: String, ws: String },
    /// No arranca ninguna de las dos tareas.
    Desactivado { motivo: &'static str },
}

/// Motivo de la desactivación en Testnet (recibo y pruebas).
pub const SPOT_DESACTIVADO_TESTNET: &str =
    "SPOT_DESACTIVADO perfil Testnet: sin host Spot canonico (spot de produccion prohibido; el spot sandbox no es par del USD-M Testnet)";

/// La decisión del feed Spot para el venue sellado del proceso.
pub fn decision_spot(usa_testnet: bool) -> DecisionSpot {
    if usa_testnet {
        DecisionSpot::Desactivado {
            motivo: SPOT_DESACTIVADO_TESTNET,
        }
    } else {
        DecisionSpot::Activo {
            rest: BINANCE_SPOT_REST_BASE.to_string(),
            ws: BINANCE_SPOT_WS_BASE.to_string(),
        }
    }
}

/// Lo que hizo `start_spot_feed_sync`: los destinos efectivos de las dos tareas, o por qué no
/// arrancó ninguna.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArranqueSpot {
    /// Tareas lanzadas: la URL REST de la consulta agrupada y la URL WS.
    Iniciado { rest: String, ws: String },
    /// Decisión del perfil: ninguna tarea.
    Desactivado { motivo: &'static str },
    /// Sin símbolos: ninguna tarea.
    SinSimbolos,
}

/// Inicia la sincronización en vivo del feed spot de Binance usando un bucle híbrido
/// (WebSocket de baja latencia + Sondeo REST de alta fiabilidad).
///
/// CORR-A1: los destinos salen de `decision` (la del perfil sellado, [`decision_spot`]); con
/// `Desactivado` no se lanza ninguna tarea. Devuelve los destinos efectivos.
pub fn start_spot_feed_sync(
    rt_handle: &tokio::runtime::Handle,
    arena: Arc<GlobalArena>,
    omni_state: Arc<crate::omni_multiplexer::OmniState>,
    symbols: Vec<String>,
    decision: DecisionSpot,
) -> ArranqueSpot {
    let (base_rest, base_ws) = match decision {
        DecisionSpot::Activo { rest, ws } => (rest, ws),
        DecisionSpot::Desactivado { motivo } => {
            println!("📡 [SPOT-FEED] {motivo}: StatArb/VECM sin spot (abstencion)");
            return ArranqueSpot::Desactivado { motivo };
        }
    };
    let mut symbol_to_coin_id: HashMap<String, DestinoSpot> = HashMap::new();
    let mut valid_spot_symbols = Vec::new();

    // CL-123: se consulta el par de SPOT de cada contrato (1000SHIBUSDT →
    // SHIBUSDT). Un símbolo que no existe en spot hace fallar la consulta
    // REST agrupada entera.
    for (idx, sym) in symbols.iter().enumerate() {
        let (spot, escala) = par_spot(sym);
        symbol_to_coin_id.insert(spot.clone(), (idx, escala, sym.to_ascii_uppercase()));
        valid_spot_symbols.push(spot);
    }

    if valid_spot_symbols.is_empty() {
        return ArranqueSpot::SinSimbolos;
    }

    let symbol_map = Arc::new(symbol_to_coin_id);
    let spot_symbols = Arc::new(valid_spot_symbols);
    let query_url = url_rest_agrupada(&base_rest, &spot_symbols);
    let ws_url = url_ws_combinada(&base_ws, &spot_symbols);

    // 1. Tarea REST de fondo: Sondeo garantizado cada 1000 ms
    {
        let arena_cloned = Arc::clone(&arena);
        let omni_cloned = Arc::clone(&omni_state);
        let sym_map = Arc::clone(&symbol_map);
        let sym_list = Arc::clone(&spot_symbols);
        let base = base_rest.clone();
        let url = query_url.clone();

        rt_handle.spawn(async move {
            run_spot_rest_poller(arena_cloned, omni_cloned, sym_map, sym_list, base, url).await;
        });
    }

    // 2. Tarea WebSocket de fondo: Streaming push de sub-milisegundo
    {
        let arena_cloned = Arc::clone(&arena);
        let omni_cloned = Arc::clone(&omni_state);
        let sym_map = Arc::clone(&symbol_map);
        let url = ws_url.clone();

        rt_handle.spawn(async move {
            run_spot_ws_streamer(arena_cloned, omni_cloned, sym_map, url).await;
        });
    }

    println!(
        "📡 [SPOT-FEED] Sincronización Spot-Futuro activada para {} símbolos (WS + REST fallback)",
        spot_symbols.len()
    );
    ArranqueSpot::Iniciado {
        rest: query_url,
        ws: ws_url,
    }
}

/// URL de la consulta REST agrupada de `symbols` sobre `base`.
pub fn url_rest_agrupada(base: &str, symbols: &[String]) -> String {
    let syms_json = serde_json::to_string(symbols).unwrap_or_default();
    format!(
        "{}/api/v3/ticker/bookTicker?symbols={}",
        base,
        urlencoding_simple(&syms_json)
    )
}

/// URL del WS combinado `@bookTicker` de `symbols` sobre `base`.
pub fn url_ws_combinada(base: &str, symbols: &[String]) -> String {
    let streams: Vec<String> = symbols
        .iter()
        .map(|s| format!("{}@bookTicker", s.to_ascii_lowercase()))
        .collect();
    format!("{}/stream?streams={}", base, streams.join("/"))
}

/// CORR-A2 (N1 CODEX2, hallazgo A2): el cliente del poller Spot. No sigue 3xx; un fallo del
/// builder es un error (antes caia a `Client::new()`, que si las sigue).
pub fn cliente_spot_rest() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .timeout(Duration::from_millis(1500))
        .tcp_keepalive(Some(Duration::from_secs(60)))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())
}

async fn run_spot_rest_poller(
    arena: Arc<GlobalArena>,
    omni_state: Arc<crate::omni_multiplexer::OmniState>,
    symbol_map: Arc<HashMap<String, DestinoSpot>>,
    symbols: Arc<Vec<String>>,
    base_rest: String,
    query_url: String,
) {
    // CORR-A2: sin respaldo y sin seguir 3xx; sin cliente no hay poller (spot ausente: el nucleo
    // se abstiene).
    let client = match cliente_spot_rest() {
        Ok(c) => c,
        Err(e) => {
            eprintln!(
                "⚠️ [SPOT-FEED] cliente REST no construible ({e}): sin poller REST (sin respaldo)"
            );
            return;
        }
    };

    let Ok(host) = quantum_arena::freno_binance::host_de(&base_rest) else {
        return;
    };
    let mut tick_timer = interval(Duration::from_millis(SPOT_REST_POLL_INTERVAL_MS));
    tick_timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tick_timer.tick().await;

        match quantum_arena::freno_binance::leer(client.get(&query_url)).await {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(body) = resp.text().await {
                    let entries = parse_rest_book_tickers(&body);
                    for (sym, bid, ask, bid_qty, ask_qty) in entries {
                        if let Some(destino) = symbol_map.get(&sym) {
                            aplicar_tick_de_spot(
                                &arena,
                                &omni_state,
                                destino,
                                bid,
                                ask,
                                bid_qty,
                                ask_qty,
                            );
                        }
                    }
                }
            }
            Ok(_) | Err(_) => {
                // Si la consulta agrupada falla (ej. algún símbolo no es par spot), intentar individualmente
                for sym in symbols.iter() {
                    if quantum_arena::freno_binance::comprobar(&host).is_err() {
                        break;
                    }
                    let single_url =
                        format!("{}/api/v3/ticker/bookTicker?symbol={}", base_rest, sym);
                    if let Ok(resp) =
                        quantum_arena::freno_binance::leer(client.get(&single_url)).await
                    {
                        if resp.status().is_success() {
                            if let Ok(body) = resp.text().await {
                                let entries = parse_rest_book_tickers(&body);
                                for (s, bid, ask, bid_qty, ask_qty) in entries {
                                    if let Some(destino) = symbol_map.get(&s) {
                                        aplicar_tick_de_spot(
                                            &arena,
                                            &omni_state,
                                            destino,
                                            bid,
                                            ask,
                                            bid_qty,
                                            ask_qty,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

async fn run_spot_ws_streamer(
    arena: Arc<GlobalArena>,
    omni_state: Arc<crate::omni_multiplexer::OmniState>,
    symbol_map: Arc<HashMap<String, DestinoSpot>>,
    ws_url: String,
) {
    // I-11 (N56): espera creciente entre reconexiones; vuelve a cero con el
    // primer mensaje recibido. Antes, tras el corte de una conexión hecha, se
    // reconectaba sin esperar nada (un servidor que acepta y corta abría
    // conexiones en bucle contra el límite de 300 cada 5 min por IP).
    let mut espera = quantum_arena::reconexion_ws::EsperaReconexion::spot();

    loop {
        let url_parsed = match url::Url::parse(&ws_url) {
            Ok(u) => u,
            Err(_) => {
                tokio::time::sleep(Duration::from_secs(5)).await;
                continue;
            }
        };

        let Some(host) = url_parsed.host_str() else {
            return;
        };
        quantum_arena::freno_binance::esperar(host).await;
        match connect_async(url_parsed.as_str()).await {
            Ok((mut ws_stream, _)) => {
                while let Some(msg_result) = ws_stream.next().await {
                    match msg_result {
                        Ok(tokio_tungstenite::tungstenite::Message::Text(text)) => {
                            espera.datos_recibidos();
                            if let Some((sym, bid, ask, bid_qty, ask_qty)) =
                                parse_ws_book_ticker(&text)
                            {
                                if let Some(destino) = symbol_map.get(&sym) {
                                    aplicar_tick_de_spot(
                                        &arena,
                                        &omni_state,
                                        destino,
                                        bid,
                                        ask,
                                        bid_qty,
                                        ask_qty,
                                    );
                                }
                            }
                        }
                        Ok(tokio_tungstenite::tungstenite::Message::Ping(payload)) => {
                            use futures_util::SinkExt;
                            espera.datos_recibidos();
                            // Un Pong que no sale es una conexión rota.
                            if ws_stream
                                .send(tokio_tungstenite::tungstenite::Message::Pong(payload))
                                .await
                                .is_err()
                            {
                                break;
                            }
                        }
                        Ok(tokio_tungstenite::tungstenite::Message::Close(_)) => break,
                        Err(_) => break,
                        _ => {}
                    }
                }
            }
            Err(e) => {
                // I-11: un 429/418 al abrir el WS trae Retry-After.
                let rechazo = match &e {
                    tokio_tungstenite::tungstenite::Error::Http(resp) => {
                        quantum_arena::freno_binance::avisar(
                            host,
                            resp.status().as_u16(),
                            resp.headers()
                                .get("retry-after")
                                .and_then(|v| v.to_str().ok()),
                        )
                    }
                    _ => None,
                };
                tokio::time::sleep(espera.fallo(rechazo)).await;
                continue;
            }
        }
        // I-11: tras el corte, la escalera (antes se reconectaba sin esperar).
        tokio::time::sleep(espera.fallo(None)).await;
    }
}

fn urlencoding_simple(s: &str) -> String {
    let mut res = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        match b {
            b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z' | b'-' | b'_' | b'.' | b'~' => {
                res.push(b as char);
            }
            b'"' => res.push_str("%22"),
            b'[' => res.push_str("%5B"),
            b']' => res.push_str("%5D"),
            b',' => res.push_str("%2C"),
            _ => {
                res.push_str(&format!("%{:02X}", b));
            }
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_rest_book_tickers_array() {
        let json = r#"[
            {"symbol":"BTCUSDT","bidPrice":"82647.87","bidQty":"11.72","askPrice":"82647.88","askQty":"5.44"},
            {"symbol":"ETHUSDT","bidPrice":"2493.94","bidQty":"91.48","askPrice":"2493.95","askQty":"33.51"}
        ]"#;

        let res = parse_rest_book_tickers(json);
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].0, "BTCUSDT");
        assert!((res[0].1 - 82647.87).abs() < 1e-4);
        assert!((res[0].2 - 82647.88).abs() < 1e-4);
        assert_eq!(res[1].0, "ETHUSDT");
        assert!((res[1].1 - 2493.94).abs() < 1e-4);
    }

    #[test]
    fn test_parse_ws_book_ticker_combined() {
        let json = r#"{
            "stream": "btcusdt@bookTicker",
            "data": {
                "u": 400900217,
                "s": "BTCUSDT",
                "b": "82650.10",
                "B": "1.500",
                "a": "82650.20",
                "A": "2.300"
            }
        }"#;

        let parsed = parse_ws_book_ticker(json);
        assert!(parsed.is_some());
        let (sym, bid, ask, bq, aq) = parsed.unwrap();
        assert_eq!(sym, "BTCUSDT");
        assert!((bid - 82650.10).abs() < 1e-4);
        assert!((ask - 82650.20).abs() < 1e-4);
        assert!((bq - 1.5).abs() < 1e-4);
        assert!((aq - 2.3).abs() < 1e-4);
    }

    #[test]
    fn test_apply_spot_tick_updates_arena_and_omni() {
        let arena = GlobalArena::build_in_own_stack(100.0);
        let omni = crate::omni_multiplexer::OmniState::new();

        apply_spot_tick(&arena, &omni, 0, "BTCUSDT", 50_000.0, 50_002.0, 1.5, 2.5);

        assert_eq!(arena.coins[0].spot_bid.load(Ordering::Relaxed), 50_000.0);
        assert_eq!(arena.coins[0].spot_ask.load(Ordering::Relaxed), 50_002.0);
        assert_eq!(arena.coins[0].spot_bid_qty.load(Ordering::Relaxed), 1.5);
        assert_eq!(arena.coins[0].spot_ask_qty.load(Ordering::Relaxed), 2.5);

        let reg_mid = arena
            .registry
            .get_scoped_parameter(Some("BTCUSDT"), Some(0), "spot_mid", "test")
            .unwrap()
            .get_value();
        assert!((reg_mid - 50_001.0).abs() < 1e-6);

        let omni_spot = f64::from_bits(omni.binance_spot.load(Ordering::Relaxed));
        assert!((omni_spot - 50_001.0).abs() < 1e-6);
    }
}
