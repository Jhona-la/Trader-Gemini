use futures_util::StreamExt;
use quantum_arena::state::CoinArena;
use serde_json::Value;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::time::{interval, Duration};

pub struct OmniState {
    pub binance_spot: AtomicU64,
    pub binance_futures: AtomicU64,
    pub bybit_linear: AtomicU64,
    pub okx_swap: AtomicU64,
    pub bitget_futures: AtomicU64,
    pub coinbase_spot: AtomicU64,
    pub kraken_spot: AtomicU64,
    pub htx_spot: AtomicU64,
    pub deribit_options: AtomicU64,
    pub bitfinex_spot: AtomicU64,
    pub binance_liquidations: AtomicU64,
    pub agg_funding_rate: std::sync::RwLock<(f64, u64)>,
    pub agg_open_interest: AtomicU64,
    pub long_short_ratio: AtomicU64,
    pub fear_greed_index: AtomicU64,
    pub altcoin_dominance: AtomicU64,
    pub mempool_congestion: AtomicU64,
    pub usdt_mint_alert: AtomicU64,
    pub exchange_inflows: AtomicU64,
    pub exchange_outflows: AtomicU64,
    pub whale_alert_proxy: AtomicU64,
    pub dxy: AtomicU64,
    pub sp500: AtomicU64,
    pub nasdaq: AtomicU64,
    pub vix: AtomicU64,
    pub us10y: AtomicU64,
    pub gold: AtomicU64,
    pub oil_wti: AtomicU64,
    pub econ_calendar_impact: AtomicU64,
    pub fed_interest_rate: AtomicU64,
    pub spot_cvd: AtomicU64,
    pub futures_cvd: AtomicU64,
    pub taker_buy_sell_ratio: AtomicU64,
    pub futures_basis_premium: AtomicU64,
    pub liq_cluster_shorts: AtomicU64,
    pub liq_cluster_longs: AtomicU64,
    pub cme_futures_premium: AtomicU64,
    pub cme_gap_proximity: AtomicU64,
    pub spot_futures_arb_spread: AtomicU64,
    pub order_flow_imbalance: AtomicU64,
    pub dvol_index: AtomicU64,
    pub options_25_delta_skew: AtomicU64,
    pub put_call_ratio: AtomicU64,
    pub max_pain_price: AtomicU64,
    pub top_traders_pos_accounts: AtomicU64,
    pub top_traders_pos_volume: AtomicU64,
    pub stablecoin_supply_ratio: AtomicU64,
    pub margin_debt_ratio: AtomicU64,
    pub etf_net_inflows: AtomicU64,
    pub micro_volatility: AtomicU64,
    pub wb_us_m2_supply: AtomicU64,
    pub wb_us_cpi_inflation: AtomicU64,
    pub wb_us_real_interest: AtomicU64,
    pub wb_global_gdp_growth: AtomicU64,
    /// F2.4: timestamp del último fetch macro exitoso. Un valor viejo ⇒ las
    /// features macro están CONGELADAS y deben exponerse como staleness,
    /// jamás usarse en silencio como si estuvieran vivas.
    pub macro_last_success_ms: AtomicU64,
    /// Tasa y hora de descarga en ms, inseparables incluso si una fila deja de llegar.
    pub funding_by_symbol: std::sync::RwLock<std::collections::HashMap<String, (f64, u64)>>,
    /// Bandera del primer sync (sólo log).
    pub first_funding_sync: std::sync::atomic::AtomicBool,
    /// QO-U2 — taker buy/sell ratio per-símbolo (flujo agresivo real), de
    /// /futures/data/* sin auth, 5m. El ratio de cuentas ya no se pide: en un año
    /// y 38 monedas no acierta en el sentido en que el consejo lo castigaba
    /// (INTERCONEXION_24DIC.md); sin publicar, el consejo usa su neutro, 1.0.
    pub taker_ratio_by_symbol: std::sync::RwLock<std::collections::HashMap<String, f64>>,
    /// Monedas que opera el proceso, en mayúsculas. La fija el host una vez, antes
    /// de arrancar los pollers.
    pub roster: std::sync::OnceLock<Vec<String>>,
    /// Arranque y última lectura correcta de positionRisk, también fuera del roster.
    con_posicion: std::sync::RwLock<Vec<String>>,
    /// Funding de OKX de BTC-USDT-SWAP desde el CSV local del guion
    /// `172_externas_diarias` (productor `run_funding_okx_csv_poller`). Es de
    /// OTRO venue que `agg_funding_rate` (Binance): se sirve en el slot 13 de
    /// `get_features` (antes `long_short_ratio`, muerto: sin productor ni
    /// lector) sólo mientras la fila publicada siga dentro de
    /// `FUNDING_MAX_ANTIGUEDAD_MS`.
    /// La tasa y la hora de su fila están protegidas juntas para que el
    /// consumidor no mezcle publicaciones. NaN y 0 = aún sin fila publicada.
    pub okx_funding_slot: std::sync::RwLock<(u64, u64)>,
}

impl Default for OmniState {
    fn default() -> Self {
        Self::new()
    }
}

impl OmniState {
    pub fn new() -> Self {
        Self {
            binance_spot: AtomicU64::new(0.0_f64.to_bits()),
            binance_futures: AtomicU64::new(0.0_f64.to_bits()),
            bybit_linear: AtomicU64::new(0.0_f64.to_bits()),
            okx_swap: AtomicU64::new(0.0_f64.to_bits()),
            bitget_futures: AtomicU64::new(0.0_f64.to_bits()),
            coinbase_spot: AtomicU64::new(0.0_f64.to_bits()),
            kraken_spot: AtomicU64::new(0.0_f64.to_bits()),
            htx_spot: AtomicU64::new(0.0_f64.to_bits()),
            deribit_options: AtomicU64::new(0.0_f64.to_bits()),
            bitfinex_spot: AtomicU64::new(0.0_f64.to_bits()),
            binance_liquidations: AtomicU64::new(0.0_f64.to_bits()),
            agg_funding_rate: std::sync::RwLock::new((0.0, 0)),
            agg_open_interest: AtomicU64::new(0.0_f64.to_bits()),
            long_short_ratio: AtomicU64::new(0.0_f64.to_bits()),
            fear_greed_index: AtomicU64::new(50.0_f64.to_bits()),
            altcoin_dominance: AtomicU64::new(0.0_f64.to_bits()),
            mempool_congestion: AtomicU64::new(0.0_f64.to_bits()),
            usdt_mint_alert: AtomicU64::new(0.0_f64.to_bits()),
            exchange_inflows: AtomicU64::new(0.0_f64.to_bits()),
            exchange_outflows: AtomicU64::new(0.0_f64.to_bits()),
            whale_alert_proxy: AtomicU64::new(0.0_f64.to_bits()),
            dxy: AtomicU64::new(104.0_f64.to_bits()),
            sp500: AtomicU64::new(5100.0_f64.to_bits()),
            nasdaq: AtomicU64::new(18000.0_f64.to_bits()),
            vix: AtomicU64::new(15.0_f64.to_bits()),
            // us10y y oil_wti arrancan ausentes (C-02): el tensor ya los lee en
            // los slots 45 y 47 y un literal plausible contaminaría la inferencia.
            us10y: AtomicU64::new(0.0_f64.to_bits()),
            gold: AtomicU64::new(2300.0_f64.to_bits()),
            oil_wti: AtomicU64::new(0.0_f64.to_bits()),
            econ_calendar_impact: AtomicU64::new(0.0_f64.to_bits()),
            fed_interest_rate: AtomicU64::new(5.5_f64.to_bits()),
            spot_cvd: AtomicU64::new(0.0_f64.to_bits()),
            futures_cvd: AtomicU64::new(0.0_f64.to_bits()),
            taker_buy_sell_ratio: AtomicU64::new(1.0_f64.to_bits()),
            futures_basis_premium: AtomicU64::new(0.0_f64.to_bits()),
            liq_cluster_shorts: AtomicU64::new(0.0_f64.to_bits()),
            liq_cluster_longs: AtomicU64::new(0.0_f64.to_bits()),
            cme_futures_premium: AtomicU64::new(0.0_f64.to_bits()),
            cme_gap_proximity: AtomicU64::new(0.0_f64.to_bits()),
            spot_futures_arb_spread: AtomicU64::new(0.0_f64.to_bits()),
            order_flow_imbalance: AtomicU64::new(0.0_f64.to_bits()),
            dvol_index: AtomicU64::new(0.0_f64.to_bits()),
            options_25_delta_skew: AtomicU64::new(0.0_f64.to_bits()),
            put_call_ratio: AtomicU64::new(0.8_f64.to_bits()),
            max_pain_price: AtomicU64::new(0.0_f64.to_bits()),
            top_traders_pos_accounts: AtomicU64::new(1.0_f64.to_bits()),
            top_traders_pos_volume: AtomicU64::new(1.0_f64.to_bits()),
            stablecoin_supply_ratio: AtomicU64::new(0.0_f64.to_bits()),
            margin_debt_ratio: AtomicU64::new(0.0_f64.to_bits()),
            etf_net_inflows: AtomicU64::new(0.0_f64.to_bits()),
            micro_volatility: AtomicU64::new(0.0_f64.to_bits()),
            wb_us_m2_supply: AtomicU64::new(20000.0_f64.to_bits()),
            wb_us_cpi_inflation: AtomicU64::new(3.2_f64.to_bits()),
            wb_us_real_interest: AtomicU64::new(2.3_f64.to_bits()),
            wb_global_gdp_growth: AtomicU64::new(2.5_f64.to_bits()),
            macro_last_success_ms: AtomicU64::new(0),
            funding_by_symbol: std::sync::RwLock::new(std::collections::HashMap::new()),
            first_funding_sync: std::sync::atomic::AtomicBool::new(true),
            taker_ratio_by_symbol: std::sync::RwLock::new(std::collections::HashMap::new()),
            con_posicion: std::sync::RwLock::default(),
            roster: std::sync::OnceLock::new(),
            okx_funding_slot: std::sync::RwLock::new((f64::NAN.to_bits(), 0)),
        }
    }

    pub fn actualizar_posiciones<'a>(&self, simbolos: impl Iterator<Item = &'a str>) {
        let abiertas = simbolos.map(str::to_uppercase).collect();
        *self.con_posicion.write().unwrap_or_else(|e| e.into_inner()) = abiertas;
    }

    pub fn get_features(&self) -> [f64; 54] {
        let b_spot = f64::from_bits(self.binance_spot.load(Ordering::Relaxed));
        let ref_p = if b_spot.is_finite() && b_spot > 0.0 {
            b_spot
        } else {
            1.0
        };

        // L-0: Normalizar precios nominales cross-exchange a spreads porcentuales [-5.0, 5.0]
        // para erradicar la saturación del scaler Z-Score en DarkAlphaEngine (Causa Forense #D96).
        let norm_spread = |val_bits: u64| -> f64 {
            let p = f64::from_bits(val_bits);
            if p.is_finite() && p > 0.0 {
                (((p - ref_p) / ref_p) * 100.0).clamp(-5.0, 5.0)
            } else {
                0.0
            }
        };

        // [MUERTAS POR CONTRATO — censo F6-A-H4, declaración XCV 2026-10-06]
        // Los slots 2..10 (bybit/okx/bitget/coinbase/kraken/htx/deribit/
        // bitfinex) son CEROS ESTRUCTURALES: los pollers que los escribirían
        // (run_bybit_ws/run_okx_ws) son código muerto (OmniDataHub sin
        // callers) y norm_spread devuelve 0.0 con el default 0.0. Los
        // modelos MOTOR entrenaron con estos ceros — la paridad
        // trainer↔vivo existe POR CONSTRUCCIÓN sobre ellos. NO activar los
        // pollers sin re-entrenar los modelos: rompería la paridad
        // silenciosamente. El contrato lxxv... no, el contrato
        // xcv_dims_cross_exchange_muertas_por_contrato (tests/) fija este
        // comportamiento.
        let ahora = ms_desde_epoca();
        let (tasa, origen) = *self
            .agg_funding_rate
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let (okx_funding_rate_bits, okx_funding_fila_ms) = *self
            .okx_funding_slot
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let mut feats = [
            0.0, // Referencia base Binance Spot (retorno relativo = 0.0)
            norm_spread(self.binance_futures.load(Ordering::Relaxed)),
            norm_spread(self.bybit_linear.load(Ordering::Relaxed)),
            norm_spread(self.okx_swap.load(Ordering::Relaxed)),
            norm_spread(self.bitget_futures.load(Ordering::Relaxed)),
            norm_spread(self.coinbase_spot.load(Ordering::Relaxed)),
            norm_spread(self.kraken_spot.load(Ordering::Relaxed)),
            norm_spread(self.htx_spot.load(Ordering::Relaxed)),
            norm_spread(self.deribit_options.load(Ordering::Relaxed)),
            norm_spread(self.bitfinex_spot.load(Ordering::Relaxed)),
            f64::from_bits(self.binance_liquidations.load(Ordering::Relaxed)),
            if CoinArena::descarga_vigente(origen, ahora) {
                tasa
            } else {
                0.0
            },
            f64::from_bits(self.agg_open_interest.load(Ordering::Relaxed)),
            // [13] funding de OKX: el slot era `long_short_ratio`, muerto (sin
            // productor ni lector); sirve la tasa de OTRO venue con la guarda
            // de frescura del poller. Ver `funding_okx_en_slot`.
            funding_okx_en_slot(okx_funding_rate_bits, okx_funding_fila_ms, ahora),
            f64::from_bits(self.fear_greed_index.load(Ordering::Relaxed)),
            f64::from_bits(self.altcoin_dominance.load(Ordering::Relaxed)),
            f64::from_bits(self.mempool_congestion.load(Ordering::Relaxed)),
            f64::from_bits(self.usdt_mint_alert.load(Ordering::Relaxed)),
            f64::from_bits(self.exchange_inflows.load(Ordering::Relaxed)),
            f64::from_bits(self.exchange_outflows.load(Ordering::Relaxed)),
            f64::from_bits(self.whale_alert_proxy.load(Ordering::Relaxed)),
            f64::from_bits(self.dxy.load(Ordering::Relaxed)),
            f64::from_bits(self.sp500.load(Ordering::Relaxed)),
            f64::from_bits(self.nasdaq.load(Ordering::Relaxed)),
            f64::from_bits(self.vix.load(Ordering::Relaxed)),
            f64::from_bits(self.us10y.load(Ordering::Relaxed)),
            f64::from_bits(self.gold.load(Ordering::Relaxed)),
            f64::from_bits(self.oil_wti.load(Ordering::Relaxed)),
            f64::from_bits(self.econ_calendar_impact.load(Ordering::Relaxed)),
            f64::from_bits(self.fed_interest_rate.load(Ordering::Relaxed)),
            f64::from_bits(self.spot_cvd.load(Ordering::Relaxed)),
            f64::from_bits(self.futures_cvd.load(Ordering::Relaxed)),
            f64::from_bits(self.taker_buy_sell_ratio.load(Ordering::Relaxed)),
            f64::from_bits(self.futures_basis_premium.load(Ordering::Relaxed)),
            f64::from_bits(self.liq_cluster_shorts.load(Ordering::Relaxed)),
            f64::from_bits(self.liq_cluster_longs.load(Ordering::Relaxed)),
            f64::from_bits(self.cme_futures_premium.load(Ordering::Relaxed)),
            f64::from_bits(self.cme_gap_proximity.load(Ordering::Relaxed)),
            f64::from_bits(self.spot_futures_arb_spread.load(Ordering::Relaxed)),
            f64::from_bits(self.order_flow_imbalance.load(Ordering::Relaxed)),
            f64::from_bits(self.dvol_index.load(Ordering::Relaxed)),
            f64::from_bits(self.options_25_delta_skew.load(Ordering::Relaxed)),
            f64::from_bits(self.put_call_ratio.load(Ordering::Relaxed)),
            f64::from_bits(self.max_pain_price.load(Ordering::Relaxed)),
            f64::from_bits(self.top_traders_pos_accounts.load(Ordering::Relaxed)),
            f64::from_bits(self.top_traders_pos_volume.load(Ordering::Relaxed)),
            f64::from_bits(self.stablecoin_supply_ratio.load(Ordering::Relaxed)),
            f64::from_bits(self.margin_debt_ratio.load(Ordering::Relaxed)),
            f64::from_bits(self.etf_net_inflows.load(Ordering::Relaxed)),
            f64::from_bits(self.micro_volatility.load(Ordering::Relaxed)),
            f64::from_bits(self.wb_us_m2_supply.load(Ordering::Relaxed)),
            f64::from_bits(self.wb_us_cpi_inflation.load(Ordering::Relaxed)),
            f64::from_bits(self.wb_us_real_interest.load(Ordering::Relaxed)),
            f64::from_bits(self.wb_global_gdp_growth.load(Ordering::Relaxed)),
        ];
        // FIX #1462: Sanitización de los 54 features macro
        for f in feats.iter_mut() {
            if !f.is_finite() {
                *f = 0.0;
            }
        }
        feats
    }

    /// Devuelve el tiempo en milisegundos transcurrido desde el último fetch macro exitoso.
    /// Si nunca se ha realizado un fetch exitoso, devuelve `u64::MAX`.
    pub fn macro_staleness_ms(&self, now_ms: u64) -> u64 {
        let last = self.macro_last_success_ms.load(Ordering::Relaxed);
        if last == 0 {
            u64::MAX
        } else {
            now_ms.saturating_sub(last)
        }
    }

    /// Comprueba si los datos macro están frescos dentro de la ventana de tolerancia.
    pub fn is_macro_fresh(&self, now_ms: u64, max_staleness_ms: u64) -> bool {
        self.macro_staleness_ms(now_ms) <= max_staleness_ms
    }
}

pub async fn run_bybit_ws(state: Arc<OmniState>, symbol: String) {
    let url = "wss://stream.bybit.com/v5/public/linear";
    // FIX #1462: Parseo seguro de URL sin unwrap frágil
    let url_parsed = match url::Url::parse(url) {
        Ok(u) => u,
        Err(_) => return,
    };
    let host = url_parsed.host_str().unwrap_or("stream.bybit.com");
    let port = url_parsed.port_or_known_default().unwrap_or(443);

    loop {
        if let Ok(target_addr) = tokio::net::lookup_host((host, port))
            .await
            .and_then(|mut iter| {
                iter.next()
                    .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "DNS"))
            })
        {
            if let Ok(tcp_stream) = tokio::net::TcpStream::connect(target_addr).await {
                let _ = tcp_stream.set_nodelay(true);
                let std_stream = match tcp_stream.into_std() {
                    Ok(s) => s,
                    Err(e) => {
                        println!("⚠️ [BYBIT WS] Failed into_std: {}", e);
                        tokio::time::sleep(Duration::from_secs(5)).await;
                        continue;
                    }
                };
                let socket = socket2::Socket::from(std_stream);
                let _ = socket.set_recv_buffer_size(1024 * 1024 * 4); // 4MB
                let keepalive =
                    socket2::TcpKeepalive::new().with_time(std::time::Duration::from_secs(30));
                let _ = socket.set_tcp_keepalive(&keepalive);
                let tcp_stream = match tokio::net::TcpStream::from_std(socket.into()) {
                    Ok(s) => s,
                    Err(e) => {
                        println!("⚠️ [BYBIT WS] Failed from_std: {}", e);
                        tokio::time::sleep(Duration::from_secs(5)).await;
                        continue;
                    }
                };

                if let Ok((mut ws_stream, _)) =
                    tokio_tungstenite::client_async_tls(url_parsed.clone(), tcp_stream).await
                {
                    let symbol_upper = symbol.to_uppercase();
                    let msg = format!(
                        r#"{{"op": "subscribe", "args": ["orderbook.1.{}"]}}"#,
                        symbol_upper
                    );
                    let _ = futures_util::SinkExt::send(
                        &mut ws_stream,
                        tokio_tungstenite::tungstenite::Message::Text(msg),
                    )
                    .await;

                    // FIX #824: Manejar Ping/Pong y extender timeout para activos de baja liquidez
                    while let Ok(Some(msg_res)) =
                        tokio::time::timeout(Duration::from_secs(60), ws_stream.next()).await
                    {
                        match msg_res {
                            Ok(tokio_tungstenite::tungstenite::Message::Text(text)) => {
                                if let Ok(json) = serde_json::from_str::<Value>(&text) {
                                    if let Some(price_str) = json
                                        .get("data")
                                        .and_then(|d| d.get("b"))
                                        .and_then(|b| b.as_array()?.first())
                                        .and_then(|f| f.as_array()?.first())
                                        .and_then(|v| v.as_str())
                                    {
                                        if let Ok(p) = price_str.parse::<f64>() {
                                            state
                                                .bybit_linear
                                                .store(p.to_bits(), Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                            Ok(tokio_tungstenite::tungstenite::Message::Ping(payload)) => {
                                let _ = futures_util::SinkExt::send(
                                    &mut ws_stream,
                                    tokio_tungstenite::tungstenite::Message::Pong(payload),
                                )
                                .await;
                            }
                            Ok(tokio_tungstenite::tungstenite::Message::Close(_)) => break,
                            Err(_) => break,
                            _ => {}
                        }
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
}

pub async fn run_okx_ws(state: Arc<OmniState>, symbol: String) {
    let url = "wss://ws.okx.com:8443/ws/v5/public";
    // OKX Perp Swap usa BTC-USDT-SWAP en lugar de BTCUSDT
    let symbol_clean = symbol.to_uppercase();
    let okx_symbol = if symbol_clean.ends_with("-SWAP") {
        symbol_clean
    } else {
        format!("{}-SWAP", symbol_clean.replace("USDT", "-USDT"))
    };
    let url_parsed = match url::Url::parse(url) {
        Ok(u) => u,
        Err(e) => {
            println!("⚠️ [OKX WS] Bad URL: {}", e);
            return;
        }
    };
    let host = url_parsed.host_str().unwrap_or("ws.okx.com");
    let port = url_parsed.port_or_known_default().unwrap_or(8443);

    loop {
        if let Ok(target_addr) = tokio::net::lookup_host((host, port))
            .await
            .and_then(|mut iter| {
                iter.next()
                    .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "DNS"))
            })
        {
            if let Ok(tcp_stream) = tokio::net::TcpStream::connect(target_addr).await {
                let _ = tcp_stream.set_nodelay(true);
                let std_stream = match tcp_stream.into_std() {
                    Ok(s) => s,
                    Err(e) => {
                        println!("⚠️ [OKX WS] Failed into_std: {}", e);
                        tokio::time::sleep(Duration::from_secs(5)).await;
                        continue;
                    }
                };
                let socket = socket2::Socket::from(std_stream);
                let _ = socket.set_recv_buffer_size(1024 * 1024 * 4);
                let keepalive =
                    socket2::TcpKeepalive::new().with_time(std::time::Duration::from_secs(30));
                let _ = socket.set_tcp_keepalive(&keepalive);
                let tcp_stream = match tokio::net::TcpStream::from_std(socket.into()) {
                    Ok(s) => s,
                    Err(e) => {
                        println!("⚠️ [OKX WS] Failed from_std: {}", e);
                        tokio::time::sleep(Duration::from_secs(5)).await;
                        continue;
                    }
                };

                if let Ok((mut ws_stream, _)) =
                    tokio_tungstenite::client_async_tls(url_parsed.clone(), tcp_stream).await
                {
                    let msg = format!(
                        r#"{{"op": "subscribe", "args": [{{"channel": "bbo-tbt", "instId": "{}"}}]}}"#,
                        okx_symbol
                    );
                    let _ = futures_util::SinkExt::send(
                        &mut ws_stream,
                        tokio_tungstenite::tungstenite::Message::Text(msg),
                    )
                    .await;

                    // FIX #824: Manejar Ping/Pong y extender timeout para OKX
                    while let Ok(Some(msg_res)) =
                        tokio::time::timeout(Duration::from_secs(60), ws_stream.next()).await
                    {
                        match msg_res {
                            Ok(tokio_tungstenite::tungstenite::Message::Text(text)) => {
                                if let Ok(json) = serde_json::from_str::<Value>(&text) {
                                    if let Some(price_str) = json
                                        .get("data")
                                        .and_then(|d| d.as_array()?.first())
                                        .and_then(|f| f.get("bids"))
                                        .and_then(|b| b.as_array()?.first())
                                        .and_then(|f| f.as_array()?.first())
                                        .and_then(|v| v.as_str())
                                    {
                                        if let Ok(p) = price_str.parse::<f64>() {
                                            state.okx_swap.store(p.to_bits(), Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                            Ok(tokio_tungstenite::tungstenite::Message::Ping(payload)) => {
                                let _ = futures_util::SinkExt::send(
                                    &mut ws_stream,
                                    tokio_tungstenite::tungstenite::Message::Pong(payload),
                                )
                                .await;
                            }
                            Ok(tokio_tungstenite::tungstenite::Message::Close(_)) => break,
                            Err(_) => break,
                            _ => {}
                        }
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
}

/// F2.4 — MACRO FEED VIVO (FRED + Binance PAXG).
/// El endpoint Yahoo v7 murió y fallaba EN SILENCIO: DXY/VIX/S&P quedaban
/// congelados desde hace meses mientras las features los consumían como
/// vivos. Fuentes validadas en vivo (2026-08-16):
///   - FRED (Reserva Federal, CSV sin auth, actualización diaria):
///     SP500, NASDAQCOM, VIXCLS, DGS10, DTWEXBGS (dólar trade-weighted —
///     no es el ICE DXY pero es el estándar de la Fed), DCOILWTICO.
///   - Oro: PAXG/USDT de Binance (proxy on-chain del oro, minuto a minuto,
///     más fresco que cualquier fix diario).
/// Éxito actualiza macro_last_success_ms → staleness medible (F4.1 lo
/// cablea como feature). Fallo LOGUEA (cada 10º) — jamás congelamiento mudo.
///
/// B3.4 — PARIDAD MACRO: FRED bloquea el fingerprint TLS de reqwest desde
/// esta red (sonda 2026-09-15: defaults congelados, 2/7 series). Los TRES
/// índices que el bloque macro del vector ML usa (VIX/SP500/NASDAQ, dims
/// 44/45/47 de `macro_ml_features`) se traen de Yahoo v8 vía curl — el
/// MISMO transporte y los mismos cierres que `macro_history_sync` usa para
/// entrenar. DXY/US10Y/OIL siguen intentando FRED: dims sin uso actual
/// (los árboles no parten por series constantes en el entrenamiento).
/// CORR-A1: base pública de Binance USDⓈ-M de los pollers omni (PAXG, funding, OI) para el venue
/// dado. El host la recibe del contexto sellado (`run_*_en`); el plan de transportes del perfil
/// enumera la misma.
pub fn base_binance_publica(usa_testnet: bool) -> &'static str {
    if usa_testnet {
        "https://testnet.binancefuture.com"
    } else {
        "https://fapi.binance.com"
    }
}

/// Hosts de terceros (sin cuenta ni venue de trading) que consultan los pollers omni del host.
pub const URL_MACRO_YAHOO: &str = "https://query1.finance.yahoo.com/v8/finance/chart/";
pub const URL_SENTIMIENTO_FNG: &str = "https://api.alternative.me/fng/";

/// Venue heredado de los supervisores que no reciben el contexto sellado (lee `USE_TESTNET`).
#[deprecated(note = "Heredado (lee USE_TESTNET): usar las variantes _en con el venue sellado")]
fn venue_del_entorno() -> bool {
    std::env::var("USE_TESTNET")
        .unwrap_or_default()
        .trim()
        .to_lowercase()
        == "true"
}

/// Heredado: el venue sale de `USE_TESTNET`. El host usa [`run_macro_rest_poller_en`].
#[deprecated(note = "Heredado: usar run_macro_rest_poller_en (venue sellado del perfil)")]
#[allow(deprecated)]
pub async fn run_macro_rest_poller(state: Arc<OmniState>) {
    run_macro_rest_poller_en(state, venue_del_entorno()).await
}

/// Antigüedad máxima de una serie diaria lenta para publicarla: la misma
/// ventana que se pide a Yahoo (`range=5d`). Una barra más vieja es una serie
/// detenida y se sirve como ausente.
const MAX_ANTIGUEDAD_SERIE_DIARIA_MS: u64 = 5 * 86_400_000;

/// Cada cuántos ciclos del poller macro (60 s) se consultan las series lentas.
const SERIE_LENTA_CADA_CICLOS: u64 = 15;

/// Series diarias lentas del poller macro: cierre t-1 de Yahoo v8, sin API
/// nueva. `fed_interest_rate` (omni[29]) NO está: solo FRED la trae.
fn series_diarias_lentas(state: &OmniState) -> [(&'static str, &AtomicU64); 2] {
    [("^TNX", &state.us10y), ("CL=F", &state.oil_wti)]
}

/// Ciclo del poller macro en que se consultan las series lentas: el primero y
/// luego cada [`SERIE_LENTA_CADA_CICLOS`].
fn ciclo_de_serie_lenta(ciclos: u64) -> bool {
    ciclos.is_multiple_of(SERIE_LENTA_CADA_CICLOS)
}

/// URL del chart v8 de Yahoo para `symbol`: las series rápidas y las lentas
/// salen por el mismo host ([`URL_MACRO_YAHOO`]).
fn url_chart_yahoo(symbol: &str) -> String {
    format!("{URL_MACRO_YAHOO}{symbol}?range=5d&interval=1d")
}

/// Guarda de frescura de una serie diaria: publica en `slot` el `cierre`
/// (inicio de barra en ms, valor) sólo si la barra no es futura y tiene a lo
/// sumo [`MAX_ANTIGUEDAD_SERIE_DIARIA_MS`]. Un dato ausente, viejo, adelantado
/// o no finito, no positivo, viejo o adelantado limpia el átomo. Devuelve `true` si publicó.
// shortcut: sin sello por serie, el slot no vence por reloj entre sondeos.
fn publicar_serie_diaria(slot: &AtomicU64, cierre: Option<(u64, f64)>, ahora_ms: u64) -> bool {
    let Some((barra_ms, valor)) = cierre else {
        slot.store(0.0_f64.to_bits(), Ordering::Relaxed);
        return false;
    };
    if !valor.is_finite()
        || valor <= 0.0
        || barra_ms > ahora_ms
        || ahora_ms - barra_ms > MAX_ANTIGUEDAD_SERIE_DIARIA_MS
    {
        slot.store(0.0_f64.to_bits(), Ordering::Relaxed);
        return false;
    }
    slot.store(valor.to_bits(), Ordering::Relaxed);
    true
}

/// CORR-A1: el poller macro con el venue del perfil sellado.
pub async fn run_macro_rest_poller_en(state: Arc<OmniState>, usa_testnet: bool) {
    let mut ticker = interval(Duration::from_secs(60));
    // F1-090: cliente compartido del proceso (pool único, tcp_nodelay, keep-alive).
    let Some(client) = crate::http_cliente::cliente_compartido() else {
        eprintln!("⚠️ [OMNI] sin transporte HTTP; el poller macro REST no arranca");
        return;
    };
    let mut fail_count: u64 = 0;
    let mut cycle_count: u64 = 0;
    let mut ciclos: u64 = 0;

    // MOD1/4-005 (INFORME 14): aquí seguía un `fred_series` con 6 series que,
    // DESPUÉS del ciclo de Yahoo, sobrescribía los mismos slots (`sp500`,
    // `nasdaq`, `vix`, `dxy`) con DTWEXBGS (otra serie) y el cierre de HOY
    // (sin corte t-1): en una red donde FRED respondiera, la paridad B3.4b
    // se rompía silenciosamente y `dxy` cambiaba de semántica según qué
    // fetch ganara ese minuto. Loop ELIMINADO: B3.23 ya resolvió DXY por
    // Yahoo (DX-Y.NYB) y FRED queda fuera del ciclo, como el comentario
    // siempre dijo.

    // Yahoo v8 chart: último cierre del día ANTERIOR (t-1 estricto) vía
    // curl subprocess. B3.4b — paridad train/serve exacta: el trainer junta
    // el cierre t-1 (pureza de labels); el vivo ahora usa el MISMO corte.
    // La última barra de Yahoo se actualiza intradía y haría la distribución
    // de inferencia un día más fresca que la de entrenamiento.
    // Devuelve (inicio de barra en ms, cierre): la guarda de frescura de las
    // series lentas necesita la fecha de la barra.
    async fn yahoo_last_close(symbol: &str) -> Option<(u64, f64)> {
        let url = url_chart_yahoo(symbol);
        let out = tokio::process::Command::new("curl")
            .args([
                "-s",
                "-m",
                "20",
                "-A",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                &url,
            ])
            .output()
            .await
            .ok()?;
        if !out.status.success() || out.stdout.is_empty() {
            return None;
        }
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
        let result = v.get("chart")?.get("result")?.get(0)?;
        let ts = result.get("timestamp")?.as_array()?;
        let closes = result
            .get("indicators")?
            .get("quote")?
            .get(0)?
            .get("close")?
            .as_array()?;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_millis() as u64;
        let day_start = now_ms - (now_ms % 86_400_000);
        // Último cierre cuya barra pertenece a un día ANTERIOR al actual.
        ts.iter().zip(closes.iter()).rev().find_map(|(t, c)| {
            let bar_day = t.as_u64()? * 1000;
            let close = c.as_f64()?;
            (bar_day < day_start && close.is_finite() && close > 0.0).then_some((bar_day, close))
        })
    }

    loop {
        ticker.tick().await;
        let serie_lenta = ciclo_de_serie_lenta(ciclos);
        ciclos += 1;
        let mut updated = 0usize;

        // Paridad de SERIES con el trainer: ^VIX/^GSPC/^IXIC cierran igual
        // que las FRED, y B3.23 suma DX-Y.NYB (ICE DXY) — la dim 46 viva en
        // ambos lados. Los 4 slots vienen SOLO de Yahoo (corte t-1 estricto);
        // FRED queda fuera del ciclo (MOD1/4-005: su loop residual pisaba
        // estos slots y rompía la paridad cuando la red respondía).
        let yahoo_index: [(&str, &AtomicU64); 4] = [
            ("^VIX", &state.vix),
            ("^GSPC", &state.sp500),
            ("^IXIC", &state.nasdaq),
            ("DX-Y.NYB", &state.dxy),
        ];
        for (sym, slot) in &yahoo_index {
            if let Some((_, last)) = yahoo_last_close(sym).await {
                slot.store(last.to_bits(), Ordering::Relaxed);
                updated += 1;
            }
        }

        // Oro on-chain: PAXG/USDT (público, sin firma). CORR-A1: venue recibido.
        let base = base_binance_publica(usa_testnet);
        if let Ok(res) = quantum_arena::freno_binance::leer(
            client.get(format!("{}/fapi/v1/ticker/price?symbol=PAXGUSDT", base)),
        )
        .await
        {
            if let Ok(json) = res.json::<Value>().await {
                if let Some(p) = json["price"].as_str().and_then(|s| s.parse::<f64>().ok()) {
                    state.gold.store(p.to_bits(), Ordering::Relaxed);
                    updated += 1;
                }
            }
        }

        if updated > 0 {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64;
            state.macro_last_success_ms.store(now, Ordering::Relaxed);
            fail_count = 0;
            // B3.4 — SONDA DE PARIDAD: el bloque macro del vector ML
            // (macro_ml_features) consume estos átomos; valores congelados
            // en defaults = columnas muertas en inferencia mientras el
            // trainer entrena con historia real. Primera lectura y cada
            // hora: valores vivos a la vista. Yahoo v8 (curl) alimenta
            // VIX/SP500/NASDAQ — las dims que los árboles usan.
            cycle_count += 1;
            if cycle_count == 1 || cycle_count % 60 == 0 {
                let g = |a: &AtomicU64| f64::from_bits(a.load(Ordering::Relaxed));
                println!(
                    "🌍 [MACRO] ciclo {}: SP500={:.1} NASDAQ={:.1} VIX={:.2} DXY={:.2} US10Y={:.2} · series actualizadas: {}/5 (Yahoo-curl + PAXG)",
                    cycle_count,
                    g(&state.sp500),
                    g(&state.nasdaq),
                    g(&state.vix),
                    g(&state.dxy),
                    g(&state.us10y),
                    updated
                );
            }
        } else {
            fail_count += 1;
            if fail_count % 10 == 1 {
                println!(
                    "⚠️ [MACRO] Yahoo/PAXG sin datos utilizables (fallo #{fail_count}) — features macro con staleness creciente"
                );
            }
        }

        // Series diarias lentas (^TNX, CL=F): cierre t-1 por la misma vía de
        // Yahoo, cada SERIE_LENTA_CADA_CICLOS para no subir el ritmo del host.
        // No cuentan en `updated`: el sello macro sigue midiendo las series
        // rápidas y PAXG.
        if serie_lenta {
            let ahora_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64;
            let mut publicadas = 0usize;
            for (simbolo, slot) in series_diarias_lentas(&state) {
                if publicar_serie_diaria(slot, yahoo_last_close(simbolo).await, ahora_ms) {
                    publicadas += 1;
                }
            }
            println!(
                "🌍 [MACRO] series lentas: US10Y={:.2} OIL_WTI={:.2} · publicadas este ciclo: {}/2",
                f64::from_bits(state.us10y.load(Ordering::Relaxed)),
                f64::from_bits(state.oil_wti.load(Ordering::Relaxed)),
                publicadas
            );
        }
    }
}

/// Heredado: el venue sale de `USE_TESTNET`. El host usa [`run_sentiment_onchain_poller_en`].
#[deprecated(note = "Heredado: usar run_sentiment_onchain_poller_en (venue sellado del perfil)")]
#[allow(deprecated)]
pub async fn run_sentiment_onchain_poller(state: Arc<OmniState>) {
    run_sentiment_onchain_poller_en(state, venue_del_entorno()).await
}

/// Las tres fuentes pueden solaparse. Desempatar antes del corte, sin candados en la red.
fn simbolos_de_multitud(state: &OmniState) -> Vec<String> {
    let abiertas = state.con_posicion.read().unwrap_or_else(|e| e.into_inner());
    let roster = state.roster.get().map_or(&[][..], Vec::as_slice);
    let tasas = state
        .funding_by_symbol
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let mut monedas: Vec<_> = abiertas.iter().chain(roster).chain(tasas.keys()).collect();
    monedas.sort_by_cached_key(|&s| {
        let prioridad = if abiertas.contains(s) {
            0
        } else if roster.contains(s) {
            1
        } else {
            2
        };
        (prioridad, s)
    });
    monedas.dedup();
    monedas.into_iter().take(30).cloned().collect()
}

/// CORR-A1: el poller de sentimiento/on-chain con el venue del perfil sellado.
pub async fn run_sentiment_onchain_poller_en(state: Arc<OmniState>, usa_testnet: bool) {
    let mut ticker = interval(Duration::from_secs(120));
    // F1-090: mismo cliente compartido que el resto de pollers.
    let Some(client) = crate::http_cliente::cliente_compartido() else {
        eprintln!("⚠️ [OMNI] sin transporte HTTP; el poller de sentimiento/on-chain no arranca");
        return;
    };
    let fear_url = URL_SENTIMIENTO_FNG;
    let base_url = base_binance_publica(usa_testnet);
    let funding_url = format!("{}/fapi/v1/premiumIndex?symbol=BTCUSDT", base_url);
    // P-3 (PREDICTORES): OPEN INTEREST — el dinero apalancado dentro del
    // mercado. omni[12] llevaba sin productor desde el origen. BTC como
    // proxy de régimen global de apalancamiento (normalizado log contra
    // $1B: OI $100M≈0.67, $1B=1.0, cap); per-símbolo queda documentado
    // como extensión del mismo patrón.
    let oi_url = format!("{}/fapi/v1/openInterest?symbol=BTCUSDT", base_url);

    loop {
        ticker.tick().await;
        if let Ok(res) = client.get(fear_url).send().await {
            if let Ok(json) = res.json::<Value>().await {
                if let Some(data) = json.get("data").and_then(|d| d.as_array()?.first()) {
                    if let Some(val_str) = data.get("value").and_then(|v| v.as_str()) {
                        if let Ok(val) = val_str.parse::<f64>() {
                            if val.is_finite() {
                                // FIX #1537: Clamping de índice de miedo/codicia a [0.0, 100.0]
                                let safe_fg = val.clamp(0.0, 100.0);
                                state
                                    .fear_greed_index
                                    .store(safe_fg.to_bits(), Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }
        if let Ok(res) = quantum_arena::freno_binance::leer(client.get(&funding_url)).await {
            if let Ok(json) = res.json::<Value>().await {
                if let Some(funding_str) = json.get("lastFundingRate").and_then(|v| v.as_str()) {
                    if let Ok(f) = funding_str.parse::<f64>() {
                        if f.is_finite() {
                            // FIX #1537: Clamping de tasa de fondeo a [-1.0, 1.0]
                            let safe_funding = f.clamp(-1.0, 1.0);
                            if let Ok(mut dato) = state.agg_funding_rate.write() {
                                *dato = (safe_funding, ms_desde_epoca());
                            }
                        }
                    }
                }
            }
        }
        // Un sello por descarga, incluso si dos respuestas traen la misma tasa.
        let all_prem_url = format!("{}/fapi/v1/premiumIndex", base_url);
        if let Ok(res) = quantum_arena::freno_binance::leer(client.get(&all_prem_url)).await {
            if let Ok(json) = res.json::<Value>().await {
                if let Some(arr) = json.as_array() {
                    let descarga_ms = ms_desde_epoca();
                    let mut n_pub = 0usize;
                    for it in arr {
                        let sym = it.get("symbol").and_then(|v| v.as_str()).unwrap_or("");
                        let fr = it
                            .get("lastFundingRate")
                            .and_then(|v| v.as_str())
                            .and_then(|v| v.parse::<f64>().ok());
                        if !sym.is_empty() {
                            if let Some(f) = fr {
                                if f.is_finite() {
                                    if let Ok(mut m) = state.funding_by_symbol.write() {
                                        m.insert(
                                            sym.to_string(),
                                            (f.clamp(-1.0, 1.0), descarga_ms),
                                        );
                                    }
                                    n_pub += 1;
                                }
                            }
                        }
                    }
                    if n_pub > 0 && state.first_funding_sync.swap(false, Ordering::SeqCst) {
                        println!("💰 [QO-U1c] funding per-símbolo: {} símbolos", n_pub);
                    }
                }
            }
        }
        if let Ok(res) = quantum_arena::freno_binance::leer(client.get(&oi_url)).await {
            if let Ok(json) = res.json::<Value>().await {
                if let Some(oi_str) = json.get("openInterest").and_then(|v| v.as_str()) {
                    if let Ok(oi) = oi_str.parse::<f64>() {
                        if oi.is_finite() && oi > 0.0 {
                            let safe_oi = (oi.ln() / 1.0e9f64.ln()).clamp(0.0, 1.0);
                            state
                                .agg_open_interest
                                .store(safe_oi.to_bits(), Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        // QO-U2: posiciones, universo operativo y el resto del mercado.
        for sym in simbolos_de_multitud(&state) {
            let tk_url = format!(
                "{}/futures/data/takerlongshortRatio?symbol={}&period=5m&limit=1",
                base_url, sym
            );
            if let Ok(res) = quantum_arena::freno_binance::leer(client.get(&tk_url)).await {
                if let Ok(json) = res.json::<Value>().await {
                    if let Some(arr) = json.as_array() {
                        if let Some(last) = arr.last() {
                            if let Some(ratio_str) =
                                last.get("buySellRatio").and_then(|v| v.as_str())
                            {
                                if let Ok(r) = ratio_str.parse::<f64>() {
                                    if r.is_finite() && r > 0.0 {
                                        if let Ok(mut m) = state.taker_ratio_by_symbol.write() {
                                            m.insert(sym, r.clamp(0.01, 20.0));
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
}

pub async fn run_world_bank_poller(state: Arc<OmniState>) {
    let mut ticker = interval(Duration::from_secs(3600));
    // F1-090: mismo cliente compartido que el resto de pollers.
    let Some(client) = crate::http_cliente::cliente_compartido() else {
        eprintln!("⚠️ [OMNI] sin transporte HTTP; el poller de World Bank no arranca");
        return;
    };

    let cpi_url = "https://api.worldbank.org/v2/country/USA/indicator/FP.CPI.TOTL.ZG?format=json";
    // R2.3 — indicador CORRECTO: FM.LBL.BMNY.CD es "Broad money (current LCU)"
    // (= M2 en USD para USA, ~21e12). El anterior (FM.LBL.BMNY.GD.ZS) es
    // "Broad money, % of GDP" (~90): tras el primer poll, wb_us_m2_supply
    // saltaba 2 órdenes de magnitud rompiendo la normalización del tensor.
    let m2_url =
        "https://api.worldbank.org/v2/country/USA/indicator/FM.LBL.BMNY.CD?format=json&per_page=10";

    loop {
        ticker.tick().await;
        if let Ok(res) = client.get(cpi_url).send().await {
            if let Ok(json) = res.json::<Value>().await {
                if let Some(arr) = json.as_array() {
                    if arr.len() > 1 {
                        if let Some(data) = arr[1].as_array() {
                            for item in data {
                                if let Some(val) = item.get("value").and_then(|v| v.as_f64()) {
                                    state
                                        .wb_us_cpi_inflation
                                        .store(val.to_bits(), Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Ok(res) = client.get(m2_url).send().await {
            if let Ok(json) = res.json::<Value>().await {
                if let Some(arr) = json.as_array() {
                    if arr.len() > 1 {
                        if let Some(data) = arr[1].as_array() {
                            for item in data {
                                if let Some(val) = item.get("value").and_then(|v| v.as_f64()) {
                                    // R2.3: FM.LBL.BMNY.CD llega en USD corrientes
                                    // (~21.4e12); la escala canónica de la feature es
                                    // MILES DE MILLONES (~20800, igual que el tensor de
                                    // backtest y el default de arranque).
                                    let billions = (val / 1e9).max(0.0);
                                    state
                                        .wb_us_m2_supply
                                        .store(billions.to_bits(), Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Subcarpeta de la cinta externa donde el guion `172_externas_diarias` deja
/// los CSV de funding de OKX, uno por instrumento.
pub const FUNDING_OKX_SUBDIR: &str = "okx_funding";

/// Instrumento cuyo funding publica el productor de OKX.
pub const FUNDING_OKX_INST_ID: &str = "BTC-USDT-SWAP";

/// Cabecera del CSV de funding de OKX, tal como la escribe el guion 172.
pub const FUNDING_OKX_CABECERA: &str = "funding_time_ms,funding_rate,realized_rate,metodo";

/// Antigüedad máxima de la fila de funding que se publica. OKX liquida el
/// funding cada 8 h: una fila con más de 9 h ya no es la vigente.
pub const FUNDING_MAX_ANTIGUEDAD_MS: u64 = 9 * 60 * 60 * 1000;

/// Por qué una pasada del productor de funding de OKX no publicó.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FundingNoPublicado {
    /// La carpeta o el CSV del instrumento no existen (todavía).
    SinArchivo,
    /// El archivo existe pero no se pudo leer, no trae la cabecera esperada,
    /// o una fila completa no tiene la forma de esa cabecera.
    Ilegible,
    /// No hay ninguna fila de datos debajo de la cabecera.
    SinFila,
    /// La fila más reciente tiene más de `FUNDING_MAX_ANTIGUEDAD_MS`.
    Vieja { edad_ms: u64 },
    /// La fila más reciente todavía no venció: adelanta el reloj de este proceso.
    Adelantada { adelanto_ms: u64 },
}

fn texto(c: &[u8]) -> Option<&str> {
    std::str::from_utf8(c).ok()
}

fn columnas(f: &[u8]) -> impl Iterator<Item = &[u8]> + '_ {
    f.split(|&b| b == b',')
}

/// Tasa (`funding_rate`) de la fila de funding más reciente de `csv`, si está
/// dentro de la ventana de frescura.
///
/// El guion 172 añade cada día un bloque de tres filas en orden descendente,
/// así que la última línea del archivo es la más vieja del bloque: la fila que
/// vale es la de mayor `funding_time_ms`. Una fila es completa cuando termina
/// en salto de línea; la última línea sin salto es una fila a medias y todavía
/// no cuenta. Cualquier otra fila completa que no tenga la forma de la
/// cabecera deja el archivo en [`FundingNoPublicado::Ilegible`]: no se
/// publica una tasa dudosa ni se cae a una fila anterior.
pub fn funding_okx_de_csv(csv: &[u8], ahora_ms: u64) -> Result<f64, FundingNoPublicado> {
    funding_okx_de_csv_con_fila(csv, ahora_ms).map(|(_, tasa)| tasa)
}

/// Igual que [`funding_okx_de_csv`], pero devuelve además la hora de la fila
/// publicada: es la magnitud que mide [`FUNDING_MAX_ANTIGUEDAD_MS`] y la que
/// sella en `okx_funding_slot`.
fn funding_okx_de_csv_con_fila(
    csv: &[u8],
    ahora_ms: u64,
) -> Result<(u64, f64), FundingNoPublicado> {
    let mut filas = csv
        .split(|&b| b == b'\n')
        .map(|f| f.strip_suffix(b"\r").unwrap_or(f));
    if !filas
        .next()
        .is_some_and(|c| c == FUNDING_OKX_CABECERA.as_bytes())
    {
        return Err(FundingNoPublicado::Ilegible);
    }
    if !csv.ends_with(b"\n") {
        filas.next_back();
    }
    let mut mas_reciente: Option<(u64, f64)> = None;
    for fila in filas.filter(|f| !f.is_empty()) {
        let mut c = fila.split(|&b| b == b',');
        let cuarteto = [c.next(), c.next(), c.next(), c.next()];
        let [Some(ms), Some(tasa), Some(_realizada), Some(_metodo)] = cuarteto else {
            return Err(FundingNoPublicado::Ilegible);
        };
        let (Some(fila_ms), Some(valor)) = (
            texto(ms).and_then(|v| v.parse::<u64>().ok()),
            texto(tasa).and_then(|v| v.parse::<f64>().ok()),
        ) else {
            return Err(FundingNoPublicado::Ilegible);
        };
        if !valor.is_finite() || c.next().is_some() {
            return Err(FundingNoPublicado::Ilegible);
        }
        if mas_reciente.is_none_or(|(previa_ms, _)| fila_ms > previa_ms) {
            mas_reciente = Some((fila_ms, valor));
        }
    }
    let Some((fila_ms, valor)) = mas_reciente else {
        return Err(FundingNoPublicado::SinFila);
    };
    let adelanto_ms = fila_ms.saturating_sub(ahora_ms);
    if adelanto_ms > 0 {
        return Err(FundingNoPublicado::Adelantada { adelanto_ms });
    }
    let edad_ms = ahora_ms.saturating_sub(fila_ms);
    if edad_ms > FUNDING_MAX_ANTIGUEDAD_MS {
        return Err(FundingNoPublicado::Vieja { edad_ms });
    }
    Ok((fila_ms, valor))
}

/// Una pasada del productor: lee el CSV del instrumento bajo
/// `carpeta/okx_funding` y publica la pareja de `okx_funding_slot` sólo si la
/// fila más reciente es fresca y legible. Si no, no cambia la pareja.
pub fn publicar_funding_okx(
    state: &OmniState,
    carpeta: &Path,
    ahora_ms: u64,
) -> Result<f64, FundingNoPublicado> {
    let csv = carpeta
        .join(FUNDING_OKX_SUBDIR)
        .join(format!("{FUNDING_OKX_INST_ID}.csv"));
    // shortcut: lee el CSV entero (23 KB en 2026-12); pasar a cola si crece.
    let bytes = std::fs::read(&csv).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            FundingNoPublicado::SinArchivo
        } else {
            FundingNoPublicado::Ilegible
        }
    })?;
    let (fila_ms, valor) = funding_okx_de_csv_con_fila(&bytes, ahora_ms)?;
    *state
        .okx_funding_slot
        .write()
        .unwrap_or_else(|e| e.into_inner()) = (valor.to_bits(), fila_ms);
    Ok(valor)
}

/// Reloj del proceso en milisegundos desde la época. 0 sólo si el reloj no se
/// puede leer (antes de 1970): sin reloj no se acredita frescura.
fn ms_desde_epoca() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Valor que el slot de funding de OKX sirve en `get_features`: los bits de la
/// tasa, o `0.0` (ausencia) si no son finitos, si no hay fila sellada o si la
/// fila tiene más de [`FUNDING_MAX_ANTIGUEDAD_MS`]. La ventana es la MISMA del
/// poller: el slot no inventa una frescura distinta.
fn funding_okx_en_slot(valor_bits: u64, fila_ms: u64, ahora_ms: u64) -> f64 {
    let valor = f64::from_bits(valor_bits);
    if !valor.is_finite() || fila_ms == 0 || ahora_ms == 0 {
        return 0.0;
    }
    if ahora_ms.saturating_sub(fila_ms) > FUNDING_MAX_ANTIGUEDAD_MS {
        return 0.0;
    }
    valor
}

/// Productor vivo del slot de OKX desde el CSV local (guion
/// `172_externas_diarias`). No llama a ninguna API: cada 60 s lee la fila más
/// reciente y la publica si tiene a lo sumo 9 h; si es más vieja, está
/// adelantada o no se puede leer, no publica y lo deja dicho en el registro.
pub async fn run_funding_okx_csv_poller(state: Arc<OmniState>) {
    let mut ticker = interval(Duration::from_secs(60));
    let carpeta = carpeta_externas();
    let mut publicados: u64 = 0;
    let mut fallos: u64 = 0;

    loop {
        ticker.tick().await;
        let ahora_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        match publicar_funding_okx(&state, &carpeta, ahora_ms) {
            Ok(valor) => {
                publicados += 1;
                fallos = 0;
                if publicados == 1 || publicados.is_multiple_of(60) {
                    println!(
                        "💰 [FUNDING OKX] publicado {valor} desde {}",
                        carpeta.display()
                    );
                }
            }
            Err(motivo) => {
                fallos += 1;
                if fallos == 1 || fallos.is_multiple_of(15) {
                    println!("⚠️ [FUNDING OKX] no publica ({motivo:?}); la pareja conserva su último valor");
                }
            }
        }
    }
}

/// Carpeta de la cinta externa donde los guiones de PC-Turbo dejan sus CSV
/// (`170_dvol_deribit`, `172_externas_diarias`), relativa al perfil del usuario.
pub const EXTERNAS_CINTA_SUBDIR: &str = "cinta_datos/externas";

/// Índice del CSV que alimenta `dvol_index`: el DVOL de Deribit es el de BTC. El
/// archivo intercala `ethdvol_usdc` y no debe mezclarse en el mismo slot.
pub const DVOL_INDICE: &str = "btcdvol_usdc";

/// Antigüedad máxima de la fila de DVOL que se publica.
pub const DVOL_MAX_ANTIGUEDAD_MS: u64 = 30 * 60 * 1000;

/// Por qué una pasada del productor de DVOL no publicó.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DvolNoPublicado {
    /// La carpeta o el CSV mensual no existen (todavía).
    SinArchivo,
    /// El archivo existe pero no se pudo leer (escritor con cerrojo, permisos).
    Ilegible,
    /// No hay ninguna fila completa del índice DVOL que se pueda leer.
    SinFila,
    /// La última fila del índice DVOL tiene más de `DVOL_MAX_ANTIGUEDAD_MS`.
    Vieja { edad_ms: u64 },
    /// La última fila del índice DVOL adelanta el reloj en más de `DVOL_MAX_ANTIGUEDAD_MS`.
    Adelantada { adelanto_ms: u64 },
}

/// Carpeta de la cinta externa según lo que diga el entorno: `externas` es
/// `TG_EXTERNAS_DIR` si trae algo y `perfil` el perfil del usuario.
/// shortcut: la cinta externa vive fuera de `data_root()` (apuntar TGM_DATA_DIR
/// ahí movería `data/demo` y `data/prod`); unificar cuando la cinta tenga raíz propia.
pub fn carpeta_externas_for(externas: Option<&OsStr>, perfil: Option<&OsStr>) -> PathBuf {
    if let Some(dir) = externas.filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    perfil
        .map(PathBuf::from)
        .unwrap_or_default()
        .join(EXTERNAS_CINTA_SUBDIR)
}

/// Carpeta de la cinta externa que ve este proceso.
pub fn carpeta_externas() -> PathBuf {
    carpeta_externas_for(
        std::env::var_os("TG_EXTERNAS_DIR").as_deref(),
        std::env::var_os("USERPROFILE").as_deref(),
    )
}

/// Valor de la última fila completa del índice DVOL, si está dentro de la
/// ventana de frescura.
///
/// Sólo interpreta las tres primeras columnas (`utc_ms_local,indice,valor`); la
/// cuarta no se lee. Una fila es completa cuando termina en salto de línea y
/// trae las cuatro columnas de la cabecera: la última línea sin salto es una
/// fila a medias y todavía no cuenta.
pub fn dvol_de_csv(csv: &[u8], ahora_ms: u64) -> Result<f64, DvolNoPublicado> {
    let mut filas = csv
        .split(|&b| b == b'\n')
        .map(|f| f.strip_suffix(b"\r").unwrap_or(f));
    if !csv.ends_with(b"\n") {
        filas.next_back();
    }
    let Some(ultima) = filas.rfind(|f| columnas(f).nth(1) == Some(DVOL_INDICE.as_bytes())) else {
        return Err(DvolNoPublicado::SinFila);
    };
    let mut c = columnas(ultima);
    let fila_ms = c.next().and_then(texto).and_then(|v| v.parse::<u64>().ok());
    // La segunda columna es el índice: se consume antes del valor.
    let indice = c.next();
    let valor = c.next().and_then(texto).and_then(|v| v.parse::<f64>().ok());
    let cuatro_campos = c.next().is_some() && c.next().is_none();
    let (Some(fila_ms), Some(indice), Some(valor), true) = (fila_ms, indice, valor, cuatro_campos)
    else {
        return Err(DvolNoPublicado::SinFila);
    };
    if indice != DVOL_INDICE.as_bytes() {
        return Err(DvolNoPublicado::SinFila);
    }
    if !valor.is_finite() || valor <= 0.0 {
        return Err(DvolNoPublicado::SinFila);
    }
    let edad_ms = ahora_ms.saturating_sub(fila_ms);
    let adelanto_ms = fila_ms.saturating_sub(ahora_ms);
    if edad_ms > DVOL_MAX_ANTIGUEDAD_MS {
        return Err(DvolNoPublicado::Vieja { edad_ms });
    }
    if adelanto_ms > DVOL_MAX_ANTIGUEDAD_MS {
        return Err(DvolNoPublicado::Adelantada { adelanto_ms });
    }
    Ok(valor)
}

/// El CSV mensual más nuevo del guion 170 (`deribit_dvol_AAAAMM.csv`).
fn csv_dvol_mas_reciente(carpeta: &Path) -> Option<PathBuf> {
    std::fs::read_dir(carpeta)
        .ok()?
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(es_csv_dvol_mensual)
        })
        .max()
}

/// `true` sólo para `deribit_dvol_AAAAMM.csv` con mes de 01 a 12. Un archivo
/// con el mismo prefijo y el mismo sufijo (por ejemplo `deribit_dvol_backup.csv`)
/// ordena después de cualquier mes y no debe desplazar al mensual.
fn es_csv_dvol_mensual(nombre: &str) -> bool {
    let Some(fecha) = nombre
        .strip_prefix("deribit_dvol_")
        .and_then(|r| r.strip_suffix(".csv"))
    else {
        return false;
    };
    fecha.len() == 6
        && fecha.bytes().all(|b| b.is_ascii_digit())
        && matches!(fecha[4..].parse::<u32>(), Ok(1..=12))
}

/// Una pasada del productor: lee la última fila del CSV más nuevo de `carpeta` y
/// Publica el slot solo con dato fresco y legible; ante error lo limpia a cero.
pub fn publicar_dvol(
    state: &OmniState,
    carpeta: &Path,
    ahora_ms: u64,
) -> Result<f64, DvolNoPublicado> {
    let resultado = (|| -> Result<f64, DvolNoPublicado> {
        let Some(csv) = csv_dvol_mas_reciente(carpeta) else {
            return Err(DvolNoPublicado::SinArchivo);
        };
        // shortcut: lee el CSV mensual entero (1.9 MB en 202611); pasar a cola si crece.
        let bytes = std::fs::read(&csv).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                DvolNoPublicado::SinArchivo
            } else {
                DvolNoPublicado::Ilegible
            }
        })?;
        dvol_de_csv(&bytes, ahora_ms)
    })();

    match resultado {
        Ok(valor) => {
            state.dvol_index.store(valor.to_bits(), Ordering::Relaxed);
            Ok(valor)
        }
        Err(error) => {
            state.dvol_index.store(0.0_f64.to_bits(), Ordering::Relaxed);
            Err(error)
        }
    }
}

/// Productor vivo de `dvol_index` desde el CSV local de Deribit (guion 170). No
/// consulta API externa: cada 60 s lee la fila mas reciente del indice.
/// Si no hay dato fresco, limpia el slot y registra el fallo.
pub async fn run_dvol_csv_poller(state: Arc<OmniState>) {
    let mut ticker = interval(Duration::from_secs(60));
    let carpeta = carpeta_externas();
    let mut publicados: u64 = 0;
    let mut fallos: u64 = 0;

    loop {
        ticker.tick().await;
        let ahora_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        match publicar_dvol(&state, &carpeta, ahora_ms) {
            Ok(valor) => {
                publicados += 1;
                fallos = 0;
                if publicados == 1 || publicados.is_multiple_of(60) {
                    println!("📊 [DVOL] publicado {valor:.2} desde {}", carpeta.display());
                }
            }
            Err(motivo) => {
                fallos += 1;
                if fallos == 1 || fallos.is_multiple_of(15) {
                    println!("[DVOL] no publica ({motivo:?}); el slot vuelve a cero");
                }
            }
        }
    }
}

pub struct OmniDataHub {
    pub omni_state: Arc<OmniState>,
}

impl Default for OmniDataHub {
    fn default() -> Self {
        Self::new()
    }
}

impl OmniDataHub {
    pub fn new() -> Self {
        Self {
            omni_state: Arc::new(OmniState::new()),
        }
    }

    /// Via LEGACY: los pasos 3 y 4 (macro REST y sentimiento) siguen por los wrappers heredados
    /// [`run_macro_rest_poller`] y [`run_sentiment_onchain_poller`], que leen el venue de
    /// `USE_TESTNET`. Solo el host con perfil sellado usa las variantes `_en` con el venue del
    /// contexto del perfil.
    #[allow(deprecated)]
    pub fn start_feeds(&self, target_symbol: String) {
        let state = Arc::clone(&self.omni_state);
        let symbol = target_symbol.clone();

        // 1. Supervisor Bybit WS con auto-reconexión
        {
            let state = Arc::clone(&state);
            let sym = symbol.clone();
            tokio::spawn(async move {
                let mut backoff = 1u64;
                loop {
                    run_bybit_ws(Arc::clone(&state), sym.clone()).await;
                    println!(
                        "⚠️ [OMNI MULTIPLEXER] Bybit WS reconectando en {}s...",
                        backoff
                    );
                    tokio::time::sleep(Duration::from_secs(backoff)).await;
                    backoff = (backoff * 2).min(30);
                }
            });
        }

        // 2. Supervisor OKX WS con auto-reconexión
        {
            let state = Arc::clone(&state);
            let sym = symbol.clone();
            tokio::spawn(async move {
                let mut backoff = 1u64;
                loop {
                    run_okx_ws(Arc::clone(&state), sym.clone()).await;
                    println!(
                        "⚠️ [OMNI MULTIPLEXER] OKX WS reconectando en {}s...",
                        backoff
                    );
                    tokio::time::sleep(Duration::from_secs(backoff)).await;
                    backoff = (backoff * 2).min(30);
                }
            });
        }

        // 3. Supervisor Macro REST Poller
        {
            let state = Arc::clone(&state);
            tokio::spawn(async move {
                let mut backoff = 5u64;
                loop {
                    run_macro_rest_poller(Arc::clone(&state)).await;
                    println!(
                        "⚠️ [OMNI MULTIPLEXER] Macro REST Poller reiniciando en {}s...",
                        backoff
                    );
                    tokio::time::sleep(Duration::from_secs(backoff)).await;
                    backoff = (backoff * 2).min(60);
                }
            });
        }

        // 4. Supervisor Sentiment Onchain Poller
        {
            let state = Arc::clone(&state);
            tokio::spawn(async move {
                let mut backoff = 5u64;
                loop {
                    run_sentiment_onchain_poller(Arc::clone(&state)).await;
                    println!(
                        "⚠️ [OMNI MULTIPLEXER] Sentiment Poller reiniciando en {}s...",
                        backoff
                    );
                    tokio::time::sleep(Duration::from_secs(backoff)).await;
                    backoff = (backoff * 2).min(60);
                }
            });
        }

        // 5. Supervisor World Bank Poller
        {
            let state = Arc::clone(&state);
            tokio::spawn(async move {
                let mut backoff = 30u64;
                loop {
                    run_world_bank_poller(Arc::clone(&state)).await;
                    println!(
                        "⚠️ [OMNI MULTIPLEXER] World Bank Poller reiniciando en {}s...",
                        backoff
                    );
                    tokio::time::sleep(Duration::from_secs(backoff)).await;
                    backoff = (backoff * 2).min(300);
                }
            });
        }

        // 6. Lakehouse Telemetry MMap
        {
            let state = Arc::clone(&state);
            tokio::spawn(async move {
                spawn_lakehouse_telemetry(state).await;
            });
        }
    }
}

/// FASE 8 & 11: Data Lakehouse (Tensor Persistence)
/// Zero-Copy MMap Implementation.
/// Evita la latencia I/O bloqueante de Windows y escribe los tensores directamente a RAM mapeada.
pub async fn spawn_lakehouse_telemetry(state: Arc<OmniState>) {
    use memmap2::MmapOptions;
    use std::fs::OpenOptions;

    let path = "data/lakehouse";
    if std::fs::metadata(path).is_err() {
        std::fs::create_dir_all(path).unwrap_or_default();
    }

    // Allocate a 1GB file for continuous tensor dumps (approx 2.3 million ticks)
    let file_path = "data/lakehouse/omni_telemetry_mmap.bin";
    let file = match OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(file_path)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!(
                "⚠️ [LAKEHOUSE] No se pudo abrir omni_telemetry_mmap.bin: {}",
                e
            );
            return;
        }
    };

    if file.metadata().map(|m| m.len()).unwrap_or(0) < 1024 * 1024 * 1024 {
        let _ = file.set_len(1024 * 1024 * 1024); // 1GB
    }

    let mut mmap = match unsafe { MmapOptions::new().map_mut(&file) } {
        Ok(m) => m,
        Err(e) => {
            eprintln!(
                "⚠️ [LAKEHOUSE] No se pudo mapear memoria para lakehouse: {}",
                e
            );
            return;
        }
    };
    let mut offset = 0usize;
    let tensor_size = 8 + 54 * 8; // Timestamp (u64) + 54 f64 features

    let mut ticker = interval(Duration::from_millis(250));
    let mut last_features = [0.0; 54];
    let mut last_flush_time = std::time::Instant::now();

    loop {
        ticker.tick().await;

        let features = state.get_features();
        let mut max_delta = 0.0f64;
        for i in 0..54 {
            let diff = (features[i] - last_features[i]).abs();
            if diff > max_delta {
                max_delta = diff;
            }
        }

        // FASE 8: Only flush if tensor changed significantly (delta > 1e-6) or 5-second heartbeat
        let should_flush = max_delta > 1e-6 || last_flush_time.elapsed().as_secs() >= 5;
        if !should_flush {
            continue;
        }

        last_features = features;
        last_flush_time = std::time::Instant::now();

        if offset + tensor_size > mmap.len() {
            // Buffer full. Rotate circular pointer in mmap region
            offset = 0;
        }

        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        mmap[offset..offset + 8].copy_from_slice(&timestamp.to_le_bytes());
        offset += 8;

        for f in features.iter() {
            mmap[offset..offset + 8].copy_from_slice(&f.to_bits().to_le_bytes());
            offset += 8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_omni_state_initial_features_count_and_finiteness() {
        let state = OmniState::new();
        let feats = state.get_features();
        assert_eq!(feats.len(), 54);
        for (idx, &f) in feats.iter().enumerate() {
            assert!(f.is_finite(), "Feature {} debe ser finita", idx);
        }
    }

    #[test]
    fn el_host_no_renueva_la_financiacion_al_leer_la_cache() {
        let host: String = include_str!("../../../src/bin/god_engine.rs")
            .split_whitespace()
            .collect();
        assert!(
            !host.contains("coin.publish_funding_next(*f,now_ms)"),
            "tras releer a 360000 ms, la tasa de 360001 ms parecería tener solo 1 ms"
        );
        assert!(host.contains("arena_oi.publicar_financiacion(&syms_oi,&tasas,"));
    }

    #[test]
    fn financiacion_sin_fuente_caduca_a_los_360001_ms_aunque_se_relea() {
        let estado = OmniState::new();
        let arena = quantum_arena::GlobalArena::build_in_own_stack(1_000.0);
        let monedas = [("BTCUSDT".to_string(), 0)];
        let moneda = &arena.coins[0];
        let descargar = |hora| {
            estado
                .funding_by_symbol
                .write()
                .unwrap()
                .insert("BTCUSDT".into(), (0.0005, hora));
        };
        let leer = |ahora| {
            arena.publicar_financiacion(&monedas, &estado.funding_by_symbol.read().unwrap(), ahora);
        };
        descargar(AHORA_MS);
        for edad in [1, 120_000, 240_000, 360_000, 360_001, 480_000] {
            let ahora = AHORA_MS + edad;
            leer(ahora);
            assert_eq!(
                moneda.funding_next_at(ahora),
                (edad <= 360_000).then_some(0.0005)
            );
        }
        assert_eq!(
            moneda.expected_funding_cost(true, 3_600_000.0, AHORA_MS + 360_001),
            0.0
        );
        let registro = arena
            .registry
            .get_scoped("BTCUSDT", "funding_rate", "prueba")
            .unwrap();
        assert_eq!(registro.get_timestamp(), AHORA_MS as i64);
        descargar(AHORA_MS + 500_000); // una descarga nueva puede repetir el importe
        leer(AHORA_MS + 510_000);
        assert_eq!(moneda.funding_next_at(AHORA_MS + 499_999), None);
        assert_eq!(moneda.funding_next_at(AHORA_MS + 860_000), Some(0.0005));
        assert_eq!(moneda.funding_next_at(AHORA_MS + 860_001), None);
    }

    #[test]
    fn financiacion_global_no_conserva_una_descarga_vencida() {
        let estado = OmniState::new();
        *estado.agg_funding_rate.write().unwrap() = (0.01, ms_desde_epoca() - 360_001);
        assert_eq!(estado.get_features()[11], 0.0);
    }

    #[test]
    fn multitud_prioriza_posiciones_incluso_fuera_del_roster() {
        let estado = OmniState::new();
        estado
            .roster
            .set(vec!["ZZZ".into(), "AAA".into(), "BBB".into()])
            .unwrap();
        estado.actualizar_posiciones(["ZZZ", "XXX", "XXX"].into_iter());
        estado
            .funding_by_symbol
            .write()
            .unwrap()
            .insert("AAA".into(), (0.0, AHORA_MS));
        assert_eq!(simbolos_de_multitud(&estado), ["XXX", "ZZZ", "AAA", "BBB"]);
        estado.actualizar_posiciones(["BBB"].into_iter());
        assert_eq!(simbolos_de_multitud(&estado), ["BBB", "AAA", "ZZZ"]);
    }

    #[test]
    fn multitud_mismas_treinta_al_invertir_los_tres_grupos() {
        let elegir = |invertir| {
            let estado = OmniState::new();
            let grupo = |letra, n| {
                let mut v: Vec<_> = (0..n).map(|i| format!("{letra}{i:02}")).collect();
                if invertir {
                    v.reverse();
                }
                v
            };
            estado.roster.set(grupo('Y', 12)).unwrap();
            estado.actualizar_posiciones(grupo('Z', 8).iter().map(String::as_str));
            estado
                .funding_by_symbol
                .write()
                .unwrap()
                .extend(grupo('A', 50).into_iter().map(|s| (s, (0.0, AHORA_MS))));
            simbolos_de_multitud(&estado)
        };
        let seleccion = elegir(false);
        assert_eq!(seleccion, elegir(true));
        assert_eq!(seleccion.len(), 30);
        assert_eq!(
            (
                &seleccion[0][..],
                &seleccion[8][..],
                &seleccion[20][..],
                &seleccion[29][..]
            ),
            ("Z00", "Y00", "A00", "A09")
        );
    }

    /// El mapa de funding tiene todo el mercado: no sirve para saber qué se opera.
    #[test]
    fn la_multitud_se_pide_para_el_roster() {
        let state = OmniState::new();
        {
            let mut m = state.funding_by_symbol.write().unwrap();
            m.extend((0..600).map(|i| (format!("OTRA{i}USDT"), (0.0001, AHORA_MS))));
        }
        assert_eq!(simbolos_de_multitud(&state).len(), 30);
        let roster: Vec<String> = ["BTCUSDT", "SOLUSDT"].map(String::from).into();
        state.roster.set(roster.clone()).unwrap();
        assert!(simbolos_de_multitud(&state).starts_with(&roster));

        let grande = OmniState::new();
        let muchos = (0..45).map(|i| format!("M{i}USDT")).collect();
        grande.roster.set(muchos).unwrap();
        assert_eq!(
            simbolos_de_multitud(&grande).len(),
            30,
            "no sube el ritmo de peticiones"
        );
    }

    #[test]
    fn test_omni_state_macro_staleness_flag() {
        let state = OmniState::new();
        assert_eq!(state.macro_last_success_ms.load(Ordering::Relaxed), 0);
        assert_eq!(state.macro_staleness_ms(1700000000000), u64::MAX);
        assert!(!state.is_macro_fresh(1700000000000, 60_000));

        state
            .macro_last_success_ms
            .store(1700000000000, Ordering::Relaxed);
        assert_eq!(
            state.macro_last_success_ms.load(Ordering::Relaxed),
            1700000000000
        );
        assert_eq!(state.macro_staleness_ms(1700000005000), 5000);
        assert!(state.is_macro_fresh(1700000005000, 10_000));
        assert!(!state.is_macro_fresh(1700000005000, 2_000));
    }

    // Series diarias lentas: la guarda de frescura decide con los bits del
    // átomo, no con floats, para no depender de una comparación aproximada.
    const AHORA_MS: u64 = 1_790_000_000_000;
    const DIA_MS: u64 = 86_400_000;

    #[test]
    fn serie_diaria_fresca_publica() {
        let slot = AtomicU64::new(4.2_f64.to_bits());
        let publico = publicar_serie_diaria(&slot, Some((AHORA_MS - DIA_MS, 5.014)), AHORA_MS);
        assert!(publico);
        assert_eq!(slot.load(Ordering::Relaxed), 5.014_f64.to_bits());
    }

    #[test]
    fn serie_diaria_vieja_no_publica() {
        // Serie detenida: su última barra tiene 6 días, más que la ventana de 5.
        let slot = AtomicU64::new(4.2_f64.to_bits());
        let publico = publicar_serie_diaria(&slot, Some((AHORA_MS - 6 * DIA_MS, 9.876)), AHORA_MS);
        assert!(!publico);
        assert_eq!(slot.load(Ordering::Relaxed), 0.0_f64.to_bits());
    }

    #[test]
    fn serie_diaria_ausente_no_rompe() {
        let slot = AtomicU64::new(80.0_f64.to_bits());
        let publico = publicar_serie_diaria(&slot, None, AHORA_MS);
        assert!(!publico);
        assert_eq!(slot.load(Ordering::Relaxed), 0.0_f64.to_bits());
    }

    #[test]
    fn serie_diaria_ausencia_limpia_publicacion_previa() {
        let state = OmniState::new();
        assert!(publicar_serie_diaria(
            &state.us10y,
            Some((AHORA_MS - DIA_MS, 4.2)),
            AHORA_MS
        ));
        assert!(publicar_serie_diaria(
            &state.oil_wti,
            Some((AHORA_MS - DIA_MS, 80.0)),
            AHORA_MS
        ));
        let publicadas = state.get_features();
        assert_eq!(publicadas[25].to_bits(), 4.2_f64.to_bits());
        assert_eq!(publicadas[27].to_bits(), 80.0_f64.to_bits());
        assert!(!publicar_serie_diaria(&state.us10y, None, AHORA_MS));
        assert!(!publicar_serie_diaria(&state.oil_wti, None, AHORA_MS));
        assert_eq!(state.us10y.load(Ordering::Relaxed), 0.0_f64.to_bits());
        assert_eq!(state.oil_wti.load(Ordering::Relaxed), 0.0_f64.to_bits());
        let ausentes = state.get_features();
        assert_eq!(ausentes[25].to_bits(), 0.0_f64.to_bits());
        assert_eq!(ausentes[27].to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn serie_diaria_limite_de_cinco_dias() {
        let justo = AtomicU64::new(0.0_f64.to_bits());
        assert!(publicar_serie_diaria(
            &justo,
            Some((AHORA_MS - 5 * DIA_MS, 82.13)),
            AHORA_MS
        ));
        assert_eq!(justo.load(Ordering::Relaxed), 82.13_f64.to_bits());

        let pasado = AtomicU64::new(0.0_f64.to_bits());
        assert!(!publicar_serie_diaria(
            &pasado,
            Some((AHORA_MS - 5 * DIA_MS - 1, 82.13)),
            AHORA_MS
        ));
        assert_eq!(pasado.load(Ordering::Relaxed), 0.0_f64.to_bits());
    }

    #[test]
    fn serie_diaria_adelantada_no_publica() {
        // Reloj del origen por delante: sin la guarda, la resta daría vuelta.
        let slot = AtomicU64::new(4.2_f64.to_bits());
        assert!(!publicar_serie_diaria(
            &slot,
            Some((AHORA_MS + 1, 5.014)),
            AHORA_MS
        ));
        assert_eq!(slot.load(Ordering::Relaxed), 0.0_f64.to_bits());
    }

    #[test]
    fn serie_diaria_no_positiva_no_publica() {
        for valor in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            let slot = AtomicU64::new(80.0_f64.to_bits());
            assert!(
                !publicar_serie_diaria(&slot, Some((AHORA_MS - DIA_MS, valor)), AHORA_MS),
                "valor {valor} no debe publicarse"
            );
            assert_eq!(slot.load(Ordering::Relaxed), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn series_diarias_lentas_apuntan_a_us10y_y_oil_wti() {
        let state = OmniState::new();
        // Valores distintos por serie: un mapa cruzado se detecta.
        state.us10y.store(1.11_f64.to_bits(), Ordering::Relaxed);
        state.oil_wti.store(2.22_f64.to_bits(), Ordering::Relaxed);
        let series = series_diarias_lentas(&state);
        assert_eq!(series.len(), 2);
        assert_eq!(series[0].0, "^TNX");
        assert_eq!(series[0].1.load(Ordering::Relaxed), 1.11_f64.to_bits());
        assert_eq!(series[1].0, "CL=F");
        assert_eq!(series[1].1.load(Ordering::Relaxed), 2.22_f64.to_bits());
        assert_eq!(
            state.fed_interest_rate.load(Ordering::Relaxed),
            5.5_f64.to_bits(),
            "la tasa Fed sigue sin productor"
        );
    }

    #[test]
    fn poller_series_lentas_cada_15_ciclos() {
        assert_eq!(SERIE_LENTA_CADA_CICLOS, 15);
        // Con el intervalo de 60 s del poller: el primer ciclo y luego cada
        // 15 ciclos (15 minutos); ninguno de los 14 intermedios.
        let lentos: Vec<u64> = (0..46).filter(|c| ciclo_de_serie_lenta(*c)).collect();
        assert_eq!(lentos, [0u64, 15, 30, 45]);
    }

    #[test]
    fn poller_series_lentas_mismo_host_yahoo() {
        const HOST_YAHOO: &str = "https://query1.finance.yahoo.com/v8/finance/chart/";
        let state = OmniState::new();
        for (simbolo, _) in series_diarias_lentas(&state) {
            let url = url_chart_yahoo(simbolo);
            assert!(url.starts_with(HOST_YAHOO), "{url}");
            let cola = format!("{simbolo}?range=5d&interval=1d");
            assert!(url.ends_with(&cola), "{url}");
        }
        // Las series rápidas arman su URL con la misma función: un solo host.
        for rapida in ["^VIX", "^GSPC", "^IXIC", "DX-Y.NYB"] {
            assert!(url_chart_yahoo(rapida).starts_with(HOST_YAHOO));
        }
    }

    #[test]
    fn series_lentas_arrancan_ausentes_para_el_tensor() {
        // Sin publicación el vector lleva 0.0 en omni[25] y omni[27]: el tensor
        // lee esos dos slots y un literal plausible (4.2, 80.0) contaminaría la
        // inferencia mientras Yahoo no responda (C-02).
        let state = OmniState::new();
        let omni = state.get_features();
        assert_eq!(omni[25].to_bits(), 0.0f64.to_bits());
        assert_eq!(omni[27].to_bits(), 0.0f64.to_bits());
    }
    mod dvol_funding_tests {
        use super::*;

        /// CSV de funding de OKX como lo escribe el guion 172: cabecera y filas.
        fn csv_funding_okx(filas: &str) -> String {
            format!("{FUNDING_OKX_CABECERA}\r\n{filas}")
        }

        /// Carpeta temporal propia de la prueba, con el CSV de funding ya escrito.
        struct CsvFundingOkx(PathBuf);

        impl CsvFundingOkx {
            fn nueva(prueba: &str, filas: &str) -> Self {
                let dir = std::env::temp_dir()
                    .join(format!("tg_funding_okx_{}_{prueba}", std::process::id()));
                std::fs::create_dir_all(dir.join(FUNDING_OKX_SUBDIR)).expect("carpeta temporal");
                std::fs::write(
                    dir.join(FUNDING_OKX_SUBDIR)
                        .join(format!("{FUNDING_OKX_INST_ID}.csv")),
                    csv_funding_okx(filas),
                )
                .expect("csv de prueba");
                Self(dir)
            }
        }

        impl Drop for CsvFundingOkx {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        /// Fila del CSV de funding de OKX con CRLF, como las escribe el guion 172.
        /// La tercera columna (`realized_rate`) lleva OTRO valor: en el CSV real es
        /// igual a `funding_rate`, así que sólo así se detecta leer la columna
        /// equivocada.
        fn fila_funding_okx(fila_ms: u64, tasa: &str) -> String {
            format!("{fila_ms},{tasa},9.8765432109,current_period\r\n")
        }

        #[test]
        fn funding_okx_fila_fresca_publica() {
            // Forma real del archivo: bloques de tres filas en orden descendente,
            // así que la fila más reciente NO es la última línea del CSV.
            let filas = fila_funding_okx(AHORA_MS - 26 * 3_600_000, "0.0000157136352002")
                + &fila_funding_okx(AHORA_MS - 27 * 3_600_000, "0.0000291336015472")
                + &fila_funding_okx(AHORA_MS - 28 * 3_600_000, "0.0000129728568923")
                + &fila_funding_okx(AHORA_MS - 3 * 3_600_000, "-0.0001071829808715")
                + &fila_funding_okx(AHORA_MS - 11 * 3_600_000, "0.0000157136352002")
                + &fila_funding_okx(AHORA_MS - 19 * 3_600_000, "-0.0000546715101211");
            let csv = CsvFundingOkx::nueva("fresca", &filas);
            let state = OmniState::new();
            assert_eq!(
                publicar_funding_okx(&state, &csv.0, AHORA_MS),
                Ok(-0.0001071829808715)
            );
            assert_eq!(
                state.okx_funding_slot.read().unwrap().0,
                (-0.0001071829808715_f64).to_bits()
            );
        }

        #[test]
        fn funding_okx_fila_vieja_no_publica() {
            let filas = fila_funding_okx(AHORA_MS - FUNDING_MAX_ANTIGUEDAD_MS - 1, "0.0001");
            let csv = CsvFundingOkx::nueva("vieja", &filas);
            let state = OmniState::new();
            assert_eq!(
                publicar_funding_okx(&state, &csv.0, AHORA_MS),
                Err(FundingNoPublicado::Vieja {
                    edad_ms: FUNDING_MAX_ANTIGUEDAD_MS + 1
                })
            );
            assert!(
                f64::from_bits(state.okx_funding_slot.read().unwrap().0).is_nan(),
                "la pareja sigue sin publicar"
            );
            // Límite aplicable: 9 h exactas todavía publica; un milisegundo más, no.
            let limite = AHORA_MS - FUNDING_MAX_ANTIGUEDAD_MS;
            assert_eq!(
                funding_okx_de_csv(
                    csv_funding_okx(&fila_funding_okx(limite, "0.0001")).as_bytes(),
                    AHORA_MS
                ),
                Ok(0.0001)
            );
            assert_eq!(
                funding_okx_de_csv(
                    csv_funding_okx(&fila_funding_okx(limite - 1, "0.0001")).as_bytes(),
                    AHORA_MS
                ),
                Err(FundingNoPublicado::Vieja {
                    edad_ms: FUNDING_MAX_ANTIGUEDAD_MS + 1
                })
            );
        }

        #[test]
        fn funding_okx_archivo_ausente_no_rompe() {
            let state = OmniState::new();
            let vacia =
                std::env::temp_dir().join(format!("tg_funding_okx_{}_ausente", std::process::id()));
            std::fs::create_dir_all(&vacia).expect("carpeta temporal");
            // Carpeta de la cinta sin la subcarpeta okx_funding, y ruta inexistente.
            assert_eq!(
                publicar_funding_okx(&state, &vacia, AHORA_MS),
                Err(FundingNoPublicado::SinArchivo)
            );
            assert_eq!(
                publicar_funding_okx(&state, &vacia.join("no_existe"), AHORA_MS),
                Err(FundingNoPublicado::SinArchivo)
            );
            let _ = std::fs::remove_dir_all(&vacia);
            assert!(f64::from_bits(state.okx_funding_slot.read().unwrap().0).is_nan());
        }

        #[test]
        fn funding_okx_fila_adelantada_no_publica() {
            let csv = CsvFundingOkx::nueva("adelantada", &fila_funding_okx(AHORA_MS + 1, "0.0001"));
            let state = OmniState::new();
            assert_eq!(
                publicar_funding_okx(&state, &csv.0, AHORA_MS),
                Err(FundingNoPublicado::Adelantada { adelanto_ms: 1 })
            );
            assert!(f64::from_bits(state.okx_funding_slot.read().unwrap().0).is_nan());
            // Límite aplicable: una fila que vence justo ahora todavía publica.
            assert_eq!(
                funding_okx_de_csv(
                    csv_funding_okx(&fila_funding_okx(AHORA_MS, "0.0001")).as_bytes(),
                    AHORA_MS
                ),
                Ok(0.0001)
            );
        }

        #[test]
        fn funding_okx_fila_ilegible_no_publica() {
            let casos = [
                ("tasa_no_numerica", fila_funding_okx(AHORA_MS, "n/a")),
                ("tasa_nan", fila_funding_okx(AHORA_MS, "NaN")),
                ("tasa_inf", fila_funding_okx(AHORA_MS, "inf")),
                (
                    "tiempo_no_numerico",
                    "ayer,0.0001,0.0001,current_period\r\n".to_string(),
                ),
                (
                    "tres_columnas",
                    format!("{AHORA_MS},0.0001,current_period\r\n"),
                ),
                (
                    "cinco_columnas",
                    format!("{AHORA_MS},0.0001,0.0001,current_period,0\r\n"),
                ),
            ];
            for (nombre, filas) in casos {
                let csv = CsvFundingOkx::nueva(nombre, &filas);
                let state = OmniState::new();
                assert_eq!(
                    publicar_funding_okx(&state, &csv.0, AHORA_MS),
                    Err(FundingNoPublicado::Ilegible),
                    "{nombre}"
                );
                assert!(
                    f64::from_bits(state.okx_funding_slot.read().unwrap().0).is_nan(),
                    "{nombre}"
                );
            }
            // Sólo cabecera: no hay fila que publicar.
            let csv = CsvFundingOkx::nueva("solo_cabecera", "");
            assert_eq!(
                publicar_funding_okx(&OmniState::new(), &csv.0, AHORA_MS),
                Err(FundingNoPublicado::SinFila)
            );
            // Cabecera distinta de la del guion 172: no se interpreta el archivo.
            let otro_esquema = format!(
                "utc_ms,rate,realized,metodo\r\n{}",
                fila_funding_okx(AHORA_MS, "0.0001")
            );
            assert_eq!(
                funding_okx_de_csv(otro_esquema.as_bytes(), AHORA_MS),
                Err(FundingNoPublicado::Ilegible)
            );
            // La fila más reciente es ilegible aunque haya una anterior sana: no se
            // cae a la anterior.
            let dudosa =
                fila_funding_okx(AHORA_MS - 60_000, "0.0001") + &fila_funding_okx(AHORA_MS, "n/a");
            assert_eq!(
                funding_okx_de_csv(csv_funding_okx(&dudosa).as_bytes(), AHORA_MS),
                Err(FundingNoPublicado::Ilegible)
            );
            // Última fila a medias (el escritor no cerró la línea): todavía no es
            // fila y vale la completa anterior.
            let a_medias =
                fila_funding_okx(AHORA_MS - 60_000, "0.0001") + &format!("{},0.0002", AHORA_MS);
            assert_eq!(
                funding_okx_de_csv(csv_funding_okx(&a_medias).as_bytes(), AHORA_MS),
                Ok(0.0001)
            );
        }

        #[test]
        fn funding_okx_solo_lee_el_csv_del_instrumento() {
            let filas = fila_funding_okx(AHORA_MS - FUNDING_MAX_ANTIGUEDAD_MS - 1, "0.0001");
            let csv = CsvFundingOkx::nueva("instrumento", &filas);
            std::fs::write(
                csv.0.join(FUNDING_OKX_SUBDIR).join("ETH-USDT-SWAP.csv"),
                csv_funding_okx(&fila_funding_okx(AHORA_MS, "0.0009")),
            )
            .expect("csv de otro instrumento");
            assert_eq!(
                publicar_funding_okx(&OmniState::new(), &csv.0, AHORA_MS),
                Err(FundingNoPublicado::Vieja {
                    edad_ms: FUNDING_MAX_ANTIGUEDAD_MS + 1
                })
            );
        }

        /// El funding de OKX llega al slot 13 de `get_features` sólo con la
        /// fila fresca: sin fila, vieja o no finita el slot sirve 0.0 y los
        /// otros 53 slots no cambian.
        #[test]
        fn funding_okx_llega_al_slot_13_solo_con_fila_fresca() {
            const SLOT: usize = 13;
            let state = OmniState::new();
            let base = state.get_features();
            assert_eq!(
                base[SLOT].to_bits(),
                0.0_f64.to_bits(),
                "sin fila el slot es 0.0"
            );

            // El productor sella la hora de la FILA, no la del sondeo.
            let fila_ms = AHORA_MS - 3 * 3_600_000;
            let tasa = -0.0001071829808715_f64;
            let csv = CsvFundingOkx::nueva(
                "slot_fresco",
                &fila_funding_okx(fila_ms, "-0.0001071829808715"),
            );
            assert_eq!(publicar_funding_okx(&state, &csv.0, AHORA_MS), Ok(tasa));
            assert_eq!(
                state.okx_funding_slot.read().unwrap().1,
                fila_ms,
                "el sello es la hora de la fila"
            );

            // Fresco: una fila de hace 3 h está dentro de la ventana del poller.
            let ahora = ms_desde_epoca();
            assert!(ahora > 0, "reloj del proceso");
            assert_eq!(
                funding_okx_en_slot(tasa.to_bits(), ahora - 3 * 3_600_000, ahora).to_bits(),
                tasa.to_bits(),
                "con dato fresco el slot lo trae"
            );
            // Viejo: un milisegundo más que la ventana del poller: 0.0.
            assert_eq!(
                funding_okx_en_slot(tasa.to_bits(), ahora - FUNDING_MAX_ANTIGUEDAD_MS - 1, ahora)
                    .to_bits(),
                0.0_f64.to_bits(),
                "viejo: 0.0"
            );
            // Borde: la ventana es la misma del poller, inclusive.
            assert_eq!(
                funding_okx_en_slot(tasa.to_bits(), ahora - FUNDING_MAX_ANTIGUEDAD_MS, ahora)
                    .to_bits(),
                tasa.to_bits(),
                "el límite se sirve"
            );
            // Sin sello y no finito: ausencia, no un cero con forma de dato.
            assert_eq!(
                funding_okx_en_slot(tasa.to_bits(), 0, ahora).to_bits(),
                0.0_f64.to_bits()
            );
            assert_eq!(
                funding_okx_en_slot(f64::NAN.to_bits(), ahora, ahora).to_bits(),
                0.0_f64.to_bits()
            );

            // En el vector: con sello fresco sólo cambia el slot 13.
            let tasa_bits = state.okx_funding_slot.read().unwrap().0;
            *state.okx_funding_slot.write().unwrap() = (tasa_bits, ms_desde_epoca());
            let con_fila = state.get_features();
            assert_eq!(con_fila[SLOT].to_bits(), tasa.to_bits());
            let distintos: Vec<usize> = (0..con_fila.len())
                .filter(|&i| con_fila[i].to_bits() != base[i].to_bits())
                .collect();
            assert_eq!(distintos, vec![SLOT], "sólo el slot de funding cambia");
        }

        #[test]
        fn get_features_never_serves_expired_rate_with_fresh_seal() {
            const SLOT: usize = 13;
            const ITERATIONS: usize = 10_000;
            let ahora_ms = ms_desde_epoca();
            let fila_vencida_ms = ahora_ms.saturating_sub(FUNDING_MAX_ANTIGUEDAD_MS + 1);
            assert!(fila_vencida_ms > 0, "reloj del proceso");
            let tasa_vencida = -0.0007_f64;
            let tasa_fresca = -0.0002_f64;
            let fila_fresca_ms = ahora_ms;
            let state = Arc::new(OmniState::new());
            *state.okx_funding_slot.write().unwrap() = (tasa_vencida.to_bits(), fila_vencida_ms);
            let csv = CsvFundingOkx::nueva(
                "intercalado_concurrente",
                &fila_funding_okx(fila_fresca_ms, "-0.0002"),
            );
            let inicio = Arc::new(std::sync::Barrier::new(3));
            let primera_lectura = Arc::new(std::sync::Barrier::new(2));
            let lecturas = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let (terminado, lector_terminado) = std::sync::mpsc::channel();

            let lector_state = Arc::clone(&state);
            let lector_inicio = Arc::clone(&inicio);
            let lector_primera_lectura = Arc::clone(&primera_lectura);
            let lector_lecturas = Arc::clone(&lecturas);
            let lector = std::thread::spawn(move || {
                lector_inicio.wait();
                assert_eq!(
                    lector_state.get_features()[SLOT].to_bits(),
                    0.0_f64.to_bits()
                );
                lector_primera_lectura.wait();
                while matches!(
                    lector_terminado.try_recv(),
                    Err(std::sync::mpsc::TryRecvError::Empty)
                ) {
                    let tasa = lector_state.get_features()[SLOT];
                    lector_lecturas.fetch_add(1, Ordering::Relaxed);
                    assert!(
                        tasa.to_bits() == 0.0_f64.to_bits()
                            || tasa.to_bits() == tasa_fresca.to_bits(),
                        "tasa vencida servida con sello fresco: {tasa}"
                    );
                }
            });

            let escritor_state = Arc::clone(&state);
            let escritor_inicio = Arc::clone(&inicio);
            let escritor_primera_lectura = Arc::clone(&primera_lectura);
            let ruta_csv = csv.0.clone();
            let escritor = std::thread::spawn(move || {
                escritor_inicio.wait();
                escritor_primera_lectura.wait();
                for _ in 0..ITERATIONS {
                    *escritor_state.okx_funding_slot.write().unwrap() =
                        (tasa_vencida.to_bits(), fila_vencida_ms);
                    std::thread::yield_now();
                    assert_eq!(
                        publicar_funding_okx(&escritor_state, &ruta_csv, ahora_ms),
                        Ok(tasa_fresca)
                    );
                }
                terminado.send(()).expect("lector de terminación");
            });

            inicio.wait();
            let resultado_escritor = escritor.join();
            let resultado_lector = lector.join();
            resultado_escritor.expect("publicador se une");
            resultado_lector.expect("lector se une");
            assert!(
                lecturas.load(Ordering::Relaxed) > 0,
                "el lector observa publicaciones"
            );
        }

        /// Carpeta temporal propia de la prueba, con un CSV mensual ya escrito.
        struct CsvDvol(PathBuf);

        impl CsvDvol {
            fn nueva(prueba: &str, filas: &str) -> Self {
                let dir =
                    std::env::temp_dir().join(format!("tg_dvol_{}_{prueba}", std::process::id()));
                std::fs::create_dir_all(&dir).expect("carpeta temporal de la prueba");
                let cabecera = "utc_ms_local,indice,valor,utc_ms_respuesta\r\n";
                std::fs::write(
                    dir.join("deribit_dvol_202612.csv"),
                    cabecera.to_string() + filas,
                )
                .expect("csv de prueba");
                Self(dir)
            }
        }

        impl Drop for CsvDvol {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        const AHORA_MS: u64 = 1_700_000_000_000;

        /// Fila del índice DVOL con CRLF, como las escribe el guion 170.
        fn fila_dvol(fila_ms: u64, valor: &str) -> String {
            format!("{fila_ms},{DVOL_INDICE},{valor},0\r\n")
        }

        #[test]
        fn dvol_fila_fresca_publica() {
            // La última fila del archivo es de ETH: el slot toma la última de BTC.
            let filas = fila_dvol(AHORA_MS - 60_000, "88.27")
                + &format!("{},ethdvol_usdc,86.23,0\r\n", AHORA_MS - 59_000);
            let csv = CsvDvol::nueva("fresca", &filas);
            let state = OmniState::new();
            assert_eq!(publicar_dvol(&state, &csv.0, AHORA_MS), Ok(88.27));
            assert_eq!(state.get_features()[40].to_bits(), 88.27_f64.to_bits());
        }

        #[test]
        fn dvol_fila_vieja_no_publica() {
            let filas = fila_dvol(AHORA_MS - DVOL_MAX_ANTIGUEDAD_MS - 1, "88.27");
            let csv = CsvDvol::nueva("vieja", &filas);
            let previa = CsvDvol::nueva("previa", &fila_dvol(AHORA_MS - 60_000, "88.27"));
            let state = OmniState::new();
            assert_eq!(publicar_dvol(&state, &previa.0, AHORA_MS), Ok(88.27));
            assert_eq!(
                publicar_dvol(&state, &csv.0, AHORA_MS),
                Err(DvolNoPublicado::Vieja {
                    edad_ms: DVOL_MAX_ANTIGUEDAD_MS + 1
                })
            );
            assert_eq!(
                state.get_features()[40].to_bits(),
                0.0_f64.to_bits(),
                "sin fila fresca, el slot vuelve a cero"
            );
            // Límite aplicable: 30 min exactos todavía publica; un milisegundo más, no.
            let limite = AHORA_MS - DVOL_MAX_ANTIGUEDAD_MS;
            assert_eq!(
                dvol_de_csv(fila_dvol(limite, "88.27").as_bytes(), AHORA_MS),
                Ok(88.27)
            );
            assert_eq!(
                dvol_de_csv(fila_dvol(limite - 1, "88.27").as_bytes(), AHORA_MS),
                Err(DvolNoPublicado::Vieja {
                    edad_ms: DVOL_MAX_ANTIGUEDAD_MS + 1
                })
            );
        }

        #[test]
        fn dvol_archivo_ausente_no_rompe() {
            let state = OmniState::new();
            let vacia =
                std::env::temp_dir().join(format!("tg_dvol_{}_ausente", std::process::id()));
            std::fs::create_dir_all(&vacia).expect("carpeta temporal de la prueba");
            assert_eq!(
                publicar_dvol(&state, &vacia, AHORA_MS),
                Err(DvolNoPublicado::SinArchivo)
            );
            assert_eq!(
                publicar_dvol(&state, &vacia.join("no_existe"), AHORA_MS),
                Err(DvolNoPublicado::SinArchivo)
            );
            let _ = std::fs::remove_dir_all(&vacia);
            assert_eq!(state.get_features()[40].to_bits(), 0.0_f64.to_bits());
        }

        #[test]
        fn dvol_fila_ilegible_no_publica() {
            let casos = [
                ("valor_no_numerico", fila_dvol(AHORA_MS, "n/a")),
                ("valor_cero", fila_dvol(AHORA_MS, "0")),
                ("valor_nan", fila_dvol(AHORA_MS, "NaN")),
                (
                    "sin_cuarta_columna",
                    format!("{AHORA_MS},{DVOL_INDICE},88.27\r\n"),
                ),
                ("solo_cabecera", String::new()),
            ];
            for (nombre, filas) in casos {
                let csv = CsvDvol::nueva(nombre, &filas);
                let state = OmniState::new();
                assert_eq!(
                    publicar_dvol(&state, &csv.0, AHORA_MS),
                    Err(DvolNoPublicado::SinFila),
                    "{nombre}"
                );
                assert_eq!(
                    state.get_features()[40].to_bits(),
                    0.0_f64.to_bits(),
                    "{nombre}"
                );
            }
            // Última fila a medias (el escritor no cerró la línea): todavía no es fila
            // y vale la anterior completa.
            let a_medias =
                fila_dvol(AHORA_MS - 60_000, "88.27") + &format!("{AHORA_MS},{DVOL_INDICE},88");
            assert_eq!(dvol_de_csv(a_medias.as_bytes(), AHORA_MS), Ok(88.27));
        }

        #[test]
        fn dvol_fila_adelantada_no_publica() {
            let adelantada = AHORA_MS + DVOL_MAX_ANTIGUEDAD_MS + 1;
            assert_eq!(
                dvol_de_csv(fila_dvol(adelantada, "88.27").as_bytes(), AHORA_MS),
                Err(DvolNoPublicado::Adelantada {
                    adelanto_ms: DVOL_MAX_ANTIGUEDAD_MS + 1
                })
            );
            // Un reloj que retrocedió dentro de la ventana no bloquea la fila.
            assert_eq!(
                dvol_de_csv(fila_dvol(AHORA_MS + 1_000, "88.27").as_bytes(), AHORA_MS),
                Ok(88.27)
            );
        }

        #[test]
        fn dvol_toma_el_csv_mensual_mas_reciente() {
            let filas = fila_dvol(AHORA_MS - DVOL_MAX_ANTIGUEDAD_MS - 1, "70.00");
            let csv = CsvDvol::nueva("mensual", &filas);
            std::fs::write(csv.0.join("dvol.lock"), "5").expect("cerrojo del guion");
            std::fs::write(
                csv.0.join("deribit_dvol_202701.csv"),
                fila_dvol(AHORA_MS - 1_000, "88.27"),
            )
            .expect("csv del mes siguiente");
            assert_eq!(
                publicar_dvol(&OmniState::new(), &csv.0, AHORA_MS),
                Ok(88.27)
            );
        }

        #[test]
        fn dvol_carpeta_externas_respeta_la_variable_y_sino_el_perfil() {
            let perfil = OsStr::new("C:/Users/operador");
            assert_eq!(
                carpeta_externas_for(Some(OsStr::new("C:/tmp/externas")), Some(perfil)),
                PathBuf::from("C:/tmp/externas")
            );
            assert_eq!(
                carpeta_externas_for(Some(OsStr::new("")), Some(perfil)),
                PathBuf::from("C:/Users/operador").join(EXTERNAS_CINTA_SUBDIR)
            );
            assert_eq!(
                carpeta_externas_for(None, None),
                PathBuf::from(EXTERNAS_CINTA_SUBDIR)
            );
        }

        #[test]
        fn dvol_filas_intercaladas_publican_la_btc() {
            // BTC y ETH alternados, como el CSV real. La última línea (BTC) está a
            // medias y todavía no cuenta: vale la última fila completa de BTC.
            let filas = fila_dvol(AHORA_MS - 120_000, "70.00")
                + &format!("{},ethdvol_usdc,60.00,0\r\n", AHORA_MS - 119_000)
                + &fila_dvol(AHORA_MS - 60_000, "88.27")
                + &format!("{},ethdvol_usdc,86.23,0\r\n", AHORA_MS - 59_000)
                + &format!("{AHORA_MS},{DVOL_INDICE},99");
            let csv = CsvDvol::nueva("intercaladas", &filas);
            let state = OmniState::new();
            assert_eq!(publicar_dvol(&state, &csv.0, AHORA_MS), Ok(88.27));
            assert_eq!(state.get_features()[40].to_bits(), 88.27_f64.to_bits());
        }

        #[test]
        fn dvol_archivo_extra_no_desplaza_al_mensual() {
            let csv = CsvDvol::nueva("extra", &fila_dvol(AHORA_MS - 60_000, "88.27"));
            // Mismo prefijo y sufijo, o fechas que no son un mes: ordenan antes o
            // después del mensual y no deben ganarle.
            for nombre in [
                "deribit_dvol_backup.csv",
                "deribit_dvol_20261.csv",
                "deribit_dvol_202613.csv",
            ] {
                std::fs::write(csv.0.join(nombre), fila_dvol(AHORA_MS, "70.00"))
                    .expect("csv extra");
                assert!(!es_csv_dvol_mensual(nombre), "{nombre}");
            }
            assert_eq!(
                publicar_dvol(&OmniState::new(), &csv.0, AHORA_MS),
                Ok(88.27)
            );
            assert!(es_csv_dvol_mensual("deribit_dvol_202612.csv"));
            assert!(es_csv_dvol_mensual("deribit_dvol_202701.csv"));
        }
    }
}
