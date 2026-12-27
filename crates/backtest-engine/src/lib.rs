pub mod booktick_replay;
pub mod input_format;
pub mod label_evidence;
pub mod metrics;
pub mod network_jitter;
pub mod observed_events;
pub mod oos_context;
pub mod tick_replayer;

pub use metrics::compute_multi_coin_event_priority;
pub use network_jitter::NetworkJitterSimulator;
use quantum_arena::genome::SuperGenotype;
pub use tick_replayer::*;

/// F3.3: contrato de tamaño del buffer out_stats. El código anterior escribía
/// 8 floats en buffers de 4 creados por los wrappers FFI → corrupción de heap
/// y pánico garantizado en polars_evolver (vec![0.0] para pnl). Todo caller
/// DEBE usar STATS_LEN.
pub const STATS_LEN: usize = 8;

/// LC-F0-20: ranura OPCIONAL de `out_stats` con los cierres que el núcleo
/// devolvió sin recibo de comisiones. Esos cierres no entran en el bruto
/// (`out_stats[5]`) ni en su WR (`out_stats[7]`); jamás se les supone una
/// tarifa. El contrato mínimo sigue siendo `STATS_LEN` (FFI incluida): sólo la
/// escribe el llamador que reserva `STATS_LEN + 1`.
///
/// Hoy ningún llamador del camino nativo la reserva: las tres entradas FFI
/// fijan el slice en `STATS_LEN`, `polars_evolver` también (y sólo lee
/// `[0..=3]`), y el T-1/T-2/T-3 usan `[f64; STATS_LEN]`. Quien lea
/// `out_stats[5]`/`[7]` con ese buffer recibe el bruto de los cierres CON
/// recibo sin saber si faltó alguno. Es latente: el núcleo escribe el recibo
/// en el mismo bloque que devuelve el cierre (`take_local_close_accounting`),
/// así que el contador sólo se movería si un cambio del núcleo rompiera esa
/// pareja (p. ej. reescalar la cantidad después del recibo). El replay de
/// libro sí lo expone (`ReplayStats::closes_without_receipt`) y sus binarios
/// lo avisan.
pub const STAT_CIERRES_SIN_RECIBO: usize = STATS_LEN;

#[cfg(test)]
mod golden_ledger_oracle {
    use god_engine_core::{GodEngineCore, close_accounting::LocalCloseAccounting};
    use quantum_arena::position::PositionSnapshot;
    use std::sync::atomic::Ordering::Relaxed;

    const MAKER: f64 = 0.0002;
    const TAKER: f64 = 0.0005;

    /// One local probe, not an exchange-fill or price-formation oracle.
    /// Fees are recomputed from the observed final quantity/physical prices;
    /// no production fee calculator or runner fee estimate is called here.
    pub(super) struct Oracle {
        initial: f64,
        cash: f64,
        cash_after_entry: f64,
        entry: Option<PositionSnapshot>,
        receipt: Option<LocalCloseAccounting>,
        /// LC-F0-20: recibo que el runner tomó del núcleo tras el evento
        /// (lo consume también su panel); se entrega antes de `observe`.
        pending_receipt: Option<LocalCloseAccounting>,
        slot: Option<usize>,
        entries: usize,
        closes: usize,
        event_ms: u64,
        bid: f64,
        ask: f64,
        close_bid: f64,
        close_ask: f64,
        tp_reconstructed: f64,
        maker_exit: Option<bool>,
        entry_fee: f64,
        gross: f64,
        exit_fee: f64,
        net: f64,
    }

    impl Oracle {
        pub(super) fn new(initial: f64) -> Self {
            Self {
                initial,
                cash: initial,
                cash_after_entry: f64::NAN,
                entry: None,
                receipt: None,
                pending_receipt: None,
                slot: None,
                entries: 0,
                closes: 0,
                event_ms: 0,
                bid: f64::NAN,
                ask: f64::NAN,
                close_bid: f64::NAN,
                close_ask: f64::NAN,
                tp_reconstructed: f64::NAN,
                maker_exit: None,
                entry_fee: f64::NAN,
                gross: f64::NAN,
                exit_fee: f64::NAN,
                net: f64::NAN,
            }
        }

        fn context(&self) -> String {
            let mut context = format!(
                "entry_ms={:?} close_ms={:?} observed_event_ms={} slot={:?} generation={:?} long={:?} entries={} closes={} maker_exit={:?}",
                self.entry.map(|p| p.entry_time_ms),
                self.receipt.map(|r| r.event_time_ms),
                self.event_ms,
                self.slot,
                self.entry.map(|p| p.generation),
                self.entry.map(|p| p.is_long),
                self.entries,
                self.closes,
                self.maker_exit,
            );
            for (name, value) in [
                ("C0", self.initial),
                ("C1", self.cash_after_entry),
                ("C2", if self.closes == 1 { self.cash } else { f64::NAN }),
                ("Cexpected", self.cash),
                ("q", self.entry.map_or(f64::NAN, |p| p.quantity)),
                ("Pe", self.entry.map_or(f64::NAN, |p| p.entry_price)),
                ("Px", self.receipt.map_or(f64::NAN, |r| r.exit_price)),
                ("TP", self.entry.map_or(f64::NAN, |p| p.tp_price)),
                ("SL", self.entry.map_or(f64::NAN, |p| p.sl_price)),
                ("TP_reconstructed", self.tp_reconstructed),
                ("bid", if self.receipt.is_some() { self.close_bid } else { self.bid }),
                ("ask", if self.receipt.is_some() { self.close_ask } else { self.ask }),
                ("observed_bid", self.bid),
                ("observed_ask", self.ask),
                ("rE", TAKER),
                (
                    "rX",
                    self.maker_exit
                        .map_or(f64::NAN, |maker| if maker { MAKER } else { TAKER }),
                ),
                ("Fe", self.entry_fee),
                ("G", self.gross),
                ("Fx", self.exit_fee),
                ("net", self.net),
            ] {
                context.push_str(&format!(" {name}={value:.17e}/0x{:016x}", value.to_bits()));
            }
            context
        }

        /// LC-F0-20: el runner toma el recibo una sola vez y lo comparte con
        /// el oráculo; `observe` sigue exigiendo que no quede otro en el núcleo.
        pub(super) fn hand_over_receipt(&mut self, receipt: Option<LocalCloseAccounting>) {
            self.pending_receipt = receipt;
        }

        fn require(&self, valid: bool, label: &str) -> Result<(), String> {
            if valid {
                Ok(())
            } else {
                Err(format!("{label}; {}", self.context()))
            }
        }

        fn exact(&self, actual: f64, expected: f64, label: &str) -> Result<(), String> {
            if actual.is_finite() && expected.is_finite() && actual.to_bits() == expected.to_bits()
            {
                Ok(())
            } else {
                Err(format!(
                    "{label}: actual={actual:.17e}/0x{:016x} expected={expected:.17e}/0x{:016x}; {}",
                    actual.to_bits(),
                    expected.to_bits(),
                    self.context(),
                ))
            }
        }

        pub(super) fn observe(
            &mut self,
            core: &mut GodEngineCore,
            coin_id: usize,
            event_ms: u64,
            bid: f64,
            ask: f64,
            new_order: Option<(bool, f64, f64, f64, f64)>,
            closed_order: Option<(bool, f64, f64)>,
        ) -> Result<(), String> {
            self.event_ms = event_ms;
            self.bid = bid;
            self.ask = ask;
            self.require(
                !(new_order.is_some() && closed_order.is_some()),
                "golden cannot close and reenter on one tick",
            )?;
            self.require(
                !core.arena.config.observed_fees_required.load(Relaxed),
                "golden must remain an explicit scenario",
            )?;
            self.require(
                core.arena.config.live_fee_schedule.load().is_none(),
                "golden must not borrow an observed book",
            )?;
            self.require(
                core.arena.config.fee_rates_for(coin_id) == Some((MAKER, TAKER)),
                "golden rates changed",
            )?;

            // This hook runs AFTER the runner's envelope/margin gate. A
            // rejected proposal cannot be counted as the positive probe.
            if let Some((is_long, price, quantity, _, _)) = new_order {
                self.require(
                    self.entries == 0 && self.closes == 0,
                    "golden must admit exactly one probe",
                )?;
                let token = core
                    .entry_reservation(coin_id)
                    .ok_or_else(|| format!("missing entry reservation; {}", self.context()))?;
                let position = core.arena.coins[coin_id]
                    .positions
                    .get_slot(token.slot)
                    .snapshot()
                    .ok_or_else(|| {
                        format!(
                            "entry was not preserved by the envelope; {}",
                            self.context()
                        )
                    })?;
                self.entry = Some(position);
                self.slot = Some(token.slot);
                self.entries += 1;
                self.require(
                    position.generation == token.generation && position.entry_time_ms == event_ms,
                    "entry identity/time mismatch",
                )?;
                self.require(
                    position.is_long == is_long
                        && position.tp_price.is_finite()
                        && position.tp_price > 0.0
                        && position.sl_price.is_finite()
                        && position.sl_price > 0.0
                        && if is_long {
                            position.tp_price > position.entry_price
                                && position.sl_price < position.entry_price
                        } else {
                            position.tp_price < position.entry_price
                                && position.sl_price > position.entry_price
                        },
                    "entry side/bracket geometry unsupported by the golden role oracle",
                )?;
                self.exact(quantity, position.quantity, "returned entry quantity")?;
                self.exact(price, position.entry_price, "returned physical entry price")?;
                self.entry_fee = (position.quantity * position.entry_price) * TAKER;
                self.exact(
                    position.entry_fee,
                    self.entry_fee,
                    "entry fee uses actual notional",
                )?;
                self.cash -= self.entry_fee;
                self.cash_after_entry = self.cash;
            }

            let receipt = self.pending_receipt.take();
            if let Some((is_long, returned_net, quantity)) = closed_order {
                self.require(
                    self.entries == 1 && self.closes == 0,
                    "golden must close its sole probe once",
                )?;
                let entry = self
                    .entry
                    .ok_or_else(|| format!("close has no entry; {}", self.context()))?;
                let receipt = receipt
                    .ok_or_else(|| format!("close has no local receipt; {}", self.context()))?;
                self.receipt = Some(receipt);
                self.close_bid = bid;
                self.close_ask = ask;
                self.require(
                    receipt.event_time_ms == event_ms && is_long == entry.is_long,
                    "close identity/time mismatch",
                )?;
                self.exact(quantity, entry.quantity, "returned closed quantity")?;
                self.exact(receipt.quantity, entry.quantity, "receipt closed quantity")?;
                self.exact(
                    receipt.entry_price,
                    entry.entry_price,
                    "receipt historical entry price",
                )?;
                self.exact(
                    receipt.entry_fee,
                    self.entry_fee,
                    "receipt historical entry fee",
                )?;
                self.exact(
                    core.arena.coins[coin_id]
                        .last_close_exit_price
                        .load(Relaxed),
                    receipt.exit_price,
                    "receipt recorded physical exit price",
                )?;
                self.require(
                    receipt.exit_price.is_finite() && receipt.exit_price > 0.0,
                    "invalid physical exit",
                )?;

                // Independent role check from this tick's actual quotes and
                // the TP frozen at opening. Refuse a spread-straddling TP:
                // core's mid-based role must agree with quoted trade-through.
                let tp_fraction = ((entry.tp_price - entry.entry_price) / entry.entry_price).abs();
                self.tp_reconstructed = if is_long {
                    entry.entry_price * (1.0 + tp_fraction)
                } else {
                    entry.entry_price * (1.0 - tp_fraction)
                };
                let through_quote = if is_long {
                    bid >= self.tp_reconstructed
                } else {
                    ask <= self.tp_reconstructed
                };
                let mid = (bid + ask) / 2.0;
                let pnl_pct = if is_long {
                    (mid - entry.entry_price) / entry.entry_price
                } else {
                    (entry.entry_price - mid) / entry.entry_price
                };
                let through_mid = pnl_pct >= tp_fraction;
                self.require(
                    through_quote == through_mid,
                    "ambiguous TP role: quote and mid disagree",
                )?;
                self.maker_exit = Some(through_quote);
                let reason = core.arena.coins[coin_id].last_close_reason.load(Relaxed);
                self.require(
                    if through_quote {
                        reason == 1
                    } else {
                        (2..=8).contains(&reason)
                    },
                    "close reason disagrees with independently selected maker/taker role",
                )?;
                let exit_rate = if through_quote { MAKER } else { TAKER };
                self.gross = if is_long {
                    (receipt.exit_price - entry.entry_price) * entry.quantity
                } else {
                    (entry.entry_price - receipt.exit_price) * entry.quantity
                };
                self.exit_fee = (entry.quantity * receipt.exit_price) * exit_rate;
                let realized_after_exit_fee = self.gross - self.exit_fee;
                self.net = realized_after_exit_fee - self.entry_fee;
                self.cash += realized_after_exit_fee;
                self.closes += 1;
                self.exact(receipt.gross_pnl, self.gross, "receipt gross PnL")?;
                self.exact(
                    receipt.exit_fee,
                    self.exit_fee,
                    "exit fee uses actual notional and independently selected role",
                )?;
                self.exact(
                    returned_net,
                    self.net,
                    "returned net includes both fees once",
                )?;
                self.require(
                    core.take_local_close_accounting(coin_id).is_none(),
                    "receipt consumed more than once",
                )?;
            } else {
                self.require(receipt.is_none(), "receipt without a returned close")?;
            }
            self.exact(
                core.arena.unified_capital.load(Relaxed),
                self.cash,
                "event cash follows IEEE debit/close order",
            )
        }

        pub(super) fn finish(
            &self,
            core: &GodEngineCore,
            trades: usize,
            out_pnl: &[f64],
            out_stats: &[f64],
        ) -> Result<(), String> {
            self.require(
                self.entries == 1 && self.closes == 1 && trades == 1,
                "golden requires one real entry and one close",
            )?;
            self.require(
                core.arena
                    .coins
                    .iter()
                    .all(|coin| coin.positions.slots().iter().all(|p| !p.is_open())),
                "golden cannot hide terminal MTM or another open position",
            )?;
            self.exact(
                core.arena.used_margin.load(Relaxed),
                0.0,
                "terminal margin released",
            )?;
            self.exact(
                core.arena.unified_capital.load(Relaxed),
                self.cash,
                "terminal cash",
            )?;
            let returned_pnl = out_pnl
                .first()
                .copied()
                .ok_or_else(|| format!("missing returned PnL; {}", self.context()))?;
            self.exact(returned_pnl, self.net, "first returned trade net")?;
            self.exact(
                out_stats[2],
                self.cash,
                "terminal reported equity is closed cash",
            )?;
            self.exact(out_stats[6], self.net, "reported net PnL")?;
            // LC-F0-20: el bruto y el WR antes de comisiones del panel son el
            // neto más lo que el núcleo cobró (entrada + salida, recalculadas
            // arriba con el papel de la salida), no una tarifa supuesta.
            let charged_gross = self.net + (self.entry_fee + self.exit_fee);
            self.exact(
                out_stats[5],
                charged_gross,
                "reported gross PnL = net + charged fees",
            )?;
            self.exact(
                out_stats[7],
                if charged_gross > 0.0 { 1.0 } else { 0.0 },
                "reported gross WR uses the charged gross",
            )?;
            // Rust's test capture prints this exact input/accounting witness
            // if the caller's still-frozen numeric golden later fails.
            println!("[GOLDEN-LEDGER VERIFIED] {}", self.context());
            Ok(())
        }
    }
}

/// B3.20 — CAUSA RAÍZ DEL ORÁCULO MUERTO: el registro dinámico nace VACÍO
/// por diseño (lo puebla el symbol manager del motor en vivo); sin spec,
/// evaluate_quantum_order rechaza TODA orden con "spec" (medido: 432/432
/// rechazos, 0 trades, cobertura 0/144) — desde que el registro se hizo
/// dinámico, no desde B3.18. Registra un spec estándar para el símbolo
/// evaluado (idempotente: update_registry preserva los existentes).
///
/// XLIV-12: pública para que los tests de OTROS runners (replay de libro)
/// fijen el MISMO entorno global que el golden antes de medir, en vez de
/// depender de que otro test en paralelo ya lo haya registrado.
pub fn asegurar_spec_nativo(symbol: &str) {
    let target_coin_id = quantum_arena::symbol_registry::try_index(symbol).unwrap_or(0);
    if quantum_arena::symbol_registry::try_spec(target_coin_id).is_none() {
        let spec = quantum_arena::symbol_registry::SymbolSpec {
            symbol: symbol.to_string(),
            step_size: 0.001,
            tick_size: 0.1,
            min_qty: 0.001,
            min_notional: 5.0,
            max_leverage: 50,
            maker_fee: 0.0002,
            taker_fee: 0.0005,
            is_shadow: false,
        };
        quantum_arena::symbol_registry::update_registry(vec![spec]);
    }
}

pub fn run_backtest_native(
    closes: &[f64],
    highs: &[f64],
    lows: &[f64],
    volumes: &[f64],
    cfg: &SuperGenotype,
    out_pnl: &mut [f64],
    out_stats: &mut [f64],
    symbol: &str,
    initial_capital: f64,
) -> usize {
    let len = closes.len();
    let target_coin_id = quantum_arena::symbol_registry::try_index(symbol).unwrap_or(0);
    asegurar_spec_nativo(symbol);
    // F3.4: capital 0/NaN ⇒ arena rota y métricas basura. Rechazo explícito:
    // el caller debe extraer el balance real (API en demo/prod).
    if !initial_capital.is_finite() || initial_capital <= 0.0 {
        return 0;
    }
    if out_stats.len() < STATS_LEN {
        return 0; // contrato violado: sin corrupción silenciosa
    }

    if len == 0 {
        out_stats[0] = 0.0;
        out_stats[1] = 0.0;
        out_stats[2] = initial_capital;
        out_stats[3] = 0.0;
        out_stats[4] = 0.0;
        out_stats[5] = 0.0;
        out_stats[6] = 0.0;
        out_stats[7] = 0.0;
        if let Some(sin_recibo) = out_stats.get_mut(STAT_CIERRES_SIN_RECIBO) {
            *sin_recibo = 0.0; // sin barras no hay cierres
        }
        return 0;
    }

    // 🚨 AXIOMA FASE 33: ALERTA DE DIVERGENCIA FORENSE 🚨
    // Este motor sintetiza micro-ticks a partir de Klines 1m: la microestructura
    // NO refleja la del WS real. Motor rápido para GA; la VERDAD de validación es
    // audit_forensic_backtest (aggTrades + fees reales de la cuenta).

    // Axioma VII: Paridad Absoluta de Modelos. Usamos la misma Arena y Core que producción.
    use god_engine_core::GodEngineCore;
    use quantum_arena::GlobalArena;
    use std::sync::atomic::Ordering;

    let arena = GlobalArena::build_in_own_stack(initial_capital); // Dynamic capital for absolute GA evaluation
    // Apply configs from Evolution to GlobalArena
    cfg.apply_to_arena(&arena);

    let mut core = GodEngineCore::new(arena.clone());
    #[cfg(test)]
    let mut golden_oracle = (symbol == "GOLDEN").then(|| golden_ledger_oracle::Oracle::new(initial_capital));

    let mut net_wins = 0;
    let mut trades = 0;
    let mut net_pnl_sum = 0.0;
    // LC-F0-20: bruto y WR antes de comisiones con lo que cobró el núcleo en
    // cada cierre (su recibo), no con `qty × close × avg_fee_est`, que suponía
    // salida taker al cierre de la barra y entrada al mismo precio.
    let mut panel = booktick_replay::PanelDeRecibos::default();
    // Tasa que se descuenta a lo que sigue abierto (equity del drawdown y MTM
    // terminal) por la salida AÚN NO PAGADA; ya no entra en el panel. OJO: es
    // una tasa de IDA Y VUELTA (2 × taker) aplicada a UNA sola pierna, la de
    // salida: sobrestima esa pierna ×2 frente a taker (el MTM del replay de
    // libro cobra taker + deslizamiento). Sobrestimación conocida y hallazgo
    // aparte; no se toca aquí para no mover el capital final ni el drawdown.
    // R7-8 (des-rigidización por DERIVACIÓN): el literal D-394 (0.0010,
    // VIP0 taker roundtrip) se deriva ahora del SPEC REGISTRADO del
    // símbolo — roundtrip taker = taker_fee × 2. Con el spec sintético
    // estándar (taker 0.05%) reproduce exactamente 0.0010; si el registry
    // trae el tier VIP real de la cuenta, la estimación lo sigue.
    let avg_fee_est = quantum_arena::symbol_registry::try_spec(target_coin_id)
        .map(|spec| (spec.taker_fee * 2.0).max(0.0002))
        .unwrap_or(0.0010);

    let mut peak_capital = initial_capital;
    let mut max_dd = 0.0;

    // CERT-M8-C05 — PARIDAD DE ENVELOPE BT↔VIVO: el camino nativo certificaba
    // trades que el host ABORTARÍA (envolvente Bayesiana + margin guards sólo
    // existían en god_engine/booktick_replay). GA optimizando contra un mundo
    // sin fricción de riesgo = genomas sobre-apalancados que mueren al salir a
    // demo. Misma envolvente, mismo record_trade, mismo rollback.
    let mut risk_envelope = risk_engine::kelly_envelope::RiskEnvelope::new();
    let mut last_sim_buyer_maker = false;
    let mut last_close_executed = match closes.first().copied() {
        Some(c) if c.is_finite() && c > 0.0 => c,
        _ => return 0, // Serie con precio inicial degenerado/no finito => abortar evaluación fail-closed
    };
    let mut envelope_vetoes: u64 = 0;

    // F3.2 — FIX LOOK-AHEAD: el OFI sintético se deriva ahora del delta de la
    // vela ANTERIOR (información disponible al abrir la vela actual). Antes:
    // delta de la vela COMPLETA — el motor "veía" el resultado del bar antes
    // de simular sus micro-ticks (win rate inflado por construcción).
    let mut prev_delta = 0.0;

    for i in 0..len {
        let current_close = closes[i];
        last_close_executed = current_close;
        let current_vol = volumes[i];

        let prev_close = if i > 0 { closes[i - 1] } else { current_close };
        let prev_prev_close = if i > 1 { closes[i - 2] } else { prev_close };
        let delta = current_close - prev_close;
        // R2.1a — retorno y dirección de la vela PREVIA: lo único disponible
        // en t=0 de la vela actual. El retorno contemporáneo (`delta`) se
        // reserva EXCLUSIVAMENTE para el bridge del precio; toda feature del
        // tensor usa `prev_rel_ret` (causal). Antes, 14+ campos del tensor 54D
        // (funding, fear&greed, long/short, VIX, basis, skew...) derivaban del
        // retorno de la vela que aún no había cerrado.
        let prev_rel_ret =
            ((prev_close - prev_prev_close) / prev_prev_close.max(1e-9)).clamp(-1.0, 1.0);

        // OFI NO anticipado: señal de la vela PREVIA (disponible en t=0 de esta).
        let mut bid_ratio = 0.5;
        if prev_delta > 0.0 {
            bid_ratio = 0.8;
        } else if prev_delta < 0.0 {
            bid_ratio = 0.2;
        }

        let bid_qty = current_vol * bid_ratio;
        let ask_qty = current_vol * (1.0 - bid_ratio);

        // FIX BLOQUEO #4: Incrementar micro-ticks de 10 a 30 para resolución microestructura
        // Con 10 ticks/vela, las estrategias de microestructura (Hawkes, OFI, Soliton)
        // no pueden detectar patrones reales. 30 ticks proveen 2 por segundo.
        let num_ticks = 30;
        let vol_step = current_vol / num_ticks as f64;
        let bid_qty_step = bid_qty / num_ticks as f64;
        let ask_qty_step = ask_qty / num_ticks as f64;

        let mut sim_price = prev_close;
        let mut omni_sim = [0.0; 54];
        let rel_ret = prev_rel_ret; // R2.1a: features del tensor = vela PREVIA
        let ofi_proxy = if bid_qty + ask_qty > 0.0 {
            (bid_qty - ask_qty) / (bid_qty + ask_qty)
        } else {
            0.0
        };
        // 1. Cotizaciones Cross-Exchange y Microestructura (0..10)
        // Paridad 1:1 con producción (omni_multiplexer.rs):
        // feats[0] = 0.0 (referencia base spot)
        // feats[1..10] = porcentaje de spread relativo en [-5.0, 5.0]
        omni_sim[0] = 0.0; // binance_spot (referencia base)
        omni_sim[1] = (rel_ret * 10.0).clamp(-5.0, 5.0); // binance_futures spread
        omni_sim[2] = (-ofi_proxy * 10.0).clamp(-5.0, 5.0); // bybit_linear spread
        omni_sim[3] = (ofi_proxy * 10.0).clamp(-5.0, 5.0); // okx_swap spread
        omni_sim[4] = 0.0; // bitget_futures
        omni_sim[5] = 0.0; // coinbase_spot
        omni_sim[6] = 0.0; // kraken_spot
        omni_sim[7] = 0.0; // htx_spot
        omni_sim[8] = 0.0; // deribit_options
        omni_sim[9] = 0.0; // bitfinex_spot
        omni_sim[10] = current_vol * ofi_proxy.abs(); // binance_liquidations

        // 2. Sentimiento, Tasas y Macro TradFi dinámicos (11..30) (FIX #940)
        let dyn_funding = (rel_ret * 0.005).clamp(-0.001, 0.001);
        let dyn_fear_greed = (50.0 + rel_ret * 500.0).clamp(10.0, 90.0);
        let dyn_long_short = (1.0 + rel_ret * 5.0).clamp(0.5, 2.5);
        // SOL-F9-4: dyn_vix retirado — el examen sirve 0.0 y el core aplica
        // su fallback 0.75, igual que el harness ML (test_ml.rs).
        let dyn_dvol = (50.0 + rel_ret.abs() * 300.0).clamp(20.0, 150.0);
        let dyn_put_call = (1.0 - rel_ret * 2.0).clamp(0.4, 2.0);

        omni_sim[11] = dyn_funding; // agg_funding_rate
        omni_sim[12] = current_vol * 10.0; // agg_open_interest
        omni_sim[13] = dyn_long_short; // long_short_ratio
        omni_sim[14] = dyn_fear_greed; // fear_greed_index
        omni_sim[15] = 12.5; // altcoin_dominance
        omni_sim[16] = 25.0; // mempool_congestion
        omni_sim[17] = 0.0; // usdt_mint_alert
        omni_sim[18] = current_vol * 0.2; // exchange_inflows
        omni_sim[19] = current_vol * 0.2; // exchange_outflows
        omni_sim[20] = 0.0; // whale_alert_proxy
        // SOL-F9-4: bloque macro 21-29 = SENTINELA 0.0 (sin tape macro).
        // Los literales 2024 y el dyn_vix sintético divergían del harness ML
        // (test_ml.rs: 1.04/1.02/1.00/0.75) y del servido vivo (0.0 ⇒
        // fallbacks calibrados). Ver darwin.rs para el contrato completo.
        omni_sim[21] = 0.0; // dxy — sin productor en examen
        omni_sim[22] = 0.0; // sp500 — idem
        omni_sim[23] = 0.0; // nasdaq — idem
        omni_sim[24] = 0.0; // vix — idem (el harness ML usa el fallback 0.75)
        omni_sim[25] = 0.0; // us10y — sin productor vivo
        omni_sim[26] = 0.0; // gold — productor vivo PAXG, sin tape en examen
        omni_sim[27] = 0.0; // oil_wti — sin productor vivo
        omni_sim[28] = 0.0; // econ_calendar_impact
        omni_sim[29] = 0.0; // fed_interest_rate — sin productor vivo
        omni_sim[30] = bid_qty - ask_qty; // spot_cvd

        // 3. Derivados, Clusters y Métricas de Flujo (31..54)
        omni_sim[31] = (bid_qty - ask_qty) * 1.2; // futures_cvd
        omni_sim[32] = if ask_qty > 0.0 {
            (bid_qty / ask_qty).clamp(0.1, 10.0)
        } else {
            1.0
        }; // taker_buy_sell_ratio
        omni_sim[33] = rel_ret * current_close * 0.001; // futures_basis_premium
        omni_sim[34] = current_close * 1.01; // liq_cluster_shorts
        omni_sim[35] = current_close * 0.99; // liq_cluster_longs
        omni_sim[36] = rel_ret * 5.0; // cme_futures_premium
        omni_sim[37] = 0.002; // cme_gap_proximity
        omni_sim[38] = ofi_proxy * 0.5; // spot_futures_arb_spread
        omni_sim[39] = ofi_proxy; // order_flow_imbalance
        omni_sim[40] = dyn_dvol; // dvol_index
        omni_sim[41] = (-rel_ret * 2.0).clamp(-0.25, 0.25); // options_25_delta_skew
        omni_sim[42] = dyn_put_call; // put_call_ratio
        omni_sim[43] = current_close; // max_pain_price
        omni_sim[44] = dyn_long_short; // top_traders_pos_accounts
        omni_sim[45] = dyn_long_short * 1.05; // top_traders_pos_volume
        omni_sim[46] = 0.12; // stablecoin_supply_ratio
        omni_sim[47] = 0.05; // margin_debt_ratio
        omni_sim[48] = 250.0; // etf_net_inflows
        omni_sim[49] = rel_ret.abs() * 100.0; // micro_volatility
        omni_sim[50] = 20800.0; // wb_us_m2_supply
        omni_sim[51] = 3.1; // wb_us_cpi_inflation
        omni_sim[52] = 2.2; // wb_us_real_interest
        omni_sim[53] = 2.6; // wb_global_gdp_growth
        // FIX #943: SplitMix64 PRNG (passes BigCrush) replacing weak glibc LCG
        let mut noise_seed = (i as u64)
            .wrapping_mul(0x9E3779B97F4A7C15)
            .wrapping_add(0x6A09E667F3BCC908);

        for t in 0..num_ticks {
            // SplitMix64 step: full 64-bit period, statistically robust
            noise_seed = noise_seed.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = noise_seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z = z ^ (z >> 31);
            let noise_fract = (z % 1000) as f64 / 1000.0 - 0.5; // -0.5 to +0.5
            let vol_noise = (z % 100) as f64 / 100.0;

            let is_kline = t == num_ticks - 1; // Solo el último tick cierra la vela

            // FASE 33 & BUG-586 & REHABILITACIÓN: Brownian bridge multi-fase con exploración de mechas (highs/lows)
            let bar_high = if i < highs.len() && highs[i].is_finite() && highs[i] > 0.0 {
                highs[i].max(current_close).max(prev_close)
            } else {
                current_close.max(prev_close)
            };
            let bar_low = if i < lows.len() && lows[i].is_finite() && lows[i] > 0.0 {
                lows[i].min(current_close).min(prev_close)
            } else {
                current_close.min(prev_close)
            };

            // Simulación física de trayectoria intra-vela:
            // Vela alcista: exploración inicial de la mecha inferior, luego impulso a la mecha superior, convergiendo a close.
            // Vela bajista: exploración inicial de la mecha superior, luego caída a la mecha inferior, convergiendo a close.
            // R2.1a — SIN LOOKAHEAD: la dirección que ordena la coreografía es
            // la de la vela PREVIA (disponible en t=0). Antes usaba el close
            // de la vela ACTUAL: ver "baja-then-alza" intra-bar equivalía a
            // saber que cerraría alcista. Limitación residual documentada: el
            // bridge converge al close y el clamp usa los extremos OHLC —
            // inherente a sintetizar ticks desde OHLC; la certificación corre
            // sobre aggTrades reales (R2.2).
            let is_bullish = prev_close >= prev_prev_close;
            let target_phase_price = if t < num_ticks / 3 {
                if is_bullish { bar_low } else { bar_high }
            } else if t < (2 * num_ticks) / 3 {
                if is_bullish { bar_high } else { bar_low }
            } else {
                current_close
            };

            let remaining_ticks = (num_ticks - t) as f64;
            let bridge_drift = (target_phase_price - sim_price) / remaining_ticks.max(1.0);
            let volatility = prev_close
                * cfg.base_slippage_floor.max(0.0001)
                * ((num_ticks - 1 - t) as f64 / num_ticks as f64).sqrt();
            let prev_sim_price = sim_price;
            sim_price = if is_kline {
                current_close
            } else {
                let next_p = sim_price + bridge_drift + (noise_fract * volatility);
                next_p.clamp(bar_low, bar_high)
            };

            // Simulate spread using genome-derived maker_spread_pct
            let half_spread = cfg.maker_spread_pct.max(0.00005); // Min 0.5 bps safety
            let sim_bid = sim_price * (1.0 - half_spread);
            let sim_ask = sim_price * (1.0 + half_spread);

            let sim_bid_qty = bid_qty_step * (0.5 + vol_noise);
            let sim_ask_qty = ask_qty_step * (1.5 - vol_noise);

            // FIX BLOQUEO #4: Actualizar omni_sim dinámicamente por tick
            // Antes: omni_sim era estático para toda la vela. Ahora: cada tick
            // actualiza las features que cambian (precios, OFI, volumen).
            let tick_ofi = if sim_bid_qty + sim_ask_qty > 0.0 {
                (sim_bid_qty - sim_ask_qty) / (sim_bid_qty + sim_ask_qty)
            } else {
                0.0
            };
            let tick_ret = if sim_price > 0.0 && prev_close > 0.0 {
                (sim_price - prev_close) / prev_close
            } else {
                0.0
            };
            // Actualizar features dinámicas por tick (Alineado 1:1 con Producción)
            omni_sim[0] = 0.0;
            omni_sim[1] = (tick_ret * 10.0).clamp(-5.0, 5.0);
            for j in 2..10 {
                omni_sim[j] = 0.0;
            } // Matches production offline secondary WS feeds
            omni_sim[10] = vol_step * tick_ofi.abs();
            omni_sim[30] = sim_bid_qty - sim_ask_qty;
            omni_sim[31] = (sim_bid_qty - sim_ask_qty) * 1.2;
            omni_sim[32] = if sim_ask_qty > 0.0 {
                (sim_bid_qty / sim_ask_qty).clamp(0.1, 10.0)
            } else {
                1.0
            };
            omni_sim[39] = tick_ofi;
            omni_sim[49] = tick_ret.abs() * 100.0;
            core.arena.registry.set("macro_staleness_ms", 0.0);

            // F1-023 (Ola Ω153): Regla del tick causal (Lee-Ready) sobre delta_tick = sim_price - prev_sim_price.
            // Elimina la fuga de dirección del cierre de la vela actual en el último tercio del bar.
            let delta_tick = sim_price - prev_sim_price;
            let sim_is_buyer_maker = if delta_tick.abs() > 1e-12 {
                delta_tick < 0.0 // Downtick = agresor vendedor = buyer maker
            } else {
                last_sim_buyer_maker // Zero-tick: mantiene estado causal anterior
            };
            last_sim_buyer_maker = sim_is_buyer_maker;

            let safe_coin_idx = target_coin_id.min(arena.coins.len().saturating_sub(1));
            let gen_before: [u64; 3] = if let Some(coin) = arena.coins.get(safe_coin_idx) {
                std::array::from_fn(|idx| coin.positions.get_slot(idx).generation.load(Ordering::Acquire))
            } else {
                [0; 3]
            };

            let event_ts_ms = (i as u64 * 60_000) + (t as u64 * (60_000 / num_ticks.max(1) as u64));
            let (new_order, closed_order) = core.process_event(
                target_coin_id,
                true,
                is_kline,
                true,
                sim_price,
                vol_step,
                sim_bid,
                sim_ask,
                sim_bid_qty,
                sim_ask_qty,
                tick_ofi, // FIX: Propagar OFI real derivado en vez de constante 0.5
                0.0,
                event_ts_ms,
                false,
                &omni_sim,
                sim_is_buyer_maker,
            );
            // LC-F0-20: el recibo del cierre vive hasta la próxima llamada al núcleo.
            let recibo = core.take_local_close_accounting(target_coin_id);

            // F1-020 (Ola Ω153): Envolvente del host disparada POR ORDEN sobre la ranura
            // resonante específica recién abierta (sustituye pos_was_open que silenciaba slots 1/2).
            if new_order.is_some() {
                if let Some(coin) = arena.coins.get(safe_coin_idx) {
                    if let Some(slot_idx) = (0..3).find(|&s| {
                        let p = coin.positions.get_slot(s);
                        p.is_open() && p.generation.load(Ordering::Acquire) != gen_before[s]
                    }) {
                        if target_coin_id < core.feature_engines.len() {
                            let atr_now = core.feature_engines[target_coin_id].get_atr_pct();
                            if !booktick_replay::live_envelope_gate_for_slot(
                                &arena,
                                &mut risk_envelope,
                                target_coin_id,
                                slot_idx,
                                sim_price,
                                atr_now,
                                &mut envelope_vetoes,
                            ) {
                                // LH-03: activar enfriamiento inmediato en el reloj del evento
                                core.feature_engines[target_coin_id].last_exit_fastband_ms = event_ts_ms;
                            }
                        }
                    }
                }
            }

            #[cfg(test)]
            if let Some(oracle) = golden_oracle.as_mut() {
                oracle.hand_over_receipt(recibo);
                let validation = oracle.observe(
                    &mut core, target_coin_id, event_ts_ms, sim_bid, sim_ask, new_order, closed_order,
                );
                assert!(validation.is_ok(), "GOLDEN independent ledger: {validation:?}");
            }

            // F1-081 (paridad host): alimentar el posterior del edge con cada
            // cierre individual, erradicando la doble EMA∘EMA.
            if let Some((_, pnl_net, _)) = &closed_order {
                let pnl_net = *pnl_net;
                risk_envelope.record_net_pnl(pnl_net);
            }

            if let Some((_is_long, net_pnl, qty)) = closed_order {
                if trades < out_pnl.len() {
                    out_pnl[trades] = net_pnl;
                }
                net_pnl_sum += net_pnl;
                panel.registrar(
                    net_pnl,
                    booktick_replay::recibo_del_cierre(recibo, event_ts_ms, qty),
                );
                if net_pnl > 0.0 {
                    net_wins += 1;
                }
                trades += 1;
            }
        }

        // F3.2: el delta de ESTA vela queda disponible para la SIGUIENTE.
        prev_delta = delta;

        // F1-022 (Ola Ω153): Medir Drawdown y corte de ruina sobre Total Equity (Caja + No Realizado)
        // para erradicar el patrón CSG-7 y evitar pérdidas latentes ignoradas.
        let safe_coin_idx = target_coin_id.min(core.arena.coins.len().saturating_sub(1));
        let mut unrealized_sum = 0.0;
        for pos in core.arena.coins[safe_coin_idx].positions.slots() {
            if pos.is_open() {
                let entry = pos.entry_price.load(Ordering::Relaxed);
                let qty = pos.quantity.load(Ordering::Relaxed);
                let is_long = pos.is_long.load(Ordering::Relaxed);
                let exit_fee = qty * current_close * avg_fee_est;
                let unrl = (current_close - entry) * qty * if is_long { 1.0 } else { -1.0 } - exit_fee;
                if unrl.is_finite() {
                    unrealized_sum += unrl;
                }
            }
        }

        let current_cap = core.arena.unified_capital.load(Ordering::Relaxed);
        let total_equity = current_cap + unrealized_sum;
        if total_equity > peak_capital {
            peak_capital = total_equity;
        }
        let dd = if peak_capital > 0.0 {
            (peak_capital - total_equity) / peak_capital
        } else {
            0.0
        };
        // FIX #1516: Verificación de finitud en cálculo de Max Drawdown
        if dd > max_dd && dd.is_finite() {
            max_dd = dd;
        }

        if total_equity <= 0.0 || current_cap <= 0.0 {
            break;
        }
    }

    let mut final_cap = core.arena.unified_capital.load(Ordering::Relaxed);

    // F1-022 (Ola Ω153): Valuación MTM terminal sobre last_close_executed (barra donde ocurrió el corte),
    // eliminando lookahead contable hacia closes.last() de la serie completa tras una ruina temprana.
    let last_price = last_close_executed;
    let safe_coin_idx = target_coin_id.min(core.arena.coins.len().saturating_sub(1));
    for pos in core.arena.coins[safe_coin_idx].positions.slots() {
        if pos.is_open() {
            let entry = pos.entry_price.load(Ordering::Relaxed);
            let qty = pos.quantity.load(Ordering::Relaxed);
            let is_long = pos.is_long.load(Ordering::Relaxed);
            let exit_fee = qty * last_price * avg_fee_est;
            let unrealized = (last_price - entry) * qty * if is_long { 1.0 } else { -1.0 } - exit_fee;
            if unrealized.is_finite() {
                final_cap += unrealized;
            }
        }
    }

    // LC-F0-20: el WR antes de comisiones sólo existe para los cierres con
    // recibo (los únicos con bruto conocido).
    let cierres_con_recibo = (trades as u64).saturating_sub(panel.sin_recibo);
    let gross_win_rate = if cierres_con_recibo > 0 {
        panel.wins_gross as f64 / cierres_con_recibo as f64
    } else {
        0.0
    };
    let net_win_rate = if trades > 0 {
        net_wins as f64 / trades as f64
    } else {
        0.0
    };

    let mean_pnl = if trades > 0 {
        net_pnl_sum / trades as f64
    } else {
        0.0
    };
    let mut variance = 0.0;
    if trades > 1 {
        // Solo los PnL realmente escritos en el buffer participan.
        let stored = trades.min(out_pnl.len());
        for pnl in out_pnl[..stored].iter() {
            variance += (pnl - mean_pnl).powi(2);
        }
        variance /= (stored - 1) as f64;
    }
    let std_dev = variance.max(0.0).sqrt();
    let sharpe = if std_dev > 0.0 {
        let raw_sharpe = mean_pnl / std_dev;
        if raw_sharpe.is_finite() {
            raw_sharpe
        } else {
            0.0
        }
    } else {
        0.0
    };

    out_stats[0] = if net_win_rate.is_finite() {
        net_win_rate
    } else {
        0.0
    };
    out_stats[1] = trades as f64;
    out_stats[2] = if final_cap.is_finite() {
        final_cap
    } else {
        initial_capital
    };
    out_stats[3] = if max_dd.is_finite() { max_dd } else { 0.0 };
    out_stats[4] = if sharpe.is_finite() { sharpe } else { 0.0 };
    out_stats[5] = if panel.gross.is_finite() {
        panel.gross
    } else {
        0.0
    };
    out_stats[6] = if net_pnl_sum.is_finite() {
        net_pnl_sum
    } else {
        0.0
    };
    out_stats[7] = if gross_win_rate.is_finite() {
        gross_win_rate
    } else {
        0.0
    };
    if let Some(sin_recibo) = out_stats.get_mut(STAT_CIERRES_SIN_RECIBO) {
        *sin_recibo = panel.sin_recibo as f64;
    }

    #[cfg(test)]
    if let Some(oracle) = golden_oracle.as_ref() {
        let validation = oracle.finish(&core, trades, out_pnl, out_stats);
        assert!(validation.is_ok(), "GOLDEN independent terminal ledger: {validation:?}");
    }

    // B3.18-diag — contadores de veto del camino nativo: localiza EN QUÉ
    // etapa mueren los trades (señales jamás disparadas ⇒ todo 0; consejo ⇒
    // council alto; gate de predicción ⇒ ml_vetoes alto; llegó a abrir ⇒
    // opened > 0 y el bloque está después).
    if std::env::var("TG_TRACE_NATIVO")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        println!(
            "[T1-DIAG] opened={} council_vetoes={} ml_vetoes={} closes={}",
            core.diag_opened, core.diag_council_vetoes, core.diag_ml_vetoes, core.diag_close_total
        );
    }

    trades
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffi_run_unified_backtest(
    closes_ptr: *const f64,
    highs_ptr: *const f64,
    lows_ptr: *const f64,
    volumes_ptr: *const f64,
    len: usize,
    config: *const quantum_arena::genome::SuperGenotype,
    out_pnl_ptr: *mut f64,
    out_stats_ptr: *mut f64,
    symbol_ptr: *const std::os::raw::c_char,
) -> usize {
    if closes_ptr.is_null()
        || highs_ptr.is_null()
        || lows_ptr.is_null()
        || volumes_ptr.is_null()
        || config.is_null()
        || out_pnl_ptr.is_null()
        || out_stats_ptr.is_null()
        || symbol_ptr.is_null()
        || len == 0
    {
        return 0;
    }

    let closes = unsafe { std::slice::from_raw_parts(closes_ptr, len) };
    let highs = unsafe { std::slice::from_raw_parts(highs_ptr, len) };
    let lows = unsafe { std::slice::from_raw_parts(lows_ptr, len) };
    let volumes = unsafe { std::slice::from_raw_parts(volumes_ptr, len) };
    let cfg = unsafe { &*config };
    let out_pnl = unsafe { std::slice::from_raw_parts_mut(out_pnl_ptr, len) };
    let out_stats = unsafe { std::slice::from_raw_parts_mut(out_stats_ptr, STATS_LEN) };

    let sym_c = unsafe { std::ffi::CStr::from_ptr(symbol_ptr) };
    let sym_str = sym_c.to_str().unwrap_or("BTCUSDT");

    // F2: rechazo explícito fail-closed si INITIAL_CAPITAL es ausente o inválido (cero fabricación de 13 USD)
    let initial_capital = match std::env::var("INITIAL_CAPITAL")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&c| c > 0.0 && c.is_finite())
    {
        Some(c) => c,
        None => {
            eprintln!("⚠️ [FFI BACKTEST ERROR] INITIAL_CAPITAL ausente, <= 0.0 o inválido; rechazo explícito sin fabricar capital");
            return 0;
        }
    };
    run_backtest_native(
        closes,
        highs,
        lows,
        volumes,
        cfg,
        out_pnl,
        out_stats,
        sym_str,
        initial_capital,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffi_run_unified_backtest_mmap(
    filepath_ptr: *const std::os::raw::c_char,
    len: usize,
    config: *const quantum_arena::genome::SuperGenotype,
    out_pnl_ptr: *mut f64,
    out_stats_ptr: *mut f64,
    symbol_ptr: *const std::os::raw::c_char,
) -> usize {
    if filepath_ptr.is_null()
        || config.is_null()
        || out_pnl_ptr.is_null()
        || out_stats_ptr.is_null()
        || symbol_ptr.is_null()
    {
        return 0;
    }

    let filepath_c = unsafe { std::ffi::CStr::from_ptr(filepath_ptr) };
    let filepath = match filepath_c.to_str() {
        Ok(s) => s,
        Err(_) => return 0,
    };

    let file = match std::fs::File::open(filepath) {
        Ok(f) => f,
        Err(e) => {
            eprintln!(
                "⚠️ [BACKTEST MMAP ERROR] Failed to open file '{}': {}",
                filepath, e
            );
            return 0;
        }
    };

    let mmap = match unsafe { memmap2::MmapOptions::new().map(&file) } {
        Ok(m) => m,
        Err(e) => {
            eprintln!(
                "⚠️ [BACKTEST MMAP ERROR] Failed to mmap file '{}': {}",
                filepath, e
            );
            return 0;
        }
    };

    let expected_bytes = match len.checked_mul(4 * 8) {
        Some(b) => b,
        None => {
            eprintln!(
                "⚠️ [BACKTEST MMAP ERROR] Desbordamiento aritmético en len {}",
                len
            );
            return 0;
        }
    };
    if mmap.len() < expected_bytes {
        eprintln!(
            "⚠️ [BACKTEST MMAP ERROR] File '{}' too short: got {} bytes, expected {}",
            filepath,
            mmap.len(),
            expected_bytes
        );
        return 0;
    }

    let ptr = mmap.as_ptr() as *const f64;
    let closes = unsafe { std::slice::from_raw_parts(ptr, len) };
    let highs = unsafe { std::slice::from_raw_parts(ptr.add(len), len) };
    let lows = unsafe { std::slice::from_raw_parts(ptr.add(len * 2), len) };
    let volumes = unsafe { std::slice::from_raw_parts(ptr.add(len * 3), len) };

    let cfg = unsafe { &*config };
    let out_pnl = unsafe { std::slice::from_raw_parts_mut(out_pnl_ptr, len) };
    let out_stats = unsafe { std::slice::from_raw_parts_mut(out_stats_ptr, STATS_LEN) };

    let sym_c = unsafe { std::ffi::CStr::from_ptr(symbol_ptr) };
    let sym_str = sym_c.to_str().unwrap_or("BTCUSDT");

    // F2: rechazo explícito fail-closed si INITIAL_CAPITAL es ausente o inválido (cero fabricación de 13 USD)
    let initial_capital = match std::env::var("INITIAL_CAPITAL")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&c| c > 0.0 && c.is_finite())
    {
        Some(c) => c,
        None => {
            eprintln!("⚠️ [BACKTEST MMAP ERROR] INITIAL_CAPITAL ausente, <= 0.0 o inválido; rechazo explícito sin fabricar capital");
            return 0;
        }
    };
    run_backtest_native(
        closes,
        highs,
        lows,
        volumes,
        cfg,
        out_pnl,
        out_stats,
        sym_str,
        initial_capital,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffi_run_polars_backtest_mmap(
    filepath_ptr: *const std::os::raw::c_char,
    len: usize,
    config: *const quantum_arena::genome::SuperGenotype,
    out_stats_ptr: *mut f64,
) -> usize {
    if filepath_ptr.is_null() || config.is_null() || out_stats_ptr.is_null() {
        return 0;
    }

    let filepath_c = unsafe { std::ffi::CStr::from_ptr(filepath_ptr) };
    let filepath = match filepath_c.to_str() {
        Ok(s) => s,
        Err(_) => return 0,
    };

    let file = match std::fs::File::open(filepath) {
        Ok(f) => f,
        Err(e) => {
            eprintln!(
                "⚠️ [POLARS MMAP ERROR] Failed to open file '{}': {}",
                filepath, e
            );
            return 0;
        }
    };

    let mmap = match unsafe { memmap2::MmapOptions::new().map(&file) } {
        Ok(m) => m,
        Err(e) => {
            eprintln!(
                "⚠️ [POLARS MMAP ERROR] Failed to mmap file '{}': {}",
                filepath, e
            );
            return 0;
        }
    };

    let expected_bytes = match len.checked_mul(4 * 8) {
        Some(b) => b,
        None => {
            eprintln!(
                "⚠️ [POLARS MMAP ERROR] Desbordamiento aritmético en len {}",
                len
            );
            return 0;
        }
    };
    if mmap.len() < expected_bytes {
        eprintln!(
            "⚠️ [POLARS MMAP ERROR] File '{}' too short: got {} bytes, expected {}",
            filepath,
            mmap.len(),
            expected_bytes
        );
        return 0;
    }

    let ptr = mmap.as_ptr() as *const f64;
    let closes = unsafe { std::slice::from_raw_parts(ptr, len) };
    let highs = unsafe { std::slice::from_raw_parts(ptr.add(len), len) };
    let lows = unsafe { std::slice::from_raw_parts(ptr.add(len * 2), len) };
    let volumes = unsafe { std::slice::from_raw_parts(ptr.add(len * 3), len) };

    let cfg = unsafe { &*config };
    let out_stats = unsafe { std::slice::from_raw_parts_mut(out_stats_ptr, STATS_LEN) };

    // D-648/D-669 (DÉCIMA OLA): esta exportación evaluaba con
    // `run_vectorized_hybrid`, un cruce de EMAs que lee una fracción mínima del
    // genoma y dimensiona cada operación con todo el capital. Nada en el
    // repositorio la invoca, pero cualquier consumidor externo obtenía métricas
    // de un sistema distinto al que se despliega. Ahora usa el mismo motor que
    // producción y que los promotores de genomas.
    // F2: rechazo explícito fail-closed si INITIAL_CAPITAL es ausente o inválido (cero fabricación de 13 USD)
    let initial_capital = match std::env::var("INITIAL_CAPITAL")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&c| c > 0.0 && c.is_finite())
    {
        Some(c) => c,
        None => {
            eprintln!("⚠️ [POLARS MMAP ERROR] INITIAL_CAPITAL ausente, <= 0.0 o inválido; rechazo explícito sin fabricar capital");
            return 0;
        }
    };
    let mut out_pnl = vec![0.0f64; len];
    run_backtest_native(
        closes,
        highs,
        lows,
        volumes,
        cfg,
        &mut out_pnl,
        out_stats,
        "",
        initial_capital,
    )
}

#[cfg(test)]
mod entorno_replay {
    use quantum_arena::symbol_registry::{SymbolSpec, try_spec, update_registry};
    use std::sync::{LazyLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

    // El slot 0 queda fijado antes del primer lector o escritor del binario.
    static BTC: LazyLock<RwLock<SymbolSpec>> = LazyLock::new(|| {
        super::asegurar_spec_nativo("BTCUSDT");
        RwLock::new(try_spec(0).expect("ficha nativa de BTC"))
    });

    pub(super) fn nativo() -> RwLockReadGuard<'static, SymbolSpec> {
        BTC.read().unwrap_or_else(|e| e.into_inner())
    }

    // CorePath cambia la ficha y detiene el feed. Debe caer antes que esta guarda.
    pub(super) struct Restaurar(RwLockWriteGuard<'static, SymbolSpec>);

    impl Drop for Restaurar {
        fn drop(&mut self) {
            update_registry(vec![self.0.clone()]);
        }
    }

    pub(super) fn observado() -> Restaurar {
        Restaurar(BTC.write().unwrap_or_else(|e| e.into_inner()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backtest_native_execution_contract() {
        let _entorno = entorno_replay::nativo();
        let n = 100;
        let mut closes = Vec::with_capacity(n);
        let mut highs = Vec::with_capacity(n);
        let mut lows = Vec::with_capacity(n);
        let mut volumes = Vec::with_capacity(n);

        let mut p = 60000.0;
        for i in 0..n {
            p += (i as f64 * 0.1).sin() * 10.0;
            closes.push(p);
            highs.push(p + 5.0);
            lows.push(p - 5.0);
            volumes.push(100.0);
        }

        let cfg = SuperGenotype::default();
        let mut out_pnl = vec![0.0; n];
        let mut out_stats = vec![0.0; STATS_LEN];

        let trades = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut out_pnl,
            &mut out_stats,
            "BTCUSDT",
            13.0,
        );

        assert!(out_stats[2] > 0.0, "El capital final debe ser positivo");
        assert!(out_stats[3] >= 0.0, "El Max Drawdown no puede ser negativo");
        let _ = trades;
    }

    /// LC-F0-20: la ranura opcional de cierres sin recibo sólo se escribe si
    /// el buffer la tiene, y no altera las `STATS_LEN` estadísticas.
    #[test]
    fn lc_f0_20_ranura_opcional_de_cierres_sin_recibo() {
        let _entorno = entorno_replay::nativo();
        let n = 100;
        let closes: Vec<f64> = (0..n)
            .map(|i| 60000.0 + (i as f64 * 0.1).sin() * 10.0)
            .collect();
        let highs: Vec<f64> = closes.iter().map(|p| p + 5.0).collect();
        let lows: Vec<f64> = closes.iter().map(|p| p - 5.0).collect();
        let volumes = vec![100.0; n];
        let cfg = SuperGenotype::default();
        let mut pnl_corto = vec![0.0; n];
        let mut corto = vec![0.0; STATS_LEN];
        let trades_corto = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut pnl_corto,
            &mut corto,
            "BTCUSDT",
            13.0,
        );
        let mut pnl_largo = vec![0.0; n];
        let mut largo = vec![f64::NAN; STATS_LEN + 1];
        let trades_largo = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut pnl_largo,
            &mut largo,
            "BTCUSDT",
            13.0,
        );
        assert_eq!(trades_corto, trades_largo);
        for i in 0..STATS_LEN {
            assert_eq!(corto[i].to_bits(), largo[i].to_bits(), "stat[{i}]");
        }
        assert_eq!(
            largo[STAT_CIERRES_SIN_RECIBO], 0.0,
            "cada cierre del núcleo trae su recibo"
        );
    }

    #[test]
    fn test_backtest_native_zero_and_nan_capital_rejection() {
        let _entorno = entorno_replay::nativo();
        let closes = vec![100.0; 10];
        let highs = vec![105.0; 10];
        let lows = vec![95.0; 10];
        let volumes = vec![50.0; 10];
        let cfg = SuperGenotype::default();
        let mut out_pnl = vec![0.0; 10];
        let mut out_stats = vec![0.0; STATS_LEN];

        let res_nan = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut out_pnl,
            &mut out_stats,
            "BTCUSDT",
            f64::NAN,
        );
        assert_eq!(res_nan, 0);

        let res_zero = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut out_pnl,
            &mut out_stats,
            "BTCUSDT",
            0.0,
        );
        assert_eq!(res_zero, 0);
    }

    #[test]
    fn test_backtest_native_short_stats_buffer_rejection() {
        let _entorno = entorno_replay::nativo();
        let closes = vec![100.0; 10];
        let highs = vec![105.0; 10];
        let lows = vec![95.0; 10];
        let volumes = vec![50.0; 10];
        let cfg = SuperGenotype::default();
        let mut out_pnl = vec![0.0; 10];
        let mut short_stats = vec![0.0; 4]; // Violates STATS_LEN = 8

        let res = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut out_pnl,
            &mut short_stats,
            "BTCUSDT",
            13.0,
        );
        assert_eq!(
            res, 0,
            "Buffer too short must fail safe without memory corruption"
        );
    }

    #[test]
    fn test_backtest_native_empty_series() {
        let _entorno = entorno_replay::nativo();
        let closes: Vec<f64> = Vec::new();
        let highs: Vec<f64> = Vec::new();
        let lows: Vec<f64> = Vec::new();
        let volumes: Vec<f64> = Vec::new();
        let cfg = SuperGenotype::default();
        let mut out_pnl: Vec<f64> = Vec::new();
        let mut out_stats = vec![0.0; STATS_LEN];

        let res = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut out_pnl,
            &mut out_stats,
            "BTCUSDT",
            13.0,
        );
        assert_eq!(res, 0);
        assert_eq!(out_stats[0], 0.0);
    }

    #[test]
    fn test_backtest_native_nan_and_infinite_closes() {
        let _entorno = entorno_replay::nativo();
        let closes = vec![f64::NAN, f64::INFINITY, 100.0, 105.0, 102.0];
        let highs = vec![110.0; 5];
        let lows = vec![90.0; 5];
        let volumes = vec![1000.0; 5];
        let cfg = SuperGenotype::default();
        let mut out_pnl = vec![0.0; 5];
        let mut out_stats = vec![0.0; STATS_LEN];

        let _ = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut out_pnl,
            &mut out_stats,
            "BTCUSDT",
            13.0,
        );
        assert!(out_stats[2].is_finite());
        assert!(out_stats[3].is_finite());
    }

    /// F3.7 — GOLDEN TEST: misma entrada ⇒ EXACTAMENTE las mismas 8 stats.
    /// Serie determinista (LCG xorshift) + baseline de fees fijas; capturamos
    /// el vector completo y lo congelamos bit a bit. Si alguien introduce
    /// no-determinismo (iteración de HashMap, RNG sin semilla, reordenación
    /// de operaciones float), este test explota — el backtest es evidencia
    /// forense y las evidencias no mutan entre corridas.
    #[test]
    fn golden_backtest_determinism() {
        // Publicar un vector vacío no borra las fichas y sí cambia la generación.
        let _entorno = entorno_replay::nativo();

        let n = 500;
        let mut closes = Vec::with_capacity(n);
        let mut highs = Vec::with_capacity(n);
        let mut lows = Vec::with_capacity(n);
        let mut volumes = Vec::with_capacity(n);
        // LCG determinista: mismo seed ⇒ misma serie, siempre.
        let mut seed: u64 = 0xDEADBEEF;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / u32::MAX as f64) - 0.5
        };
        let mut p = 60000.0;
        for _ in 0..n {
            p *= 1.0 + next() * 0.002; // ±0.1% random walk
            closes.push(p);
            highs.push(p * 1.001);
            lows.push(p * 0.999);
            volumes.push(50.0 + next() * 100.0);
        }

        let cfg = SuperGenotype::new_baseline(0.0002, 0.0005);
        let mut out_pnl = vec![0.0; n];
        let mut out_stats = vec![0.0; STATS_LEN];
        let trades = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut out_pnl,
            &mut out_stats,
            "GOLDEN",
            1000.0,
        );

        // Hash de estabilidad: dos corridas con la MISMA serie deben coincidir
        // bit a bit (ejecutamos de nuevo y comparamos los 8 stats + trades).
        let mut out_pnl2 = vec![0.0; n];
        let mut out_stats2 = vec![0.0; STATS_LEN];
        let trades2 = run_backtest_native(
            &closes,
            &highs,
            &lows,
            &volumes,
            &cfg,
            &mut out_pnl2,
            &mut out_stats2,
            "GOLDEN",
            1000.0,
        );
        assert_eq!(trades, trades2, "número de trades debe ser determinista");
        for i in 0..STATS_LEN {
            assert_eq!(
                out_stats[i].to_bits(),
                out_stats2[i].to_bits(),
                "stat[{i}] difiere entre corridas idénticas — no-determinismo detectado"
            );
        }

        // Golden congelado: los valores capturados en la primera corrida
        // certificada. Cualquier cambio INTENCIONADO del motor implica
        // re-certificar y actualizar este vector conscientemente.
        // Los asserts usan bits exactos — evidencia forense, no aproximada.
        //
        // (Ola XLI·D1, re-certificación 2026-09-26) La serie neutra sin
        // modelo ML ahora ejecuta su SONDA de arranque (2 trades mínimos) y
        // luego B3.25 veta todo lo demás: doctrina D-751b/D-750 — sin la
        // sonda, sin trades ⇒ sin evidencia ⇒ el motor jamás arrancaría
        // (oráculo 0/144 pre-reparación). El capital tras la sonda es el
        // verificado en la corrida de re-certificación.
        // (Ola XLIV, re-certificación 2026-09-28) UNA sonda a la vez: antes la
        // sonda sin roster abría 2 posiciones en slots distintos antes del
        // primer cierre (trade_count sólo sube al cerrar). Con el límite de
        // una posición abierta por moneda sin modelo, la serie neutra ejecuta
        // exactamente UNA sonda y B3.25 veta el resto.
        assert_eq!(
            trades, 1,
            "golden baseline: serie neutra ejecuta exactamente su sonda de arranque (D-1) y B3.25 veta el resto"
        );
        // Bits exactos de la re-certificación XLII: la sonda cerró +2 trades
        // con las puertas z-tipificadas de flujo/campo (1000.02270273). Cada
        // cambio INTENCIONADO del motor re-certifica conscientemente.
        // (Ola XLIV, re-certificación 2026-09-28) Las EWMAs del CVD, la marea
        // y la entropía se corrigen por sesgo y exigen 30 eventos efectivos
        // antes de tipificar: en el arranque ya no hay z inflados (≈ ±22 tras
        // un evento), así que los gates caen a sus literales y la sonda cierra
        // sus 2 trades en ticks distintos: 1000.02270273 → 1000.02416152.
        // Con la sonda única (arriba): 1000.02416152 → 1000.06363447.
        // (CL-32, re-certificación 2026-09-29) Las escalas por debajo del
        // intervalo entre eventos del replay (30 ticks por vela de 60 s, uno
        // cada 2 s) ya no gobiernan la fusión ni la masa espectral: sólo
        // repetían el último tick. La sonda sigue siendo la única operación
        // y cierra en otro punto: 1000.06363447 → 1001.04880404. CL-30
        // (persistencia por bloques) y CL-31 (rama 15) no mueven el golden.
        // (CL-34, re-certificación 2026-09-29) El trailing mide en la
        // dispersión del horizonte de la posición, no en el ATR de 1 minuto.
        // La sonda es un corto a τ = 12 h: antes el trailing, armado a
        // +15,5 %, dejaba el stop a 0,05 % del precio y cerraba por
        // FORCE_TRAIL en el pico (+15,53 %, 5,7 h); ahora cierra por TP
        // (+21,71 %, 8,1 h). La sonda sigue siendo la única operación:
        // 1001.04880404 → 1001.47074438. CL-33 no mueve el golden.
        // (CL-35, re-certificación 2026-09-30) La masa espectral pesa sólo lo
        // observado. A los 2 s de replay la τ* de la sonda ya no sale en 12 h
        // (la ponían escalas que aún no habían visto su τ), sino en el piso
        // de 30 s. La sonda sigue siendo un corto y la única operación, y
        // cierra por TRAIL_HIT a +0,64 % tras 848 s:
        // 1001.47074438 → 1000.04427745.
        // (CL-71, re-certificación 2026-10-11) El ATR de las decisiones es el
        // rango equivalente de la σ de 60 s (varianza realizada de r60 sobre
        // una rejilla de 1 s), sin el trinquete intra-vela ni el suelo de
        // 10 pb, y la gestión pierde su suelo literal de 10 pb (queda el gen).
        // El ATR se recalcula en cada evento (σ̂60 con la vela abierta) con
        // una envolvente que sólo sube, √(8/π)·R_abierta/q99, para no quedarse
        // en la escala de calma ante un choque. La sonda sigue siendo la única
        // operación; su gestión ve otro ATR y cierra con algo menos de
        // beneficio: 1000.04427745 → 1000.04298628.
        // (CL-98, re-certificación 2026-10-12) D4 (ADR-0016): la sonda es la
        // orden mínima del símbolo, no el Kelly de arranque en frío. Sigue
        // siendo la única operación (trades == 1, arriba); con el nocional
        // mínimo el beneficio pasa de 0,04299 a 0,02649 USD (×0,616):
        // 1000.04298628 → 1000.02648643.
        // (CL-98b, re-certificación 2026-10-12, revisión del PR #61, F1) La
        // orden mínima es la del LOTE: el fixture es BTCUSDT a ~60 000 USD
        // con paso y cantidad mínima de 0,001 BTC, así que la orden mínima
        // que el exchange acepta son 0,001 BTC ≈ 60 USD, no 5,10 USD (0,000085
        // BTC, que el ejecutor redondea a 0). La sonda sigue siendo la única
        // operación, con el mismo recorrido, y el beneficio escala con el
        // nocional (×11,76 = 60/5,10): 1000.02648643 → 1000.31148491.
        // (Ola Ω220, recertificación 2026-10-23) Fees sobre el nocional
        // contabilizado q*precio físico. El candidato 25dcb mantuvo una
        // sonda y dos corridas idénticas, pero observó este nuevo bit de
        // capital. Su aceptación exige además el oráculo cfg(test) de
        // entrada/recibo/cash por evento y cierre terminal sin MTM arriba;
        // no basta con sustituir el saldo congelado.
        assert_eq!(out_stats[2].to_bits(), 4652010048665245399u64);
    }
}
