//! Unico puente observado para entrenamiento y referencia/servicio.
use super::{
    Result, bad,
    contract::{Contract, Instrument},
    replay::{EnginePath, TraceCall},
    require,
};
use god_engine_core::{
    GodEngineCore,
    ml_inference::{NanoForest, macro_ml_features},
};
use quantum_arena::{
    GlobalArena,
    symbol_registry::{self, SymbolSpec},
};
use std::{collections::BTreeMap, sync::atomic::Ordering};

pub type Microstructure = fn(f64, f64, f64, f64) -> (f64, f64);
pub struct CorePath {
    contract: Contract,
    core: Option<GodEngineCore>,
    micro: Microstructure,
    registry_generation: u64,
    indices: BTreeMap<String, usize>,
    last: BTreeMap<String, TraceCall>,
    quotes: BTreeMap<String, (super::Quote, u64)>,
    epoch: u64,
    /// Marca global del feed antes de este replay; se devuelve al soltarlo.
    feed_parado_antes: bool,
}
/// `reset_epoch` para el feed de TODO el proceso (así el core no puede abrir). Sin devolver la
/// marca, cualquier otro core del mismo proceso se quedaba sin entradas (golden_backtest_determinism).
impl Drop for CorePath {
    fn drop(&mut self) {
        if self.core.is_some() && !self.feed_parado_antes {
            quantum_arena::feed_health::clear();
        }
    }
}
impl CorePath {
    pub fn new(c: &Contract, instruments: Vec<Instrument>, micro: Microstructure) -> Result<Self> {
        c.validate()?;
        require(
            instruments.len() == c.universe.len()
                && instruments.iter().all(|i| c.universe.contains(&i.symbol)),
            "metadatos no cubren universo fijado",
        )?;
        let mut specs = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for i in instruments {
            require(
                seen.insert(i.symbol.clone())
                    && [i.step_size, i.tick_size, i.min_qty, i.min_notional]
                        .iter()
                        .all(|v| v.is_finite() && *v > 0.0)
                    && i.maker_fee.is_finite()
                    && i.taker_fee.is_finite()
                    && i.maker_fee >= 0.0
                    && i.taker_fee >= 0.0
                    && i.max_leverage > 0,
                "metadatos instrumento invalidos",
            )?;
            specs.push(SymbolSpec {
                symbol: i.symbol,
                step_size: i.step_size,
                tick_size: i.tick_size,
                min_qty: i.min_qty,
                min_notional: i.min_notional,
                max_leverage: i.max_leverage,
                maker_fee: i.maker_fee,
                taker_fee: i.taker_fee,
                is_shadow: false,
            });
        }
        symbol_registry::update_registry(specs);
        let mut indices = BTreeMap::new();
        for symbol in &c.universe {
            let index =
                symbol_registry::try_index(symbol).ok_or_else(|| bad("indice simbolo AUSENTE"))?;
            require(
                symbol_registry::try_symbol(index).as_deref() == Some(symbol.as_str()),
                "registro inverso discrepante",
            )?;
            indices.insert(symbol.clone(), index);
        }
        Ok(Self {
            contract: c.clone(),
            core: None,
            micro,
            registry_generation: symbol_registry::generacion(),
            indices,
            last: BTreeMap::new(),
            quotes: BTreeMap::new(),
            epoch: 0,
            feed_parado_antes: false,
        })
    }
    fn index(&self, symbol: &str) -> Result<usize> {
        require(
            symbol_registry::generacion() == self.registry_generation,
            "registro cambio durante replay",
        )?;
        let index = *self
            .indices
            .get(symbol)
            .ok_or_else(|| bad("simbolo fuera de registro fijado"))?;
        require(
            symbol_registry::try_index(symbol) == Some(index)
                && symbol_registry::try_symbol(index).as_deref() == Some(symbol),
            "registro inverso cambio",
        )?;
        Ok(index)
    }
    pub fn core(&self) -> Result<&GodEngineCore> {
        self.core.as_ref().ok_or_else(|| bad("core sin epoca"))
    }
}
impl EnginePath for CorePath {
    fn minimum_warmup_ms(&self) -> u64 {
        god_engine_core::stateful_engine::OBSERVED_WARMUP_MS
    }

    fn reset_epoch(&mut self, epoch: u64) -> Result<()> {
        if self.core.is_some() {
            self.check()?;
        }
        let arena = GlobalArena::build_in_own_stack(self.contract.parameters.capital);
        let mut core = GodEngineCore::new(arena);
        core.applied_generation.store(u64::MAX, Ordering::Relaxed);
        core.model_rx = None;
        core.set_drift_entry_veto(true);
        if self.core.is_none() {
            self.feed_parado_antes = quantum_arena::feed_health::is_stalled();
        }
        quantum_arena::feed_health::stall();
        self.core = Some(core);
        self.last.clear();
        self.quotes.clear();
        self.epoch = epoch;
        self.check()
    }
    fn call(&mut self, call: &TraceCall, omni: &[f64; 54]) -> Result<()> {
        // Estas guardas preceden a TODA mutacion de arena/core, tambien en trades.
        call.validate()?;
        require(call.epoch == self.epoch, "llamada de otra epoca")?;
        if call.is_trade {
            let (quote, observed_at) = self
                .quotes
                .get(&call.symbol)
                .ok_or_else(|| bad("trade sin libro previamente aceptado por el puente"))?;
            require(
                quote == &call.quote
                    && call.available_ms >= *observed_at
                    && call.available_ms - *observed_at <= self.contract.parameters.quote_ttl_ms,
                "trade reemplaza el libro observado o usa una cotizacion futura/vencida",
            )?;
        }
        require(omni.iter().all(|v| v.is_finite()), "macro no finito")?;
        let coin = self.index(&call.symbol)?;
        let core = self
            .core
            .as_mut()
            .ok_or_else(|| bad("core no inicializado"))?;
        require(
            coin < core.feature_engines.len() && coin < core.arena.coins.len(),
            "indice core no disponible",
        )?;
        let fe = &core.feature_engines[coin];
        require(
            fe.tick_count < u64::MAX && (fe.tick_count == 0 || call.available_ms >= fe.current_ts),
            "reloj/contador core no admisible",
        )?;
        let feature_volume = if call.is_trade { call.trade_qty } else { 0.0 };
        fe.preflight_observed_tick(call.quote.mid(), feature_volume, call.available_ms)
            .map_err(|e| bad(&format!("preflight de features: {e:?}")))?;
        require(
            (call.quote.mid() * feature_volume).is_finite(),
            "volumen derivado no finito",
        )?;
        let before = fe.tick_count;
        let (obi, micro) = (self.micro)(
            call.quote.bid,
            call.quote.bid_qty,
            call.quote.ask,
            call.quote.ask_qty,
        );
        require(
            obi.is_finite() && micro.is_finite(),
            "microestructura compartida no finita",
        )?;
        self.check()?;
        let core = self
            .core
            .as_mut()
            .ok_or_else(|| bad("core no inicializado"))?;
        core.arena
            .update_l2_depth(coin, call.quote.bid_qty, call.quote.ask_qty);
        let emissions = core.process_event(
            coin,
            call.is_trade,
            false, // is_kline_closed: las velas se forman dentro de StatefulEngine.
            !call.is_trade,
            call.current_price,
            call.trade_qty,
            call.quote.bid,
            call.quote.ask,
            call.quote.bid_qty,
            call.quote.ask_qty,
            obi,
            micro,
            call.available_ms,
            false,
            omni,
            call.maker,
        );
        require(
            emissions.0.is_none() && emissions.1.is_none(),
            "replay emitio una orden",
        )?;
        let fe = &core.feature_engines[coin];
        require(
            fe.tick_count == before + 1 && fe.current_ts == call.available_ms,
            "core no admitio el avance de features",
        )?;
        if !call.is_trade {
            self.quotes
                .insert(call.symbol.clone(), (call.quote.clone(), call.available_ms));
        }
        self.last.insert(call.symbol.clone(), call.clone());
        self.check()
    }
    fn liquidation(
        &mut self,
        symbol: &str,
        event_ms: u64,
        trade_ms: u64,
        buy: bool,
        notional: f64,
    ) -> Result<()> {
        self.index(symbol)?;
        self.core
            .as_mut()
            .ok_or_else(|| bad("core sin epoca"))?
            .observe_liquidation(god_engine_core::liquidation_feed::LiquidationObservation {
                symbol: symbol.into(),
                event_time_ms: event_ms,
                trade_time_ms: trade_ms,
                is_buy: buy,
                reported_filled_notional: notional,
            })
            .map_err(bad)?;
        self.check()
    }
    fn vector(&mut self, symbol: &str, omni: &[f64; 54]) -> Result<(Vec<f32>, Vec<usize>)> {
        let coin = self.index(symbol)?;
        let core = self.core()?;
        let fe = &core.feature_engines[coin];
        let last = self
            .last
            .get(symbol)
            .ok_or_else(|| bad("vector sin evento aceptado"))?;
        // Layout de servicio: core/lib.rs:6721-6733; nunca se usan marks como macro.
        let mut vector = vec![0.0; NanoForest::ML_VECTOR_DIM];
        vector[..34].copy_from_slice(&fe.get_universal_features());
        vector[34..44].copy_from_slice(&fe.get_spectral_ml_features());
        vector[44..].copy_from_slice(&macro_ml_features(omni));
        let mut sanitized = Vec::new();
        for (i, v) in vector.iter_mut().enumerate() {
            if !v.is_finite() {
                *v = 0.0;
                sanitized.push(i);
            }
        }
        let tensor = core.build_54d_tensor(
            coin,
            last.quote.bid_qty,
            last.quote.ask_qty,
            last.quote.mid(),
            omni,
        );
        for i in 0..34 {
            let expected = if tensor[i].is_finite() {
                tensor[i]
            } else {
                0.0
            };
            require(
                vector[i] as f64 == expected,
                "divergencia tensor/vector del core",
            )?;
        }
        Ok((vector, sanitized))
    }
    fn check(&self) -> Result<()> {
        let core = self.core()?;
        require(
            symbol_registry::generacion() == self.registry_generation,
            "universo cambio",
        )?;
        require(
            core.arena.unified_capital.load(Ordering::Relaxed) == self.contract.parameters.capital
                && !core.arena.kill_switch_active.load(Ordering::Relaxed)
                && quantum_arena::feed_health::is_stalled()
                && core
                    .arena
                    .coins
                    .iter()
                    .all(|coin| !coin.positions.is_any_open()),
            "capital/posiciones/bloqueo de replay alterados",
        )
    }
}

pub fn identical_vectors(a: &[f32], b: &[f32], sa: &[usize], sb: &[usize]) -> Result<()> {
    require(
        a.len() == NanoForest::ML_VECTOR_DIM && b.len() == a.len() && sa == sb,
        "dimension o saneos divergentes",
    )?;
    for (x, y) in a.iter().zip(b) {
        require(
            x.is_finite() && y.is_finite() && x == y,
            "paridad completa sin tolerancia rota",
        )?;
    }
    Ok(())
}
