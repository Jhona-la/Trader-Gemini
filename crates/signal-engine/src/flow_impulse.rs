use strategy_core::{SignalIntent, SignalType};

/// MOTOR DE IMPULSO DE FLUJO.
///
/// Convierte microestructura cruda —desequilibrio del libro (OBI),
/// desequilibrio de flujo de órdenes (OFI), intensidad de auto-excitación de
/// Hawkes y entropía— en una opinión direccional continua con su confianza.
///
/// # U-ERR-1 (ERRADICACIÓN DEL BINARIO DE HORIZONTE)
///
/// Se llamaba `TurboScalpEngine` (`turbo_scalper.rs`) y su documentación
/// prometía «máxima frecuencia operativa manteniendo un 100% de tasa de
/// acierto»: una etiqueta de banda de horizonte más una afirmación de
/// rendimiento que ninguna medición forense respalda. Ninguna de las dos
/// describía la función real del motor, que no contiene ninguna escala
/// temporal en su regla: pondera flujo por pesos genómicos, penaliza por
/// entropía y exige significación estadística. El horizonte que emitía era
/// `TradeHorizon::Continuous` (enum retirado en LG-29). Nombre y documentación ahora dicen qué mide.
#[derive(Clone, Default)]
#[repr(C, align(64))]
pub struct FlowImpulseEngine {
    registry: Option<std::sync::Arc<omniscient_registry::OmniscientRegistry>>,
}

impl std::fmt::Debug for FlowImpulseEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlowImpulseEngine").finish()
    }
}

impl FlowImpulseEngine {

    /// H2-7 (RONDA 3) — LAS TRES GANANCIAS DEL FLUJO, PINNADAS JUNTAS.
    ///
    /// El hallazgo original leía «tres calibraciones del mismo flujo
    /// (espectral ×2, vote ×0.8, vivo /1e-3)» como una paridad rota. La
    /// pata ROTA era la tercera: el divisor 1e-3 del camino vivo saturaba
    /// a signum — reparado por #666 (H2-2, tanh natural ×1.0 sobre la
    /// escala O(1) del tensor). Las dos restantes son DISEÑO deliberado
    /// sobre escalas de entrada DISTINTAS, y viven aquí como constantes
    /// nombradas para que la paridad sea auditable de un vistazo (el
    /// contrato `h2_7_paridad_de_ganancias_pinned` las fija):
    ///
    /// | camino            | entrada                 | escala      | ganancia |
    /// |-------------------|-------------------------|-------------|----------|
    /// | voto_espectral    | momentum_z por escala   | z (±10)     | 2.0      |
    /// | vote (legado)     | obi + ofi               | O(1) (±3)   | 0.8      |
    /// | evaluate (vivo)   | flow_tensor ponderado   | O(1)        | 1.0      |
    ///
    /// Unificarlas en una constante compartida sería un ERROR de
    /// calibración: una z de 1.0 y un flujo O(1) de 1.0 no son el mismo
    /// fenómeno físico. Si una ola futura toca UNA de estas ganancias,
    /// debe tocar su entrada en el contrato y anunciarlo al consejo.
    pub const GANANCIA_VOTO_ESPECTRAL: f64 = 2.0;

    /// #657 (F2-A2): ganancia canónica del camino de voto legado — el
    /// flujo O(1) de microestructura entra con pendiente suave (la mitad
    /// de respuesta |voto|=0.5 llega en |obi+ofi|≈0.69, régimen normal
    /// aún moderado; la saturación sólo en cascadas extremas clamp ±3).
    pub const GANANCIA_FLUJO: f64 = 0.8;

    /// #649 (Ola 49) — VOTO ESPECTRAL del impulso de flujo, kernel-honesto:
    /// `voto_k = tanh(2·x(τ_k)) · excitacion_hawkes_norm(ratio)`. El tensor
    /// de flujo x(τ_k) YA es la agregación del flujo en la banda τ_k — la
    /// per-escala vive en él, no en un kernel. La excitación Hawkes (exceso
    /// real λ/μ̂ sobre SS) modula la convicción GLOBAL: un impulso de flujo
    /// en régimen normal no convence; en cascada, sí.
    ///
    /// Lo que ELIMINA (auditor A): el kernel e^{−β·τ_s} con τ en segundos
    /// mataba el voto en [30 s, 12 h] (e^{−15}…) y se contaba DOS veces
    /// (dentro de excitacion_k y otra vez en confianza ⇒ e^{−2βτ}); la
    /// malla hardcodeada 1e-6·4^k ms ni siquiera coincidía con la del
    /// espectro. El escalón de sign() se vuelve tanh (continuidad).
    /// Observacional: el voto vivo queda bit a bit (T-1 cero).
    pub fn voto_espectral(
        desplazamientos: &[f64; 32],
        ratio_lambda_mu: f64,
    ) -> crate::voto_espectral::VotoEspectral {
        // R4-C1 (#659 paridad sombra/vivo): la CALMA se abstiene — sin el
        // .max(0.0) la excitación negativa INVERTÍA el sentido de cada
        // escala dentro del consenso espectral vivo.
        let excitacion = crate::hawkes_bessel::excitacion_hawkes_norm(ratio_lambda_mu).max(0.0);
        let mut por_escala = [0.0f64; 32];
        for k in 0..32 {
            let x = desplazamientos[k];
            if !x.is_finite() {
                continue;
            }
            // Respuesta AGUDA del tensor de flujo: el impulso es la
            // característica más nítida del flujo (pendiente ×2 del tanh).
            // H2-7: la entrada son Z-SCORES de momentum_z (clamp ±10) —
            // NO la misma escala que GANANCIA_FLUJO del camino `vote`
            // (obi+ofi O(1)); las ganancias difieren por DISEÑO sobre
            // escalas distintas. El contrato h2_7 las fija juntas.
            por_escala[k] = ((x.clamp(-10.0, 10.0) * Self::GANANCIA_VOTO_ESPECTRAL).tanh()
                * excitacion)
                .clamp(-1.0, 1.0);
        }
        crate::voto_espectral::VotoEspectral::desde_arr(&por_escala)
    }

    /// Infiere la intención direccional a partir del impulso de flujo (O(1)).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_flow_impulse(
        arena: &quantum_arena::GlobalArena,
        obi: f64,
        ofi: f64,
        hawkes_ratio: f64,
        entropy: f64,
        _current_price: f64,
        _atr_pct: f64,
        _event_time_ms: u64,
    ) -> Option<SignalIntent> {
        // FIX #683: Validar finitud de parámetros entrantes
        if !obi.is_finite() || !ofi.is_finite() || !hawkes_ratio.is_finite() || !entropy.is_finite()
        {
            return None;
        }

        use std::sync::atomic::Ordering;
        let w_obi = arena.config.weight_obi.load(Ordering::Relaxed);
        let w_ofi = arena.config.weight_ofi.load(Ordering::Relaxed);

        // Tensor math: Map inputs to continuous activation space (-1.0 to 1.0) using genomic weights
        const SS_RATIO: f64 = crate::hawkes_bessel::STEADY_STATE_RATIO;
        let flow_tensor = (obi * w_obi + ofi * w_ofi) / (w_obi + w_ofi).max(0.01);
        // #663 (G2-2): el tensor de excitación es el EXCESO λ/μ̂ sobre
        // el estado estacionario (misma moneda de la casa que #649):
        // 0 en régimen normal (abstención), >0 sólo en cascada, y la
        // calma se recorta a 0 (no excita). Antes el ratio CRUDO
        // (SS=1.6) hacía que coherence y z_score no valieran 0 jamás —
        // el motor vivía encendido en régimen normal.
        let excitement_tensor =
            crate::hawkes_bessel::excitacion_hawkes_norm(hawkes_ratio)
                .max(0.0);
        // Coherence: Flow magnitude and Hawkes Excitement intensity (Symmetric for Long & Short)
        let coherence = (flow_tensor.abs() * excitement_tensor).sqrt();

        // Direction vector: continua C¹ (tanh) sobre la escala NATURAL del
        // flujo O(1). #666 (H2-2): el divisor 1e-3 de la era del
        // desplazamiento crudo saturaba a signum encubierto (entradas
        // |flow|>0.005 ⇒ ±0.9999) — misma escala que trend_runner #664.
        // H2-7: ésta es la TERCERA ganancia del flujo (×1.0 natural sobre
        // flow_tensor O(1)) — ver tabla en GANANCIA_VOTO_ESPECTRAL y el
        // contrato h2_7_paridad_de_ganancias_pinned.
        // Flujo neutro (|flow| ≤ 1e-6) no emite señal direccional.
        if flow_tensor.abs() <= 1e-6 {
            return None;
        }
        let direction_tensor = flow_tensor.tanh();

        // Entropy penalty: higher entropy exponentially decays the confidence (using genomic poly constants)
        let poly_a = arena.config.tensor_poly_a.load(Ordering::Relaxed);
        let entropy_decay = (1.0 - (entropy * (poly_a * 10.0))).max(0.0).tanh();

        // Continuous confidence tensor
        let confidence = (coherence * entropy_decay * 2.0).tanh();

        // --- V7: STATISTICAL SIGNIFICANCE FILTER (Zero-Latency Math) ---
        let poly_b = arena.config.tensor_poly_b.load(Ordering::Relaxed);
        let dynamic_z_score_threshold = 1.0 + (entropy * (poly_b * 100.0));

        // Z-Score proxy basado en el tensor de excitación (Hawkes process) con protección contra división por cero
        let turbo_z_score_stdev = arena
            .config
            .turbo_z_score_stdev
            .load(Ordering::Relaxed)
            .max(1e-6);
        // Z-gate (#663 G2-2): sobre el EXCESO bruto (ratio−SS)/SS — el σ
        // del genoma (turbo_z_score_stdev) estaba calibrado en escala de
        // ratio; expresado en unidades de exceso se divide por SS=1.6.
        // En régimen normal (ratio≈SS) el exceso es 0 ⇒ z=0 ⇒ abstención
        // (antes el ratio crudo daba z≈0.64 de línea base y el motor
        // disparaba en cualquier pico normal por encima de ratio 2.7).
        let exceso_bruto = if hawkes_ratio.is_finite() && hawkes_ratio > 0.0 {
            (hawkes_ratio - SS_RATIO) / SS_RATIO
        } else {
            0.0
        };
        let z_score = exceso_bruto.max(0.0) / (turbo_z_score_stdev / SS_RATIO);
        let is_statistically_significant =
            z_score > dynamic_z_score_threshold;

        let turbo_coherence_threshold = arena
            .config
            .turbo_coherence_threshold
            .load(Ordering::Relaxed);
        // AGY-AUD-002: confidence gates signal CONTINUOUSLY, not as a binary
        // switch at 0.50. The downstream TensorVoteOrchestrator and council
        // apply genómic thresholds — this layer should not collapse a continuous
        // tensor to a boolean veto. Statistical significance and coherence
        // still gate the signal; confidence scales the intent's strength.
        if is_statistically_significant && coherence > turbo_coherence_threshold
        {
            let signal_type = if direction_tensor > 0.0 {
                SignalType::Long
            } else {
                SignalType::Short
            };

            // F1-120: Sanitización causal y fail-closed de la duración esperada de la señal.
            // Eliminado el suelo literal arbitrario .max(15_000) que anulaba valores genómicos
            // en [10_000, 15_000). Si raw_base no es finito o <= 0, fallar cerrado (None).
            let raw_base = arena.config.base_duration_ms.load(Ordering::Relaxed);
            if !raw_base.is_finite() || raw_base <= 0.0 {
                return None;
            }
            let base_duration = raw_base as u64;

            return Some(SignalIntent {
                signal: signal_type,
                confidence,
                expected_duration_ms: base_duration,
                ..Default::default()
            });
        }
        None
    }

    /// Voto puro a partir de microestructura saneada (compartido por el
    /// camino global legado de `evaluate` y el escopado por moneda de
    /// `evaluate_for_coin`).
    #[inline(always)]
    pub fn vote(obi: f64, ofi: f64, hawkes: f64) -> f64 {
        // FIX #683: Sanitizar lecturas de registros
        let safe_obi = if obi.is_finite() { obi } else { 0.0 };
        let safe_ofi = if ofi.is_finite() { ofi } else { 0.0 };
        let safe_hawkes = if hawkes.is_finite() && hawkes >= 0.0 {
            hawkes
        } else {
            1.0
        };

        // #657 (F2-A2) — ERRADICACIÓN sombra/vivo: la MISMA moneda del
        // voto espectral #649 — excitación = exceso λ/μ̂ sobre
        // STEADY_STATE_RATIO. El umbral 1.2 fijo era TAUTOLÓGICO (1.2 <
        // SS ⇒ gate abierto en régimen normal) y los cortes 0.2 eran
        // escalones C⁰. La calma se abstiene (excit ≥ 0 — la firma
        // negativa se unifica con hawkes en la ola F2-A4); el flujo
        // entra continuo con la ganancia canónica del motor (H2-7:
        // constante asociada, pinneada junto a las otras dos).
        let excit = crate::hawkes_bessel::excitacion_hawkes_norm(safe_hawkes);
        if excit <= 0.0 {
            return 0.0;
        }
        let flow = (safe_obi + safe_ofi).clamp(-3.0, 3.0);
        (flow * Self::GANANCIA_FLUJO).tanh() * excit
    }
}

impl strategy_core::QuantumStrategy for FlowImpulseEngine {
    fn name(&self) -> &str {
        "FlowImpulseEngine"
    }

    fn init(
        &mut self,
        registry: std::sync::Arc<omniscient_registry::OmniscientRegistry>,
    ) -> Result<(), String> {
        self.registry = Some(registry);
        Ok(())
    }

    fn evaluate(&self) -> f64 {
        // TENSORG1 (P1.2): get_value_raw devuelve el mismo valor bit a bit
        // que get(...).map(|p| p.get_value()) sin clonar el Arc.
        let obi = self
            .registry
            .as_ref()
            .and_then(|r| {
                r.get_value_raw("order_book_imbalance")
                    .or_else(|| r.get_value_raw("orderbook_imbalance"))
            })
            .unwrap_or(0.0);
        let ofi = self
            .registry
            .as_ref()
            .and_then(|r| r.get_value_raw("order_flow_imbalance"))
            .unwrap_or(0.0);
        let hawkes = self
            .registry
            .as_ref()
            .and_then(|r| r.get_value_raw("hawkes_intensity"))
            .unwrap_or(1.0);

        Self::vote(obi, ofi, hawkes)
    }

    /// MOD2/7-009 (INFORME DECIMOCUARTO): esta estrategia no sobreescribía
    /// `evaluate_for_coin` y delegaba en `evaluate()`, que lee el registry
    /// GLOBAL — el voto de la moneda N se computaba con los datos de la
    /// ÚLTIMA moneda que escribió el global. Ahora: el voto usa los datos
    /// PER-COIN que el core publica en cada tick (`{sym}_key` / `c{id}:key`,
    /// ver `set_reg` en GodEngineCore::process_tick_dual). Sin datos
    /// per-coin, el slot 0 (BTC, escritor convencional del global) conserva
    /// el camino legado; cualquier otra moneda devuelve NEUTRO — voto
    /// neutralizado para no contaminar cross-coin (MOD2/7-009).
    fn evaluate_for_coin(&self, coin_id: usize, symbol: &str) -> f64 {
        let Some(r) = self.registry.as_ref() else {
            return 0.0;
        };
        // P5 (Camino Caliente): Lectura cero-alocaciones mediante get_scoped_val_strict (0 heap bytes)
        let obi = r.get_scoped_val_strict(Some(symbol), Some(coin_id), "order_book_imbalance")
            .or_else(|| r.get_scoped_val_strict(Some(symbol), Some(coin_id), "orderbook_imbalance"));
        let ofi = r.get_scoped_val_strict(Some(symbol), Some(coin_id), "order_flow_imbalance");
        let hawkes = r.get_scoped_val_strict(Some(symbol), Some(coin_id), "hawkes_intensity");

        match (obi, ofi, hawkes) {
            (Some(o), Some(f), Some(h)) => Self::vote(o, f, h),
            _ if coin_id == 0 => self.evaluate(),
            _ => 0.0, // voto neutralizado para no contaminar cross-coin (MOD2/7-009)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flujo_neutro_no_emite_intencion() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        // Flujo neutro (obi = 0, ofi = 0) debe retornar None (no forzar Long)
        let signal =
            FlowImpulseEngine::evaluate_flow_impulse(&arena, 0.0, 0.0, 1.0, 0.1, 60000.0, 0.005, 1000);
        assert!(
            signal.is_none(),
            "Flujo plano debe retornar None y no forzar Long"
        );
    }

    #[test]
    fn impulso_bajista_es_simetrico() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        // #663: ratio FÍSICO de cascada (+6.4 ⇒ exceso 3σ sobre SS=1.6).
        // El −3.0 viejo era una intensidad negativa (no física) que sólo
        // pasaba el z-gate por leer el ratio CRUDO sin cero en SS.
        let signal = FlowImpulseEngine::evaluate_flow_impulse(
            &arena, -0.9, -0.9, 6.4, 0.01, 60000.0, 0.005, 1000,
        );
        assert!(
            signal.is_some(),
            "Flujo bajista extremo con cascada debe emitir señal"
        );
        assert_eq!(
            signal.unwrap().signal,
            SignalType::Short,
            "Debe ser señal Short"
        );
    }

    /// #663 (G2-2): el camino VIVO del flow_impulse se abstiene en
    /// régimen normal y en calma — la excitación es el EXCESO sobre SS,
    /// no el ratio crudo. Antes ratio=SS daba z≈0.64 de línea base.
    #[test]
    fn qo_663_regimen_normal_y_calma_abstienen_flow_impulse() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        // Régimen normal (λ/μ̂ = SS = 1.6): exceso 0 ⇒ None.
        assert!(FlowImpulseEngine::evaluate_flow_impulse(
            &arena, 0.8, 0.8, 1.6, 0.1, 60000.0, 0.005, 1000,
        )
        .is_none());
        // Calma profunda (λ/μ̂ = 0.5): exceso negativo recortado ⇒ None.
        assert!(FlowImpulseEngine::evaluate_flow_impulse(
            &arena, 0.8, 0.8, 0.5, 0.1, 60000.0, 0.005, 1000,
        )
        .is_none());
        // Cascada clara (λ/μ̂ = 6.4 ⇒ exceso 3, z = 3/1.5625 = 1.92):
        // debe emitir.
        assert!(FlowImpulseEngine::evaluate_flow_impulse(
            &arena, 0.8, 0.8, 6.4, 0.01, 60000.0, 0.005, 1000,
        )
        .is_some());
    }

    #[test]
    fn inmunidad_a_nan() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let signal = FlowImpulseEngine::evaluate_flow_impulse(
            &arena,
            f64::NAN,
            0.0,
            1.0,
            0.1,
            60000.0,
            0.005,
            1000,
        );
        assert!(signal.is_none());
    }

    #[test]
    fn evalua_desde_el_registro() {
        let registry = std::sync::Arc::new(omniscient_registry::OmniscientRegistry::new());
        registry.set("order_book_imbalance", 0.5);
        registry.set("order_flow_imbalance", 0.4);
        registry.set("hawkes_intensity", 1.8);

        let mut engine = FlowImpulseEngine::default();
        assert!(strategy_core::QuantumStrategy::init(&mut engine, registry).is_ok());

        let eval = strategy_core::QuantumStrategy::evaluate(&engine);
        assert!(
            eval > 0.0,
            "Flujo e intensidad alcista deben generar señal positiva"
        );
        assert!(eval <= 1.0);
    }

    /// MOD2/7-009: una moneda sin datos per-coin NO hereda el global (que
    /// contiene los datos de la última moneda que escribió): voto NEUTRO.
    #[test]
    fn mod2_7_009_coin_sin_datos_per_coin_vota_neutral() {
        let registry = std::sync::Arc::new(omniscient_registry::OmniscientRegistry::new());
        // Sólo claves GLOBALES (p.ej. escritas por otra moneda):
        registry.set("order_book_imbalance", -0.9);
        registry.set("order_flow_imbalance", -0.8);
        registry.set("hawkes_intensity", 2.0);

        let mut engine = FlowImpulseEngine::default();
        assert!(strategy_core::QuantumStrategy::init(&mut engine, registry).is_ok());

        let v = strategy_core::QuantumStrategy::evaluate_for_coin(&engine, 3, "SOLUSDT");
        assert_eq!(
            v, 0.0,
            "voto neutralizado para no contaminar cross-coin (MOD2/7-009)"
        );
        // El slot 0 (BTC) conserva el camino global legado.
        let v0 = strategy_core::QuantumStrategy::evaluate_for_coin(&engine, 0, "BTCUSDT");
        assert!(v0 < 0.0, "BTC sigue leyendo el global legado");
    }

    /// MOD2/7-009: con datos per-coin publicados, el voto usa los de SU
    /// símbolo aunque el global contenga otra cosa.
    #[test]
    fn mod2_7_009_voto_usa_datos_del_propio_simbolo() {
        let registry = std::sync::Arc::new(omniscient_registry::OmniscientRegistry::new());
        // El global quedó en manos de un vendedor fuerte (otra moneda):
        registry.set("order_book_imbalance", -0.9);
        registry.set("order_flow_imbalance", -0.8);
        registry.set("hawkes_intensity", 1.6);
        // El core escribe el contexto de SOL (set_scoped + set_for_coin).
        // #657 (F2-A2): hawkes escopado en CASCADA (3.0) — el global queda
        // en SS (si leyera el global, se abstendría).
        registry.set_scoped("SOLUSDT", "order_book_imbalance", 0.8);
        registry.set_scoped("SOLUSDT", "order_flow_imbalance", 0.6);
        registry.set_scoped("SOLUSDT", "hawkes_intensity", 3.0);

        let mut engine = FlowImpulseEngine::default();
        assert!(strategy_core::QuantumStrategy::init(&mut engine, registry).is_ok());

        let v = strategy_core::QuantumStrategy::evaluate_for_coin(&engine, 3, "SOLUSDT");
        assert!(
            v > 0.0,
            "SOL debe votar con SU flujo alcista, no con el global vendedor ({v})"
        );
    }

    /// TENSORG1 (P1.2): copia literal del `evaluate` anterior (lecturas con
    /// `get(...).map(|p| p.get_value())`) para comparacion bit a bit.
    fn evaluate_antiguo(engine: &FlowImpulseEngine) -> f64 {
        let obi = engine
            .registry
            .as_ref()
            .and_then(|r| {
                r.get("order_book_imbalance", "FlowImpulseEngine")
                    .or_else(|| r.get("orderbook_imbalance", "FlowImpulseEngine"))
            })
            .map(|p| p.get_value())
            .unwrap_or(0.0);
        let ofi = engine
            .registry
            .as_ref()
            .and_then(|r| r.get("order_flow_imbalance", "FlowImpulseEngine"))
            .map(|p| p.get_value())
            .unwrap_or(0.0);
        let hawkes = engine
            .registry
            .as_ref()
            .and_then(|r| r.get("hawkes_intensity", "FlowImpulseEngine"))
            .map(|p| p.get_value())
            .unwrap_or(1.0);

        FlowImpulseEngine::vote(obi, ofi, hawkes)
    }

    #[test]
    fn tensorg1_flow_impulse_lectura_bit_a_bit() {
        let reg_viejo = std::sync::Arc::new(omniscient_registry::OmniscientRegistry::new());
        let reg_nuevo = std::sync::Arc::new(omniscient_registry::OmniscientRegistry::new());
        let mut state: u64 = 0x243f6a8885a308d3;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 11
        };
        let claves = [
            "order_book_imbalance",
            "orderbook_imbalance",
            "order_flow_imbalance",
            "hawkes_intensity",
        ];
        let mut eng_viejo = FlowImpulseEngine::default();
        let mut eng_nuevo = FlowImpulseEngine::default();
        assert!(strategy_core::QuantumStrategy::init(&mut eng_viejo, reg_viejo.clone()).is_ok());
        assert!(strategy_core::QuantumStrategy::init(&mut eng_nuevo, reg_nuevo.clone()).is_ok());
        let mut no_cero = 0usize;
        for i in 0..600u64 {
            let clave = claves[(i as usize) % claves.len()];
            let unit = (next() as f64) / ((1u64 << 53) as f64);
            let v = match i % 7 {
                0 => f64::NAN,
                1 => -0.0,
                2 => f64::INFINITY,
                _ if clave == "hawkes_intensity" => unit * 5.0,
                _ => unit * 4.0 - 2.0,
            };
            match i % 3 {
                0 => {
                    reg_viejo.set(clave, v);
                    reg_nuevo.set(clave, v);
                }
                1 => {
                    reg_viejo.set_scoped("AAA", clave, v);
                    reg_nuevo.set_scoped("AAA", clave, v);
                }
                _ => {
                    let cid = (i % 5) as usize;
                    reg_viejo.set_for_coin(cid, clave, v);
                    reg_nuevo.set_for_coin(cid, clave, v);
                }
            }
            let viejo = evaluate_antiguo(&eng_viejo);
            let nuevo = strategy_core::QuantumStrategy::evaluate(&eng_nuevo);
            if nuevo != 0.0 {
                no_cero += 1;
            }
            assert_eq!(nuevo.to_bits(), viejo.to_bits(), "iter {i} clave {clave}");
        }
        assert!(no_cero > 0, "debe ejercitar votos no nulos de FlowImpulse");
    }

    /// U-ERR-1: la identidad que el motor publica al registro no contiene
    /// etiquetas de banda de horizonte. Falla con el código viejo, cuyo
    /// `name()` devolvía «TurboScalpEngine».
    #[test]
    fn u_err_1_identidad_sin_etiqueta_de_banda() {
        let engine = FlowImpulseEngine::default();
        let n = strategy_core::QuantumStrategy::name(&engine).to_ascii_lowercase();
        assert!(
            !n.contains("scalp") && !n.contains("swing") && !n.contains("turbo"),
            "identidad con etiqueta de banda/marketing: {n}"
        );
    }
}

#[cfg(test)]
mod qo_619_tests {
    use super::*;
    use crate::voto_espectral::ESCALAS_VOTO;
    use crate::hawkes_bessel::STEADY_STATE_RATIO;

    /// #649 — el impulso convive con la excitación GLOBAL: régimen normal
    /// ⇒ abstención total; cascada ⇒ tanh(2x) en TODAS las escalas (el
    /// kernel viejo mataba la banda operable y contaba el kernel dos veces).
    #[test]
    fn qo_649_impulso_kernel_honesto() {
        let mut x = [0.0; ESCALAS_VOTO];
        for (k, v) in x.iter_mut().enumerate() {
            *v = 0.4 * (k as f64 - 15.5).signum();
        }
        // Estado estacionario ⇒ abstención total.
        let frio = FlowImpulseEngine::voto_espectral(&x, STEADY_STATE_RATIO);
        assert_eq!(frio.dominante(), None);
        // Cascada 3x: tanh(0.8) * tanh(1.4/1.6) en TODAS las escalas.
        let cascada = FlowImpulseEngine::voto_espectral(&x, 3.0);
        let esperado = (0.8f64).tanh() * ((3.0 - STEADY_STATE_RATIO) / STEADY_STATE_RATIO).tanh();
        for k in 0..ESCALAS_VOTO {
            let dir = if k as f64 - 15.5 > 0.0 { 1.0 } else { -1.0 };
            assert!(
                (cascada.en_escala(k) - esperado * dir).abs() < 1e-12,
                "escala {k}: {}",
                cascada.en_escala(k)
            );
        }
        // Antisimetría estricta.
        let mut x_neg = x;
        for v in &mut x_neg {
            *v = -*v;
        }
        let neg = FlowImpulseEngine::voto_espectral(&x_neg, 3.0);
        for k in 0..ESCALAS_VOTO {
            assert!((cascada.en_escala(k) + neg.en_escala(k)).abs() < 1e-12);
        }
        // Respuesta MAS AGUDA que el portador (pendiente x2 del tanh).
        let pico = FlowImpulseEngine::voto_espectral(&x, 3.0).en_escala(20).abs();
        let portador =
            crate::hawkes_bessel::HawkesBesselEngine::voto_espectral(&x, 3.0).en_escala(20).abs();
        assert!(pico > portador, "impulso {pico} vs portador {portador}");
        // R4-C1: la CALMA se abstiene — antes la excitación negativa
        // INVERTÍA el sentido del voto en el consenso espectral (mismo
        // defecto #659 que los caminos vivos ya tenían arreglado).
        for calma in [1.0, 1.2, 1.59] {
            let v = FlowImpulseEngine::voto_espectral(&x, calma);
            for k in 0..ESCALAS_VOTO {
                assert_eq!(
                    v.en_escala(k),
                    0.0,
                    "calma (ratio={calma}) debe abstenerse en escala {k}"
                );
            }
        }
    }

    /// H2-7 (RONDA 3) — PARIDAD DE GANANCIAS DEL FLUJO, PINNEADA.
    ///
    /// El hallazgo leía «tres calibraciones del mismo flujo» como paridad
    /// rota. La pata rota era el /1e-3 del camino vivo (signum encubierto,
    /// reparado por #666/H2-2 → tanh natural ×1.0). Las dos restantes son
    /// DISEÑO sobre escalas de entrada distintas (z-score vs O(1)) —
    /// unificarlas miscalibraría. Este contrato fija las TRES para que
    /// cualquier drift futuro sea visible en CI y nadie «re-pare» lo que
    /// ya está deliberado: tocar una ganancia = tocar este test + buzón.
    #[test]
    fn h2_7_paridad_de_ganancias_pinned() {
        use crate::hawkes_bessel::STEADY_STATE_RATIO;
        // (1) Los tres valores, exactos.
        assert_eq!(FlowImpulseEngine::GANANCIA_VOTO_ESPECTRAL, 2.0);
        assert_eq!(FlowImpulseEngine::GANANCIA_FLUJO, 0.8);
        // La del camino vivo es la natural del tanh: ×1.0 — no constante
        // propia porque NO hay literal que la exprese (flow_tensor.tanh()).
        // (2) Punto de media respuesta |tanh(g·x)|=0.5 por camino:
        // x₅₀ = atanh(0.5)/g — la ASIMETRÍA de escalas es el diseño.
        let mitad = 0.5f64.atanh();
        let z50 = mitad / FlowImpulseEngine::GANANCIA_VOTO_ESPECTRAL;
        let flow50 = mitad / FlowImpulseEngine::GANANCIA_FLUJO;
        assert!((z50 - 0.27465307216702745).abs() < 1e-12, "z50={z50}");
        assert!((flow50 - 0.6866326804175686).abs() < 1e-12, "flow50={flow50}");
        assert!(z50 < flow50, "z-score responde ANTES que O(1): agudeza deliberada");
        // (3) Los caminos responden EXACTO en sus puntos: espectral con
        // ratio en cascada (excit>0) y vote con hawkes sobre SS.
        let mut x = [0.0f64; 32];
        x[20] = z50;
        let voto = FlowImpulseEngine::voto_espectral(&x, 3.0);
        let excit = ((3.0 - STEADY_STATE_RATIO) / STEADY_STATE_RATIO).tanh();
        assert!((voto.en_escala(20) - 0.5 * excit).abs() < 1e-12);
        let v = FlowImpulseEngine::vote(flow50, 0.0, 3.0);
        assert!((v - 0.5 * excit).abs() < 1e-12, "vote={v}");
        // (4) La pata que ERA el defecto ya no existe: /1e-3 prohibido —
        // si alguien lo reintroduce, la respuesta saturaría en |x|=0.005
        // y este rango rompería otros contratos (#666).
        let casi_cero = FlowImpulseEngine::vote(0.004, 0.0, 3.0);
        assert!(casi_cero.abs() < 0.01, "a |flow|=0.004 el voto es ~0, no ±1: {casi_cero}");
    }
}

#[cfg(test)]
mod qo_657_tests {
    use super::*;
    use crate::hawkes_bessel::STEADY_STATE_RATIO;

    /// #657 (F2-A2): el umbral del vivo es el ESTADO ESTACIONARIO —
    /// régimen normal se abstiene aunque el flujo sea fuerte (antes el
    /// gate 1.2 < SS era tautológico); la cascada vota continuo.
    #[test]
    fn qo_657_flow_impulse_vote_umbral_ss() {
        assert_eq!(
            FlowImpulseEngine::vote(0.8, 0.5, STEADY_STATE_RATIO),
            0.0,
            "régimen normal se abstiene"
        );
        assert_eq!(
            FlowImpulseEngine::vote(0.8, 0.5, 1.2),
            0.0,
            "calma (1.2 < SS) no vota — antes era el gate tautológico"
        );
        let cascada = FlowImpulseEngine::vote(0.8, 0.5, 4.0);
        assert!(cascada > 0.3, "cascada vota alto, votó {cascada}");
        // Continuidad en el umbral: sin escalón al cruzar SS.
        let a = FlowImpulseEngine::vote(0.8, 0.5, STEADY_STATE_RATIO + 1e-9);
        assert!(a.abs() < 1e-6, "transición continua en SS, votó {a}");
        // Flujo continuo: 0.2 ya no es escalón.
        let debil = FlowImpulseEngine::vote(0.1, 0.05, 4.0);
        assert!(debil > 0.0 && debil < cascada, "flujo débil vota menos");
    }
}
