use omniscient_registry::OmniscientRegistry;
use std::sync::Arc;
use strategy_core::QuantumStrategy;

/// ⚡ OLA Ω129: Parámetros desacoplados y configurables para el motor de resonancia estocástica
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StochasticResonanceParams {
    /// Ganancia de base cuando la señal está lejos de la resonancia (default: 1.0)
    pub base_gain: f64,
    /// Ganancia pico máxima en resonancia |s| = σ (default: 2.0)
    pub peak_gain: f64,
    /// Factor de nitidez/calidad Q del pico de resonancia (default: 1.0)
    pub q_sharpness: f64,
    /// Suelo mínimo de varianza de ruido para estabilidad numérica (default: 1e-6)
    pub noise_floor: f64,
}

impl Default for StochasticResonanceParams {
    fn default() -> Self {
        Self {
            base_gain: 1.0,
            peak_gain: 2.0,
            q_sharpness: 1.0,
            noise_floor: 1e-6,
        }
    }
}

impl StochasticResonanceParams {
    pub fn validate(&self) -> Result<(), String> {
        if !self.base_gain.is_finite() || !(0.1..=5.0).contains(&self.base_gain) {
            return Err(format!("Invalid base_gain: {}", self.base_gain));
        }
        if !self.peak_gain.is_finite()
            || !(1.0..=10.0).contains(&self.peak_gain)
            || self.peak_gain < self.base_gain
        {
            return Err(format!("Invalid peak_gain: {}", self.peak_gain));
        }
        if !self.q_sharpness.is_finite() || !(0.1..=10.0).contains(&self.q_sharpness) {
            return Err(format!("Invalid q_sharpness: {}", self.q_sharpness));
        }
        if !self.noise_floor.is_finite() || !(1e-12..=1e-2).contains(&self.noise_floor) {
            return Err(format!("Invalid noise_floor: {}", self.noise_floor));
        }
        Ok(())
    }

    /// TENSOR1 (Propuesta 5): misma conjunción de condiciones que
    /// `validate().is_ok()`, sin construir `Err(format!(...))` en el
    /// camino del tick. `validate()` conserva sus mensajes para quien
    /// lo use fuera del tick.
    #[inline]
    pub fn es_valido(&self) -> bool {
        self.base_gain.is_finite()
            && (0.1..=5.0).contains(&self.base_gain)
            && self.peak_gain.is_finite()
            && (1.0..=10.0).contains(&self.peak_gain)
            && self.peak_gain >= self.base_gain
            && self.q_sharpness.is_finite()
            && (0.1..=10.0).contains(&self.q_sharpness)
            && self.noise_floor.is_finite()
            && (1e-12..=1e-2).contains(&self.noise_floor)
    }
}

/// ALGORITMO #98: ganancia determinista inspirada en resonancia estocástica.
/// Evalúa un perfil sech del cociente señal/ruido estimado. Su interpretación
/// como resonancia física y su utilidad predictiva requieren validación separada
/// (F3.6-05); la forma del perfil por sí sola no demuestra esas propiedades.
#[derive(Clone)]
#[repr(C, align(64))]
pub struct StochasticResonanceEngine {
    pub params: StochasticResonanceParams,
    registry: Option<Arc<OmniscientRegistry>>,
}

impl Default for StochasticResonanceEngine {
    fn default() -> Self {
        Self {
            params: StochasticResonanceParams::default(),
            registry: None,
        }
    }
}

impl std::fmt::Debug for StochasticResonanceEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StochasticResonanceEngine")
            .field("params", &self.params)
            .finish()
    }
}

impl StochasticResonanceEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_with_params(params: StochasticResonanceParams) -> Self {
        Self::default().with_params(params)
    }

    pub fn with_params(mut self, params: StochasticResonanceParams) -> Self {
        if params.validate().is_ok() {
            self.params = params;
        }
        self
    }

    pub fn update_params(&mut self, params: StochasticResonanceParams) {
        if params.validate().is_ok() {
            self.params = params;
        }
    }

    pub fn params(&self) -> &StochasticResonanceParams {
        &self.params
    }

    /// Amplifica una señal combinándola con la intensidad de ruido σ con parámetros desacoplados
    #[inline(always)]
    pub fn amplify_signal_with_params(
        weak_signal: f64,
        noise_variance: f64,
        params: &StochasticResonanceParams,
    ) -> f64 {
        if params.validate().is_err() {
            return 0.0;
        }
        let safe_signal = if weak_signal.is_finite() {
            weak_signal
        } else {
            0.0
        };
        let safe_noise = if noise_variance.is_finite() && noise_variance > 0.0 {
            noise_variance.max(params.noise_floor)
        } else {
            params.noise_floor
        };
        // σ = raíz de la varianza del ruido.
        let sigma = safe_noise.sqrt();
        // U-invertida en escala logarítmica con factor Q: pico exacto en |s| = σ.
        let magnitude = safe_signal.abs().max(1e-12);
        let quotient = magnitude / sigma;
        // Preserve the existing floating-point path when the quotient fits.
        // Overflow of a finite quotient means the signal is far from the peak;
        // it must not be reinterpreted as log-ratio zero (maximum gain).
        let log_ratio = if quotient.is_finite() {
            quotient.ln()
        } else {
            magnitude.ln() - sigma.ln()
        };
        let raw_ratio = log_ratio * params.q_sharpness;
        let ratio = if raw_ratio.is_finite() {
            raw_ratio.clamp(-50.0, 50.0)
        } else {
            0.0
        };
        let cosh_val = (ratio.exp() + (-ratio).exp()) * 0.5;
        let delta_gain = (params.peak_gain - params.base_gain).max(0.0);
        let resonance_gain = params.base_gain + delta_gain / cosh_val;
        let res = safe_signal * resonance_gain;
        if res.is_finite() {
            res
        } else {
            0.0
        }
    }

    /// Amplifica una señal combinándola con la intensidad de ruido σ en O(1)
    /// Simétrica para señales Long (> 0) y Short (< 0) mediante una ganancia par.
    /// #650 (Ola 50) — PERFIL en U-invertida: la ganancia
    /// `1 + sech(ln(|s|/σ))` PICA en |s| = σ (el régimen de resonancia:
    /// señal al nivel del ruido, donde el ruido ayuda a cruzar el umbral),
    /// decae a ×1 cuando |s| ≫ σ (señal fuerte pasa SIN cambio) y ×1 cuando
    /// |s| ≪ σ (señal enterrada: no hay dirección que amplificar). C∞,
    /// acotada (ganancia ∈ [1, 2]), antisimétrica. La suavidad corresponde al
    /// interior del dominio, fuera de los suelos y saturaciones numéricas.
    #[inline(always)]
    pub fn amplify_signal_with_noise(weak_signal: f64, noise_variance: f64) -> f64 {
        Self::amplify_signal_with_params(
            weak_signal,
            noise_variance,
            &StochasticResonanceParams::default(),
        )
    }

    /// #614 (Ola 36) — VOTO ESPECTRAL de la resonancia estocástica: el
    /// perfil de ganancia pondera la señal de cada escala —
    /// x(τ) débil relativo al ruido se POTENCIA (resonancia), x(τ) fuerte
    /// pasa sin cambio. La escala que opera en el régimen de resonancia
    /// (señal ≈ ruido) vota más fuerte que su amplitud cruda sugiere.
    /// Observacional: el voto vivo queda bit a bit (T-1 cero).
    pub fn voto_espectral(
        desplazamientos: &[f64; 32],
        varianza_ruido: f64,
    ) -> crate::voto_espectral::VotoEspectral {
        crate::voto_espectral::VotoEspectral::desde_espectro(desplazamientos, |x| {
            Self::amplify_signal_with_noise(x, varianza_ruido)
        })
    }
}

impl QuantumStrategy for StochasticResonanceEngine {
    fn name(&self) -> &str {
        "StochasticResonanceEngine"
    }

    fn init(&mut self, registry: Arc<OmniscientRegistry>) -> Result<(), String> {
        self.registry = Some(registry);
        Ok(())
    }

    fn evaluate(&self) -> f64 {
        self.evaluate_for_coin(0, "")
    }

    fn evaluate_for_coin(&self, coin_id: usize, symbol: &str) -> f64 {
        if !self.params.es_valido() {
            return 0.0;
        }
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        let cid_opt = if symbol.is_empty() {
            None
        } else {
            Some(coin_id)
        };
        let registry = match self.registry.as_ref() {
            Some(r) => r,
            None => return 0.0,
        };
        let weak_signal = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "weak_alpha_signal", false)
            .or_else(|| {
                registry.get_scoped_parameter_value(sym_opt, cid_opt, "order_flow_imbalance", false)
            })
            .or_else(|| {
                registry.get_scoped_parameter_value(sym_opt, cid_opt, "alpha_signal", false)
            })
            .unwrap_or(0.0);

        let noise_variance = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "microstructure_noise_variance", false)
            .or_else(|| {
                registry.get_scoped_parameter_value(sym_opt, cid_opt, "tick_variance", false)
            })
            .or_else(|| registry.get_scoped_parameter_value(sym_opt, cid_opt, "atr_pct", false))
            .unwrap_or(0.0001);

        if !weak_signal.is_finite() || !noise_variance.is_finite() {
            return 0.0;
        }

        // TENSOR3: `stochastic_res_peak_gain` solo existe como clave global
        // (config.rs + registry.set en god-engine-core/src/lib.rs); sin
        // escritor scoped, se lee en caliente sin sondear ambitos.
        let peak_gain = registry
            .get_value_raw("stochastic_res_peak_gain")
            .unwrap_or(self.params.peak_gain);
        let q_sharpness = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "stochastic_res_q", false)
            .unwrap_or(self.params.q_sharpness);
        let mut active_params = self.params;
        let peak_candidate = StochasticResonanceParams {
            peak_gain,
            ..active_params
        };
        if peak_candidate.es_valido() {
            active_params = peak_candidate;
        }
        let q_candidate = StochasticResonanceParams {
            q_sharpness,
            ..active_params
        };
        if q_candidate.es_valido() {
            active_params = q_candidate;
        }

        Self::amplify_signal_with_params(weak_signal, noise_variance, &active_params).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stochastic_resonance_amplification() {
        let weak = 0.1;
        let amp = StochasticResonanceEngine::amplify_signal_with_noise(weak, 0.05);
        assert!(amp > weak);
        assert!(!amp.is_nan() && !amp.is_infinite());
    }

    #[test]
    fn test_stochastic_resonance_nan_and_negative_symmetry() {
        let weak_short = -0.1;
        let amp_short = StochasticResonanceEngine::amplify_signal_with_noise(weak_short, 0.05);
        assert!(amp_short < weak_short);
        assert!(amp_short.is_finite());

        let nan_res = StochasticResonanceEngine::amplify_signal_with_noise(f64::NAN, 0.05);
        assert!(nan_res.is_finite() && nan_res == 0.0);
    }

    #[test]
    fn test_stochastic_resonance_engine_evaluate_with_registry() {
        let registry = Arc::new(OmniscientRegistry::new());
        registry.set("weak_alpha_signal", 0.2);
        registry.set("microstructure_noise_variance", 0.01);

        let mut engine = StochasticResonanceEngine::new();
        assert!(engine.init(registry).is_ok());

        let eval = engine.evaluate();
        assert!(
            eval > 0.2,
            "Resonancia estocástica debe amplificar la señal sub-umbral"
        );
        assert!(eval <= 1.0);
    }
}

#[cfg(test)]
mod qo_614_tests {
    use super::*;
    use crate::voto_espectral::ESCALAS_VOTO;

    #[test]
    fn qo_614_resonancia_amplifica_lo_sub_umbral_por_escala() {
        let mut x = [0.0; ESCALAS_VOTO];
        for (k, v) in x.iter_mut().enumerate() {
            *v = 0.01 * (k as f64 - 15.5); // señales débiles simétricas
        }
        let sigma2 = 0.05; // ruido DOMINA la señal (régimen de resonancia)
        let voto = StochasticResonanceEngine::voto_espectral(&x, sigma2);
        // Antisimetría: el pozo bi-estable es simétrico.
        for kk in 0..ESCALAS_VOTO {
            let idx = ESCALAS_VOTO - 1 - kk;
            if (x[kk] + x[idx]).abs() < 1e-12 && x[kk] != 0.0 {
                assert!(
                    (voto.en_escala(kk) + voto.en_escala(idx)).abs() < 1e-10,
                    "antisimetría en {}: {} vs {}",
                    kk,
                    voto.en_escala(kk),
                    voto.en_escala(idx)
                );
            }
        }
        // La amplificación es real: |voto| > |x| en el régimen sub-umbral.
        for kk in 0..ESCALAS_VOTO {
            if x[kk].abs() > 1e-6 {
                assert!(
                    voto.en_escala(kk).abs() > x[kk].abs(),
                    "la resonancia amplifica la señal débil en {}: {} vs {}",
                    kk,
                    voto.en_escala(kk).abs(),
                    x[kk].abs()
                );
            }
        }
        // #650 — RESONANCIA CANÓNICA: la amplificación es MÁXIMA en el
        // régimen de resonancia (|s|≈σ) y decae a ×1 cuando la señal
        // domina (pasa casi sin cambio). Nota: el piso de varianza 1e-6
        // (σ ≥ 1e-3) acota cuán "dominante" puede ser la señal; usamos la
        // escala de mayor |x| (k=31: 0.155, ratio 155σ) para verla pasar.
        let voto_snr_alto = StochasticResonanceEngine::voto_espectral(&x, 1e-6);
        let amplificado = voto.en_escala(31).abs() / x[31].abs();
        let dominante = voto_snr_alto.en_escala(31).abs() / x[31].abs();
        assert!(
            amplificado > dominante,
            "régimen de resonancia amplifica más que señal dominante: {amplificado} vs {dominante}"
        );
        // Señal dominante ⇒ ganancia ≈ 1 (pasa sin cambio, <1.5%).
        assert!(
            (dominante - 1.0).abs() < 0.015,
            "señal dominante pasa sin cambio: ganancia {dominante}"
        );
        // Ganancia pico EXACTO en |s| = σ: ×2.
        let sigma = 0.05f64.sqrt();
        let pico = StochasticResonanceEngine::amplify_signal_with_noise(sigma, 0.05);
        assert!((pico - 2.0 * sigma).abs() < 1e-9, "pico {}", pico);
        // Enterrada (|s|≪σ): pasa casi sin cambio.
        let enterrada = StochasticResonanceEngine::amplify_signal_with_noise(1e-9, 0.05);
        assert!(enterrada.abs() < 1e-8);
    }

}

#[cfg(test)]
mod tensor1_tests {
    use super::*;
    use omniscient_registry::OmniscientRegistry;
    use std::sync::Arc;

    impl StochasticResonanceEngine {
        /// TENSOR1 (Propuesta 5): copia literal pre-parche de
        /// `QuantumStrategy::evaluate_for_coin` para la prueba bit a bit.
        #[allow(dead_code)]
        fn evaluate_for_coin_antiguo(&self, coin_id: usize, symbol: &str) -> f64 {
            if self.params.validate().is_err() {
                return 0.0;
            }
            let sym_opt = if symbol.is_empty() {
                None
            } else {
                Some(symbol)
            };
            let cid_opt = if symbol.is_empty() {
                None
            } else {
                Some(coin_id)
            };
            let registry = match self.registry.as_ref() {
                Some(r) => r,
                None => return 0.0,
            };
            let weak_signal = registry
                .get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "weak_alpha_signal",
                    "StochasticResonanceEngine",
                )
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "order_flow_imbalance",
                        "StochasticResonanceEngine",
                    )
                })
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "alpha_signal",
                        "StochasticResonanceEngine",
                    )
                })
                .map(|p| p.get_value())
                .unwrap_or(0.0);

            let noise_variance = registry
                .get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "microstructure_noise_variance",
                    "StochasticResonanceEngine",
                )
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "tick_variance",
                        "StochasticResonanceEngine",
                    )
                })
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "atr_pct",
                        "StochasticResonanceEngine",
                    )
                })
                .map(|p| p.get_value())
                .unwrap_or(0.0001);

            if !weak_signal.is_finite() || !noise_variance.is_finite() {
                return 0.0;
            }

            let peak_gain = registry
                .get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "stochastic_res_peak_gain",
                    "StochasticResonanceEngine",
                )
                .map(|p| p.get_value())
                .unwrap_or(self.params.peak_gain);
            let q_sharpness = registry
                .get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "stochastic_res_q",
                    "StochasticResonanceEngine",
                )
                .map(|p| p.get_value())
                .unwrap_or(self.params.q_sharpness);
            let mut active_params = self.params;
            let peak_candidate = StochasticResonanceParams {
                peak_gain,
                ..active_params
            };
            if peak_candidate.validate().is_ok() {
                active_params = peak_candidate;
            }
            let q_candidate = StochasticResonanceParams {
                q_sharpness,
                ..active_params
            };
            if q_candidate.validate().is_ok() {
                active_params = q_candidate;
            }

            Self::amplify_signal_with_params(weak_signal, noise_variance, &active_params)
                .clamp(-1.0, 1.0)
        }
    }

    #[test]
    fn tensor1_es_valido_equivale_a_validate() {
        let edges = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -1.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            0.1,
            1.0,
            2.0,
            5.0,
            10.0,
            1e-12,
            1e-2,
            0.05,
        ];
        for &v in &edges {
            for campo in 0..4u8 {
                let mut p = StochasticResonanceParams::default();
                match campo {
                    0 => p.base_gain = v,
                    1 => p.peak_gain = v,
                    2 => p.q_sharpness = v,
                    _ => p.noise_floor = v,
                }
                assert_eq!(
                    p.es_valido(),
                    p.validate().is_ok(),
                    "campo {campo} valor {v}"
                );
            }
        }
        // Relacional: peak == base (válido), peak < base (inválido),
        // base NaN con peak finito.
        let mut p = StochasticResonanceParams {
            base_gain: 2.0,
            peak_gain: 2.0,
            ..StochasticResonanceParams::default()
        };
        assert_eq!(p.es_valido(), p.validate().is_ok());
        p.peak_gain = 1.5;
        assert_eq!(p.es_valido(), p.validate().is_ok());
        p.base_gain = f64::NAN;
        p.peak_gain = 3.0;
        assert_eq!(p.es_valido(), p.validate().is_ok());
        p.base_gain = 4.0;
        p.peak_gain = f64::NEG_INFINITY;
        assert_eq!(p.es_valido(), p.validate().is_ok());
    }

    fn registro_stoch(malos: bool) -> Arc<OmniscientRegistry> {
        let r = Arc::new(OmniscientRegistry::new());
        r.set("weak_alpha_signal", 0.2);
        r.set("microstructure_noise_variance", 0.01);
        r.set("atr_pct", 0.02);
        if malos {
            r.set("stochastic_res_peak_gain", f64::NAN);
            r.set("stochastic_res_q", 20.0);
        } else {
            r.set("stochastic_res_peak_gain", 3.0);
            r.set("stochastic_res_q", 2.0);
        }
        r
    }

    #[test]
    fn tensor1_evaluate_for_coin_bit_a_bit() {
        let casos = [
            registro_stoch(false),
            registro_stoch(true),
            Arc::new(OmniscientRegistry::new()),
        ];
        for reg in &casos {
            for params_malos in [false, true] {
                let mut e = StochasticResonanceEngine::new();
                if params_malos {
                    e.params.base_gain = 0.0;
                    e.params.peak_gain = f64::INFINITY;
                }
                let _ = e.init(reg.clone());
                for &(cid, sym) in &[(0usize, ""), (4, "TESTUSDT"), (8, "DOGEUSDT")] {
                    let nuevo = e.evaluate_for_coin(cid, sym);
                    let viejo = e.evaluate_for_coin_antiguo(cid, sym);
                    assert_eq!(
                        nuevo.to_bits(),
                        viejo.to_bits(),
                        "cid={cid} sym={sym} params_malos={params_malos}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tensor3_bit_a_bit {
    use super::*;

    /// TENSOR3: copia literal de la funcion de evaluacion tal como era en
    /// 33fad8e8e (padre de 1fc4abc1), solo para contraste to_bits.
    fn evaluate_for_coin_antiguo(
        engine: &StochasticResonanceEngine,
        coin_id: usize,
        symbol: &str,
    ) -> f64 {
        if !engine.params.es_valido() {
            return 0.0;
        }
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        let cid_opt = if symbol.is_empty() {
            None
        } else {
            Some(coin_id)
        };
        let registry = match engine.registry.as_ref() {
            Some(r) => r,
            None => return 0.0,
        };
        let weak_signal = registry
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "weak_alpha_signal",
                "StochasticResonanceEngine",
            )
            .or_else(|| {
                registry.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "order_flow_imbalance",
                    "StochasticResonanceEngine",
                )
            })
            .or_else(|| {
                registry.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "alpha_signal",
                    "StochasticResonanceEngine",
                )
            })
            .map(|p| p.get_value())
            .unwrap_or(0.0);

        let noise_variance = registry
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "microstructure_noise_variance",
                "StochasticResonanceEngine",
            )
            .or_else(|| {
                registry.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "tick_variance",
                    "StochasticResonanceEngine",
                )
            })
            .or_else(|| {
                registry.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "atr_pct",
                    "StochasticResonanceEngine",
                )
            })
            .map(|p| p.get_value())
            .unwrap_or(0.0001);

        if !weak_signal.is_finite() || !noise_variance.is_finite() {
            return 0.0;
        }

        let peak_gain = registry
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "stochastic_res_peak_gain",
                "StochasticResonanceEngine",
            )
            .map(|p| p.get_value())
            .unwrap_or(engine.params.peak_gain);
        let q_sharpness = registry
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "stochastic_res_q",
                "StochasticResonanceEngine",
            )
            .map(|p| p.get_value())
            .unwrap_or(engine.params.q_sharpness);
        let mut active_params = engine.params;
        let peak_candidate = StochasticResonanceParams {
            peak_gain,
            ..active_params
        };
        if peak_candidate.es_valido() {
            active_params = peak_candidate;
        }
        let q_candidate = StochasticResonanceParams {
            q_sharpness,
            ..active_params
        };
        if q_candidate.es_valido() {
            active_params = q_candidate;
        }

        StochasticResonanceEngine::amplify_signal_with_params(
            weak_signal,
            noise_variance,
            &active_params,
        )
        .clamp(-1.0, 1.0)
    }
    #[test]
    fn tensor3_secuencia_bit_a_bit() {
        let registry = Arc::new(OmniscientRegistry::new());
        let mut engine = StochasticResonanceEngine::new();
        engine.init(registry.clone()).unwrap();

        // LCG (Numerical Recipes) para Ambitos y valores, incl. -0.0 y NaN.
        let mut estado: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut prox = move || {
            estado = estado
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            estado >> 11
        };
        let valor = |x: u64| -> f64 {
            match x % 32 {
                0 => -0.0,
                1 => f64::NAN,
                2 => f64::INFINITY,
                3 => f64::NEG_INFINITY,
                4 => 0.0,
                _ => ((x % 2001) as f64 - 1000.0) / 97.0,
            }
        };
        let valor_grande = |x: u64| -> f64 { (x % 4_000_003) as f64 - 2_000_000.0 };

        const MONEDAS: &[(usize, &str)] = &[
            (0usize, ""),
            (3usize, ""),
            (3usize, "BTCUSDT"),
            (7usize, "BTCUSDT"),
            (7usize, "ETHUSDT"),
            (11usize, "SOLUSDT"),
            (5usize, ""),
            (3usize, "ETHUSDT"),
        ];
        const CASOS: usize = 4096;

        let paso = |engine: &StochasticResonanceEngine| {
            for &(cid, sym) in MONEDAS {
                let nuevo = engine.evaluate_for_coin(cid, sym).to_bits();
                let viejo = evaluate_for_coin_antiguo(engine, cid, sym).to_bits();
                assert_eq!(nuevo, viejo, "cid={cid} sym={sym:?}");
            }
        };

        // Arranque en frio, registro vacio.
        paso(&engine);

        // alpha_signal y atr_pct quedan ausentes. Modo 0: global+scoped; 1: solo scoped BTCUSDT/coin3;
        // 2: solo global (claves que TENSOR3 fijo como globales).
        const CLAVES: &[(&str, u8)] = &[
            ("weak_alpha_signal", 1),
            ("order_flow_imbalance", 0),
            ("microstructure_noise_variance", 1),
            ("tick_variance", 0),
            ("stochastic_res_peak_gain", 2),
            ("stochastic_res_q", 0),
        ];

        for i in 0..CASOS {
            let x = prox();
            let v = if i % 11 == 0 {
                valor_grande(prox())
            } else {
                valor(x)
            };
            let (clave, modo) = CLAVES[i % CLAVES.len()];
            let ambito = (i / CLAVES.len()) % 3;
            match (modo, ambito) {
                (2, _) => registry.set(clave, v),
                (0, 0) => registry.set(clave, v),
                (_, 1) => registry.set_scoped("BTCUSDT", clave, v),
                (_, 2) => registry.set_for_coin(3usize, clave, v),
                _ => {}
            }
            paso(&engine);
        }
    }
}
