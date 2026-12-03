use omniscient_registry::OmniscientRegistry;
use std::sync::Arc;
use strategy_core::QuantumStrategy;

/// ⚡ OLA Ω129: Parámetros desacoplados y configurables para el motor de ondas solitónicas
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolitonWaveParams {
    /// Escala de amplitud del solitón (default: 1.0)
    pub amplitude_scale: f64,
    /// Factor de escala para normalización adimensional de velocidad (default: 10.0)
    pub velocity_norm_scale: f64,
    /// Constante de saturación de momentum continuo en tanh (default: 1e4)
    pub sat_momento: f64,
    /// Tiempo característico por defecto del pulso solitónico (default: 0.05)
    pub default_t_time: f64,
    /// Factor de potencia de envolvente (default: 2.0)
    pub envelope_power_factor: f64,
}

impl Default for SolitonWaveParams {
    fn default() -> Self {
        Self {
            amplitude_scale: 1.0,
            velocity_norm_scale: 10.0,
            sat_momento: 1e4,
            default_t_time: 0.05,
            envelope_power_factor: 2.0,
        }
    }
}

impl SolitonWaveParams {
    pub fn validate(&self) -> Result<(), String> {
        if !self.amplitude_scale.is_finite() || !(0.01..=10.0).contains(&self.amplitude_scale) {
            return Err(format!("Invalid amplitude_scale: {}", self.amplitude_scale));
        }
        if !self.velocity_norm_scale.is_finite()
            || !(0.1..=100.0).contains(&self.velocity_norm_scale)
        {
            return Err(format!(
                "Invalid velocity_norm_scale: {}",
                self.velocity_norm_scale
            ));
        }
        if !self.sat_momento.is_finite() || !(100.0..=1e6).contains(&self.sat_momento) {
            return Err(format!("Invalid sat_momento: {}", self.sat_momento));
        }
        if !self.default_t_time.is_finite() || !(0.001..=1.0).contains(&self.default_t_time) {
            return Err(format!("Invalid default_t_time: {}", self.default_t_time));
        }
        if !self.envelope_power_factor.is_finite()
            || !(0.5..=10.0).contains(&self.envelope_power_factor)
        {
            return Err(format!(
                "Invalid envelope_power_factor: {}",
                self.envelope_power_factor
            ));
        }
        Ok(())
    }

    /// TENSOR1 (Propuesta 5): misma conjunción de condiciones que
    /// `validate().is_ok()`, sin construir `Err(format!(...))` en el
    /// camino del tick. `validate()` conserva sus mensajes para quien
    /// lo use fuera del tick.
    #[inline]
    pub fn es_valido(&self) -> bool {
        self.amplitude_scale.is_finite()
            && (0.01..=10.0).contains(&self.amplitude_scale)
            && self.velocity_norm_scale.is_finite()
            && (0.1..=100.0).contains(&self.velocity_norm_scale)
            && self.sat_momento.is_finite()
            && (100.0..=1e6).contains(&self.sat_momento)
            && self.default_t_time.is_finite()
            && (0.001..=1.0).contains(&self.default_t_time)
            && self.envelope_power_factor.is_finite()
            && (0.5..=10.0).contains(&self.envelope_power_factor)
    }
}

/// ALGORITMO #86: perfiles deterministas inspirados en ondas solitónicas.
/// Evalúa un pulso sech y un voto espectral tanh. La correspondencia de sus
/// variables con precios, velocidades y paquetes de liquidez requiere un
/// contrato de unidades y validación empírica separados.
#[derive(Clone)]
#[repr(C, align(64))]
pub struct SolitonWaveEngine {
    pub params: SolitonWaveParams,
    registry: Option<Arc<OmniscientRegistry>>,
}

impl Default for SolitonWaveEngine {
    fn default() -> Self {
        Self {
            params: SolitonWaveParams::default(),
            registry: None,
        }
    }
}

impl std::fmt::Debug for SolitonWaveEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SolitonWaveEngine")
            .field("params", &self.params)
            .finish()
    }
}

impl SolitonWaveEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_with_params(params: SolitonWaveParams) -> Self {
        Self::default().with_params(params)
    }

    pub fn with_params(mut self, params: SolitonWaveParams) -> Self {
        if params.validate().is_ok() {
            self.params = params;
        }
        self
    }

    pub fn update_params(&mut self, params: SolitonWaveParams) {
        if params.validate().is_ok() {
            self.params = params;
        }
    }

    pub fn params(&self) -> &SolitonWaveParams {
        &self.params
    }

    /// Calcula la amplitud del perfil sech(x) en O(1), con sanitización y fase acotada.
    #[inline(always)]
    pub fn compute_soliton_amplitude(
        amplitude: f64,
        velocity: f64,
        x_pos: f64,
        t_time: f64,
    ) -> f64 {
        // FIX #645: Sanitizar los parámetros entrantes
        let safe_amp = if amplitude.is_finite() {
            amplitude.abs()
        } else {
            0.0
        };
        let safe_vel = if velocity.is_finite() { velocity } else { 0.0 };
        let safe_x = if x_pos.is_finite() { x_pos } else { 0.0 };
        let safe_t = if t_time.is_finite() { t_time } else { 0.0 };

        let raw_phase = safe_amp * (safe_x - safe_vel * safe_t);
        // Clamping a [-50.0, 50.0] para evitar desbordamiento a +inf en cosh()
        let phase = raw_phase.clamp(-50.0, 50.0);
        let cosh_val = phase.cosh();
        if cosh_val == 0.0 || cosh_val.is_infinite() || cosh_val.is_nan() {
            return 0.0;
        }
        let res = safe_amp / cosh_val;
        if res.is_finite() {
            res
        } else {
            0.0
        }
    }

    /// Calcula la potencia de envolvente energética del paquete solitónico con factor parametrizado
    #[inline(always)]
    pub fn compute_soliton_envelope_power_with_factor(amplitude: f64, factor: f64) -> f64 {
        if !amplitude.is_finite() || amplitude <= 0.0 {
            0.0
        } else {
            let safe_factor = if factor.is_finite() && factor > 0.0 {
                factor
            } else {
                2.0
            };
            (safe_factor * amplitude).clamp(0.0, 100.0)
        }
    }

    /// Calcula la potencia de envolvente energética del paquete solitónico (Punto #265)
    #[inline(always)]
    pub fn compute_soliton_envelope_power(amplitude: f64) -> f64 {
        Self::compute_soliton_envelope_power_with_factor(amplitude, 2.0)
    }

    /// #650 (Ola 50) — VOTO ESPECTRAL del solitón, con el pulso del lado
    /// correcto: `voto_k = tanh(A·x(τ_k))`. El solitón ES el pulso localizado
    /// de momentum — la escala donde el desplazamiento es fuerte ES donde
    /// viaja la onda; la convicción crece con |x| y satura (C∞, acotado,
    /// sin saltos).
    ///
    /// Lo que ELIMINA (auditor A, verificado): el perfil sech(A·x) votaba
    /// MÁXIMO (±1) donde el momentum era ~0 — máxima convicción justo donde
    /// la escala NO tiene información — y ~0 donde el momentum era fuerte:
    /// física INVERTIDA. Además el signo por desplazamiento infinitesimal
    /// daba un salto de magnitud ~2 en x=0. La amplitud A gobierna el ancho
    /// de respuesta (pendiente del tanh) — su rol de parámetro del motor.
    /// Observacional: el voto vivo queda bit a bit (T-1 cero).
    pub fn voto_espectral(
        desplazamientos: &[f64; 32],
        amplitud: f64,
    ) -> crate::voto_espectral::VotoEspectral {
        let a = if amplitud.is_finite() && amplitud > 0.0 {
            amplitud.clamp(1e-3, 10.0)
        } else {
            1.0
        };
        crate::voto_espectral::VotoEspectral::desde_espectro(desplazamientos, |x| {
            if !x.is_finite() {
                return 0.0;
            }
            (x.clamp(-10.0, 10.0) * a).tanh().clamp(-1.0, 1.0)
        })
    }
}

impl QuantumStrategy for SolitonWaveEngine {
    fn name(&self) -> &str {
        "SolitonWaveEngine"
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
        let amp = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "soliton_amplitude", false)
            .or_else(|| {
                registry.get_scoped_parameter_value(sym_opt, cid_opt, "order_flow_imbalance", false)
            })
            .or_else(|| registry.get_scoped_parameter_value(sym_opt, cid_opt, "vol_delta", false))
            .unwrap_or(0.0);
        let vel = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "soliton_velocity", false)
            .or_else(|| {
                registry.get_scoped_parameter_value(sym_opt, cid_opt, "price_velocity", false)
            })
            .or_else(|| {
                registry.get_scoped_parameter_value(sym_opt, cid_opt, "order_flow_velocity", false)
            })
            .unwrap_or(0.0);
        let pos = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "soliton_pos", false)
            .or_else(|| {
                registry.get_scoped_parameter_value(
                    sym_opt,
                    cid_opt,
                    "quantum_position_deviation",
                    false,
                )
            })
            .or_else(|| {
                registry.get_scoped_parameter_value(sym_opt, cid_opt, "order_book_imbalance", false)
            })
            .unwrap_or(0.0);
        let safe_amp_scale = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "soliton_amp_scale", false)
            .filter(|&amplitude_scale| {
                SolitonWaveParams {
                    amplitude_scale,
                    ..self.params
                }
                .es_valido()
            })
            .unwrap_or(self.params.amplitude_scale);
        let amp = amp * safe_amp_scale;

        let safe_vel_norm_scale = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "soliton_vel_norm_scale", false)
            .filter(|&velocity_norm_scale| {
                SolitonWaveParams {
                    velocity_norm_scale,
                    ..self.params
                }
                .es_valido()
            })
            .unwrap_or(self.params.velocity_norm_scale);

        // TENSOR3: `soliton_sat_momento` solo existe como clave global
        // (config.rs + registry.set en god-engine-core/src/lib.rs); no hay
        // escritor scoped, asi que se lee en caliente sin sondear ambitos.
        let safe_sat_momento = registry
            .get_value_raw("soliton_sat_momento")
            .filter(|&sat_momento| {
                SolitonWaveParams {
                    sat_momento,
                    ..self.params
                }
                .es_valido()
            })
            .unwrap_or(self.params.sat_momento);

        let t_time = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "soliton_time", false)
            .filter(|&default_t_time| {
                SolitonWaveParams {
                    default_t_time,
                    ..self.params
                }
                .es_valido()
            })
            .unwrap_or(self.params.default_t_time);

        let mid_price = registry
            .get_scoped_parameter_value(sym_opt, cid_opt, "mid_price", false)
            .unwrap_or(0.0);
        // D-348: Adimensionalizar velocidad respecto al precio nominal para evitar colapso de sech(x) en BTC/ETH
        // G-04 — GUARDS NaN RESTAURADOS: la adimensionalización D-348
        // eliminó los checks de finitud — un NaN en vel/amp/pos propagaba
        // a la señal. Los guards internos de compute_soliton_amplitude
        // protegen los parámetros, pero vel.signum() y la división
        // necesitan protección explícita aquí.
        let vel = if vel.is_finite() { vel } else { return 0.0 };
        let amp = if amp.is_finite() { amp } else { return 0.0 };
        let pos = if pos.is_finite() { pos } else { return 0.0 };
        // AGY-AUD-P12: Adimensionalizar velocidad respecto al precio nominal de forma
        // universal para cualquier activo (invarianza de escala en todo el universo continuo).
        let norm_vel = if mid_price > 1e-8 && vel.abs() > 1e-12 {
            (vel / mid_price) * safe_vel_norm_scale
        } else {
            vel
        };

        let amp_val = Self::compute_soliton_amplitude(amp, norm_vel, pos, t_time).clamp(0.0, 1.0);
        if amp_val.is_finite() {
            // #657 (F2-A3) — ERRADICACIÓN sombra/vivo: firma CONTINUA del
            // momentum (familia tanh(A·x) del voto espectral #650 — sin
            // escalón de signum en vel=0). SAT_MOMENTO: 1 bp/s de
            // momentum adimensional ≈ tanh(1); el cosh sigue aportando la
            // amplitud (pico donde hay momentum).
            (norm_vel * safe_sat_momento).tanh() * amp_val
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_soliton_amplitude_overflow_immunity() {
        // Fase extrema que desbordaría sin clamping
        let amp_huge = SolitonWaveEngine::compute_soliton_amplitude(10.0, 1.0, 1000.0, 0.0);
        assert!(!amp_huge.is_nan() && !amp_huge.is_infinite());
        assert!(amp_huge >= 0.0);

        // Fase centrada
        let amp_zero = SolitonWaveEngine::compute_soliton_amplitude(2.0, 1.0, 0.0, 0.0);
        assert!((amp_zero - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_soliton_zero_velocity_returns_flat() {
        let engine = SolitonWaveEngine::new();
        // Sin registro o con velocidad 0, debe retornar estrictamente 0.0
        assert_eq!(engine.evaluate(), 0.0);
    }

    #[test]
    fn test_soliton_envelope_power() {
        let p_zero = SolitonWaveEngine::compute_soliton_envelope_power(0.0);
        assert_eq!(p_zero, 0.0);

        let p_normal = SolitonWaveEngine::compute_soliton_envelope_power(2.5);
        assert_eq!(p_normal, 5.0);

        let p_nan = SolitonWaveEngine::compute_soliton_envelope_power(f64::NAN);
        assert_eq!(p_nan, 0.0);
    }

    #[test]
    fn test_soliton_wave_engine_evaluate_with_registry() {
        let registry = Arc::new(OmniscientRegistry::new());
        registry.set("soliton_amplitude", 0.8);
        registry.set("soliton_velocity", 1.5);
        registry.set("soliton_pos", 0.0);

        let mut engine = SolitonWaveEngine::new();
        assert!(engine.init(registry).is_ok());

        let eval = engine.evaluate();
        assert!(
            eval > 0.0,
            "Velocidad positiva y amplitud centrada deben producir señal positiva"
        );
        assert!(eval <= 1.0);
    }

    #[test]
    fn test_soliton_sub_dollar_scale_invariance() {
        let registry = Arc::new(OmniscientRegistry::new());
        // Simular token sub-dólar (DOGE a $0.15)
        registry.set_scoped("DOGEUSDT", "soliton_amplitude", 0.7);
        registry.set_scoped("DOGEUSDT", "soliton_velocity", 0.0015);
        registry.set_scoped("DOGEUSDT", "soliton_pos", 0.0);
        registry.set_scoped("DOGEUSDT", "mid_price", 0.15);

        let mut engine = SolitonWaveEngine::new();
        assert!(engine.init(registry).is_ok());

        let eval = engine.evaluate_for_coin(5, "DOGEUSDT");
        assert!(
            eval > 0.0 && eval <= 1.0,
            "Sub-dólar debe evaluar señal finita no-cero: {eval}"
        );
    }
}

#[cfg(test)]
mod qo_610_tests {
    use super::*;
    use crate::voto_espectral::ESCALAS_VOTO;

    #[test]
    fn qo_610_soliton_nucleo_pleno_colas_sech_y_antisimetria() {
        let a = 1.0;
        let mut x = [0.0; ESCALAS_VOTO];
        for (k, v) in x.iter_mut().enumerate() {
            *v = 0.1 * (k as f64 - 15.5); // de −1.55 a +1.65 alrededor de 0
        }
        let voto = SolitonWaveEngine::voto_espectral(&x, a);
        // Antisimetría estricta.
        for kk in 0..ESCALAS_VOTO {
            let idx_espejo = ESCALAS_VOTO - 1 - kk;
            if x[kk] != 0.0 && (x[kk] + x[idx_espejo]).abs() < 1e-12 {
                assert!(
                    (voto.en_escala(kk) + voto.en_escala(idx_espejo)).abs() < 1e-12,
                    "antisimetría rota en {}: {} vs {}",
                    kk,
                    voto.en_escala(kk),
                    voto.en_escala(idx_espejo)
                );
            }
        }
        // #650 — el pulso vive donde el momentum es FUERTE: la cola
        // (|x| grande = la onda viaja ahí) vota más que el núcleo quieto.
        // (El sech viejo lo tenía al revés: máxima convicción en x≈0.)
        let nucleo = voto.en_escala(15).abs(); // x = −0.05, sin información
        let cola = voto.en_escala(0).abs(); // x = −1.55, momentum fuerte
        assert!(cola > nucleo, "cola {} debe superar el núcleo {}", cola, nucleo);
        // CONTINUIDAD en x=0: sin salto de magnitud ni cambio de signo brusco.
        let mut x_grad = [0.0; ESCALAS_VOTO];
        x_grad[7] = 1e-9;
        let suave = SolitonWaveEngine::voto_espectral(&x_grad, a);
        assert!(suave.en_escala(7).abs() < 1e-8);
        // Acotado.
        for kk in 0..ESCALAS_VOTO {
            assert!(voto.en_escala(kk).abs() <= 1.0 + 1e-12);
        }
        // Amplitud inválida ⇒ 1.0 normalizador, sin inventar NaN.
        let voto_nan = SolitonWaveEngine::voto_espectral(&x, f64::NAN);
        assert!(voto_nan.en_escala(0).is_finite());
    }
}

#[cfg(test)]
mod qo_657_tests {
    use super::*;
    use std::sync::Arc;

    fn eval_con(vel: f64, amp: f64) -> f64 {
        let registry = Arc::new(OmniscientRegistry::new());
        registry.set("mid_price", 60_000.0);
        registry.set("soliton_velocity", vel);
        registry.set("soliton_amplitude", amp);
        registry.set("soliton_pos", 0.5);
        registry.set("soliton_time", 1.0);
        let mut engine = SolitonWaveEngine::new();
        assert!(engine.init(registry).is_ok());
        engine.evaluate_for_coin(0, "TESTUSDT")
    }

    /// #657 (F2-A3): la firma del vivo es CONTINUA (familia tanh(A·x) del
    /// voto espectral #650) — sin el salto de signum en vel=0, y con
    /// paridad de signo.
    #[test]
    fn qo_657_soliton_vivo_firma_continua() {
        let a = eval_con(1e-6, 1.0);
        let b = eval_con(-1e-6, 1.0);
        assert!(
            (a - b).abs() < 0.05,
            "sin salto en vel=0 (antes signum saltaba ±amplitud): {a} vs {b}"
        );
        let pos_v = eval_con(60.0, 1.0); // 60/60000*10 = 1e-2 ⇒ tanh(100)≈1
        let neg_v = eval_con(-60.0, 1.0);
        assert!(pos_v > 0.0 && neg_v < 0.0, "paridad de signo: {pos_v} vs {neg_v}");
        // Paridad aproximada: la firma es antisimétrica; la ENVOLVENTE cosh
        // depende de (pos − vel·t), no par en vel — el solitón viaja.
        assert!(
            (pos_v + neg_v).abs() < 0.05,
            "paridad de signo/magnitud: {pos_v} vs {neg_v}"
        );
    }
}

#[cfg(test)]
mod tensor1_tests {
    use super::*;
    use omniscient_registry::OmniscientRegistry;
    use std::sync::Arc;

    impl SolitonWaveEngine {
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
            let amp = registry
                .get_scoped_parameter(sym_opt, cid_opt, "soliton_amplitude", "SolitonWaveEngine")
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "order_flow_imbalance",
                        "SolitonWaveEngine",
                    )
                })
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "vol_delta",
                        "SolitonWaveEngine",
                    )
                })
                .map(|p| p.get_value())
                .unwrap_or(0.0);
            let vel = registry
                .get_scoped_parameter(sym_opt, cid_opt, "soliton_velocity", "SolitonWaveEngine")
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "price_velocity",
                        "SolitonWaveEngine",
                    )
                })
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "order_flow_velocity",
                        "SolitonWaveEngine",
                    )
                })
                .map(|p| p.get_value())
                .unwrap_or(0.0);
            let pos = registry
                .get_scoped_parameter(sym_opt, cid_opt, "soliton_pos", "SolitonWaveEngine")
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "quantum_position_deviation",
                        "SolitonWaveEngine",
                    )
                })
                .or_else(|| {
                    registry.get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "order_book_imbalance",
                        "SolitonWaveEngine",
                    )
                })
                .map(|p| p.get_value())
                .unwrap_or(0.0);
            let safe_amp_scale = registry
                .get_scoped_parameter(sym_opt, cid_opt, "soliton_amp_scale", "SolitonWaveEngine")
                .map(|p| p.get_value())
                .filter(|&amplitude_scale| {
                    SolitonWaveParams {
                        amplitude_scale,
                        ..self.params
                    }
                    .validate()
                    .is_ok()
                })
                .unwrap_or(self.params.amplitude_scale);
            let amp = amp * safe_amp_scale;

            let safe_vel_norm_scale = registry
                .get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "soliton_vel_norm_scale",
                    "SolitonWaveEngine",
                )
                .map(|p| p.get_value())
                .filter(|&velocity_norm_scale| {
                    SolitonWaveParams {
                        velocity_norm_scale,
                        ..self.params
                    }
                    .validate()
                    .is_ok()
                })
                .unwrap_or(self.params.velocity_norm_scale);

            let safe_sat_momento = registry
                .get_scoped_parameter(sym_opt, cid_opt, "soliton_sat_momento", "SolitonWaveEngine")
                .map(|p| p.get_value())
                .filter(|&sat_momento| {
                    SolitonWaveParams {
                        sat_momento,
                        ..self.params
                    }
                    .validate()
                    .is_ok()
                })
                .unwrap_or(self.params.sat_momento);

            let t_time = registry
                .get_scoped_parameter(sym_opt, cid_opt, "soliton_time", "SolitonWaveEngine")
                .map(|p| p.get_value())
                .filter(|&default_t_time| {
                    SolitonWaveParams {
                        default_t_time,
                        ..self.params
                    }
                    .validate()
                    .is_ok()
                })
                .unwrap_or(self.params.default_t_time);

            let mid_price = registry
                .get_scoped_parameter(sym_opt, cid_opt, "mid_price", "SolitonWaveEngine")
                .map(|p| p.get_value())
                .unwrap_or(0.0);
            // D-348: Adimensionalizar velocidad respecto al precio nominal para evitar colapso de sech(x) en BTC/ETH
            // G-04 — GUARDS NaN RESTAURADOS: la adimensionalización D-348
            // eliminó los checks de finitud — un NaN en vel/amp/pos propagaba
            // a la señal. Los guards internos de compute_soliton_amplitude
            // protegen los parámetros, pero vel.signum() y la división
            // necesitan protección explícita aquí.
            let vel = if vel.is_finite() { vel } else { return 0.0 };
            let amp = if amp.is_finite() { amp } else { return 0.0 };
            let pos = if pos.is_finite() { pos } else { return 0.0 };
            // AGY-AUD-P12: Adimensionalizar velocidad respecto al precio nominal de forma
            // universal para cualquier activo (invarianza de escala en todo el universo continuo).
            let norm_vel = if mid_price > 1e-8 && vel.abs() > 1e-12 {
                (vel / mid_price) * safe_vel_norm_scale
            } else {
                vel
            };

            let amp_val =
                Self::compute_soliton_amplitude(amp, norm_vel, pos, t_time).clamp(0.0, 1.0);
            if amp_val.is_finite() {
                // #657 (F2-A3) — ERRADICACIÓN sombra/vivo: firma CONTINUA del
                // momentum (familia tanh(A·x) del voto espectral #650 — sin
                // escalón de signum en vel=0). SAT_MOMENTO: 1 bp/s de
                // momentum adimensional ≈ tanh(1); el cosh sigue aportando la
                // amplitud (pico donde hay momentum).
                (norm_vel * safe_sat_momento).tanh() * amp_val
            } else {
                0.0
            }
        }
    }

    #[test]
    fn tensor1_es_valido_equivale_a_validate() {
        let edges = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            -1.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            1e-9,
            0.009999,
            0.01,
            0.1,
            10.0,
            10.000001,
            100.0,
            1e-3,
            1e6,
            0.5,
        ];
        for &v in &edges {
            for campo in 0..5u8 {
                let mut p = SolitonWaveParams::default();
                match campo {
                    0 => p.amplitude_scale = v,
                    1 => p.velocity_norm_scale = v,
                    2 => p.sat_momento = v,
                    3 => p.default_t_time = v,
                    _ => p.envelope_power_factor = v,
                }
                assert_eq!(
                    p.es_valido(),
                    p.validate().is_ok(),
                    "campo {campo} valor {v}"
                );
            }
        }
        // Dos campos inválidos a la vez y borde exacto de rango.
        let mut p = SolitonWaveParams {
            amplitude_scale: f64::NAN,
            ..SolitonWaveParams::default()
        };
        p.sat_momento = f64::INFINITY;
        assert_eq!(p.es_valido(), p.validate().is_ok());
        let q = SolitonWaveParams {
            amplitude_scale: 0.01,
            velocity_norm_scale: 100.0,
            sat_momento: 1e6,
            default_t_time: 0.001,
            envelope_power_factor: 10.0,
        };
        assert!(q.es_valido() && q.validate().is_ok());
    }

    fn registro_soliton(malos: bool) -> Arc<OmniscientRegistry> {
        let r = Arc::new(OmniscientRegistry::new());
        r.set("soliton_amplitude", 0.8);
        r.set("soliton_velocity", 1.5);
        r.set("soliton_pos", 0.0);
        r.set("mid_price", 60_000.0);
        if malos {
            r.set("soliton_amp_scale", f64::NAN);
            r.set("soliton_vel_norm_scale", f64::INFINITY);
            r.set("soliton_sat_momento", -5.0);
            r.set("soliton_time", 2.0);
        } else {
            r.set("soliton_amp_scale", 2.0);
            r.set("soliton_vel_norm_scale", 20.0);
            r.set("soliton_sat_momento", 2e4);
            r.set("soliton_time", 0.5);
        }
        r
    }

    #[test]
    fn tensor1_evaluate_for_coin_bit_a_bit() {
        let casos = [
            registro_soliton(false),
            registro_soliton(true),
            Arc::new(OmniscientRegistry::new()),
        ];
        for reg in &casos {
            for params_malos in [false, true] {
                let mut e = SolitonWaveEngine::new();
                if params_malos {
                    e.params.amplitude_scale = f64::NAN;
                    e.params.envelope_power_factor = 0.0;
                }
                let _ = e.init(reg.clone());
                for &(cid, sym) in &[(0usize, ""), (3, "TESTUSDT"), (9, "DOGEUSDT")] {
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
    fn evaluate_for_coin_antiguo(engine: &SolitonWaveEngine, coin_id: usize, symbol: &str) -> f64 {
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
        let amp = registry
            .get_scoped_parameter(sym_opt, cid_opt, "soliton_amplitude", "SolitonWaveEngine")
            .or_else(|| {
                registry.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "order_flow_imbalance",
                    "SolitonWaveEngine",
                )
            })
            .or_else(|| {
                registry.get_scoped_parameter(sym_opt, cid_opt, "vol_delta", "SolitonWaveEngine")
            })
            .map(|p| p.get_value())
            .unwrap_or(0.0);
        let vel = registry
            .get_scoped_parameter(sym_opt, cid_opt, "soliton_velocity", "SolitonWaveEngine")
            .or_else(|| {
                registry.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "price_velocity",
                    "SolitonWaveEngine",
                )
            })
            .or_else(|| {
                registry.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "order_flow_velocity",
                    "SolitonWaveEngine",
                )
            })
            .map(|p| p.get_value())
            .unwrap_or(0.0);
        let pos = registry
            .get_scoped_parameter(sym_opt, cid_opt, "soliton_pos", "SolitonWaveEngine")
            .or_else(|| {
                registry.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "quantum_position_deviation",
                    "SolitonWaveEngine",
                )
            })
            .or_else(|| {
                registry.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "order_book_imbalance",
                    "SolitonWaveEngine",
                )
            })
            .map(|p| p.get_value())
            .unwrap_or(0.0);
        let safe_amp_scale = registry
            .get_scoped_parameter(sym_opt, cid_opt, "soliton_amp_scale", "SolitonWaveEngine")
            .map(|p| p.get_value())
            .filter(|&amplitude_scale| {
                SolitonWaveParams {
                    amplitude_scale,
                    ..engine.params
                }
                .es_valido()
            })
            .unwrap_or(engine.params.amplitude_scale);
        let amp = amp * safe_amp_scale;

        let safe_vel_norm_scale = registry
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "soliton_vel_norm_scale",
                "SolitonWaveEngine",
            )
            .map(|p| p.get_value())
            .filter(|&velocity_norm_scale| {
                SolitonWaveParams {
                    velocity_norm_scale,
                    ..engine.params
                }
                .es_valido()
            })
            .unwrap_or(engine.params.velocity_norm_scale);

        let safe_sat_momento = registry
            .get_scoped_parameter(sym_opt, cid_opt, "soliton_sat_momento", "SolitonWaveEngine")
            .map(|p| p.get_value())
            .filter(|&sat_momento| {
                SolitonWaveParams {
                    sat_momento,
                    ..engine.params
                }
                .es_valido()
            })
            .unwrap_or(engine.params.sat_momento);

        let t_time = registry
            .get_scoped_parameter(sym_opt, cid_opt, "soliton_time", "SolitonWaveEngine")
            .map(|p| p.get_value())
            .filter(|&default_t_time| {
                SolitonWaveParams {
                    default_t_time,
                    ..engine.params
                }
                .es_valido()
            })
            .unwrap_or(engine.params.default_t_time);

        let mid_price = registry
            .get_scoped_parameter(sym_opt, cid_opt, "mid_price", "SolitonWaveEngine")
            .map(|p| p.get_value())
            .unwrap_or(0.0);
        // D-348: Adimensionalizar velocidad respecto al precio nominal para evitar colapso de sech(x) en BTC/ETH
        // G-04 — GUARDS NaN RESTAURADOS: la adimensionalización D-348
        // eliminó los checks de finitud — un NaN en vel/amp/pos propagaba
        // a la señal. Los guards internos de compute_soliton_amplitude
        // protegen los parámetros, pero vel.signum() y la división
        // necesitan protección explícita aquí.
        let vel = if vel.is_finite() { vel } else { return 0.0 };
        let amp = if amp.is_finite() { amp } else { return 0.0 };
        let pos = if pos.is_finite() { pos } else { return 0.0 };
        // AGY-AUD-P12: Adimensionalizar velocidad respecto al precio nominal de forma
        // universal para cualquier activo (invarianza de escala en todo el universo continuo).
        let norm_vel = if mid_price > 1e-8 && vel.abs() > 1e-12 {
            (vel / mid_price) * safe_vel_norm_scale
        } else {
            vel
        };

        let amp_val = SolitonWaveEngine::compute_soliton_amplitude(amp, norm_vel, pos, t_time)
            .clamp(0.0, 1.0);
        if amp_val.is_finite() {
            // #657 (F2-A3) — ERRADICACIÓN sombra/vivo: firma CONTINUA del
            // momentum (familia tanh(A·x) del voto espectral #650 — sin
            // escalón de signum en vel=0). SAT_MOMENTO: 1 bp/s de
            // momentum adimensional ≈ tanh(1); el cosh sigue aportando la
            // amplitud (pico donde hay momentum).
            (norm_vel * safe_sat_momento).tanh() * amp_val
        } else {
            0.0
        }
    }
    #[test]
    fn tensor3_secuencia_bit_a_bit() {
        let registry = Arc::new(OmniscientRegistry::new());
        let mut engine = SolitonWaveEngine::new();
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

        let paso = |engine: &SolitonWaveEngine| {
            for &(cid, sym) in MONEDAS {
                let nuevo = engine.evaluate_for_coin(cid, sym).to_bits();
                let viejo = evaluate_for_coin_antiguo(engine, cid, sym).to_bits();
                assert_eq!(nuevo, viejo, "cid={cid} sym={sym:?}");
            }
        };

        // Arranque en frio, registro vacio.
        paso(&engine);

        // vol_delta, order_flow_velocity y order_book_imbalance quedan ausentes. Modo 0: global+scoped; 1: solo scoped BTCUSDT/coin3;
        // 2: solo global (claves que TENSOR3 fijo como globales).
        const CLAVES: &[(&str, u8)] = &[
            ("soliton_amplitude", 1),
            ("order_flow_imbalance", 0),
            ("soliton_velocity", 1),
            ("price_velocity", 0),
            ("soliton_pos", 1),
            ("quantum_position_deviation", 0),
            ("soliton_amp_scale", 0),
            ("soliton_vel_norm_scale", 0),
            ("soliton_sat_momento", 2),
            ("soliton_time", 0),
            ("mid_price", 0),
        ];

        for i in 0..CASOS {
            let x = prox();
            let v = if i % 7 == 0 {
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

        // Regimen no saturado de tanh(norm_vel * safe_sat_momento) para verificar
        // get_value_raw("soliton_sat_momento") frente al fallback 1e4 (|nv * sat| < 19.07).
        registry.set_scoped("BTCUSDT", "soliton_amplitude", 1.0);
        registry.set_scoped("BTCUSDT", "soliton_velocity", 50.0);
        registry.set_scoped("BTCUSDT", "soliton_pos", 0.0);
        registry.set_scoped("BTCUSDT", "soliton_amp_scale", 1.0);
        registry.set_scoped("BTCUSDT", "soliton_vel_norm_scale", 1.0);
        registry.set_scoped("BTCUSDT", "soliton_time", 0.05);
        registry.set_scoped("BTCUSDT", "mid_price", 100_000.0);
        registry.set("soliton_sat_momento", 200.0);
        paso(&engine);
        registry.set("soliton_sat_momento", 500_000.0);
        paso(&engine);
    }
}
