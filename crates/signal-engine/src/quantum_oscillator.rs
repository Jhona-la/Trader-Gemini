use omniscient_registry::OmniscientRegistry;
use std::sync::Arc;
use strategy_core::QuantumStrategy;
use crate::voto_espectral::VotoEspectral;

pub const ESCALAS_OSCILADOR: usize = 32;

/// ⚛️ ALGORITMO #80: SUAVIZADOR POR OSCILADOR ANARMÓNICO CUÁNTICO (QUANTUM OSCILLATOR ENGINE)
/// Simula el comportamiento del estado fundamental del precio en un pozo de potencial anarmónico V(x) = 1/2 k x^2 + lambda x^4,
/// filtrando ruido estocástico no-lineal con cero desfase de fase.
/// ⚛️ OLA Ω123: Parámetros desacoplados y configurables para el oscilador anarmónico cuántico
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantumOscillatorParams {
    /// Constante del resorte cuántico k_spring (default: 1.0)
    pub k_spring: f64,
    /// Coeficiente anarmónico no-lineal lambda_anharmonic (default: 0.1)
    pub lambda_anharmonic: f64,
    /// Factor de escala de confinamiento cuántico alpha_confinement (default: 0.5)
    pub alpha_confinement: f64,
}

impl Default for QuantumOscillatorParams {
    fn default() -> Self {
        Self {
            k_spring: 1.0,
            lambda_anharmonic: 0.1,
            alpha_confinement: 0.5,
        }
    }
}

impl QuantumOscillatorParams {
    pub fn validate(&self) -> Result<(), String> {
        if !self.k_spring.is_finite() || !(0.0..=100.0).contains(&self.k_spring) {
            return Err(format!("Invalid k_spring: {}", self.k_spring));
        }
        if !self.lambda_anharmonic.is_finite() || !(0.0..=10.0).contains(&self.lambda_anharmonic) {
            return Err(format!("Invalid lambda_anharmonic: {}", self.lambda_anharmonic));
        }
        if !self.alpha_confinement.is_finite() || !(0.01..=10.0).contains(&self.alpha_confinement) {
            return Err(format!("Invalid alpha_confinement: {}", self.alpha_confinement));
        }
        Ok(())
    }
}

#[derive(Clone)]
#[repr(C, align(64))]
pub struct QuantumOscillatorEngine {
    registry: Option<Arc<OmniscientRegistry>>,
    pub params: QuantumOscillatorParams,
}

impl Default for QuantumOscillatorEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for QuantumOscillatorEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantumOscillatorEngine")
            .field("params", &self.params)
            .finish()
    }
}

impl QuantumOscillatorEngine {
    pub fn new() -> Self {
        Self {
            registry: None,
            params: QuantumOscillatorParams::default(),
        }
    }

    /// OLA Ω123: Constructor con parámetros desacoplados específicos
    pub fn with_params(mut self, params: QuantumOscillatorParams) -> Self {
        if params.validate().is_ok() {
            self.params = params;
        }
        self
    }

    /// OLA Ω123: Actualización dinámica de parámetros
    pub fn update_params(&mut self, params: QuantumOscillatorParams) {
        if params.validate().is_ok() {
            self.params = params;
        }
    }

    /// Calcula la fuerza del pozo de potencial anarmónico en O(1)
    #[inline(always)]
    pub fn compute_quantum_restoring_force(
        position: f64,
        k_spring: f64,
        lambda_anharmonic: f64,
    ) -> f64 {
        // FIX #648: Sanitizar y acotar posición para evitar desbordamiento cúbico x^3
        let safe_x = if position.is_finite() {
            position.clamp(-10.0, 10.0)
        } else {
            0.0
        };
        let safe_k = if k_spring.is_finite() && k_spring >= 0.0 {
            k_spring
        } else {
            1.0
        };
        let safe_l = if lambda_anharmonic.is_finite() && lambda_anharmonic >= 0.0 {
            lambda_anharmonic
        } else {
            0.1
        };

        let res = -(safe_k * safe_x + 4.0 * safe_l * safe_x * safe_x * safe_x);
        if res.is_finite() {
            res
        } else {
            0.0
        }
    }

    /// Calcula la probabilidad de colapso en estado de superposición cuántica $|\psi(x)|^2$ (Punto #260)
    #[inline(always)]
    pub fn compute_superposition_probability(position: f64, mass_freq_alpha: f64) -> f64 {
        let safe_x = if position.is_finite() {
            position.clamp(-10.0, 10.0)
        } else {
            0.0
        };
        let safe_alpha = if mass_freq_alpha.is_finite() && mass_freq_alpha > 0.0 {
            mass_freq_alpha.clamp(0.01, 10.0)
        } else {
            1.0
        };

        let norm = (safe_alpha / std::f64::consts::PI).sqrt();
        let prob = norm * (-safe_alpha * safe_x * safe_x).exp();
        if prob.is_finite() {
            prob.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// #609 (Ola 31) — VOTO ESPECTRAL del pozo: la fuerza restauradora con
    /// el confinamiento de AGY-P14, evaluada en el DESPLAZAMIENTO DE CADA
    /// ESCALA x(τ) de la malla del TemporalSpectrum (momentum_z por banda).
    /// Es la refactorización espectral del motor: el voto deja de ser el
    /// escalar del libro actual (`quantum_position_deviation`) y pasa a ser
    /// un espectro que τ* del consejo puede rebanar. Puro y sin estado —
    /// la sombra observacional del core lo computa AL LADO del voto vivo
    /// (bit a bit intacto hasta el cambio ordenado con oráculo).
    /// OLA Ω123: Voto espectral con parámetros desacoplados configurables
    pub fn voto_espectral_with_params(
        desplazamientos: &[f64; ESCALAS_OSCILADOR],
        params: &QuantumOscillatorParams,
    ) -> VotoEspectral {
        let safe_alpha = if params.alpha_confinement.is_finite() && params.alpha_confinement > 0.0 {
            params.alpha_confinement.clamp(0.01, 10.0)
        } else {
            0.5
        };
        let k_spring = params.k_spring;
        let lambda_anharmonic = params.lambda_anharmonic;
        VotoEspectral::desde_espectro(desplazamientos, |x| {
            let safe_x = if x.is_finite() { x.clamp(-10.0, 10.0) } else { 0.0 };
            let force = Self::compute_quantum_restoring_force(safe_x, k_spring, lambda_anharmonic);
            let confinement = (-safe_alpha * safe_x * safe_x).exp().clamp(0.0, 1.0);
            (force * confinement).clamp(-1.0, 1.0)
        })
    }

    /// #609 (Ola 31) — VOTO ESPECTRAL del pozo legado
    pub fn voto_espectral(
        desplazamientos: &[f64; ESCALAS_OSCILADOR],
        k_spring: f64,
        lambda_anharmonic: f64,
        alpha: f64,
    ) -> VotoEspectral {
        Self::voto_espectral_with_params(
            desplazamientos,
            &QuantumOscillatorParams {
                k_spring,
                lambda_anharmonic,
                alpha_confinement: alpha,
            },
        )
    }
}

impl QuantumStrategy for QuantumOscillatorEngine {
    fn name(&self) -> &str {
        "QuantumOscillatorEngine"
    }

    fn init(&mut self, registry: Arc<OmniscientRegistry>) -> Result<(), String> {
        self.registry = Some(registry);
        Ok(())
    }

    fn evaluate(&self) -> f64 {
        self.evaluate_for_coin(0, "")
    }

    fn evaluate_for_coin(&self, coin_id: usize, symbol: &str) -> f64 {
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
        let r = match self.registry.as_ref() {
            Some(reg) => reg,
            None => return 0.0,
        };
        let pos = r
            .get_scoped_parameter_value(sym_opt, cid_opt, "quantum_position_deviation", false)
            .or_else(|| {
                r.get_scoped_parameter_value(sym_opt, cid_opt, "order_book_imbalance", false)
            })
            .or_else(|| {
                r.get_scoped_parameter_value(sym_opt, cid_opt, "order_flow_imbalance", false)
            })
            .unwrap_or(0.0);
        // H2-9 (RONDA 3, GLM 112) — CONTRATO: los tres knobs cuánticos
        // (k_spring=1.0, lambda=0.1, alpha=0.5) NO tienen escritor
        // productivo — sus defaults SON la física del motor, pinneada
        // por los tests (F=−k·x−λ·x³, confinamiento e^(−α·x²)). Esto es
        // deliberado, no deriva: publicarlos del genoma abriría un canal
        // evolutivo sobre el oscilador vivo del ensamble (precedente
        // #535 hawkes_excitation_gene) — ola con oráculo si el consejo
        // lo pide. El contrato h2_9 pinnéa defaults + ausencia-de-escritor.
        let k_spring = r
            .get_scoped_parameter_value(sym_opt, cid_opt, "quantum_k_spring", false)
            .unwrap_or(self.params.k_spring);
        let lambda = r
            .get_scoped_parameter_value(sym_opt, cid_opt, "quantum_lambda_anharmonic", false)
            .unwrap_or(self.params.lambda_anharmonic);

        let alpha = r
            .get_scoped_parameter_value(sym_opt, cid_opt, "quantum_alpha", false)
            .unwrap_or(self.params.alpha_confinement)
            .clamp(0.01, 10.0);

        if !pos.is_finite() || !k_spring.is_finite() || !lambda.is_finite() {
            return 0.0;
        }
        let force = Self::compute_quantum_restoring_force(pos, k_spring, lambda);
        // AGY-AUD-P14: Modulación por envolvente de confinamiento cuántico:
        // C(x) = exp(-alpha * x^2). En el pozo confinado (x moderado), la fuerza restauradora
        // rige la reversión a la media. En estados del continuo / ruptura cuántica (|x| extremo),
        // C(x) tiende a 0, evitando que el oscilador luche suicidamente contra rupturas supersónicas.
        let confinement = (-alpha * pos * pos).exp().clamp(0.0, 1.0);
        (force * confinement).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantum_restoring_force() {
        let force = QuantumOscillatorEngine::compute_quantum_restoring_force(1.0, 1.0, 0.5);
        assert_eq!(force, -(1.0 + 4.0 * 0.5));
    }

    #[test]
    fn test_quantum_superposition_probability() {
        let prob_center = QuantumOscillatorEngine::compute_superposition_probability(0.0, 1.0);
        assert!(prob_center > 0.0 && prob_center <= 1.0);

        let prob_tail = QuantumOscillatorEngine::compute_superposition_probability(3.0, 1.0);
        assert!(prob_tail < prob_center);
        assert!(prob_tail >= 0.0);

        let prob_nan = QuantumOscillatorEngine::compute_superposition_probability(f64::NAN, 1.0);
        assert!(prob_nan.is_finite());
    }

    #[test]
    fn test_quantum_oscillator_engine_evaluate_with_registry() {
        let registry = Arc::new(OmniscientRegistry::new());
        registry.set("quantum_position_deviation", 0.5);
        registry.set("quantum_k_spring", 1.0);
        registry.set("quantum_lambda_anharmonic", 0.1);

        let mut engine = QuantumOscillatorEngine::new();
        assert!(engine.init(registry).is_ok());

        let eval = engine.evaluate();
        assert!(
            eval < 0.0,
            "Desviación positiva debe generar fuerza restauradora negativa"
        );
        assert!(eval >= -1.0 && eval <= 1.0);
    }

    #[test]
    fn test_quantum_oscillator_breakout_suppression() {
        let registry = Arc::new(OmniscientRegistry::new());
        // Desviación extrema de breakout (pos = 6.0)
        registry.set("quantum_position_deviation", 6.0);
        registry.set("quantum_k_spring", 1.0);
        registry.set("quantum_lambda_anharmonic", 0.1);
        registry.set("quantum_alpha", 0.5);

        let mut engine = QuantumOscillatorEngine::new();
        assert!(engine.init(registry).is_ok());

        let eval = engine.evaluate();
        // Confinamiento exp(-0.5 * 36) = exp(-18) < 1e-7: la fuerza restauradora debe amortiguarse a ~0
        assert!(
            eval.abs() < 1e-4,
            "Breakout cuántico extremo debe tener voto amortiguado, no luchar contra la tendencia: {eval}"
        );
    }

    /// H2-9 (RONDA 3, GLM 112) — CONTRATO de los knobs cuánticos: los
    /// defaults (1.0/0.1/0.5) SON la física del motor. La AUSENCIA de
    /// escritor productivo no es deriva: sin las claves, el motor evalúa
    /// BIT-IDÉNTICO a como evalúa con los defaults escritos explícitos.
    /// Si una ola futura los publica del genoma (canal evolutivo,
    /// precedente #535), este test no cambia — pero el oráculo sí será
    /// obligatorio (motor vivo del ensamble).
    #[test]
    fn h2_9_ausencia_de_knobs_es_bit_identica_a_los_defaults_de_fisica() {
        // Sin ninguna clave en el registro (arranque limpio).
        let registry_vacio = Arc::new(OmniscientRegistry::new());
        registry_vacio.set("quantum_position_deviation", 2.5);
        let mut engine_vacio = QuantumOscillatorEngine::new();
        engine_vacio.init(registry_vacio).unwrap();
        let eval_vacio = engine_vacio.evaluate();

        // Con los defaults ESCRITOS explícitos (mismos valores).
        let registry_explicito = Arc::new(OmniscientRegistry::new());
        registry_explicito.set("quantum_position_deviation", 2.5);
        registry_explicito.set("quantum_k_spring", 1.0);
        registry_explicito.set("quantum_lambda_anharmonic", 0.1);
        registry_explicito.set("quantum_alpha", 0.5);
        let mut engine_explicito = QuantumOscillatorEngine::new();
        engine_explicito.init(registry_explicito).unwrap();
        let eval_explicito = engine_explicito.evaluate();

        assert!(
            eval_vacio.is_finite() && eval_explicito.is_finite(),
            "ambos finitos: {eval_vacio} / {eval_explicito}"
        );
        assert_eq!(
            eval_vacio.to_bits(),
            eval_explicito.to_bits(),
            "ausencia de knobs == defaults de física (bit-identico): {eval_vacio} vs {eval_explicito}"
        );

        // Y un knob DISTINTO sí cambia la física (el pin no es vacuo).
        let registry_distinto = Arc::new(OmniscientRegistry::new());
        registry_distinto.set("quantum_position_deviation", 2.5);
        registry_distinto.set("quantum_k_spring", 4.0);
        let mut engine_distinto = QuantumOscillatorEngine::new();
        engine_distinto.init(registry_distinto).unwrap();
        let eval_distinto = engine_distinto.evaluate();
        assert_ne!(
            eval_distinto.to_bits(),
            eval_vacio.to_bits(),
            "k_spring=4.0 cambia la fuerza restauradora: el contrato discrimina"
        );
    }
}

#[cfg(test)]
mod qo_609_tests {
    use super::*;
    use crate::voto_espectral::ESCALAS_VOTO;

    #[test]
    fn qo_609_voto_espectral_antisimetrico_y_confinado() {
        let mut x_pos = [0.0; ESCALAS_VOTO];
        let mut x_neg = [0.0; ESCALAS_VOTO];
        let mut x_extremo = [0.0; ESCALAS_VOTO];
        for (k, v) in x_pos.iter_mut().enumerate() {
            *v = 0.1 * (k as f64 + 1.0); // desplazamientos crecientes
            x_neg[k] = -*v;
            x_extremo[k] = 10.0; // estado del continuo (ruptura)
        }
        let (k, l, a) = (1.0, 0.1, 0.5);
        let voto_pos = QuantumOscillatorEngine::voto_espectral(&x_pos, k, l, a);
        let voto_neg = QuantumOscillatorEngine::voto_espectral(&x_neg, k, l, a);
        let voto_extremo = QuantumOscillatorEngine::voto_espectral(&x_extremo, k, l, a);
        // Antisimetría: x → −x ⇒ voto → −voto (el pozo es impar).
        for kk in 0..ESCALAS_VOTO {
            let vp = voto_pos.en_escala(kk);
            let vn = voto_neg.en_escala(kk);
            assert!((vp + vn).abs() < 1e-12, "escala {}: {} vs {}", kk, vp, vn);
            assert!(vp.abs() <= 1.0);
        }
        // Confinamiento AGY-P14: en |x|=10 el voto se amortigua a ~0.
        for kk in 0..ESCALAS_VOTO {
            assert!(voto_extremo.en_escala(kk).abs() < 1e-3);
        }
        // Desplazamientos nulos ⇒ voto nulo.
        let cero = QuantumOscillatorEngine::voto_espectral(&[0.0; ESCALAS_VOTO], k, l, a);
        assert_eq!(cero.dominante(), None, "sin convicción no hay dominante");
    }

    #[test]
    fn qo_609_confinamiento_amortigua_la_escala_extrema() {
        // AGY-P14 por escala: la misma desviación extrema (estado del
        // continuo) vota MÁS DEBIL que la moderada — el oscilador no lucha
        // contra rupturas, escala a escala.
        let mut x = [0.0; ESCALAS_VOTO];
        x[5] = 1.0; // desplazamiento moderado (confinado)
        x[25] = 6.0; // desplazamiento extremo (ruptura)
        let voto = QuantumOscillatorEngine::voto_espectral(&x, 1.0, 0.1, 0.5);
        assert!(
            voto.en_escala(25).abs() < voto.en_escala(5).abs(),
            "la escala de ruptura debe votar más débil: moderada={} extrema={}",
            voto.en_escala(5).abs(),
            voto.en_escala(25).abs()
        );
    }
}

#[cfg(test)]
mod tensor3_bit_a_bit {
    use super::*;

    /// TENSOR3: copia literal del evaluate_for_coin anterior (sondas con
    /// get_scoped_parameter y clone del Arc), solo para contraste to_bits.
    fn evaluate_for_coin_antiguo(
        engine: &QuantumOscillatorEngine,
        coin_id: usize,
        symbol: &str,
    ) -> f64 {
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
        let r = match engine.registry.as_ref() {
            Some(reg) => reg,
            None => return 0.0,
        };
        let pos = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "quantum_position_deviation",
                "QuantumOscillatorEngine",
            )
            .or_else(|| {
                r.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "order_book_imbalance",
                    "QuantumOscillatorEngine",
                )
            })
            .or_else(|| {
                r.get_scoped_parameter(
                    sym_opt,
                    cid_opt,
                    "order_flow_imbalance",
                    "QuantumOscillatorEngine",
                )
            })
            .map(|p| p.get_value())
            .unwrap_or(0.0);
        let k_spring = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "quantum_k_spring",
                "QuantumOscillatorEngine",
            )
            .map(|p| p.get_value())
            .unwrap_or(engine.params.k_spring);
        let lambda = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "quantum_lambda_anharmonic",
                "QuantumOscillatorEngine",
            )
            .map(|p| p.get_value())
            .unwrap_or(engine.params.lambda_anharmonic);
        let alpha = r
            .get_scoped_parameter(sym_opt, cid_opt, "quantum_alpha", "QuantumOscillatorEngine")
            .map(|p| p.get_value())
            .unwrap_or(engine.params.alpha_confinement)
            .clamp(0.01, 10.0);
        if !pos.is_finite() || !k_spring.is_finite() || !lambda.is_finite() {
            return 0.0;
        }
        let force = QuantumOscillatorEngine::compute_quantum_restoring_force(pos, k_spring, lambda);
        let confinement = (-alpha * pos * pos).exp().clamp(0.0, 1.0);
        (force * confinement).clamp(-1.0, 1.0)
    }

    #[test]
    fn tensor3_secuencia_bit_a_bit() {
        let registry = Arc::new(OmniscientRegistry::new());
        let mut engine = QuantumOscillatorEngine::new();
        engine.init(registry.clone()).unwrap();
        let monedas: &[(usize, &str)] = &[
            (0usize, ""),
            (3usize, "BTCUSDT"),
            (7usize, "ETHUSDT"),
            (3usize, ""),
        ];
        let paso = |engine: &QuantumOscillatorEngine| {
            for &(cid, sym) in monedas {
                let nuevo = engine.evaluate_for_coin(cid, sym).to_bits();
                let viejo = evaluate_for_coin_antiguo(engine, cid, sym).to_bits();
                assert_eq!(nuevo, viejo, "cid={cid} sym={sym:?}");
            }
        };
        // 1. Arranque frio: registro vacio.
        paso(&engine);
        // 2. Global de posicion.
        registry.set("quantum_position_deviation", 2.5);
        paso(&engine);
        // 3. La clave aparece mas tarde en ambito de simbolo.
        registry.set_scoped("BTCUSDT", "quantum_k_spring", 1.5);
        paso(&engine);
        // 4. NaN en ambito de moneda.
        registry.set_for_coin(7usize, "quantum_alpha", f64::NAN);
        paso(&engine);
        // 5. Inf global.
        registry.set("quantum_lambda_anharmonic", f64::INFINITY);
        paso(&engine);
        // 6. Fallback order_flow_imbalance scoped (la primaria global sigue
        // presente: cubre el caso "Scoped gana / global de respaldo").
        registry.set_scoped("ETHUSDT", "order_flow_imbalance", 0.3);
        paso(&engine);
        // 7. NaN global en la clave primaria.
        registry.set("quantum_position_deviation", f64::NAN);
        paso(&engine);
    }
}
