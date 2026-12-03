use crate::QuantumStrategy;
use omniscient_registry::{OmniscientRegistry, ParameterKind};
use std::f64;
use std::fmt;
use std::sync::Arc;

/// ⚡ ARBITRAJE ESTADÍSTICO COINTEGRADO VECTORES VECM (JOHANSEN COINTEGRATION ENGINE)
/// Mide la relación de equilibrio a largo plazo entre pares de activos (e.g. ADA/AVAX, DOGE/SHIB).
/// Opera la reversión a la media en nanosegundos cuando el Z-Score supera |Z| > 2.5.
/// ⚡ OLA Ω129: Parámetros desacoplados y configurables para el motor de cointegración VECM
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VecmArbitrageParams {
    /// Umbral Z-score de entrada para reversión continua (default: 1.5)
    pub z_entry_threshold: f64,
    /// Umbral Z-score de saturación plena de señal (default: 3.0)
    pub z_saturation: f64,
    /// Cota mínima del parámetro discreto del estimador de momentos (default: 0.01)
    pub speed_clamp_min: f64,
    /// Cota máxima del parámetro discreto; su peso efectivo no supera 1 (default: 1.0)
    pub speed_clamp_max: f64,
    /// Ganancia adaptativa RLS para estimación de beta (default: 0.001)
    pub rls_gain: f64,
}

impl Default for VecmArbitrageParams {
    fn default() -> Self {
        Self {
            z_entry_threshold: 1.5,
            z_saturation: 3.0,
            speed_clamp_min: 0.01,
            speed_clamp_max: 1.0,
            rls_gain: 0.001,
        }
    }
}

impl VecmArbitrageParams {
    pub fn validate(&self) -> Result<(), String> {
        if !self.z_entry_threshold.is_finite() || !(0.1..=10.0).contains(&self.z_entry_threshold) {
            return Err(format!("Invalid z_entry_threshold: {}", self.z_entry_threshold));
        }
        if !self.z_saturation.is_finite()
            || !(0.5..=20.0).contains(&self.z_saturation)
            || self.z_saturation <= self.z_entry_threshold
        {
            return Err(format!("Invalid z_saturation: {}", self.z_saturation));
        }
        if !self.speed_clamp_min.is_finite() || !(1e-5..=1.0).contains(&self.speed_clamp_min) {
            return Err(format!("Invalid speed_clamp_min: {}", self.speed_clamp_min));
        }
        if !self.speed_clamp_max.is_finite()
            || !(0.01..=10.0).contains(&self.speed_clamp_max)
            || self.speed_clamp_max <= self.speed_clamp_min
        {
            return Err(format!("Invalid speed_clamp_max: {}", self.speed_clamp_max));
        }
        if !self.rls_gain.is_finite() || !(1e-6..=0.1).contains(&self.rls_gain) {
            return Err(format!("Invalid rls_gain: {}", self.rls_gain));
        }
        Ok(())
    }

    /// TENSOR1 (Propuesta 5): misma conjunción de condiciones que
    /// `validate().is_ok()`, sin construir `Err(format!(...))` en el
    /// camino del tick. `validate()` conserva sus mensajes para quien
    /// lo use fuera del tick.
    #[inline]
    pub fn es_valido(&self) -> bool {
        self.z_entry_threshold.is_finite()
            && (0.1..=10.0).contains(&self.z_entry_threshold)
            && self.z_saturation.is_finite()
            && (0.5..=20.0).contains(&self.z_saturation)
            && self.z_saturation > self.z_entry_threshold
            && self.speed_clamp_min.is_finite()
            && (1e-5..=1.0).contains(&self.speed_clamp_min)
            && self.speed_clamp_max.is_finite()
            && (0.01..=10.0).contains(&self.speed_clamp_max)
            && self.speed_clamp_max > self.speed_clamp_min
            && self.rls_gain.is_finite()
            && (1e-6..=0.1).contains(&self.rls_gain)
    }
}

/// ⚡ ARBITRAJE ESTADÍSTICO COINTEGRADO VECTORES VECM (JOHANSEN COINTEGRATION ENGINE)
/// Mide la relación de equilibrio a largo plazo entre pares de activos (e.g. ADA/AVAX, DOGE/SHIB).
/// Opera la reversión a la media en nanosegundos cuando el Z-Score supera |Z| > 2.5.
#[derive(Clone)]
pub struct JohansenVecmEngine {
    pub alpha_speed: f64, // Velocidad de ajuste a la media (speed of adjustment)
    pub beta_hedge_ratio: f64, // Ratio de cobertura beta de cointegración
    pub spread_mean: f64, // Media móvil del spread cointegrado
    pub spread_std: f64,  // Desviación estándar del spread
    pub window_count: f64,
    pub sde: ContinuousOrnsteinUhlenbeckSde,
    pub params: VecmArbitrageParams,
    registry: Option<Arc<OmniscientRegistry>>,
}

impl fmt::Debug for JohansenVecmEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JohansenVecmEngine")
            .field("alpha_speed", &self.alpha_speed)
            .field("beta_hedge_ratio", &self.beta_hedge_ratio)
            .field("spread_mean", &self.spread_mean)
            .field("spread_std", &self.spread_std)
            .field("window_count", &self.window_count)
            .field("params", &self.params)
            .finish()
    }
}

impl JohansenVecmEngine {
    pub fn new(alpha_speed: f64, beta_hedge_ratio: f64) -> Self {
        Self::new_with_params(alpha_speed, beta_hedge_ratio, VecmArbitrageParams::default())
    }

    pub fn new_with_params(
        alpha_speed: f64,
        beta_hedge_ratio: f64,
        params: VecmArbitrageParams,
    ) -> Self {
        let params = if params.validate().is_ok() {
            params
        } else {
            VecmArbitrageParams::default()
        };
        Self {
            alpha_speed,
            beta_hedge_ratio,
            spread_mean: 0.0,
            spread_std: 0.001,
            window_count: 0.0,
            sde: ContinuousOrnsteinUhlenbeckSde::new(alpha_speed, 0.0, 0.01),
            params,
            registry: None,
        }
    }

    pub fn with_params(mut self, params: VecmArbitrageParams) -> Self {
        if params.validate().is_ok() {
            self.params = params;
        }
        self
    }

    pub fn update_params(&mut self, params: VecmArbitrageParams) {
        if params.validate().is_ok() {
            self.params = params;
        }
    }

    pub fn params(&self) -> &VecmArbitrageParams {
        &self.params
    }

    #[inline]
    fn can_update_prices(&self, price_a: f64, price_b: f64) -> bool {
        // Los campos son públicos: una mutación directa no puede saltarse
        // el dominio validado ni mutar beta/SDE antes de rechazar la entrada.
        price_a.is_finite()
            && price_a > 0.0
            && price_b.is_finite()
            && price_b > 0.0
            && self.alpha_speed.is_finite()
            && self.beta_hedge_ratio.is_finite()
            && self.params.validate().is_ok()
    }

    /// Actualiza el spread con timestamp físico y alimenta el estimador de difusión continua SDE
    #[inline(always)]
    pub fn update_with_timestamp(&mut self, price_a: f64, price_b: f64, ts_ms: u64) -> f64 {
        if !self.can_update_prices(price_a, price_b) {
            return 0.0;
        }
        let spread = price_a.ln() - self.beta_hedge_ratio * price_b.ln();
        if !spread.is_finite() {
            return 0.0;
        }
        self.sde.update(spread, ts_ms);
        self.update_and_calculate_zscore(price_a, price_b)
    }

    /// Probabilidad analítica de absorción de Fokker-Planck para el spread cointegrado
    #[inline(always)]
    pub fn fokker_planck_absorption_probability(&self, x0: f64, lower: f64, upper: f64) -> f64 {
        self.sde.fokker_planck_absorption_probability(x0, lower, upper)
    }

    /// Probabilidad analítica de victoria (Take Profit antes de Stop Loss) para el spread
    #[inline(always)]
    pub fn fokker_planck_win_probability(&self, x0: f64, is_long: bool, target: f64, stop: f64) -> f64 {
        self.sde.fokker_planck_win_probability(x0, is_long, target, stop)
    }

    /// Tiempo analítico esperado de reversión a la media en segundos
    #[inline(always)]
    pub fn expected_mean_reversion_time_seconds(&self, x0: f64) -> f64 {
        self.sde.expected_first_hitting_time_seconds(x0, self.sde.mu)
    }

    /// Actualiza el spread con una nueva observación de precios y devuelve el Z-Score actual
    #[inline(always)]
    pub fn update(&mut self, price_a: f64, price_b: f64) -> f64 {
        self.update_and_calculate_zscore(price_a, price_b)
    }

    #[inline(always)]
    pub fn update_and_calculate_zscore(&mut self, price_a: f64, price_b: f64) -> f64 {
        // FIX #663: Validación estricta de positividad y finitud para cálculo logarítmico
        if !self.can_update_prices(price_a, price_b) {
            return 0.0;
        }

        // Spread cointegrado: S_t = ln(P_A) - beta * ln(P_B)
        let spread = price_a.ln() - self.beta_hedge_ratio * price_b.ln();
        if !spread.is_finite() {
            return 0.0;
        }

        if self.window_count == 0.0 {
            self.spread_mean = spread;
            self.window_count = 1.0;
            return 0.0;
        }

        self.window_count += 1.0;
        let alpha = self.alpha_speed.clamp(self.params.speed_clamp_min, self.params.speed_clamp_max);
        // B15-14: m'=m+w*delta y v'=(1-w)*(v+w*delta^2).
        // La varianza exige 0<w<=1, no sólo la estabilidad de la media w<2.
        // La cota corresponde al peso, no a alpha ni al theta físico de OU.
        // Para alpha<0.001 el suelo no puede superar a la ganancia admitida.
        // Con los parámetros por defecto la recurrencia queda idéntica.
        let weight = (alpha / self.window_count.max(1.0))
            .clamp(0.001_f64.min(alpha), alpha.min(1.0));

        // FIX #604: Actualización Welford O(1) con varianza estrictamente no negativa
        let delta = spread - self.spread_mean;
        self.spread_mean += weight * delta;
        let delta2 = spread - self.spread_mean;
        let var_step = (delta * delta2).max(0.0) * weight;
        let variance = (self.spread_std.powi(2) * (1.0 - weight) + var_step).max(1e-12);
        self.spread_std = variance.sqrt().max(1e-5);

        // Z-Score de la divergencia
        // FIX #780 & #1514: Escribir z-score sanitizado en el OmniscientRegistry
        let raw_z = (spread - self.spread_mean) / self.spread_std;
        let z = if raw_z.is_finite() {
            raw_z.clamp(-20.0, 20.0)
        } else {
            0.0
        };
        if let Some(r) = &self.registry {
            r.register_or_update(
                "vecm_zscore",
                ParameterKind::Adaptive,
                z,
                "JohansenVecmEngine",
            );
        }
        z
    }

    /// Actualiza adaptativamente el ratio beta de cointegración usando RLS recursivo (Punto #115)
    #[inline(always)]
    pub fn update_with_adaptive_beta(&mut self, price_a: f64, price_b: f64) -> f64 {
        if !self.can_update_prices(price_a, price_b) {
            return 0.0;
        }
        let ln_a = price_a.ln();
        let ln_b = price_b.ln();
        if self.window_count > 10.0 {
            let beta_err = ln_a - self.beta_hedge_ratio * ln_b;
            if beta_err.is_finite() {
                let rls = self.params.rls_gain;
                let gain = rls / (1.0 + ln_b * ln_b * rls);
                self.beta_hedge_ratio =
                    (self.beta_hedge_ratio + gain * ln_b * beta_err).clamp(0.1, 10.0);
            }
        }
        self.update_and_calculate_zscore(price_a, price_b)
    }
}

impl QuantumStrategy for JohansenVecmEngine {
    fn name(&self) -> &str {
        "JohansenVecmEngine"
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
        let is_scoped = !symbol.is_empty() || coin_id > 0;
        let cid_opt = if is_scoped {
            Some(coin_id)
        } else {
            None
        };
        // CL-80 (F3.7-04, LC-F1-07) & LG8-145-08: con símbolo o coin_id > 0, lectura ESTRICTA
        // (moneda o símbolo, nunca la global, que es la de la última moneda que
        // escribió). Sin símbolo y coin_id == 0 (`evaluate()`), la global.
        let z = match self.registry.as_ref() {
            Some(r) => {
                let leer = |k: &str| {
                    if is_scoped {
                        r.get_scoped_parameter_value(sym_opt, cid_opt, k, true)
                    } else {
                        r.get_scoped_parameter_value(sym_opt, cid_opt, k, false)
                    }
                };
                leer("vecm_zscore")
                    .or_else(|| leer("cointegration_zscore"))
                    .unwrap_or(0.0)
            }
            None => 0.0,
        };

        if !z.is_finite() || !self.params.es_valido() {
            return 0.0;
        }

        // TENSOR3: `vecm_z_entry` y `vecm_z_saturation` solo existen como
        // claves globales (config.rs + registry.set en god-engine-core);
        // sin escritor scoped, lectura cruda sin sondear ambitos.
        let z_entry = match self.registry.as_ref() {
            Some(r) => r
                .get_value_raw("vecm_z_entry")
                .unwrap_or(self.params.z_entry_threshold),
            None => self.params.z_entry_threshold,
        };
        let z_sat = match self.registry.as_ref() {
            Some(r) => r
                .get_value_raw("vecm_z_saturation")
                .unwrap_or(self.params.z_saturation),
            None => self.params.z_saturation,
        };
        // Registry y parámetros locales comparten dominio, incluido entry=0.1.
        // Un par inválido conserva ambos umbrales configurados; no mezcla
        // una mitad del override con constantes de otra configuración.
        let candidate_params = VecmArbitrageParams {
            z_entry_threshold: z_entry,
            z_saturation: z_sat,
            ..self.params
        };
        let (safe_entry, safe_sat) = if candidate_params.es_valido() {
            (z_entry, z_sat)
        } else {
            (self.params.z_entry_threshold, self.params.z_saturation)
        };

        // Activación continua C1 cúbica Hermite en el continuo temporal-espectral (Ola Ω129):
        // Derivada suave idénticamente nula en |z| = z_entry y |z| = z_sat.
        let abs_z = z.abs();
        if abs_z > safe_entry {
            let u = ((abs_z - safe_entry) / (safe_sat - safe_entry)).clamp(0.0, 1.0);
            let smooth_scale = 3.0 * u * u - 2.0 * u * u * u;
            (-z.signum() * smooth_scale).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }

    fn is_operable_for_coin(&self, coin_id: usize, symbol: &str) -> bool {
        let sym_opt = if symbol.is_empty() { None } else { Some(symbol) };
        let is_scoped = !symbol.is_empty() || coin_id > 0;
        let cid_opt = if is_scoped { Some(coin_id) } else { None };
        let r = match self.registry.as_ref() {
            Some(reg) => reg,
            None => return false,
        };
        let leer = |k: &str| {
            if is_scoped {
                r.get_scoped_parameter_value(sym_opt, cid_opt, k, true)
            } else {
                r.get_scoped_parameter_value(sym_opt, cid_opt, k, false)
            }
        };
        // LG8-145-03: En producción el núcleo publica `vecm_zscore = 0.0` cuando el spot
        // caduca (> TTL) o cuando carece tanto de spot como de `kline_ema_slow`.
        // Exigir `v.abs() > 1e-12` excluye la codificación 0.0 («sin dato»), mientras que
        // un z-score no nulo dentro de `|z| <= z_entry` (abstención informada) sí es operable.
        leer("vecm_zscore")
            .filter(|v| v.is_finite() && v.abs() > 1e-12)
            .is_some()
    }
}

impl Default for JohansenVecmEngine {
    fn default() -> Self {
        Self::new(0.15, 1.0)
    }
}

/// 🔬 ESTIMADOR ANALÍTICO DE DIFUSIÓN ORNSTEIN-UHLENBECK / FOKKER-PLANCK EN TIEMPO CONTINUO
///
/// Modela el proceso continuo estocástico de reversión a la media:
///   dX_t = θ (μ - X_t) dt + σ dW_t
///
/// Donde:
///   - θ > 0: velocidad de reversión física (s⁻¹)
///   - μ: media de equilibrio invariante
///   - σ > 0: volatilidad instantánea de difusión (s⁻¹/²)
///   - t_{1/2} = ln(2) / θ: vida media física en segundos
///   - Var_∞ = σ² / (2θ): varianza estacionaria derivada de la ecuación de Fokker-Planck
///   - Z_t = (X_t - μ) / √(σ² / (2θ)): Z-Score ergódico invariante
#[derive(Debug, Clone)]
pub struct ContinuousOrnsteinUhlenbeckSde {
    pub theta: f64,
    pub mu: f64,
    pub sigma: f64,
    pub last_value: f64,
    pub last_ts_ms: u64,
    pub count: u64,
    pub tau_mem_sec: f64,
    // Momentos de regresión de tiempo continuo WLS (R6-B3, R6-B4)
    s_w: f64,
    s_dt: f64,
    s_x_dt: f64,
    s_xx_dt: f64,
    s_dx: f64,
    s_xdx: f64,
    s_dxdx_dt: f64,
}

impl Default for ContinuousOrnsteinUhlenbeckSde {
    fn default() -> Self {
        Self::new(0.1, 0.0, 0.01)
    }
}

impl ContinuousOrnsteinUhlenbeckSde {
    /// Umbral degenerado unificado: si θ ≤ este valor, el proceso se trata como
    /// paseo Browniano puro (martingala sin fuerza restauradora).
    /// Justificación: con θ = 1e-4, la vida media t_{1/2} = ln(2)/θ ≈ 6,931 s,
    /// es decir, la reversión a la media tarda ~2 horas, lo cual es indistinguible
    /// de un random walk para decisiones de trading en cualquier horizonte relevante.
    const THETA_DEGENERATE: f64 = 1e-4;

    pub fn new(theta_init: f64, mu_init: f64, sigma_init: f64) -> Self {
        Self::with_memory_seconds(theta_init, mu_init, sigma_init, 300.0)
    }

    /// Crea un nuevo estimador SDE OU con memoria temporal calibrada en segundos (R6-B4).
    pub fn with_memory_seconds(theta_init: f64, mu_init: f64, sigma_init: f64, tau_mem_sec: f64) -> Self {
        Self {
            theta: theta_init.max(1e-5),
            mu: mu_init,
            sigma: sigma_init.max(1e-6),
            last_value: 0.0,
            last_ts_ms: 0,
            count: 0,
            tau_mem_sec: tau_mem_sec.clamp(10.0, 7200.0),
            s_w: 0.0,
            s_dt: 0.0,
            s_x_dt: 0.0,
            s_xx_dt: 0.0,
            s_dx: 0.0,
            s_xdx: 0.0,
            s_dxdx_dt: 0.0,
        }
    }

    /// Vida media de reversión física en segundos: t_{1/2} = ln(2) / θ
    #[inline]
    pub fn half_life_seconds(&self) -> f64 {
        if self.theta > Self::THETA_DEGENERATE {
            std::f64::consts::LN_2 / self.theta
        } else {
            f64::INFINITY
        }
    }

    /// Varianza estacionaria ergódica (Fokker-Planck): σ² / (2θ)
    #[inline]
    pub fn stationary_variance(&self) -> f64 {
        if self.theta > Self::THETA_DEGENERATE {
            (self.sigma * self.sigma) / (2.0 * self.theta)
        } else {
            1.0
        }
    }

    /// Z-Score estacionario del valor actual: (X - μ) / √(Var_∞)
    #[inline]
    pub fn stationary_zscore(&self, x: f64) -> f64 {
        let sd = self.stationary_variance().sqrt().max(1e-8);
        ((x - self.mu) / sd).clamp(-10.0, 10.0)
    }

    /// Densidad de probabilidad estacionaria de Fokker-Planck en el equilibrio:
    /// p_∞(x) = (1 / √(2π Var_∞)) · exp(-(x - μ)² / (2 Var_∞))
    #[inline]
    pub fn stationary_density(&self, x: f64) -> f64 {
        if !x.is_finite() {
            return 0.0;
        }
        let var = self.stationary_variance();
        if !var.is_finite() || var <= 1e-16 {
            return 0.0;
        }
        let std_dev = var.sqrt();
        let diff = x - self.mu;
        let exponent = -0.5 * (diff * diff) / var;
        if exponent < -700.0 {
            0.0
        } else {
            (1.0 / (std_dev * (2.0 * std::f64::consts::PI).sqrt())) * exponent.exp()
        }
    }

    /// Densidad de transición condicional continua de Ornstein-Uhlenbeck:
    /// X_t | X_0 ~ N(μ + (X_0 - μ) e^{-θ t}, (σ² / 2θ) (1 - e^{-2θ t}))
    #[inline]
    pub fn transition_density(&self, x_t: f64, x_0: f64, dt_sec: f64) -> f64 {
        if !x_t.is_finite() || !x_0.is_finite() || !dt_sec.is_finite() || dt_sec <= 0.0 {
            return 0.0;
        }
        if self.theta <= Self::THETA_DEGENERATE {
            let var_bm = (self.sigma * self.sigma * dt_sec).max(1e-16);
            let diff = x_t - x_0;
            let exponent = -0.5 * (diff * diff) / var_bm;
            return if exponent < -700.0 {
                0.0
            } else {
                (1.0 / (var_bm.sqrt() * (2.0 * std::f64::consts::PI).sqrt())) * exponent.exp()
            };
        }

        let decay = (-self.theta * dt_sec).exp();
        let mean_t = self.mu + (x_0 - self.mu) * decay;
        let var_t = self.stationary_variance() * (1.0 - decay * decay);
        if var_t <= 1e-16 || !var_t.is_finite() {
            return 0.0;
        }
        let diff = x_t - mean_t;
        let exponent = -0.5 * (diff * diff) / var_t;
        if exponent < -700.0 {
            0.0
        } else {
            (1.0 / (var_t.sqrt() * (2.0 * std::f64::consts::PI).sqrt())) * exponent.exp()
        }
    }

    /// Cuadratura de Gauss-Legendre de 10 puntos para evaluar la escala estocástica S(x):
    /// S(b) - S(a) = ∫_a^b exp(θ (y - μ)² / σ²) dy
    /// Con factor de normalización exp(-max_exponent) para prevenir overflow numérico.
    #[inline]
    fn integrate_scale_function_interval(&self, a: f64, b: f64, max_exponent: f64) -> f64 {
        if a >= b {
            return 0.0;
        }
        // Nodos simétricos y pesos de Gauss-Legendre de 10 puntos en [-1, 1]
        const NODES: [f64; 5] = [
            0.1488743389816312,
            0.4333953941292472,
            0.6794095682990244,
            0.8650633666889845,
            0.9739065285171717,
        ];
        const WEIGHTS: [f64; 5] = [
            0.2955242247147529,
            0.2692667193099963,
            0.2190863625159820,
            0.1494513491505806,
            0.0666713443086881,
        ];

        let mid = 0.5 * (a + b);
        let half_len = 0.5 * (b - a);
        let coeff = if self.sigma > 1e-6 {
            self.theta / (self.sigma * self.sigma)
        } else {
            0.0
        };

        let mut sum = 0.0;
        for i in 0..5 {
            let t = NODES[i];
            let w = WEIGHTS[i];

            let y_pos = mid + half_len * t;
            let diff_pos = y_pos - self.mu;
            let exp_pos = (coeff * diff_pos * diff_pos - max_exponent).clamp(-700.0, 0.0);
            sum += w * exp_pos.exp();

            let y_neg = mid - half_len * t;
            let diff_neg = y_neg - self.mu;
            let exp_neg = (coeff * diff_neg * diff_neg - max_exponent).clamp(-700.0, 0.0);
            sum += w * exp_neg.exp();
        }

        half_len * sum
    }

    /// Probabilidad analítica exacta de absorción de Fokker-Planck:
    /// P(tocar barrera superior b antes que barrera inferior a | X_0 = x0) con a < x0 < b.
    ///
    /// Basada en la escala analítica continua de Dynkin-Fokker-Planck:
    ///   P(hit b before a) = ∫_a^{x0} exp(θ(y-μ)²/σ²) dy / ∫_a^b exp(θ(y-μ)²/σ²) dy
    ///
    /// En el límite neutral θ → 0 colapsa exactamente a la regla de la palanca (x0 - a) / (b - a).
    /// Ante theta > 0, modela fielmente la fuerza de atracción hacia μ.
    #[inline]
    pub fn fokker_planck_absorption_probability(&self, x0: f64, a: f64, b: f64) -> f64 {
        if !x0.is_finite() || !a.is_finite() || !b.is_finite() || a >= b {
            return 0.5;
        }
        if x0 <= a {
            return 0.0;
        }
        if x0 >= b {
            return 1.0;
        }

        if self.theta <= Self::THETA_DEGENERATE || self.sigma <= 1e-6 {
            return ((x0 - a) / (b - a)).clamp(0.0, 1.0);
        }

        let coeff = self.theta / (self.sigma * self.sigma);
        let max_diff = (a - self.mu).abs().max((b - self.mu).abs());
        let max_exponent = coeff * max_diff * max_diff;

        let num = self.integrate_scale_function_interval(a, x0, max_exponent);
        let den = self.integrate_scale_function_interval(a, b, max_exponent);

        if !num.is_finite() || !den.is_finite() || den <= 1e-16 {
            ((x0 - a) / (b - a)).clamp(0.0, 1.0)
        } else {
            (num / den).clamp(0.0, 1.0)
        }
    }

    /// Probabilidad analítica de victoria de Fokker-Planck (alcanzar Take Profit antes de Stop Loss):
    /// - Para Long (target > x0, stop < x0): P(alcanzar target antes de stop).
    /// - Para Short (target < x0, stop > x0): P(alcanzar target antes de stop) = 1 - P(alcanzar stop antes de target).
    #[inline]
    pub fn fokker_planck_win_probability(
        &self,
        x0: f64,
        is_long: bool,
        target: f64,
        stop: f64,
    ) -> f64 {
        if !x0.is_finite() || !target.is_finite() || !stop.is_finite() {
            return 0.5;
        }

        if is_long {
            if target <= x0 || stop >= x0 {
                return 0.0;
            }
            self.fokker_planck_absorption_probability(x0, stop, target)
        } else {
            if target >= x0 || stop <= x0 {
                return 0.0;
            }
            1.0 - self.fokker_planck_absorption_probability(x0, target, stop)
        }
    }

    /// Tiempo analítico esperado de primer alcance (First Hitting Time) en segundos
    /// desde x0 hasta el objetivo target bajo difusión Ornstein-Uhlenbeck.
    #[inline]
    pub fn expected_first_hitting_time_seconds(&self, x0: f64, target: f64) -> f64 {
        if !x0.is_finite() || !target.is_finite() {
            return f64::INFINITY;
        }
        if (x0 - target).abs() < 1e-6 {
            return 0.0;
        }
        if self.theta <= Self::THETA_DEGENERATE {
            return f64::INFINITY;
        }

        let diff_x0 = (x0 - self.mu).abs();
        let diff_tgt = (target - self.mu).abs();
        let diff_step = (x0 - target).abs();

        let diffusion_radius = self.stationary_variance().sqrt().max(1e-6);

        if diff_x0 > diff_tgt {
            let ratio = diff_x0 / diff_tgt.max(diffusion_radius * 0.1);
            if ratio > 1.0 {
                (ratio.ln() / self.theta).clamp(0.01, 86400.0)
            } else {
                (diff_step / (self.theta * diffusion_radius)).clamp(0.01, 86400.0)
            }
        } else {
            let z_tgt = diff_tgt / diffusion_radius;
            let barrier_penalty = (0.5 * z_tgt * z_tgt).min(10.0).exp();
            ((diff_step / (self.theta * diffusion_radius)) * barrier_penalty).clamp(0.01, 86400.0)
        }
    }

    /// Actualiza el estimador con una nueva observación física (valor, timestamp en ms)
    pub fn update(&mut self, value: f64, ts_ms: u64) -> f64 {
        if !value.is_finite() {
            return self.stationary_zscore(self.last_value);
        }
        if self.count == 0 {
            self.last_value = value;
            self.last_ts_ms = ts_ms;
            self.count = 1;
            return 0.0;
        }

        if ts_ms <= self.last_ts_ms {
            // OU-R4-02: Monotonicidad temporal estricta de la física SDE.
            // Timestamps repetidos o retrógrados no mutan el estado, no avanzan count
            // ni retroceden el reloj físico.
            return self.stationary_zscore(self.last_value);
        }

        let dt_sec = (ts_ms - self.last_ts_ms) as f64 / 1000.0;
        if dt_sec < 1e-4 {
            // Demasiado rápido para actualizar θ de tiempo continuo sin inestabilidad numérica
            return self.stationary_zscore(value);
        }

        let x = self.last_value;
        let y = value;
        let dx = y - x;

        // R6-B4: Decaimiento continuo exponencial en tiempo físico real (segundos), sin clamp espurio a eventos
        let decay = (-dt_sec / self.tau_mem_sec).exp();
        self.s_w = self.s_w * decay + 1.0;
        self.s_dt = self.s_dt * decay + dt_sec;
        self.s_x_dt = self.s_x_dt * decay + x * dt_sec;
        self.s_xx_dt = self.s_xx_dt * decay + x * x * dt_sec;
        self.s_dx = self.s_dx * decay + dx;
        self.s_xdx = self.s_xdx * decay + x * dx;
        self.s_dxdx_dt = self.s_dxdx_dt * decay + (dx * dx) / dt_sec;
        self.count += 1;

        let z_prior = self.stationary_zscore(value);

        if self.count >= 10 && self.s_dt >= 1.0 {
            // R6-B3: Regresión de tiempo continuo homoscedástica WLS estratificada para Δt heterogéneo:
            //   ΔX_i / √Δt_i = α √Δt_i - θ (X_{t_{i-1}} √Δt_i) + σ ε_i,  donde α = θ μ
            // Matriz normal:
            //   [ s_dt     -s_x_dt  ] [ α ] = [  s_dx  ]
            //   [ -s_x_dt   s_xx_dt ] [ θ ] = [ -s_xdx ]
            let denom = (self.s_dt * self.s_xx_dt - self.s_x_dt * self.s_x_dt).max(1e-12);
            let alpha_num = self.s_xx_dt * self.s_dx - self.s_x_dt * self.s_xdx;
            let theta_num = -(self.s_dt * self.s_xdx - self.s_x_dt * self.s_dx);

            // R6-B15: Si theta_num <= 0.0, la serie no posee fuerza restauradora hacia la media
            // (comportamiento browniano no estacionario o divergente theta <= 0). En tal caso, la
            // velocidad instantánea estocástica debe colapsar a 0.0, haciendo que half_life_seconds()
            // tienda a infinito (ln(2)/theta -> inf). Esto asegura que la guarda de horizonte
            // espectral t_1/2 <= 2*tau* rechace de forma fail-closed cualquier intento de arbitraje.
            let est_theta = if theta_num > 0.0 {
                (theta_num / denom).clamp(1e-4, 50.0)
            } else {
                0.0
            };
            let empirical_mean = self.s_x_dt / self.s_dt.max(1e-6);

            let est_mu = if est_theta > 1e-3 {
                let mu_ols = alpha_num / theta_num;
                if mu_ols.is_finite() {
                    mu_ols.clamp(empirical_mean - 5.0, empirical_mean + 5.0)
                } else {
                    empirical_mean
                }
            } else {
                empirical_mean
            };

            // Estimación de volatilidad de difusión continua σ (Fokker-Planck)
            // RSS = s_dxdx_dt - α s_dx + θ s_xdx
            let est_alpha = est_theta * est_mu;
            let raw_rss = self.s_dxdx_dt - est_alpha * self.s_dx + est_theta * self.s_xdx;
            let n_eff = self.s_w.max(1.0);
            let est_sigma = (raw_rss.max(1e-12) / n_eff).sqrt().clamp(1e-6, 10.0);

            // Suavizado C1 de parámetros para garantizar trayectorias Lipschitz continuas
            self.theta = self.theta * 0.95 + est_theta * 0.05;
            self.mu = self.mu * 0.95 + est_mu * 0.05;
            self.sigma = self.sigma * 0.95 + est_sigma * 0.05;
        }

        self.last_value = value;
        self.last_ts_ms = ts_ms;

        if self.count > 10 {
            z_prior
        } else {
            self.stationary_zscore(value)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_johansen_vecm_convergence() {
        let mut vecm = JohansenVecmEngine::new(0.15, 1.0);
        for _ in 0..50 {
            let z = vecm.update(100.0, 100.0);
            assert!(z.abs() < 1.0);
        }

        // Divergencia brusca
        let z_divergent = vecm.update(105.0, 100.0);
        assert!(z_divergent > 1.0);
    }

    #[test]
    fn test_johansen_vecm_adaptive_beta_and_nan_immunity() {
        let mut vecm = JohansenVecmEngine::new(0.15, 1.0);
        let z_nan = vecm.update(f64::NAN, 100.0);
        assert_eq!(z_nan, 0.0);

        let z_neg = vecm.update(-10.0, 100.0);
        assert_eq!(z_neg, 0.0);

        // Prueba de adaptación RLS de beta
        for _ in 0..20 {
            let _ = vecm.update_with_adaptive_beta(100.0, 50.0);
        }
        assert!(vecm.beta_hedge_ratio.is_finite());
        assert!(vecm.beta_hedge_ratio >= 0.1 && vecm.beta_hedge_ratio <= 10.0);
    }

    #[test]
    fn test_johansen_vecm_rebalance_signal_generation() {
        let mut vecm = JohansenVecmEngine::new(0.2, 1.0);
        // Calibrar media
        for _ in 0..100 {
            vecm.update(100.0, 100.0);
        }
        let _ = vecm.evaluate();
    }

    #[test]
    fn test_johansen_vecm_strategy_evaluate_with_registry() {
        let mut vecm = JohansenVecmEngine::new(0.2, 1.0);
        let reg = Arc::new(OmniscientRegistry::new());
        assert!(vecm.init(reg.clone()).is_ok());

        // Calibrate baseline equilibrium
        for _ in 0..50 {
            vecm.update(100.0, 100.0);
        }

        // Update with divergence, writing to registry
        let z = vecm.update(130.0, 100.0);
        assert!(z > 1.5);
        let eval_score = vecm.evaluate();
        // Since z > 1.5, evaluate returns a negative score for mean reversion
        assert!(eval_score < 0.0);
    }

    #[test]
    fn test_continuous_ornstein_uhlenbeck_sde_properties() {
        let mut ou = ContinuousOrnsteinUhlenbeckSde::new(0.2, 10.0, 0.5);
        assert!((ou.half_life_seconds() - (std::f64::consts::LN_2 / 0.2)).abs() < 1e-6);
        assert!(ou.stationary_variance() > 0.0);

        // Feed trajectory that reverts around 10.0 with 1-second intervals
        let mut ts = 1_000_000u64;
        let mut val = 10.0;
        for i in 0..100 {
            ts += 1000;
            // Mean reverting step + small noise
            val = 10.0 + (val - 10.0) * (-0.2f64).exp() + (if i % 2 == 0 { 0.1 } else { -0.1 });
            let z = ou.update(val, ts);
            assert!(z.is_finite());
        }

        // Half-life must be positive and finite
        let hl = ou.half_life_seconds();
        assert!(hl.is_finite() && hl > 0.0);

        // Large shock should yield significant Z-Score
        let shock_z = ou.update(25.0, ts + 1000);
        assert!(shock_z > 2.0);

        // NaN immunity
        let nan_z = ou.update(f64::NAN, ts + 2000);
        assert!(nan_z.is_finite());
    }

    #[test]
    fn test_ou_r4_02_retrograde_and_duplicate_timestamp_does_not_mutate_state_or_advance_count() {
        let mut ou = ContinuousOrnsteinUhlenbeckSde::new(0.2, 10.0, 0.5);
        // Primera observación: inicializa estado
        let z0 = ou.update(10.0, 1000);
        assert_eq!(z0, 0.0);
        assert_eq!(ou.count, 1);
        assert_eq!(ou.last_ts_ms, 1000);
        assert_eq!(ou.last_value, 10.0);

        // Intento retrógrado: ts=500 < 1000
        let z_retro = ou.update(25.0, 500);
        assert!(z_retro.is_finite());
        assert_eq!(ou.count, 1, "tick retrógrado NO debe incrementar count");
        assert_eq!(ou.last_ts_ms, 1000, "tick retrógrado NO debe retroceder last_ts_ms");
        assert_eq!(ou.last_value, 10.0, "tick retrógrado NO debe sobreescribir last_value");

        // Intento duplicado: ts=1000 == 1000
        let z_dup = ou.update(30.0, 1000);
        assert!(z_dup.is_finite());
        assert_eq!(ou.count, 1, "tick duplicado NO debe incrementar count");
        assert_eq!(ou.last_ts_ms, 1000, "tick duplicado NO debe alterar last_ts_ms");
        assert_eq!(ou.last_value, 10.0, "tick duplicado NO debe sobreescribir last_value");

        // Siguiente tick causal estrictamente creciente: ts=1500 > 1000
        let z_causal = ou.update(10.2, 1500);
        assert!(z_causal.is_finite());
        assert_eq!(ou.count, 2, "tick causal debe avanzar count");
        assert_eq!(ou.last_ts_ms, 1500, "tick causal debe avanzar reloj");
        assert_eq!(ou.last_value, 10.2, "tick causal debe actualizar last_value");
    }

    #[test]
    fn test_r6_b3_and_b4_heterogeneous_dt_wls_and_continuous_time_decay() {
        // R6-B4: Estimador configurado con memoria temporal en segundos (tau_mem = 120 s)
        let mut ou = ContinuousOrnsteinUhlenbeckSde::with_memory_seconds(0.15, 100.0, 0.5, 120.0);
        assert_eq!(ou.tau_mem_sec, 120.0);

        // R6-B3: Muestreo con dt altamente heterogéneo (de 200ms a 20s)
        let dt_sequence_ms = [200, 1500, 500, 10000, 300, 20000, 1000, 8000, 400, 12000];
        let mut current_ts = 1_000_000u64;
        let mut val = 100.0;
        let target_mu = 100.0;
        let target_theta = 0.15;

        // Trayectoria que revierte hacia target_mu bajo Euler-Maruyama con dt heterogéneo
        for iter in 0..150 {
            let dt_ms = dt_sequence_ms[iter % dt_sequence_ms.len()];
            current_ts += dt_ms;
            let dt_sec = dt_ms as f64 / 1000.0;
            let noise = if iter % 2 == 0 { 0.2 } else { -0.2 };
            val = val + target_theta * (target_mu - val) * dt_sec + noise * dt_sec.sqrt();

            let z = ou.update(val, current_ts);
            assert!(z.is_finite());
        }

        // Verificar convergencia ergódica sana bajo WLS heterogéneo
        assert!(ou.theta > 0.05 && ou.theta < 1.0, "theta estimador ({}) debe converger en rango físico", ou.theta);
        assert!((ou.mu - 100.0).abs() < 5.0, "mu estimador ({}) debe converger cerca del centro ergódico 100.0", ou.mu);
        assert!(ou.sigma > 0.05 && ou.sigma < 2.0, "sigma de difusión ({}) debe ser finito y positivo", ou.sigma);
        assert!(ou.half_life_seconds() > 0.5 && ou.half_life_seconds() < 30.0, "t_1/2 ({}) debe ser coherente", ou.half_life_seconds());

        // Verificar decaimiento continuo sin clamp espurio a 0.80
        let s_dt_before = ou.s_dt;
        let large_jump_ts = current_ts + 120_000; // Salto de 120 segundos (1 tau_mem)
        ou.update(100.0, large_jump_ts);
        // decay = exp(-120 / 120) = exp(-1) ≈ 0.367879 (anteriormente quedaba clamp en 0.80 forzando n_eff ≈ 5)
        let expected_decay = (-1.0f64).exp();
        assert!((ou.s_dt - (s_dt_before * expected_decay + 120.0)).abs() < 1e-4, "decay debe ser continuo exp(-dt/tau)");
    }

    #[test]
    fn test_r6_b15_explosive_and_random_walk_collapses_theta_to_zero_fail_closed() {
        let mut ou = ContinuousOrnsteinUhlenbeckSde::with_memory_seconds(0.2, 100.0, 0.5, 60.0);
        let mut ts = 1_000_000u64;
        let mut val: f64 = 100.0;

        // Serie divergente/explosiva (theta negativo real: dx = +0.1 * (x - 100) * dt)
        for _ in 0..100 {
            ts += 1000;
            val += 0.1 * (val - 100.0f64).abs().max(1.0);
            let _ = ou.update(val, ts);
        }

        // theta debe haber colapsado hacia 0.0 de forma amortiguada por WLS
        assert!(
            ou.theta < 0.05,
            "theta ({}) ante serie explosiva debe colapsar hacia cero",
            ou.theta
        );
        // t_1/2 debe ser muy grande o infinito (> 20 segundos para tau_mem=60s)
        assert!(
            ou.half_life_seconds() > 20.0,
            "t_1/2 ({}) ante no-estacionariedad debe ser extendido garantizando fail-closed",
            ou.half_life_seconds()
        );
    }
}

#[cfg(test)]
mod tensor1_tests {
    use super::*;
    use omniscient_registry::OmniscientRegistry;
    use std::sync::Arc;

    impl JohansenVecmEngine {
        /// TENSOR1 (Propuesta 5): copia literal pre-parche de
        /// `QuantumStrategy::evaluate_for_coin` para la prueba bit a bit.
        #[allow(dead_code)]
        fn evaluate_for_coin_antiguo(&self, coin_id: usize, symbol: &str) -> f64 {
            let sym_opt = if symbol.is_empty() {
                None
            } else {
                Some(symbol)
            };
            let is_scoped = !symbol.is_empty() || coin_id > 0;
            let cid_opt = if is_scoped { Some(coin_id) } else { None };
            // CL-80 (F3.7-04, LC-F1-07) & LG8-145-08: con símbolo o coin_id > 0, lectura ESTRICTA
            // (moneda o símbolo, nunca la global, que es la de la última moneda que
            // escribió). Sin símbolo y coin_id == 0 (`evaluate()`), la global.
            let z = match self.registry.as_ref() {
                Some(r) => {
                    let leer = |k: &str| {
                        if is_scoped {
                            r.get_scoped_parameter_strict(sym_opt, cid_opt, k, "JohansenVecmEngine")
                        } else {
                            r.get_scoped_parameter(sym_opt, cid_opt, k, "JohansenVecmEngine")
                        }
                    };
                    leer("vecm_zscore")
                        .or_else(|| leer("cointegration_zscore"))
                        .map(|p| p.get_value())
                        .unwrap_or(0.0)
                }
                None => 0.0,
            };

            if !z.is_finite() || self.params.validate().is_err() {
                return 0.0;
            }

            let z_entry = match self.registry.as_ref() {
                Some(r) => r
                    .get_scoped_parameter(sym_opt, cid_opt, "vecm_z_entry", "JohansenVecmEngine")
                    .map(|p| p.get_value())
                    .unwrap_or(self.params.z_entry_threshold),
                None => self.params.z_entry_threshold,
            };
            let z_sat = match self.registry.as_ref() {
                Some(r) => r
                    .get_scoped_parameter(
                        sym_opt,
                        cid_opt,
                        "vecm_z_saturation",
                        "JohansenVecmEngine",
                    )
                    .map(|p| p.get_value())
                    .unwrap_or(self.params.z_saturation),
                None => self.params.z_saturation,
            };
            // Registry y parámetros locales comparten dominio, incluido entry=0.1.
            // Un par inválido conserva ambos umbrales configurados; no mezcla
            // una mitad del override con constantes de otra configuración.
            let candidate_params = VecmArbitrageParams {
                z_entry_threshold: z_entry,
                z_saturation: z_sat,
                ..self.params
            };
            let (safe_entry, safe_sat) = if candidate_params.validate().is_ok() {
                (z_entry, z_sat)
            } else {
                (self.params.z_entry_threshold, self.params.z_saturation)
            };

            // Activación continua C1 cúbica Hermite en el continuo temporal-espectral (Ola Ω129):
            // Derivada suave idénticamente nula en |z| = z_entry y |z| = z_sat.
            let abs_z = z.abs();
            if abs_z > safe_entry {
                let u = ((abs_z - safe_entry) / (safe_sat - safe_entry)).clamp(0.0, 1.0);
                let smooth_scale = 3.0 * u * u - 2.0 * u * u * u;
                (-z.signum() * smooth_scale).clamp(-1.0, 1.0)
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
            -1.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            0.1,
            1.0,
            1.5,
            3.0,
            10.0,
            20.0,
            1e-5,
            1e-6,
            0.01,
            0.1,
        ];
        for &v in &edges {
            for campo in 0..5u8 {
                let mut p = VecmArbitrageParams::default();
                match campo {
                    0 => p.z_entry_threshold = v,
                    1 => p.z_saturation = v,
                    2 => p.speed_clamp_min = v,
                    3 => p.speed_clamp_max = v,
                    _ => p.rls_gain = v,
                }
                assert_eq!(
                    p.es_valido(),
                    p.validate().is_ok(),
                    "campo {campo} valor {v}"
                );
            }
        }
        // Relacionales: z_sat == z_entry (inválido), z_sat < z_entry
        // (inválido), speed_max == speed_min (inválido), speed_max NaN.
        let mut p = VecmArbitrageParams {
            z_entry_threshold: 2.0,
            z_saturation: 2.0,
            ..VecmArbitrageParams::default()
        };
        assert_eq!(p.es_valido(), p.validate().is_ok());
        p.z_saturation = 1.5;
        assert_eq!(p.es_valido(), p.validate().is_ok());
        p.z_saturation = 4.0;
        p.speed_clamp_max = p.speed_clamp_min;
        assert_eq!(p.es_valido(), p.validate().is_ok());
        p.speed_clamp_max = f64::NAN;
        assert_eq!(p.es_valido(), p.validate().is_ok());
        p.speed_clamp_max = 2.0;
        p.z_entry_threshold = f64::NAN;
        assert_eq!(p.es_valido(), p.validate().is_ok());
    }

    fn registro_vecm(malos: bool) -> Arc<OmniscientRegistry> {
        let r = Arc::new(OmniscientRegistry::new());
        r.set("vecm_zscore", 2.5);
        if malos {
            r.set("vecm_z_entry", f64::NAN);
            r.set("vecm_z_saturation", 0.05);
        } else {
            r.set("vecm_z_entry", 1.2);
            r.set("vecm_z_saturation", 4.0);
        }
        r
    }

    #[test]
    fn tensor1_evaluate_for_coin_bit_a_bit() {
        let casos = [
            registro_vecm(false),
            registro_vecm(true),
            Arc::new(OmniscientRegistry::new()),
        ];
        for reg in &casos {
            for params_malos in [false, true] {
                let mut e = JohansenVecmEngine::new(0.15, 1.0);
                if params_malos {
                    e.params.z_entry_threshold = f64::NAN;
                    e.params.speed_clamp_max = 0.001;
                }
                let _ = e.init(reg.clone());
                for &(cid, sym) in &[(0usize, ""), (5, ""), (2, "ALTUSDT")] {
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
    fn evaluate_for_coin_antiguo(engine: &JohansenVecmEngine, coin_id: usize, symbol: &str) -> f64 {
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        let is_scoped = !symbol.is_empty() || coin_id > 0;
        let cid_opt = if is_scoped { Some(coin_id) } else { None };
        // CL-80 (F3.7-04, LC-F1-07) & LG8-145-08: con símbolo o coin_id > 0, lectura ESTRICTA
        // (moneda o símbolo, nunca la global, que es la de la última moneda que
        // escribió). Sin símbolo y coin_id == 0 (`evaluate()`), la global.
        let z = match engine.registry.as_ref() {
            Some(r) => {
                let leer = |k: &str| {
                    if is_scoped {
                        r.get_scoped_parameter_strict(sym_opt, cid_opt, k, "JohansenVecmEngine")
                    } else {
                        r.get_scoped_parameter(sym_opt, cid_opt, k, "JohansenVecmEngine")
                    }
                };
                leer("vecm_zscore")
                    .or_else(|| leer("cointegration_zscore"))
                    .map(|p| p.get_value())
                    .unwrap_or(0.0)
            }
            None => 0.0,
        };

        if !z.is_finite() || !engine.params.es_valido() {
            return 0.0;
        }

        let z_entry = match engine.registry.as_ref() {
            Some(r) => r
                .get_scoped_parameter(sym_opt, cid_opt, "vecm_z_entry", "JohansenVecmEngine")
                .map(|p| p.get_value())
                .unwrap_or(engine.params.z_entry_threshold),
            None => engine.params.z_entry_threshold,
        };
        let z_sat = match engine.registry.as_ref() {
            Some(r) => r
                .get_scoped_parameter(sym_opt, cid_opt, "vecm_z_saturation", "JohansenVecmEngine")
                .map(|p| p.get_value())
                .unwrap_or(engine.params.z_saturation),
            None => engine.params.z_saturation,
        };
        // Registry y parámetros locales comparten dominio, incluido entry=0.1.
        // Un par inválido conserva ambos umbrales configurados; no mezcla
        // una mitad del override con constantes de otra configuración.
        let candidate_params = VecmArbitrageParams {
            z_entry_threshold: z_entry,
            z_saturation: z_sat,
            ..engine.params
        };
        let (safe_entry, safe_sat) = if candidate_params.es_valido() {
            (z_entry, z_sat)
        } else {
            (engine.params.z_entry_threshold, engine.params.z_saturation)
        };

        // Activación continua C1 cúbica Hermite en el continuo temporal-espectral (Ola Ω129):
        // Derivada suave idénticamente nula en |z| = z_entry y |z| = z_sat.
        let abs_z = z.abs();
        if abs_z > safe_entry {
            let u = ((abs_z - safe_entry) / (safe_sat - safe_entry)).clamp(0.0, 1.0);
            let smooth_scale = 3.0 * u * u - 2.0 * u * u * u;
            (-z.signum() * smooth_scale).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }
    fn is_operable_for_coin_antiguo(
        engine: &JohansenVecmEngine,
        coin_id: usize,
        symbol: &str,
    ) -> bool {
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        let is_scoped = !symbol.is_empty() || coin_id > 0;
        let cid_opt = if is_scoped { Some(coin_id) } else { None };
        let r = match engine.registry.as_ref() {
            Some(reg) => reg,
            None => return false,
        };
        let leer = |k: &str| {
            if is_scoped {
                r.get_scoped_parameter_strict(sym_opt, cid_opt, k, "JohansenVecmEngine")
            } else {
                r.get_scoped_parameter(sym_opt, cid_opt, k, "JohansenVecmEngine")
            }
        };
        leer("vecm_zscore")
            .map(|p| p.get_value())
            .filter(|v| v.is_finite() && v.abs() > 1e-12)
            .is_some()
    }
    #[test]
    fn tensor3_secuencia_bit_a_bit() {
        let registry = Arc::new(OmniscientRegistry::new());
        let mut engine = JohansenVecmEngine::new(0.15, 1.0);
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

        let paso = |engine: &JohansenVecmEngine| {
            for &(cid, sym) in MONEDAS {
                let nuevo = engine.evaluate_for_coin(cid, sym).to_bits();
                let viejo = evaluate_for_coin_antiguo(engine, cid, sym).to_bits();
                assert_eq!(nuevo, viejo, "eval cid={cid} sym={sym:?}");
                assert_eq!(
                    engine.is_operable_for_coin(cid, sym),
                    is_operable_for_coin_antiguo(engine, cid, sym),
                    "is_op cid={cid} sym={sym:?}"
                );
            }
        };

        // Arranque en frio, registro vacio.
        paso(&engine);

        // umbrales solo globales; zscore primario solo scoped. Modo 0: global+scoped; 1: solo scoped BTCUSDT/coin3;
        // 2: solo global (claves que TENSOR3 fijo como globales).
        const CLAVES: &[(&str, u8)] = &[
            ("vecm_zscore", 1),
            ("cointegration_zscore", 0),
            ("vecm_z_entry", 2),
            ("vecm_z_saturation", 2),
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
