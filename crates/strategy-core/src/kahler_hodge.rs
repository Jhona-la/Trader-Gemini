//! 🌌 TEORÍA DE VARIEDADES KÄHLERIANAS Y CONJETURA DE HODGE (OLA Ω139)
//!
//! ## Fundamentación Matemática y Física Teórica
//!
//! En un universo financiero multivariante continuo con $N$ activos ($N \le 32$), el espacio
//! de fases de cada activo $j$ se representa de forma natural como una coordenada compleja:
//!   $$z_j(t) = x_j(t) + i \cdot y_j(t)$$
//! donde:
//! - $x_j(t) = \ln(P_j(t)) - \overline{\ln(P_j)}$: Coordenada de potencial conservativo (log-precio centrado).
//! - $y_j(t) = \tanh(\text{OFI}_j(t) / \sigma_j)$: Coordenada de momento conjugado (desequilibrio de flujo L2/L3).
//!
//! ### 1. Potencial y Métrica de Kähler
//! El espacio complejo $\mathbb{C}^N$ está dotado de un potencial de Kähler estrictamente plurisubarmónico:
//!   $$\mathcal{K}(z, \bar{z}) = \frac{1}{2} \sum_{j=1}^N |z_j|^2 + \frac{1}{2} \sum_{j < k} c_{jk} (z_j \bar{z}_k + \bar{z}_j z_k)$$
//! donde $c_{jk} \in (-1, 1)$ es el tensor de co-movimiento o correlación en tiempo real.
//!
//! La métrica de Kähler hermitiana asociada es:
//!   $$g_{j\bar{k}} = \frac{\partial^2 \mathcal{K}}{\partial z_j \partial \bar{z}_k} = \delta_{jk} + c_{jk} (1 - \delta_{jk})$$
//!
//! Y la 2-forma fundamental de Kähler cerrada ($d\omega = 0$):
//!   $$\omega = \frac{i}{2} \sum_{j,k} g_{j\bar{k}} dz_j \wedge d\bar{z}_k$$
//!
//! ### 2. Conjetura de Hodge y Descomposición de Formas Armónicas (1, 1)
//! Por el Teorema de Descomposición de Hodge sobre variedades de Kähler:
//!   $$H^2(M, \mathbb{C}) \cong H^{2,0} \oplus H^{1,1} \oplus H^{0,2}$$
//! Las 2-formas de tipo $(1, 1)$ representan ciclos algebraicos cerrados de cointegración:
//!   $$\Omega_{jk}^{(1,1)} = \frac{i}{2} (dz_j \wedge d\bar{z}_k - dz_k \wedge d\bar{z}_j)$$
//!
//! La energía de Hodge $(1, 1)$, $E_{1,1}$, cuantifica la coherencia algebraica global de paridad.
//! Una alta energía $E_{1,1}$ garantiza que las relaciones de arbitraje multiactivo son estables,
//! mientras que una disipación de $E_{1,1}$ advierte de rupturas estructurales y contagio.
//!
//! ### 3. Curvatura de Ricci y Geometría Calabi-Yau
//! La curvatura escalar de Ricci $R_{\text{Kahler}} = \text{Tr}(g^{-1} R_{j\bar{k}})$ caracteriza el régimen:
//! - $R \approx 0$: **Régimen Calabi-Yau** (Ricci-flat, equilibrio armónico perfecto).
//! - $R < 0$: **Régimen Hiperbólico** (expansión divergente de volatilidad y spreads).
//! - $R > 0$: **Régimen Elíptico / Esférico** (compresión y reversión a la media).
//!
//! ### 4. Corrientes Holomorfas Restauradoras $\mathcal{J}_{\text{Kahler}, j}$
//!   $$\mathcal{J}_{\text{Kahler}, j} = \tanh\left(-\alpha \cdot \text{Re}\left(\frac{\partial \mathcal{K}}{\partial \bar{z}_j}\right) - \beta \cdot \text{Im}\left(\frac{\partial \mathcal{K}}{\partial \bar{z}_j}\right)\right)$$

use crate::QuantumStrategy;
use omniscient_registry::OmniscientRegistry;
use std::f64;
use std::sync::Arc;

pub const MAX_KAHLER_ASSETS: usize = 32;
const KAHLER_HODGE_OPERABLE: bool = false;

/// 🌌 OLA Ω139: Parámetros configurables y desacoplados para la variedad Kähleriana
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KahlerHodgeParams {
    /// Peso de la componente real (precio / potencial) en la corriente restauradora (default: 1.0)
    pub alpha_price_weight: f64,
    /// Peso de la componente imaginaria (flujo / momento) en la corriente restauradora (default: 0.5)
    pub beta_flow_weight: f64,
    /// Factor de adaptación online LMS para la matriz de correlación hermitiana (default: 0.01)
    pub adaptation_rate: f64,
    /// Tolerancia de curvatura para identificar régimen Calabi-Yau $|R| \le \epsilon$ (default: 0.05)
    pub calabi_yau_tolerance: f64,
}

impl Default for KahlerHodgeParams {
    fn default() -> Self {
        Self {
            alpha_price_weight: 1.0,
            beta_flow_weight: 0.5,
            adaptation_rate: 0.01,
            calabi_yau_tolerance: 0.05,
        }
    }
}

impl KahlerHodgeParams {
    pub fn validate(&self) -> Result<(), String> {
        if !self.alpha_price_weight.is_finite() || !(0.01..=10.0).contains(&self.alpha_price_weight) {
            return Err(format!("Invalid alpha_price_weight: {}", self.alpha_price_weight));
        }
        if !self.beta_flow_weight.is_finite() || !(0.0..=10.0).contains(&self.beta_flow_weight) {
            return Err(format!("Invalid beta_flow_weight: {}", self.beta_flow_weight));
        }
        if !self.adaptation_rate.is_finite() || !(1e-5..=0.20).contains(&self.adaptation_rate) {
            return Err(format!("Invalid adaptation_rate: {}", self.adaptation_rate));
        }
        if !self.calabi_yau_tolerance.is_finite() || !(1e-4..=1.0).contains(&self.calabi_yau_tolerance) {
            return Err(format!("Invalid calabi_yau_tolerance: {}", self.calabi_yau_tolerance));
        }
        Ok(())
    }
}

/// 🌌 OLA Ω139: Métricas instantáneas de la variedad de Kähler y cohomología de Hodge
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KahlerHodgeMetrics {
    /// Escalar de curvatura de Ricci $R_{\text{Kahler}} \in \mathbb{R}$
    pub ricci_scalar: f64,
    /// Energía de formas armónicas $(1, 1)$ $E_{1,1} \ge 0$ (intensidad de cointegración algebraica)
    pub hodge_1_1_energy: f64,
    /// Valor instantáneo del potencial de Kähler $\mathcal{K}(z, \bar{z}) \ge 0$
    pub kahler_potential: f64,
    /// Distancia al vacío de Calabi-Yau $|R_{\text{Kahler}}| \ge 0$
    pub calabi_yau_distance: f64,
    /// Indicador continuo de equilibrio Calabi-Yau $\in [0.0, 1.0]$ (1.0 = plano / Ricci-flat)
    pub calabi_yau_flatness: f64,
    /// Número de activos válidos en la variedad
    pub active_assets: usize,
}

impl Default for KahlerHodgeMetrics {
    fn default() -> Self {
        Self {
            ricci_scalar: 0.0,
            hodge_1_1_energy: 0.0,
            kahler_potential: 0.0,
            calabi_yau_distance: 0.0,
            calabi_yau_flatness: 1.0,
            active_assets: 0,
        }
    }
}

/// Motor cuántico de Variedades de Kähler y Conjetura de Hodge en stack zero-alloc
#[derive(Debug, Clone)]
pub struct KahlerHodgeEngine {
    /// Número de activos gestionados (≤ MAX_KAHLER_ASSETS)
    pub num_assets: usize,
    /// Parámetros analíticos configurables
    pub params: KahlerHodgeParams,
    /// Métricas instantáneas calculadas en el último tick
    pub metrics: KahlerHodgeMetrics,
    /// Corrientes restauradoras holomorfas por activo
    pub currents: [f64; MAX_KAHLER_ASSETS],
    /// Matriz de co-movimiento hermitiana (correlación cruzada)
    pub corr_matrix: [[f64; MAX_KAHLER_ASSETS]; MAX_KAHLER_ASSETS],
    /// Últimos log-precios observados
    pub last_ln_prices: [f64; MAX_KAHLER_ASSETS],
    /// Último retorno no nulo observado por activo (G8-OMEGA-03: sincronizador Hayashi-Yoshida por evento)
    pub last_nonzero_ret: [f64; MAX_KAHLER_ASSETS],
    /// Secuencia monótona de innovaciones de precio no nulas por activo
    pub ret_seq: [u64; MAX_KAHLER_ASSETS],
    /// Secuencias consumidas por par (para i < j: [i][j] = seq_i consumido, [j][i] = seq_j consumido)
    pub last_pair_seq: [[u64; MAX_KAHLER_ASSETS]; MAX_KAHLER_ASSETS],
    /// Conteo de observaciones válidas
    pub count: u64,
    /// Registro omnisciente
    pub registry: Option<Arc<OmniscientRegistry>>,
    /// YK1: Número de activos válidos del último tick completo (0 = caché inválida)
    last_n_valid: usize,
    /// YK1: Índices válidos del último tick completo
    last_valid_indices: [usize; MAX_KAHLER_ASSETS],
    /// YK1: Últimos OFIs observados por activo (comparación por `to_bits()`)
    last_ofis: [f64; MAX_KAHLER_ASSETS],
    /// YK1: Bits de `params` del último tick completo
    last_params_bits: [u64; 4],
    /// YK1: Contador de ticks que tomaron el salto bit a bit exacto
    skip_hits: u64,
}

impl Default for KahlerHodgeEngine {
    fn default() -> Self {
        Self::new(MAX_KAHLER_ASSETS)
    }
}

impl KahlerHodgeEngine {
    /// Crea un nuevo motor de variedades Kählerianas para $N$ activos.
    pub fn new(num_assets: usize) -> Self {
        let n = num_assets.clamp(2, MAX_KAHLER_ASSETS);
        let mut corr = [[0.0; MAX_KAHLER_ASSETS]; MAX_KAHLER_ASSETS];
        for i in 0..MAX_KAHLER_ASSETS {
            corr[i][i] = 1.0;
        }
        let default_params = KahlerHodgeParams::default();
        Self {
            num_assets: n,
            params: default_params,
            metrics: KahlerHodgeMetrics::default(),
            currents: [0.0; MAX_KAHLER_ASSETS],
            corr_matrix: corr,
            last_ln_prices: [0.0; MAX_KAHLER_ASSETS],
            last_nonzero_ret: [0.0; MAX_KAHLER_ASSETS],
            ret_seq: [0; MAX_KAHLER_ASSETS],
            last_pair_seq: [[0; MAX_KAHLER_ASSETS]; MAX_KAHLER_ASSETS],
            count: 0,
            registry: None,
            last_n_valid: 0,
            last_valid_indices: [0; MAX_KAHLER_ASSETS],
            last_ofis: [0.0; MAX_KAHLER_ASSETS],
            last_params_bits: [0; 4],
            skip_hits: 0,
        }
    }

    #[inline]
    fn params_bits(params: &KahlerHodgeParams) -> [u64; 4] {
        [
            params.alpha_price_weight.to_bits(),
            params.beta_flow_weight.to_bits(),
            params.adaptation_rate.to_bits(),
            params.calabi_yau_tolerance.to_bits(),
        ]
    }

    /// OLA Ω139: Acceso inmutable en tiempo O(1) a las métricas de Kähler y Hodge
    #[inline]
    pub fn current_metrics(&self) -> KahlerHodgeMetrics {
        self.metrics
    }

    /// OLA Ω139: Acceso inmutable en tiempo O(1) a las corrientes holomorfas restauradoras
    #[inline]
    pub fn current_currents(&self) -> [f64; MAX_KAHLER_ASSETS] {
        self.currents
    }

    /// Constructor con parámetros personalizados
    pub fn with_params(mut self, params: KahlerHodgeParams) -> Self {
        if params.validate().is_ok() {
            self.params = params;
        }
        self
    }

    /// Actualización dinámica de parámetros
    pub fn update_params(&mut self, params: KahlerHodgeParams) {
        if params.validate().is_ok() {
            self.params = params;
        }
    }

    /// Actualiza el estado multiactivo continuo y evalúa la geometría de Kähler y formas de Hodge en stack.
    ///
    /// # Argumentos
    /// - `prices`: Precios spot/mark actuales para cada activo.
    /// - `ofis`: Desequilibrio de flujo de órdenes (Order Flow Imbalance) L2/L3 actual.
    ///
    /// # Retorno
    /// Tupla con `(metrics, currents)`.
    pub fn update_and_calculate_manifold(
        &mut self,
        prices: &[f64],
        ofis: &[f64],
    ) -> (KahlerHodgeMetrics, [f64; MAX_KAHLER_ASSETS]) {
        let limit = self.num_assets.min(prices.len()).min(ofis.len()).min(MAX_KAHLER_ASSETS);
        let mut valid_indices = [0usize; MAX_KAHLER_ASSETS];
        let mut n_valid = 0usize;

        let mut x = [0.0_f64; MAX_KAHLER_ASSETS];
        let mut y = [0.0_f64; MAX_KAHLER_ASSETS];
        let mut ln_p_buf = [0.0_f64; MAX_KAHLER_ASSETS];
        let mut any_new_ret = false;
        let mut all_ofis_match = true;

        for i in 0..limit {
            let p = prices[i];
            let ofi = ofis[i];
            if p.is_finite() && p > 0.0 && ofi.is_finite() {
                valid_indices[n_valid] = i;
                let ln_p = p.ln();
                ln_p_buf[i] = ln_p;
                let prev_p = self.last_ln_prices[i];
                let ret = if self.count > 0 && prev_p != 0.0 {
                    ln_p - prev_p
                } else {
                    0.0
                };
                if ret.abs() > 1e-15 {
                    self.last_nonzero_ret[i] = ret;
                    self.ret_seq[i] = self.ret_seq[i].wrapping_add(1);
                    any_new_ret = true;
                    x[i] = ret;
                } else {
                    x[i] = self.last_nonzero_ret[i];
                } // Coordenada de flujo potencial centrada en innovación reciente
                if ofi.to_bits() != self.last_ofis[i].to_bits() {
                    all_ofis_match = false;
                }
                n_valid += 1;
            } else {
                self.last_ln_prices[i] = 0.0;
                self.last_nonzero_ret[i] = 0.0;
            }
        }

        if n_valid < 2 {
            self.last_n_valid = 0;
            return (KahlerHodgeMetrics::default(), [0.0; MAX_KAHLER_ASSETS]);
        }

        let params_bits = Self::params_bits(&self.params);
        if !any_new_ret
            && all_ofis_match
            && self.count > 0
            && self.last_n_valid == n_valid
            && self.last_valid_indices[..n_valid] == valid_indices[..n_valid]
            && self.last_params_bits == params_bits
        {
            for &i in valid_indices.iter().take(n_valid) {
                self.last_ln_prices[i] = ln_p_buf[i];
            }
            self.count += 1;
            self.skip_hits += 1;
            return (self.metrics, self.currents);
        }

        for &i in valid_indices.iter().take(n_valid) {
            y[i] = ofis[i].clamp(-10.0, 10.0).tanh(); // Coordenada de momento conjugado
        }

        // 1. Actualización adaptativa LMS de la métrica hermitiana (matriz de correlación cruzada)
        // G8-OMEGA-03: Sincronización asíncrona por par (Hayashi-Yoshida). Un par (i, j) actualiza
        // su co-movimiento cuando AMBOS activos han registrado una nueva innovación de precio desde
        // su última actualización conjunta, funcionando idénticamente en modo síncrono y por-evento.
        if self.count > 0 {
            let gamma = self.params.adaptation_rate;
            for vi in 0..n_valid {
                let i = valid_indices[vi];
                for vj in (vi + 1)..n_valid {
                    let j = valid_indices[vj];
                    let seq_i = self.ret_seq[i];
                    let seq_j = self.ret_seq[j];
                    if seq_i > self.last_pair_seq[i][j] && seq_j > self.last_pair_seq[j][i] {
                        let ri = self.last_nonzero_ret[i];
                        let rj = self.last_nonzero_ret[j];
                        let err = ri * rj - self.corr_matrix[i][j];
                        if err.is_finite() {
                            let step = gamma * err;
                            let new_c = (self.corr_matrix[i][j] + step).clamp(-0.99, 0.99);
                            self.corr_matrix[i][j] = new_c;
                            self.corr_matrix[j][i] = new_c;
                        }
                        self.last_pair_seq[i][j] = seq_i;
                        self.last_pair_seq[j][i] = seq_j;
                    }
                }
            }
        }

        // 2. Cómputo del Potencial de Kähler K(z, \bar{z})
        // K = 1/2 sum |z_i|^2 + sum_{i < j} c_{ij} Re(z_i \bar{z}_j)
        // donde Re(z_i \bar{z}_j) = x_i x_j + y_i y_j
        let mut potential_sum = 0.0_f64;
        let mut offdiag_c2_sum = 0.0_f64;
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let xi = x[i];
            let yi = y[i];
            potential_sum += 0.5 * (xi * xi + yi * yi);

            for vj in (vi + 1)..n_valid {
                let j = valid_indices[vj];
                let xj = x[j];
                let yj = y[j];
                let cij = self.corr_matrix[i][j];

                potential_sum += cij * (xi * xj + yi * yj);
                offdiag_c2_sum += cij * cij;
            }
        }

        // 3. Cómputo de la Curvatura de Ricci Escalar
        // Para métrica de Kähler g = I + C:
        // ln det(g) ≈ - 1/2 Tr(C^2) = - sum_{i < j} c_{ij}^2
        // R_{Kahler} = - laplaciano_z ln det(g) proporcional a - sum c_{ij}^2
        // Normalizamos por el número de pares activos
        let num_pairs = (n_valid * (n_valid - 1)) / 2;
        let mean_c2 = if num_pairs > 0 {
            offdiag_c2_sum / (num_pairs as f64)
        } else {
            0.0
        };
        // Escalar de Ricci característico: R < 0 si correlaciones son expansivas/fuertes
        let ricci_scalar = -mean_c2 * 2.0;
        let cy_dist = ricci_scalar.abs();
        let cy_tol = self.params.calabi_yau_tolerance;
        let cy_flatness = (1.0 - (cy_dist / cy_tol)).clamp(0.0, 1.0);

        // 4. Cómputo de Formas Armónicas de Hodge (1, 1)
        // Omega_{ij}^{(1,1)} = 1/2 (x_i y_j - x_j y_i) (área simpléctica en plano complejo)
        let mut total_hodge_1_1 = 0.0_f64;
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let xi = x[i];
            let yi = y[i];
            for vj in (vi + 1)..n_valid {
                let j = valid_indices[vj];
                let xj = x[j];
                let yj = y[j];

                // Producto exterior simpléctico cruzado (1,1)
                let symplectic_area = 0.5 * (xi * yj - xj * yi);
                total_hodge_1_1 += symplectic_area * symplectic_area;
            }
        }
        let hodge_1_1_energy = if num_pairs > 0 {
            total_hodge_1_1 / (num_pairs as f64)
        } else {
            0.0
        };

        // 5. Cómputo de Corrientes Holomorfas Restauradoras J_{Kahler, i}
        // J_i = - nabla_i K
        // dK/dx_i = x_i + sum_{j != i} c_{ij} x_j
        // dK/dy_i = y_i + sum_{j != i} c_{ij} y_j
        let mut currents = [0.0_f64; MAX_KAHLER_ASSETS];
        let alpha = self.params.alpha_price_weight;
        let beta = self.params.beta_flow_weight;

        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let xi = x[i];
            let yi = y[i];

            let mut grad_x = xi;
            let mut grad_y = yi;

            for vj in 0..n_valid {
                if vi == vj {
                    continue;
                }
                let j = valid_indices[vj];
                let cij = self.corr_matrix[i][j];
                grad_x += cij * x[j];
                grad_y += cij * y[j];
            }

            // Fuerza restauradora covariante negativa: empuja hacia el equilibrio K = 0
            let force = - (alpha * grad_x + beta * grad_y);
            currents[i] = force.clamp(-5.0, 5.0).tanh();
        }

        // 6. Actualizar memoria y conteo de ticks
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            self.last_ln_prices[i] = prices[i].ln();
        }
        self.count += 1;

        let metrics = KahlerHodgeMetrics {
            ricci_scalar,
            hodge_1_1_energy,
            kahler_potential: potential_sum,
            calabi_yau_distance: cy_dist,
            calabi_yau_flatness: cy_flatness,
            active_assets: n_valid,
        };

        self.metrics = metrics;
        self.currents = currents;
        for &i in valid_indices.iter().take(n_valid) {
            self.last_ofis[i] = ofis[i];
        }
        self.last_n_valid = n_valid;
        self.last_valid_indices = valid_indices;
        self.last_params_bits = params_bits;

        (metrics, currents)
    }

    fn read_registry_vote(&self, coin_id: usize, symbol: &str) -> (f64, bool) {
        let Some(registry) = self.registry.as_ref() else {
            return (0.0, false);
        };
        let symbol = (!symbol.is_empty()).then_some(symbol);
        let coin_id = Some(coin_id);
        // El productor distingue la ausencia explícita de una corriente observada de cero.
        if registry
            .get_scoped_parameter_strict(symbol, coin_id, "kahler_current_absent", self.name())
            .is_some_and(|absent| absent.get_value() != 0.0)
        {
            return (0.0, false);
        }
        let current = registry
            .get_scoped_parameter_strict(symbol, coin_id, "kahler_restoring_current", self.name())
            .map(|parameter| parameter.get_value())
            .filter(|current| current.is_finite());

        current.map_or((0.0, false), |current| (current.clamp(-1.0, 1.0), true))
    }
}

impl QuantumStrategy for KahlerHodgeEngine {
    fn name(&self) -> &str {
        "KahlerHodgeEngine"
    }

    fn init(&mut self, registry: Arc<OmniscientRegistry>) -> Result<(), String> {
        self.registry = Some(registry);
        Ok(())
    }

    fn evaluate(&self) -> f64 {
        self.evaluate_for_coin(0, "")
    }

    fn evaluate_for_coin(&self, coin_id: usize, symbol: &str) -> f64 {
        self.evaluate_operable_for_coin(coin_id, symbol).0
    }

    fn is_operable_for_coin(&self, coin_id: usize, symbol: &str) -> bool {
        self.evaluate_operable_for_coin(coin_id, symbol).1
    }

    fn participates_in_ensemble_calibration(&self) -> bool {
        KAHLER_HODGE_OPERABLE
    }

    fn evaluate_operable_for_coin(&self, coin_id: usize, symbol: &str) -> (f64, bool) {
        if !KAHLER_HODGE_OPERABLE {
            return (0.0, false);
        }
        self.read_registry_vote(coin_id, symbol)
    }
}

#[cfg(test)]
mod vote_tests {
    use super::*;

    #[test]
    fn finite_registry_vote_is_bounded() {
        let registry = Arc::new(OmniscientRegistry::new());
        let mut engine = KahlerHodgeEngine::default();
        engine.init(Arc::clone(&registry)).unwrap();

        for (input, expected) in [(2.0, 1.0), (-2.0, -1.0), (0.5, 0.5), (0.0, 0.0)] {
            registry.set_for_coin(1, "kahler_restoring_current", input);
            assert_eq!(engine.read_registry_vote(1, "ETHUSDT"), (expected, true));
        }
    }

    #[test]
    fn registry_vote_requires_current_for_requested_asset() {
        let registry = Arc::new(OmniscientRegistry::new());
        let mut engine = KahlerHodgeEngine::default();
        engine.init(Arc::clone(&registry)).unwrap();
        registry.set("kahler_restoring_current", 0.5);
        registry.set_for_coin(0, "kahler_restoring_current", 0.5);
        registry.set_scoped("BTCUSDT", "kahler_restoring_current", 0.5);

        assert_eq!(engine.read_registry_vote(1, "ETHUSDT"), (0.0, false));
        registry.set_for_coin(1, "kahler_restoring_current", f64::NAN);
        assert_eq!(engine.read_registry_vote(1, "ETHUSDT"), (0.0, false));

        registry.set_scoped("ETHUSDT", "kahler_restoring_current", 0.0);
        registry.set("kahler_current_absent", 1.0);
        assert_eq!(engine.read_registry_vote(1, "ETHUSDT"), (0.0, true));
        registry.set_scoped("ETHUSDT", "kahler_current_absent", 1.0);
        assert_eq!(engine.read_registry_vote(1, "ETHUSDT"), (0.0, false));
    }

    #[test]
    fn absent_or_nonfinite_registry_vote_fails_closed() {
        let registry = Arc::new(OmniscientRegistry::new());
        let mut engine = KahlerHodgeEngine::default();
        assert_eq!(engine.read_registry_vote(1, "ETHUSDT"), (0.0, false));

        engine.init(Arc::clone(&registry)).unwrap();
        assert_eq!(engine.read_registry_vote(1, "ETHUSDT"), (0.0, false));

        for input in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            registry.set_for_coin(1, "kahler_restoring_current", input);
            assert_eq!(engine.read_registry_vote(1, "ETHUSDT"), (0.0, false));
        }
    }
}

#[cfg(test)]
mod yk1_tests {
    use super::*;

    struct Yk1Lcg(u64);

    impl Yk1Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }

        fn next_unit(&mut self) -> f64 {
            let bits = (self.next_u64() >> 11) as f64;
            bits / 9_007_199_254_740_992.0
        }
    }

    // Copia literal de `update_and_calculate_manifold` en 5c71a73ea (`self` -> `engine`)
    #[allow(clippy::needless_range_loop)]
    fn update_and_calculate_manifold_antiguo(
        engine: &mut KahlerHodgeEngine,
        prices: &[f64],
        ofis: &[f64],
    ) -> (KahlerHodgeMetrics, [f64; MAX_KAHLER_ASSETS]) {
        let limit = engine
            .num_assets
            .min(prices.len())
            .min(ofis.len())
            .min(MAX_KAHLER_ASSETS);
        let mut valid_indices = [0usize; MAX_KAHLER_ASSETS];
        let mut n_valid = 0usize;

        let mut x = [0.0_f64; MAX_KAHLER_ASSETS];
        let mut y = [0.0_f64; MAX_KAHLER_ASSETS];
        let mut returns = [0.0_f64; MAX_KAHLER_ASSETS];

        for i in 0..limit {
            let p = prices[i];
            let ofi = ofis[i];
            if p.is_finite() && p > 0.0 && ofi.is_finite() {
                valid_indices[n_valid] = i;
                let ln_p = p.ln();
                let prev_p = engine.last_ln_prices[i];
                let ret = if engine.count > 0 && prev_p != 0.0 {
                    ln_p - prev_p
                } else {
                    0.0
                };
                if ret.abs() > 1e-15 {
                    engine.last_nonzero_ret[i] = ret;
                    engine.ret_seq[i] = engine.ret_seq[i].wrapping_add(1);
                }
                returns[i] = ret;
                x[i] = if ret.abs() > 1e-15 {
                    ret
                } else {
                    engine.last_nonzero_ret[i]
                };
                y[i] = ofi.clamp(-10.0, 10.0).tanh();
                n_valid += 1;
            } else {
                engine.last_ln_prices[i] = 0.0;
                engine.last_nonzero_ret[i] = 0.0;
            }
        }

        if n_valid < 2 {
            return (KahlerHodgeMetrics::default(), [0.0; MAX_KAHLER_ASSETS]);
        }

        if engine.count > 0 {
            let gamma = engine.params.adaptation_rate;
            for vi in 0..n_valid {
                let i = valid_indices[vi];
                for vj in (vi + 1)..n_valid {
                    let j = valid_indices[vj];
                    let seq_i = engine.ret_seq[i];
                    let seq_j = engine.ret_seq[j];
                    if seq_i > engine.last_pair_seq[i][j] && seq_j > engine.last_pair_seq[j][i] {
                        let ri = engine.last_nonzero_ret[i];
                        let rj = engine.last_nonzero_ret[j];
                        let err = ri * rj - engine.corr_matrix[i][j];
                        if err.is_finite() {
                            let step = gamma * err;
                            let new_c = (engine.corr_matrix[i][j] + step).clamp(-0.99, 0.99);
                            engine.corr_matrix[i][j] = new_c;
                            engine.corr_matrix[j][i] = new_c;
                        }
                        engine.last_pair_seq[i][j] = seq_i;
                        engine.last_pair_seq[j][i] = seq_j;
                    }
                }
            }
        }

        let mut potential_sum = 0.0_f64;
        let mut offdiag_c2_sum = 0.0_f64;
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let xi = x[i];
            let yi = y[i];
            potential_sum += 0.5 * (xi * xi + yi * yi);

            for vj in (vi + 1)..n_valid {
                let j = valid_indices[vj];
                let xj = x[j];
                let yj = y[j];
                let cij = engine.corr_matrix[i][j];

                potential_sum += cij * (xi * xj + yi * yj);
                offdiag_c2_sum += cij * cij;
            }
        }

        let num_pairs = (n_valid * (n_valid - 1)) / 2;
        let mean_c2 = if num_pairs > 0 {
            offdiag_c2_sum / (num_pairs as f64)
        } else {
            0.0
        };
        let ricci_scalar = -mean_c2 * 2.0;
        let cy_dist = ricci_scalar.abs();
        let cy_tol = engine.params.calabi_yau_tolerance;
        let cy_flatness = (1.0 - (cy_dist / cy_tol)).clamp(0.0, 1.0);

        let mut total_hodge_1_1 = 0.0_f64;
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let xi = x[i];
            let yi = y[i];
            for vj in (vi + 1)..n_valid {
                let j = valid_indices[vj];
                let xj = x[j];
                let yj = y[j];

                let symplectic_area = 0.5 * (xi * yj - xj * yi);
                total_hodge_1_1 += symplectic_area * symplectic_area;
            }
        }
        let hodge_1_1_energy = if num_pairs > 0 {
            total_hodge_1_1 / (num_pairs as f64)
        } else {
            0.0
        };

        let mut currents = [0.0_f64; MAX_KAHLER_ASSETS];
        let alpha = engine.params.alpha_price_weight;
        let beta = engine.params.beta_flow_weight;

        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let xi = x[i];
            let yi = y[i];

            let mut grad_x = xi;
            let mut grad_y = yi;

            for vj in 0..n_valid {
                if vi == vj {
                    continue;
                }
                let j = valid_indices[vj];
                let cij = engine.corr_matrix[i][j];
                grad_x += cij * x[j];
                grad_y += cij * y[j];
            }

            let force = -(alpha * grad_x + beta * grad_y);
            currents[i] = force.clamp(-5.0, 5.0).tanh();
        }

        for vi in 0..n_valid {
            let i = valid_indices[vi];
            engine.last_ln_prices[i] = prices[i].ln();
        }
        engine.count += 1;

        let metrics = KahlerHodgeMetrics {
            ricci_scalar,
            hodge_1_1_energy,
            kahler_potential: potential_sum,
            calabi_yau_distance: cy_dist,
            calabi_yau_flatness: cy_flatness,
            active_assets: n_valid,
        };

        engine.metrics = metrics;
        engine.currents = currents;

        (metrics, currents)
    }

    fn assert_kh_metrics_bits(mn: &KahlerHodgeMetrics, mo: &KahlerHodgeMetrics, case_id: usize) {
        assert_eq!(
            mn.ricci_scalar.to_bits(),
            mo.ricci_scalar.to_bits(),
            "case {case_id}: ricci_scalar"
        );
        assert_eq!(
            mn.hodge_1_1_energy.to_bits(),
            mo.hodge_1_1_energy.to_bits(),
            "case {case_id}: hodge_1_1_energy"
        );
        assert_eq!(
            mn.kahler_potential.to_bits(),
            mo.kahler_potential.to_bits(),
            "case {case_id}: kahler_potential"
        );
        assert_eq!(
            mn.calabi_yau_distance.to_bits(),
            mo.calabi_yau_distance.to_bits(),
            "case {case_id}: calabi_yau_distance"
        );
        assert_eq!(
            mn.calabi_yau_flatness.to_bits(),
            mo.calabi_yau_flatness.to_bits(),
            "case {case_id}: calabi_yau_flatness"
        );
        assert_eq!(
            mn.active_assets, mo.active_assets,
            "case {case_id}: active_assets"
        );
    }

    fn assert_kh_full_state_bits(
        eng_new: &mut KahlerHodgeEngine,
        eng_old: &mut KahlerHodgeEngine,
        prices: &[f64],
        ofis: &[f64],
        case_id: usize,
    ) {
        let (m_new, cur_new) = eng_new.update_and_calculate_manifold(prices, ofis);
        let (m_old, cur_old) = update_and_calculate_manifold_antiguo(eng_old, prices, ofis);
        assert_kh_metrics_bits(&m_new, &m_old, case_id);
        assert_kh_metrics_bits(
            &eng_new.current_metrics(),
            &eng_old.current_metrics(),
            case_id,
        );
        for (idx, (&cn, &co)) in cur_new.iter().zip(cur_old.iter()).enumerate() {
            assert_eq!(
                cn.to_bits(),
                co.to_bits(),
                "case {case_id}: ret current[{idx}]"
            );
        }
        for (idx, (&cn, &co)) in eng_new
            .current_currents()
            .iter()
            .zip(eng_old.current_currents().iter())
            .enumerate()
        {
            assert_eq!(
                cn.to_bits(),
                co.to_bits(),
                "case {case_id}: stored current[{idx}]"
            );
        }
        for (idx, (&ln_n, &ln_o)) in eng_new
            .last_ln_prices
            .iter()
            .zip(eng_old.last_ln_prices.iter())
            .enumerate()
        {
            assert_eq!(
                ln_n.to_bits(),
                ln_o.to_bits(),
                "case {case_id}: last_ln_prices[{idx}]"
            );
        }
        for (idx, (&rn, &ro)) in eng_new
            .last_nonzero_ret
            .iter()
            .zip(eng_old.last_nonzero_ret.iter())
            .enumerate()
        {
            assert_eq!(
                rn.to_bits(),
                ro.to_bits(),
                "case {case_id}: last_nonzero_ret[{idx}]"
            );
        }
        assert_eq!(eng_new.ret_seq, eng_old.ret_seq, "case {case_id}: ret_seq");
        assert_eq!(
            eng_new.last_pair_seq, eng_old.last_pair_seq,
            "case {case_id}: last_pair_seq"
        );
        assert_eq!(eng_new.count, eng_old.count, "case {case_id}: count");
        for (r, (rn, ro)) in eng_new
            .corr_matrix
            .iter()
            .zip(eng_old.corr_matrix.iter())
            .enumerate()
        {
            for (c, (&bn, &bo)) in rn.iter().zip(ro.iter()).enumerate() {
                assert_eq!(bn.to_bits(), bo.to_bits(), "case {case_id}: corr[{r}][{c}]");
            }
        }
    }

    fn mutate_kh_price_ofi(rng: &mut Yk1Lcg, base: &mut f64, tick_p: &mut f64, tick_ofi: &mut f64) {
        let up = rng.next_unit();
        if up < 0.04 {
            *tick_p = 0.0;
        } else if up < 0.06 {
            *tick_p = -0.0;
        } else if up < 0.08 {
            *tick_p = -15.0;
        } else if up < 0.10 {
            *tick_p = f64::NAN;
        } else if up < 0.11 {
            *tick_p = f64::INFINITY;
        } else if up < 0.12 {
            *tick_p = f64::NEG_INFINITY;
        } else if up < 0.18 {
            *base = (*base * (1.0 + 1e-16)).clamp(1e-4, 1e6);
            *tick_p = *base;
        } else {
            let shock = (rng.next_unit() - 0.5) * 0.08;
            *base = (*base * (1.0 + shock)).clamp(1e-4, 1e6);
            *tick_p = *base;
        }

        let uo = rng.next_unit();
        if uo < 0.04 {
            *tick_ofi = 0.0;
        } else if uo < 0.07 {
            *tick_ofi = -0.0;
        } else if uo < 0.09 {
            *tick_ofi = f64::NAN;
        } else if uo < 0.10 {
            *tick_ofi = f64::INFINITY;
        } else if uo < 0.11 {
            *tick_ofi = f64::NEG_INFINITY;
        } else {
            *tick_ofi = (rng.next_unit() - 0.5) * 16.0;
        }
    }

    fn mutate_kh_ofi_only(rng: &mut Yk1Lcg, tick_ofi: &mut f64) {
        let u = rng.next_unit();
        if u < 0.12 {
            *tick_ofi = -0.0;
        } else if u < 0.24 {
            *tick_ofi = 0.0;
        } else if u < 0.30 {
            *tick_ofi = f64::NAN;
        } else if u < 0.34 {
            *tick_ofi = f64::INFINITY;
        } else {
            *tick_ofi = (rng.next_unit() - 0.5) * 14.0;
        }
    }

    fn run_kh_suite(seed: u64, initial_params: KahlerHodgeParams) -> u64 {
        let mut rng = Yk1Lcg(seed);
        let mut eng_new = KahlerHodgeEngine::new(MAX_KAHLER_ASSETS).with_params(initial_params);
        let mut eng_old = eng_new.clone();

        let mut base_prices = [100.0_f64; MAX_KAHLER_ASSETS];
        for (idx, slot) in base_prices.iter_mut().enumerate() {
            *slot = 12.0 + (idx as f64) * 3.3;
        }
        let mut tick_prices = base_prices;
        let mut tick_ofis = [0.0_f64; MAX_KAHLER_ASSETS];
        for (idx, slot) in tick_ofis.iter_mut().enumerate() {
            *slot = ((idx as f64) - 15.5) * 0.15;
        }

        let mut skips_n1 = 0_u64;
        let mut skips_n2 = 0_u64;
        let mut skips_n3 = 0_u64;
        let mut skips_n32 = 0_u64;
        let mut repeated_both_ticks = 0_usize;

        for case_id in 0..5_600_usize {
            let n = if case_id < 600 {
                1
            } else if case_id < 1_500 {
                2
            } else if case_id < 2_600 {
                3
            } else {
                MAX_KAHLER_ASSETS
            };

            let u_tick = rng.next_unit();
            if case_id > 0 && u_tick < 0.54 {
                repeated_both_ticks += 1;
            } else if case_id > 0 && u_tick < 0.62 {
                // Solo cambia OFI (precios repetidos): Kahler NO debe saltar
                let target = (rng.next_u64() as usize) % n;
                mutate_kh_ofi_only(&mut rng, &mut tick_ofis[target]);
            } else {
                let u_mode = rng.next_unit();
                if u_mode < 0.30 {
                    let target = (rng.next_u64() as usize) % n;
                    mutate_kh_price_ofi(
                        &mut rng,
                        &mut base_prices[target],
                        &mut tick_prices[target],
                        &mut tick_ofis[target],
                    );
                } else if u_mode < 0.62 {
                    let k_changes = 1 + ((rng.next_u64() as usize) % n.min(6));
                    for _ in 0..k_changes {
                        let target = (rng.next_u64() as usize) % n;
                        mutate_kh_price_ofi(
                            &mut rng,
                            &mut base_prices[target],
                            &mut tick_prices[target],
                            &mut tick_ofis[target],
                        );
                    }
                } else {
                    for ((base, tp), to) in base_prices
                        .iter_mut()
                        .zip(tick_prices.iter_mut())
                        .zip(tick_ofis.iter_mut())
                        .take(n)
                    {
                        mutate_kh_price_ofi(&mut rng, base, tp, to);
                    }
                }
            }

            let before = eng_new.skip_hits;
            assert_kh_full_state_bits(
                &mut eng_new,
                &mut eng_old,
                &tick_prices[..n],
                &tick_ofis[..n],
                case_id,
            );
            let delta = eng_new.skip_hits - before;
            match n {
                1 => skips_n1 += delta,
                2 => skips_n2 += delta,
                3 => skips_n3 += delta,
                _ => skips_n32 += delta,
            }
        }

        assert!(repeated_both_ticks >= 2_800);
        assert_eq!(skips_n1, 0);
        assert!(skips_n2 > 0);
        assert!(skips_n3 > 0);
        assert!(skips_n32 > 0);

        // Secuencia explicita: OFI cambia (+0.0 vs -0.0) con precios iguales -> sin salto
        let p_eq = [100.0_f64, 50.0, 25.0];
        let o_pos = [0.0_f64, 0.5, -0.5];
        let o_neg = [-0.0_f64, 0.5, -0.5];
        assert_kh_full_state_bits(&mut eng_new, &mut eng_old, &p_eq, &o_pos, 10_000);
        let b1 = eng_new.skip_hits;
        assert_kh_full_state_bits(&mut eng_new, &mut eng_old, &p_eq, &o_pos, 10_001);
        assert_eq!(eng_new.skip_hits - b1, 1);

        let b2 = eng_new.skip_hits;
        assert_kh_full_state_bits(&mut eng_new, &mut eng_old, &p_eq, &o_neg, 10_002);
        assert_eq!(eng_new.skip_hits - b2, 0);

        let b3 = eng_new.skip_hits;
        assert_kh_full_state_bits(&mut eng_new, &mut eng_old, &p_eq, &o_neg, 10_003);
        assert_eq!(eng_new.skip_hits - b3, 1);

        // Cambio en caliente de parametros con precios y OFIs repetidos: no debe saltar
        let hot_params = KahlerHodgeParams {
            alpha_price_weight: 2.5,
            beta_flow_weight: 1.75,
            calabi_yau_tolerance: 0.20,
            ..initial_params
        };
        eng_new.update_params(hot_params);
        eng_old.update_params(hot_params);
        let b4 = eng_new.skip_hits;
        assert_kh_full_state_bits(&mut eng_new, &mut eng_old, &p_eq, &o_neg, 10_004);
        assert_eq!(eng_new.skip_hits - b4, 0);

        // Choque, caida debajo de n_valid < 2 y recuperacion con los mismos valores
        let p_shock = [110.0_f64, 50.0, 25.0];
        assert_kh_full_state_bits(&mut eng_new, &mut eng_old, &p_shock, &o_neg, 10_005);
        assert_kh_full_state_bits(
            &mut eng_new,
            &mut eng_old,
            &[f64::NAN, 50.0, f64::NAN],
            &o_neg,
            10_006,
        );
        let b5 = eng_new.skip_hits;
        assert_kh_full_state_bits(&mut eng_new, &mut eng_old, &p_shock, &o_neg, 10_007);
        assert_eq!(eng_new.skip_hits - b5, 0);

        // Swap de indices manteniendo n_valid = 2 ([0,1] -> [0,2]) y mutacion directa de params
        assert_kh_full_state_bits(
            &mut eng_new,
            &mut eng_old,
            &[110.0, 50.0, f64::NAN],
            &o_neg,
            10_008,
        );
        let b6 = eng_new.skip_hits;
        assert_kh_full_state_bits(
            &mut eng_new,
            &mut eng_old,
            &[110.0, f64::NAN, 25.0],
            &o_neg,
            10_009,
        );
        assert_eq!(eng_new.skip_hits - b6, 0);

        eng_new.params.beta_flow_weight = 0.25;
        eng_old.params.beta_flow_weight = 0.25;
        let b7 = eng_new.skip_hits;
        assert_kh_full_state_bits(
            &mut eng_new,
            &mut eng_old,
            &[110.0, f64::NAN, 25.0],
            &o_neg,
            10_010,
        );
        assert_eq!(eng_new.skip_hits - b7, 0);

        let edge_prices: [&[f64]; 6] = [
            &[100.0],
            &[100.0, 50.0],
            &[0.0, 0.0],
            &[-1.0, -2.0],
            &[f64::NAN, 50.0, 25.0],
            &[1e-300, 1e300, 50.0, 25.0],
        ];
        let edge_ofis: [&[f64]; 6] = [
            &[0.5],
            &[0.0, -0.0],
            &[1.0, -1.0],
            &[f64::NAN, 0.5],
            &[0.2, f64::INFINITY, -0.2],
            &[10.0, -10.0, 0.0, 1.5],
        ];
        for (edge_idx, (&ep, &eo)) in edge_prices.iter().zip(edge_ofis.iter()).enumerate() {
            assert_kh_full_state_bits(&mut eng_new, &mut eng_old, ep, eo, 20_000 + edge_idx);
        }

        assert!(eng_new.skip_hits > 0);
        eng_new.skip_hits
    }

    #[test]
    fn yk1_kahler_hodge_bit_exact_default_5600_lcg_y_bordes() {
        let skips = run_kh_suite(0x4B41_484C_4552_0001, KahlerHodgeParams::default());
        assert!(skips > 0);
    }

    #[test]
    fn yk1_kahler_hodge_bit_exact_custom_params_5600_lcg_y_bordes() {
        let custom = KahlerHodgeParams {
            alpha_price_weight: 2.25,
            beta_flow_weight: 1.35,
            adaptation_rate: 0.04,
            calabi_yau_tolerance: 0.12,
        };
        let skips = run_kh_suite(0x4B41_484C_4552_0002, custom);
        assert!(skips > 0);
    }
}
