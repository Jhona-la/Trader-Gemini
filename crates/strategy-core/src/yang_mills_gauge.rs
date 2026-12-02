//! ⚡ TEORÍA DE GAUGE YANG-MILLS & CURVATURA DE ARBITRAJE MULTIACTIVO (OLA Ω36)
//!
//! ## Fundamento Teórico y Geometría Diferencial
//!
//! En un universo financiero multivariante continuo con $N$ activos, los tipos de cambio
//! o relaciones de paridad entre activos definen una 1-forma de conexión $A$ sobre un
//! fibrado principal $G = \mathbb{R}^+$ (álgebra de Lie abelianizada $\mathfrak{g} \cong \mathbb{R}$
//! en espacio logarítmico).
//!
//! Para cualquier par de activos $(i, j)$, la conexión de paridad logarítmica es:
//!   $$A_{ij} = \ln(P_i) - \beta_{ij} \ln(P_j)$$
//!
//! donde $\beta_{ij}$ es el ratio de cobertura o elasticidad de paridad.
//!
//! En un mercado en perfecto equilibrio libre de arbitraje, la holonomía alrededor de cualquier
//! bucle cerrado es idénticamente nula (curvatura plana). Para un 3-ciclo ordenado (plaqueta triangular)
//! $i \to j \to k \to i$, la 2-forma de curvatura de Yang-Mills (bucle de Wilson) es:
//!   $$F_{ijk} = A_{ij} + A_{jk} + A_{ki}$$
//!
//! Propiedades invariantes fundamentales:
//! 1. **Invariancia Gauge**: Bajo cualquier reescalado de numerario local $P_i \mapsto \lambda_i P_i$,
//!    la curvatura $F_{ijk}$ es estrictamente invariante si los $\beta$ satisfacen la condición
//!    de paridad cerrada $\beta_{ij} \beta_{jk} \beta_{ki} = 1$.
//! 2. **Antisimetría y Permutación Cíclica**:
//!    $$F_{ijk} = F_{jki} = F_{kij} = -F_{ikj} = -F_{kji} = -F_{jik}$$
//! 3. **Densidad de Acción de Yang-Mills**:
//!    $$\mathcal{S}_{\text{YM}} = \frac{1}{2} \sum_{i < j < k} |F_{ijk}|^2$$
//!    Mide la energía de dislocación o tensión de arbitraje global en el universo multiactivo.
//! 4. **Corriente Restauradora de Gauge**:
//!    $$\mathcal{J}_i = \frac{1}{\binom{N-1}{2}} \sum_{j < k, j \neq i, k \neq i} F_{ijk}$$
//!    Proporciona la fuerza de gradiente topológico para restaurar la paridad del activo $i$.

use crate::QuantumStrategy;
use omniscient_registry::OmniscientRegistry;
use std::f64;
use std::sync::Arc;

pub const MAX_GAUGE_ASSETS: usize = 32;

/// ⚡ OLA Ω122 / Ω138: Parámetros desacoplados y configurables para la teoría de gauge Yang-Mills SU(N)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YangMillsParams {
    /// Tasa de adaptación estocástica LMS normalizada $\gamma$ (default: 0.005)
    pub adaptation_rate: f64,
    /// Cota inferior admisible para ratios de conexión $\beta_{ij}$ (default: 0.01)
    pub beta_min: f64,
    /// Cota superior admisible para ratios de conexión $\beta_{ij}$ (default: 100.0)
    pub beta_max: f64,
    /// Factor de escala para corrientes restauradoras $\mathcal{J}_i$ en el argumento tanh (default: 1.0)
    pub current_scale: f64,
    /// OLA Ω138: Constante de acoplamiento de gauge no-abeliano $g$ para el conmutador $[A_i, A_j]$ (default: 0.05)
    pub gauge_coupling_g: f64,
}

impl Default for YangMillsParams {
    fn default() -> Self {
        Self {
            adaptation_rate: 0.005,
            beta_min: 0.01,
            beta_max: 100.0,
            current_scale: 1.0,
            gauge_coupling_g: 0.05,
        }
    }
}

impl YangMillsParams {
    pub fn validate(&self) -> Result<(), String> {
        if !self.adaptation_rate.is_finite() || !(1e-5..=0.1).contains(&self.adaptation_rate) {
            return Err(format!("Invalid adaptation_rate: {}", self.adaptation_rate));
        }
        if !self.beta_min.is_finite() || !(0.0001..=1.0).contains(&self.beta_min) {
            return Err(format!("Invalid beta_min: {}", self.beta_min));
        }
        if !self.beta_max.is_finite() || !(1.0..=10000.0).contains(&self.beta_max) || self.beta_max <= self.beta_min {
            return Err(format!("Invalid beta_max: {}", self.beta_max));
        }
        if !self.current_scale.is_finite() || !(0.01..=10.0).contains(&self.current_scale) {
            return Err(format!("Invalid current_scale: {}", self.current_scale));
        }
        if !self.gauge_coupling_g.is_finite() || !(0.0..=1.0).contains(&self.gauge_coupling_g) {
            return Err(format!("Invalid gauge_coupling_g: {}", self.gauge_coupling_g));
        }
        Ok(())
    }
}

/// OLA Ω138: Métricas de curvatura gauge Yang-Mills SU(N) y holonomía de bucles de Wilson
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YangMillsMetrics {
    /// Densidad media de acción de Wilson $\bar{\mathcal{S}}_{\text{YM}} \ge 0$
    pub action_density: f64,
    /// Traza media normalizada del bucle de Wilson $\bar{W} \in [-1.0, 1.0]$ (1.0 = equilibrio gauge perfecto)
    pub wilson_loop: f64,
    /// Densidad de holonomía $\bar{H} = 1.0 - \bar{W} \in [0.0, 2.0]$
    pub holonomy_density: f64,
    /// Norma media del conmutador no-abeliano $[A \wedge A]$
    pub non_abelian_commutator_norm: f64,
    /// Número de triángulos activos computados
    pub active_triangles: usize,
}

impl Default for YangMillsMetrics {
    fn default() -> Self {
        Self {
            action_density: 0.0,
            wilson_loop: 1.0,
            holonomy_density: 0.0,
            non_abelian_commutator_norm: 0.0,
            active_triangles: 0,
        }
    }
}

/// Estado y estimador de curvatura de Yang-Mills sobre el universo multiactivo.
#[derive(Debug, Clone)]
pub struct YangMillsGaugeEngine {
    /// Número de activos activos en el fibrado (≤ MAX_GAUGE_ASSETS)
    pub num_assets: usize,
    /// Conexiones de paridad estimadas (ratios beta de paridad)
    pub beta_matrix: [[f64; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS],
    /// Tasa de adaptación RLS para betas de conexión
    pub adaptation_rate: f64,
    /// OLA Ω122: Parámetros desacoplados y configurables
    pub params: YangMillsParams,
    /// Últimos log-precios observados
    pub last_ln_prices: [f64; MAX_GAUGE_ASSETS],
    /// Último retorno no nulo observado por activo (G8-OMEGA-04: sincronizador Hayashi-Yoshida por evento)
    pub last_nonzero_ret: [f64; MAX_GAUGE_ASSETS],
    /// Secuencia monótona de innovaciones de precio no nulas por activo
    pub ret_seq: [u64; MAX_GAUGE_ASSETS],
    /// Secuencias consumidas por par (para i < j: [i][j] = seq_i consumido, [j][i] = seq_j consumido)
    pub last_pair_seq: [[u64; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS],
    /// Conteo de observaciones válidas
    pub count: u64,
    /// Registro omnisciente para deliberación y lectura de parámetros continuos
    pub registry: Option<Arc<OmniscientRegistry>>,
    /// OLA Ω138: Métricas instantáneas de curvatura no-abeliana y bucles de Wilson
    pub metrics: YangMillsMetrics,
    /// OLA Ω138: Últimas corrientes restauradoras calculadas en stack
    pub currents: [f64; MAX_GAUGE_ASSETS],
    /// YK1: Número de activos válidos del último tick completo (0 = caché inválida)
    last_n_valid: usize,
    /// YK1: Índices válidos del último tick completo
    last_valid_indices: [usize; MAX_GAUGE_ASSETS],
    /// YK1: Bits de `params` del último tick completo
    last_params_bits: [u64; 5],
    /// YK1: Contador de ticks que tomaron el salto bit a bit exacto
    skip_hits: u64,
}

impl Default for YangMillsGaugeEngine {
    fn default() -> Self {
        Self::new(MAX_GAUGE_ASSETS)
    }
}

impl YangMillsGaugeEngine {
    /// Crea un nuevo motor de curvatura de gauge para $N$ activos.
    pub fn new(num_assets: usize) -> Self {
        let n = num_assets.clamp(3, MAX_GAUGE_ASSETS);
        let mut beta = [[1.0; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS];
        for i in 0..MAX_GAUGE_ASSETS {
            beta[i][i] = 1.0;
        }
        let default_params = YangMillsParams::default();
        Self {
            num_assets: n,
            beta_matrix: beta,
            adaptation_rate: default_params.adaptation_rate,
            params: default_params,
            last_ln_prices: [0.0; MAX_GAUGE_ASSETS],
            last_nonzero_ret: [0.0; MAX_GAUGE_ASSETS],
            ret_seq: [0; MAX_GAUGE_ASSETS],
            last_pair_seq: [[0; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS],
            count: 0,
            registry: None,
            metrics: YangMillsMetrics::default(),
            currents: [0.0; MAX_GAUGE_ASSETS],
            last_n_valid: 0,
            last_valid_indices: [0; MAX_GAUGE_ASSETS],
            last_params_bits: [0; 5],
            skip_hits: 0,
        }
    }

    #[inline]
    fn params_bits(params: &YangMillsParams) -> [u64; 5] {
        [
            params.adaptation_rate.to_bits(),
            params.beta_min.to_bits(),
            params.beta_max.to_bits(),
            params.current_scale.to_bits(),
            params.gauge_coupling_g.to_bits(),
        ]
    }

    /// OLA Ω138: Acceso inmutable en tiempo O(1) a las métricas de curvatura y bucles de Wilson
    #[inline]
    pub fn current_metrics(&self) -> YangMillsMetrics {
        self.metrics
    }

    /// OLA Ω138: Acceso inmutable en tiempo O(1) a las corrientes restauradoras J_i
    #[inline]
    pub fn current_currents(&self) -> [f64; MAX_GAUGE_ASSETS] {
        self.currents
    }

    /// OLA Ω122: Constructor con parámetros desacoplados específicos
    pub fn with_params(mut self, params: YangMillsParams) -> Self {
        if params.validate().is_ok() {
            self.adaptation_rate = params.adaptation_rate;
            self.params = params;
        }
        self
    }

    /// OLA Ω122: Actualización dinámica de parámetros
    pub fn update_params(&mut self, params: YangMillsParams) {
        if params.validate().is_ok() {
            self.adaptation_rate = params.adaptation_rate;
            self.params = params;
        }
    }

    /// Configura la tasa de adaptación adaptativa de los coeficientes de conexión $\beta_{ij}$.
    pub fn with_adaptation_rate(mut self, rate: f64) -> Self {
        if rate.is_finite() && rate > 0.0 {
            let r = rate.clamp(1e-5, 0.1);
            self.adaptation_rate = r;
            self.params.adaptation_rate = r;
        }
        self
    }

    /// Configura el ratio de elasticidad de conexión beta entre dos activos i y j.
    pub fn with_beta(mut self, i: usize, j: usize, beta: f64) -> Self {
        if i < MAX_GAUGE_ASSETS && j < MAX_GAUGE_ASSETS && beta.is_finite() && beta > 0.0 {
            let b = beta.clamp(self.params.beta_min, self.params.beta_max);
            self.beta_matrix[i][j] = b;
            self.beta_matrix[j][i] = (1.0 / b).clamp(self.params.beta_min, self.params.beta_max);
            self.last_n_valid = 0;
        }
        self
    }

    /// Actualiza los precios de los activos y calcula la curvatura de Yang-Mills.
    ///
    /// # Retorno
    /// Tupla con:
    /// - `action_density`: Densidad media de acción gauge por plaqueta triangular $\bar{\mathcal{S}}_{\text{YM}} \ge 0$.
    /// - `restoring_currents`: Vector de corrientes restauradoras $\mathcal{J}_i \in [-1, 1]$ para cada activo.
    pub fn update_and_calculate_curvature(
        &mut self,
        prices: &[f64],
    ) -> (f64, [f64; MAX_GAUGE_ASSETS]) {
        let limit = self.num_assets.min(prices.len()).min(MAX_GAUGE_ASSETS);
        let mut valid_indices = [0usize; MAX_GAUGE_ASSETS];
        let mut ln_p = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut n_valid = 0usize;

        for i in 0..limit {
            let p = prices[i];
            if p.is_finite() && p > 0.0 {
                valid_indices[n_valid] = i;
                ln_p[i] = p.ln();
                n_valid += 1;
            } else {
                // R7-R3-D-2 / linea_g:316: Resetear last_ln_prices para activos caducados/inválidos
                // para evitar que al regresar arrastren un salto espurio de retorno acumulado.
                self.last_ln_prices[i] = 0.0;
                self.last_nonzero_ret[i] = 0.0;
            }
        }

        if n_valid < 3 {
            self.last_n_valid = 0;
            return (0.0, [0.0; MAX_GAUGE_ASSETS]);
        }

        // 1. Precomputar innovaciones/retornos para activos válidos antes de cualquier mutación de estado
        // R7-R3-B-1: En frío (count == 0) o tras expiración de TTL (prev_p_i == 0.0), el activo
        // carece de precio previo; su retorno de innovación es estrictamente 0.0.
        // Asignar el nivel p_i inyectaba log(P) ~ 11.5 al LMS, corrompiendo beta y la curvatura.
        let mut returns = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut any_new_ret = false;
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let p_i = ln_p[i];
            let prev_p_i = self.last_ln_prices[i];
            let ret = if self.count > 0 && prev_p_i != 0.0 {
                p_i - prev_p_i
            } else {
                0.0
            };
            if ret.abs() > 1e-15 {
                self.last_nonzero_ret[i] = ret;
                self.ret_seq[i] = self.ret_seq[i].wrapping_add(1);
                any_new_ret = true;
            }
            returns[i] = ret;
        }

        let params_bits = Self::params_bits(&self.params);
        if !any_new_ret
            && self.count > 0
            && self.last_n_valid == n_valid
            && self.last_valid_indices[..n_valid] == valid_indices[..n_valid]
            && self.last_params_bits == params_bits
        {
            for &i in valid_indices.iter().take(n_valid) {
                self.last_ln_prices[i] = ln_p[i];
            }
            self.count += 1;
            self.skip_hits += 1;
            return (self.metrics.action_density, self.currents);
        }

        // 2. Actualización adaptativa online de coeficientes beta sobre pares válidos (G8-OMEGA-04)
        // Sincronización por par Hayashi-Yoshida: un par (i, j) actualiza beta_matrix[i][j]
        // únicamente cuando AMBOS activos han registrado un retorno no nulo nuevo desde su última
        // actualización conjunta. Preserva R6-C6 (si un activo permanece estacionario, su seq no
        // avanza y beta no muta) y permite aprender co-movimiento en llamadas por-evento.
        if self.count > 0 {
            let gamma = self.params.adaptation_rate;
            let b_min = self.params.beta_min;
            let b_max = self.params.beta_max;
            for vi in 0..n_valid {
                let i = valid_indices[vi];
                for vj in (vi + 1)..n_valid {
                    let j = valid_indices[vj];
                    let seq_i = self.ret_seq[i];
                    let seq_j = self.ret_seq[j];
                    if seq_i > self.last_pair_seq[i][j] && seq_j > self.last_pair_seq[j][i] {
                        let r_i = self.last_nonzero_ret[i];
                        let r_j = self.last_nonzero_ret[j];

                        let err = r_i - self.beta_matrix[i][j] * r_j;
                        if err.is_finite() && r_j.abs() > 1e-12 {
                            let step = gamma * ((err * r_j) / (1.0 + r_j * r_j));
                            let new_beta = (self.beta_matrix[i][j] + step).clamp(b_min, b_max);
                            self.beta_matrix[i][j] = new_beta;
                            self.beta_matrix[j][i] = (1.0 / new_beta).clamp(b_min, b_max);
                        }
                        self.last_pair_seq[i][j] = seq_i;
                        self.last_pair_seq[j][i] = seq_j;
                    }
                }
            }
        }

        // 3. Cómputo de la curvatura 2-forma F_{ijk} para todos los 3-ciclos válidos (vi < vj < vk)
        let mut total_action = 0.0_f64;
        let mut total_wilson = 0.0_f64;
        let mut total_commutator = 0.0_f64;
        let mut currents = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut cycle_counts = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut total_cycles = 0usize;

        let mut r_eff = [0.0_f64; MAX_GAUGE_ASSETS];
        for (r_slot, &i) in r_eff.iter_mut().zip(valid_indices.iter()).take(n_valid) {
            let ret_i = returns[i];
            *r_slot = if ret_i.abs() > 1e-15 {
                ret_i
            } else {
                self.last_nonzero_ret[i]
            };
        }

        let mut prod = [[0.0_f64; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS];
        let mut conn = [[0.0_f64; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS];
        let mut one_minus_b = [[0.0_f64; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS];
        for (va, &i) in valid_indices.iter().take(n_valid).enumerate() {
            let r_a = r_eff[va];
            let beta_row = &self.beta_matrix[i];
            for (vb, &j) in valid_indices.iter().take(n_valid).enumerate() {
                if va == vb {
                    continue;
                }
                let b_ab = beta_row[j];
                let p_ab = b_ab * r_eff[vb];
                prod[va][vb] = p_ab;
                conn[va][vb] = r_a - p_ab;
                one_minus_b[va][vb] = 1.0 - b_ab;
            }
        }
        let g = self.params.gauge_coupling_g;

        for vi in 0..n_valid {
            let i = valid_indices[vi];
            for vj in (vi + 1)..n_valid {
                let j = valid_indices[vj];
                let a_ij = conn[vi][vj];
                let conn_ji = conn[vj][vi];
                let b_ij = self.beta_matrix[i][j];
                let b_ji = self.beta_matrix[j][i];
                let one_minus_b_ij = one_minus_b[vi][vj];
                for vk in (vj + 1)..n_valid {
                    let k = valid_indices[vk];

                    // Conexión de paridad A_{ab} sobre log-retornos o innovaciones (precomputada por par)
                    let a_jk = conn[vj][vk];
                    let a_ki = conn[vk][vi];

                    // Holonomía longitudinal de bucle de Wilson F_loop = A_ij + A_jk + A_ki
                    let f_loop = a_ij + a_jk + a_ki;

                    // Dislocación transversal de cointegración triangular en el 2-símplex (F2.3b-07):
                    // Para 3 activos en numerario común, la estructura triangular se manifiesta cuando uno
                    // de los activos es la paridad cruzada o cointegrada de los otros dos:
                    // d_1 = r_i - β_ij·r_j - β_ik·r_k (k y j componen a i)
                    // d_2 = r_j - β_ji·r_i - β_jk·r_k (i y k componen a j)
                    // d_3 = r_k - β_ki·r_i - β_kj·r_j (i y j componen a k)
                    // El residual mínimo de cointegración selecciona la orientación geométrica del cruce.
                    let b_ik = self.beta_matrix[i][k];
                    let b_jk = self.beta_matrix[j][k];
                    let b_ki = self.beta_matrix[k][i];
                    let b_kj = self.beta_matrix[k][j];

                    let d1 = a_ij - prod[vi][vk];
                    let d2 = conn_ji - prod[vj][vk];
                    let d3 = a_ki - prod[vk][vj];

                    let (d_cross, d_grad_i, d_grad_j, d_grad_k) = if d1.abs() <= d2.abs() && d1.abs() <= d3.abs() {
                        (d1, 1.0, -b_ij, -b_ik)
                    } else if d2.abs() <= d3.abs() {
                        (d2, -b_ji, 1.0, -b_jk)
                    } else {
                        (d3, -b_ki, -b_kj, 1.0)
                    };

                    // OLA Ω138: Curvatura gauge Yang-Mills no-abeliana F_{ijk} = F_loop + g · d_cross · (A_ij - A_jk)
                    let comm_term = if g > 0.0 && d_cross.is_finite() {
                        g * d_cross * (a_ij - a_jk)
                    } else {
                        0.0
                    };
                    let f_ym = f_loop + comm_term;

                    // Traza del bucle de Wilson: W = cos(F_ym)
                    let w_loop = if f_ym.is_finite() { f_ym.cos() } else { 1.0 };
                    // Densidad de acción Yang-Mills combinada de Wilson (longitudinal + transversal):
                    // S_plaqueta = 2.0 * (1 - cos(F_ym)) + d_cross^2 (para |F| << 1, 2(1 - cos F) ≈ F^2)
                    let action_plaqueta = if f_ym.is_finite() && d_cross.is_finite() {
                        2.0 * (1.0 - w_loop) + d_cross * d_cross
                    } else if f_ym.is_finite() {
                        2.0 * (1.0 - w_loop)
                    } else {
                        0.0
                    };

                    if action_plaqueta.is_finite() {
                        total_action += action_plaqueta;
                        total_wilson += w_loop;
                        total_commutator += (a_ij * a_jk + a_jk * a_ki + a_ki * a_ij).abs();
                        total_cycles += 1;

                        // Corrientes restauradoras invariantes como gradiente negativo covariante de la acción de Wilson:
                        // J = - ∇ S_Wilson = - sin(F_ym) · ∇ F - d_cross · ∇ d
                        let sin_f = if f_ym.is_finite() { f_ym.sin() } else { 0.0 };
                        let j_i = -sin_f * one_minus_b[vk][vi] - d_cross * d_grad_i;
                        let j_j = -sin_f * one_minus_b_ij - d_cross * d_grad_j;
                        let j_k = -sin_f * one_minus_b[vj][vk] - d_cross * d_grad_k;

                        currents[i] += j_i;
                        currents[j] += j_j;
                        currents[k] += j_k;

                        cycle_counts[i] += 1.0;
                        cycle_counts[j] += 1.0;
                        cycle_counts[k] += 1.0;
                    }
                }
            }
        }

        // 4. Actualizar memoria de precios y conteo causal SOLO al finalizar la curvatura (R6-C6)
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            self.last_ln_prices[i] = ln_p[i];
        }
        self.count += 1;

        // Normalización de corrientes por el número de ciclos incidentes y clamp suave a [-1.0, 1.0]
        let c_scale = if self.params.current_scale.is_finite() && self.params.current_scale > 0.0 {
            self.params.current_scale
        } else {
            1.0
        };
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            if cycle_counts[i] > 0.0 {
                currents[i] = ((currents[i] / cycle_counts[i]) * c_scale).tanh();
            }
        }

        // Densidad media de acción gauge por plaqueta triangular (magnitud intensiva e invariante a N)
        let (action_density, wilson_loop, holonomy_density, commutator_norm) = if total_cycles > 0 {
            let denom = total_cycles as f64;
            let a_dens = 0.5 * (total_action / denom);
            let w_loop = (total_wilson / denom).clamp(-1.0, 1.0);
            let h_dens = (1.0 - w_loop).max(0.0);
            let comm_norm = total_commutator / denom;
            (a_dens, w_loop, h_dens, comm_norm)
        } else {
            (0.0, 1.0, 0.0, 0.0)
        };

        self.metrics = YangMillsMetrics {
            action_density,
            wilson_loop,
            holonomy_density,
            non_abelian_commutator_norm: commutator_norm,
            active_triangles: total_cycles,
        };
        self.currents = currents;
        self.last_n_valid = n_valid;
        self.last_valid_indices = valid_indices;
        self.last_params_bits = params_bits;

        (action_density, currents)
    }

    /// Calcula la holonomía exacta de un 3-ciclo específico (i, j, k).
    #[inline]
    pub fn loop_holonomy(&self, i: usize, j: usize, k: usize) -> f64 {
        if i >= self.num_assets || j >= self.num_assets || k >= self.num_assets {
            return 0.0;
        }
        let ln_p = &self.last_ln_prices;
        let a_ij = ln_p[i] - self.beta_matrix[i][j] * ln_p[j];
        let a_jk = ln_p[j] - self.beta_matrix[j][k] * ln_p[k];
        let a_ki = ln_p[k] - self.beta_matrix[k][i] * ln_p[i];
        a_ij + a_jk + a_ki
    }
}

impl QuantumStrategy for YangMillsGaugeEngine {
    fn name(&self) -> &str {
        "YangMillsGaugeEngine"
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

    // TENSOR2 (Propuesta 1): una sola pasada reutiliza `yang_mills_current`
    // entre voto y operabilidad (mismo tick, sin escrituras al registro entre
    // medias). Cuando |voto| > 1e-9 o `current` falta / no es finito /
    // `num_assets < 3`, resuelve en corto sin lecturas extra.
    fn evaluate_operable_for_coin(&self, coin_id: usize, symbol: &str) -> (f64, bool) {
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        // R6-C11 / OLA Ω42: Preservar el ámbito por coin_id independientemente de si symbol está vacío,
        // evitando que caiga al ámbito global ("") sujeto a condición de carrera del último escritor.
        let cid_opt = Some(coin_id);
        let r = match self.registry.as_ref() {
            Some(reg) => reg,
            None => return (0.0, false),
        };

        let current_opt =
            r.get_scoped_parameter_value(sym_opt, cid_opt, "yang_mills_current", false);

        let current = match current_opt {
            Some(v) if v.is_finite() => v,
            _ => return (0.0, false),
        };

        // Corriente gauge restauradora J_i:
        // Si J_i > 0, fuerza restauradora alcista; si J_i < 0, fuerza bajista.
        let voto = current.clamp(-1.0, 1.0);
        if voto.abs() > 1e-9 {
            return (voto, true);
        }

        // G8-OMEGA-05 / LG8-145-01: En producción `self.num_assets` se inicializa a la capacidad (30);
        // exigir `active_triangles >= 1.0` garantiza que en replay monoactivo o con < 3 precios
        // frescos (donde active_triangles == 0.0) Yang-Mills se declare inoperable y no diluya.
        if self.num_assets < 3 {
            return (voto, false);
        }

        let absent = r
            .get_scoped_parameter_value(sym_opt, cid_opt, "yang_mills_current_absent", false)
            .unwrap_or(0.0)
            > 0.5;
        if absent {
            return (voto, false);
        }

        let active_triangles = r
            .get_scoped_parameter_value(sym_opt, cid_opt, "yang_mills_active_triangles", false)
            .unwrap_or(0.0);

        (voto, active_triangles >= 1.0)
    }

    fn is_operable_for_coin(&self, coin_id: usize, symbol: &str) -> bool {
        let sym_opt = if symbol.is_empty() { None } else { Some(symbol) };
        let cid_opt = Some(coin_id);
        let r = match self.registry.as_ref() {
            Some(reg) => reg,
            None => return false,
        };

        let absent = r
            .get_scoped_parameter_value(sym_opt, cid_opt, "yang_mills_current_absent", false)
            .unwrap_or(0.0)
            > 0.5;
        if absent {
            return false;
        }

        let active_triangles = r
            .get_scoped_parameter_value(sym_opt, cid_opt, "yang_mills_active_triangles", false)
            .unwrap_or(0.0);
        let has_current = r
            .get_scoped_parameter_value(sym_opt, cid_opt, "yang_mills_current", false)
            .filter(|v| v.is_finite())
            .is_some();

        // G8-OMEGA-05 / LG8-145-01: En producción `self.num_assets` se inicializa a la capacidad (30);
        // exigir `active_triangles >= 1.0` garantiza que en replay monoactivo o con < 3 precios
        // frescos (donde active_triangles == 0.0) Yang-Mills se declare inoperable y no diluya.
        self.num_assets >= 3 && has_current && active_triangles >= 1.0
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

    // Copia literal de `update_and_calculate_curvature` en 5c71a73ea (`self` -> `engine`)
    #[allow(clippy::needless_range_loop)]
    fn update_and_calculate_curvature_antiguo(
        engine: &mut YangMillsGaugeEngine,
        prices: &[f64],
    ) -> (f64, [f64; MAX_GAUGE_ASSETS]) {
        let limit = engine.num_assets.min(prices.len()).min(MAX_GAUGE_ASSETS);
        let mut valid_indices = [0usize; MAX_GAUGE_ASSETS];
        let mut ln_p = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut n_valid = 0usize;

        for i in 0..limit {
            let p = prices[i];
            if p.is_finite() && p > 0.0 {
                valid_indices[n_valid] = i;
                ln_p[i] = p.ln();
                n_valid += 1;
            } else {
                engine.last_ln_prices[i] = 0.0;
                engine.last_nonzero_ret[i] = 0.0;
            }
        }

        if n_valid < 3 {
            return (0.0, [0.0; MAX_GAUGE_ASSETS]);
        }

        let mut returns = [0.0_f64; MAX_GAUGE_ASSETS];
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let p_i = ln_p[i];
            let prev_p_i = engine.last_ln_prices[i];
            let ret = if engine.count > 0 && prev_p_i != 0.0 {
                p_i - prev_p_i
            } else {
                0.0
            };
            if ret.abs() > 1e-15 {
                engine.last_nonzero_ret[i] = ret;
                engine.ret_seq[i] = engine.ret_seq[i].wrapping_add(1);
            }
            returns[i] = ret;
        }

        if engine.count > 0 {
            let gamma = engine.params.adaptation_rate;
            let b_min = engine.params.beta_min;
            let b_max = engine.params.beta_max;
            for vi in 0..n_valid {
                let i = valid_indices[vi];
                for vj in (vi + 1)..n_valid {
                    let j = valid_indices[vj];
                    let seq_i = engine.ret_seq[i];
                    let seq_j = engine.ret_seq[j];
                    if seq_i > engine.last_pair_seq[i][j] && seq_j > engine.last_pair_seq[j][i] {
                        let r_i = engine.last_nonzero_ret[i];
                        let r_j = engine.last_nonzero_ret[j];

                        let err = r_i - engine.beta_matrix[i][j] * r_j;
                        if err.is_finite() && r_j.abs() > 1e-12 {
                            let step = gamma * ((err * r_j) / (1.0 + r_j * r_j));
                            let new_beta = (engine.beta_matrix[i][j] + step).clamp(b_min, b_max);
                            engine.beta_matrix[i][j] = new_beta;
                            engine.beta_matrix[j][i] = (1.0 / new_beta).clamp(b_min, b_max);
                        }
                        engine.last_pair_seq[i][j] = seq_i;
                        engine.last_pair_seq[j][i] = seq_j;
                    }
                }
            }
        }

        let mut total_action = 0.0_f64;
        let mut total_wilson = 0.0_f64;
        let mut total_commutator = 0.0_f64;
        let mut currents = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut cycle_counts = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut total_cycles = 0usize;

        let mut r_eff = [0.0_f64; MAX_GAUGE_ASSETS];
        for (r_slot, &i) in r_eff.iter_mut().zip(valid_indices.iter()).take(n_valid) {
            let ret_i = returns[i];
            *r_slot = if ret_i.abs() > 1e-15 {
                ret_i
            } else {
                engine.last_nonzero_ret[i]
            };
        }

        let mut prod = [[0.0_f64; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS];
        let mut conn = [[0.0_f64; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS];
        let mut one_minus_b = [[0.0_f64; MAX_GAUGE_ASSETS]; MAX_GAUGE_ASSETS];
        for (va, &i) in valid_indices.iter().take(n_valid).enumerate() {
            let r_a = r_eff[va];
            let beta_row = &engine.beta_matrix[i];
            for (vb, &j) in valid_indices.iter().take(n_valid).enumerate() {
                if va == vb {
                    continue;
                }
                let b_ab = beta_row[j];
                let p_ab = b_ab * r_eff[vb];
                prod[va][vb] = p_ab;
                conn[va][vb] = r_a - p_ab;
                one_minus_b[va][vb] = 1.0 - b_ab;
            }
        }
        let g = engine.params.gauge_coupling_g;

        for vi in 0..n_valid {
            let i = valid_indices[vi];
            for vj in (vi + 1)..n_valid {
                let j = valid_indices[vj];
                let a_ij = conn[vi][vj];
                let conn_ji = conn[vj][vi];
                let b_ij = engine.beta_matrix[i][j];
                let b_ji = engine.beta_matrix[j][i];
                let one_minus_b_ij = one_minus_b[vi][vj];
                for vk in (vj + 1)..n_valid {
                    let k = valid_indices[vk];

                    let a_jk = conn[vj][vk];
                    let a_ki = conn[vk][vi];

                    let f_loop = a_ij + a_jk + a_ki;

                    let b_ik = engine.beta_matrix[i][k];
                    let b_jk = engine.beta_matrix[j][k];
                    let b_ki = engine.beta_matrix[k][i];
                    let b_kj = engine.beta_matrix[k][j];

                    let d1 = a_ij - prod[vi][vk];
                    let d2 = conn_ji - prod[vj][vk];
                    let d3 = a_ki - prod[vk][vj];

                    let (d_cross, d_grad_i, d_grad_j, d_grad_k) =
                        if d1.abs() <= d2.abs() && d1.abs() <= d3.abs() {
                            (d1, 1.0, -b_ij, -b_ik)
                        } else if d2.abs() <= d3.abs() {
                            (d2, -b_ji, 1.0, -b_jk)
                        } else {
                            (d3, -b_ki, -b_kj, 1.0)
                        };

                    let comm_term = if g > 0.0 && d_cross.is_finite() {
                        g * d_cross * (a_ij - a_jk)
                    } else {
                        0.0
                    };
                    let f_ym = f_loop + comm_term;

                    let w_loop = if f_ym.is_finite() { f_ym.cos() } else { 1.0 };
                    let action_plaqueta = if f_ym.is_finite() && d_cross.is_finite() {
                        2.0 * (1.0 - w_loop) + d_cross * d_cross
                    } else if f_ym.is_finite() {
                        2.0 * (1.0 - w_loop)
                    } else {
                        0.0
                    };

                    if action_plaqueta.is_finite() {
                        total_action += action_plaqueta;
                        total_wilson += w_loop;
                        total_commutator += (a_ij * a_jk + a_jk * a_ki + a_ki * a_ij).abs();
                        total_cycles += 1;

                        let sin_f = if f_ym.is_finite() { f_ym.sin() } else { 0.0 };
                        let j_i = -sin_f * one_minus_b[vk][vi] - d_cross * d_grad_i;
                        let j_j = -sin_f * one_minus_b_ij - d_cross * d_grad_j;
                        let j_k = -sin_f * one_minus_b[vj][vk] - d_cross * d_grad_k;

                        currents[i] += j_i;
                        currents[j] += j_j;
                        currents[k] += j_k;

                        cycle_counts[i] += 1.0;
                        cycle_counts[j] += 1.0;
                        cycle_counts[k] += 1.0;
                    }
                }
            }
        }

        for vi in 0..n_valid {
            let i = valid_indices[vi];
            engine.last_ln_prices[i] = ln_p[i];
        }
        engine.count += 1;

        let c_scale =
            if engine.params.current_scale.is_finite() && engine.params.current_scale > 0.0 {
                engine.params.current_scale
            } else {
                1.0
            };
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            if cycle_counts[i] > 0.0 {
                currents[i] = ((currents[i] / cycle_counts[i]) * c_scale).tanh();
            }
        }

        let (action_density, wilson_loop, holonomy_density, commutator_norm) = if total_cycles > 0 {
            let denom = total_cycles as f64;
            let a_dens = 0.5 * (total_action / denom);
            let w_loop = (total_wilson / denom).clamp(-1.0, 1.0);
            let h_dens = (1.0 - w_loop).max(0.0);
            let comm_norm = total_commutator / denom;
            (a_dens, w_loop, h_dens, comm_norm)
        } else {
            (0.0, 1.0, 0.0, 0.0)
        };

        engine.metrics = YangMillsMetrics {
            action_density,
            wilson_loop,
            holonomy_density,
            non_abelian_commutator_norm: commutator_norm,
            active_triangles: total_cycles,
        };
        engine.currents = currents;

        (action_density, currents)
    }

    fn assert_ym_full_state_bits(
        eng_new: &mut YangMillsGaugeEngine,
        eng_old: &mut YangMillsGaugeEngine,
        prices: &[f64],
        case_id: usize,
    ) {
        let (act_new, cur_new) = eng_new.update_and_calculate_curvature(prices);
        let (act_old, cur_old) = update_and_calculate_curvature_antiguo(eng_old, prices);
        assert_eq!(
            act_new.to_bits(),
            act_old.to_bits(),
            "case {case_id}: action bits differ"
        );
        for (idx, (&cn, &co)) in cur_new.iter().zip(cur_old.iter()).enumerate() {
            assert_eq!(
                cn.to_bits(),
                co.to_bits(),
                "case {case_id}: ret current[{idx}] bits differ"
            );
        }
        let mn = eng_new.current_metrics();
        let mo = eng_old.current_metrics();
        assert_eq!(
            mn.action_density.to_bits(),
            mo.action_density.to_bits(),
            "case {case_id}: metric action_density"
        );
        assert_eq!(
            mn.wilson_loop.to_bits(),
            mo.wilson_loop.to_bits(),
            "case {case_id}: metric wilson_loop"
        );
        assert_eq!(
            mn.holonomy_density.to_bits(),
            mo.holonomy_density.to_bits(),
            "case {case_id}: metric holonomy_density"
        );
        assert_eq!(
            mn.non_abelian_commutator_norm.to_bits(),
            mo.non_abelian_commutator_norm.to_bits(),
            "case {case_id}: metric commutator_norm"
        );
        assert_eq!(
            mn.active_triangles, mo.active_triangles,
            "case {case_id}: active_triangles"
        );
        for (idx, (&cn, &co)) in eng_new
            .current_currents()
            .iter()
            .zip(eng_old.current_currents().iter())
            .enumerate()
        {
            assert_eq!(
                cn.to_bits(),
                co.to_bits(),
                "case {case_id}: stored current[{idx}] bits differ"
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
            .beta_matrix
            .iter()
            .zip(eng_old.beta_matrix.iter())
            .enumerate()
        {
            for (c, (&bn, &bo)) in rn.iter().zip(ro.iter()).enumerate() {
                assert_eq!(
                    bn.to_bits(),
                    bo.to_bits(),
                    "case {case_id}: beta[{r}][{c}] bits differ"
                );
            }
        }
    }

    fn mutate_ym_price(rng: &mut Yk1Lcg, base: &mut f64, tick: &mut f64) {
        let u = rng.next_unit();
        if u < 0.04 {
            *tick = 0.0;
        } else if u < 0.06 {
            *tick = -0.0;
        } else if u < 0.08 {
            *tick = -12.5;
        } else if u < 0.10 {
            *tick = f64::NAN;
        } else if u < 0.11 {
            *tick = f64::INFINITY;
        } else if u < 0.12 {
            *tick = f64::NEG_INFINITY;
        } else if u < 0.18 {
            *base = (*base * (1.0 + 1e-16)).clamp(1e-4, 1e6);
            *tick = *base;
        } else {
            let shock = (rng.next_unit() - 0.5) * 0.08;
            *base = (*base * (1.0 + shock)).clamp(1e-4, 1e6);
            *tick = *base;
        }
    }

    fn run_ym_suite(seed: u64, initial_params: YangMillsParams, with_custom_betas: bool) -> u64 {
        let mut rng = Yk1Lcg(seed);
        let mut eng_new = YangMillsGaugeEngine::new(MAX_GAUGE_ASSETS).with_params(initial_params);
        if with_custom_betas {
            eng_new = eng_new
                .with_beta(0, 1, 1.35)
                .with_beta(1, 2, 0.72)
                .with_beta(5, 12, 1.8)
                .with_beta(17, 29, 0.85);
        }
        let mut eng_old = eng_new.clone();

        let mut base_prices = [100.0_f64; MAX_GAUGE_ASSETS];
        for (idx, slot) in base_prices.iter_mut().enumerate() {
            *slot = 10.0 + (idx as f64) * 3.7;
        }
        let mut tick_prices = base_prices;

        let mut skips_n1 = 0_u64;
        let mut skips_n2 = 0_u64;
        let mut skips_n3 = 0_u64;
        let mut skips_n32 = 0_u64;
        let mut repeated_ticks = 0_usize;

        for case_id in 0..5_600_usize {
            let n = if case_id < 600 {
                1
            } else if case_id < 1_400 {
                2
            } else if case_id < 2_600 {
                3
            } else {
                MAX_GAUGE_ASSETS
            };

            let u_tick = rng.next_unit();
            if case_id > 0 && u_tick < 0.58 {
                repeated_ticks += 1;
            } else {
                let u_mode = rng.next_unit();
                if u_mode < 0.30 {
                    let target = (rng.next_u64() as usize) % n;
                    mutate_ym_price(&mut rng, &mut base_prices[target], &mut tick_prices[target]);
                } else if u_mode < 0.62 {
                    let k_changes = 1 + ((rng.next_u64() as usize) % n.min(6));
                    for _ in 0..k_changes {
                        let target = (rng.next_u64() as usize) % n;
                        mutate_ym_price(
                            &mut rng,
                            &mut base_prices[target],
                            &mut tick_prices[target],
                        );
                    }
                } else {
                    for (base, tick) in base_prices.iter_mut().zip(tick_prices.iter_mut()).take(n) {
                        mutate_ym_price(&mut rng, base, tick);
                    }
                }
            }

            let before = eng_new.skip_hits;
            assert_ym_full_state_bits(&mut eng_new, &mut eng_old, &tick_prices[..n], case_id);
            let delta = eng_new.skip_hits - before;
            match n {
                1 => skips_n1 += delta,
                2 => skips_n2 += delta,
                3 => skips_n3 += delta,
                _ => skips_n32 += delta,
            }
        }

        assert!(repeated_ticks >= 2_800);
        assert_eq!(skips_n1, 0);
        assert_eq!(skips_n2, 0);
        assert!(skips_n3 > 0);
        assert!(skips_n32 > 0);

        // Caida debajo de n_valid < 3 y recuperacion con los mismos precios + cambio de indices y parametros
        let mut p_rec = [100.0_f64, 50.0, 25.0, 12.5];
        assert_ym_full_state_bits(&mut eng_new, &mut eng_old, &p_rec, 10_000);
        let b1 = eng_new.skip_hits;
        assert_ym_full_state_bits(&mut eng_new, &mut eng_old, &p_rec, 10_001);
        assert_eq!(eng_new.skip_hits - b1, 1);

        // Cambio en caliente de parametros con precios repetidos: no debe saltar
        let hot_params = YangMillsParams {
            gauge_coupling_g: if initial_params.gauge_coupling_g > 0.1 {
                0.08
            } else {
                0.25
            },
            current_scale: 1.75,
            ..initial_params
        };
        eng_new.update_params(hot_params);
        eng_old.update_params(hot_params);
        let b2 = eng_new.skip_hits;
        assert_ym_full_state_bits(&mut eng_new, &mut eng_old, &p_rec, 10_002);
        assert_eq!(eng_new.skip_hits - b2, 0);
        let b3 = eng_new.skip_hits;
        assert_ym_full_state_bits(&mut eng_new, &mut eng_old, &p_rec, 10_003);
        assert_eq!(eng_new.skip_hits - b3, 1);

        // Choque para tener corrientes no nulas, luego caida a n_valid = 2 y retorno exacto
        p_rec[0] = 112.0;
        assert_ym_full_state_bits(&mut eng_new, &mut eng_old, &p_rec, 10_004);
        assert_ym_full_state_bits(
            &mut eng_new,
            &mut eng_old,
            &[f64::NAN, 50.0, 25.0, f64::NAN],
            10_005,
        );
        let b4 = eng_new.skip_hits;
        assert_ym_full_state_bits(&mut eng_new, &mut eng_old, &p_rec, 10_006);
        assert_eq!(eng_new.skip_hits - b4, 0);

        // Swap de indices manteniendo n_valid = 3 ([0,1,2] -> [0,1,3])
        assert_ym_full_state_bits(
            &mut eng_new,
            &mut eng_old,
            &[112.0, 50.0, 25.0, f64::NAN],
            10_007,
        );
        let b5 = eng_new.skip_hits;
        assert_ym_full_state_bits(
            &mut eng_new,
            &mut eng_old,
            &[112.0, 50.0, f64::NAN, 12.5],
            10_008,
        );
        assert_eq!(eng_new.skip_hits - b5, 0);

        // Mutacion directa de params + with_beta tras ticks
        eng_new.params.current_scale = 3.1;
        eng_old.params.current_scale = 3.1;
        let b6 = eng_new.skip_hits;
        assert_ym_full_state_bits(
            &mut eng_new,
            &mut eng_old,
            &[112.0, 50.0, f64::NAN, 12.5],
            10_009,
        );
        assert_eq!(eng_new.skip_hits - b6, 0);

        eng_new = eng_new.with_beta(0, 1, 1.9);
        eng_old = eng_old.with_beta(0, 1, 1.9);
        let b7 = eng_new.skip_hits;
        assert_ym_full_state_bits(
            &mut eng_new,
            &mut eng_old,
            &[112.0, 50.0, f64::NAN, 12.5],
            10_010,
        );
        assert_eq!(eng_new.skip_hits - b7, 0);

        let edges: [&[f64]; 6] = [
            &[100.0],
            &[100.0, 50.0],
            &[0.0, 0.0, 0.0],
            &[-1.0, -2.0, -3.0],
            &[f64::NAN, 50.0, 25.0],
            &[1e-300, 1e300, 50.0, 25.0],
        ];
        for (edge_idx, &edge_prices) in edges.iter().enumerate() {
            assert_ym_full_state_bits(&mut eng_new, &mut eng_old, edge_prices, 20_000 + edge_idx);
        }

        assert!(eng_new.skip_hits > 0);
        eng_new.skip_hits
    }

    #[test]
    fn yk1_yang_mills_bit_exact_no_abeliano_5600_lcg_y_bordes() {
        let params_non_ab = YangMillsParams {
            adaptation_rate: 0.01,
            beta_min: 0.05,
            beta_max: 20.0,
            current_scale: 2.5,
            gauge_coupling_g: 0.35,
        };
        let skips = run_ym_suite(0x7A46_E115_BEEF_1337, params_non_ab, true);
        assert!(skips > 0);
    }

    #[test]
    fn yk1_yang_mills_bit_exact_abeliano_5600_lcg_y_bordes() {
        let params_abelian = YangMillsParams {
            gauge_coupling_g: 0.0,
            ..Default::default()
        };
        let skips = run_ym_suite(0xC0DE_5600_CAFE_0002, params_abelian, false);
        assert!(skips > 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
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

    #[allow(clippy::needless_range_loop)]
    fn update_and_calculate_curvature_antiguo(
        engine: &mut YangMillsGaugeEngine,
        prices: &[f64],
    ) -> (f64, [f64; MAX_GAUGE_ASSETS]) {
        let limit = engine.num_assets.min(prices.len()).min(MAX_GAUGE_ASSETS);
        let mut valid_indices = [0usize; MAX_GAUGE_ASSETS];
        let mut ln_p = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut n_valid = 0usize;

        for i in 0..limit {
            let p = prices[i];
            if p.is_finite() && p > 0.0 {
                valid_indices[n_valid] = i;
                ln_p[i] = p.ln();
                n_valid += 1;
            } else {
                engine.last_ln_prices[i] = 0.0;
                engine.last_nonzero_ret[i] = 0.0;
            }
        }

        if n_valid < 3 {
            return (0.0, [0.0; MAX_GAUGE_ASSETS]);
        }

        let mut returns = [0.0_f64; MAX_GAUGE_ASSETS];
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let p_i = ln_p[i];
            let prev_p_i = engine.last_ln_prices[i];
            let ret = if engine.count > 0 && prev_p_i != 0.0 {
                p_i - prev_p_i
            } else {
                0.0
            };
            if ret.abs() > 1e-15 {
                engine.last_nonzero_ret[i] = ret;
                engine.ret_seq[i] = engine.ret_seq[i].wrapping_add(1);
            }
            returns[i] = ret;
        }

        if engine.count > 0 {
            let gamma = engine.params.adaptation_rate;
            let b_min = engine.params.beta_min;
            let b_max = engine.params.beta_max;
            for vi in 0..n_valid {
                let i = valid_indices[vi];
                for vj in (vi + 1)..n_valid {
                    let j = valid_indices[vj];
                    let seq_i = engine.ret_seq[i];
                    let seq_j = engine.ret_seq[j];
                    if seq_i > engine.last_pair_seq[i][j] && seq_j > engine.last_pair_seq[j][i] {
                        let r_i = engine.last_nonzero_ret[i];
                        let r_j = engine.last_nonzero_ret[j];

                        let err = r_i - engine.beta_matrix[i][j] * r_j;
                        if err.is_finite() && r_j.abs() > 1e-12 {
                            let step = gamma * ((err * r_j) / (1.0 + r_j * r_j));
                            let new_beta = (engine.beta_matrix[i][j] + step).clamp(b_min, b_max);
                            engine.beta_matrix[i][j] = new_beta;
                            engine.beta_matrix[j][i] = (1.0 / new_beta).clamp(b_min, b_max);
                        }
                        engine.last_pair_seq[i][j] = seq_i;
                        engine.last_pair_seq[j][i] = seq_j;
                    }
                }
            }
        }

        let mut total_action = 0.0_f64;
        let mut total_wilson = 0.0_f64;
        let mut total_commutator = 0.0_f64;
        let mut currents = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut cycle_counts = [0.0_f64; MAX_GAUGE_ASSETS];
        let mut total_cycles = 0usize;

        for vi in 0..n_valid {
            let i = valid_indices[vi];
            let r_i = if returns[i].abs() > 1e-15 {
                returns[i]
            } else {
                engine.last_nonzero_ret[i]
            };
            for vj in (vi + 1)..n_valid {
                let j = valid_indices[vj];
                let r_j = if returns[j].abs() > 1e-15 {
                    returns[j]
                } else {
                    engine.last_nonzero_ret[j]
                };
                for vk in (vj + 1)..n_valid {
                    let k = valid_indices[vk];
                    let r_k = if returns[k].abs() > 1e-15 {
                        returns[k]
                    } else {
                        engine.last_nonzero_ret[k]
                    };

                    let a_ij = r_i - engine.beta_matrix[i][j] * r_j;
                    let a_jk = r_j - engine.beta_matrix[j][k] * r_k;
                    let a_ki = r_k - engine.beta_matrix[k][i] * r_i;

                    let f_loop = a_ij + a_jk + a_ki;

                    let b_ij = engine.beta_matrix[i][j];
                    let b_ik = engine.beta_matrix[i][k];
                    let b_jk = engine.beta_matrix[j][k];
                    let b_ji = engine.beta_matrix[j][i];
                    let b_ki = engine.beta_matrix[k][i];
                    let b_kj = engine.beta_matrix[k][j];

                    let d1 = r_i - b_ij * r_j - b_ik * r_k;
                    let d2 = r_j - b_ji * r_i - b_jk * r_k;
                    let d3 = r_k - b_ki * r_i - b_kj * r_j;

                    let (d_cross, d_grad_i, d_grad_j, d_grad_k) =
                        if d1.abs() <= d2.abs() && d1.abs() <= d3.abs() {
                            (d1, 1.0, -b_ij, -b_ik)
                        } else if d2.abs() <= d3.abs() {
                            (d2, -b_ji, 1.0, -b_jk)
                        } else {
                            (d3, -b_ki, -b_kj, 1.0)
                        };

                    let g = engine.params.gauge_coupling_g;
                    let comm_term = if g > 0.0 && d_cross.is_finite() {
                        g * d_cross * (a_ij - a_jk)
                    } else {
                        0.0
                    };
                    let f_ym = f_loop + comm_term;

                    let w_loop = if f_ym.is_finite() { f_ym.cos() } else { 1.0 };
                    let action_plaqueta = if f_ym.is_finite() && d_cross.is_finite() {
                        2.0 * (1.0 - w_loop) + d_cross * d_cross
                    } else if f_ym.is_finite() {
                        2.0 * (1.0 - w_loop)
                    } else {
                        0.0
                    };

                    if action_plaqueta.is_finite() {
                        total_action += action_plaqueta;
                        total_wilson += w_loop;
                        total_commutator += (a_ij * a_jk + a_jk * a_ki + a_ki * a_ij).abs();
                        total_cycles += 1;

                        let sin_f = if f_ym.is_finite() { f_ym.sin() } else { 0.0 };
                        let j_i = -sin_f * (1.0 - b_ki) - d_cross * d_grad_i;
                        let j_j = -sin_f * (1.0 - b_ij) - d_cross * d_grad_j;
                        let j_k = -sin_f * (1.0 - b_jk) - d_cross * d_grad_k;

                        currents[i] += j_i;
                        currents[j] += j_j;
                        currents[k] += j_k;

                        cycle_counts[i] += 1.0;
                        cycle_counts[j] += 1.0;
                        cycle_counts[k] += 1.0;
                    }
                }
            }
        }

        for vi in 0..n_valid {
            let i = valid_indices[vi];
            engine.last_ln_prices[i] = ln_p[i];
        }
        engine.count += 1;

        let c_scale =
            if engine.params.current_scale.is_finite() && engine.params.current_scale > 0.0 {
                engine.params.current_scale
            } else {
                1.0
            };
        for vi in 0..n_valid {
            let i = valid_indices[vi];
            if cycle_counts[i] > 0.0 {
                currents[i] = ((currents[i] / cycle_counts[i]) * c_scale).tanh();
            }
        }

        let (action_density, wilson_loop, holonomy_density, commutator_norm) = if total_cycles > 0 {
            let denom = total_cycles as f64;
            let a_dens = 0.5 * (total_action / denom);
            let w_loop = (total_wilson / denom).clamp(-1.0, 1.0);
            let h_dens = (1.0 - w_loop).max(0.0);
            let comm_norm = total_commutator / denom;
            (a_dens, w_loop, h_dens, comm_norm)
        } else {
            (0.0, 1.0, 0.0, 0.0)
        };

        engine.metrics = YangMillsMetrics {
            action_density,
            wilson_loop,
            holonomy_density,
            non_abelian_commutator_norm: commutator_norm,
            active_triangles: total_cycles,
        };
        engine.currents = currents;

        (action_density, currents)
    }

    fn assert_ym_step_bits(
        eng_new: &mut YangMillsGaugeEngine,
        eng_old: &mut YangMillsGaugeEngine,
        prices: &[f64],
        case_id: usize,
    ) {
        let (act_new, cur_new) = eng_new.update_and_calculate_curvature(prices);
        let (act_old, cur_old) = update_and_calculate_curvature_antiguo(eng_old, prices);
        assert_eq!(
            act_new.to_bits(),
            act_old.to_bits(),
            "case {case_id}: action bits differ"
        );
        for (idx, (&cn, &co)) in cur_new.iter().zip(cur_old.iter()).enumerate() {
            assert_eq!(
                cn.to_bits(),
                co.to_bits(),
                "case {case_id}: current[{idx}] bits differ"
            );
        }
        let mn = eng_new.current_metrics();
        let mo = eng_old.current_metrics();
        assert_eq!(
            mn.action_density.to_bits(),
            mo.action_density.to_bits(),
            "case {case_id}: metric action_density"
        );
        assert_eq!(
            mn.wilson_loop.to_bits(),
            mo.wilson_loop.to_bits(),
            "case {case_id}: metric wilson_loop"
        );
        assert_eq!(
            mn.holonomy_density.to_bits(),
            mo.holonomy_density.to_bits(),
            "case {case_id}: metric holonomy_density"
        );
        assert_eq!(
            mn.non_abelian_commutator_norm.to_bits(),
            mo.non_abelian_commutator_norm.to_bits(),
            "case {case_id}: metric commutator_norm"
        );
        assert_eq!(
            mn.active_triangles, mo.active_triangles,
            "case {case_id}: active_triangles"
        );
    }

    #[test]
    fn yang_mills_bit_exact_vs_antiguo_5200_casos_lcg_y_bordes() {
        let mut rng = Lcg(0x7A46_E115_BEEF_1337);
        let ns = [1usize, 2, 3, 24, 30];
        let mut n_slot = 0usize;

        let params_non_ab = YangMillsParams {
            adaptation_rate: 0.01,
            beta_min: 0.05,
            beta_max: 20.0,
            current_scale: 2.5,
            gauge_coupling_g: 0.35,
        };
        let params_abelian = YangMillsParams {
            gauge_coupling_g: 0.0,
            ..Default::default()
        };

        let mut eng_new = YangMillsGaugeEngine::new(30)
            .with_params(params_non_ab)
            .with_beta(0, 1, 1.35)
            .with_beta(1, 2, 0.72)
            .with_beta(5, 12, 1.8);
        let mut eng_old = eng_new.clone();

        let mut eng_ab_new = YangMillsGaugeEngine::new(30).with_params(params_abelian);
        let mut eng_ab_old = eng_ab_new.clone();

        let mut base_prices = [100.0_f64; MAX_GAUGE_ASSETS];
        for (idx, slot) in base_prices.iter_mut().enumerate() {
            *slot = 10.0 + (idx as f64) * 3.7;
        }
        let mut tick_prices = [0.0_f64; MAX_GAUGE_ASSETS];

        for case_id in 0..5_200usize {
            let n = ns[n_slot];
            n_slot += 1;
            if n_slot == ns.len() {
                n_slot = 0;
            }
            for (tick, base) in tick_prices.iter_mut().zip(base_prices.iter_mut()).take(n) {
                let u = rng.next_unit();
                if u < 0.04 {
                    *tick = 0.0;
                } else if u < 0.06 {
                    *tick = -0.0;
                } else if u < 0.08 {
                    *tick = -12.5;
                } else if u < 0.10 {
                    *tick = f64::NAN;
                } else if u < 0.11 {
                    *tick = f64::INFINITY;
                } else if u < 0.35 {
                    *tick = *base;
                } else {
                    let shock = (rng.next_unit() - 0.5) * 0.08;
                    *base = (*base * (1.0 + shock)).clamp(1e-4, 1e6);
                    *tick = *base;
                }
            }

            assert_ym_step_bits(&mut eng_new, &mut eng_old, &tick_prices[..n], case_id);
            assert_ym_step_bits(
                &mut eng_ab_new,
                &mut eng_ab_old,
                &tick_prices[..n],
                10_000 + case_id,
            );
        }

        let edges: [&[f64]; 6] = [
            &[100.0],
            &[100.0, 50.0],
            &[0.0, 0.0, 0.0],
            &[-1.0, -2.0, -3.0],
            &[f64::NAN, 50.0, 25.0],
            &[1e-300, 1e300, 50.0, 25.0],
        ];
        for (edge_idx, &edge_prices) in edges.iter().enumerate() {
            assert_ym_step_bits(&mut eng_new, &mut eng_old, edge_prices, 20_000 + edge_idx);
        }

        for (r, (rn, ro)) in eng_new
            .beta_matrix
            .iter()
            .zip(eng_old.beta_matrix.iter())
            .enumerate()
        {
            for (c, (&bn, &bo)) in rn.iter().zip(ro.iter()).enumerate() {
                assert_eq!(bn.to_bits(), bo.to_bits(), "beta[{r}][{c}] bits differ");
            }
        }
    }
}

#[cfg(test)]
mod tensor2_tests {
    use super::*;

    // TENSOR2: version anterior (BASE) de evaluate_for_coin,
    // copiada verbatim salvo `self` -> `engine`.
    fn evaluate_for_coin_antiguo(
        engine: &YangMillsGaugeEngine,
        coin_id: usize,
        symbol: &str,
    ) -> f64 {
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        let cid_opt = Some(coin_id);
        let r = match engine.registry.as_ref() {
            Some(reg) => reg,
            None => return 0.0,
        };

        let current = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "yang_mills_current",
                "YangMillsGaugeEngine",
            )
            .map(|p| p.get_value())
            .unwrap_or(0.0);

        if !current.is_finite() {
            return 0.0;
        }

        current.clamp(-1.0, 1.0)
    }

    fn pool() -> Vec<f64> {
        vec![
            0.0,
            -0.0,
            1e-12,
            -1e-12,
            1e-9,
            -1e-9,
            2e-9,
            -2e-9,
            1e-6,
            -1e-6,
            0.25,
            -0.25,
            0.49,
            0.5,
            0.51,
            0.99,
            1.0,
            -1.0,
            1.5,
            -1.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]
    }

    fn escribir_en_ambito(
        reg: &OmniscientRegistry,
        sym: &str,
        cid: usize,
        clave: &str,
        val: f64,
        modo: u64,
    ) {
        if sym.is_empty() {
            match modo % 3 {
                0 => reg.set_for_coin(cid, clave, val),
                1 => reg.set(clave, val),
                _ => {}
            }
        } else {
            match modo % 4 {
                0 => reg.set_scoped(sym, clave, val),
                1 => reg.set_for_coin(cid, clave, val),
                2 => reg.set(clave, val),
                _ => {}
            }
        }
    }

    #[test]
    fn t2_yang_mills_voto_y_operable_bit_a_bit_2324_casos() {
        let mut state: u64 = 0x517C_C1B7_2722_0A95;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let vals = pool();
        let n_assets_pool = [0usize, 1, 2, 3, 30];
        let sym = "TENSOR2YMUSDT";
        let cid = 9usize;

        for caso in 0..2200usize {
            let reg = Arc::new(OmniscientRegistry::new());
            let m0 = next();
            let m1 = next();
            let m2 = next();
            escribir_en_ambito(
                &reg,
                sym,
                cid,
                "yang_mills_current",
                vals[(next() as usize) % vals.len()],
                m0,
            );
            escribir_en_ambito(
                &reg,
                sym,
                cid,
                "yang_mills_current_absent",
                vals[(next() as usize) % vals.len()],
                m1,
            );
            escribir_en_ambito(
                &reg,
                sym,
                cid,
                "yang_mills_active_triangles",
                vals[(next() as usize) % vals.len()],
                m2,
            );
            let mut engine = YangMillsGaugeEngine::new(30);
            engine.num_assets = n_assets_pool[(next() as usize) % n_assets_pool.len()];
            assert!(engine.init(reg).is_ok());

            let (voto, operable) = engine.evaluate_operable_for_coin(cid, sym);
            let voto_viejo = evaluate_for_coin_antiguo(&engine, cid, sym);
            let operable_esperado = voto_viejo.is_finite()
                && (voto_viejo.abs() > 1e-9 || engine.is_operable_for_coin(cid, sym));
            assert_eq!(
                voto.to_bits(),
                voto_viejo.to_bits(),
                "caso {caso}: voto={voto} viejo={voto_viejo}"
            );
            assert_eq!(
                engine.evaluate_for_coin(cid, sym).to_bits(),
                voto_viejo.to_bits(),
                "caso {caso}: evaluate_for_coin"
            );
            assert_eq!(
                operable, operable_esperado,
                "caso {caso}: operable={operable} esperado={operable_esperado}"
            );
        }

        // Simbolo vacio (conserva coin_id + fallback global)
        for i in 0..120usize {
            let reg = Arc::new(OmniscientRegistry::new());
            let c_test = if i % 2 == 0 { 0 } else { 4 };
            let m0 = next();
            let m1 = next();
            let m2 = next();
            escribir_en_ambito(
                &reg,
                "",
                c_test,
                "yang_mills_current",
                vals[(next() as usize) % vals.len()],
                m0,
            );
            escribir_en_ambito(
                &reg,
                "",
                c_test,
                "yang_mills_current_absent",
                vals[(next() as usize) % vals.len()],
                m1,
            );
            escribir_en_ambito(
                &reg,
                "",
                c_test,
                "yang_mills_active_triangles",
                vals[(next() as usize) % vals.len()],
                m2,
            );
            let mut engine = YangMillsGaugeEngine::new(30);
            engine.num_assets = n_assets_pool[i % n_assets_pool.len()];
            assert!(engine.init(reg).is_ok());

            let (v, o) = engine.evaluate_operable_for_coin(c_test, "");
            let vv = evaluate_for_coin_antiguo(&engine, c_test, "");
            assert_eq!(v.to_bits(), vv.to_bits(), "sin sym caso {i}");
            assert_eq!(
                engine.evaluate_for_coin(c_test, "").to_bits(),
                vv.to_bits(),
                "sin sym evaluate_for_coin {i}"
            );
            assert_eq!(
                o,
                vv.is_finite() && (vv.abs() > 1e-9 || engine.is_operable_for_coin(c_test, "")),
                "sin sym op {i}"
            );
        }

        // Registro ausente
        for n_assets in [2usize, 30usize] {
            let mut engine_sin_reg = YangMillsGaugeEngine::new(30);
            engine_sin_reg.num_assets = n_assets;
            for (cid_t, sym_t) in [(0usize, ""), (9usize, sym)] {
                let (v, o) = engine_sin_reg.evaluate_operable_for_coin(cid_t, sym_t);
                assert_eq!(
                    v.to_bits(),
                    evaluate_for_coin_antiguo(&engine_sin_reg, cid_t, sym_t).to_bits()
                );
                assert!(!o);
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
        engine: &YangMillsGaugeEngine,
        coin_id: usize,
        symbol: &str,
    ) -> f64 {
        evaluate_operable_for_coin_antiguo(engine, coin_id, symbol).0
    }
    fn evaluate_operable_for_coin_antiguo(
        engine: &YangMillsGaugeEngine,
        coin_id: usize,
        symbol: &str,
    ) -> (f64, bool) {
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        // R6-C11 / OLA Ω42: Preservar el ámbito por coin_id independientemente de si symbol está vacío,
        // evitando que caiga al ámbito global ("") sujeto a condición de carrera del último escritor.
        let cid_opt = Some(coin_id);
        let r = match engine.registry.as_ref() {
            Some(reg) => reg,
            None => return (0.0, false),
        };

        let current_opt = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "yang_mills_current",
                "YangMillsGaugeEngine",
            )
            .map(|p| p.get_value());

        let current = match current_opt {
            Some(v) if v.is_finite() => v,
            _ => return (0.0, false),
        };

        // Corriente gauge restauradora J_i:
        // Si J_i > 0, fuerza restauradora alcista; si J_i < 0, fuerza bajista.
        let voto = current.clamp(-1.0, 1.0);
        if voto.abs() > 1e-9 {
            return (voto, true);
        }

        // G8-OMEGA-05 / LG8-145-01: En producción `engine.num_assets` se inicializa a la capacidad (30);
        // exigir `active_triangles >= 1.0` garantiza que en replay monoactivo o con < 3 precios
        // frescos (donde active_triangles == 0.0) Yang-Mills se declare inoperable y no diluya.
        if engine.num_assets < 3 {
            return (voto, false);
        }

        let absent = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "yang_mills_current_absent",
                "YangMillsGaugeEngine",
            )
            .map(|p| p.get_value())
            .unwrap_or(0.0)
            > 0.5;
        if absent {
            return (voto, false);
        }

        let active_triangles = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "yang_mills_active_triangles",
                "YangMillsGaugeEngine",
            )
            .map(|p| p.get_value())
            .unwrap_or(0.0);

        (voto, active_triangles >= 1.0)
    }
    fn is_operable_for_coin_antiguo(
        engine: &YangMillsGaugeEngine,
        coin_id: usize,
        symbol: &str,
    ) -> bool {
        let sym_opt = if symbol.is_empty() {
            None
        } else {
            Some(symbol)
        };
        let cid_opt = Some(coin_id);
        let r = match engine.registry.as_ref() {
            Some(reg) => reg,
            None => return false,
        };
        let absent = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "yang_mills_current_absent",
                "YangMillsGaugeEngine",
            )
            .map(|p| p.get_value())
            .unwrap_or(0.0)
            > 0.5;
        if absent {
            return false;
        }
        let active_triangles = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "yang_mills_active_triangles",
                "YangMillsGaugeEngine",
            )
            .map(|p| p.get_value())
            .unwrap_or(0.0);
        let has_current = r
            .get_scoped_parameter(
                sym_opt,
                cid_opt,
                "yang_mills_current",
                "YangMillsGaugeEngine",
            )
            .map(|p| p.get_value())
            .filter(|v| v.is_finite())
            .is_some();
        engine.num_assets >= 3 && has_current && active_triangles >= 1.0
    }
    #[test]
    fn tensor3_secuencia_bit_a_bit() {
        let registry = Arc::new(OmniscientRegistry::new());
        let mut engine = YangMillsGaugeEngine::new(30);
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

        let paso = |engine: &YangMillsGaugeEngine| {
            for &(cid, sym) in MONEDAS {
                let (v_nuevo, op_nuevo) = engine.evaluate_operable_for_coin(cid, sym);
                let (v_viejo, op_viejo) = evaluate_operable_for_coin_antiguo(engine, cid, sym);
                assert_eq!(
                    v_nuevo.to_bits(),
                    v_viejo.to_bits(),
                    "eval_op v cid={cid} sym={sym:?}"
                );
                assert_eq!(op_nuevo, op_viejo, "eval_op op cid={cid} sym={sym:?}");
                assert_eq!(
                    engine.evaluate_for_coin(cid, sym).to_bits(),
                    evaluate_for_coin_antiguo(engine, cid, sym).to_bits(),
                    "eval cid={cid} sym={sym:?}"
                );
                assert_eq!(
                    engine.is_operable_for_coin(cid, sym),
                    is_operable_for_coin_antiguo(engine, cid, sym),
                    "is_op cid={cid} sym={sym:?}"
                );
            }
        };

        // Arranque en frio, registro vacio.
        paso(&engine);

        // current=0.0 periodico ejercita la rama de triangulos. modo 0 permite escritura global; modo 1 no.
        // ambito 0: global (solo modo 0), 1: scoped BTCUSDT, 2: coin 3.
        const CLAVES: &[(&str, u8)] = &[
            ("yang_mills_current", 0),
            ("yang_mills_current_absent", 0),
            ("yang_mills_active_triangles", 1),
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
