//! 🌊 DESCOMPOSICIÓN DE HELMHOLTZ-HODGE SOBRE FLUJOS CONTINUOS DE LIQUIDEZ L2/L3 (OLA Ω37)
//!
//! ## Fundamento Físico y Matemático
//!
//! En un universo continuo multivariante con $N$ activos, el flujo neto de liquidez,
//! desequilibrio de órdenes (OFI) y volumen delta acumulado (CVD) define una 1-forma
//! antisimétrica continua $F \in \mathbb{R}^{N \times N}$ ($F_{ij} = -F_{ji}$).
//!
//! Por el **Teorema de Descomposición Ortogonal de Helmholtz-Hodge** sobre grafos (Jiang et al., 2011),
//! todo campo de flujo sobre el grafo completo $K_N$ se descompone de forma canónica y única en:
//!   $$F = \nabla \phi + \nabla \times \mathbf{A}$$
//!
//! donde:
//! 1. **Componente de Potencial / Gradiente ($\nabla \phi$)**:
//!    - Representa la cascada jerárquica dirigida de liquidez (flujo conservativo).
//!    - El potencial escalar $\phi_i$ mide la presión intrínseca de liderazgo del activo $i$.
//!    - Si $\text{div}_i = \sum_{j} F_{ij}$ es la divergencia en el nodo $i$, sobre $K_N$ con
//!      condición de gauge $\sum \phi_i = 0$, la solución exacta analítica es:
//!      $$\phi_i = \frac{\text{div}_i}{N}$$
//!    - La energía de Dirichlet del gradiente satisface:
//!      $$\|\nabla \phi\|^2 = \frac{1}{N} \sum_{i=1}^N \text{div}_i^2$$
//! 2. **Componente Solenoidal / Rotacional ($\nabla \times \mathbf{A}$)**:
//!    - Representa la circulación cíclica cerrada de liquidez (vórtices de volumen, cámaras de eco, arbitraje cíclico).
//!    - Satisface divergencia nula: $\nabla \cdot (\nabla \times \mathbf{A}) \equiv 0$.
//!    - El flujo rotacional residual es:
//!      $$(\nabla \times \mathbf{A})_{ij} = F_{ij} - (\phi_i - \phi_j)$$
//! 3. **Índice de Vorticidad de Flujo (`curl_share`)**:
//!    $$\text{curl\_share} = 1 - \frac{\|\nabla \phi\|^2}{\|F\|^2} \in [0, 1]$$
//!    - $\text{curl\_share} \to 0$: Cascada transitiva pura (régimen direccional / expansión de tendencia).
//!    - $\text{curl\_share} \to 1$: Vórtice cerrado puro (régimen de reversión / arbitraje / rotación de liquidez).
//!
//! ## Propiedades de Rendimiento HFT
//! - Cero asignaciones en heap para $N \le 16$ activos.
//! - Complejidad temporal $\mathcal{O}(N^2)$ en nanosegundos (< 50 ns en CPU).

use std::f64;

pub const MAX_HODGE_ASSETS: usize = 32;

/// Resultado de la descomposición ortogonal de Helmholtz-Hodge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HodgeDecompositionResult {
    /// Fracción de rotacional / circulación cíclica $\in [0, 1]$
    pub curl_share: f64,
    /// Energía total del flujo $\|F\|^2$
    pub total_energy: f64,
    /// Energía del componente de gradiente $\|\nabla \phi\|^2$
    pub gradient_energy: f64,
    /// Energía del componente rotacional $\|\nabla \times \mathbf{A}\|^2$
    pub curl_energy: f64,
    /// Número de nodos válidos analizados
    pub num_nodes: usize,
}

/// 🌊 OLA Ω122: Parámetros desacoplados y configurables para la descomposición de Helmholtz-Hodge
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HelmholtzHodgeParams {
    /// Sensibilidad de escala para el argumento tanh en los retornos cruzados L2/L3 (default: 100.0)
    pub return_sensitivity: f64,
    /// Umbral mínimo de energía de flujo para considerar el grafo activo (default: 1e-15)
    pub min_flow_energy_threshold: f64,
}

impl Default for HelmholtzHodgeParams {
    fn default() -> Self {
        Self {
            return_sensitivity: 100.0,
            min_flow_energy_threshold: 1e-15,
        }
    }
}

impl HelmholtzHodgeParams {
    pub fn validate(&self) -> Result<(), String> {
        if !self.return_sensitivity.is_finite()
            || !(1.0..=10000.0).contains(&self.return_sensitivity)
        {
            return Err(format!(
                "Invalid return_sensitivity: {}",
                self.return_sensitivity
            ));
        }
        if !self.min_flow_energy_threshold.is_finite()
            || self.min_flow_energy_threshold < 0.0
            || self.min_flow_energy_threshold > 1e-3
        {
            return Err(format!(
                "Invalid min_flow_energy_threshold: {}",
                self.min_flow_energy_threshold
            ));
        }
        Ok(())
    }
}

/// Motor de descomposición de Helmholtz-Hodge sobre flujos de liquidez multiactivo.
#[derive(Debug, Clone)]
pub struct HelmholtzHodgeFlowEngine {
    /// Número de activos en la red (≤ MAX_HODGE_ASSETS)
    pub num_assets: usize,
    /// OLA Ω122: Parámetros desacoplados y configurables
    pub params: HelmholtzHodgeParams,
}

impl Default for HelmholtzHodgeFlowEngine {
    fn default() -> Self {
        Self::new(MAX_HODGE_ASSETS)
    }
}

impl HelmholtzHodgeFlowEngine {
    /// Crea un nuevo motor para $N$ activos.
    pub fn new(num_assets: usize) -> Self {
        Self {
            num_assets: num_assets.clamp(3, MAX_HODGE_ASSETS),
            params: HelmholtzHodgeParams::default(),
        }
    }

    /// OLA Ω122: Constructor con parámetros específicos
    pub fn with_params(mut self, params: HelmholtzHodgeParams) -> Self {
        if params.validate().is_ok() {
            self.params = params;
        }
        self
    }

    /// OLA Ω122: Actualización dinámica de parámetros
    pub fn update_params(&mut self, params: HelmholtzHodgeParams) {
        if params.validate().is_ok() {
            self.params = params;
        }
    }

    /// Descompone una matriz antisimétrica de flujo $F_{ij}$ de dimensiones $N \times N$.
    ///
    /// # Entradas
    /// `flow`: Matriz $N \times N$. Si no es perfectamente antisimétrica, se proyecta a la parte antisimétrica
    /// $F_{ij} = \frac{1}{2}(F_{ij} - F_{ji})$.
    ///
    /// # Retorno
    /// - `Some(HodgeDecompositionResult)` si el flujo es válido, conexo y no nulo.
    /// - `None` si $N < 3$, energía nula, o presencia de valores no finitos (NaN / Inf).
    pub fn decompose(
        &self,
        flow: &[[f64; MAX_HODGE_ASSETS]],
        active_n: usize,
    ) -> Option<(HodgeDecompositionResult, [f64; MAX_HODGE_ASSETS])> {
        let n = active_n.min(self.num_assets);
        if n < 3 {
            return None;
        }

        let mut div = [0.0_f64; MAX_HODGE_ASSETS];
        let mut total_energy = 0.0_f64;
        let mut node_has_flow = [false; MAX_HODGE_ASSETS];
        let mut non_isolated_nodes = 0usize;

        // Cómputo de la parte antisimétrica y divergencias en una sola pasada triangular
        for i in 0..n {
            for j in (i + 1)..n {
                let a = flow[i][j];
                let b = flow[j][i];
                if !a.is_finite() || !b.is_finite() {
                    return None;
                }
                // Proyección antisimétrica pura F_{ij} = (a - b) / 2
                let fij = 0.5 * (a - b);
                if fij.abs() > 1e-15 {
                    let fij_sq = fij * fij;
                    total_energy += fij_sq;

                    div[i] += fij;
                    div[j] -= fij;
                    node_has_flow[i] = true;
                    node_has_flow[j] = true;
                }
            }
        }

        for has_flow in node_has_flow.iter().take(n) {
            if *has_flow {
                non_isolated_nodes += 1;
            }
        }

        let min_energy = self.params.min_flow_energy_threshold.max(1e-15);
        if total_energy <= min_energy || !total_energy.is_finite() || non_isolated_nodes < 3 {
            return None; // Flujo simétrico o nulo, o menos de 3 nodos activos con flujo dirigido
        }

        // R7-R3-A-1: En el grafo completo inducido K_r por los r nodos no aislados con flujo real,
        // el potencial es phi_i = div_i / r. Normalizar por n (con padding de nodos mudos)
        // dividía div_i por 30 en lugar de r, fabricando un suelo artificial de curl_share >= 1 - r/30.
        let r_f64 = non_isolated_nodes as f64;
        let mut potentials = [0.0_f64; MAX_HODGE_ASSETS];
        let mut sum_div_sq = 0.0_f64;

        for i in 0..n {
            if node_has_flow[i] {
                potentials[i] = div[i] / r_f64;
                sum_div_sq += div[i] * div[i];
            } else {
                potentials[i] = 0.0;
            }
        }

        // Teorema analítico: la energía del gradiente ||∇phi||^2 sobre K_r es (1/r) * sum_{i in V_r}(div_i^2)
        let gradient_energy = sum_div_sq / r_f64;
        let curl_energy = (total_energy - gradient_energy).max(0.0);
        let curl_share = (1.0 - gradient_energy / total_energy).clamp(0.0, 1.0);

        let result = HodgeDecompositionResult {
            curl_share,
            total_energy,
            gradient_energy,
            curl_energy,
            num_nodes: non_isolated_nodes,
        };

        Some((result, potentials))
    }

    /// Construye una matriz de flujo cruzado a partir de vectores escalares locales (ej. OFI o CVD de cada moneda).
    /// Genera la 1-forma antisimétrica directa $F_{ij} = X_i - X_j$.
    ///
    /// Propiedad matemática fundamental: un flujo derivado de la diferencia de escalares locales
    /// es un gradiente potencial puro ($\nabla \phi$), por lo que su `curl_share` es idénticamente 0.0.
    pub fn build_gradient_flow_matrix(
        values: &[f64],
    ) -> Option<([[f64; MAX_HODGE_ASSETS]; MAX_HODGE_ASSETS], usize)> {
        let n = values.len().min(MAX_HODGE_ASSETS);
        if n < 3 {
            return None;
        }
        let mut matrix = [[0.0_f64; MAX_HODGE_ASSETS]; MAX_HODGE_ASSETS];
        for i in 0..n {
            let vi = values[i];
            if !vi.is_finite() {
                return None;
            }
            for j in 0..n {
                let vj = values[j];
                if !vj.is_finite() {
                    return None;
                }
                matrix[i][j] = vi - vj;
            }
        }
        Some((matrix, n))
    }

    /// Construye una matriz de flujo cíclico puro (3-ciclo ordenado A -> B -> C -> A).
    ///
    /// Propiedad matemática fundamental: un 3-ciclo cerrado tiene divergencia nula en todos los nodos
    /// ($\text{div}_i = 0$), por lo que su energía de gradiente es 0 y su `curl_share` es idénticamente 1.0.
    pub fn build_pure_vortex_matrix(
        magnitude: f64,
    ) -> ([[f64; MAX_HODGE_ASSETS]; MAX_HODGE_ASSETS], usize) {
        let mut matrix = [[0.0_f64; MAX_HODGE_ASSETS]; MAX_HODGE_ASSETS];
        let mag = if magnitude.is_finite() && magnitude > 0.0 {
            magnitude
        } else {
            1.0
        };
        // 0 -> 1 -> 2 -> 0
        matrix[0][1] = mag;
        matrix[1][0] = -mag;
        matrix[1][2] = mag;
        matrix[2][1] = -mag;
        matrix[2][0] = mag;
        matrix[0][2] = -mag;
        (matrix, 3)
    }

    /// OLA Ω122: Construye una matriz de flujo cruzado asimétrico con parámetros adaptativos de Helmholtz-Hodge
    pub fn build_cross_microstructure_flow_matrix_with_params(
        ofis: &[f64],
        returns: &[f64],
        params: &HelmholtzHodgeParams,
    ) -> Option<([[f64; MAX_HODGE_ASSETS]; MAX_HODGE_ASSETS], usize)> {
        let n = ofis.len().min(returns.len()).min(MAX_HODGE_ASSETS);
        if n < 3 {
            return None;
        }
        let ret_scale = if params.return_sensitivity.is_finite() && params.return_sensitivity > 0.0
        {
            params.return_sensitivity
        } else {
            100.0
        };
        let mut sigs = [0.0_f64; MAX_HODGE_ASSETS];
        let mut active_indices = [0usize; MAX_HODGE_ASSETS];
        let mut is_active = [false; MAX_HODGE_ASSETS];
        let mut n_active = 0usize;
        for (idx, ((&ofi, &ret), sig)) in ofis
            .iter()
            .zip(returns.iter())
            .zip(sigs.iter_mut())
            .take(n)
            .enumerate()
        {
            if !ofi.is_finite() || !ret.is_finite() {
                return None;
            }
            let s = (ret * ret_scale).tanh();
            *sig = s;
            if ofi.to_bits() != 0 || s.to_bits() != 0 {
                active_indices[n_active] = idx;
                is_active[idx] = true;
                n_active += 1;
            }
        }
        let mut matrix = [[0.0_f64; MAX_HODGE_ASSETS]; MAX_HODGE_ASSETS];
        if n_active == 0 {
            return Some((matrix, n));
        }
        for &i in &active_indices[..n_active] {
            let ofi_i = ofis[i];
            let sig_i = sigs[i];
            for (j, (&ofi_j, &sig_j)) in ofis.iter().zip(sigs.iter()).take(n).enumerate() {
                if i == j || (is_active[j] && j < i) {
                    continue;
                }
                matrix[i][j] = 0.5 * (ofi_i * sig_j - ofi_j * sig_i);
                matrix[j][i] = 0.5 * (ofi_j * sig_i - ofi_i * sig_j);
            }
        }
        Some((matrix, n))
    }

    /// Construye una matriz de flujo cruzado asimétrico a partir de desequilibrios de órdenes (OFI)
    /// y retornos de precio instantáneos de cada activo con parámetros por defecto.
    ///
    /// El flujo neto dirigido entre el activo i y el activo j se modela como:
    ///   F_{ij} = 0.5 * (OFI_i * tanh(ret_j * sensitivity) - OFI_j * tanh(ret_i * sensitivity))
    ///
    /// Esta construcción es estrictamente antisimétrica (F_{ji} = -F_{ij}), nula en la diagonal (F_{ii} = 0),
    /// y captura la interacción cruzada L2/L3: cuando la presión de liquidez en i induce movimiento en j
    /// de forma dislocada respecto a la reacción de i ante j, surge un rotacional genuino de Helmholtz-Hodge (curl_share > 0).
    #[inline]
    pub fn build_cross_microstructure_flow_matrix(
        ofis: &[f64],
        returns: &[f64],
    ) -> Option<([[f64; MAX_HODGE_ASSETS]; MAX_HODGE_ASSETS], usize)> {
        Self::build_cross_microstructure_flow_matrix_with_params(
            ofis,
            returns,
            &HelmholtzHodgeParams::default(),
        )
    }

    /// Ejecuta el análisis unificado de flujo cruzado multiactivo a partir de OFIs y retornos instantáneos.
    pub fn analyze_cross_market(
        &self,
        ofis: &[f64],
        returns: &[f64],
    ) -> Option<CrossMarketHodgeReport> {
        let n = ofis.len().min(returns.len()).min(MAX_HODGE_ASSETS);
        if n < 3 {
            return None;
        }
        let active_limit = n.min(self.num_assets);
        let mut potential_active_nodes = 0usize;
        for (idx, (&ofi, &ret)) in ofis.iter().zip(returns.iter()).take(n).enumerate() {
            if !ofi.is_finite() || !ret.is_finite() {
                return None;
            }
            if idx < active_limit && (ofi != 0.0 || ret != 0.0) {
                potential_active_nodes += 1;
            }
        }
        if potential_active_nodes < 3 {
            return None;
        }
        let (flow_matrix, active_n) =
            Self::build_cross_microstructure_flow_matrix_with_params(ofis, returns, &self.params)?;
        let (decomp, potentials) = self.decompose(&flow_matrix, active_n)?;

        let mut leader_idx = 0usize;
        let mut laggard_idx = 0usize;
        let mut max_pot = f64::NEG_INFINITY;
        let mut min_pot = f64::INFINITY;

        for (i, &p) in potentials.iter().enumerate().take(active_n) {
            if p > max_pot {
                max_pot = p;
                leader_idx = i;
            }
            if p < min_pot {
                min_pot = p;
                laggard_idx = i;
            }
        }

        let regime = if decomp.curl_share < 0.25 {
            HodgeRegime::ConservativeGradient
        } else if decomp.curl_share > 0.65 {
            HodgeRegime::VortexManipulative
        } else {
            HodgeRegime::MixedTurbulent
        };

        let should_veto = decomp.curl_share > 0.65;

        Some(CrossMarketHodgeReport {
            decomposition: decomp,
            regime,
            leadership_potentials: potentials,
            leader_asset_idx: leader_idx,
            laggard_asset_idx: laggard_idx,
            should_veto_directional_trades: should_veto,
        })
    }
}

/// Clasificación del régimen físico de flujo de Helmholtz-Hodge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HodgeRegime {
    /// Cascada direccional de liquidez: curl_share < 0.25 (Alpha direccional macro puro).
    ConservativeGradient,
    /// Transición mixta con turbulencia moderada: 0.25 <= curl_share <= 0.65.
    MixedTurbulent,
    /// Vórtice manipulativo / spoofing / arbitraje cerrado: curl_share > 0.65 (Veto a señales tendenciales).
    VortexManipulative,
}

/// Diagnóstico completo de flujo cruzado de mercado.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossMarketHodgeReport {
    /// Resultado de la descomposición ortogonal de energías.
    pub decomposition: HodgeDecompositionResult,
    /// Régimen físico del flujo de mercado.
    pub regime: HodgeRegime,
    /// Vector de potencial escalar de liderazgo por activo phi_i.
    pub leadership_potentials: [f64; MAX_HODGE_ASSETS],
    /// Activo con mayor potencial de liderazgo (atractor de liquidez).
    pub leader_asset_idx: usize,
    /// Activo con menor potencial (fuente neta / drenador de liquidez).
    pub laggard_asset_idx: usize,
    /// Veto direccional activado ante dominancia de vórtice.
    pub should_veto_directional_trades: bool,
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

        fn next_unit_signed(&mut self) -> f64 {
            let bits = (self.next_u64() >> 11) as f64;
            (bits / 9_007_199_254_740_992.0) * 2.0 - 1.0
        }
    }

    fn build_cross_microstructure_flow_matrix_with_params_antiguo(
        ofis: &[f64],
        returns: &[f64],
        params: &HelmholtzHodgeParams,
    ) -> Option<([[f64; MAX_HODGE_ASSETS]; MAX_HODGE_ASSETS], usize)> {
        let n = ofis.len().min(returns.len()).min(MAX_HODGE_ASSETS);
        if n < 3 {
            return None;
        }
        let ret_scale = if params.return_sensitivity.is_finite() && params.return_sensitivity > 0.0
        {
            params.return_sensitivity
        } else {
            100.0
        };
        let mut matrix = [[0.0_f64; MAX_HODGE_ASSETS]; MAX_HODGE_ASSETS];
        for i in 0..n {
            let ofi_i = ofis[i];
            let ret_i = returns[i];
            if !ofi_i.is_finite() || !ret_i.is_finite() {
                return None;
            }
            let sig_i = (ret_i * ret_scale).tanh();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let ofi_j = ofis[j];
                let ret_j = returns[j];
                if !ofi_j.is_finite() || !ret_j.is_finite() {
                    return None;
                }
                let sig_j = (ret_j * ret_scale).tanh();
                matrix[i][j] = 0.5 * (ofi_i * sig_j - ofi_j * sig_i);
            }
        }
        Some((matrix, n))
    }

    fn analyze_cross_market_antiguo(
        engine: &HelmholtzHodgeFlowEngine,
        ofis: &[f64],
        returns: &[f64],
    ) -> Option<CrossMarketHodgeReport> {
        let (flow_matrix, active_n) = build_cross_microstructure_flow_matrix_with_params_antiguo(
            ofis,
            returns,
            &engine.params,
        )?;
        let (decomp, potentials) = engine.decompose(&flow_matrix, active_n)?;

        let mut leader_idx = 0usize;
        let mut laggard_idx = 0usize;
        let mut max_pot = f64::NEG_INFINITY;
        let mut min_pot = f64::INFINITY;

        for (i, &p) in potentials.iter().enumerate().take(active_n) {
            if p > max_pot {
                max_pot = p;
                leader_idx = i;
            }
            if p < min_pot {
                min_pot = p;
                laggard_idx = i;
            }
        }

        let regime = if decomp.curl_share < 0.25 {
            HodgeRegime::ConservativeGradient
        } else if decomp.curl_share > 0.65 {
            HodgeRegime::VortexManipulative
        } else {
            HodgeRegime::MixedTurbulent
        };

        let should_veto = decomp.curl_share > 0.65;

        Some(CrossMarketHodgeReport {
            decomposition: decomp,
            regime,
            leadership_potentials: potentials,
            leader_asset_idx: leader_idx,
            laggard_asset_idx: laggard_idx,
            should_veto_directional_trades: should_veto,
        })
    }

    fn assert_cross_flow_equivalence_bits(
        engine: &HelmholtzHodgeFlowEngine,
        ofis: &[f64],
        returns: &[f64],
        params: &HelmholtzHodgeParams,
        case_id: usize,
    ) {
        let got = HelmholtzHodgeFlowEngine::build_cross_microstructure_flow_matrix_with_params(
            ofis, returns, params,
        );
        let exp = build_cross_microstructure_flow_matrix_with_params_antiguo(ofis, returns, params);
        match (got, exp) {
            (None, None) => {}
            (Some((mat_new, n_new)), Some((mat_old, n_old))) => {
                assert_eq!(n_new, n_old, "case {case_id}: n mismatch");
                for (r, (row_new, row_old)) in mat_new.iter().zip(mat_old.iter()).enumerate() {
                    for (c, (val_new, val_old)) in row_new.iter().zip(row_old.iter()).enumerate() {
                        assert_eq!(
                            val_new.to_bits(),
                            val_old.to_bits(),
                            "case {case_id}: matrix[{r}][{c}] bits differ"
                        );
                    }
                }
            }
            _ => panic!("case {case_id}: Some/None mismatch"),
        }

        let rep_new = engine.analyze_cross_market(ofis, returns);
        let rep_old = analyze_cross_market_antiguo(engine, ofis, returns);
        match (rep_new, rep_old) {
            (None, None) => {}
            (Some(rn), Some(ro)) => {
                assert_eq!(
                    rn.decomposition.curl_share.to_bits(),
                    ro.decomposition.curl_share.to_bits(),
                    "case {case_id}: curl_share bits differ"
                );
                assert_eq!(
                    rn.decomposition.total_energy.to_bits(),
                    ro.decomposition.total_energy.to_bits(),
                    "case {case_id}: total_energy bits differ"
                );
                assert_eq!(
                    rn.decomposition.gradient_energy.to_bits(),
                    ro.decomposition.gradient_energy.to_bits(),
                    "case {case_id}: gradient_energy bits differ"
                );
                assert_eq!(
                    rn.decomposition.curl_energy.to_bits(),
                    ro.decomposition.curl_energy.to_bits(),
                    "case {case_id}: curl_energy bits differ"
                );
                assert_eq!(rn.decomposition.num_nodes, ro.decomposition.num_nodes);
                assert_eq!(rn.regime, ro.regime);
                assert_eq!(rn.leader_asset_idx, ro.leader_asset_idx);
                assert_eq!(rn.laggard_asset_idx, ro.laggard_asset_idx);
                assert_eq!(
                    rn.should_veto_directional_trades,
                    ro.should_veto_directional_trades
                );
                for (idx, (pn, po)) in rn
                    .leadership_potentials
                    .iter()
                    .zip(ro.leadership_potentials.iter())
                    .enumerate()
                {
                    assert_eq!(
                        pn.to_bits(),
                        po.to_bits(),
                        "case {case_id}: potential[{idx}] bits differ"
                    );
                }
            }
            _ => panic!("case {case_id}: analyze_cross_market Some/None mismatch"),
        }
    }

    #[test]
    fn hodge_bit_exact_vs_antiguo_5200_casos_lcg_y_bordes() {
        let mut rng = Lcg(0x40D6_E001_CAFE_BABE);
        let ns = [1usize, 2, 3, 24, 30];
        let mut n_slot = 0usize;
        let mut ofis_buf = [0.0_f64; 32];
        let mut rets_buf = [0.0_f64; 32];

        for case_id in 0..5_200usize {
            let n = ns[n_slot];
            n_slot += 1;
            if n_slot == ns.len() {
                n_slot = 0;
            }
            let engine_assets = if (case_id >> 3) & 7 == 0 {
                4
            } else {
                MAX_HODGE_ASSETS
            };
            let ret_sens = match case_id & 3 {
                0 => 100.0,
                1 => 25.0,
                2 => 500.0,
                _ => -10.0,
            };
            let params = HelmholtzHodgeParams {
                return_sensitivity: ret_sens,
                min_flow_energy_threshold: 1e-15,
            };
            let engine = HelmholtzHodgeFlowEngine::new(engine_assets).with_params(params);

            let mode = case_id & 7;
            for idx in 0..n {
                let active_slot = match mode {
                    0 => false,
                    1 => idx == 0,
                    2 => idx == 0 || idx == n.saturating_sub(1),
                    3 => idx < 2,
                    _ => (rng.next_u64() & 3) != 0,
                };
                if active_slot {
                    ofis_buf[idx] = rng.next_unit_signed() * 50.0;
                    rets_buf[idx] = rng.next_unit_signed() * 0.02;
                } else {
                    ofis_buf[idx] = 0.0;
                    rets_buf[idx] = 0.0;
                }
            }

            assert_cross_flow_equivalence_bits(
                &engine,
                &ofis_buf[..n],
                &rets_buf[..n],
                &params,
                case_id,
            );
        }

        let default_engine = HelmholtzHodgeFlowEngine::new(MAX_HODGE_ASSETS);
        let default_params = HelmholtzHodgeParams::default();
        let edge_cases: [(&[f64], &[f64]); 7] = [
            (&[0.0], &[0.0]),
            (&[1.0, -1.0], &[0.01, -0.01]),
            (&[-0.0, 0.0, 0.0], &[0.0, -0.0, 0.0]),
            (&[-5.0, 0.0, 0.0], &[0.0, 0.0, 0.0]),
            (&[10.0, 0.0, 0.0], &[0.0, 0.01, 0.0]),
            (&[1.0, f64::NAN, 3.0, 4.0], &[0.01, 0.02, 0.03, 0.04]),
            (&[1e300, 1e300, -1e300, 0.0], &[1e-2, -1e-2, 1e-2, 0.0]),
        ];
        for (edge_idx, &(edge_ofi, edge_ret)) in edge_cases.iter().enumerate() {
            assert_cross_flow_equivalence_bits(
                &default_engine,
                edge_ofi,
                edge_ret,
                &default_params,
                5_200 + edge_idx,
            );
        }
    }
}
