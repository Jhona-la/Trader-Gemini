//! 🌌 ANÁLISIS TOPOLÓGICO DE DATOS (TDA) & NÚMEROS DE BETTI (< 200 ns zero-alloc) — OLA Ω220 (Átomo 4.3)
//!
//! # QUÉ
//! Motor analítico de persistencia homológica simplicial de dimensión 1 sobre nubes de puntos
//! microestructurales en ventanas deslizantes acotadas ($N=16$ puntos en $\mathbb{R}^3$: retorno logarítmico,
//! desbalance de flujo de órdenes OFI y spread/volatilidad instantánea).
//!
//! # POR QUÉ
//! Las métricas lineales y euclidianas no detectan la formación de ciclos algorítmicos cerrados,
//! patrones de spoofing rotacional o vacíos de liquidez (1-ciclos de Betti $\beta_1 > 0$).
//! Un vacío topológico es una cavidad en el manifold de mercado: cruzar una orden agresiva o pasiva
//! contra esa cavidad garantiza que el fill resbale al siguiente soporte distante, sufriendo slippage severo.
//!
//! # PARA QUÉ
//! Proveer a la compuerta adversarial pre-trade (`RedTeamPreTradeGate`) y al `OmniscientRegistry`:
//! 1. $\beta_0$: Componentes conexas (fragmentación de niveles).
//! 2. $\beta_1$: Número de 1-ciclos independientes (agujeros/vacíos topológicos).
//! 3. $H_{\text{TDA}}$: Entropía persistente normalizada de Shannon sobre el diagrama de persistencia.
//! 4. Indicador continuo de Vacío de Liquidez: $\text{VoidRisk} \in [0.0, 1.0]$.
//!
//! # CÓMO
//! - Representación en stack: Ring buffer fijo de 16 vectores tridimensionales $[x, y, z]$.
//! - Filtración de Vietoris-Rips discreta sobre 4 escalas de proximidad $\epsilon_k$.
//! - Detección ultra-rápida de componentes conexas $\beta_0$ mediante DSU (Disjoint-Set Union).
//! - Teorema de Euler-Poincaré para complejos 1D: $\beta_1 = |E| - |V| + \beta_0$.
//!   Equivalentemente, cada arista redundante que no unifica dos componentes conexas distintas
//!   engendra exactamente un ciclo fundamental independiente en el espacio de ciclos $H_1(G)$.
//! - Normalización y cálculo de entropía persistente sin ninguna reserva en el heap (zero-alloc).
//!
//! # CUÁNDO
//! Se evalúa en cada tick de mercado dentro de `process_tick_dual` en `GodEngineCore`.
//!
//! # DÓNDE
//! `crates/quantum-arena/src/topological_persistence.rs`.
//!
//! # QUIÉN
//! Antigravity (AGY) en Consejo de Seniors (Rol 8: Físico-Matemático de Manifolds & Rol 7: Silicio).

pub const TOPOLOGICAL_WINDOW_CAP: usize = 16;
pub const NUM_FILTRATION_SCALES: usize = 4;
const MAX_TOPOLOGICAL_PAIRS: usize = TOPOLOGICAL_WINDOW_CAP * (TOPOLOGICAL_WINDOW_CAP - 1) / 2;

type EdgeIdMatrix = [[u8; TOPOLOGICAL_WINDOW_CAP]; TOPOLOGICAL_WINDOW_CAP];
type EdgeIdTable = [EdgeIdMatrix; TOPOLOGICAL_WINDOW_CAP + 1];

/// Tabla precomputada en compilación de índices de arista `(i, j) -> pair_idx` para cada `n <= 16`.
const fn build_edge_id_table() -> EdgeIdTable {
    let mut table =
        [[[0u8; TOPOLOGICAL_WINDOW_CAP]; TOPOLOGICAL_WINDOW_CAP]; TOPOLOGICAL_WINDOW_CAP + 1];
    let mut n = 0usize;
    while n <= TOPOLOGICAL_WINDOW_CAP {
        let mut pair_idx = 0usize;
        let mut i = 0usize;
        while i < n {
            let mut j = i + 1;
            while j < n {
                table[n][i][j] = pair_idx as u8;
                pair_idx += 1;
                j += 1;
            }
            i += 1;
        }
        n += 1;
    }
    table
}

const EDGE_ID_TABLE: EdgeIdTable = build_edge_id_table();

/// Punto microestructural tridimensional normalizado en el espacio de fases continuo:
/// $[r_t, \text{OFI}_t, \sigma_t]$ donde:
/// - $x = r_t$: Retorno logarítmico escalado.
/// - $y = \text{OFI}_t$: Desbalance de flujo de órdenes $\in [-1.0, 1.0]$.
/// - $z = \sigma_t$: Spread relativo o volatilidad instantánea $\ge 0.0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroPoint3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl MicroPoint3D {
    #[inline(always)]
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self {
            x: if x.is_finite() { x.clamp(-10.0, 10.0) } else { 0.0 },
            y: if y.is_finite() { y.clamp(-1.0, 1.0) } else { 0.0 },
            z: if z.is_finite() && z >= 0.0 { z.min(10.0) } else { 0.0 },
        }
    }

    #[inline(always)]
    pub fn distance_sq(&self, other: &Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        dx * dx + dy * dy + dz * dz
    }
}

/// Métricas de persistencia homológica simplicial y riesgo topológico de vacío.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopologicalMetrics {
    /// 0-ésimo número de Betti (componentes conexas en escala intermedia).
    pub betti_0: f64,
    /// 1-ésimo número de Betti (número de 1-ciclos / agujeros topológicos).
    pub betti_1: f64,
    /// Entropía persistente normalizada de Shannon $H_{\text{TDA}} \in [0.0, 1.0]$.
    pub persistent_entropy: f64,
    /// Índice continuo de riesgo de vacío de liquidez $\text{VoidRisk} \in [0.0, 1.0]$.
    pub void_risk: f64,
}

impl Default for TopologicalMetrics {
    fn default() -> Self {
        Self {
            betti_0: 1.0,
            betti_1: 0.0,
            persistent_entropy: 0.0,
            void_risk: 0.0,
        }
    }
}

/// Estructura Disjoint-Set Union (DSU) en stack estático para 16 nodos con compresión de camino.
struct Dsu16 {
    parent: [u8; TOPOLOGICAL_WINDOW_CAP],
    rank: [u8; TOPOLOGICAL_WINDOW_CAP],
    count: usize,
}

impl Dsu16 {
    #[inline(always)]
    fn new(n: usize) -> Self {
        let mut parent = [0u8; TOPOLOGICAL_WINDOW_CAP];
        for i in 0..TOPOLOGICAL_WINDOW_CAP {
            parent[i] = i as u8;
        }
        Self {
            parent,
            rank: [0u8; TOPOLOGICAL_WINDOW_CAP],
            count: n,
        }
    }

    #[inline(always)]
    fn find(&mut self, mut i: u8) -> u8 {
        let mut root = i;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while i != root {
            let nxt = self.parent[i as usize];
            self.parent[i as usize] = root;
            i = nxt;
        }
        root
    }

    #[inline(always)]
    fn union(&mut self, i: u8, j: u8) -> bool {
        let root_i = self.find(i);
        let root_j = self.find(j);
        if root_i != root_j {
            if self.rank[root_i as usize] < self.rank[root_j as usize] {
                self.parent[root_i as usize] = root_j;
            } else if self.rank[root_i as usize] > self.rank[root_j as usize] {
                self.parent[root_j as usize] = root_i;
            } else {
                self.parent[root_j as usize] = root_i;
                self.rank[root_i as usize] = self.rank[root_i as usize].saturating_add(1);
            }
            self.count = self.count.saturating_sub(1);
            true
        } else {
            false
        }
    }
}

/// Base incremental en F_2 con proyección a cuerdas y reducción paralela por pivotes unitarios.
struct F2BoundaryBasis {
    chord_mask: [u64; 2],
    unit_basis: [u64; 2],
    active_mask: [u64; 2],
    basis: [[u64; 2]; MAX_TOPOLOGICAL_PAIRS],
    has_basis: [bool; MAX_TOPOLOGICAL_PAIRS],
    rank_b1: usize,
    num_pairs: usize,
}

impl F2BoundaryBasis {
    #[inline(always)]
    fn new(num_pairs: usize) -> Self {
        Self {
            chord_mask: [0u64; 2],
            unit_basis: [0u64; 2],
            active_mask: [0u64; 2],
            basis: [[0u64; 2]; MAX_TOPOLOGICAL_PAIRS],
            has_basis: [false; MAX_TOPOLOGICAL_PAIRS],
            rank_b1: 0,
            num_pairs,
        }
    }

    #[inline(always)]
    fn add_chord(&mut self, edge: usize) {
        self.chord_mask[(edge >> 6) & 1] |= 1u64 << (edge & 63);
    }

    #[inline(always)]
    fn refresh_active_mask(&mut self) {
        self.active_mask[0] = self.chord_mask[0] & !self.unit_basis[0];
        self.active_mask[1] = self.chord_mask[1] & !self.unit_basis[1];
    }

    #[inline(always)]
    fn insert_vector(&mut self, mut v: [u64; 2], z1: usize) -> bool {
        loop {
            let pivot = if v[0] != 0 {
                v[0].trailing_zeros() as usize
            } else if v[1] != 0 {
                64 + v[1].trailing_zeros() as usize
            } else {
                break;
            };
            if pivot >= self.num_pairs || pivot >= MAX_TOPOLOGICAL_PAIRS {
                break;
            }
            if self.has_basis[pivot] {
                v[0] = (v[0] ^ self.basis[pivot][0]) & !self.unit_basis[0];
                v[1] = (v[1] ^ self.basis[pivot][1]) & !self.unit_basis[1];
            } else {
                if (v[0].count_ones() + v[1].count_ones()) == 1 {
                    let pw = (pivot >> 6) & 1;
                    let pbit = 1u64 << (pivot & 63);
                    self.unit_basis[pw] |= pbit;
                    self.active_mask[pw] &= !pbit;
                }
                self.basis[pivot] = v;
                self.has_basis[pivot] = true;
                self.rank_b1 += 1;
                return self.rank_b1 >= z1;
            }
        }
        false
    }

    #[inline(always)]
    fn reduce_common_triangles(
        &mut self,
        row_i: &[u8; TOPOLOGICAL_WINDOW_CAP],
        row_j: &[u8; TOPOLOGICAL_WINDOW_CAP],
        e_ij: usize,
        mut common: u16,
        z1: usize,
    ) -> bool {
        let w_ij = (e_ij >> 6) & 1;
        let bit_ij = 1u64 << (e_ij & 63);
        while common != 0 {
            let m = common.trailing_zeros() as usize;
            common &= common - 1;

            let e_jm = row_j[m] as usize;
            let e_im = row_i[m] as usize;

            // Triángulo [i, j, m] activo en Vietoris-Rips: su frontera proyectada a cuerdas en F_2
            let mut v = [0u64; 2];
            v[w_ij] ^= bit_ij;
            v[(e_jm >> 6) & 1] ^= 1u64 << (e_jm & 63);
            v[(e_im >> 6) & 1] ^= 1u64 << (e_im & 63);
            v[0] &= self.active_mask[0];
            v[1] &= self.active_mask[1];
            if v[0] == 0 && v[1] == 0 {
                continue;
            }

            if self.insert_vector(v, z1) {
                return true;
            }
        }
        false
    }
}

/// Motor de Persistencia Topológica de Datos (TDA) en tiempo real zero-alloc.
#[derive(Debug, Clone)]
pub struct TopologicalPersistenceEngine {
    ring: [MicroPoint3D; TOPOLOGICAL_WINDOW_CAP],
    ring_dist: [[f64; TOPOLOGICAL_WINDOW_CAP]; TOPOLOGICAL_WINDOW_CAP],
    head: usize,
    len: usize,
    last_metrics: TopologicalMetrics,
}

impl Default for TopologicalPersistenceEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TopologicalPersistenceEngine {
    pub fn new() -> Self {
        Self {
            ring: [MicroPoint3D {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }; TOPOLOGICAL_WINDOW_CAP],
            ring_dist: [[0.0f64; TOPOLOGICAL_WINDOW_CAP]; TOPOLOGICAL_WINDOW_CAP],
            head: 0,
            len: 0,
            last_metrics: TopologicalMetrics::default(),
        }
    }

    /// Observa un nuevo punto microestructural $[x, y, z]$ y actualiza el análisis simplicial.
    pub fn observe(&mut self, x: f64, y: f64, z: f64) -> TopologicalMetrics {
        let pt = MicroPoint3D::new(x, y, z);
        let new_slot = self.head % TOPOLOGICAL_WINDOW_CAP;
        self.ring[new_slot] = pt;
        self.head = (new_slot + 1) % TOPOLOGICAL_WINDOW_CAP;
        if self.len < TOPOLOGICAL_WINDOW_CAP {
            self.len += 1;
        }

        // 1. Actualizar distancias incrementales del nuevo punto contra los n - 1 anteriores
        let n = self.len.min(TOPOLOGICAL_WINDOW_CAP);
        let start_idx = (self.head + TOPOLOGICAL_WINDOW_CAP - n) % TOPOLOGICAL_WINDOW_CAP;
        let mut slots = [0usize; TOPOLOGICAL_WINDOW_CAP];
        for (k, slot) in slots.iter_mut().take(n).enumerate() {
            let s = (start_idx + k) % TOPOLOGICAL_WINDOW_CAP;
            *slot = s;
            if k + 1 < n {
                self.ring_dist[s][new_slot] = self.ring[s].distance_sq(&pt);
            }
        }

        if n < 4 {
            return self.last_metrics;
        }

        // 2. Copiar matriz triangular de distancias al cuadrado en orden cronológico exacto
        // Máximo 16*15 / 2 = 120 pares
        let num_pairs = n * (n - 1) / 2;
        let mut dist_sq = [0.0f64; MAX_TOPOLOGICAL_PAIRS];
        let mut pair_idx = 0usize;
        let mut sum_dist_sq = 0.0;

        for (i, &si) in slots.iter().take(n).enumerate() {
            let row = &self.ring_dist[si % TOPOLOGICAL_WINDOW_CAP];
            for &sj in slots.iter().take(n).skip(i + 1) {
                let d2 = row[sj % TOPOLOGICAL_WINDOW_CAP];
                if let Some(dst) = dist_sq.get_mut(pair_idx) {
                    *dst = d2;
                }
                sum_dist_sq += d2;
                pair_idx += 1;
            }
        }

        let mean_d_sq = if num_pairs > 0 {
            sum_dist_sq / num_pairs as f64
        } else {
            1.0
        };

        // Escalas de filtración geométrica ε_k^2
        let base_sq = mean_d_sq.max(1e-4);
        let scales_sq = [
            base_sq * 0.25,
            base_sq * 0.50,
            base_sq * 1.00,
            base_sq * 2.00,
        ];

        let Some(edge_id) = EDGE_ID_TABLE.get(n) else {
            return self.last_metrics;
        };

        let mut betti_0_arr = [1.0f64; NUM_FILTRATION_SCALES];
        let mut betti_1_arr = [0.0f64; NUM_FILTRATION_SCALES];

        // 3. Filtración incremental de Vietoris-Rips sobre cada escala calculando homología simplicial H_1 = Z_1 / B_1 exacta en F_2
        let mut tier_adj = [[0u16; TOPOLOGICAL_WINDOW_CAP]; NUM_FILTRATION_SCALES];
        let [s0, s1, s2, s3] = scales_sq;
        let mut c0 = 0usize;
        let mut c1 = 0usize;
        let mut c2 = 0usize;
        let mut c3 = 0usize;
        let mut p_idx = 0usize;

        {
            let [t0, t1, t2, t3] = &mut tier_adj;
            for i in 0..n {
                let mut m0 = 0u16;
                let mut m1 = 0u16;
                let mut m2 = 0u16;
                let mut m3 = 0u16;
                for j in (i + 1)..n {
                    let Some(&d2) = dist_sq.get(p_idx) else {
                        break;
                    };
                    let bit = 1u16 << j;
                    if d2 <= s0 {
                        m0 |= bit;
                    } else if d2 <= s1 {
                        m1 |= bit;
                    } else if d2 <= s2 {
                        m2 |= bit;
                    } else if d2 <= s3 {
                        m3 |= bit;
                    }
                    p_idx += 1;
                }
                if let Some(cell) = t0.get_mut(i) {
                    *cell = m0;
                }
                if let Some(cell) = t1.get_mut(i) {
                    *cell = m1;
                }
                if let Some(cell) = t2.get_mut(i) {
                    *cell = m2;
                }
                if let Some(cell) = t3.get_mut(i) {
                    *cell = m3;
                }
                c0 += m0.count_ones() as usize;
                c1 += m1.count_ones() as usize;
                c2 += m2.count_ones() as usize;
                c3 += m3.count_ones() as usize;
            }
        }
        let tier_counts = [c0, c1, c2, c3];

        let mut dsu = Dsu16::new(n);
        let mut adj_total = [0u16; TOPOLOGICAL_WINDOW_CAP];
        let mut edge_count = 0usize;
        let mut f2 = F2BoundaryBasis::new(num_pairs);
        let mut prev_b0 = n as f64;
        let mut prev_b1 = 0.0f64;

        for (k, (((adj_new, &new_count), b0_out), b1_out)) in tier_adj
            .iter()
            .zip(tier_counts.iter())
            .zip(betti_0_arr.iter_mut())
            .zip(betti_1_arr.iter_mut())
            .enumerate()
        {
            if k > 0 && new_count == 0 {
                *b0_out = prev_b0;
                *b1_out = prev_b1;
                continue;
            }

            if new_count > 0 {
                for (i, (&mask, tot)) in
                    adj_new.iter().zip(adj_total.iter_mut()).take(n).enumerate()
                {
                    if mask == 0 {
                        continue;
                    }
                    let row_i = &edge_id[i];
                    let mut bits = mask;
                    while bits != 0 {
                        let j = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if !dsu.union(i as u8, j as u8) {
                            f2.add_chord(row_i[j] as usize);
                        }
                    }
                    *tot |= mask;
                }
                edge_count += new_count;
            }

            prev_b0 = dsu.count as f64;
            *b0_out = prev_b0;

            // Dimensión del espacio de 1-ciclos en el 1-esqueleto: Z_1 = |E| - |V| + beta_0
            let z1 = edge_count.saturating_sub(n).saturating_add(dsu.count);
            if z1 == 0 || f2.rank_b1 >= z1 {
                prev_b1 = 0.0;
                *b1_out = 0.0;
                continue;
            }

            f2.refresh_active_mask();

            'outer: for (i, (&adj_total_i, &adj_new_i)) in
                adj_total.iter().zip(adj_new.iter()).take(n).enumerate()
            {
                if (adj_total_i & adj_total_i.wrapping_sub(1)) == 0 {
                    continue;
                }
                let row_i = &edge_id[i];

                // Caso 1: arista (i, j) nacida en esta escala -> m en adj_total[i] & adj_total[j]
                let mut nbrs_new = adj_new_i;
                while nbrs_new != 0 {
                    let j = nbrs_new.trailing_zeros() as usize;
                    nbrs_new &= nbrs_new - 1;
                    let common = adj_total_i & adj_total[j];
                    if common != 0
                        && f2.reduce_common_triangles(
                            row_i,
                            &edge_id[j],
                            row_i[j] as usize,
                            common,
                            z1,
                        )
                    {
                        break 'outer;
                    }
                }

                // Caso 2: arista (i, j) previa -> al menos una de (i, m) o (j, m) nacida en esta escala
                let mut nbrs_prev = adj_total_i ^ adj_new_i;
                while nbrs_prev != 0 {
                    let j = nbrs_prev.trailing_zeros() as usize;
                    nbrs_prev &= nbrs_prev - 1;
                    let common = (adj_new_i & adj_total[j]) | (adj_total_i & adj_new[j]);
                    if common != 0
                        && f2.reduce_common_triangles(
                            row_i,
                            &edge_id[j],
                            row_i[j] as usize,
                            common,
                            z1,
                        )
                    {
                        break 'outer;
                    }
                }
            }

            prev_b1 = (z1.saturating_sub(f2.rank_b1)) as f64;
            *b1_out = prev_b1;
        }

        // 4. Entropía Persistente de Shannon sobre los 1-ciclos observados
        let total_b1: f64 = betti_1_arr.iter().sum();
        let persistent_entropy = if total_b1 > 0.0 {
            let mut h = 0.0;
            for &b in &betti_1_arr {
                if b > 0.0 {
                    let p = b / total_b1;
                    h -= p * p.ln();
                }
            }
            let max_h = (NUM_FILTRATION_SCALES as f64).ln();
            if max_h > 0.0 {
                (h / max_h).clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Escala canónica de observación intermedia (k=2: base_sq * 1.0)
        let b0_canonical = betti_0_arr[2];
        let b1_canonical = betti_1_arr[2];
        let max_b1 = betti_1_arr.iter().copied().fold(0.0f64, f64::max);

        // Riesgo continuo de vacío: presencia de ciclos persistentes con alta dispersión espectral
        let cycle_intensity = (max_b1 / 3.0).clamp(0.0, 1.0);
        let void_risk = (0.50 * cycle_intensity + 0.50 * persistent_entropy).clamp(0.0, 1.0);

        let metrics = TopologicalMetrics {
            betti_0: b0_canonical,
            betti_1: b1_canonical,
            persistent_entropy,
            void_risk,
        };

        self.last_metrics = metrics;
        metrics
    }

    #[inline(always)]
    pub fn last_metrics(&self) -> TopologicalMetrics {
        self.last_metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tda_tree_topology_has_zero_betti_1() {
        let mut engine = TopologicalPersistenceEngine::new();
        // Insertamos puntos alineados colinealmente (línea unidimensional = árbol conexo)
        for i in 0..10 {
            engine.observe(i as f64 * 0.1, 0.0, 0.01);
        }
        let m = engine.last_metrics();
        assert!(m.betti_1 <= 1e-9, "Línea/árbol colineal no debe tener 1-ciclos: betti_1={}", m.betti_1);
        assert!(m.void_risk < 0.30, "Riesgo de vacío debe ser bajo en topología de árbol");
    }

    #[test]
    fn test_tda_single_loop_generates_betti_1() {
        let mut engine = TopologicalPersistenceEngine::new();
        // Insertamos 6 puntos formando un hexágono cerrado en el plano (x, y)
        let n = 6;
        let radius = 1.0;
        for i in 0..n {
            let angle = (i as f64 / n as f64) * 2.0 * std::f64::consts::PI;
            engine.observe(radius * angle.cos(), radius * angle.sin(), 0.05);
        }
        let m = engine.last_metrics();
        // En una escala adecuada, el anillo engendra 1-ciclo
        assert!(m.void_risk > 0.30, "Ciclo cerrado debe registrar riesgo de vacío: {}", m.void_risk);
    }

    #[test]
    fn test_tda_nan_inf_immunity() {
        let mut engine = TopologicalPersistenceEngine::new();
        engine.observe(f64::NAN, f64::INFINITY, -f64::INFINITY);
        engine.observe(0.5, f64::NAN, 0.1);
        engine.observe(-0.5, 0.2, f64::INFINITY);
        engine.observe(0.1, -0.1, 0.02);
        let m = engine.last_metrics();
        assert!(m.betti_0.is_finite());
        assert!(m.betti_1.is_finite());
        assert!(m.persistent_entropy.is_finite());
        assert!(m.void_risk.is_finite());
    }

    #[test]
    fn tp_cotas_estaticas_ventana_y_pares() {
        const _: () = assert!(TOPOLOGICAL_WINDOW_CAP <= u16::BITS as usize);
        const _: () = assert!(MAX_TOPOLOGICAL_PAIRS <= 128);
        const _: () = assert!(MAX_TOPOLOGICAL_PAIRS <= u8::MAX as usize);
    }

    impl TopologicalPersistenceEngine {
        /// Copia de la version base (9e9aae868) para validacion bit a bit en tests.
        #[allow(clippy::needless_range_loop)]
        fn observe_antiguo(&mut self, x: f64, y: f64, z: f64) -> TopologicalMetrics {
            let pt = MicroPoint3D::new(x, y, z);
            self.ring[self.head] = pt;
            self.head = (self.head + 1) % TOPOLOGICAL_WINDOW_CAP;
            if self.len < TOPOLOGICAL_WINDOW_CAP {
                self.len += 1;
            }

            if self.len < 4 {
                return self.last_metrics;
            }

            let n = self.len;
            // 1. Extraer puntos cronológicos en el stack
            let mut pts = [MicroPoint3D {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }; TOPOLOGICAL_WINDOW_CAP];
            let start_idx =
                (self.head + TOPOLOGICAL_WINDOW_CAP - self.len) % TOPOLOGICAL_WINDOW_CAP;
            for i in 0..n {
                pts[i] = self.ring[(start_idx + i) % TOPOLOGICAL_WINDOW_CAP];
            }

            // 2. Calcular matriz triangular de distancias al cuadrado en el stack
            // Máximo 16*15 / 2 = 120 pares
            let num_pairs = n * (n - 1) / 2;
            let mut dist_sq = [0.0f64; 120];
            let mut pair_idx = 0;
            let mut sum_dist_sq = 0.0;
            let mut min_d_sq = f64::MAX;
            let mut max_d_sq = 0.0f64;

            for i in 0..n {
                for j in (i + 1)..n {
                    let d2 = pts[i].distance_sq(&pts[j]);
                    dist_sq[pair_idx] = d2;
                    sum_dist_sq += d2;
                    if d2 < min_d_sq {
                        min_d_sq = d2;
                    }
                    if d2 > max_d_sq {
                        max_d_sq = d2;
                    }
                    pair_idx += 1;
                }
            }

            let mean_d_sq = if num_pairs > 0 {
                sum_dist_sq / num_pairs as f64
            } else {
                1.0
            };

            // Escalas de filtración geométrica ε_k^2
            let base_sq = mean_d_sq.max(1e-4);
            let scales_sq = [
                base_sq * 0.25,
                base_sq * 0.50,
                base_sq * 1.00,
                base_sq * 2.00,
            ];

            let mut betti_0_arr = [1.0f64; NUM_FILTRATION_SCALES];
            let mut betti_1_arr = [0.0f64; NUM_FILTRATION_SCALES];

            // 3. Filtración de Vietoris-Rips sobre cada escala calculando homología simplicial H_1 = Z_1 / B_1 exacta en F_2
            for (k, &eps_sq) in scales_sq.iter().enumerate() {
                let mut dsu = Dsu16::new(n);
                let mut active_edges = [0u64; 2];
                let mut edge_count = 0usize;
                let mut p_idx = 0;

                for i in 0..n {
                    for j in (i + 1)..n {
                        if dist_sq[p_idx] <= eps_sq {
                            let word = p_idx / 64;
                            let bit = p_idx % 64;
                            active_edges[word] |= 1u64 << bit;
                            dsu.union(i as u8, j as u8);
                            edge_count += 1;
                        }
                        p_idx += 1;
                    }
                }

                betti_0_arr[k] = dsu.count as f64;

                // Dimensión del espacio de 1-ciclos en el 1-esqueleto: Z_1 = |E| - |V| + beta_0
                let z1 = edge_count.saturating_sub(n).saturating_add(dsu.count);
                if z1 == 0 {
                    betti_1_arr[k] = 0.0;
                    continue;
                }

                // Eliminación gaussiana sobre F_2 para calcular rango(boundary_2) de los 2-símplices (triángulos)
                let mut basis = [[0u64; 2]; 120];
                let mut has_basis = [false; 120];
                let mut rank_b1 = 0usize;

                'outer: for i in 0..n {
                    for j in (i + 1)..n {
                        let e_ij = (i * (2 * n - 1 - i)) / 2 + (j - i - 1);
                        let w_ij = e_ij / 64;
                        let b_ij = e_ij % 64;
                        if (active_edges[w_ij] & (1u64 << b_ij)) == 0 {
                            continue;
                        }

                        for m in (j + 1)..n {
                            let e_jm = (j * (2 * n - 1 - j)) / 2 + (m - j - 1);
                            let w_jm = e_jm / 64;
                            let b_jm = e_jm % 64;
                            if (active_edges[w_jm] & (1u64 << b_jm)) == 0 {
                                continue;
                            }

                            let e_im = (i * (2 * n - 1 - i)) / 2 + (m - i - 1);
                            let w_im = e_im / 64;
                            let b_im = e_im % 64;
                            if (active_edges[w_im] & (1u64 << b_im)) == 0 {
                                continue;
                            }

                            // Triángulo [i, j, m] activo en Vietoris-Rips: su frontera es e_ij + e_jm + e_im en F_2
                            let mut v = [0u64; 2];
                            v[w_ij] ^= 1u64 << b_ij;
                            v[w_jm] ^= 1u64 << b_jm;
                            v[w_im] ^= 1u64 << b_im;

                            for pivot in 0..num_pairs {
                                let pw = pivot / 64;
                                let pb = pivot % 64;
                                if (v[pw] & (1u64 << pb)) != 0 {
                                    if has_basis[pivot] {
                                        v[0] ^= basis[pivot][0];
                                        v[1] ^= basis[pivot][1];
                                    } else {
                                        basis[pivot] = v;
                                        has_basis[pivot] = true;
                                        rank_b1 += 1;
                                        if rank_b1 >= z1 {
                                            break 'outer;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                betti_1_arr[k] = (z1.saturating_sub(rank_b1)) as f64;
            }

            // 4. Entropía Persistente de Shannon sobre los 1-ciclos observados
            let total_b1: f64 = betti_1_arr.iter().sum();
            let persistent_entropy = if total_b1 > 0.0 {
                let mut h = 0.0;
                for &b in &betti_1_arr {
                    if b > 0.0 {
                        let p = b / total_b1;
                        h -= p * p.ln();
                    }
                }
                let max_h = (NUM_FILTRATION_SCALES as f64).ln();
                if max_h > 0.0 {
                    (h / max_h).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            // Escala canónica de observación intermedia (k=2: base_sq * 1.0)
            let b0_canonical = betti_0_arr[2];
            let b1_canonical = betti_1_arr[2];
            let max_b1 = betti_1_arr.iter().copied().fold(0.0f64, f64::max);

            // Riesgo continuo de vacío: presencia de ciclos persistentes con alta dispersión espectral
            let cycle_intensity = (max_b1 / 3.0).clamp(0.0, 1.0);
            let void_risk = (0.50 * cycle_intensity + 0.50 * persistent_entropy).clamp(0.0, 1.0);

            let metrics = TopologicalMetrics {
                betti_0: b0_canonical,
                betti_1: b1_canonical,
                persistent_entropy,
                void_risk,
            };

            self.last_metrics = metrics;
            metrics
        }

        /// Copia literal de `observe()` en a47246931bb8d77efa14a15595e00884a0ace9a8 para validacion bit a bit TDA4.
        #[allow(clippy::needless_range_loop)]
        fn observe_antiguo_tda4(&mut self, x: f64, y: f64, z: f64) -> TopologicalMetrics {
            let pt = MicroPoint3D::new(x, y, z);
            self.ring[self.head] = pt;
            self.head = (self.head + 1) % TOPOLOGICAL_WINDOW_CAP;
            if self.len < TOPOLOGICAL_WINDOW_CAP {
                self.len += 1;
            }

            if self.len < 4 {
                return self.last_metrics;
            }

            let n = self.len;
            // 1. Extraer puntos cronológicos en el stack
            let mut pts = [MicroPoint3D {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }; TOPOLOGICAL_WINDOW_CAP];
            let start_idx =
                (self.head + TOPOLOGICAL_WINDOW_CAP - self.len) % TOPOLOGICAL_WINDOW_CAP;
            for i in 0..n {
                pts[i] = self.ring[(start_idx + i) % TOPOLOGICAL_WINDOW_CAP];
            }

            // 2. Calcular matriz triangular de distancias al cuadrado en el stack
            // Máximo 16*15 / 2 = 120 pares
            let num_pairs = n * (n - 1) / 2;
            let mut dist_sq = [0.0f64; MAX_TOPOLOGICAL_PAIRS];
            let mut edge_id = [[0u8; TOPOLOGICAL_WINDOW_CAP]; TOPOLOGICAL_WINDOW_CAP];
            let mut pair_idx = 0;
            let mut sum_dist_sq = 0.0;
            let mut min_d_sq = f64::MAX;
            let mut max_d_sq = 0.0f64;

            for i in 0..n {
                for j in (i + 1)..n {
                    let d2 = pts[i].distance_sq(&pts[j]);
                    dist_sq[pair_idx] = d2;
                    edge_id[i][j] = pair_idx as u8;
                    sum_dist_sq += d2;
                    if d2 < min_d_sq {
                        min_d_sq = d2;
                    }
                    if d2 > max_d_sq {
                        max_d_sq = d2;
                    }
                    pair_idx += 1;
                }
            }

            let mean_d_sq = if num_pairs > 0 {
                sum_dist_sq / num_pairs as f64
            } else {
                1.0
            };

            // Escalas de filtración geométrica ε_k^2
            let base_sq = mean_d_sq.max(1e-4);
            let scales_sq = [
                base_sq * 0.25,
                base_sq * 0.50,
                base_sq * 1.00,
                base_sq * 2.00,
            ];

            let mut betti_0_arr = [1.0f64; NUM_FILTRATION_SCALES];
            let mut betti_1_arr = [0.0f64; NUM_FILTRATION_SCALES];

            // 3. Filtración de Vietoris-Rips sobre cada escala calculando homología simplicial H_1 = Z_1 / B_1 exacta en F_2
            for (k, &eps_sq) in scales_sq.iter().enumerate() {
                let mut dsu = Dsu16::new(n);
                let mut adj = [0u16; TOPOLOGICAL_WINDOW_CAP];
                let mut edge_count = 0usize;
                let mut p_idx = 0usize;

                for i in 0..n {
                    let mut mask = 0u16;
                    for j in (i + 1)..n {
                        if dist_sq[p_idx] <= eps_sq {
                            mask |= 1u16 << j;
                            dsu.union(i as u8, j as u8);
                            edge_count += 1;
                        }
                        p_idx += 1;
                    }
                    adj[i] = mask;
                }

                betti_0_arr[k] = dsu.count as f64;

                // Dimensión del espacio de 1-ciclos en el 1-esqueleto: Z_1 = |E| - |V| + beta_0
                let z1 = edge_count.saturating_sub(n).saturating_add(dsu.count);
                if z1 == 0 {
                    betti_1_arr[k] = 0.0;
                    continue;
                }

                // Eliminación gaussiana sobre F_2 para calcular rango(boundary_2) de los 2-símplices (triángulos)
                let mut basis = [[0u64; 2]; MAX_TOPOLOGICAL_PAIRS];
                let mut has_basis = [false; MAX_TOPOLOGICAL_PAIRS];
                let mut rank_b1 = 0usize;

                'outer: for (i, &adj_i) in adj.iter().take(n).enumerate() {
                    let row_i = &edge_id[i];
                    let mut nbrs = adj_i;
                    while (nbrs & nbrs.wrapping_sub(1)) != 0 {
                        let j = nbrs.trailing_zeros() as usize;
                        nbrs &= nbrs - 1;
                        let mut common = adj_i & adj[j];
                        if common == 0 {
                            continue;
                        }

                        let e_ij = row_i[j] as usize;
                        let w_ij = (e_ij >> 6) & 1;
                        let bit_ij = 1u64 << (e_ij & 63);
                        let row_j = &edge_id[j];

                        while common != 0 {
                            let m = common.trailing_zeros() as usize;
                            common &= common - 1;

                            let e_jm = row_j[m] as usize;
                            let e_im = row_i[m] as usize;

                            // Triángulo [i, j, m] activo en Vietoris-Rips: su frontera es e_ij + e_jm + e_im en F_2
                            let mut v = [0u64; 2];
                            v[w_ij] ^= bit_ij;
                            v[(e_jm >> 6) & 1] ^= 1u64 << (e_jm & 63);
                            v[(e_im >> 6) & 1] ^= 1u64 << (e_im & 63);

                            loop {
                                let pivot = if v[0] != 0 {
                                    v[0].trailing_zeros() as usize
                                } else if v[1] != 0 {
                                    64 + v[1].trailing_zeros() as usize
                                } else {
                                    break;
                                };
                                if pivot >= num_pairs || pivot >= MAX_TOPOLOGICAL_PAIRS {
                                    break;
                                }
                                if has_basis[pivot] {
                                    v[0] ^= basis[pivot][0];
                                    v[1] ^= basis[pivot][1];
                                } else {
                                    basis[pivot] = v;
                                    has_basis[pivot] = true;
                                    rank_b1 += 1;
                                    if rank_b1 >= z1 {
                                        break 'outer;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }

                betti_1_arr[k] = (z1.saturating_sub(rank_b1)) as f64;
            }

            // 4. Entropía Persistente de Shannon sobre los 1-ciclos observados
            let total_b1: f64 = betti_1_arr.iter().sum();
            let persistent_entropy = if total_b1 > 0.0 {
                let mut h = 0.0;
                for &b in &betti_1_arr {
                    if b > 0.0 {
                        let p = b / total_b1;
                        h -= p * p.ln();
                    }
                }
                let max_h = (NUM_FILTRATION_SCALES as f64).ln();
                if max_h > 0.0 {
                    (h / max_h).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            // Escala canónica de observación intermedia (k=2: base_sq * 1.0)
            let b0_canonical = betti_0_arr[2];
            let b1_canonical = betti_1_arr[2];
            let max_b1 = betti_1_arr.iter().copied().fold(0.0f64, f64::max);

            // Riesgo continuo de vacío: presencia de ciclos persistentes con alta dispersión espectral
            let cycle_intensity = (max_b1 / 3.0).clamp(0.0, 1.0);
            let void_risk = (0.50 * cycle_intensity + 0.50 * persistent_entropy).clamp(0.0, 1.0);

            let metrics = TopologicalMetrics {
                betti_0: b0_canonical,
                betti_1: b1_canonical,
                persistent_entropy,
                void_risk,
            };

            self.last_metrics = metrics;
            metrics
        }
    }

    #[test]
    fn tp_observe_bit_a_bit_contra_antiguo() {
        fn lcg_next(state: &mut u64) -> u64 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *state
        }

        let mut engine_nuevo = TopologicalPersistenceEngine::new();
        let mut engine_antiguo = TopologicalPersistenceEngine::new();
        let mut state: u64 = 0x5EED_CAFE_BABE_1337;
        let mut prev = (0.0f64, 0.0f64, 0.0f64);
        let inv_2_53 = 1.0 / ((1u64 << 53) as f64);

        for tick in 0..10_000usize {
            let (x, y, z) = match tick {
                // len < 4 con 0.0, -0.0 y valores repetidos (dist 0)
                0 => (0.0, 0.0, 0.0),
                1 => (-0.0, -0.0, -0.0),
                2 => (0.0, -0.0, 0.0),
                // len == 4: todos repetidos (dist_sq == 0)
                3 => (0.0, 0.0, 0.0),
                // Llenado hasta ventana llena (n = 16) con saltos grandes y repetidos
                4..=7 => (0.25, -0.25, 0.05),
                8..=11 => (1e6, -1e6, 1e6),
                12..=15 => (-500.0, 500.0, 100.0),
                // Anillo de 16 puntos en ventana llena: ejerce ciclos (betti_1 > 0) y bits >= 64
                16..=47 => {
                    let phase = ((tick - 16) % 16) as f64 / 16.0;
                    let angle = phase * 2.0 * std::f64::consts::PI;
                    let jitter = ((lcg_next(&mut state) >> 11) as f64 * inv_2_53 - 0.5) * 0.02;
                    (angle.cos() + jitter, angle.sin(), 0.05 + jitter.abs())
                }
                // Cumulo denso (casi K_16): ejerce rank_b1 >= z1 y corte temprano break 'outer
                48..=71 => {
                    let dx = ((lcg_next(&mut state) >> 11) as f64 * inv_2_53 - 0.5) * 1e-3;
                    let dy = ((lcg_next(&mut state) >> 11) as f64 * inv_2_53 - 0.5) * 1e-3;
                    let dz = (lcg_next(&mut state) >> 11) as f64 * inv_2_53 * 1e-3;
                    (dx, dy, dz)
                }
                _ => {
                    let u0 = (lcg_next(&mut state) >> 11) as f64 * inv_2_53;
                    let u1 = (lcg_next(&mut state) >> 11) as f64 * inv_2_53;
                    let u2 = (lcg_next(&mut state) >> 11) as f64 * inv_2_53;
                    if tick.is_multiple_of(97) {
                        prev
                    } else if tick.is_multiple_of(193) {
                        (-0.0, -0.0, -0.0)
                    } else if tick.is_multiple_of(131) {
                        ((u0 - 0.5) * 1e6, (u1 - 0.5) * 1e6, u2 * 1e6)
                    } else if tick.is_multiple_of(503) {
                        (f64::NAN, f64::INFINITY, -f64::INFINITY)
                    } else if tick.is_multiple_of(5) {
                        ((u0 - 0.5) * 30.0, (u1 - 0.5) * 4.0, u2 * 15.0)
                    } else {
                        ((u0 - 0.5) * 0.4, (u1 - 0.5) * 0.4, u2 * 0.2)
                    }
                }
            };
            prev = (x, y, z);

            let m_nuevo = engine_nuevo.observe(x, y, z);
            let m_antiguo = engine_antiguo.observe_antiguo(x, y, z);

            assert_eq!(
                m_nuevo.betti_0.to_bits(),
                m_antiguo.betti_0.to_bits(),
                "betti_0 diverge en tick {tick}"
            );
            assert_eq!(
                m_nuevo.betti_1.to_bits(),
                m_antiguo.betti_1.to_bits(),
                "betti_1 diverge en tick {tick}"
            );
            assert_eq!(
                m_nuevo.persistent_entropy.to_bits(),
                m_antiguo.persistent_entropy.to_bits(),
                "persistent_entropy diverge en tick {tick}"
            );
            assert_eq!(
                m_nuevo.void_risk.to_bits(),
                m_antiguo.void_risk.to_bits(),
                "void_risk diverge en tick {tick}"
            );
        }
    }

    #[test]
    fn tda4_observe_bit_a_bit_contra_antiguo() {
        fn lcg_next(state: &mut u64) -> u64 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *state
        }

        fn lcg_unit(state: &mut u64) -> f64 {
            let inv_2_53 = 1.0 / ((1u64 << 53) as f64);
            (lcg_next(state) >> 11) as f64 * inv_2_53
        }

        const NUM_SEQS: usize = 240;
        const STEPS_PER_SEQ: usize = 300;
        let mut pasos_betti_1_alguna_escala = 0usize;
        let mut pasos_betti_1_canonico = 0usize;

        for seq in 0..NUM_SEQS {
            let mut engine_nuevo = if seq == 0 {
                TopologicalPersistenceEngine::default()
            } else {
                TopologicalPersistenceEngine::new()
            };
            let mut engine_antiguo = TopologicalPersistenceEngine::new();
            let mut state: u64 =
                0x9E37_79B9_7F4A_7C15u64 ^ ((seq as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            let _ = lcg_next(&mut state);
            let mut prev = (0.0f64, 0.0f64, 0.0f64);
            let regime = seq % 8;

            for step in 0..STEPS_PER_SEQ {
                let (x, y, z) = match regime {
                    // 0: repetidos, 0.0, -0.0, NaN e infinitos
                    0 => {
                        let pick = lcg_next(&mut state) % 6;
                        match pick {
                            0 => (0.0, 0.0, 0.0),
                            1 => (-0.0, -0.0, -0.0),
                            2 => (0.0, -0.0, -0.0),
                            3 => prev,
                            4 => (f64::NAN, f64::INFINITY, -f64::INFINITY),
                            _ => (
                                (lcg_unit(&mut state) - 0.5) * 0.2,
                                (lcg_unit(&mut state) - 0.5) * 0.2,
                                lcg_unit(&mut state) * 0.1,
                            ),
                        }
                    }
                    // 1: puntos colineales (con repeticiones ocasionales)
                    1 => {
                        if step.is_multiple_of(19) {
                            prev
                        } else {
                            let t = (lcg_unit(&mut state) - 0.5) * 8.0;
                            (t, t * 0.12, (t * 0.25).abs())
                        }
                    }
                    // 2: anillo cerrado de 16 puntos -> betti_1 > 0 en varias escalas
                    2 => {
                        let phase =
                            (step % TOPOLOGICAL_WINDOW_CAP) as f64 / TOPOLOGICAL_WINDOW_CAP as f64;
                        let angle = phase * 2.0 * std::f64::consts::PI;
                        let jitter = (lcg_unit(&mut state) - 0.5) * 0.01;
                        (
                            0.90 * angle.cos() + jitter,
                            0.90 * angle.sin() + jitter * 0.5,
                            0.05 + jitter.abs(),
                        )
                    }
                    // 3: doble anillo (betti_1 >= 2 y triangulos densos)
                    3 => {
                        let ring_id = (step / 8) % 2;
                        let phase = (step % 8) as f64 / 8.0;
                        let angle = phase * 2.0 * std::f64::consts::PI;
                        let cx = if ring_id == 0 { -0.9 } else { 0.9 };
                        let jitter = (lcg_unit(&mut state) - 0.5) * 0.005;
                        (
                            cx + 0.45 * angle.cos() + jitter,
                            0.45 * angle.sin() + jitter,
                            0.02 + jitter.abs(),
                        )
                    }
                    // 4: nube densa (muchos triangulos y corte temprano rank_b1 >= z1)
                    4 => (
                        (lcg_unit(&mut state) - 0.5) * 0.02,
                        (lcg_unit(&mut state) - 0.5) * 0.02,
                        lcg_unit(&mut state) * 0.01,
                    ),
                    // 5: nube dispersa con outliers extremos (betti_0 alto y tiers vacios)
                    5 => {
                        if step.is_multiple_of(13) {
                            let sgn = if step.is_multiple_of(26) { 1.0 } else { -1.0 };
                            (sgn * 9.5, sgn * 0.9, 9.5)
                        } else {
                            (
                                (lcg_unit(&mut state) - 0.5) * 0.05,
                                (lcg_unit(&mut state) - 0.5) * 0.05,
                                lcg_unit(&mut state) * 0.02,
                            )
                        }
                    }
                    // 6: coordenadas grandes, -0.0, 0.0 y NaN/inf intercalados
                    6 => match step % 5 {
                        0 => (1e9, -1e9, 1e9),
                        1 => (-1e12, 1e12, -5.0),
                        2 => (-0.0, 0.0, -0.0),
                        3 => (f64::NAN, f64::NEG_INFINITY, f64::INFINITY),
                        _ => (
                            (lcg_unit(&mut state) - 0.5) * 20.0,
                            (lcg_unit(&mut state) - 0.5) * 2.0,
                            lcg_unit(&mut state) * 10.0,
                        ),
                    },
                    // 7: mezcla multi-regimen continua dentro de la misma secuencia
                    _ => {
                        let sub = (step / 20) % 4;
                        if sub == 0 {
                            let phase = (step % 16) as f64 / 16.0;
                            let angle = phase * 2.0 * std::f64::consts::PI;
                            (0.9 * angle.cos(), 0.9 * angle.sin(), 0.04)
                        } else if sub == 1 {
                            (
                                (lcg_unit(&mut state) - 0.5) * 1e-4,
                                (lcg_unit(&mut state) - 0.5) * 1e-4,
                                lcg_unit(&mut state) * 1e-4,
                            )
                        } else if sub == 2 {
                            let t = (lcg_unit(&mut state) - 0.5) * 4.0;
                            (t, t * 0.2, 0.01)
                        } else if step.is_multiple_of(7) {
                            prev
                        } else {
                            (
                                (lcg_unit(&mut state) - 0.5) * 18.0,
                                (lcg_unit(&mut state) - 0.5) * 2.0,
                                lcg_unit(&mut state) * 8.0,
                            )
                        }
                    }
                };
                prev = (x, y, z);

                let m_nuevo = engine_nuevo.observe(x, y, z);
                let m_antiguo = engine_antiguo.observe_antiguo_tda4(x, y, z);

                assert_eq!(
                    m_nuevo.betti_0.to_bits(),
                    m_antiguo.betti_0.to_bits(),
                    "betti_0 diverge en seq={seq} step={step}"
                );
                assert_eq!(
                    m_nuevo.betti_1.to_bits(),
                    m_antiguo.betti_1.to_bits(),
                    "betti_1 diverge en seq={seq} step={step}"
                );
                assert_eq!(
                    m_nuevo.persistent_entropy.to_bits(),
                    m_antiguo.persistent_entropy.to_bits(),
                    "persistent_entropy diverge en seq={seq} step={step}"
                );
                assert_eq!(
                    m_nuevo.void_risk.to_bits(),
                    m_antiguo.void_risk.to_bits(),
                    "void_risk diverge en seq={seq} step={step}"
                );

                // `void_risk > 0.0` equivale exactamente a `max_b1 > 0.0` en alguna de las 4 escalas.
                if m_nuevo.void_risk > 0.0 {
                    pasos_betti_1_alguna_escala += 1;
                }
                if m_nuevo.betti_1 > 0.0 {
                    pasos_betti_1_canonico += 1;
                }

                if seq.is_multiple_of(25) && (step == 10 || step == 100) {
                    let mut clon_n = engine_nuevo.clone();
                    let mut clon_a = engine_antiguo.clone();
                    let mc_n = clon_n.observe(0.125, -0.25, 0.05);
                    let mc_a = clon_a.observe_antiguo_tda4(0.125, -0.25, 0.05);
                    assert_eq!(mc_n.betti_0.to_bits(), mc_a.betti_0.to_bits());
                    assert_eq!(mc_n.betti_1.to_bits(), mc_a.betti_1.to_bits());
                    assert_eq!(
                        mc_n.persistent_entropy.to_bits(),
                        mc_a.persistent_entropy.to_bits()
                    );
                    assert_eq!(mc_n.void_risk.to_bits(), mc_a.void_risk.to_bits());
                }
            }
        }

        assert!(
            pasos_betti_1_alguna_escala > 0,
            "La prueba no debe pasar vacia: pasos con betti_1 > 0 en alguna escala = {pasos_betti_1_alguna_escala}"
        );
        assert!(
            pasos_betti_1_canonico > 0,
            "La prueba debe ejercer betti_1 canonico > 0: {pasos_betti_1_canonico}"
        );
    }
}
