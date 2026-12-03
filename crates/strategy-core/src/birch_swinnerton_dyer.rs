//! # Ola Ω141 — Conjetura de Birch y Swinnerton-Dyer (BSD): Curvas Elípticas de Weierstrass, Traza de Frobenius y Rango Analítico de $L(E, s)$ en Stack Zero-Alloc (< 1 µs)
//!
//! Implementación 100% Rust, stack zero-alloc (`O(1)` memoria, `< 1 µs` latencia) de la
//! **Conjetura de Birch y Swinnerton-Dyer (Problema del Milenio)** aplicada a la geometría
//! aritmética del espacio de fases de precio-flujo en el universo continuo temporal-espectral.
//!
//! ## Fundamento Matemático y Físico
//!
//! 1. **Curva Elíptica en Forma Corta de Weierstrass ($E: y^2 = x^3 + a x + b$):**
//!    En dinámica hamiltoniana no lineal de solitones de libro de órdenes (ecuación de
//!    Korteweg-de Vries / función $\wp$ de Weierstrass), la coordenada potencial $x$
//!    (desplazamiento normalizado de precio) y el momento cinético $y$ (flujo direccional L2/L3)
//!    yacen sobre una curva algebraica cúbica:
//!    $$E: \quad y^2 = x^3 + a x + b$$
//!    con discriminante modular:
//!    $$\Delta = -16 \left( 4 a^3 + 27 b^2 \right)$$
//!    Cuando $\Delta \to 0$, la curva degenera en una singularidad nodal o cuspidal
//!    (separatriz crítica de colapso de liquidez).
//!
//! 2. **Reducción sobre Cuerpos Finitos $\mathbb{F}_p$, Criterio de Euler y Traza de Frobenius ($a_p$):**
//!    Para los primeros $K = 8$ primos impares $p \in \{3, 5, 7, 11, 13, 17, 19, 23\}$,
//!    se cuentan exactamente los puntos proyectivos $N_p = \# E(\mathbb{F}_p)$ mediante el
//!    símbolo de Legendre $\left(\frac{x^3 + A_p x + B_p}{p}\right)$ en aritmética entera
//!    en stack (98 iteraciones totales, 0 asignaciones en heap):
//!    $$a_p = p + 1 - N_p, \quad |a_p| \le 2\sqrt{p} \quad (\text{Cota de Riemann-Hasse})$$
//!
//! 3. **Función $L$ de Hasse-Weil $L(E, s)$ en $s = 1$ y Rango Analítico de Birch-Swinnerton-Dyer:**
//!    $$\lim_{s \to 1} \frac{L(E, s)}{(s - 1)^r} = \frac{\Omega_E \cdot \text{Reg}_E \cdot |\Sha(E)| \cdot \prod c_p}{|E(\mathbb{Q})_{\text{tors}}|^2}$$
//!    Un exceso sistemático de puntos racionales/modulares ($N_p > p + 1$, es decir $a_p < 0$)
//!    indica generadores libres de orden infinito en el grupo de Mordell-Weil $E(\mathbb{Q})$
//!    ($r_{\text{an}} > 0$), lo que en microestructura corresponde a **generadores persistentes
//!    de liquidez multiescala** que sostienen trayectorias sin colapsar en torsión efímera.

/// Número de primos impares usados en la reducción modular de Hasse-Weil en stack.
pub const BSD_NUM_PRIMES: usize = 8;

/// Primeros 8 primos impares para la reducción de la curva elíptica $E(\mathbb{F}_p)$.
pub const BSD_ODD_PRIMES: [i64; BSD_NUM_PRIMES] = [3, 5, 7, 11, 13, 17, 19, 23];

/// Capacidad de la ventana circular en stack para ajustar invariantes de Weierstrass $(a, b)$.
pub const BSD_WINDOW_CAP: usize = 16;

/// Estado inmutable y stack-allocated del diagnóstico aritmético-modular de Birch y Swinnerton-Dyer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BirchSwinnertonDyerMetrics {
    /// Coeficiente lineal de Weierstrass $a$ en $y^2 = x^3 + a x + b$.
    pub weierstrass_a: f64,
    /// Coeficiente constante de Weierstrass $b$ en $y^2 = x^3 + a x + b$.
    pub weierstrass_b: f64,
    /// Discriminante modular $\Delta = -16(4a^3 + 27b^2)$.
    pub discriminant: f64,
    /// Invariante modular $j(E)$ regularizado.
    pub j_invariant: f64,
    /// Producto truncado de Euler de la función $L_K(E, 1) = \prod_{p} \frac{p}{N_p}$.
    pub l_value_at_one: f64,
    /// Traza media normalizada de Hasse-Frobenius $\frac{1}{K}\sum \frac{a_p}{2\sqrt{p}} \in [-1.0, 1.0]$.
    pub frobenius_trace_norm: f64,
    /// Proxy continuo del rango analítico de Birch-Swinnerton-Dyer $r_{\text{BSD}} \in [0.0, 2.5]$.
    pub analytic_rank_proxy: f64,
    /// Salud topológica de no-singularidad $|\Delta|$-suavizada en $[0.0, 1.0]$ ($0.0 =$ cúspide/nodo singular).
    pub non_singularity: f64,
    /// Corriente restauradora elíptica sobre la variedad en $[-1.0, 1.0]$.
    pub bsd_restoring_current: f64,
    /// Modulador continuo $C^1$ Hermite sobre la convicción en $[0.30, 1.15]$.
    pub bsd_conviction_modulation: f64,
}

impl Default for BirchSwinnertonDyerMetrics {
    #[inline]
    fn default() -> Self {
        Self {
            weierstrass_a: -1.0,
            weierstrass_b: 1.0,
            discriminant: -368.0,
            j_invariant: -300.52,
            l_value_at_one: 1.0,
            frobenius_trace_norm: 0.0,
            analytic_rank_proxy: 1.0,
            non_singularity: 1.0,
            bsd_restoring_current: 0.0,
            bsd_conviction_modulation: 1.0,
        }
    }
}

/// Interpolación cúbica de Hermite $C^1([0, 1])$: $H(t) = 3t^2 - 2t^3$.
#[inline]
pub fn bsd_hermite_c1(x: f64, edge0: f64, edge1: f64) -> f64 {
    if !x.is_finite() || !edge0.is_finite() || !edge1.is_finite() {
        return 0.0;
    }
    let span = edge1 - edge0;
    if span.abs() <= 1e-15 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exponenciación modular rápida $(base^{exp}) \pmod m$ en stack ($O(\log \text{exp})$).
#[inline]
pub const fn mod_pow_i64(mut base: i64, mut exp: i64, modulus: i64) -> i64 {
    if modulus <= 1 {
        return 0;
    }
    base = base.rem_euclid(modulus);
    let mut result = 1_i64;
    while exp > 0 {
        if (exp & 1) == 1 {
            result = (result * base).rem_euclid(modulus);
        }
        base = (base * base).rem_euclid(modulus);
        exp >>= 1;
    }
    result
}

// The table size and entries follow BSD_ODD_PRIMES, not market inputs.
const fn bsd_character_width() -> usize {
    let mut largest = 0_i64;
    let mut i = 0;
    while i < BSD_NUM_PRIMES {
        if BSD_ODD_PRIMES[i] > largest {
            largest = BSD_ODD_PRIMES[i];
        }
        i += 1;
    }
    largest as usize
}

const BSD_CHARACTER_WIDTH: usize = bsd_character_width();

const fn bsd_quadratic_characters() -> [[i8; BSD_CHARACTER_WIDTH]; BSD_NUM_PRIMES] {
    let mut characters = [[-1_i8; BSD_CHARACTER_WIDTH]; BSD_NUM_PRIMES];
    let mut row = 0;
    while row < BSD_NUM_PRIMES {
        let p = BSD_ODD_PRIMES[row];
        let mut y = 1_i64;
        while y < p {
            let square = (y * y).rem_euclid(p) as usize;
            characters[row][square] = 1;
            y += 1;
        }
        characters[row][0] = 0;
        row += 1;
    }
    characters
}

const BSD_QUADRATIC_CHARACTERS: [[i8; BSD_CHARACTER_WIDTH]; BSD_NUM_PRIMES] =
    bsd_quadratic_characters();

const BSD_NP_STRIDE: usize = BSD_CHARACTER_WIDTH * BSD_CHARACTER_WIDTH;

const fn bsd_np_table() -> [[u8; BSD_NP_STRIDE]; BSD_NUM_PRIMES] {
    let mut table = [[0_u8; BSD_NP_STRIDE]; BSD_NUM_PRIMES];
    let mut row = 0;
    while row < BSD_NUM_PRIMES {
        let p = BSD_ODD_PRIMES[row];
        let p_u = p as usize;
        let mut a_mod = 0_i64;
        while a_mod < p {
            let mut b_mod = 0_i64;
            while b_mod < p {
                let mut n_p = 1_i64;
                let mut x = 0_i64;
                while x < p {
                    let x2 = (x * x) % p;
                    let x3 = (x2 * x) % p;
                    let rhs = (x3 + a_mod * x + b_mod) % p;
                    let leg = BSD_QUADRATIC_CHARACTERS[row][rhs as usize] as i64;
                    n_p += 1 + leg;
                    x += 1;
                }
                table[row][(a_mod as usize) * p_u + (b_mod as usize)] = n_p as u8;
                b_mod += 1;
            }
            a_mod += 1;
        }
        row += 1;
    }
    table
}

const BSD_NP_TABLE: [[u8; BSD_NP_STRIDE]; BSD_NUM_PRIMES] = bsd_np_table();

#[inline]
const fn legendre_symbol_bsd<const ROW: usize, const P: i64>(n: i64) -> i64 {
    let rem = n.rem_euclid(P) as usize;
    BSD_QUADRATIC_CHARACTERS[ROW][rem] as i64
}

#[inline]
const fn frobenius_trace_fixed<const ROW: usize, const P: i64>(
    a_int: i64,
    b_int: i64,
) -> (i64, i64) {
    let a_mod = a_int.rem_euclid(P) as usize;
    let b_mod = b_int.rem_euclid(P) as usize;
    let n_p = BSD_NP_TABLE[ROW][a_mod * (P as usize) + b_mod] as i64;
    (n_p, P + 1 - n_p)
}

#[inline]
const fn frobenius_trace_fallback(a_int: i64, b_int: i64, p: i64) -> (i64, i64) {
    let a_mod = a_int.rem_euclid(p);
    let b_mod = b_int.rem_euclid(p);
    // Punto en el infinito O = (0 : 1 : 0)
    let mut n_p = 1_i64;
    let mut x = 0_i64;
    while x < p {
        let x2 = (x * x).rem_euclid(p);
        let x3 = (x2 * x).rem_euclid(p);
        let rhs = (x3 + a_mod * x + b_mod).rem_euclid(p);
        let leg = if rhs == 0 {
            0
        } else if mod_pow_i64(rhs, (p - 1) / 2, p) == 1 {
            1
        } else {
            -1
        };
        n_p += 1 + leg;
        x += 1;
    }
    let a_p = p + 1 - n_p;
    (n_p, a_p)
}

/// Símbolo de Legendre $\left(\frac{n}{p}\right) \in \{-1, 0, 1\}$.
/// Los primos fijos BSD consultan caracteres cuadráticos precalculados; cualquier
/// otro primo usa como fallback el criterio de Euler $n^{(p-1)/2} \pmod p$.
#[inline]
pub const fn legendre_symbol(n: i64, p: i64) -> i64 {
    match p {
        3 => legendre_symbol_bsd::<0, 3>(n),
        5 => legendre_symbol_bsd::<1, 5>(n),
        7 => legendre_symbol_bsd::<2, 7>(n),
        11 => legendre_symbol_bsd::<3, 11>(n),
        13 => legendre_symbol_bsd::<4, 13>(n),
        17 => legendre_symbol_bsd::<5, 17>(n),
        19 => legendre_symbol_bsd::<6, 19>(n),
        23 => legendre_symbol_bsd::<7, 23>(n),
        _ => {
            let rem = n.rem_euclid(p);
            if rem == 0 {
                return 0;
            }
            let euler = mod_pow_i64(rem, (p - 1) / 2, p);
            if euler == 1 {
                1
            } else {
                -1
            }
        }
    }
}

/// Cuenta el número exacto de puntos proyectivos $N_p = \# E(\mathbb{F}_p)$ sobre la curva
/// $y^2 \equiv x^3 + a x + b \pmod p$ (incluyendo el punto en el infinito $\mathcal{O}$) y
/// devuelve la traza de Frobenius $a_p = p + 1 - N_p$.
#[inline]
pub const fn frobenius_trace_mod_p(a_int: i64, b_int: i64, p: i64) -> (i64, i64) {
    match p {
        3 => frobenius_trace_fixed::<0, 3>(a_int, b_int),
        5 => frobenius_trace_fixed::<1, 5>(a_int, b_int),
        7 => frobenius_trace_fixed::<2, 7>(a_int, b_int),
        11 => frobenius_trace_fixed::<3, 11>(a_int, b_int),
        13 => frobenius_trace_fixed::<4, 13>(a_int, b_int),
        17 => frobenius_trace_fixed::<5, 17>(a_int, b_int),
        19 => frobenius_trace_fixed::<6, 19>(a_int, b_int),
        23 => frobenius_trace_fixed::<7, 23>(a_int, b_int),
        _ => frobenius_trace_fallback(a_int, b_int, p),
    }
}

#[derive(Clone, Copy)]
struct LatticeAcc {
    l_pos: f64,
    l_neg: f64,
    sum_trace: f64,
    sum_bm: f64,
}

impl LatticeAcc {
    #[inline]
    const fn new() -> Self {
        Self {
            l_pos: 1.0,
            l_neg: 1.0,
            sum_trace: 0.0,
            sum_bm: 0.0,
        }
    }

    #[inline]
    fn finalize(self, sum_ln_p: f64) -> (f64, f64, f64) {
        let l_val = (0.5 * (self.l_pos + self.l_neg)).clamp(0.05, 20.0);
        let trace_norm = (self.sum_trace / (BSD_NUM_PRIMES as f64)).clamp(-1.0, 1.0);
        let mestre_slope = if sum_ln_p > 0.0 {
            self.sum_bm / sum_ln_p
        } else {
            0.0
        };
        (l_val, trace_norm, mestre_slope)
    }
}

/// Motor aritmético-modular zero-alloc de la Conjetura de Birch y Swinnerton-Dyer.
#[derive(Debug, Clone, Copy)]
pub struct BirchSwinnertonDyerEngine {
    x_ring: [f64; BSD_WINDOW_CAP],
    y_ring: [f64; BSD_WINDOW_CAP],
    count: usize,
    head: usize,
    last_metrics: BirchSwinnertonDyerMetrics,
}

impl Default for BirchSwinnertonDyerEngine {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl BirchSwinnertonDyerEngine {
    #[inline]
    pub const fn new() -> Self {
        Self {
            x_ring: [0.0; BSD_WINDOW_CAP],
            y_ring: [0.0; BSD_WINDOW_CAP],
            count: 0,
            head: 0,
            last_metrics: BirchSwinnertonDyerMetrics {
                weierstrass_a: -1.0,
                weierstrass_b: 1.0,
                discriminant: -368.0,
                j_invariant: -300.52,
                l_value_at_one: 1.0,
                frobenius_trace_norm: 0.0,
                analytic_rank_proxy: 1.0,
                non_singularity: 1.0,
                bsd_restoring_current: 0.0,
                bsd_conviction_modulation: 1.0,
            },
        }
    }

    #[inline]
    pub const fn current_metrics(&self) -> BirchSwinnertonDyerMetrics {
        self.last_metrics
    }

    /// Registra un punto del espacio de fases $(x_t, y_t)$ donde $x_t$ es el desplazamiento
    /// potencial de precio y $y_t$ es el impulso de orden-flujo (OFI / velocidad), ajusta
    /// los coeficientes de Weierstrass $(a, b)$ en stack y evalúa los invariantes BSD.
    #[inline]
    pub fn observe_phase_point(&mut self, x_disp: f64, y_flow: f64) -> BirchSwinnertonDyerMetrics {
        if x_disp.is_finite() && y_flow.is_finite() {
            let x_clamped = x_disp.clamp(-4.0, 4.0);
            let y_clamped = y_flow.clamp(-4.0, 4.0);
            self.x_ring[self.head] = x_clamped;
            self.y_ring[self.head] = y_clamped;
            self.head = (self.head + 1) % BSD_WINDOW_CAP;
            if self.count < BSD_WINDOW_CAP {
                self.count += 1;
            }
        }
        if self.count < 4 {
            return self.last_metrics;
        }

        // Ajuste lineal L2 regularizado con paridad CPT impar (G8-OMEGA-02):
        // w_k = y_k * |y_k| - x_k^3 es estrictamente impar bajo el espejo (x, y) -> (-x, -y),
        // garantizando que Cov(x, w) y Var(x) sean pares, a(-x, -y) = a(x, y) sea par y
        // b(-x, -y) = -b(x, y) sea impar (con b^2 y el discriminante Delta estrictamente pares).
        let n = self.count as f64;
        let mut sum_x = 0.0_f64;
        let mut sum_w = 0.0_f64;
        for i in 0..self.count {
            let xk = self.x_ring[i];
            let yk = self.y_ring[i];
            let wk = yk * yk.abs() - xk * xk * xk;
            sum_x += xk;
            sum_w += wk;
        }
        let mean_x = sum_x / n;
        let mean_w = sum_w / n;

        let mut var_x = 0.0_f64;
        let mut cov_xw = 0.0_f64;
        for i in 0..self.count {
            let xk = self.x_ring[i];
            let yk = self.y_ring[i];
            let wk = yk * yk.abs() - xk * xk * xk;
            let dx = xk - mean_x;
            var_x += dx * dx;
            cov_xw += dx * (wk - mean_w);
        }

        let a = (cov_xw / (var_x + 0.05)).clamp(-6.0, 6.0);
        let b = (mean_w - a * mean_x).clamp(-6.0, 6.0);
        let latest_idx = if self.head == 0 {
            self.count - 1
        } else {
            self.head - 1
        };
        let x_now = self.x_ring[latest_idx];
        let y_now = self.y_ring[latest_idx];

        let metrics = Self::evaluate_weierstrass_curve(a, b, x_now, y_now);
        self.last_metrics = metrics;
        metrics
    }

    #[inline]
    fn eval_modular_lattice_prime<const ROW: usize, const P: i64>(
        acc: &mut [LatticeAcc; 4],
        sum_ln_p: &mut f64,
        a0: i64,
        b0: i64,
    ) {
        let p_u = P as usize;
        let p_f = P as f64;
        let a0_m = a0.rem_euclid(P) as usize;
        let b0_m = b0.rem_euclid(P) as usize;
        let a1_m = if a0_m + 1 == p_u { 0 } else { a0_m + 1 };
        let b1_m = if b0_m + 1 == p_u { 0 } else { b0_m + 1 };
        let nb0_m = if b0_m == 0 { 0 } else { p_u - b0_m };
        let nb1_m = if b1_m == 0 { 0 } else { p_u - b1_m };

        let hasse_bound = 2.0 * p_f.sqrt();
        let ln_p = p_f.ln();
        *sum_ln_p += ln_p;

        let table = &BSD_NP_TABLE[ROW];
        let coords = [
            (a0_m, b0_m, nb0_m),
            (a1_m, b0_m, nb0_m),
            (a0_m, b1_m, nb1_m),
            (a1_m, b1_m, nb1_m),
        ];
        for (slot, (am, bm, nbm)) in acc.iter_mut().zip(coords) {
            let n_pos = table[am * p_u + bm] as i64;
            let n_neg = table[am * p_u + nbm] as i64;
            let a_pos = P + 1 - n_pos;
            let a_neg = P + 1 - n_neg;
            slot.l_pos *= p_f / (n_pos as f64).max(1.0);
            slot.l_neg *= p_f / (n_neg as f64).max(1.0);
            let norm_ap = (0.5 * (a_pos + a_neg) as f64 / hasse_bound).clamp(-1.0, 1.0);
            slot.sum_trace += norm_ap;
            slot.sum_bm += (-norm_ap) * ln_p;
        }
    }

    /// Evalúa simultáneamente los 4 vértices del retículo modular 2x2 reutilizando
    /// `rem_euclid`, `sqrt` y `ln` una vez por primo sobre tablas constantes.
    #[inline]
    fn eval_modular_lattice_2x2(a0: i64, b0: i64) -> [(f64, f64, f64); 4] {
        let mut acc = [LatticeAcc::new(); 4];
        let mut sum_ln_p = 0.0_f64;
        Self::eval_modular_lattice_prime::<0, 3>(&mut acc, &mut sum_ln_p, a0, b0);
        Self::eval_modular_lattice_prime::<1, 5>(&mut acc, &mut sum_ln_p, a0, b0);
        Self::eval_modular_lattice_prime::<2, 7>(&mut acc, &mut sum_ln_p, a0, b0);
        Self::eval_modular_lattice_prime::<3, 11>(&mut acc, &mut sum_ln_p, a0, b0);
        Self::eval_modular_lattice_prime::<4, 13>(&mut acc, &mut sum_ln_p, a0, b0);
        Self::eval_modular_lattice_prime::<5, 17>(&mut acc, &mut sum_ln_p, a0, b0);
        Self::eval_modular_lattice_prime::<6, 19>(&mut acc, &mut sum_ln_p, a0, b0);
        Self::eval_modular_lattice_prime::<7, 23>(&mut acc, &mut sum_ln_p, a0, b0);
        [
            acc[0].finalize(sum_ln_p),
            acc[1].finalize(sum_ln_p),
            acc[2].finalize(sum_ln_p),
            acc[3].finalize(sum_ln_p),
        ]
    }

    /// Evalúa directamente una curva elíptica $E: y^2 = x^3 + a x + b$ y el punto $(x, y)$
    /// del espacio de fases en stack (`zero-alloc`).
    #[inline]
    pub fn evaluate_weierstrass_curve(
        a: f64,
        b: f64,
        x_phase: f64,
        y_phase: f64,
    ) -> BirchSwinnertonDyerMetrics {
        if !a.is_finite() || !b.is_finite() {
            return BirchSwinnertonDyerMetrics::default();
        }
        let a_safe = a.clamp(-10.0, 10.0);
        let b_safe = b.clamp(-10.0, 10.0);

        // 1. Discriminante modular Delta = -16 * (4 a^3 + 27 b^2) e invariante j(E)
        let inner = 4.0 * a_safe * a_safe * a_safe + 27.0 * b_safe * b_safe;
        let discriminant = -16.0 * inner;
        let denom = if inner.abs() < 1e-9 {
            if inner >= 0.0 {
                1e-9
            } else {
                -1e-9
            }
        } else {
            inner
        };
        let j_invariant = (1728.0 * 4.0 * a_safe.powi(3) / denom).clamp(-1e6, 1e6);

        // Salud topológica de no-singularidad: Delta = 0 es una cúspide o nodo singular
        let non_singularity = bsd_hermite_c1(discriminant.abs(), 1e-3, 16.0);

        // 2. Interpolación bilineal C^1 Hermite sobre el retículo modular 2x2 (G8-OMEGA-06):
        // Elimina los escalones C^0 de redondeo entero `.round()` preservando suavidad C^1
        // e invarianza par exacta bajo reflexión de espejo b -> -b.
        let u = a_safe * 5.0;
        let v = b_safe.abs() * 5.0;
        let a0_f = u.floor();
        let b0_f = v.floor();
        let a0 = a0_f as i64;
        let b0 = b0_f as i64;
        let wa = bsd_hermite_c1(u - a0_f, 0.0, 1.0);
        let wb = bsd_hermite_c1(v - b0_f, 0.0, 1.0);

        let [(l00, t00, m00), (l10, t10, m10), (l01, t01, m01), (l11, t11, m11)] =
            Self::eval_modular_lattice_2x2(a0, b0);

        let w00 = (1.0 - wa) * (1.0 - wb);
        let w10 = wa * (1.0 - wb);
        let w01 = (1.0 - wa) * wb;
        let w11 = wa * wb;

        let l_value_at_one = (w00 * l00 + w10 * l10 + w01 * l01 + w11 * l11).clamp(0.05, 20.0);
        let frobenius_trace_norm = (w00 * t00 + w10 * t10 + w01 * t01 + w11 * t11).clamp(-1.0, 1.0);
        let mestre_slope = w00 * m00 + w10 * m10 + w01 * m01 + w11 * m11;

        // 3. Proxy continuo del rango analítico de Birch y Swinnerton-Dyer r_BSD:
        // Combina la pendiente logarítmica de Birch-Mestre y el anulamiento de L_K(E, 1) -> 0
        let vanishing_order = (1.0 / (l_value_at_one + 0.25)).clamp(0.0, 2.5);
        let analytic_rank_proxy = (non_singularity
            * (0.60 * vanishing_order + 0.80 * (mestre_slope + 0.5).max(0.0)))
        .clamp(0.0, 2.5);

        // 4. Corriente restauradora elíptica impar bajo el espejo (G8-OMEGA-02):
        // Bajo (x, y) -> (-x, -y), el gradiente restaurador cúbico -x * (x^2 + 0.5 * |a|)
        // y el impulso cinético +y cambian ambos de signo, garantizando J(-x, -y) = -J(x, y).
        let x_s = if x_phase.is_finite() {
            x_phase.clamp(-4.0, 4.0)
        } else {
            0.0
        };
        let y_s = if y_phase.is_finite() {
            y_phase.clamp(-4.0, 4.0)
        } else {
            0.0
        };
        let potential_grad = -x_s * (x_s * x_s + a_safe.abs() * 0.5) * 0.15 + y_s * 0.45;
        let bsd_restoring_current = (potential_grad.tanh() * non_singularity).clamp(-1.0, 1.0);

        // 5. Modulador continuo C^1 Hermite de convicción en [0.30, 1.15]:
        // Si la curva colapsa a una singularidad (Delta -> 0), atenúa a 0.30;
        // si es no-singular con rango analítico positivo (generadores persistentes), bonifica hasta 1.15.
        let rank_health = bsd_hermite_c1(analytic_rank_proxy, 0.15, 1.25);
        let combined_health = (0.55 * non_singularity + 0.45 * rank_health).clamp(0.0, 1.0);
        let smooth_mod = bsd_hermite_c1(combined_health, 0.0, 1.0);
        let bsd_conviction_modulation = (0.30 + 0.85 * smooth_mod).clamp(0.30, 1.15);

        BirchSwinnertonDyerMetrics {
            weierstrass_a: a_safe,
            weierstrass_b: b_safe,
            discriminant,
            j_invariant,
            l_value_at_one,
            frobenius_trace_norm,
            analytic_rank_proxy,
            non_singularity,
            bsd_restoring_current,
            bsd_conviction_modulation,
        }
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

        fn next_i64_wide(&mut self) -> i64 {
            self.next_u64() as i64
        }

        fn next_f64_range(&mut self, scale: f64) -> f64 {
            let bits = (self.next_u64() >> 11) as f64;
            ((bits / 9_007_199_254_740_992.0) * 2.0 - 1.0) * scale
        }
    }

    const fn legendre_symbol_antiguo(n: i64, p: i64) -> i64 {
        let rem = n.rem_euclid(p);
        if rem == 0 {
            return 0;
        }
        let mut row = 0;
        while row < BSD_NUM_PRIMES {
            if p == BSD_ODD_PRIMES[row] {
                return BSD_QUADRATIC_CHARACTERS[row][rem as usize] as i64;
            }
            row += 1;
        }
        let euler = mod_pow_i64(rem, (p - 1) / 2, p);
        if euler == 1 {
            1
        } else {
            -1
        }
    }

    const fn frobenius_trace_mod_p_antiguo(a_int: i64, b_int: i64, p: i64) -> (i64, i64) {
        let a_mod = a_int.rem_euclid(p);
        let b_mod = b_int.rem_euclid(p);
        let mut n_p = 1_i64;
        let mut x = 0_i64;
        while x < p {
            let x2 = (x * x).rem_euclid(p);
            let x3 = (x2 * x).rem_euclid(p);
            let rhs = (x3 + a_mod * x + b_mod).rem_euclid(p);
            let leg = legendre_symbol_antiguo(rhs, p);
            n_p += 1 + leg;
            x += 1;
        }
        let a_p = p + 1 - n_p;
        (n_p, a_p)
    }

    fn eval_modular_lattice_vertex_antiguo(a_int: i64, b_int: i64) -> (f64, f64, f64) {
        let mut l_prod_pos = 1.0_f64;
        let mut l_prod_neg = 1.0_f64;
        let mut sum_norm_trace = 0.0_f64;
        let mut sum_birch_mestre = 0.0_f64;
        let mut sum_ln_p = 0.0_f64;

        for &p in BSD_ODD_PRIMES.iter() {
            let (n_p_pos, a_p_pos) = frobenius_trace_mod_p_antiguo(a_int, b_int, p);
            let (n_p_neg, a_p_neg) = frobenius_trace_mod_p_antiguo(a_int, -b_int, p);
            let p_f = p as f64;
            l_prod_pos *= p_f / (n_p_pos as f64).max(1.0);
            l_prod_neg *= p_f / (n_p_neg as f64).max(1.0);

            let hasse_bound = 2.0 * p_f.sqrt();
            let norm_ap = (0.5 * (a_p_pos + a_p_neg) as f64 / hasse_bound).clamp(-1.0, 1.0);
            sum_norm_trace += norm_ap;

            let ln_p = p_f.ln();
            sum_birch_mestre += (-norm_ap) * ln_p;
            sum_ln_p += ln_p;
        }

        let l_val = (0.5 * (l_prod_pos + l_prod_neg)).clamp(0.05, 20.0);
        let trace_norm = (sum_norm_trace / (BSD_NUM_PRIMES as f64)).clamp(-1.0, 1.0);
        let mestre_slope = if sum_ln_p > 0.0 {
            sum_birch_mestre / sum_ln_p
        } else {
            0.0
        };
        (l_val, trace_norm, mestre_slope)
    }

    fn eval_lattice_2x2_antiguo(a0: i64, b0: i64) -> [(f64, f64, f64); 4] {
        [
            eval_modular_lattice_vertex_antiguo(a0, b0),
            eval_modular_lattice_vertex_antiguo(a0 + 1, b0),
            eval_modular_lattice_vertex_antiguo(a0, b0 + 1),
            eval_modular_lattice_vertex_antiguo(a0 + 1, b0 + 1),
        ]
    }

    #[test]
    fn bsd_exactitud_entera_y_bits_vs_antiguo_5500_casos_lcg() {
        let mut rng = Lcg(0xB5D0_F123_9876_5432);
        let primes_con_fallback = [3_i64, 5, 7, 11, 13, 17, 19, 23, 29];
        let mut p_slot = 0usize;

        for case_id in 0..5_500usize {
            let p = primes_con_fallback[p_slot];
            p_slot += 1;
            if p_slot == primes_con_fallback.len() {
                p_slot = 0;
            }
            let (a_int, b_int) = match case_id & 3 {
                0 => (
                    (rng.next_i64_wide() % 100) - 50,
                    (rng.next_i64_wide() % 100) - 50,
                ),
                1 => (rng.next_i64_wide() >> 20, rng.next_i64_wide() >> 20),
                2 => (rng.next_i64_wide(), rng.next_i64_wide()),
                _ => (
                    -((rng.next_u64() & 0xFFFF) as i64),
                    -((rng.next_u64() & 0xFFFF) as i64),
                ),
            };
            assert_eq!(
                legendre_symbol(a_int, p),
                legendre_symbol_antiguo(a_int, p),
                "case {case_id}: legendre({a_int}, {p})"
            );
            assert_eq!(
                legendre_symbol(b_int, p),
                legendre_symbol_antiguo(b_int, p),
                "case {case_id}: legendre({b_int}, {p})"
            );
            assert_eq!(
                frobenius_trace_mod_p(a_int, b_int, p),
                frobenius_trace_mod_p_antiguo(a_int, b_int, p),
                "case {case_id}: frobenius({a_int}, {b_int}, {p})"
            );
        }

        let extreme_ints = [
            i64::MIN,
            i64::MIN + 1,
            -1_000_000_000_000,
            -1,
            0,
            1,
            1_000_000_000_000,
            i64::MAX - 1,
            i64::MAX,
        ];
        for &p in &primes_con_fallback {
            for &a_edge in &extreme_ints {
                assert_eq!(
                    legendre_symbol(a_edge, p),
                    legendre_symbol_antiguo(a_edge, p)
                );
                for &b_edge in &extreme_ints {
                    assert_eq!(
                        frobenius_trace_mod_p(a_edge, b_edge, p),
                        frobenius_trace_mod_p_antiguo(a_edge, b_edge, p),
                        "edge a={a_edge}, b={b_edge}, p={p}"
                    );
                }
            }
        }

        for case_id in 0..5_500usize {
            let a = rng.next_f64_range(12.0);
            let b = rng.next_f64_range(12.0);
            let a0 = (a.clamp(-10.0, 10.0) * 5.0).floor() as i64;
            let b0 = (b.clamp(-10.0, 10.0).abs() * 5.0).floor() as i64;
            let got = BirchSwinnertonDyerEngine::eval_modular_lattice_2x2(a0, b0);
            let exp = eval_lattice_2x2_antiguo(a0, b0);
            for (v_idx, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
                assert_eq!(g.0.to_bits(), e.0.to_bits(), "case {case_id} v{v_idx}: l");
                assert_eq!(g.1.to_bits(), e.1.to_bits(), "case {case_id} v{v_idx}: t");
                assert_eq!(g.2.to_bits(), e.2.to_bits(), "case {case_id} v{v_idx}: m");
            }
            let x = rng.next_f64_range(5.0);
            let y = rng.next_f64_range(5.0);
            let m = BirchSwinnertonDyerEngine::evaluate_weierstrass_curve(a, b, x, y);
            assert!(m.l_value_at_one.is_finite() && m.bsd_conviction_modulation.is_finite());
        }

        let edge_coords = [
            (0_i64, 0_i64),
            (-50, 0),
            (50, 50),
            (-1, 1),
            (i64::MIN, 0),
            (i64::MAX - 1, 50),
        ];
        for (idx, &(a0, b0)) in edge_coords.iter().enumerate() {
            let got = BirchSwinnertonDyerEngine::eval_modular_lattice_2x2(a0, b0);
            let exp = eval_lattice_2x2_antiguo(a0, b0);
            for (v_idx, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
                assert_eq!(g.0.to_bits(), e.0.to_bits(), "edge {idx} v{v_idx}: l");
                assert_eq!(g.1.to_bits(), e.1.to_bits(), "edge {idx} v{v_idx}: t");
                assert_eq!(g.2.to_bits(), e.2.to_bits(), "edge {idx} v{v_idx}: m");
            }
        }

        let edge_curves = [
            (0.0, 0.0, 0.0, 0.0),
            (-0.0, -0.0, -0.0, -0.0),
            (-10.0, -10.0, -4.0, -4.0),
            (10.0, 10.0, 4.0, 4.0),
            (0.0, 1e-12, 0.0, 0.0),
            (f64::NAN, 1.0, 0.5, 0.5),
            (1.0, f64::INFINITY, f64::NAN, f64::NEG_INFINITY),
            (-6.0, -6.0, f64::NEG_INFINITY, f64::INFINITY),
        ];
        for &(a, b, x, y) in &edge_curves {
            let m = BirchSwinnertonDyerEngine::evaluate_weierstrass_curve(a, b, x, y);
            assert!(m.l_value_at_one.is_finite() && m.bsd_conviction_modulation.is_finite());
        }

        let mut engine = BirchSwinnertonDyerEngine::new();
        for &n_steps in &[1usize, 2, 3, 24, 30] {
            let mut m = BirchSwinnertonDyerMetrics::default();
            for step in 0..n_steps {
                let x = rng.next_f64_range(4.5);
                let y = rng.next_f64_range(4.5);
                m = engine.observe_phase_point(x, y);
                if step == 0 && !m.bsd_conviction_modulation.is_finite() {
                    panic!("expected finite metrics");
                }
            }
            assert!(m.l_value_at_one.is_finite());
        }
    }

    #[test]
    fn bsd_tablas_constantes_revisadas() {
        assert!(
            BSD_NUM_PRIMES == 8
                && BSD_ODD_PRIMES[0] == 3
                && BSD_ODD_PRIMES[1] == 5
                && BSD_ODD_PRIMES[2] == 7
                && BSD_ODD_PRIMES[3] == 11
                && BSD_ODD_PRIMES[4] == 13
                && BSD_ODD_PRIMES[5] == 17
                && BSD_ODD_PRIMES[6] == 19
                && BSD_ODD_PRIMES[7] == 23
        );
    }
}
