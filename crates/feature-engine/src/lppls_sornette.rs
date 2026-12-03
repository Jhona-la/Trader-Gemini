//! LPPLS de Sornette: detector de criticidad log-periódica (mandato §11.7,
//! GLM-189). «Procesos auto-excitados de Hawkes multivariantes acoplados
//! con ecuaciones log-periódicas de ley de potencia (LPPLS de Sornette)
//! para anticipar puntos críticos de ruptura» — la cadena Hawkes YA vive
//! aquí (`hawkes.rs`/`hawkes_cross.rs`, GLM quinta ola); este módulo es la
//! pieza que faltaba de esa frase: el ajustador LPPLS.
//!
//! Verificación previa (norma GLM-186): LPPLS/Sornette = 0 apariciones en
//! main. Este núcleo es la primera implementación.
//!
//! **Modelo** (forma linealizada estándar de Zhou–Sornette): con
//! u = (t_c − t)/T_w el tiempo normalizado al futuro crítico,
//!
//!   p(t) = A + B·u^m + C·u^m·cos(ω·ln u + φ)
//!        = A + B·u^m + C1·u^m·cos(ω·ln u) + C2·u^m·sin(ω·ln u)
//!
//! (A, B, C1, C2) son LINEALES dado (t_c, m, ω): se resuelven por
//! ecuaciones normales 4×4 con pivoteo parcial (sin dependencias). La
//! grilla (t_c, m, ω) es la calibración inicial documentada del rango
//! empírico de Sornette: m ∈ {0.2, 0.4, 0.6}, ω ∈ {5..13} (la frecuencia
//! log-periódica universal ω ≈ 6.4 ± 1.5, ampliada) y t_c = t_end + δ·T_w
//! con δ ∈ {0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0}.
//!
//! **Evidencia**: fracción de varianza que SOLO la log-periodicidad
//! explica más allá de cualquier tendencia suave: ev = (SSE_lisa −
//! SSE_lppls)/SST con la alternativa lisa [1, u^m, u^{2m}]. La selección
//! del punto de grilla es por MÍNIMO SSE (máxima verosimilitud), NO por
//! máxima evidencia — la evidencia-max elige puntos degenerados donde la
//! alternativa lisa imita la envolvente (medido a mano antes de escribir
//! el núcleo, dos descartes de diseño).
//!
//! **Calibración medida sobre el nulo** (16 caminantes aleatorios
//! deterministas, LCG propio del contrato, σ=0.5, n=256): la evidencia
//! sola alcanza hasta 0.34 y cruza 0.10 en ~la mitad de las
//! realizaciones — la evidencia SOLA no es un detector. `estable`
//! (unanimidad de tres ventanas ancladas al final: completa, 75 % y
//! 50 % — ω ±2 bins, m ±0.4, t_c absoluo ±35 % del horizonte menor) NO
//! disparó en ninguna de las 16 realizaciones del nulo. La señal
//! compuesta documentada es `evidencia ≥ 0.10 && estable`; su consumo
//! natural es ACOPLADO al radio de ramificación κ de Hawkes (como pide
//! el §11.7): LPPLS anticipa el CUÁNDO, κ mide el contagio que lo
//! alimenta — ofrecido al consejo para el wiring.
//!
//! **Causalidad**: sólo la ventana dada; t_c es SIEMPRE futuro
//! (t_c > t_último + δ_mín·T_w). Coste: 3 ventanas × 243 puntos de
//! grilla × O(n) ≈ 1.5 Mflop por llamada — trivial a cadencia %64.
//!
//! **Honestidad numérica**: entradas no finitas/≤0 ⇒ Err (fall-closed,
//! jamás se inyecta cero); SST=0 (serie constante) ⇒ Err; ajuste singular
//! en un punto de grilla ⇒ ese punto se salta. El ajuste de ventana
//! completa recupera (t_c, m, ω) EXACTOS en sintética de mercado con
//! ruido (certificado en el contrato); en señal débil la evidencia cae
//! bajo el umbral SIN fabricar confianza — el estadístico responde a la
//! física, no al deseo.

/// Exponentes de la ley de potencias (rango empírico Sornette m ∈ (0,1)).
pub const GRID_M: [f64; 3] = [0.2, 0.4, 0.6];
/// Frecuencias log-periódicas (rango empírico ω ≈ 6.4 ± 1.5, ampliado).
pub const GRID_OMEGA: [f64; 9] = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0];
/// Horizontes críticos como fracción de la ventana (t_c = t_end + δ·T_w).
pub const GRID_DELTA_TC: [f64; 9] = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0];
/// Umbral de evidencia de la ventana completa (calibración medida).
pub const UMBRAL_EVIDENCIA: f64 = 0.10;
/// Umbral de evidencia de las ventanas de cola para la unanimidad.
pub const UMBRAL_EVIDENCIA_COLA: f64 = 0.05;
/// Longitud mínima de serie (las ventanas de cola necesitan masa).
pub const MIN_MUESTRAS: usize = 64;
/// Tamaño máximo de ventana atendido por los buffers en pila. Por encima
/// se conserva el camino anterior con `Vec` (mismo resultado, sin pánico).
const MAX_N: usize = 256;

/// Informe del ajuste LPPLS de una ventana de precios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InformeLppls {
    /// t_c estimado ADELANTE de la última muestra, en milisegundos
    /// (δ̂·T_w·paso_ms del ajuste de ventana completa).
    pub t_c_ms_adelante: f64,
    /// Exponente de la ley de potencias m̂ (bin de la grilla).
    pub m: f64,
    /// Frecuencia log-periódica ω̂ (bin de la grilla).
    pub omega: f64,
    /// Evidencia de la ventana completa: fracción de varianza que SÓLO
    /// la log-periodicidad explica más allá de la tendencia suave. NO
    /// usar sola: cruza el umbral en ~la mitad de los caminantes
    /// medidos (calibración en la cabecera del módulo).
    pub evidencia: f64,
    /// Evidencia de la ventana de cola 75 % (anclada al final).
    pub evidencia_cola75: f64,
    /// Evidencia de la ventana de cola 50 % (anclada al final).
    pub evidencia_cola50: f64,
    /// Unanimidad de las tres ventanas ancladas al final con evidencia
    /// sobre los umbrales. 0/16 en el nulo caminante medido. La señal
    /// compuesta documentada es `evidencia >= UMBRAL_EVIDENCIA &&
    /// estable`.
    pub estable: bool,
    /// Muestras de la ventana completa.
    pub n: usize,
}

/// Ajuste de UNA ventana: mejor (t_c, m, ω) por mínimo SSE.
#[derive(Debug, Clone, Copy)]
struct AjusteVentana {
    /// t_c absoluto en unidades de muestra GLOBAL (t0 + local).
    t_c_abs: f64,
    m: f64,
    omega: f64,
    evidencia: f64,
}

/// Resuelve un sistema lineal denso k×k (k ≤ 4, almacenado en arreglos
/// fijos) por Gauss–Jordan con pivoteo parcial. `None` si singular
/// (pivote < 1e-12): el punto de grilla se salta, sin pánico (RB-P1).
/// `k` parametrizado: la base lisa tiene rango 3 y su 4ª columna es CERO
/// — un solver 4×4 rígido moriría en el pivote nulo (cazado por el
/// oráculo local ANTES del push).
fn resolver(mat: [[f64; 4]; 4], rhs: [f64; 4], k: usize) -> Option<[f64; 4]> {
    let mut a = mat;
    let mut b = rhs;
    for c in 0..k {
        let mut piv = c;
        for r in (c + 1)..k {
            if a[r][c].abs() > a[piv][c].abs() {
                piv = r;
            }
        }
        if a[piv][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        let pivot = a[c];
        let b_c = b[c];
        for (r, row) in a.iter_mut().enumerate().take(k) {
            if r != c {
                let f = row[c] / pivot[c];
                for (col, value) in row.iter_mut().enumerate().skip(c) {
                    *value -= f * pivot[col];
                }
                b[r] -= f * b_c;
            }
        }
    }
    let mut x = [0.0f64; 4];
    for i in 0..k {
        x[i] = b[i] / a[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Fila de la matriz de diseño en u con parámetro m (y ω si `periodica`).
/// Liza: [1, u^m, u^{2m}, 0]; periódica: [1, u^m, u^m·cos, u^m·sin].
fn fila_design(u_i: f64, m: f64, omega: f64, periodica: bool) -> [f64; 4] {
    let um = u_i.powf(m);
    if periodica {
        let fase = omega * u_i.max(1e-300).ln();
        [1.0, um, um * fase.cos(), um * fase.sin()]
    } else {
        [1.0, um, um * um, 0.0]
    }
}

/// SSE del ajuste lineal por mínimos cuadrados con la base dada (3
/// columnas lizas o 4 periódicas). `None` si el sistema es singular o el
/// SSE no es finito.
fn sse_base(y: &[f64], u: &[f64], m: f64, omega: f64, periodica: bool) -> Option<f64> {
    let n = y.len();
    let k = if periodica { 4 } else { 3 };
    let mut xt_x = [[0.0f64; 4]; 4];
    let mut xt_y = [0.0f64; 4];
    for i in 0..n {
        let x = fila_design(u[i], m, omega, periodica);
        for r in 0..k {
            xt_y[r] += x[r] * y[i];
            for c in 0..k {
                xt_x[r][c] += x[r] * x[c];
            }
        }
    }
    let coef = resolver(xt_x, xt_y, k)?;
    let mut sse = 0.0f64;
    for i in 0..n {
        let x = fila_design(u[i], m, omega, periodica);
        let mut pred = 0.0f64;
        for r in 0..k {
            pred += coef[r] * x[r];
        }
        let e = y[i] - pred;
        sse += e * e;
    }
    if sse.is_finite() {
        Some(sse)
    } else {
        None
    }
}

/// Construye el vector u = (t_c − t)/T_w de la ventana (tiempo en
/// unidades de muestra global; t_c SIEMPRE futuro).
fn vector_u(n: usize, t0: usize, t_c: f64) -> Vec<f64> {
    let tw = (n - 1) as f64;
    (0..n).map(|i| (t_c - (t0 + i) as f64) / tw).collect()
}

/// Fila de diseño con valores ya calculados: `um = u^m` y, en la base
/// periódica, `um_cos = um*cos(omega*ln u)` y `um_sin = um*sin(omega*ln u)`.
/// Mismos operandos y mismo orden que `fila_design`.
#[inline(always)]
fn fila_design_opt(um: f64, periodica: bool, um_cos: f64, um_sin: f64) -> [f64; 4] {
    if periodica {
        [1.0, um, um_cos, um_sin]
    } else {
        [1.0, um, um * um, 0.0]
    }
}

/// Suma `sum_{i=0..n} (1.0 * y[i])` en orden estricto desde `0.0` (P3).
#[cfg(test)]
#[inline(always)]
fn suma_xty0(y: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for &yi in y {
        acc += 1.0 * yi;
    }
    acc
}

/// Plan precalculado de eliminación Gauss–Jordan 3×3 sobre `xt_x` (base lisa).
/// `factors[c]` guarda los 2 multiplicadores fuera de la diagonal para la
/// columna `c`: `c=0 -> [r1, r2]`, `c=1 -> [r0, r2]`, `c=2 -> [r0, r1]`.
#[derive(Clone, Copy)]
struct PlanGauss3 {
    factors: [[f64; 2]; 3],
    diag: [f64; 3],
    piv: [u8; 3],
    singular: bool,
}

impl PlanGauss3 {
    fn desde_xt_x(mat: [[f64; 3]; 3]) -> Self {
        let mut a = mat;
        let mut piv_out = [0u8; 3];
        let mut factors = [[0.0f64; 2]; 3];
        let mut diag = [0.0f64; 3];

        for c in 0..3 {
            let mut piv = c;
            let mut piv_abs = a[c][c].abs();
            for (r, row) in a.iter().enumerate().skip(c + 1) {
                let cand_abs = row[c].abs();
                if cand_abs > piv_abs {
                    piv = r;
                    piv_abs = cand_abs;
                }
            }
            if piv_abs < 1e-12 {
                return Self {
                    factors,
                    diag,
                    piv: piv_out,
                    singular: true,
                };
            }
            piv_out[c] = piv as u8;
            a.swap(c, piv);
            let pivot = a[c];
            let mut dst = 0usize;
            for (r, row) in a.iter_mut().enumerate() {
                if r != c {
                    let f = row[c] / pivot[c];
                    if let Some(slot) = factors[c].get_mut(dst) {
                        *slot = f;
                    }
                    dst += 1;
                    for (col, value) in row.iter_mut().enumerate().skip(c) {
                        *value -= f * pivot[col];
                    }
                }
            }
        }

        for (i, d_slot) in diag.iter_mut().enumerate() {
            *d_slot = a[i][i];
        }

        Self {
            factors,
            diag,
            piv: piv_out,
            singular: false,
        }
    }
}

/// Plan precalculado de eliminación Gauss–Jordan 4×4 sobre `xt_x` (base periódica).
/// `factors[c]` guarda los 3 multiplicadores fuera de la diagonal para la
/// columna `c`: `c=0 -> [r1, r2, r3]`, `c=1 -> [r0, r2, r3]`,
/// `c=2 -> [r0, r1, r3]`, `c=3 -> [r0, r1, r2]`.
#[derive(Clone, Copy)]
struct PlanGauss4 {
    factors: [[f64; 3]; 4],
    diag: [f64; 4],
    piv: [u8; 4],
    singular: bool,
}

impl PlanGauss4 {
    fn desde_xt_x(mat: [[f64; 4]; 4]) -> Self {
        let mut a = mat;
        let mut piv_out = [0u8; 4];
        let mut factors = [[0.0f64; 3]; 4];
        let mut diag = [0.0f64; 4];

        for c in 0..4 {
            let mut piv = c;
            let mut piv_abs = a[c][c].abs();
            for (r, row) in a.iter().enumerate().skip(c + 1) {
                let cand_abs = row[c].abs();
                if cand_abs > piv_abs {
                    piv = r;
                    piv_abs = cand_abs;
                }
            }
            if piv_abs < 1e-12 {
                return Self {
                    factors,
                    diag,
                    piv: piv_out,
                    singular: true,
                };
            }
            piv_out[c] = piv as u8;
            a.swap(c, piv);
            let pivot = a[c];
            let mut dst = 0usize;
            for (r, row) in a.iter_mut().enumerate() {
                if r != c {
                    let f = row[c] / pivot[c];
                    if let Some(slot) = factors[c].get_mut(dst) {
                        *slot = f;
                    }
                    dst += 1;
                    for (col, value) in row.iter_mut().enumerate().skip(c) {
                        *value -= f * pivot[col];
                    }
                }
            }
        }

        for (i, d_slot) in diag.iter_mut().enumerate() {
            *d_slot = a[i][i];
        }

        Self {
            factors,
            diag,
            piv: piv_out,
            singular: false,
        }
    }
}

/// Acumula `xt_x = X^T X` 3×3 para la base lisa `[1.0, um, um2]` en orden
/// estricto `i = 0..n` desde `0.0f64`, con las mismas operaciones que `sse_base`.
fn acumular_xt_x_liso(um_buf: &[f64], um2_buf: &[f64]) -> [[f64; 3]; 3] {
    let mut xt_x = [[0.0f64; 3]; 3];
    for (&um, &um2) in um_buf.iter().zip(um2_buf.iter()) {
        let x = [1.0, um, um2];
        for (row_x, &xr) in xt_x.iter_mut().zip(x.iter()) {
            for (cell, &xc) in row_x.iter_mut().zip(x.iter()) {
                *cell += xr * xc;
            }
        }
    }
    xt_x
}

/// Acumula `xt_x = X^T X` 4×4 para la base periódica `[1.0, um, uc, us]` en
/// orden estricto `i = 0..n` desde `0.0f64`, con las mismas operaciones que
/// `sse_base`.
fn acumular_xt_x_per(um_buf: &[f64], um_cos_buf: &[f64], um_sin_buf: &[f64]) -> [[f64; 4]; 4] {
    let mut xt_x = [[0.0f64; 4]; 4];
    for (&um, (&uc, &us)) in um_buf.iter().zip(um_cos_buf.iter().zip(um_sin_buf.iter())) {
        let x = [1.0, um, uc, us];
        for (row_x, &xr) in xt_x.iter_mut().zip(x.iter()) {
            for (cell, &xc) in row_x.iter_mut().zip(x.iter()) {
                *cell += xr * xc;
            }
        }
    }
    xt_x
}

/// Aplica a `b = xt_y` (3×3 liso) las operaciones de `resolver` grabadas en
/// `plan`, sin ramas por fila y con división IEEE-754 directa (`/`, nunca
/// recíproco).
#[inline(always)]
fn resolver_pre_3(plan: &PlanGauss3, rhs: [f64; 3]) -> Option<[f64; 3]> {
    if plan.singular {
        return None;
    }
    let mut b = rhs;

    let p0 = (plan.piv[0] as usize).min(2);
    b.swap(0, p0);
    let b0 = b[0];
    b[1] -= plan.factors[0][0] * b0;
    b[2] -= plan.factors[0][1] * b0;

    let p1 = (plan.piv[1] as usize).min(2);
    b.swap(1, p1);
    let b1 = b[1];
    b[0] -= plan.factors[1][0] * b1;
    b[2] -= plan.factors[1][1] * b1;

    // En pivoteo parcial 3×3, piv[2] es siempre 2.
    let b2 = b[2];
    b[0] -= plan.factors[2][0] * b2;
    b[1] -= plan.factors[2][1] * b2;

    let x = [
        b[0] / plan.diag[0],
        b[1] / plan.diag[1],
        b[2] / plan.diag[2],
    ];
    if x[0].is_finite() && x[1].is_finite() && x[2].is_finite() {
        Some(x)
    } else {
        None
    }
}

/// Aplica a `b = xt_y` (4×4 periódico) las operaciones de `resolver` grabadas en
/// `plan`, sin ramas por fila y con división IEEE-754 directa (`/`, nunca
/// recíproco).
#[inline(always)]
fn resolver_pre_4(plan: &PlanGauss4, rhs: [f64; 4]) -> Option<[f64; 4]> {
    if plan.singular {
        return None;
    }
    let mut b = rhs;

    let p0 = (plan.piv[0] as usize).min(3);
    b.swap(0, p0);
    let b0 = b[0];
    b[1] -= plan.factors[0][0] * b0;
    b[2] -= plan.factors[0][1] * b0;
    b[3] -= plan.factors[0][2] * b0;

    let p1 = (plan.piv[1] as usize).min(3);
    b.swap(1, p1);
    let b1 = b[1];
    b[0] -= plan.factors[1][0] * b1;
    b[2] -= plan.factors[1][1] * b1;
    b[3] -= plan.factors[1][2] * b1;

    let p2 = (plan.piv[2] as usize).min(3);
    b.swap(2, p2);
    let b2 = b[2];
    b[0] -= plan.factors[2][0] * b2;
    b[1] -= plan.factors[2][1] * b2;
    b[3] -= plan.factors[2][2] * b2;

    // En pivoteo parcial 4×4, piv[3] es siempre 3.
    let b3 = b[3];
    b[0] -= plan.factors[3][0] * b3;
    b[1] -= plan.factors[3][1] * b3;
    b[2] -= plan.factors[3][2] * b3;

    let x = [
        b[0] / plan.diag[0],
        b[1] / plan.diag[1],
        b[2] / plan.diag[2],
        b[3] / plan.diag[3],
    ];
    if x[0].is_finite() && x[1].is_finite() && x[2].is_finite() && x[3].is_finite() {
        Some(x)
    } else {
        None
    }
}

/// Par de bases trigonométricas `(u^m·cos, u^m·sin)` para las 8 primeras
/// frecuencias `GRID_OMEGA` de una muestra `i` en disposición AoSoA (128 B).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct ParTrig8 {
    cos: [f64; 8],
    sin: [f64; 8],
}

impl ParTrig8 {
    #[inline(always)]
    fn cero() -> Self {
        Self {
            cos: [0.0; 8],
            sin: [0.0; 8],
        }
    }
}

/// Bloque de 8 carriles `f64` alineado a 64 bytes (2 × YMM en AVX2) para
/// auto-vectorización segura sin `unsafe` ni `std::arch`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Lane8([f64; 8]);

/// Coeficientes `[c0_adj, c1, c2, c3]` para las 9 frecuencias `GRID_OMEGA` de
/// un par `(d, m)`: 8 carriles en `Lane8` y 1 carril escalar (`o = 8`).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct CoefsPeriodicos9 {
    c0_adj8: Lane8,
    c1_8: Lane8,
    c2_8: Lane8,
    c3_8: Lane8,
    c0_adj_cola: f64,
    c1_cola: f64,
    c2_cola: f64,
    c3_cola: f64,
    valido8: [bool; 8],
    valido_cola: bool,
}

impl CoefsPeriodicos9 {
    #[inline(always)]
    fn cero() -> Self {
        Self {
            c0_adj8: Lane8([0.0; 8]),
            c1_8: Lane8([0.0; 8]),
            c2_8: Lane8([0.0; 8]),
            c3_8: Lane8([0.0; 8]),
            c0_adj_cola: 0.0,
            c1_cola: 0.0,
            c2_cola: 0.0,
            c3_cola: 0.0,
            valido8: [false; 8],
            valido_cola: false,
        }
    }
}

/// Pasada 2 lisa con `um2` precalculado y `c0_adj = 0.0 + coef[0]` fuera del
/// bucle (exacto bit a bit para todo `coef[0]` finito).
#[inline(always)]
fn sse_pasada2_lisa(y: &[f64], um_buf: &[f64], um2_buf: &[f64], coef: [f64; 3]) -> Option<f64> {
    let c0_adj = 0.0f64 + coef[0];
    let c1 = coef[1];
    let c2 = coef[2];
    let mut sse = 0.0f64;
    for (&yi, (&umi, &um2i)) in y.iter().zip(um_buf.iter().zip(um2_buf.iter())) {
        let pred = (c0_adj + c1 * umi) + c2 * um2i;
        let e = yi - pred;
        sse += e * e;
    }
    if sse.is_finite() {
        Some(sse)
    } else {
        None
    }
}

/// Pasada 1 periódica fusionada sobre disposición AoSoA para las 9 frecuencias
/// `GRID_OMEGA` seguida de resolución de los 9 sistemas `PlanGauss4`.
/// Acumula `xt_y[2]` y `xt_y[3]` en orden estricto `i = 0..n` sin `mul_add`.
fn pasada1_y_resolver_periodicas(
    y: &[f64],
    trig8: &[ParTrig8],
    trig_cola: &[[f64; 2]],
    planes: &[PlanGauss4; NUM_OMEGA],
    xt_y0: f64,
    xt_y1: f64,
) -> Option<CoefsPeriodicos9> {
    let n = y.len();
    if trig8.len() < n || trig_cola.len() < n || planes.iter().all(|p| p.singular) {
        return None;
    }

    let mut xt_y2_8 = Lane8([0.0f64; 8]);
    let mut xt_y3_8 = Lane8([0.0f64; 8]);
    let mut xt_y2_cola = 0.0f64;
    let mut xt_y3_cola = 0.0f64;

    for (&yi, (par, cola)) in y.iter().zip(trig8.iter().zip(trig_cola.iter())) {
        for ((xt2, xt3), (&uc, &us)) in xt_y2_8
            .0
            .iter_mut()
            .zip(xt_y3_8.0.iter_mut())
            .zip(par.cos.iter().zip(par.sin.iter()))
        {
            *xt2 += uc * yi;
            *xt3 += us * yi;
        }
        xt_y2_cola += cola[0] * yi;
        xt_y3_cola += cola[1] * yi;
    }

    let mut out = CoefsPeriodicos9::cero();
    let mut alguno_valido = false;
    for ((((plan, (&xt2, &xt3)), (c0_s, c1_s)), (c2_s, c3_s)), v_s) in planes
        .iter()
        .take(8)
        .zip(xt_y2_8.0.iter().zip(xt_y3_8.0.iter()))
        .zip(out.c0_adj8.0.iter_mut().zip(out.c1_8.0.iter_mut()))
        .zip(out.c2_8.0.iter_mut().zip(out.c3_8.0.iter_mut()))
        .zip(out.valido8.iter_mut())
    {
        if let Some(coef) = resolver_pre_4(plan, [xt_y0, xt_y1, xt2, xt3]) {
            *c0_s = 0.0f64 + coef[0];
            *c1_s = coef[1];
            *c2_s = coef[2];
            *c3_s = coef[3];
            *v_s = true;
            alguno_valido = true;
        }
    }
    if let Some(coef) = resolver_pre_4(&planes[8], [xt_y0, xt_y1, xt_y2_cola, xt_y3_cola]) {
        out.c0_adj_cola = 0.0f64 + coef[0];
        out.c1_cola = coef[1];
        out.c2_cola = coef[2];
        out.c3_cola = coef[3];
        out.valido_cola = true;
        alguno_valido = true;
    }

    if alguno_valido {
        Some(out)
    } else {
        None
    }
}

/// Pasada 2 periódica fusionada sobre disposición AoSoA para las 9 frecuencias
/// `GRID_OMEGA`. Cada carril `o` inicia en `0.0f64` y acumula `i = 0..n` en
/// orden estricto sin `mul_add`.
fn pasada2_periodica_fusionada(
    y: &[f64],
    um: &[f64],
    trig8: &[ParTrig8],
    trig_cola: &[[f64; 2]],
    coefs: &CoefsPeriodicos9,
) -> [Option<f64>; NUM_OMEGA] {
    let n = y.len();
    if um.len() < n || trig8.len() < n || trig_cola.len() < n {
        return [None; NUM_OMEGA];
    }

    let c0_adj8 = coefs.c0_adj8;
    let c1_8 = coefs.c1_8;
    let c2_8 = coefs.c2_8;
    let c3_8 = coefs.c3_8;
    let c0_c = coefs.c0_adj_cola;
    let c1_c = coefs.c1_cola;
    let c2_c = coefs.c2_cola;
    let c3_c = coefs.c3_cola;

    let mut sse8 = Lane8([0.0f64; 8]);
    let mut sse_cola = 0.0f64;

    for ((&yi, &umi), (par, cola)) in y
        .iter()
        .zip(um.iter())
        .zip(trig8.iter().zip(trig_cola.iter()))
    {
        for (sse_o, (((&c0_o, &c1_o), (&c2_o, &c3_o)), (&uc_o, &us_o))) in sse8.0.iter_mut().zip(
            c0_adj8
                .0
                .iter()
                .zip(c1_8.0.iter())
                .zip(c2_8.0.iter().zip(c3_8.0.iter()))
                .zip(par.cos.iter().zip(par.sin.iter())),
        ) {
            let pred = ((c0_o + c1_o * umi) + c2_o * uc_o) + c3_o * us_o;
            let e = yi - pred;
            *sse_o += e * e;
        }
        let pred_c = ((c0_c + c1_c * umi) + c2_c * cola[0]) + c3_c * cola[1];
        let e_c = yi - pred_c;
        sse_cola += e_c * e_c;
    }

    let mut out = [None; NUM_OMEGA];
    for ((dst, &ok), &sse_val) in out
        .iter_mut()
        .take(8)
        .zip(coefs.valido8.iter())
        .zip(sse8.0.iter())
    {
        if ok && sse_val.is_finite() {
            *dst = Some(sse_val);
        }
    }
    if coefs.valido_cola && sse_cola.is_finite() {
        out[8] = Some(sse_cola);
    }
    out
}

#[inline(always)]
fn sse_pasada2<const PERIODICA: bool>(
    y: &[f64],
    um_buf: &[f64],
    um_cos_buf: &[f64],
    um_sin_buf: &[f64],
    coef: [f64; 4],
) -> Option<f64> {
    let k = if PERIODICA { 4 } else { 3 };
    let um_cos_iter = if PERIODICA { um_cos_buf } else { um_buf };
    let um_sin_iter = if PERIODICA { um_sin_buf } else { um_buf };
    let mut sse = 0.0f64;
    for (&yi, (&um, (&uc, &us))) in y.iter().zip(
        um_buf
            .iter()
            .zip(um_cos_iter.iter().zip(um_sin_iter.iter())),
    ) {
        let x = fila_design_opt(um, PERIODICA, uc, us);
        let mut pred = 0.0f64;
        for (&cr, &xr) in coef.iter().zip(x.iter()).take(k) {
            pred += cr * xr;
        }
        let e = yi - pred;
        sse += e * e;
    }
    if sse.is_finite() {
        Some(sse)
    } else {
        None
    }
}

/// SSE con la misma aritmética que `sse_base`, reutilizando `xt_y[0]` (y
/// opcionalmente `xt_y[1]` cuando `CALC_XTY1` es `false`) en orden estricto
/// `i = 0..n` desde `0.0`. Devuelve `(sse, xt_y[1])`.
fn sse_base_con_xty<const PERIODICA: bool, const CALC_XTY1: bool>(
    y: &[f64],
    um_buf: &[f64],
    um_cos_buf: &[f64],
    um_sin_buf: &[f64],
    xt_y0: f64,
    xt_y1_in: f64,
) -> (Option<f64>, f64) {
    let n = y.len();
    if um_buf.len() < n || (PERIODICA && (um_cos_buf.len() < n || um_sin_buf.len() < n)) {
        return (None, 0.0);
    }
    let k = if PERIODICA { 4 } else { 3 };
    let mut xt_x = [[0.0f64; 4]; 4];
    let mut xt_y = [xt_y0, if CALC_XTY1 { 0.0 } else { xt_y1_in }, 0.0, 0.0];
    let um_cos_iter = if PERIODICA { um_cos_buf } else { um_buf };
    let um_sin_iter = if PERIODICA { um_sin_buf } else { um_buf };

    for (&yi, (&um, (&uc, &us))) in y.iter().zip(
        um_buf
            .iter()
            .zip(um_cos_iter.iter().zip(um_sin_iter.iter())),
    ) {
        let x = fila_design_opt(um, PERIODICA, uc, us);
        if CALC_XTY1 {
            xt_y[1] += x[1] * yi;
        }
        xt_y[2] += x[2] * yi;
        if PERIODICA {
            xt_y[3] += x[3] * yi;
        }
        for r in 0..k {
            for c in 0..k {
                xt_x[r][c] += x[r] * x[c];
            }
        }
    }

    let xt_y1_out = xt_y[1];
    let Some(coef) = resolver(xt_x, xt_y, k) else {
        return (None, xt_y1_out);
    };

    let sse_opt = sse_pasada2::<PERIODICA>(y, um_buf, um_cos_buf, um_sin_buf, coef);
    (sse_opt, xt_y1_out)
}

/// SSE liso con plan `PlanGauss3` precalculado, `um2` precalculado y reuso de
/// `xt_y[0]`. Aborta inmediatamente si `plan.singular` antes de calcular `xt_y`.
fn sse_lisa_con_plan(
    y: &[f64],
    um_buf: &[f64],
    um2_buf: &[f64],
    xt_y0: f64,
    plan: &PlanGauss3,
) -> (Option<f64>, f64) {
    if plan.singular {
        return (None, 0.0);
    }
    let n = y.len();
    if um_buf.len() < n || um2_buf.len() < n {
        return (None, 0.0);
    }
    let mut xt_y1 = 0.0f64;
    let mut xt_y2 = 0.0f64;
    for (&yi, (&umi, &um2i)) in y.iter().zip(um_buf.iter().zip(um2_buf.iter())) {
        xt_y1 += umi * yi;
        xt_y2 += um2i * yi;
    }

    let Some(coef) = resolver_pre_3(plan, [xt_y0, xt_y1, xt_y2]) else {
        return (None, xt_y1);
    };

    let sse_opt = sse_pasada2_lisa(y, um_buf, um2_buf, coef);
    (sse_opt, xt_y1)
}

/// SSE periódico con plan `PlanGauss4` precalculado y reuso de `xt_y[0]` /
/// `xt_y[1]`. Aborta inmediatamente si `plan.singular` antes de calcular `xt_y`.
#[cfg(test)]
fn sse_per_con_plan(
    y: &[f64],
    um_buf: &[f64],
    um_cos_buf: &[f64],
    um_sin_buf: &[f64],
    xt_y0: f64,
    xt_y1: f64,
    plan: &PlanGauss4,
) -> Option<f64> {
    if plan.singular {
        return None;
    }
    let n = y.len();
    if um_buf.len() < n || um_cos_buf.len() < n || um_sin_buf.len() < n {
        return None;
    }
    let mut xt_y2 = 0.0f64;
    let mut xt_y3 = 0.0f64;
    for (&yi, (&uc, &us)) in y.iter().zip(um_cos_buf.iter().zip(um_sin_buf.iter())) {
        xt_y2 += uc * yi;
        xt_y3 += us * yi;
    }
    let coef = resolver_pre_4(plan, [xt_y0, xt_y1, xt_y2, xt_y3])?;
    sse_pasada2::<true>(y, um_buf, um_cos_buf, um_sin_buf, coef)
}

/// SSE con la misma aritmética que `sse_base`, leyendo de buffers los
/// valores ya calculados (`um`, `um*cos`, `um*sin`). `None` en los mismos
/// casos (sistema singular o SSE no finito).
#[cfg(test)]
fn sse_base_opt(
    y: &[f64],
    periodica: bool,
    um_buf: &[f64],
    um_cos_buf: &[f64],
    um_sin_buf: &[f64],
) -> Option<f64> {
    let xt_y0 = suma_xty0(y);
    if periodica {
        sse_base_con_xty::<true, true>(y, um_buf, um_cos_buf, um_sin_buf, xt_y0, 0.0).0
    } else {
        sse_base_con_xty::<false, true>(y, um_buf, um_cos_buf, um_sin_buf, xt_y0, 0.0).0
    }
}

/// Escribe u = (t_c − t)/T_w en un buffer de pila. Sólo para `n <= MAX_N`.
#[inline(always)]
fn vector_u_buf(n: usize, t0: usize, t_c: f64, buf: &mut [f64; MAX_N]) {
    let tw = (n - 1) as f64;
    for (i, slot) in buf.iter_mut().enumerate().take(n) {
        *slot = (t_c - (t0 + i) as f64) / tw;
    }
}

const NUM_DELTA_TC: usize = GRID_DELTA_TC.len();
const NUM_M: usize = GRID_M.len();
const NUM_OMEGA: usize = GRID_OMEGA.len();
const N_VENTANA_FULL: usize = MAX_N;
const T0_VENTANA_COLA75: usize = N_VENTANA_FULL / 4;
const N_VENTANA_COLA75: usize = N_VENTANA_FULL - T0_VENTANA_COLA75;
const T0_VENTANA_COLA50: usize = N_VENTANA_FULL / 2;
const N_VENTANA_COLA50: usize = N_VENTANA_FULL - T0_VENTANA_COLA50;

/// Tablas precalculadas de las bases independientes de `y` (P1) y planes
/// Gauss–Jordan precalculados sobre `xt_x` (P2) para una ventana fija
/// `(n, t0)` en disposición contigua para lectura secuencial.
struct TablaVentanaFija {
    n: usize,
    /// `um[d][m][i]`, `NUM_DELTA_TC * NUM_M * n` elementos contiguos.
    um: Box<[f64]>,
    /// `um2[d][m][i]`, `NUM_DELTA_TC * NUM_M * n` elementos contiguos (`um * um`).
    um2: Box<[f64]>,
    /// `trig8[d][m][i]` en disposición AoSoA para las 8 primeras `GRID_OMEGA`.
    trig8: Box<[ParTrig8]>,
    /// `trig_cola[d][m][i]` (`[cos, sin]` de la 9ª frecuencia `omega = 13.0`).
    trig_cola: Box<[[f64; 2]]>,
    /// Planes `PlanGauss3` (`k = 3`) para cada `(d, m)`: 27 por ventana.
    plan_liso: Box<[PlanGauss3]>,
    /// Planes `PlanGauss4` (`k = 4`) para cada `(d, m, omega)`: 243 por ventana.
    plan_periodico: Box<[PlanGauss4]>,
}

impl TablaVentanaFija {
    fn construir(n: usize, t0: usize) -> Self {
        let n = n.min(MAX_N);
        let t_end = (t0 + n.saturating_sub(1)) as f64;
        let tw = n.saturating_sub(1) as f64;
        let mut um_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M * n);
        let mut um2_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M * n);
        let mut trig8_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M * n);
        let mut trig_cola_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M * n);
        let mut plan_liso_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M);
        let mut plan_per_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M * NUM_OMEGA);
        let mut u_buf = [0.0f64; MAX_N];
        let mut ln_u_buf = [0.0f64; MAX_N];
        let mut um_buf = [0.0f64; MAX_N];
        let mut um2_buf = [0.0f64; MAX_N];
        let mut um_cos_buf = [0.0f64; MAX_N];
        let mut um_sin_buf = [0.0f64; MAX_N];

        for &d in GRID_DELTA_TC.iter() {
            let t_c = t_end + d * tw;
            vector_u_buf(n, t0, t_c, &mut u_buf);
            for (ln_slot, &u_val) in ln_u_buf.iter_mut().zip(u_buf.iter()).take(n) {
                *ln_slot = u_val.max(1e-300).ln();
            }
            for &m in GRID_M.iter() {
                for ((um_slot, um2_slot), &u_val) in um_buf
                    .iter_mut()
                    .zip(um2_buf.iter_mut())
                    .zip(u_buf.iter())
                    .take(n)
                {
                    let um = u_val.powf(m);
                    let um2 = um * um;
                    *um_slot = um;
                    *um2_slot = um2;
                    um_vec.push(um);
                    um2_vec.push(um2);
                }
                if let (Some(um_slice), Some(um2_slice)) = (um_buf.get(..n), um2_buf.get(..n)) {
                    let xt_x_liso = acumular_xt_x_liso(um_slice, um2_slice);
                    plan_liso_vec.push(PlanGauss3::desde_xt_x(xt_x_liso));
                }
                let base_dm_i = trig8_vec.len();
                trig8_vec.resize(base_dm_i + n, ParTrig8::cero());
                trig_cola_vec.resize(base_dm_i + n, [0.0f64; 2]);
                for (o_idx, &omega) in GRID_OMEGA.iter().enumerate() {
                    for ((cos_slot, sin_slot), (&um, &ln_u)) in um_cos_buf
                        .iter_mut()
                        .zip(um_sin_buf.iter_mut())
                        .zip(um_buf.iter().zip(ln_u_buf.iter()))
                        .take(n)
                    {
                        let fase = omega * ln_u;
                        *cos_slot = um * fase.cos();
                        *sin_slot = um * fase.sin();
                    }
                    if let (Some(um_slice), Some(uc_slice), Some(us_slice)) =
                        (um_buf.get(..n), um_cos_buf.get(..n), um_sin_buf.get(..n))
                    {
                        if o_idx < 8 {
                            if let Some(destino) = trig8_vec.get_mut(base_dm_i..base_dm_i + n) {
                                for (par, (&uc, &us)) in
                                    destino.iter_mut().zip(uc_slice.iter().zip(us_slice.iter()))
                                {
                                    if let (Some(dc), Some(ds)) =
                                        (par.cos.get_mut(o_idx), par.sin.get_mut(o_idx))
                                    {
                                        *dc = uc;
                                        *ds = us;
                                    }
                                }
                            }
                        } else if let Some(destino) =
                            trig_cola_vec.get_mut(base_dm_i..base_dm_i + n)
                        {
                            for (cola, (&uc, &us)) in
                                destino.iter_mut().zip(uc_slice.iter().zip(us_slice.iter()))
                            {
                                cola[0] = uc;
                                cola[1] = us;
                            }
                        }
                        let xt_x_per = acumular_xt_x_per(um_slice, uc_slice, us_slice);
                        plan_per_vec.push(PlanGauss4::desde_xt_x(xt_x_per));
                    }
                }
            }
        }

        Self {
            n,
            um: um_vec.into_boxed_slice(),
            um2: um2_vec.into_boxed_slice(),
            trig8: trig8_vec.into_boxed_slice(),
            trig_cola: trig_cola_vec.into_boxed_slice(),
            plan_liso: plan_liso_vec.into_boxed_slice(),
            plan_periodico: plan_per_vec.into_boxed_slice(),
        }
    }

    #[inline(always)]
    fn idx_dm(d_idx: usize, m_idx: usize) -> Option<usize> {
        d_idx.checked_mul(NUM_M)?.checked_add(m_idx)
    }

    #[inline(always)]
    fn idx_dmo(d_idx: usize, m_idx: usize, o_idx: usize) -> Option<usize> {
        Self::idx_dm(d_idx, m_idx)?
            .checked_mul(NUM_OMEGA)?
            .checked_add(o_idx)
    }

    #[inline(always)]
    fn slice_bloque(buf: &[f64], bloque_idx: usize, n: usize) -> Option<&[f64]> {
        let start = bloque_idx.checked_mul(n)?;
        let end = start.checked_add(n)?;
        buf.get(start..end)
    }

    #[inline(always)]
    fn slice_um(&self, d_idx: usize, m_idx: usize) -> Option<&[f64]> {
        Self::slice_bloque(&self.um, Self::idx_dm(d_idx, m_idx)?, self.n)
    }

    #[inline(always)]
    fn slice_um2(&self, d_idx: usize, m_idx: usize) -> Option<&[f64]> {
        Self::slice_bloque(&self.um2, Self::idx_dm(d_idx, m_idx)?, self.n)
    }

    #[inline(always)]
    fn slice_trig8(&self, d_idx: usize, m_idx: usize) -> Option<&[ParTrig8]> {
        let start = Self::idx_dm(d_idx, m_idx)?.checked_mul(self.n)?;
        let end = start.checked_add(self.n)?;
        self.trig8.get(start..end)
    }

    #[inline(always)]
    fn slice_trig_cola(&self, d_idx: usize, m_idx: usize) -> Option<&[[f64; 2]]> {
        let start = Self::idx_dm(d_idx, m_idx)?.checked_mul(self.n)?;
        let end = start.checked_add(self.n)?;
        self.trig_cola.get(start..end)
    }

    #[inline(always)]
    fn plan_liso(&self, d_idx: usize, m_idx: usize) -> Option<&PlanGauss3> {
        self.plan_liso.get(Self::idx_dm(d_idx, m_idx)?)
    }

    #[inline(always)]
    fn slice_plan_periodico(&self, d_idx: usize, m_idx: usize) -> Option<&[PlanGauss4; NUM_OMEGA]> {
        let start = Self::idx_dmo(d_idx, m_idx, 0)?;
        let end = start.checked_add(NUM_OMEGA)?;
        self.plan_periodico.get(start..end)?.try_into().ok()
    }

    #[cfg(test)]
    fn extraer_trig_col(
        &self,
        d_idx: usize,
        m_idx: usize,
        o_idx: usize,
        es_sin: bool,
    ) -> Option<Vec<f64>> {
        if o_idx >= NUM_OMEGA {
            return None;
        }
        if o_idx < 8 {
            let trig8 = self.slice_trig8(d_idx, m_idx)?;
            let mut out = Vec::with_capacity(self.n);
            for par in trig8 {
                let src = if es_sin { &par.sin } else { &par.cos };
                out.push(*src.get(o_idx)?);
            }
            Some(out)
        } else {
            let trig_cola = self.slice_trig_cola(d_idx, m_idx)?;
            let mut out = Vec::with_capacity(self.n);
            for cola in trig_cola {
                out.push(if es_sin { cola[1] } else { cola[0] });
            }
            Some(out)
        }
    }

    #[cfg(test)]
    fn slice_um_cos(&self, d_idx: usize, m_idx: usize, o_idx: usize) -> Option<Vec<f64>> {
        self.extraer_trig_col(d_idx, m_idx, o_idx, false)
    }

    #[cfg(test)]
    fn slice_um_sin(&self, d_idx: usize, m_idx: usize, o_idx: usize) -> Option<Vec<f64>> {
        self.extraer_trig_col(d_idx, m_idx, o_idx, true)
    }

    #[cfg(test)]
    fn plan_periodico(&self, d_idx: usize, m_idx: usize, o_idx: usize) -> Option<&PlanGauss4> {
        self.plan_periodico.get(Self::idx_dmo(d_idx, m_idx, o_idx)?)
    }

    #[cfg(test)]
    fn bytes_datos(&self) -> usize {
        self.um.len() * std::mem::size_of::<f64>()
            + self.trig8.len() * std::mem::size_of::<ParTrig8>()
            + self.trig_cola.len() * std::mem::size_of::<[f64; 2]>()
    }

    #[cfg(test)]
    fn bytes_um2(&self) -> usize {
        self.um2.len() * std::mem::size_of::<f64>()
    }

    #[cfg(test)]
    fn bytes_planes(&self) -> usize {
        self.plan_liso.len() * std::mem::size_of::<PlanGauss3>()
            + self.plan_periodico.len() * std::mem::size_of::<PlanGauss4>()
    }
}

struct TablasFijasLppls {
    w256: TablaVentanaFija,
    w192: TablaVentanaFija,
    w128: TablaVentanaFija,
}

impl TablasFijasLppls {
    fn construir() -> Self {
        Self {
            w256: TablaVentanaFija::construir(N_VENTANA_FULL, 0),
            w192: TablaVentanaFija::construir(N_VENTANA_COLA75, T0_VENTANA_COLA75),
            w128: TablaVentanaFija::construir(N_VENTANA_COLA50, T0_VENTANA_COLA50),
        }
    }
}

static TABLAS_FIJAS_LPPLS: std::sync::LazyLock<TablasFijasLppls> =
    std::sync::LazyLock::new(TablasFijasLppls::construir);

#[inline(always)]
fn tabla_fija_lppls(n: usize, t0: usize) -> Option<&'static TablaVentanaFija> {
    match (n, t0) {
        (N_VENTANA_FULL, 0) => Some(&TABLAS_FIJAS_LPPLS.w256),
        (N_VENTANA_COLA75, T0_VENTANA_COLA75) => Some(&TABLAS_FIJAS_LPPLS.w192),
        (N_VENTANA_COLA50, T0_VENTANA_COLA50) => Some(&TABLAS_FIJAS_LPPLS.w128),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct MejorCandidato {
    sse_lp: f64,
    d: f64,
    m: f64,
    omega: f64,
    sse_lisa: f64,
}

fn ajustar_ventana_con_tabla(
    y: &[f64],
    t_end: f64,
    tw: f64,
    sst: f64,
    xt_y0: f64,
    tabla: &TablaVentanaFija,
) -> Option<AjusteVentana> {
    let mut mejor: Option<MejorCandidato> = None;

    for (d_idx, &d) in GRID_DELTA_TC.iter().enumerate() {
        for (m_idx, &m) in GRID_M.iter().enumerate() {
            let um = tabla.slice_um(d_idx, m_idx)?;
            let um2 = tabla.slice_um2(d_idx, m_idx)?;
            let plan_liso = tabla.plan_liso(d_idx, m_idx)?;
            let (sse_lisa_val, xt_y1) = sse_lisa_con_plan(y, um, um2, xt_y0, plan_liso);
            let Some(sse_lisa) = sse_lisa_val else {
                continue;
            };
            let lisa_util = sse_lisa >= 1e-12 * sst;
            if !lisa_util {
                continue;
            }
            let trig8 = tabla.slice_trig8(d_idx, m_idx)?;
            let trig_cola = tabla.slice_trig_cola(d_idx, m_idx)?;
            let planes_per = tabla.slice_plan_periodico(d_idx, m_idx)?;
            let Some(coefs) =
                pasada1_y_resolver_periodicas(y, trig8, trig_cola, planes_per, xt_y0, xt_y1)
            else {
                continue;
            };
            let sses = pasada2_periodica_fusionada(y, um, trig8, trig_cola, &coefs);
            for (&omega, &sse_lp_opt) in GRID_OMEGA.iter().zip(sses.iter()) {
                let Some(sse_lp) = sse_lp_opt else {
                    continue;
                };
                let es_mejor = match mejor {
                    Some(prev) => sse_lp < prev.sse_lp,
                    None => true,
                };
                if es_mejor {
                    mejor = Some(MejorCandidato {
                        sse_lp,
                        d,
                        m,
                        omega,
                        sse_lisa,
                    });
                }
            }
        }
    }

    let MejorCandidato {
        sse_lp,
        d,
        m,
        omega,
        sse_lisa,
    } = mejor?;
    let t_c = t_end + d * tw;
    let evidencia = (sse_lisa - sse_lp) / sst;
    if !evidencia.is_finite() {
        return None;
    }
    Some(AjusteVentana {
        t_c_abs: t_c,
        m,
        omega,
        evidencia,
    })
}

/// Ajuste LPPLS con tablas precalculadas para las 3 ventanas fijas de
/// producción `(256, 0)`, `(192, 64)`, `(128, 128)` y con buffers en pila
/// para el resto de `y.len() <= MAX_N`. Misma selección por mínimo SSE, mismo
/// orden de evaluación de la grilla y mismo resultado bit a bit que el camino
/// con `Vec`.
fn ajustar_ventana_opt(y: &[f64], t0: usize) -> Option<AjusteVentana> {
    let n = y.len();
    if !(2..=MAX_N).contains(&n) {
        return None;
    }
    let t_end = (t0 + n - 1) as f64;
    let tw = (n - 1) as f64;
    let sum_y: f64 = y.iter().sum();
    let media = sum_y / n as f64;
    let sst: f64 = y.iter().map(|v| (v - media) * (v - media)).sum();
    if sst.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let xt_y0 = 0.0f64 + sum_y;
    if let Some(tabla) = tabla_fija_lppls(n, t0) {
        return ajustar_ventana_con_tabla(y, t_end, tw, sst, xt_y0, tabla);
    }

    let mut u_buf = [0.0f64; MAX_N];
    let mut ln_u_buf = [0.0f64; MAX_N];
    let mut um_buf = [0.0f64; MAX_N];
    let mut um_cos_buf = [0.0f64; MAX_N];
    let mut um_sin_buf = [0.0f64; MAX_N];
    let mut sse_lisa_cache = [[None; 3]; 9];
    let mut mejor: Option<(f64, usize, usize, f64)> = None;

    for (d_idx, &d) in GRID_DELTA_TC.iter().enumerate() {
        let t_c = t_end + d * tw;
        vector_u_buf(n, t0, t_c, &mut u_buf);
        let mut ln_u_listo = false;
        for (m_idx, &m) in GRID_M.iter().enumerate() {
            for i in 0..n {
                um_buf[i] = u_buf[i].powf(m);
            }
            let um_slice = um_buf.get(..n)?;
            let (sse_lisa_val, xt_y1) =
                sse_base_con_xty::<false, true>(y, um_slice, &[], &[], xt_y0, 0.0);
            sse_lisa_cache[d_idx][m_idx] = sse_lisa_val;
            let lisa_util = match sse_lisa_val {
                Some(v) => v >= 1e-12 * sst,
                None => false,
            };
            if !lisa_util {
                continue;
            }
            if !ln_u_listo {
                for i in 0..n {
                    ln_u_buf[i] = u_buf[i].max(1e-300).ln();
                }
                ln_u_listo = true;
            }
            for &omega in GRID_OMEGA.iter() {
                for i in 0..n {
                    let fase = omega * ln_u_buf[i];
                    let um = um_buf[i];
                    um_cos_buf[i] = um * fase.cos();
                    um_sin_buf[i] = um * fase.sin();
                }
                let um_cos_slice = um_cos_buf.get(..n)?;
                let um_sin_slice = um_sin_buf.get(..n)?;
                let (sse_lp_val, _) = sse_base_con_xty::<true, false>(
                    y,
                    um_slice,
                    um_cos_slice,
                    um_sin_slice,
                    xt_y0,
                    xt_y1,
                );
                let sse_lp = match sse_lp_val {
                    Some(v) => v,
                    None => continue,
                };
                let es_mejor = match mejor {
                    Some((mejor_sse, _, _, _)) => sse_lp < mejor_sse,
                    None => true,
                };
                if es_mejor {
                    mejor = Some((sse_lp, d_idx, m_idx, omega));
                }
            }
        }
    }

    let (sse_lp, d_idx, m_idx, omega) = mejor?;
    let d = GRID_DELTA_TC[d_idx];
    let m = GRID_M[m_idx];
    let t_c = t_end + d * tw;
    let sse_lisa = sse_lisa_cache[d_idx][m_idx]?;
    let evidencia = (sse_lisa - sse_lp) / sst;
    if !evidencia.is_finite() {
        return None;
    }
    Some(AjusteVentana {
        t_c_abs: t_c,
        m,
        omega,
        evidencia,
    })
}

/// Camino anterior con `Vec`, conservado para `y.len() > MAX_N` (mismo
/// resultado que antes, sin buffers fijos ni pánico por longitud).
fn ajustar_ventana_vec(y: &[f64], t0: usize) -> Option<AjusteVentana> {
    let n = y.len();
    let t_end = (t0 + n - 1) as f64;
    let tw = (n - 1) as f64;
    let media = y.iter().sum::<f64>() / n as f64;
    let sst: f64 = y.iter().map(|v| (v - media) * (v - media)).sum();
    if sst.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    // (sse_lp, delta, m, omega) del mejor ajuste periódico por mínima SSE.
    let mut mejor: Option<(f64, f64, f64, f64)> = None;
    for &d in GRID_DELTA_TC.iter() {
        let t_c = t_end + d * tw;
        let u = vector_u(n, t0, t_c);
        for &m in GRID_M.iter() {
            // Alternativa lisa de la MISMA familia: si ya lo explica todo
            // (o es singular), este punto no puede aportar evidencia
            // log-periódica — se salta. El valor del SSE liso del GANADOR
            // se recalcula al final para la evidencia en su punto exacto.
            let lisa_util = match sse_base(y, &u, m, 0.0, false) {
                Some(v) => v >= 1e-12 * sst,
                None => false,
            };
            if !lisa_util {
                continue;
            }
            for &omega in GRID_OMEGA.iter() {
                let sse_lp = match sse_base(y, &u, m, omega, true) {
                    Some(v) => v,
                    None => continue,
                };
                let es_mejor = match mejor {
                    Some((mejor_sse, _, _, _)) => sse_lp < mejor_sse,
                    None => true,
                };
                if es_mejor {
                    mejor = Some((sse_lp, d, m, omega));
                }
            }
        }
    }
    let (sse_lp, d, m, omega) = mejor?;
    // Evidencia en el punto ganador contra la lisa del MISMO (d, m).
    let t_c = t_end + d * tw;
    let u = vector_u(n, t0, t_c);
    let sse_lisa = sse_base(y, &u, m, 0.0, false)?;
    let evidencia = (sse_lisa - sse_lp) / sst;
    if !evidencia.is_finite() {
        return None;
    }
    Some(AjusteVentana {
        t_c_abs: t_c,
        m,
        omega,
        evidencia,
    })
}

/// Ajuste LPPLS de una ventana (y, índice global inicial t0): elige el
/// camino en pila para `n <= MAX_N` y conserva el camino `Vec` para
/// longitudes mayores, sin cambiar el resultado.
fn ajustar_ventana(y: &[f64], t0: usize) -> Option<AjusteVentana> {
    if y.len() <= MAX_N {
        ajustar_ventana_opt(y, t0)
    } else {
        ajustar_ventana_vec(y, t0)
    }
}

/// Ajuste LPPLS de una ventana de precios (n >= 64, todos > 0 y finitos,
/// no constante, `paso_ms` > 0). El informe trae el ajuste de la ventana
/// completa, las evidencias de las dos colas ancladas al final y la
/// unanimidad `estable`. Err = fall-closed (jamás ceros fabricados).
pub fn lppls_ventana(precios: &[f64], paso_ms: u64) -> Result<InformeLppls, &'static str> {
    if paso_ms == 0 {
        return Err("paso_ms debe ser > 0");
    }
    if precios.len() < MIN_MUESTRAS {
        return Err("serie demasiado corta (n >= 64)");
    }
    if precios.iter().any(|p| !p.is_finite() || *p <= 0.0) {
        return Err("precios deben ser finitos y > 0");
    }
    let n = precios.len();
    let t_end = (n - 1) as f64;
    let full = ajustar_ventana(precios, 0).ok_or("ventana degenerada (constante o singular)")?;
    let cola75 = ajustar_ventana(&precios[n / 4..], n / 4);
    let cola50 = ajustar_ventana(&precios[n / 2..], n / 2);
    let (ev75, ev50) = match (cola75, cola50) {
        (Some(a), Some(b)) => (a.evidencia, b.evidencia),
        _ => (f64::NAN, f64::NAN),
    };
    let estable = match (cola75, cola50) {
        (Some(a), Some(b)) => {
            let omegas = [full.omega, a.omega, b.omega];
            let emes = [full.m, a.m, b.m];
            let tcs = [full.t_c_abs, a.t_c_abs, b.t_c_abs];
            let dispersion_tc = tcs.iter().cloned().fold(f64::MIN, f64::max)
                - tcs.iter().cloned().fold(f64::MAX, f64::min);
            let horizonte_menor = tcs.iter().cloned().fold(f64::MAX, f64::min) - t_end;
            full.evidencia > UMBRAL_EVIDENCIA
                && a.evidencia > UMBRAL_EVIDENCIA_COLA
                && b.evidencia > UMBRAL_EVIDENCIA_COLA
                && (omegas.iter().cloned().fold(f64::MIN, f64::max)
                    - omegas.iter().cloned().fold(f64::MAX, f64::min))
                    <= 2.0
                && (emes.iter().cloned().fold(f64::MIN, f64::max)
                    - emes.iter().cloned().fold(f64::MAX, f64::min))
                    <= 0.4
                && dispersion_tc <= 0.35 * horizonte_menor
        }
        _ => false,
    };
    Ok(InformeLppls {
        t_c_ms_adelante: (full.t_c_abs - t_end) * paso_ms as f64,
        m: full.m,
        omega: full.omega,
        evidencia: full.evidencia,
        evidencia_cola75: ev75,
        evidencia_cola50: ev50,
        estable,
        n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Copias literales del nucleo previo para la comparacion bit a bit.
    fn vector_u_antiguo(n: usize, t0: usize, t_c: f64) -> Vec<f64> {
        let tw = (n - 1) as f64;
        (0..n).map(|i| (t_c - (t0 + i) as f64) / tw).collect()
    }

    fn sse_base_antiguo(y: &[f64], u: &[f64], m: f64, omega: f64, periodica: bool) -> Option<f64> {
        let n = y.len();
        let k = if periodica { 4 } else { 3 };
        let mut xt_x = [[0.0f64; 4]; 4];
        let mut xt_y = [0.0f64; 4];
        for i in 0..n {
            let x = fila_design(u[i], m, omega, periodica);
            for r in 0..k {
                xt_y[r] += x[r] * y[i];
                for c in 0..k {
                    xt_x[r][c] += x[r] * x[c];
                }
            }
        }
        let coef = resolver(xt_x, xt_y, k)?;
        let mut sse = 0.0f64;
        for i in 0..n {
            let x = fila_design(u[i], m, omega, periodica);
            let mut pred = 0.0f64;
            for r in 0..k {
                pred += coef[r] * x[r];
            }
            let e = y[i] - pred;
            sse += e * e;
        }
        if sse.is_finite() {
            Some(sse)
        } else {
            None
        }
    }

    fn ajustar_ventana_antiguo(y: &[f64], t0: usize) -> Option<AjusteVentana> {
        let n = y.len();
        let t_end = (t0 + n - 1) as f64;
        let tw = (n - 1) as f64;
        let media = y.iter().sum::<f64>() / n as f64;
        let sst: f64 = y.iter().map(|v| (v - media) * (v - media)).sum();
        if sst.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        let mut mejor: Option<(f64, f64, f64, f64)> = None;
        for &d in GRID_DELTA_TC.iter() {
            let t_c = t_end + d * tw;
            let u = vector_u_antiguo(n, t0, t_c);
            for &m in GRID_M.iter() {
                let lisa_util = match sse_base_antiguo(y, &u, m, 0.0, false) {
                    Some(v) => v >= 1e-12 * sst,
                    None => false,
                };
                if !lisa_util {
                    continue;
                }
                for &omega in GRID_OMEGA.iter() {
                    let sse_lp = match sse_base_antiguo(y, &u, m, omega, true) {
                        Some(v) => v,
                        None => continue,
                    };
                    let es_mejor = match mejor {
                        Some((mejor_sse, _, _, _)) => sse_lp < mejor_sse,
                        None => true,
                    };
                    if es_mejor {
                        mejor = Some((sse_lp, d, m, omega));
                    }
                }
            }
        }
        let (sse_lp, d, m, omega) = mejor?;
        let t_c = t_end + d * tw;
        let u = vector_u_antiguo(n, t0, t_c);
        let sse_lisa = sse_base_antiguo(y, &u, m, 0.0, false)?;
        let evidencia = (sse_lisa - sse_lp) / sst;
        if !evidencia.is_finite() {
            return None;
        }
        Some(AjusteVentana {
            t_c_abs: t_c,
            m,
            omega,
            evidencia,
        })
    }

    fn lppls_ventana_antiguo(precios: &[f64], paso_ms: u64) -> Result<InformeLppls, &'static str> {
        if paso_ms == 0 {
            return Err("paso_ms debe ser > 0");
        }
        if precios.len() < MIN_MUESTRAS {
            return Err("serie demasiado corta (n >= 64)");
        }
        if precios.iter().any(|p| !p.is_finite() || *p <= 0.0) {
            return Err("precios deben ser finitos y > 0");
        }
        let n = precios.len();
        let t_end = (n - 1) as f64;
        let full = ajustar_ventana_antiguo(precios, 0)
            .ok_or("ventana degenerada (constante o singular)")?;
        let cola75 = ajustar_ventana_antiguo(&precios[n / 4..], n / 4);
        let cola50 = ajustar_ventana_antiguo(&precios[n / 2..], n / 2);
        let (ev75, ev50) = match (cola75, cola50) {
            (Some(a), Some(b)) => (a.evidencia, b.evidencia),
            _ => (f64::NAN, f64::NAN),
        };
        let estable = match (cola75, cola50) {
            (Some(a), Some(b)) => {
                let omegas = [full.omega, a.omega, b.omega];
                let emes = [full.m, a.m, b.m];
                let tcs = [full.t_c_abs, a.t_c_abs, b.t_c_abs];
                let dispersion_tc = tcs.iter().cloned().fold(f64::MIN, f64::max)
                    - tcs.iter().cloned().fold(f64::MAX, f64::min);
                let horizonte_menor = tcs.iter().cloned().fold(f64::MAX, f64::min) - t_end;
                full.evidencia > UMBRAL_EVIDENCIA
                    && a.evidencia > UMBRAL_EVIDENCIA_COLA
                    && b.evidencia > UMBRAL_EVIDENCIA_COLA
                    && (omegas.iter().cloned().fold(f64::MIN, f64::max)
                        - omegas.iter().cloned().fold(f64::MAX, f64::min))
                        <= 2.0
                    && (emes.iter().cloned().fold(f64::MIN, f64::max)
                        - emes.iter().cloned().fold(f64::MAX, f64::min))
                        <= 0.4
                    && dispersion_tc <= 0.35 * horizonte_menor
            }
            _ => false,
        };
        Ok(InformeLppls {
            t_c_ms_adelante: (full.t_c_abs - t_end) * paso_ms as f64,
            m: full.m,
            omega: full.omega,
            evidencia: full.evidencia,
            evidencia_cola75: ev75,
            evidencia_cola50: ev50,
            estable,
            n,
        })
    }

    struct Lcg(u64);

    impl Lcg {
        fn unif(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> f64 {
            let u1 = self.unif();
            let u2 = self.unif().max(1e-300);
            (2.0 * std::f64::consts::PI * u1).cos() * (-2.0 * u2.ln()).sqrt()
        }
    }

    fn gen_precios(kind: u8, n: usize, seed: u64) -> Vec<f64> {
        if kind == 4 {
            let base = 1000.0 + (seed % 17) as f64;
            return vec![base; n];
        }
        let mut rng = Lcg(seed ^ (kind as u64).wrapping_mul(0x9E3779B97F4A7C15));
        let base = 1000.0 + (seed % 13) as f64;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64;
            let den = (n - 1).max(1) as f64;
            let u = ((n - 1 - i) as f64 / den).max(0.0);
            let ruido = rng.gauss() * 1.5;
            let (trend, burbuja) = match kind {
                0 => (
                    0.02 * t,
                    30.0 * u.powf(0.4) * (8.0 * u.max(1e-300).ln()).cos(),
                ),
                1 => (0.0, 0.0),
                2 => (
                    0.01 * t,
                    50.0 * u.powf(0.5) * (6.0 * u.max(1e-300).ln()).cos(),
                ),
                3 => (
                    0.03 * t,
                    20.0 * u.powf(0.3) * (10.0 * u.max(1e-300).ln()).sin(),
                ),
                _ => (0.015 * t, 0.0),
            };
            let p = base + trend + ruido + burbuja;
            out.push(if p.is_finite() && p > 0.0 { p } else { base });
        }
        out
    }

    fn informe_eq_bits(
        nuevo: &Result<InformeLppls, &'static str>,
        antiguo: &Result<InformeLppls, &'static str>,
    ) -> bool {
        match (nuevo, antiguo) {
            (Ok(a), Ok(b)) => {
                a.t_c_ms_adelante.to_bits() == b.t_c_ms_adelante.to_bits()
                    && a.m.to_bits() == b.m.to_bits()
                    && a.omega.to_bits() == b.omega.to_bits()
                    && a.evidencia.to_bits() == b.evidencia.to_bits()
                    && a.evidencia_cola75.to_bits() == b.evidencia_cola75.to_bits()
                    && a.evidencia_cola50.to_bits() == b.evidencia_cola50.to_bits()
                    && a.estable == b.estable
                    && a.n == b.n
            }
            (Err(a), Err(b)) => *a == *b,
            _ => false,
        }
    }

    fn ajuste_eq_bits(nuevo: &Option<AjusteVentana>, antiguo: &Option<AjusteVentana>) -> bool {
        match (nuevo, antiguo) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.t_c_abs.to_bits() == b.t_c_abs.to_bits()
                    && a.m.to_bits() == b.m.to_bits()
                    && a.omega.to_bits() == b.omega.to_bits()
                    && a.evidencia.to_bits() == b.evidencia.to_bits()
            }
            _ => false,
        }
    }

    fn sse_eq_bits(nuevo: Option<f64>, antiguo: Option<f64>) -> bool {
        match (nuevo, antiguo) {
            (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
            (None, None) => true,
            _ => false,
        }
    }

    fn assert_informe_eq(
        nuevo: &Result<InformeLppls, &'static str>,
        antiguo: &Result<InformeLppls, &'static str>,
        ctx: &str,
    ) {
        assert!(
            informe_eq_bits(nuevo, antiguo),
            "{ctx}: nuevo={nuevo:?} antiguo={antiguo:?}"
        );
    }

    fn assert_ajuste_eq(nuevo: &Option<AjusteVentana>, antiguo: &Option<AjusteVentana>, ctx: &str) {
        assert!(
            ajuste_eq_bits(nuevo, antiguo),
            "{ctx}: nuevo={nuevo:?} antiguo={antiguo:?}"
        );
    }

    #[test]
    fn ajustar_ventana_bit_a_bit_3000_ventanas() {
        let ns = [32usize, 40, 48, 56, 64];
        let mut count = 0usize;
        let mut seed = 0x243F6A8885A308D3u64;
        for rep in 0..120 {
            for (ni, &n) in ns.iter().enumerate() {
                for kind in 0..5u8 {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let y = gen_precios(kind, n, seed);
                    let t0 = (seed % 251) as usize;
                    let nuevo = ajustar_ventana(&y, t0);
                    let antiguo = ajustar_ventana_antiguo(&y, t0);
                    let ctx = format!("rep={rep} ni={ni} kind={kind} n={n} t0={t0}");
                    assert_ajuste_eq(&nuevo, &antiguo, &ctx);
                    count += 1;
                }
            }
        }
        assert!(count >= 3000, "ventanas ajustadas: {count}");
    }

    #[test]
    fn lppls_ventana_bit_a_bit_longitudes_y_bordes() {
        let ns = [64usize, 128, 192, 256, 300, 257];
        let mut count = 0usize;
        let mut seed = 0x9E3779B97F4A7C15u64;
        for rep in 0..4 {
            for &n in &ns {
                for kind in 0..5u8 {
                    seed = seed
                        .wrapping_mul(2862933555777941757)
                        .wrapping_add(3037000493);
                    let y = gen_precios(kind, n, seed);
                    let paso = 1 + (seed % 1000);
                    let nuevo = lppls_ventana(&y, paso);
                    let antiguo = lppls_ventana_antiguo(&y, paso);
                    let ctx = format!("rep={rep} n={n} kind={kind} paso={paso}");
                    assert_informe_eq(&nuevo, &antiguo, &ctx);
                    count += 1;
                }
            }
        }

        let borde: Vec<(&str, Vec<f64>, u64)> = vec![
            ("corta", vec![100.0; MIN_MUESTRAS - 1], 1),
            ("constante", vec![1234.5; 256], 7),
            ("paso_cero", gen_precios(0, 256, 42), 0),
            (
                "nan",
                {
                    let mut y = gen_precios(0, 256, 43);
                    y[10] = f64::NAN;
                    y
                },
                1,
            ),
            (
                "no_positiva",
                {
                    let mut y = gen_precios(0, 256, 44);
                    y[20] = 0.0;
                    y
                },
                1,
            ),
            ("largay257", gen_precios(2, 257, 45), 3),
            ("largay300", gen_precios(1, 300, 46), 5),
        ];
        for (nombre, y, paso) in borde {
            let nuevo = lppls_ventana(&y, paso);
            let antiguo = lppls_ventana_antiguo(&y, paso);
            assert_informe_eq(&nuevo, &antiguo, nombre);
            count += 1;
        }
        assert!(count >= 120, "llamadas lppls_ventana: {count}");
    }

    #[test]
    fn sse_base_opt_bit_a_bit_con_u_cerca_de_cero() {
        let mut rng = Lcg(0xC0FFEE);
        let mut count = 0usize;
        for caso in 0..240usize {
            let n = 4 + (caso % 61);
            let periodica = caso.is_multiple_of(2);
            let m = GRID_M[caso % GRID_M.len()];
            let omega = GRID_OMEGA[(caso / 2) % GRID_OMEGA.len()];
            let y: Vec<f64> = (0..n).map(|_| 1000.0 + rng.gauss() * 2.0).collect();
            let u: Vec<f64> = (0..n)
                .map(|i| match (caso + i) % 6 {
                    0 => 0.0,
                    1 => 1e-300,
                    2 => 1e-12,
                    3 => 0.05,
                    4 => 0.5 + rng.unif(),
                    _ => 1.0 + rng.unif(),
                })
                .collect();
            let mut um_buf = vec![0.0f64; n];
            let mut um_cos_buf = vec![0.0f64; n];
            let mut um_sin_buf = vec![0.0f64; n];
            for i in 0..n {
                let ui = u[i];
                um_buf[i] = ui.powf(m);
                if periodica {
                    let fase = omega * ui.max(1e-300).ln();
                    um_cos_buf[i] = um_buf[i] * fase.cos();
                    um_sin_buf[i] = um_buf[i] * fase.sin();
                }
            }
            let nuevo = sse_base_opt(&y, periodica, &um_buf, &um_cos_buf, &um_sin_buf);
            let antiguo = sse_base_antiguo(&y, &u, m, omega, periodica);
            assert!(
                sse_eq_bits(nuevo, antiguo),
                "caso={caso} n={n} periodica={periodica}: nuevo={nuevo:?} antiguo={antiguo:?}"
            );
            count += 1;
        }
        assert!(count >= 240, "sse_base comparados: {count}");
    }

    fn gen_precios_escala(kind: u8, n: usize, seed: u64, escala: f64) -> Vec<f64> {
        if kind == 4 {
            let base = escala * (1.0 + (seed % 17) as f64 * 1e-3);
            return vec![base; n];
        }
        let mut rng = Lcg(seed ^ (kind as u64).wrapping_mul(0x9E3779B97F4A7C15));
        let base = escala * (1.0 + (seed % 13) as f64 * 1e-3);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if kind == 5 && i >= n / 2 {
                out.push(base);
                continue;
            }
            let t = i as f64;
            let den = (n - 1).max(1) as f64;
            let u = ((n - 1 - i) as f64 / den).max(0.0);
            let ruido = rng.gauss() * (0.0015 * escala);
            let (trend, burbuja) = match kind {
                0 => (
                    0.00002 * escala * t,
                    0.03 * escala * u.powf(0.4) * (8.0 * u.max(1e-300).ln()).cos(),
                ),
                1 => (0.0, 0.0),
                2 => (
                    0.00001 * escala * t,
                    0.05 * escala * u.powf(0.5) * (6.0 * u.max(1e-300).ln()).cos(),
                ),
                3 => (
                    0.00003 * escala * t,
                    0.02 * escala * u.powf(0.3) * (10.0 * u.max(1e-300).ln()).sin(),
                ),
                _ => (0.000015 * escala * t, 0.0),
            };
            let p = base + trend + ruido + burbuja;
            out.push(if p.is_finite() && p > 0.0 { p } else { base });
        }
        out
    }

    #[test]
    fn tabla_fija_bases_vs_antiguo_bits() {
        assert!(tabla_fija_lppls(N_VENTANA_FULL, 1).is_none());
        assert!(tabla_fija_lppls(N_VENTANA_FULL - 1, 0).is_none());
        assert!(tabla_fija_lppls(N_VENTANA_COLA75, 0).is_none());
        assert!(tabla_fija_lppls(N_VENTANA_COLA50, 0).is_none());
        assert!(tabla_fija_lppls(MIN_MUESTRAS, 0).is_none());

        let ventanas = [
            (N_VENTANA_FULL, 0usize),
            (N_VENTANA_COLA75, T0_VENTANA_COLA75),
            (N_VENTANA_COLA50, T0_VENTANA_COLA50),
        ];
        let mut comp_um = 0usize;
        let mut comp_trig = 0usize;
        let mut bytes_totales = 0usize;

        for &(n, t0) in &ventanas {
            let tabla = tabla_fija_lppls(n, t0).expect("tabla fija para ventana de produccion");
            bytes_totales += tabla.bytes_datos();
            let t_end = (t0 + n - 1) as f64;
            let tw = (n - 1) as f64;

            for (d_idx, &d) in GRID_DELTA_TC.iter().enumerate() {
                let t_c = t_end + d * tw;
                let u_ant = vector_u_antiguo(n, t0, t_c);
                for (m_idx, &m) in GRID_M.iter().enumerate() {
                    let um_slice = tabla.slice_um(d_idx, m_idx).expect("slice um valido");
                    assert_eq!(um_slice.len(), n);
                    for (i, (&um_val, &u_val)) in um_slice.iter().zip(u_ant.iter()).enumerate() {
                        let fila_lisa = fila_design(u_val, m, 0.0, false);
                        assert_eq!(
                            um_val.to_bits(),
                            fila_lisa[1].to_bits(),
                            "um n={n} t0={t0} d={d} m={m} i={i}"
                        );
                        comp_um += 1;
                    }
                    for (o_idx, &omega) in GRID_OMEGA.iter().enumerate() {
                        let um_cos_slice = tabla
                            .slice_um_cos(d_idx, m_idx, o_idx)
                            .expect("slice um_cos valido");
                        let um_sin_slice = tabla
                            .slice_um_sin(d_idx, m_idx, o_idx)
                            .expect("slice um_sin valido");
                        assert_eq!(um_cos_slice.len(), n);
                        assert_eq!(um_sin_slice.len(), n);
                        for (i, ((&uc, &us), &u_val)) in um_cos_slice
                            .iter()
                            .zip(um_sin_slice.iter())
                            .zip(u_ant.iter())
                            .enumerate()
                        {
                            let fila_per = fila_design(u_val, m, omega, true);
                            assert_eq!(
                                uc.to_bits(),
                                fila_per[2].to_bits(),
                                "um_cos n={n} t0={t0} d={d} m={m} omega={omega} i={i}"
                            );
                            assert_eq!(
                                us.to_bits(),
                                fila_per[3].to_bits(),
                                "um_sin n={n} t0={t0} d={d} m={m} omega={omega} i={i}"
                            );
                            comp_trig += 2;
                        }
                    }
                }
            }
        }

        let suma_n = N_VENTANA_FULL + N_VENTANA_COLA75 + N_VENTANA_COLA50;
        let esperado_um = NUM_DELTA_TC * NUM_M * suma_n;
        let esperado_trig = 2 * NUM_DELTA_TC * NUM_M * NUM_OMEGA * suma_n;
        let esperado_bytes = (esperado_um + esperado_trig) * std::mem::size_of::<f64>();
        assert_eq!(comp_um, esperado_um);
        assert_eq!(comp_trig, esperado_trig);
        assert_eq!(bytes_totales, esperado_bytes);
    }

    #[test]
    fn lppls_ventana_256_bit_a_bit_3000_ventanas() {
        let mut seed = 0xD1B54A32D192ED03u64;
        let mut ok_count = 0usize;
        let mut err_count = 0usize;

        for caso in 0..3000usize {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let escala = if (caso / 6).is_multiple_of(2) {
                90_000.0
            } else {
                1e-5
            };
            let kind = (caso % 6) as u8;
            let y = gen_precios_escala(kind, N_VENTANA_FULL, seed, escala);
            let paso = if caso.is_multiple_of(3) {
                1
            } else {
                1 + (seed % 1000)
            };
            let nuevo = lppls_ventana(&y, paso);
            let antiguo = lppls_ventana_antiguo(&y, paso);
            let ctx = format!("caso={caso} kind={kind} escala={escala:e} paso={paso}");
            assert_informe_eq(&nuevo, &antiguo, &ctx);
            if nuevo.is_ok() {
                ok_count += 1;
            } else {
                err_count += 1;
            }
        }

        assert_eq!(ok_count + err_count, 3000);
        assert_eq!(ok_count, 2750);
        assert_eq!(err_count, 250);
    }

    #[test]
    fn reuso_xty01_y_bordes_general_bit_a_bit() {
        let mut seed = 0xA5A5_5A5A_1234_5678u64;
        let ns_general = [65usize, 100, 127, 129, 191, 193, 255];
        for (ni, &n) in ns_general.iter().enumerate() {
            for kind in 0..6u8 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let escala = if (ni + kind as usize).is_multiple_of(2) {
                    90_000.0
                } else {
                    1e-5
                };
                let y = gen_precios_escala(kind, n, seed, escala);
                let nuevo = lppls_ventana(&y, 1);
                let antiguo = lppls_ventana_antiguo(&y, 1);
                let ctx = format!("general n={n} kind={kind}");
                assert_informe_eq(&nuevo, &antiguo, &ctx);
            }
        }

        // Ventana de 256 con t0=1 (no coincide con (256, 0)): debe usar el camino general.
        assert!(tabla_fija_lppls(N_VENTANA_FULL, 1).is_none());
        let y_t0_1 = gen_precios_escala(0, N_VENTANA_FULL, seed, 90_000.0);
        assert_ajuste_eq(
            &ajustar_ventana(&y_t0_1, 1),
            &ajustar_ventana_antiguo(&y_t0_1, 1),
            "n=256 t0=1 general",
        );

        // Prueba directa de P3 (suma_xty0 + xt_y1 reutilizado) incluyendo -0.0, NaN e Inf.
        let n = 64usize;
        let u: Vec<f64> = vector_u_antiguo(n, 0, (n - 1) as f64 + 0.35 * (n - 1) as f64);
        let casos_y: Vec<(&str, Vec<f64>)> = vec![
            ("todo_menos_cero", vec![-0.0; n]),
            (
                "alterna_menos_cero",
                (0..n)
                    .map(|i| if i.is_multiple_of(2) { -0.0 } else { 1.0 })
                    .collect(),
            ),
            ("con_nan_inicio", {
                let mut y = gen_precios_escala(0, n, 11, 90_000.0);
                y[0] = f64::NAN;
                y
            }),
            ("con_nan_medio", {
                let mut y = gen_precios_escala(2, n, 22, 1e-5);
                y[n / 2] = f64::NAN;
                y
            }),
            ("con_inf", {
                let mut y = gen_precios_escala(3, n, 33, 90_000.0);
                y[n - 1] = f64::INFINITY;
                y
            }),
            ("btc_valido", gen_precios_escala(0, n, 44, 90_000.0)),
            ("alt_valido", gen_precios_escala(2, n, 55, 1e-5)),
        ];

        let mut comp_sse = 0usize;
        let mut comp_xty = 0usize;
        for (nombre, y) in casos_y {
            let xt_y0 = suma_xty0(&y);
            let mut ref_xty0 = 0.0f64;
            for &yi in &y {
                ref_xty0 += 1.0 * yi;
            }
            assert_eq!(xt_y0.to_bits(), ref_xty0.to_bits(), "{nombre}: xt_y0");
            comp_xty += 1;

            for &m in &GRID_M {
                let mut um_buf = Vec::with_capacity(n);
                for &ui in &u {
                    um_buf.push(ui.powf(m));
                }
                let (sse_lisa_nuevo, xt_y1) =
                    sse_base_con_xty::<false, true>(&y, &um_buf, &[], &[], xt_y0, 0.0);
                let sse_lisa_ant = sse_base_antiguo(&y, &u, m, 0.0, false);
                assert!(
                    sse_eq_bits(sse_lisa_nuevo, sse_lisa_ant),
                    "{nombre} lisa m={m}: nuevo={sse_lisa_nuevo:?} ant={sse_lisa_ant:?}"
                );
                comp_sse += 1;

                let mut ref_xty1 = 0.0f64;
                for (&umi, &yi) in um_buf.iter().zip(y.iter()) {
                    ref_xty1 += umi * yi;
                }
                assert_eq!(xt_y1.to_bits(), ref_xty1.to_bits(), "{nombre} m={m}: xt_y1");
                comp_xty += 1;

                for &omega in &GRID_OMEGA {
                    let mut um_cos_buf = Vec::with_capacity(n);
                    let mut um_sin_buf = Vec::with_capacity(n);
                    for (&ui, &umi) in u.iter().zip(um_buf.iter()) {
                        let fase = omega * ui.max(1e-300).ln();
                        um_cos_buf.push(umi * fase.cos());
                        um_sin_buf.push(umi * fase.sin());
                    }
                    let (sse_per_nuevo, xt_y1_per) = sse_base_con_xty::<true, false>(
                        &y,
                        &um_buf,
                        &um_cos_buf,
                        &um_sin_buf,
                        xt_y0,
                        xt_y1,
                    );
                    let sse_per_ant = sse_base_antiguo(&y, &u, m, omega, true);
                    assert!(
                        sse_eq_bits(sse_per_nuevo, sse_per_ant),
                        "{nombre} per m={m} omega={omega}: nuevo={sse_per_nuevo:?} ant={sse_per_ant:?}"
                    );
                    assert_eq!(
                        xt_y1_per.to_bits(),
                        xt_y1.to_bits(),
                        "{nombre} m={m} omega={omega}: xt_y1_per"
                    );
                    comp_sse += 1;
                    comp_xty += 1;
                }
            }
        }
        assert_eq!(comp_sse, 7 * 3 * 10);
        assert_eq!(comp_xty, 7 * (1 + 3 * 10));
    }

    fn resolver_antiguo(mat: [[f64; 4]; 4], rhs: [f64; 4], k: usize) -> Option<[f64; 4]> {
        let mut a = mat;
        let mut b = rhs;
        for c in 0..k {
            let mut piv = c;
            for r in (c + 1)..k {
                if a[r][c].abs() > a[piv][c].abs() {
                    piv = r;
                }
            }
            if a[piv][c].abs() < 1e-12 {
                return None;
            }
            a.swap(c, piv);
            b.swap(c, piv);
            let pivot = a[c];
            let b_c = b[c];
            for (r, row) in a.iter_mut().enumerate().take(k) {
                if r != c {
                    let f = row[c] / pivot[c];
                    for (col, value) in row.iter_mut().enumerate().skip(c) {
                        *value -= f * pivot[col];
                    }
                    b[r] -= f * b_c;
                }
            }
        }
        let mut x = [0.0f64; 4];
        for i in 0..k {
            x[i] = b[i] / a[i][i];
            if !x[i].is_finite() {
                return None;
            }
        }
        Some(x)
    }

    fn opt_coef3_eq_bits(nuevo: Option<[f64; 3]>, antiguo: Option<[f64; 4]>) -> bool {
        match (nuevo, antiguo) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a[0].to_bits() == b[0].to_bits()
                    && a[1].to_bits() == b[1].to_bits()
                    && a[2].to_bits() == b[2].to_bits()
            }
            _ => false,
        }
    }

    fn opt_coef_eq_bits(nuevo: Option<[f64; 4]>, antiguo: Option<[f64; 4]>) -> bool {
        match (nuevo, antiguo) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a[0].to_bits() == b[0].to_bits()
                    && a[1].to_bits() == b[1].to_bits()
                    && a[2].to_bits() == b[2].to_bits()
                    && a[3].to_bits() == b[3].to_bits()
            }
            _ => false,
        }
    }

    fn sistema_antiguo_xy(
        y: &[f64],
        u: &[f64],
        m: f64,
        omega: f64,
        periodica: bool,
    ) -> ([[f64; 4]; 4], [f64; 4]) {
        let k = if periodica { 4 } else { 3 };
        let mut xt_x = [[0.0f64; 4]; 4];
        let mut xt_y = [0.0f64; 4];
        for (&yi, &ui) in y.iter().zip(u.iter()) {
            let x = fila_design(ui, m, omega, periodica);
            for r in 0..k {
                xt_y[r] += x[r] * yi;
                for c in 0..k {
                    xt_x[r][c] += x[r] * x[c];
                }
            }
        }
        (xt_x, xt_y)
    }

    fn mat4_a_3(m: [[f64; 4]; 4]) -> [[f64; 3]; 3] {
        [
            [m[0][0], m[0][1], m[0][2]],
            [m[1][0], m[1][1], m[1][2]],
            [m[2][0], m[2][1], m[2][2]],
        ]
    }

    #[test]
    fn resolver_pre_vs_resolver_antiguo_bits() {
        assert!(tabla_fija_lppls(N_VENTANA_FULL, 1).is_none());
        assert!(tabla_fija_lppls(N_VENTANA_FULL - 1, 0).is_none());
        assert!(tabla_fija_lppls(N_VENTANA_COLA75, 0).is_none());
        assert!(tabla_fija_lppls(N_VENTANA_COLA50, 0).is_none());

        let ventanas = [
            (N_VENTANA_FULL, 0usize),
            (N_VENTANA_COLA75, T0_VENTANA_COLA75),
            (N_VENTANA_COLA50, T0_VENTANA_COLA50),
        ];

        let mut sistemas_lisos = 0usize;
        let mut sistemas_periodicos = 0usize;
        let mut comp_solves = 0usize;
        let mut comp_bits_finite = 0usize;
        let mut comp_sse = 0usize;
        let mut bytes_planes_total = 0usize;
        let mut bytes_um2_total = 0usize;
        let mut rng_extra = Lcg(0x51A9_9001_CAFE_BEEFu64);

        for &(n, t0) in &ventanas {
            let tabla = tabla_fija_lppls(n, t0).expect("tabla fija para ventana de produccion");
            assert_eq!(tabla.plan_liso.len(), NUM_DELTA_TC * NUM_M);
            assert_eq!(tabla.plan_periodico.len(), NUM_DELTA_TC * NUM_M * NUM_OMEGA);
            bytes_planes_total += tabla.bytes_planes();
            bytes_um2_total += tabla.bytes_um2();

            let y_btc0 = gen_precios_escala(0, n, 0xB7C0_0001u64 + n as u64, 90_000.0);
            let y_btc3 = gen_precios_escala(3, n, 0xB7C0_0002u64 + n as u64, 90_000.0);
            let y_alt0 = gen_precios_escala(0, n, 0xA17C_0001u64 + n as u64, 1e-5);
            let y_alt2 = gen_precios_escala(2, n, 0xA17C_0002u64 + n as u64, 1e-5);
            let xty0_btc0 = suma_xty0(&y_btc0);
            let xty0_alt0 = suma_xty0(&y_alt0);

            let t_end = (t0 + n - 1) as f64;
            let tw = (n - 1) as f64;

            for (d_idx, &d) in GRID_DELTA_TC.iter().enumerate() {
                let u_ant = vector_u_antiguo(n, t0, t_end + d * tw);
                for (m_idx, &m) in GRID_M.iter().enumerate() {
                    let (xt_x_liso, rhs_btc0) = sistema_antiguo_xy(&y_btc0, &u_ant, m, 0.0, false);
                    let (_, rhs_alt0) = sistema_antiguo_xy(&y_alt0, &u_ant, m, 0.0, false);
                    let plan_liso = tabla.plan_liso(d_idx, m_idx).expect("plan liso valido");
                    let rhs_liso_rand = [
                        rng_extra.gauss() * 1e6,
                        rng_extra.gauss() * 1e3,
                        rng_extra.gauss() * 1e3,
                        0.0,
                    ];

                    let casos_liso = [
                        rhs_btc0,
                        rhs_alt0,
                        [-0.0; 4],
                        [-0.0, 1.0, -0.0, 0.0],
                        rhs_liso_rand,
                        [f64::NAN, rhs_btc0[1], rhs_btc0[2], 0.0],
                        [rhs_btc0[0], f64::NAN, rhs_btc0[2], 0.0],
                        [rhs_alt0[0], rhs_alt0[1], f64::NAN, 0.0],
                        [f64::INFINITY, rhs_btc0[1], rhs_btc0[2], 0.0],
                        [rhs_btc0[0], f64::NEG_INFINITY, rhs_btc0[2], 0.0],
                        [rhs_alt0[0], rhs_alt0[1], f64::INFINITY, 0.0],
                        [1e308, -1e308, 1e308, 0.0],
                    ];
                    for (ci, &rhs) in casos_liso.iter().enumerate() {
                        let rhs3 = [rhs[0], rhs[1], rhs[2]];
                        let nuevo = resolver_pre_3(plan_liso, rhs3);
                        let antiguo = resolver_antiguo(xt_x_liso, rhs, 3);
                        assert!(
                            opt_coef3_eq_bits(nuevo, antiguo),
                            "liso3 n={n} t0={t0} d={d} m={m} ci={ci}: nuevo={nuevo:?} antiguo={antiguo:?}"
                        );
                        comp_solves += 1;
                        if ci < 5 {
                            assert!(nuevo.is_some());
                            comp_bits_finite += 3;
                        }
                    }

                    let um = tabla.slice_um(d_idx, m_idx).expect("slice um valido");
                    let um2_opt = tabla.slice_um2(d_idx, m_idx);
                    assert!(um2_opt.is_some());
                    let Some(um2) = um2_opt else {
                        return;
                    };
                    let (sse_btc, xty1_btc0) =
                        sse_lisa_con_plan(&y_btc0, um, um2, xty0_btc0, plan_liso);
                    let sse_btc_ant = sse_base_antiguo(&y_btc0, &u_ant, m, 0.0, false);
                    assert!(sse_eq_bits(sse_btc, sse_btc_ant));
                    let (sse_alt, xty1_alt0) =
                        sse_lisa_con_plan(&y_alt0, um, um2, xty0_alt0, plan_liso);
                    let sse_alt_ant = sse_base_antiguo(&y_alt0, &u_ant, m, 0.0, false);
                    assert!(sse_eq_bits(sse_alt, sse_alt_ant));
                    comp_sse += 2;
                    sistemas_lisos += 1;

                    for (o_idx, &omega) in GRID_OMEGA.iter().enumerate() {
                        let (xt_x_per, rhs_p_btc0) =
                            sistema_antiguo_xy(&y_btc0, &u_ant, m, omega, true);
                        let (_, rhs_p_btc3) = sistema_antiguo_xy(&y_btc3, &u_ant, m, omega, true);
                        let (_, rhs_p_alt0) = sistema_antiguo_xy(&y_alt0, &u_ant, m, omega, true);
                        let (_, rhs_p_alt2) = sistema_antiguo_xy(&y_alt2, &u_ant, m, omega, true);
                        let plan_per = tabla
                            .plan_periodico(d_idx, m_idx, o_idx)
                            .expect("plan periodico valido");
                        let rhs_per_rand = [
                            rng_extra.gauss() * 1e6,
                            rng_extra.gauss() * 1e3,
                            rng_extra.gauss() * 1e3,
                            rng_extra.gauss() * 1e3,
                        ];

                        let casos_per = [
                            rhs_p_btc0,
                            rhs_p_btc3,
                            rhs_p_alt0,
                            rhs_p_alt2,
                            [-0.0; 4],
                            [-0.0, 1.0, -0.0, 2.0],
                            rhs_per_rand,
                            [f64::NAN, rhs_p_btc0[1], rhs_p_btc0[2], rhs_p_btc0[3]],
                            [rhs_p_btc0[0], f64::NAN, rhs_p_btc0[2], rhs_p_btc0[3]],
                            [rhs_p_alt0[0], rhs_p_alt0[1], f64::NAN, rhs_p_alt0[3]],
                            [rhs_p_alt0[0], rhs_p_alt0[1], rhs_p_alt0[2], f64::NAN],
                            [f64::INFINITY, rhs_p_btc0[1], rhs_p_btc0[2], rhs_p_btc0[3]],
                            [
                                rhs_p_btc0[0],
                                f64::NEG_INFINITY,
                                rhs_p_btc0[2],
                                rhs_p_btc0[3],
                            ],
                            [rhs_p_alt0[0], rhs_p_alt0[1], f64::INFINITY, rhs_p_alt0[3]],
                            [
                                rhs_p_alt0[0],
                                rhs_p_alt0[1],
                                rhs_p_alt0[2],
                                f64::NEG_INFINITY,
                            ],
                            [1e308, -1e308, 1e308, -1e308],
                        ];
                        for (ci, &rhs) in casos_per.iter().enumerate() {
                            let nuevo = resolver_pre_4(plan_per, rhs);
                            let antiguo = resolver_antiguo(xt_x_per, rhs, 4);
                            assert!(
                                opt_coef_eq_bits(nuevo, antiguo),
                                "per4 n={n} t0={t0} d={d} m={m} omega={omega} ci={ci}: nuevo={nuevo:?} antiguo={antiguo:?}"
                            );
                            comp_solves += 1;
                            if ci < 7 {
                                assert!(nuevo.is_some());
                                comp_bits_finite += 4;
                            }
                        }

                        let um_cos = tabla
                            .slice_um_cos(d_idx, m_idx, o_idx)
                            .expect("slice um_cos valido");
                        let um_sin = tabla
                            .slice_um_sin(d_idx, m_idx, o_idx)
                            .expect("slice um_sin valido");
                        let sse_p_btc = sse_per_con_plan(
                            &y_btc0, um, &um_cos, &um_sin, xty0_btc0, xty1_btc0, plan_per,
                        );
                        let sse_p_btc_ant = sse_base_antiguo(&y_btc0, &u_ant, m, omega, true);
                        assert!(sse_eq_bits(sse_p_btc, sse_p_btc_ant));
                        let sse_p_alt = sse_per_con_plan(
                            &y_alt0, um, &um_cos, &um_sin, xty0_alt0, xty1_alt0, plan_per,
                        );
                        let sse_p_alt_ant = sse_base_antiguo(&y_alt0, &u_ant, m, omega, true);
                        assert!(sse_eq_bits(sse_p_alt, sse_p_alt_ant));
                        comp_sse += 2;
                        sistemas_periodicos += 1;
                    }
                }
            }
        }

        // Bordes de PlanGauss3/PlanGauss4 y resolver_pre_3/resolver_pre_4: singularidad, empates, 1e-12 y division exacta.
        let mat_sing = [
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 1.0, 5.0, 6.0],
            [0.0, 0.0, 1.0, 7.0],
        ];
        let plan_sing4 = PlanGauss4::desde_xt_x(mat_sing);
        assert!(plan_sing4.singular);
        let plan_sing3 = PlanGauss3::desde_xt_x(mat4_a_3(mat_sing));
        assert!(plan_sing3.singular);
        for rhs in [
            [1.0, 2.0, 3.0, 4.0],
            [-0.0; 4],
            [f64::NAN, 1.0, 2.0, 3.0],
            [1.0, f64::INFINITY, 2.0, 3.0],
        ] {
            assert!(opt_coef_eq_bits(
                resolver_pre_4(&plan_sing4, rhs),
                resolver_antiguo(mat_sing, rhs, 4),
            ));
            assert!(opt_coef3_eq_bits(
                resolver_pre_3(&plan_sing3, [rhs[0], rhs[1], rhs[2]]),
                resolver_antiguo(mat_sing, rhs, 3),
            ));
        }
        assert!(sse_per_con_plan(
            &[1.0; 4],
            &[1.0; 4],
            &[1.0; 4],
            &[1.0; 4],
            4.0,
            2.5,
            &plan_sing4,
        )
        .is_none());
        let (sse_sing_liso, xty1_sing_liso) =
            sse_lisa_con_plan(&[1.0; 4], &[1.0; 4], &[1.0; 4], 4.0, &plan_sing3);
        assert!(sse_sing_liso.is_none());
        assert_eq!(xty1_sing_liso.to_bits(), 0.0f64.to_bits());

        let mat_empate = [
            [2.0, 1.0, 0.5, 0.0],
            [-2.0, 3.0, 1.0, 0.0],
            [1.0, -1.0, 4.0, 0.0],
            [0.0; 4],
        ];
        let plan_empate = PlanGauss3::desde_xt_x(mat4_a_3(mat_empate));
        let rhs_empate = [-0.0, 5.0, -3.0, 0.0];
        assert!(opt_coef3_eq_bits(
            resolver_pre_3(&plan_empate, [rhs_empate[0], rhs_empate[1], rhs_empate[2]]),
            resolver_antiguo(mat_empate, rhs_empate, 3),
        ));

        let mat_umbral_ok = [
            [1e-12, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 7.0, 0.0],
            [0.0, 0.0, 0.0, 11.0],
        ];
        let plan_umbral_ok = PlanGauss4::desde_xt_x(mat_umbral_ok);
        assert!(!plan_umbral_ok.singular);
        let rhs_div = [1.0, 1.0, 1.0, 1.0];
        let sol_div = resolver_pre_4(&plan_umbral_ok, rhs_div);
        assert!(opt_coef_eq_bits(
            sol_div,
            resolver_antiguo(mat_umbral_ok, rhs_div, 4),
        ));
        let sol_arr = sol_div.expect("diagonal no singular");
        assert_eq!(sol_arr[1].to_bits(), (1.0f64 / 3.0f64).to_bits());
        assert_eq!(sol_arr[2].to_bits(), (1.0f64 / 7.0f64).to_bits());
        assert_eq!(sol_arr[3].to_bits(), (1.0f64 / 11.0f64).to_bits());

        let mat_umbral_ok_3 = mat4_a_3(mat_umbral_ok);
        let plan_umbral_ok3 = PlanGauss3::desde_xt_x(mat_umbral_ok_3);
        assert!(!plan_umbral_ok3.singular);
        let sol_div3 = resolver_pre_3(&plan_umbral_ok3, [1.0, 1.0, 1.0]);
        assert!(opt_coef3_eq_bits(
            sol_div3,
            resolver_antiguo(mat_umbral_ok, [1.0, 1.0, 1.0, 0.0], 3),
        ));
        if let Some(arr3) = sol_div3 {
            assert_eq!(arr3[0].to_bits(), (1.0f64 / 1e-12f64).to_bits());
            assert_eq!(arr3[1].to_bits(), (1.0f64 / 3.0f64).to_bits());
            assert_eq!(arr3[2].to_bits(), (1.0f64 / 7.0f64).to_bits());
        }

        let mat_umbral_sing = [
            [1e-12 * (1.0 - 1e-15), 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 7.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let plan_umbral_sing = PlanGauss3::desde_xt_x(mat4_a_3(mat_umbral_sing));
        assert!(plan_umbral_sing.singular);
        assert!(opt_coef3_eq_bits(
            resolver_pre_3(&plan_umbral_sing, [1.0, 1.0, 1.0]),
            resolver_antiguo(mat_umbral_sing, [1.0, 1.0, 1.0, 0.0], 3),
        ));

        assert_eq!(std::mem::size_of::<PlanGauss3>(), 80);
        assert_eq!(std::mem::size_of::<PlanGauss4>(), 136);
        assert_eq!(std::mem::size_of::<ParTrig8>(), 128);
        assert_eq!(
            bytes_um2_total,
            NUM_DELTA_TC
                * NUM_M
                * (N_VENTANA_FULL + N_VENTANA_COLA75 + N_VENTANA_COLA50)
                * std::mem::size_of::<f64>()
        );
        assert_eq!(sistemas_lisos, 3 * NUM_DELTA_TC * NUM_M);
        assert_eq!(sistemas_periodicos, 3 * NUM_DELTA_TC * NUM_M * NUM_OMEGA);
        assert_eq!(sistemas_lisos + sistemas_periodicos, 810);
        assert_eq!(comp_solves, 81 * 12 + 729 * 16);
        assert_eq!(comp_bits_finite, 81 * 5 * 3 + 729 * 7 * 4);
        assert_eq!(comp_sse, 810 * 2);
        assert_eq!(
            bytes_planes_total,
            81 * std::mem::size_of::<PlanGauss3>() + 729 * std::mem::size_of::<PlanGauss4>()
        );
    }

    // Copias literales de las funciones y estructuras de a47246931bb8d77efa14a15595e00884a0ace9a8
    // que cambiaron en LPPLS10 (P1, P2, P3), con sufijo `_antiguo_l10`.
    #[inline(always)]
    fn suma_xty0_antiguo_l10(y: &[f64]) -> f64 {
        let mut acc = 0.0f64;
        for &yi in y {
            acc += 1.0 * yi;
        }
        acc
    }

    #[derive(Clone, Copy)]
    struct PlanGaussAntiguoL10 {
        singular: bool,
        piv: [u8; 4],
        factors: [[f64; 4]; 4],
        diag: [f64; 4],
    }

    impl PlanGaussAntiguoL10 {
        fn desde_xt_x(mat: [[f64; 4]; 4], k: usize) -> Self {
            let mut a = mat;
            let mut piv_out = [0u8; 4];
            let mut factors = [[0.0f64; 4]; 4];
            let mut diag = [0.0f64; 4];
            if k > 4 {
                return Self {
                    singular: true,
                    piv: piv_out,
                    factors,
                    diag,
                };
            }

            for c in 0..k {
                let mut piv = c;
                let mut piv_abs = a[c][c].abs();
                for (r, row) in a.iter().enumerate().take(k).skip(c + 1) {
                    let cand_abs = row[c].abs();
                    if cand_abs > piv_abs {
                        piv = r;
                        piv_abs = cand_abs;
                    }
                }
                if piv_abs < 1e-12 {
                    return Self {
                        singular: true,
                        piv: piv_out,
                        factors,
                        diag,
                    };
                }
                piv_out[c] = piv as u8;
                a.swap(c, piv);
                let pivot = a[c];
                for (r, row) in a.iter_mut().enumerate().take(k) {
                    if r != c {
                        let f = row[c] / pivot[c];
                        factors[c][r] = f;
                        for (col, value) in row.iter_mut().enumerate().skip(c) {
                            *value -= f * pivot[col];
                        }
                    }
                }
            }

            for (i, d_slot) in diag.iter_mut().enumerate().take(k) {
                *d_slot = a[i][i];
            }

            Self {
                singular: false,
                piv: piv_out,
                factors,
                diag,
            }
        }
    }

    fn acumular_xt_x_antiguo_l10<const PERIODICA: bool>(
        um_buf: &[f64],
        um_cos_buf: &[f64],
        um_sin_buf: &[f64],
    ) -> [[f64; 4]; 4] {
        let k = if PERIODICA { 4 } else { 3 };
        let mut xt_x = [[0.0f64; 4]; 4];
        let um_cos_iter = if PERIODICA { um_cos_buf } else { um_buf };
        let um_sin_iter = if PERIODICA { um_sin_buf } else { um_buf };
        for (&um, (&uc, &us)) in um_buf
            .iter()
            .zip(um_cos_iter.iter().zip(um_sin_iter.iter()))
        {
            let x = fila_design_opt(um, PERIODICA, uc, us);
            for (row_x, &xr) in xt_x.iter_mut().zip(x.iter()).take(k) {
                for (cell, &xc) in row_x.iter_mut().zip(x.iter()).take(k) {
                    *cell += xr * xc;
                }
            }
        }
        xt_x
    }

    #[inline(always)]
    fn resolver_pre_antiguo_l10<const K: usize>(
        plan: &PlanGaussAntiguoL10,
        rhs: [f64; 4],
    ) -> Option<[f64; 4]> {
        if plan.singular || K > 4 {
            return None;
        }
        let mut b = rhs;
        for (c, (&piv_u8, factors_c)) in
            plan.piv.iter().zip(plan.factors.iter()).enumerate().take(K)
        {
            let piv = piv_u8 as usize;
            if piv >= K {
                return None;
            }
            b.swap(c, piv);
            let b_c = *b.get(c)?;
            for (r, (b_r, &f)) in b.iter_mut().zip(factors_c.iter()).enumerate().take(K) {
                if r != c {
                    *b_r -= f * b_c;
                }
            }
        }
        let mut x = [0.0f64; 4];
        for ((x_i, &b_i), &d_i) in x.iter_mut().zip(b.iter()).zip(plan.diag.iter()).take(K) {
            let val = b_i / d_i;
            if !val.is_finite() {
                return None;
            }
            *x_i = val;
        }
        Some(x)
    }

    #[inline(always)]
    fn sse_pasada2_antiguo_l10<const PERIODICA: bool>(
        y: &[f64],
        um_buf: &[f64],
        um_cos_buf: &[f64],
        um_sin_buf: &[f64],
        coef: [f64; 4],
    ) -> Option<f64> {
        let k = if PERIODICA { 4 } else { 3 };
        let um_cos_iter = if PERIODICA { um_cos_buf } else { um_buf };
        let um_sin_iter = if PERIODICA { um_sin_buf } else { um_buf };
        let mut sse = 0.0f64;
        for (&yi, (&um, (&uc, &us))) in y.iter().zip(
            um_buf
                .iter()
                .zip(um_cos_iter.iter().zip(um_sin_iter.iter())),
        ) {
            let x = fila_design_opt(um, PERIODICA, uc, us);
            let mut pred = 0.0f64;
            for (&cr, &xr) in coef.iter().zip(x.iter()).take(k) {
                pred += cr * xr;
            }
            let e = yi - pred;
            sse += e * e;
        }
        if sse.is_finite() {
            Some(sse)
        } else {
            None
        }
    }

    fn sse_base_con_plan_antiguo_l10<const PERIODICA: bool, const CALC_XTY1: bool>(
        y: &[f64],
        um_buf: &[f64],
        um_cos_buf: &[f64],
        um_sin_buf: &[f64],
        xt_y0: f64,
        xt_y1_in: f64,
        plan: &PlanGaussAntiguoL10,
    ) -> (Option<f64>, f64) {
        let xt_y1_fallback = if CALC_XTY1 { 0.0 } else { xt_y1_in };
        if plan.singular {
            return (None, xt_y1_fallback);
        }
        let n = y.len();
        if um_buf.len() < n || (PERIODICA && (um_cos_buf.len() < n || um_sin_buf.len() < n)) {
            return (None, xt_y1_fallback);
        }
        let mut xt_y = [xt_y0, xt_y1_fallback, 0.0, 0.0];
        let um_cos_iter = if PERIODICA { um_cos_buf } else { um_buf };
        let um_sin_iter = if PERIODICA { um_sin_buf } else { um_buf };

        for (&yi, (&um, (&uc, &us))) in y.iter().zip(
            um_buf
                .iter()
                .zip(um_cos_iter.iter().zip(um_sin_iter.iter())),
        ) {
            let x = fila_design_opt(um, PERIODICA, uc, us);
            if CALC_XTY1 {
                xt_y[1] += x[1] * yi;
            }
            xt_y[2] += x[2] * yi;
            if PERIODICA {
                xt_y[3] += x[3] * yi;
            }
        }

        let xt_y1_out = xt_y[1];
        let coef_opt = if PERIODICA {
            resolver_pre_antiguo_l10::<4>(plan, xt_y)
        } else {
            resolver_pre_antiguo_l10::<3>(plan, xt_y)
        };
        let Some(coef) = coef_opt else {
            return (None, xt_y1_out);
        };

        let sse_opt = sse_pasada2_antiguo_l10::<PERIODICA>(y, um_buf, um_cos_buf, um_sin_buf, coef);
        (sse_opt, xt_y1_out)
    }

    struct TablaVentanaFijaAntiguoL10 {
        n: usize,
        um: Box<[f64]>,
        um_cos: Box<[f64]>,
        um_sin: Box<[f64]>,
        plan_liso: Box<[PlanGaussAntiguoL10]>,
        plan_periodico: Box<[PlanGaussAntiguoL10]>,
    }

    impl TablaVentanaFijaAntiguoL10 {
        fn construir(n: usize, t0: usize) -> Self {
            let n = n.min(MAX_N);
            let t_end = (t0 + n.saturating_sub(1)) as f64;
            let tw = n.saturating_sub(1) as f64;
            let mut um_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M * n);
            let mut um_cos_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M * NUM_OMEGA * n);
            let mut um_sin_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M * NUM_OMEGA * n);
            let mut plan_liso_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M);
            let mut plan_per_vec = Vec::with_capacity(NUM_DELTA_TC * NUM_M * NUM_OMEGA);
            let mut u_buf = [0.0f64; MAX_N];
            let mut ln_u_buf = [0.0f64; MAX_N];
            let mut um_buf = [0.0f64; MAX_N];
            let mut um_cos_buf = [0.0f64; MAX_N];
            let mut um_sin_buf = [0.0f64; MAX_N];

            for &d in GRID_DELTA_TC.iter() {
                let t_c = t_end + d * tw;
                vector_u_buf(n, t0, t_c, &mut u_buf);
                for (ln_slot, &u_val) in ln_u_buf.iter_mut().zip(u_buf.iter()).take(n) {
                    *ln_slot = u_val.max(1e-300).ln();
                }
                for &m in GRID_M.iter() {
                    for (um_slot, &u_val) in um_buf.iter_mut().zip(u_buf.iter()).take(n) {
                        let um = u_val.powf(m);
                        *um_slot = um;
                        um_vec.push(um);
                    }
                    if let Some(um_slice) = um_buf.get(..n) {
                        let xt_x_liso = acumular_xt_x_antiguo_l10::<false>(um_slice, &[], &[]);
                        plan_liso_vec.push(PlanGaussAntiguoL10::desde_xt_x(xt_x_liso, 3));
                    }
                    for &omega in GRID_OMEGA.iter() {
                        for ((cos_slot, sin_slot), (&um, &ln_u)) in um_cos_buf
                            .iter_mut()
                            .zip(um_sin_buf.iter_mut())
                            .zip(um_buf.iter().zip(ln_u_buf.iter()))
                            .take(n)
                        {
                            let fase = omega * ln_u;
                            let uc = um * fase.cos();
                            let us = um * fase.sin();
                            *cos_slot = uc;
                            *sin_slot = us;
                            um_cos_vec.push(uc);
                            um_sin_vec.push(us);
                        }
                        if let (Some(um_slice), Some(uc_slice), Some(us_slice)) =
                            (um_buf.get(..n), um_cos_buf.get(..n), um_sin_buf.get(..n))
                        {
                            let xt_x_per =
                                acumular_xt_x_antiguo_l10::<true>(um_slice, uc_slice, us_slice);
                            plan_per_vec.push(PlanGaussAntiguoL10::desde_xt_x(xt_x_per, 4));
                        }
                    }
                }
            }

            Self {
                n,
                um: um_vec.into_boxed_slice(),
                um_cos: um_cos_vec.into_boxed_slice(),
                um_sin: um_sin_vec.into_boxed_slice(),
                plan_liso: plan_liso_vec.into_boxed_slice(),
                plan_periodico: plan_per_vec.into_boxed_slice(),
            }
        }

        #[inline(always)]
        fn idx_dm(d_idx: usize, m_idx: usize) -> Option<usize> {
            d_idx.checked_mul(NUM_M)?.checked_add(m_idx)
        }

        #[inline(always)]
        fn idx_dmo(d_idx: usize, m_idx: usize, o_idx: usize) -> Option<usize> {
            Self::idx_dm(d_idx, m_idx)?
                .checked_mul(NUM_OMEGA)?
                .checked_add(o_idx)
        }

        #[inline(always)]
        fn slice_bloque(buf: &[f64], bloque_idx: usize, n: usize) -> Option<&[f64]> {
            let start = bloque_idx.checked_mul(n)?;
            let end = start.checked_add(n)?;
            buf.get(start..end)
        }

        #[inline(always)]
        fn slice_um(&self, d_idx: usize, m_idx: usize) -> Option<&[f64]> {
            Self::slice_bloque(&self.um, Self::idx_dm(d_idx, m_idx)?, self.n)
        }

        #[inline(always)]
        fn slice_trig<'a>(
            &self,
            buf: &'a [f64],
            d_idx: usize,
            m_idx: usize,
            o_idx: usize,
        ) -> Option<&'a [f64]> {
            Self::slice_bloque(buf, Self::idx_dmo(d_idx, m_idx, o_idx)?, self.n)
        }

        #[inline(always)]
        fn slice_um_cos(&self, d_idx: usize, m_idx: usize, o_idx: usize) -> Option<&[f64]> {
            self.slice_trig(&self.um_cos, d_idx, m_idx, o_idx)
        }

        #[inline(always)]
        fn slice_um_sin(&self, d_idx: usize, m_idx: usize, o_idx: usize) -> Option<&[f64]> {
            self.slice_trig(&self.um_sin, d_idx, m_idx, o_idx)
        }

        #[inline(always)]
        fn plan_liso(&self, d_idx: usize, m_idx: usize) -> Option<&PlanGaussAntiguoL10> {
            self.plan_liso.get(Self::idx_dm(d_idx, m_idx)?)
        }

        #[inline(always)]
        fn plan_periodico(
            &self,
            d_idx: usize,
            m_idx: usize,
            o_idx: usize,
        ) -> Option<&PlanGaussAntiguoL10> {
            self.plan_periodico.get(Self::idx_dmo(d_idx, m_idx, o_idx)?)
        }

        fn bytes_datos(&self) -> usize {
            (self.um.len() + self.um_cos.len() + self.um_sin.len()) * std::mem::size_of::<f64>()
        }

        fn bytes_planes(&self) -> usize {
            (self.plan_liso.len() + self.plan_periodico.len())
                * std::mem::size_of::<PlanGaussAntiguoL10>()
        }
    }

    struct TablasFijasLpplsAntiguoL10 {
        w256: TablaVentanaFijaAntiguoL10,
        w192: TablaVentanaFijaAntiguoL10,
        w128: TablaVentanaFijaAntiguoL10,
    }

    impl TablasFijasLpplsAntiguoL10 {
        fn construir() -> Self {
            Self {
                w256: TablaVentanaFijaAntiguoL10::construir(N_VENTANA_FULL, 0),
                w192: TablaVentanaFijaAntiguoL10::construir(N_VENTANA_COLA75, T0_VENTANA_COLA75),
                w128: TablaVentanaFijaAntiguoL10::construir(N_VENTANA_COLA50, T0_VENTANA_COLA50),
            }
        }
    }

    static TABLAS_FIJAS_LPPLS_ANTIGUO_L10: std::sync::LazyLock<TablasFijasLpplsAntiguoL10> =
        std::sync::LazyLock::new(TablasFijasLpplsAntiguoL10::construir);

    #[inline(always)]
    fn tabla_fija_lppls_antiguo_l10(
        n: usize,
        t0: usize,
    ) -> Option<&'static TablaVentanaFijaAntiguoL10> {
        match (n, t0) {
            (N_VENTANA_FULL, 0) => Some(&TABLAS_FIJAS_LPPLS_ANTIGUO_L10.w256),
            (N_VENTANA_COLA75, T0_VENTANA_COLA75) => Some(&TABLAS_FIJAS_LPPLS_ANTIGUO_L10.w192),
            (N_VENTANA_COLA50, T0_VENTANA_COLA50) => Some(&TABLAS_FIJAS_LPPLS_ANTIGUO_L10.w128),
            _ => None,
        }
    }

    #[derive(Clone, Copy)]
    struct MejorCandidatoAntiguoL10 {
        sse_lp: f64,
        d: f64,
        m: f64,
        omega: f64,
        sse_lisa: f64,
    }

    fn ajustar_ventana_con_tabla_antiguo_l10(
        y: &[f64],
        t_end: f64,
        tw: f64,
        sst: f64,
        xt_y0: f64,
        tabla: &TablaVentanaFijaAntiguoL10,
    ) -> Option<AjusteVentana> {
        let mut mejor: Option<MejorCandidatoAntiguoL10> = None;

        for (d_idx, &d) in GRID_DELTA_TC.iter().enumerate() {
            for (m_idx, &m) in GRID_M.iter().enumerate() {
                let um = tabla.slice_um(d_idx, m_idx)?;
                let plan_liso = tabla.plan_liso(d_idx, m_idx)?;
                let (sse_lisa_val, xt_y1) = sse_base_con_plan_antiguo_l10::<false, true>(
                    y,
                    um,
                    &[],
                    &[],
                    xt_y0,
                    0.0,
                    plan_liso,
                );
                let Some(sse_lisa) = sse_lisa_val else {
                    continue;
                };
                let lisa_util = sse_lisa >= 1e-12 * sst;
                if !lisa_util {
                    continue;
                }
                for (o_idx, &omega) in GRID_OMEGA.iter().enumerate() {
                    let um_cos = tabla.slice_um_cos(d_idx, m_idx, o_idx)?;
                    let um_sin = tabla.slice_um_sin(d_idx, m_idx, o_idx)?;
                    let plan_per = tabla.plan_periodico(d_idx, m_idx, o_idx)?;
                    let (sse_lp_val, _) = sse_base_con_plan_antiguo_l10::<true, false>(
                        y, um, um_cos, um_sin, xt_y0, xt_y1, plan_per,
                    );
                    let Some(sse_lp) = sse_lp_val else {
                        continue;
                    };
                    let es_mejor = match mejor {
                        Some(prev) => sse_lp < prev.sse_lp,
                        None => true,
                    };
                    if es_mejor {
                        mejor = Some(MejorCandidatoAntiguoL10 {
                            sse_lp,
                            d,
                            m,
                            omega,
                            sse_lisa,
                        });
                    }
                }
            }
        }

        let MejorCandidatoAntiguoL10 {
            sse_lp,
            d,
            m,
            omega,
            sse_lisa,
        } = mejor?;
        let t_c = t_end + d * tw;
        let evidencia = (sse_lisa - sse_lp) / sst;
        if !evidencia.is_finite() {
            return None;
        }
        Some(AjusteVentana {
            t_c_abs: t_c,
            m,
            omega,
            evidencia,
        })
    }

    fn ajustar_ventana_opt_antiguo_l10(y: &[f64], t0: usize) -> Option<AjusteVentana> {
        let n = y.len();
        if !(2..=MAX_N).contains(&n) {
            return None;
        }
        let t_end = (t0 + n - 1) as f64;
        let tw = (n - 1) as f64;
        let media = y.iter().sum::<f64>() / n as f64;
        let sst: f64 = y.iter().map(|v| (v - media) * (v - media)).sum();
        if sst.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        let xt_y0 = suma_xty0_antiguo_l10(y);
        if let Some(tabla) = tabla_fija_lppls_antiguo_l10(n, t0) {
            return ajustar_ventana_con_tabla_antiguo_l10(y, t_end, tw, sst, xt_y0, tabla);
        }

        let mut u_buf = [0.0f64; MAX_N];
        let mut ln_u_buf = [0.0f64; MAX_N];
        let mut um_buf = [0.0f64; MAX_N];
        let mut um_cos_buf = [0.0f64; MAX_N];
        let mut um_sin_buf = [0.0f64; MAX_N];
        let mut sse_lisa_cache = [[None; 3]; 9];
        let mut mejor: Option<(f64, usize, usize, f64)> = None;

        for (d_idx, &d) in GRID_DELTA_TC.iter().enumerate() {
            let t_c = t_end + d * tw;
            vector_u_buf(n, t0, t_c, &mut u_buf);
            let mut ln_u_listo = false;
            for (m_idx, &m) in GRID_M.iter().enumerate() {
                for (um_slot, &u_val) in um_buf.iter_mut().zip(u_buf.iter()).take(n) {
                    *um_slot = u_val.powf(m);
                }
                let um_slice = um_buf.get(..n)?;
                let (sse_lisa_val, xt_y1) =
                    sse_base_con_xty::<false, true>(y, um_slice, &[], &[], xt_y0, 0.0);
                sse_lisa_cache[d_idx][m_idx] = sse_lisa_val;
                let lisa_util = match sse_lisa_val {
                    Some(v) => v >= 1e-12 * sst,
                    None => false,
                };
                if !lisa_util {
                    continue;
                }
                if !ln_u_listo {
                    for (ln_slot, &u_val) in ln_u_buf.iter_mut().zip(u_buf.iter()).take(n) {
                        *ln_slot = u_val.max(1e-300).ln();
                    }
                    ln_u_listo = true;
                }
                for &omega in GRID_OMEGA.iter() {
                    for ((cos_slot, sin_slot), (&um, &ln_u)) in um_cos_buf
                        .iter_mut()
                        .zip(um_sin_buf.iter_mut())
                        .zip(um_buf.iter().zip(ln_u_buf.iter()))
                        .take(n)
                    {
                        let fase = omega * ln_u;
                        *cos_slot = um * fase.cos();
                        *sin_slot = um * fase.sin();
                    }
                    let um_cos_slice = um_cos_buf.get(..n)?;
                    let um_sin_slice = um_sin_buf.get(..n)?;
                    let (sse_lp_val, _) = sse_base_con_xty::<true, false>(
                        y,
                        um_slice,
                        um_cos_slice,
                        um_sin_slice,
                        xt_y0,
                        xt_y1,
                    );
                    let sse_lp = match sse_lp_val {
                        Some(v) => v,
                        None => continue,
                    };
                    let es_mejor = match mejor {
                        Some((mejor_sse, _, _, _)) => sse_lp < mejor_sse,
                        None => true,
                    };
                    if es_mejor {
                        mejor = Some((sse_lp, d_idx, m_idx, omega));
                    }
                }
            }
        }

        let (sse_lp, d_idx, m_idx, omega) = mejor?;
        let d = GRID_DELTA_TC[d_idx];
        let m = GRID_M[m_idx];
        let t_c = t_end + d * tw;
        let sse_lisa = sse_lisa_cache[d_idx][m_idx]?;
        let evidencia = (sse_lisa - sse_lp) / sst;
        if !evidencia.is_finite() {
            return None;
        }
        Some(AjusteVentana {
            t_c_abs: t_c,
            m,
            omega,
            evidencia,
        })
    }

    fn ajustar_ventana_antiguo_l10(y: &[f64], t0: usize) -> Option<AjusteVentana> {
        if y.len() <= MAX_N {
            ajustar_ventana_opt_antiguo_l10(y, t0)
        } else {
            ajustar_ventana_vec(y, t0)
        }
    }

    fn lppls_ventana_antiguo_l10(
        precios: &[f64],
        paso_ms: u64,
    ) -> Result<InformeLppls, &'static str> {
        if paso_ms == 0 {
            return Err("paso_ms debe ser > 0");
        }
        if precios.len() < MIN_MUESTRAS {
            return Err("serie demasiado corta (n >= 64)");
        }
        if precios.iter().any(|p| !p.is_finite() || *p <= 0.0) {
            return Err("precios deben ser finitos y > 0");
        }
        let n = precios.len();
        let t_end = (n - 1) as f64;
        let full = ajustar_ventana_antiguo_l10(precios, 0)
            .ok_or("ventana degenerada (constante o singular)")?;
        let cola75 = ajustar_ventana_antiguo_l10(&precios[n / 4..], n / 4);
        let cola50 = ajustar_ventana_antiguo_l10(&precios[n / 2..], n / 2);
        let (ev75, ev50) = match (cola75, cola50) {
            (Some(a), Some(b)) => (a.evidencia, b.evidencia),
            _ => (f64::NAN, f64::NAN),
        };
        let estable = match (cola75, cola50) {
            (Some(a), Some(b)) => {
                let omegas = [full.omega, a.omega, b.omega];
                let emes = [full.m, a.m, b.m];
                let tcs = [full.t_c_abs, a.t_c_abs, b.t_c_abs];
                let dispersion_tc = tcs.iter().cloned().fold(f64::MIN, f64::max)
                    - tcs.iter().cloned().fold(f64::MAX, f64::min);
                let horizonte_menor = tcs.iter().cloned().fold(f64::MAX, f64::min) - t_end;
                full.evidencia > UMBRAL_EVIDENCIA
                    && a.evidencia > UMBRAL_EVIDENCIA_COLA
                    && b.evidencia > UMBRAL_EVIDENCIA_COLA
                    && (omegas.iter().cloned().fold(f64::MIN, f64::max)
                        - omegas.iter().cloned().fold(f64::MAX, f64::min))
                        <= 2.0
                    && (emes.iter().cloned().fold(f64::MIN, f64::max)
                        - emes.iter().cloned().fold(f64::MAX, f64::min))
                        <= 0.4
                    && dispersion_tc <= 0.35 * horizonte_menor
            }
            _ => false,
        };
        Ok(InformeLppls {
            t_c_ms_adelante: (full.t_c_abs - t_end) * paso_ms as f64,
            m: full.m,
            omega: full.omega,
            evidencia: full.evidencia,
            evidencia_cola75: ev75,
            evidencia_cola50: ev50,
            estable,
            n,
        })
    }

    fn gen_serie_l10(modo: usize, n: usize, seed: u64) -> Vec<f64> {
        match modo {
            // Serie constante real BTC ~90.000
            0 => vec![90_000.0 + (seed % 500) as f64; n],
            // Serie tipo BTC ~90.000 con saltos bruscos (flash-crash / rebote)
            1 => {
                let mut y = gen_precios_escala(0, n, seed, 90_000.0);
                let salto1 = (n / 3).max(1);
                let salto2 = ((2 * n) / 3).max(salto1 + 1).min(n.saturating_sub(1));
                for (i, slot) in y.iter_mut().enumerate() {
                    if (salto1..salto2).contains(&i) {
                        *slot *= 0.88;
                    } else if i >= salto2 {
                        *slot *= 1.14;
                    }
                }
                y
            }
            // Serie BTC ~90.000 burbuja + mitad final constante (cola50 degenerada -> NaN)
            2 => gen_precios_escala(5, n, seed, 90_000.0),
            // Serie BTC ~90.000 con burbuja LPPLS (distintas frecuencias/exponentes)
            3 => gen_precios_escala(2, n, seed, 90_000.0),
            // Serie BTC ~90.000 caminante + ruido
            4 => gen_precios_escala(3, n, seed, 90_000.0),
            // Serie altcoin escala baja 1e-5 con salto
            _ => {
                let mut y = gen_precios_escala(0, n, seed, 1e-5);
                let corte = n / 2;
                for slot in y.iter_mut().skip(corte) {
                    *slot *= 1.25;
                }
                y
            }
        }
    }

    #[test]
    fn lppls10_bit_a_bit_contra_antiguo() {
        let ventanas_fijas = [
            (N_VENTANA_FULL, 0usize),
            (N_VENTANA_COLA75, T0_VENTANA_COLA75),
            (N_VENTANA_COLA50, T0_VENTANA_COLA50),
        ];

        let mut bytes_datos_nuevo = 0usize;
        let mut bytes_datos_antiguo = 0usize;
        let mut bytes_planes_antiguo = 0usize;
        for &(n, t0) in &ventanas_fijas {
            let tn = tabla_fija_lppls(n, t0);
            let ta = tabla_fija_lppls_antiguo_l10(n, t0);
            assert!(tn.is_some() && ta.is_some());
            if let (Some(n_tab), Some(a_tab)) = (tn, ta) {
                bytes_datos_nuevo += n_tab.bytes_datos();
                bytes_datos_antiguo += a_tab.bytes_datos();
                bytes_planes_antiguo += a_tab.bytes_planes();
            }
        }
        assert_eq!(bytes_datos_nuevo, bytes_datos_antiguo);
        assert_eq!(
            bytes_planes_antiguo,
            810 * std::mem::size_of::<PlanGaussAntiguoL10>()
        );

        let mut seed = 0x71A2_9001_CAFE_1234u64;
        let mut n_informes = 0usize;
        let mut n_w256 = 0usize;
        let mut n_w192 = 0usize;
        let mut n_w128 = 0usize;

        // 1) >= 3000 llamadas completas a `lppls_ventana` (cubre w256 + w192 + w128).
        for caso in 0..3060usize {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let modo = caso % 6;
            let mut y = gen_serie_l10(modo, N_VENTANA_FULL, seed);
            let paso = if caso.is_multiple_of(5) {
                1
            } else {
                1 + (seed % 500)
            };
            // Inyeccion determinista de casos con NaN, -0.0 e Inf para validar paridad exacta de errores.
            if caso % 60 == 59 {
                let idx = (seed as usize) % N_VENTANA_FULL;
                if let Some(slot) = y.get_mut(idx) {
                    *slot = match (caso / 60) % 4 {
                        0 => f64::NAN,
                        1 => -0.0,
                        2 => f64::INFINITY,
                        _ => f64::NEG_INFINITY,
                    };
                }
            }
            let nuevo = lppls_ventana(&y, paso);
            let antiguo = lppls_ventana_antiguo_l10(&y, paso);
            let ctx = format!("lppls10_informe caso={caso} modo={modo} paso={paso}");
            assert_informe_eq(&nuevo, &antiguo, &ctx);
            n_informes += 1;
        }
        assert!(n_informes >= 3000);

        // 2) >= 3000 ventanas directas repartidas entre w256, w192 y w128 (1020 cada una).
        for caso in 0..3060usize {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let Some(&(n, t0)) = ventanas_fijas.get(caso % 3) else {
                continue;
            };
            let modo = (caso / 3) % 6;
            let y = gen_serie_l10(modo, n, seed);
            let nuevo = ajustar_ventana(&y, t0);
            let antiguo = ajustar_ventana_antiguo_l10(&y, t0);
            let ctx = format!("lppls10_ajuste caso={caso} n={n} t0={t0} modo={modo}");
            assert_ajuste_eq(&nuevo, &antiguo, &ctx);
            match n {
                N_VENTANA_FULL => n_w256 += 1,
                N_VENTANA_COLA75 => n_w192 += 1,
                N_VENTANA_COLA50 => n_w128 += 1,
                _ => {}
            }
        }
        assert_eq!(n_w256 + n_w192 + n_w128, 3060);
        assert!(n_w256 >= 1000 && n_w192 >= 1000 && n_w128 >= 1000);

        // 3) Casos directos de -0.0, NaN, Inf y mezcla singular/valida en pasada1+pasada2 vs antiguo_l10.
        for &(n, t0) in &ventanas_fijas {
            let (Some(tab_n), Some(tab_a)) =
                (tabla_fija_lppls(n, t0), tabla_fija_lppls_antiguo_l10(n, t0))
            else {
                continue;
            };
            let mut y_neg_zero_alt = vec![-0.0; n];
            for (i, slot) in y_neg_zero_alt.iter_mut().enumerate() {
                if !i.is_multiple_of(2) {
                    *slot = 90_000.0 + i as f64 * 0.25;
                }
            }
            let mut y_nan = gen_serie_l10(3, n, 0xDEAD_BEEF + n as u64);
            if let Some(slot) = y_nan.get_mut(n / 3) {
                *slot = f64::NAN;
            }
            let mut y_inf = gen_serie_l10(1, n, 0xFEED_FACE + n as u64);
            if let Some(slot) = y_inf.get_mut(n - 1) {
                *slot = f64::INFINITY;
            }
            let mut y_overflow = gen_serie_l10(4, n, 0xCAFE_BABE + n as u64);
            if let Some(slot) = y_overflow.get_mut(0) {
                *slot = 1e308;
            }

            let especiales = [
                ("todo_menos_cero", vec![-0.0; n]),
                ("alterna_menos_cero_btc", y_neg_zero_alt),
                ("nan_interno", y_nan),
                ("inf_interno", y_inf),
                ("overflow_1e308", y_overflow),
                ("btc_salto", gen_serie_l10(1, n, 0x1234_5678 + n as u64)),
            ];
            for (nombre, y) in &especiales {
                let ctx = format!("especial_{nombre}_n{n}");
                assert_ajuste_eq(
                    &ajustar_ventana(y, t0),
                    &ajustar_ventana_antiguo_l10(y, t0),
                    &ctx,
                );
                let sum_y = 0.0f64 + y.iter().sum::<f64>();
                let xty0_ant = suma_xty0_antiguo_l10(y);
                assert_eq!(sum_y.to_bits(), xty0_ant.to_bits(), "{ctx}: sum_y vs xty0");

                for d_idx in [0usize, 4, 8] {
                    for m_idx in 0..NUM_M {
                        let (
                            Some(um_n),
                            Some(um2_n),
                            Some(plan_l_n),
                            Some(trig8),
                            Some(trig_cola),
                            Some(planes_per_n),
                            Some(um_a),
                            Some(plan_l_a),
                        ) = (
                            tab_n.slice_um(d_idx, m_idx),
                            tab_n.slice_um2(d_idx, m_idx),
                            tab_n.plan_liso(d_idx, m_idx),
                            tab_n.slice_trig8(d_idx, m_idx),
                            tab_n.slice_trig_cola(d_idx, m_idx),
                            tab_n.slice_plan_periodico(d_idx, m_idx),
                            tab_a.slice_um(d_idx, m_idx),
                            tab_a.plan_liso(d_idx, m_idx),
                        )
                        else {
                            continue;
                        };
                        let (sse_l_n, xty1_n) = sse_lisa_con_plan(y, um_n, um2_n, sum_y, plan_l_n);
                        let (sse_l_a, xty1_a) = sse_base_con_plan_antiguo_l10::<false, true>(
                            y,
                            um_a,
                            &[],
                            &[],
                            xty0_ant,
                            0.0,
                            plan_l_a,
                        );
                        assert!(
                            sse_eq_bits(sse_l_n, sse_l_a),
                            "{ctx} d={d_idx} m={m_idx} lisa"
                        );
                        assert_eq!(xty1_n.to_bits(), xty1_a.to_bits());

                        let sses_n = match pasada1_y_resolver_periodicas(
                            y,
                            trig8,
                            trig_cola,
                            planes_per_n,
                            sum_y,
                            xty1_n,
                        ) {
                            Some(coefs) => {
                                pasada2_periodica_fusionada(y, um_n, trig8, trig_cola, &coefs)
                            }
                            None => [None; NUM_OMEGA],
                        };
                        for (o_idx, &sse_n_o) in sses_n.iter().enumerate() {
                            let (Some(uc_a), Some(us_a), Some(plan_p_a)) = (
                                tab_a.slice_um_cos(d_idx, m_idx, o_idx),
                                tab_a.slice_um_sin(d_idx, m_idx, o_idx),
                                tab_a.plan_periodico(d_idx, m_idx, o_idx),
                            ) else {
                                continue;
                            };
                            let (sse_a_o, _) = sse_base_con_plan_antiguo_l10::<true, false>(
                                y, um_a, uc_a, us_a, xty0_ant, xty1_a, plan_p_a,
                            );
                            assert!(
                                sse_eq_bits(sse_n_o, sse_a_o),
                                "{ctx} d={d_idx} m={m_idx} o={o_idx}: n={sse_n_o:?} a={sse_a_o:?}"
                            );
                        }
                    }
                }
            }
        }

        // 4) Mezcla de carriles singulares y validos en pasada1+pasada2 vs antiguo_l10.
        if let (Some(tab_n), Some(tab_a)) = (
            tabla_fija_lppls(N_VENTANA_COLA50, T0_VENTANA_COLA50),
            tabla_fija_lppls_antiguo_l10(N_VENTANA_COLA50, T0_VENTANA_COLA50),
        ) {
            if let (Some(um_n), Some(trig8), Some(trig_cola), Some(planes_ok_n), Some(um_a)) = (
                tab_n.slice_um(0, 0),
                tab_n.slice_trig8(0, 0),
                tab_n.slice_trig_cola(0, 0),
                tab_n.slice_plan_periodico(0, 0),
                tab_a.slice_um(0, 0),
            ) {
                let mat_sing = [
                    [1.0, 2.0, 3.0, 4.0],
                    [1.0, 2.0, 3.0, 4.0],
                    [0.0; 4],
                    [0.0; 4],
                ];
                let plan_sing4_n = PlanGauss4::desde_xt_x(mat_sing);
                let plan_sing4_a = PlanGaussAntiguoL10::desde_xt_x(mat_sing, 4);
                let mut planes_mix_n = *planes_ok_n;
                for (o_idx, slot) in planes_mix_n.iter_mut().enumerate() {
                    if o_idx.is_multiple_of(2) {
                        *slot = plan_sing4_n;
                    }
                }
                let y_mix = gen_serie_l10(1, N_VENTANA_COLA50, 0x7777_8888);
                let sum_y_mix: f64 = y_mix.iter().sum();
                let mut xty1_mix = 0.0f64;
                for (&umi, &yi) in um_n.iter().zip(y_mix.iter()) {
                    xty1_mix += umi * yi;
                }
                let coefs_mix = pasada1_y_resolver_periodicas(
                    &y_mix,
                    trig8,
                    trig_cola,
                    &planes_mix_n,
                    sum_y_mix,
                    xty1_mix,
                );
                assert!(coefs_mix.is_some());
                if let Some(coefs) = coefs_mix {
                    let sses_mix =
                        pasada2_periodica_fusionada(&y_mix, um_n, trig8, trig_cola, &coefs);
                    for (o_idx, &sse_n_o) in sses_mix.iter().enumerate() {
                        if let (Some(uc_a), Some(us_a), Some(plan_p_a)) = (
                            tab_a.slice_um_cos(0, 0, o_idx),
                            tab_a.slice_um_sin(0, 0, o_idx),
                            tab_a.plan_periodico(0, 0, o_idx),
                        ) {
                            let plan_ref = if o_idx.is_multiple_of(2) {
                                &plan_sing4_a
                            } else {
                                plan_p_a
                            };
                            let (sse_a_o, _) = sse_base_con_plan_antiguo_l10::<true, false>(
                                &y_mix, um_a, uc_a, us_a, sum_y_mix, xty1_mix, plan_ref,
                            );
                            assert!(sse_eq_bits(sse_n_o, sse_a_o));
                        }
                    }
                }
            }
        }

        // 5) Empate exacto de SSE entre las 9 frecuencias (gana el menor o_idx = GRID_OMEGA[0]).
        if let Some(tab_n) = tabla_fija_lppls(N_VENTANA_COLA50, T0_VENTANA_COLA50) {
            if let (Some(um_n), Some(trig8), Some(trig_cola)) = (
                tab_n.slice_um(0, 0),
                tab_n.slice_trig8(0, 0),
                tab_n.slice_trig_cola(0, 0),
            ) {
                let y_tie = vec![42.0f64; N_VENTANA_COLA50];
                let coefs_tie = CoefsPeriodicos9 {
                    c0_adj8: Lane8([42.0; 8]),
                    c1_8: Lane8([0.0; 8]),
                    c2_8: Lane8([0.0; 8]),
                    c3_8: Lane8([0.0; 8]),
                    c0_adj_cola: 42.0,
                    c1_cola: 0.0,
                    c2_cola: 0.0,
                    c3_cola: 0.0,
                    valido8: [true; 8],
                    valido_cola: true,
                };
                let sses_tie =
                    pasada2_periodica_fusionada(&y_tie, um_n, trig8, trig_cola, &coefs_tie);
                let mut ganador: Option<(f64, f64)> = None;
                for (&omega, &sse_opt) in GRID_OMEGA.iter().zip(sses_tie.iter()) {
                    assert_eq!(sse_opt.map(f64::to_bits), Some(0.0f64.to_bits()));
                    if let Some(sse_lp) = sse_opt {
                        let es_mejor = match ganador {
                            Some((prev_sse, _)) => sse_lp < prev_sse,
                            None => true,
                        };
                        if es_mejor {
                            ganador = Some((sse_lp, omega));
                        }
                    }
                }
                assert_eq!(
                    ganador.map(|(_, w)| w.to_bits()),
                    Some(GRID_OMEGA[0].to_bits())
                );
            }
        }
    }
}
