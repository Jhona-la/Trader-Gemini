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

/// SSE con la misma aritmética que `sse_base`, leyendo de buffers los
/// valores ya calculados (`um`, `um*cos`, `um*sin`). `None` en los mismos
/// casos (sistema singular o SSE no finito).
fn sse_base_opt(
    y: &[f64],
    periodica: bool,
    um_buf: &[f64],
    um_cos_buf: &[f64],
    um_sin_buf: &[f64],
) -> Option<f64> {
    let n = y.len();
    let k = if periodica { 4 } else { 3 };
    let mut xt_x = [[0.0f64; 4]; 4];
    let mut xt_y = [0.0f64; 4];
    for i in 0..n {
        let x = fila_design_opt(um_buf[i], periodica, um_cos_buf[i], um_sin_buf[i]);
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
        let x = fila_design_opt(um_buf[i], periodica, um_cos_buf[i], um_sin_buf[i]);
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

/// Escribe u = (t_c − t)/T_w en un buffer de pila. Sólo para `n <= MAX_N`.
#[inline(always)]
fn vector_u_buf(n: usize, t0: usize, t_c: f64, buf: &mut [f64; MAX_N]) {
    let tw = (n - 1) as f64;
    for (i, slot) in buf.iter_mut().enumerate().take(n) {
        *slot = (t_c - (t0 + i) as f64) / tw;
    }
}

/// Ajuste LPPLS con buffers en pila y valores precalculados para
/// `y.len() <= MAX_N`. Misma selección por mínimo SSE, mismo orden de
/// evaluación de la grilla y mismo resultado bit a bit que el camino con
/// `Vec`.
fn ajustar_ventana_opt(y: &[f64], t0: usize) -> Option<AjusteVentana> {
    let n = y.len();
    let t_end = (t0 + n - 1) as f64;
    let tw = (n - 1) as f64;
    let media = y.iter().sum::<f64>() / n as f64;
    let sst: f64 = y.iter().map(|v| (v - media) * (v - media)).sum();
    if sst.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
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
            let sse_lisa_val =
                sse_base_opt(y, false, &um_buf[..n], &um_cos_buf[..n], &um_sin_buf[..n]);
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
                let sse_lp =
                    match sse_base_opt(y, true, &um_buf[..n], &um_cos_buf[..n], &um_sin_buf[..n]) {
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
}
