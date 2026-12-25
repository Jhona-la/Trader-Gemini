//! QO-M1 / S5 — ESTADÍSTICA DE SELECCIÓN Y CONTROL DE MULTIPLICIDAD:
//! Deflated Sharpe Ratio (DSR) y Probabilistic Sharpe Ratio (PSR), Bailey & López de Prado (2014).
//!
//! # Por qué existe
//! La auditoría matemática halló que las compuertas de optimización y promoción
//! seleccionan sobre Sharpe/WR/PF crudos SIN control de multiplicidad: con N candidatos,
//! el mejor por puro azar supera cualquier umbral fijo. El DSR corrige el Sharpe por:
//! (a) el número de pruebas realizadas N y (b) la asimetría y curtosis de los retornos.
//! Sólo un edge que SOBREVIVE la corrección es estadísticamente real.
//!
//! # Matemática
//! PSR(SR*) = Φ( (SR − SR*) · √(n−1) / √(1 − γ₃·SR + (γ₄−1)/4 · SR²) )
//!   donde γ₃ = skewness, γ₄ = kurtosis (no exceso), Φ = CDF normal.
//! DSR = PSR(SR*) con SR* = el Sharpe esperado del MEJOR de N pruebas bajo H₀ (Gumbel, eq. 5):
//!
//! E[max SR] ≈ σ_SR · [ (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) ]

/// Momentos de una serie de retornos (media, desviación, skewness, kurtosis).
/// Kurtosis NO excesiva (normal = 3).
#[derive(Debug, Clone, Copy)]
pub struct ReturnMoments {
    pub mean: f64,
    pub sd: f64,
    pub skewness: f64,
    pub kurtosis: f64,
    pub n: usize,
}

pub fn compute_moments(returns: &[f64]) -> Option<ReturnMoments> {
    let mut n = 0usize;
    let mut sum = 0.0f64;
    for &r in returns {
        if r.is_finite() {
            n += 1;
            sum += r;
        }
    }
    if n < 20 {
        return None;
    }
    let nf = n as f64;
    let mean = sum / nf;
    let mut var_sum = 0.0f64;
    for &r in returns {
        if r.is_finite() {
            let d = r - mean;
            var_sum += d * d;
        }
    }
    let var = var_sum / (nf - 1.0);
    let sd = var.sqrt();
    if sd <= 1e-12 {
        return None;
    }
    let mut m3_sum = 0.0f64;
    let mut m4_sum = 0.0f64;
    for &r in returns {
        if r.is_finite() {
            let z = (r - mean) / sd;
            let z2 = z * z;
            m3_sum += z2 * z;
            m4_sum += z2 * z2;
        }
    }
    Some(ReturnMoments {
        mean,
        sd,
        skewness: m3_sum / nf,
        kurtosis: m4_sum / nf,
        n,
    })
}

/// Sharpe del período (media/σ). El llamador anualiza si quiere.
#[inline]
pub fn sharpe(m: &ReturnMoments) -> f64 {
    if m.sd <= 1e-12 {
        return 0.0;
    }
    m.mean / m.sd
}

/// PSR — Probabilistic Sharpe Ratio (Bailey & LdP 2012, eq. 4).
#[inline]
pub fn psr(m: &ReturnMoments, sr: f64, sr_benchmark: f64) -> f64 {
    let se = sharpe_std_error(m, sr);
    if se <= 1e-12 {
        return 0.5;
    }
    let z = (sr - sr_benchmark) / se;
    normal_cdf(z)
}

/// Error estándar asintótico del estimador de Sharpe bajo retornos no-normales
/// (Mertens 2002, Lo 2002, Bailey & López de Prado 2012 eq. 4, 2014 eq. 7).
///
/// ```text
/// σ_SR = √[ (1 − γ₃·SR + ((γ₄ − 1)/4)·SR²) / (n − 1) ]
/// ```
///
/// Para distribuciones leptocúrticas (γ₄ > 3) como retornos cripto, σ_SR es
/// estrictamente mayor que el i.i.d. gaussiano 1/√(n−1), elevando el listón
/// de deflación E[max SR] para evitar falsos positivos por colas pesadas.
#[inline]
pub fn sharpe_std_error(m: &ReturnMoments, sr: f64) -> f64 {
    let n = m.n as f64;
    if n < 2.0 {
        return 0.0;
    }
    // R4-B3/B6 + R5-B3: γ₄ pisado al gaussiano (3.0) y γ₃ desconfiado en
    // la región degenerada. El discriminante de Mertens 1−γ₃·SR+((γ₄−1)/4)SR²
    // cruza ≤0 cuando γ₃² > γ₄−1 (ej γ₃=2, SR=2 → −1): ahí el fallback
    // 1/√(n−1) era ANTI-conservador y la cota al discriminante dejaría σ→0
    // en el vértice (peor aún). Resolución: si la asimetría medida vuelve
    // IMAGINARIA la varianza asintótica, se desconfía del término de skew
    // (γ₃→0) y se conserva el de curtosis — denom ≥ 1+((g4−1)/4)SR² ≥ 1:
    // leptocúrtico honesto, jamás sub-gaussiano, justo donde la muestra
    // es débil. La región legítima (denom > 0) usa la fórmula intacta.
    let g4 = m.kurtosis.max(3.0);
    let denom_raw = 1.0 - m.skewness * sr + (g4 - 1.0) / 4.0 * sr * sr;
    let denom_sq = if denom_raw > 0.0 {
        denom_raw
    } else {
        1.0 + (g4 - 1.0) / 4.0 * sr * sr
    };
    (denom_sq / (n - 1.0)).sqrt()
}

/// Constante de Euler–Mascheroni (γ), la que aparece en la aproximación de
/// Gumbel al máximo de N variables normales.
pub const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

/// E[max SR] de N pruebas independientes bajo H₀ — Bailey & López de Prado (2014), ec. 5:
///
/// ```text
/// E[max SR] ≈ σ_SR · [ (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) ]
/// ```
#[inline]
pub fn expected_max_sharpe(n_trials: usize, sr_sigma: f64) -> f64 {
    let n = (n_trials.max(2)) as f64;
    let z1 = inverse_normal_cdf(1.0 - 1.0 / n);
    let z2 = inverse_normal_cdf(1.0 - 1.0 / (n * std::f64::consts::E));
    let e_max = (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2;
    if e_max.is_finite() && sr_sigma.is_finite() {
        sr_sigma * e_max
    } else {
        0.0
    }
}

/// DSR — Deflated Sharpe Ratio (Bailey & LdP 2014, eq. 7 y 8).
/// H1-4: Utiliza el error estándar asintótico no-normal `sharpe_std_error` que incorpora
/// el sesgo γ₃ y la curtosis γ₄ pesada de la muestra, garantizando que el listón
/// de deflación E[max SR] sea riguroso y conservador frente a ruido leptocúrtico.
#[inline]
pub fn dsr(m: &ReturnMoments, n_trials: usize) -> f64 {
    let sr = sharpe(m);
    let n_obs = m.n as f64;
    if n_obs < 2.0 {
        return 0.0;
    }
    let sr_sigma = sharpe_std_error(m, sr);
    let sr_benchmark = expected_max_sharpe(n_trials, sr_sigma);
    psr(m, sr, sr_benchmark)
}

/// Φ⁻¹ — función cuantil de la normal estándar (Peter Acklam, error relativo < 1,15e-9).
#[inline]
pub fn inverse_normal_cdf(p: f64) -> f64 {
    if !p.is_finite() || p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.024_25;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// CDF normal estándar — Abramowitz & Stegun 7.1.26 (|ε| < 7.5e-8).
#[inline]
pub fn normal_cdf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.231_641_9 * ax);
    let poly = t * (0.319_381_530
        + t * (-0.356_563_782
            + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    let cdf_pos = 1.0 - poly * (-0.5 * ax * ax).exp() / (2.0 * std::f64::consts::PI).sqrt();
    0.5 * (1.0 + sign * (2.0 * cdf_pos - 1.0))
}

/// Umbral DSR estándar de la industria.
pub const DSR_THRESHOLD: f64 = 0.95;

#[derive(Debug, Clone, Copy)]
pub struct SelectionVerdict {
    pub dsr: f64,
    pub passes: bool,
    pub n_trials: usize,
    pub note: &'static str,
}

pub fn edge_survives_multiplicity(returns: &[f64], n_trials: usize) -> SelectionVerdict {
    match compute_moments(returns) {
        Some(m) => {
            let d = dsr(&m, n_trials);
            SelectionVerdict {
                dsr: d,
                passes: d >= DSR_THRESHOLD,
                n_trials,
                note: if d >= DSR_THRESHOLD {
                    "edge REAL al 95% tras corrección por multiplicidad"
                } else {
                    "ruido: el mejor de N pruebas sin edge supera este Sharpe por azar"
                },
            }
        }
        None => SelectionVerdict {
            dsr: 0.0,
            passes: false,
            n_trials,
            note: "muestra insuficiente (<20 retornos finitos)",
        },
    }
}

// ============================================================================
// ESTUDIO 2 · CARRIL E1 · COMPUERTA PBO + SHARPE DEFLACTADO EN SOMBRA
// ============================================================================
// Diseño: `.agent_tx/diagnostics/auditoria_perdidas/codex_app_compuerta_pbo_dsr_v2.md`
// (§2, líneas 63-97; contratos en 165-172). Pedido: `pedido_E1.md` §§2-7.
//
// Núcleo PURO: mismas entradas, mismas salidas. Sin I/O, sin reloj, sin azar
// implícito, sin variables de entorno, sin estado global ni cachés. Todo entra
// por parámetro o por estructuras inmutables. SOMBRA: nada de lo que sigue
// bloquea, veta, dimensiona ni promueve; las protecciones contra la ruina y la
// decisión vigente conservan su orden completo. El DSR heredado (arriba) no
// cambia de semántica: de él sólo se reutilizan `normal_cdf`,
// `inverse_normal_cdf` y `EULER_MASCHERONI`.

/// Calibración pura del par de cortes (Clopper-Pearson, mínimos de diseño,
/// ajuste y confirmación sobre bancos sintéticos inyectados).
pub mod calibration;

/// Cálculo del Estudio 2: CSCV/PBO, DSR publicado, momentos de Pearson, q,
/// número efectivo, contrato de selección y adaptador sintético en sombra.
pub mod estudio2 {
    use super::calibration::{self, DecisionSombra, ParConfirmado};
    use super::{inverse_normal_cdf, normal_cdf, EULER_MASCHERONI};

    /// Causa estable de un resultado N/D. Un N/D nunca promueve.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum CausaNd {
        /// Dimensiones, orientación o bloques incompatibles.
        GeometriaInvalida,
        /// Algún retorno no es finito.
        DatosNoFinitos,
        /// Varianza nula o al límite de resolución.
        VarianzaDegenerada,
        /// Menos de dos candidatos comparables.
        UnSoloCandidato,
        /// Calendario con hueco, fecha repetida o desordenada.
        HuecoCalendario,
        /// La ventana toca o cruza la partición F sellada.
        CruzaVentanaF,
        /// El nominado no pertenece al banco.
        CandidatoAjeno,
        /// El banco no es el esperado (identidad o hash ajeno).
        BancoAjeno,
        /// q no es finito y positivo por encima de la tolerancia registrada.
        QDegenerado,
        /// Correlación media negativa: sin descuento, N/D conjunto.
        DependenciaNegativa,
        /// Dependencia no finita o fuera de [−1, 1].
        DependenciaNoAcreditada,
        /// La conjunción supera el corte sólo con la curtosis empírica < 3.
        SensibilidadCurtosis,
        /// Sin par de cortes confirmado por calibración.
        SinParConfirmado,
        /// Alguna métrica necesaria para la decisión es N/D.
        MetricaNd,
        /// Muestra por debajo del mínimo de diseño o del cálculo.
        MuestraInsuficiente,
        /// La cota superior de falsa promoción rebasa el límite.
        FalsaPromocionNoAcotada,
        /// La cota inferior de potencia no alcanza el mínimo.
        PotenciaNoConfirmada,
        /// Bancos de ajuste y confirmación no independientes.
        BancosNoIndependientes,
        /// Una familia aparece más de una vez en un banco.
        FamiliaRepetida,
        /// Ningún par de la rejilla cumple falsa promoción y potencia.
        SinSolucionDeAjuste,
    }

    /// Tolerancia registrada para declarar q degenerado (diseño v2:97).
    pub const Q_TOLERANCIA: f64 = 1e-12;
    /// Tolerancia relativa de varianza degenerada: s ≤ TOL·|media| o s = 0.
    pub const TOL_VARIANZA_RELATIVA: f64 = 1e-12;
    /// Holgura del techo de n_eff frente al redondeo binario (diseño v2:82).
    pub const TOL_TECHO_NEFF: f64 = 1e-9;

    /// Orientación EXPLÍCITA de la matriz (diseño v2:57, QODER C3).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Orientacion {
        /// Filas = observaciones diarias (T), columnas = políticas (N).
        FilasSonTiempo,
        /// Filas = políticas (N), columnas = observaciones diarias (T).
        FilasSonPoliticas,
    }

    /// Matriz de retornos en orden de filas con su orientación declarada.
    #[derive(Debug, Clone, PartialEq)]
    pub struct MatrizRetornos {
        pub datos: Vec<f64>,
        pub filas: usize,
        pub columnas: usize,
        pub orientacion: Orientacion,
    }

    impl MatrizRetornos {
        /// Series por política (N vectores de largo T) según la orientación.
        pub fn por_politica(&self) -> Result<Vec<Vec<f64>>, CausaNd> {
            if self.filas == 0
                || self.columnas == 0
                || self.datos.len() != self.filas * self.columnas
            {
                return Err(CausaNd::GeometriaInvalida);
            }
            if self.datos.iter().any(|v| !v.is_finite()) {
                return Err(CausaNd::DatosNoFinitos);
            }
            let series = match self.orientacion {
                Orientacion::FilasSonTiempo => (0..self.columnas)
                    .map(|j| {
                        (0..self.filas)
                            .map(|t| self.datos[t * self.columnas + j])
                            .collect()
                    })
                    .collect(),
                Orientacion::FilasSonPoliticas => self
                    .datos
                    .chunks(self.columnas)
                    .map(|fila| fila.to_vec())
                    .collect(),
            };
            Ok(series)
        }
    }

    /// Coeficiente binomial exacto en u64 (0 si k > n).
    pub fn binomial(n: u64, k: u64) -> u64 {
        if k > n {
            return 0;
        }
        let k = k.min(n - k);
        let mut acc: u128 = 1;
        for i in 0..k {
            acc = acc * u128::from(n - i) / u128::from(i + 1);
        }
        u64::try_from(acc).unwrap_or(u64::MAX)
    }

    /// Tope de bloques: 16 son 12 870 repartos, el tamaño del artículo original y del diseño v2. Con 30
    /// serían 155 millones, y cada uno evalúa todos los candidatos: la compuerta no acabaría.
    pub const S_MAXIMO: usize = 16;

    /// Máscaras de bloques IS de las combinaciones dirigidas de S/2 bloques,
    /// en orden ascendente; el OOS es el complemento (diseño v2:65).
    pub fn combinaciones_dirigidas(s: usize) -> Result<Vec<u32>, CausaNd> {
        if s < 2 || !s.is_multiple_of(2) || s > S_MAXIMO {
            return Err(CausaNd::GeometriaInvalida);
        }
        let mitad = (s / 2) as u32;
        Ok((0u32..(1u32 << s))
            .filter(|m| m.count_ones() == mitad)
            .collect())
    }

    /// Sharpe muestral (divisor T−1) o `None` si la varianza es degenerada.
    fn sharpe_muestral(x: &[f64]) -> Option<f64> {
        if x.len() < 2 {
            return None;
        }
        let n = x.len() as f64;
        let media = x.iter().sum::<f64>() / n;
        let s = (x.iter().map(|v| (v - media) * (v - media)).sum::<f64>() / (n - 1.0)).sqrt();
        if !s.is_finite() || s == 0.0 || s <= TOL_VARIANZA_RELATIVA * media.abs() {
            return None;
        }
        Some(media / s)
    }

    /// Veces que cada bloque aparece en IS a lo largo de las combinaciones.
    pub fn cobertura_de_bloques(s: usize) -> Result<Vec<u64>, CausaNd> {
        let mut veces = vec![0u64; s];
        for mascara in combinaciones_dirigidas(s)? {
            for (b, v) in veces.iter_mut().enumerate() {
                if (mascara >> b) & 1 == 1 {
                    *v += 1;
                }
            }
        }
        Ok(veces)
    }

    /// Evaluación de un split: ganador IS y su rango OOS.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct EvalSplit {
        pub ganador: usize,
        pub ganador_id: u32,
        pub empate_is: bool,
        pub rango_oos: f64,
        pub omega: f64,
        pub logit: f64,
    }

    /// Ganador IS por máximo con desempate por ID ascendente; rango OOS de
    /// peor a mejor con rango medio en empate; ω = r/(N+1), λ = ln(ω/(1−ω)).
    pub fn evaluar_split(is: &[f64], oos: &[f64], ids: &[u32]) -> Result<EvalSplit, CausaNd> {
        let n = ids.len();
        if n < 2 {
            return Err(CausaNd::UnSoloCandidato);
        }
        if is.len() != n || oos.len() != n {
            return Err(CausaNd::GeometriaInvalida);
        }
        if is.iter().chain(oos.iter()).any(|v| !v.is_finite()) {
            return Err(CausaNd::DatosNoFinitos);
        }
        let mut ganador = 0usize;
        for j in 1..n {
            let mejor = is[j] > is[ganador];
            let empata_con_id_menor = is[j] == is[ganador] && ids[j] < ids[ganador];
            if mejor || empata_con_id_menor {
                ganador = j;
            }
        }
        let empate_is = (0..n).any(|j| j != ganador && is[j] == is[ganador]);
        let w = oos[ganador];
        let menores = oos.iter().filter(|&&v| v < w).count() as f64;
        let iguales = oos.iter().filter(|&&v| v == w).count() as f64;
        // Rango de peor a mejor con rango medio: L + (E + 1)/2.
        let rango_oos = menores + (iguales + 1.0) / 2.0;
        let omega = rango_oos / (n as f64 + 1.0);
        let logit = (omega / (1.0 - omega)).ln();
        Ok(EvalSplit {
            ganador,
            ganador_id: ids[ganador],
            empate_is,
            rango_oos,
            omega,
            logit,
        })
    }

    /// Signo del logit decidido por el rango: inclusivo r ≤ (N+1)/2,
    /// estricto r < (N+1)/2 (diseño v2:73).
    pub fn lambda_no_positivo(rango: f64, n: usize, inclusivo: bool) -> bool {
        let doble = 2.0 * rango;
        let centro = n as f64 + 1.0;
        if inclusivo {
            doble <= centro
        } else {
            doble < centro
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct SplitCscv {
        pub mascara_is: u32,
        pub eval: EvalSplit,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct ResultadoCscv {
        pub k_esperado: usize,
        pub k_valido: usize,
        pub pbo_inclusivo: f64,
        pub pbo_estricto: f64,
        pub frecuencia_mediana: f64,
        pub empates_is: usize,
        pub splits: Vec<SplitCscv>,
    }

    /// CSCV con S bloques contiguos iguales y Sharpe de la unión (diseño v2:63-73).
    pub fn cscv_pbo(
        matriz: &MatrizRetornos,
        ids: &[u32],
        s: usize,
    ) -> Result<ResultadoCscv, CausaNd> {
        let series = matriz.por_politica()?;
        let n = series.len();
        if ids.len() != n {
            return Err(CausaNd::GeometriaInvalida);
        }
        if n < 2 {
            return Err(CausaNd::UnSoloCandidato);
        }
        let mut ordenados = ids.to_vec();
        ordenados.sort_unstable();
        ordenados.dedup();
        if ordenados.len() != n {
            return Err(CausaNd::GeometriaInvalida);
        }
        let t = series[0].len();
        if s == 0 || t % s != 0 {
            return Err(CausaNd::GeometriaInvalida);
        }
        let largo = t / s;
        if largo * (s / 2) < 2 {
            return Err(CausaNd::GeometriaInvalida);
        }
        let mascaras = combinaciones_dirigidas(s)?;
        let union = |serie: &[f64], mascara: u32, dentro: bool| -> Vec<f64> {
            (0..s)
                .filter(|&b| ((mascara >> b) & 1 == 1) == dentro)
                .flat_map(|b| serie[b * largo..(b + 1) * largo].iter().copied())
                .collect()
        };
        let mut splits = Vec::with_capacity(mascaras.len());
        for &mascara in &mascaras {
            let mut is = Vec::with_capacity(n);
            let mut oos = Vec::with_capacity(n);
            for serie in &series {
                is.push(
                    sharpe_muestral(&union(serie, mascara, true))
                        .ok_or(CausaNd::VarianzaDegenerada)?,
                );
                oos.push(
                    sharpe_muestral(&union(serie, mascara, false))
                        .ok_or(CausaNd::VarianzaDegenerada)?,
                );
            }
            splits.push(SplitCscv {
                mascara_is: mascara,
                eval: evaluar_split(&is, &oos, ids)?,
            });
        }
        let k = splits.len();
        let kf = k as f64;
        let contar = |inclusivo: bool| {
            splits
                .iter()
                .filter(|sp| lambda_no_positivo(sp.eval.rango_oos, n, inclusivo))
                .count() as f64
        };
        let mediana = splits
            .iter()
            .filter(|sp| 2.0 * sp.eval.rango_oos == n as f64 + 1.0)
            .count() as f64;
        Ok(ResultadoCscv {
            k_esperado: usize::try_from(binomial(s as u64, (s / 2) as u64)).unwrap_or(usize::MAX),
            k_valido: k,
            pbo_inclusivo: contar(true) / kf,
            pbo_estricto: contar(false) / kf,
            frecuencia_mediana: mediana / kf,
            empates_is: splits.iter().filter(|sp| sp.eval.empate_is).count(),
            splits,
        })
    }

    /// Escala anual declarada de un caso del artículo.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct EscalaAnual {
        pub sharpe_anual: f64,
        pub varianza_anual_sharpes: f64,
        pub dias_por_anio: f64,
    }

    /// (Sharpe diario, σ× diaria) = (SR/√d, √(V/d)) (diseño v2:168).
    pub fn a_escala_diaria(e: &EscalaAnual) -> (f64, f64) {
        let d = e.dias_por_anio;
        (
            e.sharpe_anual / d.sqrt(),
            (e.varianza_anual_sharpes / d).sqrt(),
        )
    }

    /// SR₀(1) = 0; SR₀(n) = σ×[(1−γ)Φ⁻¹(1−1/n) + γΦ⁻¹(1−1/(e·n))] (diseño v2:84-87).
    pub fn sr0_esperado_max(n: usize, sigma_x: f64) -> Result<f64, CausaNd> {
        if !sigma_x.is_finite() || sigma_x < 0.0 {
            return Err(CausaNd::DatosNoFinitos);
        }
        match n {
            0 => Err(CausaNd::GeometriaInvalida),
            1 => Ok(0.0),
            _ => {
                let nf = n as f64;
                let z1 = inverse_normal_cdf(1.0 - 1.0 / nf);
                let z2 = inverse_normal_cdf(1.0 - 1.0 / (std::f64::consts::E * nf));
                let sr0 = sigma_x * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2);
                if sr0.is_finite() {
                    Ok(sr0)
                } else {
                    Err(CausaNd::DatosNoFinitos)
                }
            }
        }
    }

    /// q = 1 − γ₃·SR + (γ₄−1)/4·SR² (diseño v2:90).
    pub fn q_desde_momentos(sr: f64, gamma3: f64, gamma4: f64) -> f64 {
        1.0 - gamma3 * sr + (gamma4 - 1.0) / 4.0 * sr * sr
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Dsr {
        pub n: usize,
        pub sr0: f64,
        pub z: f64,
        pub q: f64,
        pub prob: f64,
    }

    /// DSR(n) = Φ((SR − SR₀(n))·√(T−1)/√q) (diseño v2:91).
    pub fn dsr_publicado(
        sr: f64,
        sigma_x: f64,
        n: usize,
        t: usize,
        gamma3: f64,
        gamma4: f64,
    ) -> Result<Dsr, CausaNd> {
        if t < 2 {
            return Err(CausaNd::MuestraInsuficiente);
        }
        if !(sr.is_finite() && gamma3.is_finite() && gamma4.is_finite()) {
            return Err(CausaNd::DatosNoFinitos);
        }
        let sr0 = sr0_esperado_max(n, sigma_x)?;
        let q = q_desde_momentos(sr, gamma3, gamma4);
        // Sin piso de curtosis ni de q (diseño v2:23, v2:97).
        if !(q.is_finite() && q > Q_TOLERANCIA) {
            return Err(CausaNd::QDegenerado);
        }
        let z = (sr - sr0) * ((t - 1) as f64).sqrt() / q.sqrt();
        Ok(Dsr {
            n,
            sr0,
            z,
            q,
            prob: normal_cdf(z),
        })
    }

    /// Momentos centrales con divisor T, curtosis de Pearson (diseño v2:77).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct MomentosPearson {
        pub t: usize,
        pub media: f64,
        /// Desviación muestral con divisor T−1.
        pub s: f64,
        pub sr: f64,
        pub m2: f64,
        pub gamma3: f64,
        pub gamma4: f64,
        /// q por la identidad (1/T)Σ[z − SR/2·(z²−1)]² (diseño v2:97).
        pub q_identidad: f64,
    }

    pub fn momentos_pearson(x: &[f64]) -> Result<MomentosPearson, CausaNd> {
        if x.len() < 2 {
            return Err(CausaNd::MuestraInsuficiente);
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(CausaNd::DatosNoFinitos);
        }
        let t = x.len();
        let tf = t as f64;
        let media = x.iter().sum::<f64>() / tf;
        let suma2: f64 = x.iter().map(|v| (v - media).powi(2)).sum();
        let m2 = suma2 / tf;
        let s = (suma2 / (tf - 1.0)).sqrt();
        if !s.is_finite() || s == 0.0 || s <= TOL_VARIANZA_RELATIVA * media.abs() {
            return Err(CausaNd::VarianzaDegenerada);
        }
        let m3 = x.iter().map(|v| (v - media).powi(3)).sum::<f64>() / tf;
        let m4 = x.iter().map(|v| (v - media).powi(4)).sum::<f64>() / tf;
        let gamma3 = m3 / m2.powf(1.5);
        let gamma4 = m4 / (m2 * m2);
        let sr = media / s;
        let raiz_m2 = m2.sqrt();
        let q_identidad = x
            .iter()
            .map(|v| {
                let z = (v - media) / raiz_m2;
                let u = z - 0.5 * sr * (z * z - 1.0);
                u * u
            })
            .sum::<f64>()
            / tf;
        Ok(MomentosPearson {
            t,
            media,
            s,
            sr,
            m2,
            gamma3,
            gamma4,
            q_identidad,
        })
    }

    /// q de una serie, N/D por degeneración bajo `Q_TOLERANCIA`.
    pub fn q_de_serie(x: &[f64]) -> Result<f64, CausaNd> {
        let m = momentos_pearson(x)?;
        if m.q_identidad.is_finite() && m.q_identidad > Q_TOLERANCIA {
            Ok(m.q_identidad)
        } else {
            Err(CausaNd::QDegenerado)
        }
    }

    /// Correlación media de Pearson entre pares de columnas (diseño v2:80).
    pub fn rho_medio(m: &MatrizRetornos) -> Result<f64, CausaNd> {
        let series = m.por_politica()?;
        let k = series.len();
        if k < 2 {
            return Err(CausaNd::UnSoloCandidato);
        }
        let t = series[0].len();
        if t < 2 {
            return Err(CausaNd::MuestraInsuficiente);
        }
        let centradas: Vec<(Vec<f64>, f64)> = series
            .iter()
            .map(|x| {
                let media = x.iter().sum::<f64>() / t as f64;
                let c: Vec<f64> = x.iter().map(|v| v - media).collect();
                let norma = c.iter().map(|v| v * v).sum::<f64>().sqrt();
                (c, norma)
            })
            .collect();
        if centradas
            .iter()
            .any(|(_, norma)| !(norma.is_finite() && *norma > 0.0))
        {
            return Err(CausaNd::VarianzaDegenerada);
        }
        let mut suma = 0.0;
        for i in 0..k {
            for j in (i + 1)..k {
                let (a, na) = &centradas[i];
                let (b, nb) = &centradas[j];
                let cov: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
                suma += cov / (na * nb);
            }
        }
        Ok(2.0 * suma / (k * (k - 1)) as f64)
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct NEfectivo {
        pub rho: f64,
        pub n_hat: f64,
        pub n_eff: usize,
    }

    /// N̂ = ρ̄ + (1−ρ̄)M, n_eff = ⌈N̂⌉ (diseño v2:81-82).
    pub fn numero_efectivo(rho: f64, m: usize) -> Result<NEfectivo, CausaNd> {
        if m == 0 {
            return Err(CausaNd::GeometriaInvalida);
        }
        if !rho.is_finite() || rho > 1.0 || rho < -1.0 {
            return Err(CausaNd::DependenciaNoAcreditada);
        }
        if rho < 0.0 {
            return Err(CausaNd::DependenciaNegativa);
        }
        let mf = m as f64;
        let n_hat = rho + (1.0 - rho) * mf;
        let techo = (n_hat - TOL_TECHO_NEFF).ceil().clamp(1.0, mf);
        Ok(NEfectivo {
            rho,
            n_hat,
            n_eff: techo as usize,
        })
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct EntradaDsr {
        pub sr: f64,
        pub sigma_x: f64,
        pub m: usize,
        pub rho: f64,
        pub t: usize,
        pub gamma3: f64,
        pub gamma4: f64,
    }

    /// Escenario de Pearson γ₄ = 3 cuando la curtosis empírica es menor.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct SensibilidadPearson3 {
        pub nominal: Dsr,
        pub efectivo: Option<Dsr>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct ResultadoDsr {
        pub nominal: Result<Dsr, CausaNd>,
        pub n_efectivo: Result<NEfectivo, CausaNd>,
        pub efectivo: Option<Dsr>,
        /// d = min(DSR(M), DSR(n_eff)) si ambos son válidos.
        pub d: Option<f64>,
        /// M ≥ T: alta dimensión, requiere justificación en calibración.
        pub alta_dimension: bool,
        pub sensibilidad: Option<SensibilidadPearson3>,
    }

    pub fn evaluar_dsr(e: &EntradaDsr) -> ResultadoDsr {
        let calcular =
            |n: usize, gamma4: f64| dsr_publicado(e.sr, e.sigma_x, n, e.t, e.gamma3, gamma4);
        let nominal = calcular(e.m, e.gamma4);
        let n_efectivo = numero_efectivo(e.rho, e.m);
        // Sin dependencia acreditada no se aplica descuento (diseño v2:95).
        let efectivo = match (&nominal, &n_efectivo) {
            (Ok(_), Ok(ne)) => calcular(ne.n_eff, e.gamma4).ok(),
            _ => None,
        };
        let d = match (&nominal, &efectivo) {
            (Ok(a), Some(b)) => Some(a.prob.min(b.prob)),
            _ => None,
        };
        // Escenario de Pearson γ₄ = 3 cuando la curtosis empírica es menor (v2:97).
        let sensibilidad = if e.gamma4 < 3.0 {
            calcular(e.m, 3.0)
                .ok()
                .map(|nominal3| SensibilidadPearson3 {
                    nominal: nominal3,
                    efectivo: n_efectivo
                        .as_ref()
                        .ok()
                        .and_then(|ne| calcular(ne.n_eff, 3.0).ok()),
                })
        } else {
            None
        };
        ResultadoDsr {
            nominal,
            n_efectivo,
            efectivo,
            d,
            alta_dimension: e.m >= e.t,
            sensibilidad,
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum EstadoConjunto {
        Supera,
        NoSupera,
        Nd(CausaNd),
    }

    /// Conjunción d > d₀ con ambos DSR válidos y regla de sensibilidad (diseño v2:97).
    pub fn decidir_dsr(r: &ResultadoDsr, d0: f64) -> EstadoConjunto {
        if let Err(c) = r.nominal {
            return EstadoConjunto::Nd(c);
        }
        if let Err(c) = r.n_efectivo {
            return EstadoConjunto::Nd(c);
        }
        let d = match r.d {
            Some(d) => d,
            None => return EstadoConjunto::Nd(CausaNd::DependenciaNoAcreditada),
        };
        // Un NaN no supera nada.
        if d.partial_cmp(&d0) != Some(std::cmp::Ordering::Greater) {
            return EstadoConjunto::NoSupera;
        }
        if let Some(sens) = &r.sensibilidad {
            let d3 = match sens.efectivo {
                Some(ef) => sens.nominal.prob.min(ef.prob),
                None => return EstadoConjunto::Nd(CausaNd::SensibilidadCurtosis),
            };
            if d3.partial_cmp(&d0) != Some(std::cmp::Ordering::Greater) {
                return EstadoConjunto::Nd(CausaNd::SensibilidadCurtosis);
            }
        }
        EstadoConjunto::Supera
    }

    /// Banco sintético inyectado: identidad, calendario UTC y matrices.
    #[derive(Debug, Clone, PartialEq)]
    pub struct BancoSintetico {
        pub id: u64,
        pub ids_politicas: Vec<u32>,
        /// Días UTC consecutivos de la ventana D.
        pub dias: Vec<u32>,
        /// Primer día de la partición F sellada.
        pub f_inicio: u32,
        pub cscv: MatrizRetornos,
        pub dsr: MatrizRetornos,
        pub ids_dsr: Vec<u32>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Cobertura {
        pub dias: usize,
        pub bloques: usize,
        pub n: usize,
        pub m: usize,
        pub completa: bool,
    }

    /// Identidad, calendario, F, finitud, varianza y cardinalidades del banco.
    pub fn validar_banco(
        b: &BancoSintetico,
        banco_esperado: u64,
        s: usize,
    ) -> Result<Cobertura, CausaNd> {
        if b.id != banco_esperado {
            return Err(CausaNd::BancoAjeno);
        }
        if b.dias.is_empty() || b.dias.windows(2).any(|w| w[0].checked_add(1) != Some(w[1])) {
            return Err(CausaNd::HuecoCalendario);
        }
        if b.dias.iter().any(|&d| d >= b.f_inicio) {
            return Err(CausaNd::CruzaVentanaF);
        }
        let t = b.dias.len();
        let mut cardinalidades = [0usize; 2];
        for (k, (matriz, ids)) in [(&b.cscv, &b.ids_politicas), (&b.dsr, &b.ids_dsr)]
            .into_iter()
            .enumerate()
        {
            let series = matriz.por_politica()?;
            if series.len() != ids.len() || series.iter().any(|x| x.len() != t) {
                return Err(CausaNd::GeometriaInvalida);
            }
            if series.len() < 2 {
                return Err(CausaNd::UnSoloCandidato);
            }
            if series.iter().any(|x| sharpe_muestral(x).is_none()) {
                return Err(CausaNd::VarianzaDegenerada);
            }
            cardinalidades[k] = series.len();
        }
        if s == 0 || !t.is_multiple_of(s) {
            return Err(CausaNd::GeometriaInvalida);
        }
        Ok(Cobertura {
            dias: t,
            bloques: s,
            n: cardinalidades[0],
            m: cardinalidades[1],
            completa: true,
        })
    }

    /// σ× muestral (divisor M−1) de los Sharpes de las M columnas DSR.
    fn dispersion_transversal(m: &MatrizRetornos) -> Result<f64, CausaNd> {
        let series = m.por_politica()?;
        if series.len() < 2 {
            return Err(CausaNd::UnSoloCandidato);
        }
        let mut sharpes = Vec::with_capacity(series.len());
        for x in &series {
            sharpes.push(momentos_pearson(x)?.sr);
        }
        let k = sharpes.len() as f64;
        let media = sharpes.iter().sum::<f64>() / k;
        let var = sharpes.iter().map(|v| (v - media).powi(2)).sum::<f64>() / (k - 1.0);
        let sx = var.sqrt();
        if sx.is_finite() {
            Ok(sx)
        } else {
            Err(CausaNd::DatosNoFinitos)
        }
    }

    /// Entradas del contrato de selección (pedido_E1 §3.3).
    #[derive(Debug, Clone, PartialEq)]
    pub struct EntradaSeleccion {
        pub banco: BancoSintetico,
        pub banco_esperado: u64,
        pub s_bloques: usize,
        pub nominado: u32,
    }

    /// Salidas del contrato de selección (pedido_E1 §3.3).
    #[derive(Debug, Clone, PartialEq)]
    pub struct ReciboSeleccion {
        pub cobertura: Result<Cobertura, CausaNd>,
        pub cscv: Result<ResultadoCscv, CausaNd>,
        pub momentos: Result<MomentosPearson, CausaNd>,
        pub sigma_x: Result<f64, CausaNd>,
        pub dsr: Option<ResultadoDsr>,
        pub decision: DecisionSombra,
    }

    /// Recibo puro del contrato de selección. Sin par confirmado: N/D.
    pub fn calcular_recibo(e: &EntradaSeleccion, par: Option<&ParConfirmado>) -> ReciboSeleccion {
        let b = &e.banco;
        let cobertura = validar_banco(b, e.banco_esperado, e.s_bloques);
        if let Err(c) = cobertura {
            return ReciboSeleccion {
                cobertura,
                cscv: Err(c),
                momentos: Err(c),
                sigma_x: Err(c),
                dsr: None,
                decision: calibration::decidir_sombra(par, None, None),
            };
        }
        let cscv = cscv_pbo(&b.cscv, &b.ids_politicas, e.s_bloques);
        let momentos = match b.ids_dsr.iter().position(|&id| id == e.nominado) {
            None => Err(CausaNd::CandidatoAjeno),
            Some(j) => b
                .dsr
                .por_politica()
                .and_then(|series| momentos_pearson(&series[j])),
        };
        let sigma_x = dispersion_transversal(&b.dsr);
        let dsr = match (&momentos, &sigma_x) {
            (Ok(mo), Ok(sx)) => Some(evaluar_dsr(&EntradaDsr {
                sr: mo.sr,
                sigma_x: *sx,
                m: b.ids_dsr.len(),
                // Una ρ̄ no calculable queda como dependencia no acreditada.
                rho: rho_medio(&b.dsr).unwrap_or(f64::NAN),
                t: mo.t,
                gamma3: mo.gamma3,
                gamma4: mo.gamma4,
            })),
            _ => None,
        };
        let pbo = cscv.as_ref().ok().map(|c| c.pbo_inclusivo);
        let decision = calibration::decidir_sombra(par, pbo, dsr.as_ref());
        ReciboSeleccion {
            cobertura,
            cscv,
            momentos,
            sigma_x,
            dsr,
            decision,
        }
    }

    // ---- Adaptador sintético en sombra (contrato 6, paridad del núcleo) ----

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum Publicacion {
        Ninguna,
        Publicar(u32),
        Recargar,
    }

    /// Decisión vigente que el adaptador debe devolver intacta.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct DecisionVigente {
        pub nominado: Option<u32>,
        pub promueve: bool,
        pub vetos: Vec<&'static str>,
        pub causas: Vec<&'static str>,
        pub fallback: Option<u32>,
        pub publicacion: Publicacion,
    }

    /// Fuente inyectada de la entrada del contrato (banco sintético).
    pub trait FuenteSintetica {
        fn entrada(&self) -> EntradaSeleccion;
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FalloObservador {
        Saturado,
        Fallido,
    }

    /// Observador inyectado que recibe el recibo de sombra.
    pub trait Observador {
        fn recibir(&mut self, recibo: &ReciboSeleccion) -> Result<(), FalloObservador>;
    }

    /// Lector inyectado de la partición F. E1 nunca lo invoca: F está sellada.
    pub trait LectorVentanaF {
        fn leer(&self, dia: u32) -> Option<f64>;
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct SalidaAdaptador {
        pub decision: DecisionVigente,
        pub recibo: Option<ReciboSeleccion>,
        pub fallo_observador: Option<FalloObservador>,
    }

    /// Adjunta el recibo de sombra sin tocar la decisión vigente.
    pub fn adaptador_sombra(
        decision: DecisionVigente,
        fuente: &dyn FuenteSintetica,
        observador: Option<&mut dyn Observador>,
        par: Option<&ParConfirmado>,
        lector_f: &dyn LectorVentanaF,
    ) -> SalidaAdaptador {
        // F está sellada: el lector se recibe para atestiguar que no se usa.
        let _ = lector_f;
        let Some(observador) = observador else {
            // Observador desactivado: no se calcula nada y la decisión sale intacta.
            return SalidaAdaptador {
                decision,
                recibo: None,
                fallo_observador: None,
            };
        };
        let recibo = calcular_recibo(&fuente.entrada(), par);
        // Un fallo, espera o saturación del observador se registra fuera de la decisión.
        let fallo_observador = observador.recibir(&recibo).err();
        SalidaAdaptador {
            decision,
            recibo: Some(recibo),
            fallo_observador,
        }
    }

    /// Primer campo divergente entre la decisión sin y con observador.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Divergencia {
        pub campo: &'static str,
    }

    /// Paridad exacta; la primera divergencia aborta E2 (diseño v2:121).
    pub fn verificar_paridad(
        sin: &DecisionVigente,
        con: &DecisionVigente,
    ) -> Result<(), Divergencia> {
        let campo = if sin.nominado != con.nominado {
            "nominado"
        } else if sin.promueve != con.promueve {
            "promueve"
        } else if sin.vetos != con.vetos {
            "vetos"
        } else if sin.causas != con.causas {
            "causas"
        } else if sin.fallback != con.fallback {
            "fallback"
        } else if sin.publicacion != con.publicacion {
            "publicacion"
        } else {
            return Ok(());
        };
        Err(Divergencia { campo })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psr_edge_real_supera_umbral() {
        let returns: Vec<f64> = (0..500)
            .map(|i| 0.002 + ((i % 17) as f64 - 8.0) * 0.0001)
            .collect();
        let m = compute_moments(&returns).unwrap();
        let sr = sharpe(&m);
        let p = psr(&m, sr, 0.0);
        assert!(p > 0.95, "edge real debe PSR>0.95, got {:.4}", p);
    }

    #[test]
    fn psr_ruido_puro_no_supera() {
        let returns: Vec<f64> = (0..500)
            .map(|i| ((i * 7919) % 1000) as f64 / 500_000.0 - 0.001)
            .collect();
        let m = compute_moments(&returns).unwrap();
        let sr = sharpe(&m);
        let p = psr(&m, sr, 0.0);
        assert!(p < 0.8, "ruido puro no debe PSR>0.8, got {:.4}", p);
    }

    #[test]
    fn dsr_mas_pruebas_menor_dsr() {
        let returns: Vec<f64> = (0..300)
            .map(|i| 0.001 + ((i % 23) as f64 - 11.0) * 0.00005)
            .collect();
        let m = compute_moments(&returns).unwrap();
        let dsr_low = dsr(&m, 10);
        let dsr_high = dsr(&m, 5000);
        assert!(dsr_high <= dsr_low, "{:.4} vs {:.4}", dsr_high, dsr_low);
    }

    #[test]
    fn edge_survives_rechaza_muestra_corta() {
        let v = edge_survives_multiplicity(&[0.01; 10], 100);
        assert!(!v.passes);
    }

    #[test]
    fn inverse_normal_cdf_valores_conocidos() {
        let casos = [
            (0.5, 0.0),
            (0.95, 1.644_853_626_951_472),
            (0.975, 1.959_963_984_540_054),
            (0.99, 2.326_347_874_040_841),
            (0.999, 3.090_232_306_167_813),
            (0.025, -1.959_963_984_540_054),
            (0.001, -3.090_232_306_167_813),
        ];
        for (p, esperado) in casos {
            let z = inverse_normal_cdf(p);
            assert!(
                (z - esperado).abs() < 1e-6,
                "Φ⁻¹({p}) = {z}, esperado {esperado}"
            );
        }
    }

    /// D-741 — el umbral de deflación con N = 2 000 DEBE ser mayor que el que
    /// producía la fórmula inventada. Falla con el código viejo: allí el
    /// benchmark era 2,8114·σ_SR (y además dividido por √n en vez de √(n−1)).
    #[test]
    fn d741_umbral_sube_respecto_de_la_formula_vieja() {
        let n_trials = 2_000usize;
        let ln_n = (n_trials as f64).ln();
        let viejo = ln_n.sqrt() * (4.0 * ln_n - EULER_MASCHERONI)
            / (4.0 * ln_n - 2.0 * EULER_MASCHERONI);
        let nuevo = expected_max_sharpe(n_trials, 1.0);
        assert!(
            (viejo - 2.811_4).abs() < 1e-3,
            "la fórmula vieja valía 2,8114·σ_SR, medido {viejo:.4}"
        );
        assert!(
            (nuevo - 3.447_3).abs() < 1e-3,
            "E[max SR] correcto ≈ 3,4473·σ_SR, medido {nuevo:.4}"
        );
        assert!(
            nuevo > viejo * 1.2,
            "el umbral correcto supera al viejo en >20%: {nuevo:.4} vs {viejo:.4}"
        );
    }

    /// D-741 — consecuencia operativa: una serie que el DSR viejo aprobaba
    /// con 2 000 pruebas ya no pasa, porque el listón subió un 23 %.
    #[test]
    fn d741_el_dsr_es_mas_exigente_que_el_viejo() {
        let returns: Vec<f64> = (0..400)
            .map(|i| 0.0009 + ((i % 31) as f64 - 15.0) * 0.0004)
            .collect();
        let m = compute_moments(&returns).unwrap();
        let n_obs = m.n as f64;
        let ln_n = 2000f64.ln();
        let sr_star_viejo = ln_n.sqrt() * (4.0 * ln_n - EULER_MASCHERONI)
            / (4.0 * ln_n - 2.0 * EULER_MASCHERONI);
        let dsr_viejo = psr(&m, sharpe(&m), sr_star_viejo / n_obs.sqrt());
        let dsr_nuevo = dsr(&m, 2_000);
        assert!(
            dsr_nuevo < dsr_viejo,
            "el DSR corregido debe ser MÁS exigente: nuevo {dsr_nuevo:.4} vs viejo {dsr_viejo:.4}"
        );
    }

    #[test]
    fn expected_max_sharpe_crece_con_las_pruebas() {
        let a = expected_max_sharpe(10, 1.0);
        let b = expected_max_sharpe(2_000, 1.0);
        let c = expected_max_sharpe(200_000, 1.0);
        assert!(a < b && b < c, "{a:.4} < {b:.4} < {c:.4}");
    }

    #[test]
    fn normal_cdf_correcta() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-6);
        assert!((normal_cdf(1.96) - 0.975).abs() < 1e-4);
        assert!((normal_cdf(-1.96) - 0.025).abs() < 1e-4);
    }

    #[test]
    fn omega15_h1_4_dsr_sharpe_std_error_leptocurtico() {
        // Serie con alta curtosis (outliers / colas pesadas cripto)
        let mut returns: Vec<f64> = vec![0.001; 100];
        returns[10] = 0.05;
        returns[20] = -0.05;
        returns[30] = 0.08;
        returns[40] = -0.07;

        let m = compute_moments(&returns).unwrap();
        assert!(m.kurtosis > 3.0, "Kurtosis debe ser leptocúrtica (>3), dio {}", m.kurtosis);

        let sr = sharpe(&m);
        let se_no_normal = sharpe_std_error(&m, sr);
        let se_iid_gauss = 1.0 / (m.n as f64 - 1.0).sqrt();

        // El error estándar no-normal debe ser estrictamente mayor que el gaussiano ingenuo
        assert!(
            se_no_normal > se_iid_gauss,
            "se_no_normal ({:.6}) debe ser mayor que se_iid_gauss ({:.6})",
            se_no_normal,
            se_iid_gauss
        );

        // En consecuencia, el benchmark E[max SR] es más exigente
        let bm_no_normal = expected_max_sharpe(100, se_no_normal);
        let bm_gauss = expected_max_sharpe(100, se_iid_gauss);
        assert!(bm_no_normal > bm_gauss, "El benchmark E[max SR] debe ser más estricto con colas pesadas");
    }

/// R5-B3 — el discriminante de Mertens puede volverse negativo (γ₃² > γ₄−1):
/// con γ₃=2, SR=2 y γ₄=3 la varianza asintótica "vale" −1. La resolución
/// desconfía del término de skew y conserva el de curtosis: denom ≥ 1 —
/// JAMÁS sub-gaussiano, a diferencia del fallback 1/√(n−1) viejo.
#[test]
fn r5_b3_discriminante_degenerado_jamas_sub_gaussiano() {
    let m = ReturnMoments { n: 100, mean: 0.0, sd: 1.0, skewness: 2.0, kurtosis: 3.0 };
    let sr = 2.0_f64;
    let se = sharpe_std_error(&m, sr);
    // Con γ₃=0 y γ₄=3: denom = 1 + (2/4)·4 = 3 ⇒ se = √(3/99).
    let esperado = (3.0_f64 / 99.0).sqrt();
    assert!(
        (se - esperado).abs() < 1e-12,
        "región degenerada usa γ₃=0 con curtosis intacta: {se} vs {esperado}"
    );
    let gaussiano = 1.0_f64 / 99.0_f64.sqrt();
    assert!(
        se > gaussiano,
        "jamás sub-gaussiano donde la muestra es débil: {se} vs {gaussiano}"
    );
    // Región legítima intacta: γ₃=0.5, SR=1, γ₄=5 → denom = 1 − 0.5 + 1 = 1.5.
    let m_legit = ReturnMoments { n: 100, mean: 0.0, sd: 1.0, skewness: 0.5, kurtosis: 5.0 };
    let se_legit = sharpe_std_error(&m_legit, 1.0);
    assert!((se_legit - (1.5_f64 / 99.0).sqrt()).abs() < 1e-12);
}
}
