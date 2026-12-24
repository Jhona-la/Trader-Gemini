//! ESTUDIO 2 · CARRIL E1 · CALIBRACIÓN PURA DEL PAR DE CORTES (SOMBRA).
//!
//! Diseño: `.agent_tx/diagnostics/auditoria_perdidas/codex_app_compuerta_pbo_dsr_v2.md`
//! §2 «Derivación de los cortes antes de D y F» (líneas 99-108) y mínimos de la
//! partición D (línea 48). Sólo bancos sintéticos inyectados: sin archivos, sin
//! reloj, sin azar implícito (el generador recibe su semilla), sin globales.
//!
//! El par 0,10/0,95 es una REFERENCIA DIAGNÓSTICA de sombra (diseño v2:108): no
//! acredita el 5 % de falsa promoción ni el 80 % de potencia. Sin un par
//! confirmado por un banco independiente, la decisión es N/D y nada se promueve.
//! Aun con par confirmado, E1 no promueve: `DecisionSombra::promueve` es `false`.

use super::estudio2::{decidir_dsr, CausaNd, EstadoConjunto, ResultadoDsr};

/// Iteraciones de bisección de las cotas (resolución por debajo de 1e-15).
const ITERACIONES_BISECCION: usize = 200;

/// Par de cortes: promueve si PBO < `pbo_max` y d > `dsr_min`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParCortes {
    pub pbo_max: f64,
    pub dsr_min: f64,
}

/// Par v1 de referencia en sombra (diseño v2:108). Sólo diagnóstico.
pub const PAR_REFERENCIA_SOMBRA: ParCortes = ParCortes {
    pbo_max: 0.10,
    dsr_min: 0.95,
};

/// Bloques de la partición D (diseño v2:48, 65).
pub const S_BLOQUES_DISENO: usize = 16;
/// m mínimo por bloque (diseño v2:48).
pub const M_MINIMO_DISENO: usize = 5;
/// N mínimo de políticas comparables (diseño v2:48).
pub const N_MINIMO_DISENO: usize = 12;

/// Generador determinista splitmix64: la semilla es una entrada explícita.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneradorDeterminista {
    estado: u64,
}

impl GeneradorDeterminista {
    pub fn new(semilla: u64) -> Self {
        Self { estado: semilla }
    }

    pub fn siguiente_u64(&mut self) -> u64 {
        self.estado = self.estado.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.estado;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniforme en [0, 1) con 53 bits.
    pub fn siguiente_unitario(&mut self) -> f64 {
        (self.siguiente_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Cota superior unilateral Clopper-Pearson U = Beta⁻¹(1−ε; x+1, B−x), U = 1 si x = B.
pub fn cota_superior_cp(x: usize, b: usize, eps: f64) -> Result<f64, CausaNd> {
    validar_cota(x, b, eps)?;
    if x == b {
        return Ok(1.0);
    }
    // P(X ≤ x; p) decrece en p: U es la p con P(X ≤ x; U) = ε.
    Ok(biseccion(|p| suma_binomial(0, x, b, p) > eps))
}

/// Cota inferior unilateral Clopper-Pearson L = Beta⁻¹(ε; x, B−x+1), L = 0 si x = 0.
pub fn cota_inferior_cp(x: usize, b: usize, eps: f64) -> Result<f64, CausaNd> {
    validar_cota(x, b, eps)?;
    if x == 0 {
        return Ok(0.0);
    }
    // P(X ≥ x; p) crece en p: L es la p con P(X ≥ x; L) = ε.
    Ok(biseccion(|p| suma_binomial(x, b, b, p) < eps))
}

fn validar_cota(x: usize, b: usize, eps: f64) -> Result<(), CausaNd> {
    if b == 0 {
        return Err(CausaNd::MuestraInsuficiente);
    }
    if x > b || !(eps > 0.0 && eps < 1.0) {
        return Err(CausaNd::GeometriaInvalida);
    }
    Ok(())
}

/// Σ_{i=desde}^{hasta} C(B,i) pⁱ (1−p)^{B−i}, con p en (0, 1).
fn suma_binomial(desde: usize, hasta: usize, b: usize, p: f64) -> f64 {
    let lp = p.ln();
    let lq = (-p).ln_1p();
    let mut ln_c = (1..=desde)
        .map(|i| ((b - desde + i) as f64).ln() - (i as f64).ln())
        .sum::<f64>();
    let mut suma = 0.0;
    for i in desde..=hasta {
        if i > desde {
            ln_c += ((b - i + 1) as f64).ln() - (i as f64).ln();
        }
        suma += (ln_c + i as f64 * lp + (b - i) as f64 * lq).exp();
    }
    suma.min(1.0)
}

/// Bisección determinista en (0, 1): `subir(p)` indica que la raíz está por encima.
fn biseccion(subir: impl Fn(f64) -> bool) -> f64 {
    let (mut bajo, mut alto) = (0.0_f64, 1.0_f64);
    for _ in 0..ITERACIONES_BISECCION {
        let medio = 0.5 * (bajo + alto);
        if medio <= bajo || medio >= alto {
            break;
        }
        if subir(medio) {
            bajo = medio;
        } else {
            alto = medio;
        }
    }
    0.5 * (bajo + alto)
}

/// Menor B tal que cero eventos en B familias acotan la tasa por `limite`.
pub fn familias_minimas(limite: f64, eps: f64, b_max: usize) -> Option<usize> {
    (1..=b_max).find(|&b| matches!(cota_superior_cp(0, b, eps), Ok(u) if u <= limite))
}

/// Reparto de Bonferroni de ε_total entre `afirmaciones` (diseño v2:106).
pub fn repartir_epsilon(total: f64, afirmaciones: usize) -> f64 {
    total / afirmaciones.max(1) as f64
}

/// Geometría D que cumple los mínimos de diseño T = 16m, m ≥ 5, N ≥ 12.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometriaDiseno {
    pub t: usize,
    pub s: usize,
    pub m: usize,
    pub n: usize,
}

/// Decisión de suficiencia de la geometría (diseño v2:48).
pub fn geometria_minima(t: usize, n: usize) -> Result<GeometriaDiseno, CausaNd> {
    if t == 0 || !t.is_multiple_of(S_BLOQUES_DISENO) {
        return Err(CausaNd::GeometriaInvalida);
    }
    let m = t / S_BLOQUES_DISENO;
    if m < M_MINIMO_DISENO || n < N_MINIMO_DISENO {
        return Err(CausaNd::MuestraInsuficiente);
    }
    Ok(GeometriaDiseno {
        t,
        s: S_BLOQUES_DISENO,
        m,
        n,
    })
}

/// Resultado de una réplica: una familia completa es UNA observación.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplicaFamilia {
    pub familia: u64,
    pub pbo: f64,
    pub d: f64,
    /// En escenarios con ventaja: el nominado es la política portadora.
    pub porta_ventaja: bool,
}

/// Banco de calibración inyectado: nulo y efecto pequeño.
#[derive(Debug, Clone, PartialEq)]
pub struct BancoCalibracion {
    pub id: u64,
    pub nulo: Vec<ReplicaFamilia>,
    pub efecto_pequeno: Vec<ReplicaFamilia>,
}

/// Regla del par: PBO < p y d > d₀.
pub fn promueve_con(par: &ParCortes, r: &ReplicaFamilia) -> bool {
    r.pbo < par.pbo_max && r.d > par.dsr_min
}

/// Rejilla reproducible: cortes k/K de PBO y puntos medios de DSR (diseño v2:105).
pub fn rejilla_reproducible(banco: &BancoCalibracion, k_splits: usize) -> Vec<ParCortes> {
    if k_splits == 0 {
        return Vec::new();
    }
    let mut ds: Vec<f64> = banco
        .nulo
        .iter()
        .chain(banco.efecto_pequeno.iter())
        .map(|r| r.d)
        .filter(|d| d.is_finite())
        .collect();
    ds.sort_by(f64::total_cmp);
    ds.dedup();
    let mut cortes_dsr = vec![0.0];
    cortes_dsr.extend(ds.windows(2).map(|w| 0.5 * (w[0] + w[1])));
    cortes_dsr.push(1.0);
    let mut rejilla = Vec::with_capacity(k_splits * cortes_dsr.len());
    for k in 1..=k_splits {
        let pbo_max = k as f64 / k_splits as f64;
        for &dsr_min in &cortes_dsr {
            rejilla.push(ParCortes { pbo_max, dsr_min });
        }
    }
    rejilla
}

/// Una familia es UNA réplica: identidades únicas y valores finitos.
fn validar_banco_calibracion(b: &BancoCalibracion) -> Result<(), CausaNd> {
    if b.nulo.is_empty() || b.efecto_pequeno.is_empty() {
        return Err(CausaNd::MuestraInsuficiente);
    }
    let todas = || b.nulo.iter().chain(b.efecto_pequeno.iter());
    if todas().any(|r| !(r.pbo.is_finite() && r.d.is_finite())) {
        return Err(CausaNd::DatosNoFinitos);
    }
    let mut familias: Vec<u64> = todas().map(|r| r.familia).collect();
    familias.sort_unstable();
    let total = familias.len();
    familias.dedup();
    if familias.len() != total {
        return Err(CausaNd::FamiliaRepetida);
    }
    Ok(())
}

/// (falsas promociones bajo nulo, aciertos con la portadora) del par.
fn contar(par: &ParCortes, b: &BancoCalibracion) -> (usize, usize) {
    let falsas = b.nulo.iter().filter(|r| promueve_con(par, r)).count();
    let aciertos = b
        .efecto_pequeno
        .iter()
        .filter(|r| r.porta_ventaja && promueve_con(par, r))
        .count();
    (falsas, aciertos)
}

/// Par elegido en el banco de ajuste.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParAjustado {
    pub par: ParCortes,
    pub banco_ajuste: u64,
    pub falsa_promocion: f64,
    pub potencia: f64,
}

/// Ajuste: fp ≤ límite y potencia ≥ π_min; máxima potencia, menor fp, PBO más
/// estricto y DSR más estricto, en ese orden (diseño v2:105).
pub fn ajustar_par(
    banco: &BancoCalibracion,
    rejilla: &[ParCortes],
    limite_fp: f64,
    pi_min: f64,
) -> Result<ParAjustado, CausaNd> {
    validar_banco_calibracion(banco)?;
    let b_nulo = banco.nulo.len() as f64;
    let b_efecto = banco.efecto_pequeno.len() as f64;
    let mut mejor: Option<ParAjustado> = None;
    for par in rejilla {
        let (falsas, aciertos) = contar(par, banco);
        let falsa_promocion = falsas as f64 / b_nulo;
        let potencia = aciertos as f64 / b_efecto;
        if !(falsa_promocion <= limite_fp && potencia >= pi_min) {
            continue;
        }
        let candidato = ParAjustado {
            par: *par,
            banco_ajuste: banco.id,
            falsa_promocion,
            potencia,
        };
        let gana = match &mejor {
            None => true,
            Some(m) => potencia
                .total_cmp(&m.potencia)
                .then(m.falsa_promocion.total_cmp(&falsa_promocion))
                .then(m.par.pbo_max.total_cmp(&par.pbo_max))
                .then(par.dsr_min.total_cmp(&m.par.dsr_min))
                .is_gt(),
        };
        if gana {
            mejor = Some(candidato);
        }
    }
    mejor.ok_or(CausaNd::SinSolucionDeAjuste)
}

/// Par confirmado por un banco independiente. Sólo `confirmar_par` lo construye.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParConfirmado {
    par: ParCortes,
    banco_ajuste: u64,
    banco_confirmacion: u64,
    u_nulo: f64,
    l_pequeno: f64,
}

impl ParConfirmado {
    pub fn par(&self) -> ParCortes {
        self.par
    }
    pub fn bancos(&self) -> (u64, u64) {
        (self.banco_ajuste, self.banco_confirmacion)
    }
    pub fn cotas(&self) -> (f64, f64) {
        (self.u_nulo, self.l_pequeno)
    }
}

/// Rechazo de confirmación: el par congelado NO se cambia.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RechazoConfirmacion {
    pub causa: CausaNd,
    pub par: ParCortes,
    pub u_nulo: Option<f64>,
    pub l_pequeno: Option<f64>,
}

/// Confirmación independiente con cotas Clopper-Pearson (diseño v2:106).
pub fn confirmar_par(
    ajustado: &ParAjustado,
    ajuste: &BancoCalibracion,
    confirmacion: &BancoCalibracion,
    eps_por_afirmacion: f64,
    limite_fp: f64,
    pi_min: f64,
) -> Result<ParConfirmado, RechazoConfirmacion> {
    let rechazo = |causa, u_nulo, l_pequeno| RechazoConfirmacion {
        causa,
        par: ajustado.par,
        u_nulo,
        l_pequeno,
    };
    if ajustado.banco_ajuste != ajuste.id {
        return Err(rechazo(CausaNd::BancoAjeno, None, None));
    }
    let familias_ajuste: Vec<u64> = ajuste
        .nulo
        .iter()
        .chain(ajuste.efecto_pequeno.iter())
        .map(|r| r.familia)
        .collect();
    let solapa = confirmacion
        .nulo
        .iter()
        .chain(confirmacion.efecto_pequeno.iter())
        .any(|r| familias_ajuste.contains(&r.familia));
    if confirmacion.id == ajuste.id || solapa {
        return Err(rechazo(CausaNd::BancosNoIndependientes, None, None));
    }
    validar_banco_calibracion(confirmacion).map_err(|c| rechazo(c, None, None))?;
    // El par está congelado: se evalúa tal cual, sin reajuste (diseño v2:106).
    let (falsas, aciertos) = contar(&ajustado.par, confirmacion);
    let u_nulo = cota_superior_cp(falsas, confirmacion.nulo.len(), eps_por_afirmacion)
        .map_err(|c| rechazo(c, None, None))?;
    if u_nulo > limite_fp {
        return Err(rechazo(
            CausaNd::FalsaPromocionNoAcotada,
            Some(u_nulo),
            None,
        ));
    }
    let l_pequeno = cota_inferior_cp(
        aciertos,
        confirmacion.efecto_pequeno.len(),
        eps_por_afirmacion,
    )
    .map_err(|c| rechazo(c, Some(u_nulo), None))?;
    if l_pequeno < pi_min {
        return Err(rechazo(
            CausaNd::PotenciaNoConfirmada,
            Some(u_nulo),
            Some(l_pequeno),
        ));
    }
    Ok(ParConfirmado {
        par: ajustado.par,
        banco_ajuste: ajuste.id,
        banco_confirmacion: confirmacion.id,
        u_nulo,
        l_pequeno,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EstadoSombra {
    Nd(CausaNd),
    /// Evaluado con un par confirmado. Sigue sin efecto operativo.
    Evaluado {
        supera: bool,
    },
}

/// Decisión de sombra. `promueve` es siempre `false` en E1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionSombra {
    pub estado: EstadoSombra,
    /// Resultado frente al par 0,10/0,95, sólo diagnóstico.
    pub referencia_diagnostica: Option<bool>,
    pub promueve: bool,
}

/// Decisión pura de sombra a partir del par (si lo hay) y de las métricas.
pub fn decidir_sombra(
    par: Option<&ParConfirmado>,
    pbo: Option<f64>,
    dsr: Option<&ResultadoDsr>,
) -> DecisionSombra {
    let evaluar = |corte: &ParCortes| -> Result<bool, CausaNd> {
        match (pbo, dsr) {
            (Some(p), Some(r)) => match decidir_dsr(r, corte.dsr_min) {
                EstadoConjunto::Supera => Ok(p < corte.pbo_max),
                EstadoConjunto::NoSupera => Ok(false),
                EstadoConjunto::Nd(c) => Err(c),
            },
            _ => Err(CausaNd::MetricaNd),
        }
    };
    let referencia_diagnostica = evaluar(&PAR_REFERENCIA_SOMBRA).ok();
    let estado = match par {
        None => EstadoSombra::Nd(CausaNd::SinParConfirmado),
        Some(pc) => match evaluar(&pc.par) {
            Ok(supera) => EstadoSombra::Evaluado { supera },
            Err(c) => EstadoSombra::Nd(c),
        },
    };
    // SOMBRA: ningún resultado de E1 tiene efecto operativo.
    DecisionSombra {
        estado,
        referencia_diagnostica,
        promueve: false,
    }
}
