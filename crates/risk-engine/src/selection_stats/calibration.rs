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

use super::estudio2::{CausaNd, ResultadoDsr};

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
    let _ = (x, b, eps);
    Err(CausaNd::SinImplementar)
}

/// Cota inferior unilateral Clopper-Pearson L = Beta⁻¹(ε; x, B−x+1), L = 0 si x = 0.
pub fn cota_inferior_cp(x: usize, b: usize, eps: f64) -> Result<f64, CausaNd> {
    let _ = (x, b, eps);
    Err(CausaNd::SinImplementar)
}

/// Menor B tal que cero eventos en B familias acotan la tasa por `limite`.
pub fn familias_minimas(limite: f64, eps: f64, b_max: usize) -> Option<usize> {
    let _ = (limite, eps, b_max);
    None
}

/// Reparto de Bonferroni de ε_total entre `afirmaciones` (diseño v2:106).
pub fn repartir_epsilon(total: f64, afirmaciones: usize) -> f64 {
    let _ = (total, afirmaciones);
    f64::NAN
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
    let _ = (t, n);
    Err(CausaNd::SinImplementar)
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
    let _ = (par, r);
    false
}

/// Rejilla reproducible: cortes k/K de PBO y puntos medios de DSR (diseño v2:105).
pub fn rejilla_reproducible(banco: &BancoCalibracion, k_splits: usize) -> Vec<ParCortes> {
    let _ = (banco, k_splits);
    Vec::new()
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
    let _ = (banco, rejilla, limite_fp, pi_min);
    Err(CausaNd::SinImplementar)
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
    let _ = (ajuste, confirmacion, eps_por_afirmacion, limite_fp, pi_min);
    Err(RechazoConfirmacion {
        causa: CausaNd::SinImplementar,
        par: ajustado.par,
        u_nulo: None,
        l_pequeno: None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EstadoSombra {
    Nd(CausaNd),
    /// Evaluado con un par confirmado. Sigue sin efecto operativo.
    Evaluado { supera: bool },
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
pub fn decidir_sombra(par: Option<&ParConfirmado>, pbo: Option<f64>, dsr: Option<&ResultadoDsr>) -> DecisionSombra {
    let _ = (par, pbo, dsr);
    DecisionSombra {
        estado: EstadoSombra::Nd(CausaNd::SinImplementar),
        referencia_diagnostica: None,
        promueve: false,
    }
}
