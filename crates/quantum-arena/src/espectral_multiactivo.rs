//! #607 (Ola 29, Qoder) — ESPECTRAL MULTIACTIVO: la dependencia entre
//! activos RESUELTA EN ESCALA τ.
//!
//! ## Por qué
//!
//! El espectro de cada moneda vive en su propio `TemporalSpectrum` (32
//! escalas, IC prequential por escala, τ* por habilidad #594/#599), pero la
//! dependencia ENTRE monedas era un escalar: ρ lineal de PnL (D-748), λ̂ de
//! cópula (LXXII), n_eff. Un par puede estar LOCKED a 1 minuto e
//! independiente a 1 hora — un ρ̄ escalar no distingue régimen de escala.
//! Este módulo mide la co-movimiento RESUELTA EN ESCALA: para cada par
//! (a,b) y cada escala τ_k, el IC prequential de los retornos de bloque
//! no solapados de cada moneda a esa escala:
//!
//!   ic(k) = E[r_a·r_b] / √(E[r_a²]·E[r_b²])   (con olvido 1/64)
//!
//! — el mismo estimador de la habilidad #594, aplicado CRUZANDO monedas.
//! Los bloques son la maquinaria CL-30 que ya madura por moneda; este
//! módulo solo Empareja las maduraciones con guardia de recencia.
//!
//! ## Contrato
//!
//! - `observar_maduracion(moneda, tau_ms, escala, ts, r)`: registra la
//!   maduración del bloque de `moneda` y la Empareja contra el ÚLTIMO
//!   bloque maduro de cada otra moneda con |Δts| ≤ 0.5·τ (ventanas CONTEMPORÁNEAS — el bloque previo del otro, gap=τ, queda vetado: sino la mitad de las muestras son productos desalineados). La
//!   detección de borde es por ts: re-alimentar el mismo bloque no duplica
//!   muestra. H1-1: además, cada bloque se CONSUME por par-escala — un
//!   bloque no puede alimentar dos muestras consecutivas del mismo par
//!   (con desfase δ≈0.5·τ la guardia de recencia admitiría el bloque desde
//!   ambos lados; eso haría las muestras 1-dependientes, rompería la
//!   supermartingala del e-proceso bajo H0 y maduraría ~2× rápido).
//!   r no finito se descarta.
//! - `coherencia_par(a, b, escala)`: IC de la pareja-escala; `None` con
//!   < 30 muestras (madurez, misma disciplina que MUESTRAS_SKILL_MADURAS)
//!   o sin dispersión.
//! - `acople_banda(moneda, lo, hi)`: media de |IC| de banda de TODOS los
//!   pares vivos de `moneda` con evidencia madura; None sin ninguna.
//! - `mejor_acople(moneda, lo, hi)`: el (par, τ, IC) de mayor |IC| en banda.
//!
//! ## Falsación
//!
//! (i) dos monedas alimentadas con las MISMAS maduraciones → ic ≈ 1 en
//! todas las escalas maduras; (ii) maduraciones independientes → |ic| chico;
//! (iii) la guardia de recencia no empareja bloques viejos; (iv) el borde
//! por ts no duplica; (v) extremo a extremo con DOS `TemporalSpectrum`
//! reales sobre la misma serie (accesor `ultimo_bloque_maduro`).
//!
//! ## Alcance (telemetría y política)
//!
//! Consumidor vivo: el core alimenta maduraciones, evidence_publication
//! publica qo_613_rho_tau y el riesgo lo usa para apretar el veto de grupo.
//! El IC es un momento cruzado normalizado sin centrar de retornos de
//! precio, no Pearson. Su media incluye activos con evidencia, sin filtrar
//! posiciones ni lados; no demuestra equivalencia con la dependencia de
//! PnL del grupo same-bet. Nulo, familia y vigencia requieren contratos.
//!
//! ## Tiempo hasta apertura del Gate de Ville por escala (F1-078)
//!
//! Bajo co-movimiento real con correlación ρ y retornos gaussianos bivariados, la
//! probabilidad de acierto de signo prequential es:
//!   p = 0.5 + arcsin(ρ) / π
//! Para ρ ≈ 0.70, p ≈ 0.747.
//! Con λ fija = 0.10, la deriva logarítmica por bloque es:
//!   D(0.10) = p·ln(1.10) + (1-p)·ln(0.90) ≈ 0.0445
//! Con λ adaptativa (GRAPA, Waudby-Smith & Ramdas 2023), λ_t ≈ 0.35 para p ≈ 0.747:
//!   D(0.35) = p·ln(1.35) + (1-p)·ln(0.65) ≈ 0.117 (aceleración 2.6×)
//!
//! Bloques requeridos hasta cruce (N = ln(Umbral) / D) y tiempo real en horas:
//! | Roster (n) | Familia (M) | Umbral M/α | Bloques (λ=0.10) | Bloques (GRAPA) | τ_18 (68.7s) GRAPA | τ_19 (4.58m) GRAPA | τ_20 (18.3m) GRAPA |
//! |------------|-------------|------------|------------------|-----------------|--------------------|--------------------|--------------------|
//! | n = 6      | 75          | 1 500      | 164              | 62              | 1.18 h             | 4.73 h             | 18.9 h             |
//! | n = 8      | 140         | 2 800      | 178              | 68              | 1.30 h             | 5.19 h             | 20.8 h             |
//! | n = 16     | 600         | 12 000     | 211              | 80              | 1.53 h             | 6.11 h             | 24.4 h             |
//! | n = 30     | 2 175       | 43 500     | 240              | 91              | 1.74 h             | 6.95 h             | 27.8 h             |
//!
//! Con persistencia / warm-start (SnapshotParEscala), el tiempo de arranque tras reinicio es 0 h.

use crate::evalues::EProceso;
use crate::temporal_spectrum::SPECTRUM_SCALES_MS;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

const ESCALAS: usize = 32;

/// #665: familia histórica de cinco escalas por par: nodos interiores
/// 18..22 de [30 s, 12 h] en la malla real tau_k = 4^k ns.
/// El publisher actual selecciona por distancia en ln(tau), con fronteras
/// geométricas 2*tau_k. Si la banda efectiva consultada es [30 s, 12 h],
/// hay siete nodos potenciales (17..23), incluidos exteriores a la banda.
/// La familia real queda abierta; se conserva M histórico sin certificar
/// que cubra todo lo consultado por la política.
pub const ESCALAS_BANDA_PAR: usize = 5;

/// #665 (F2-B8): tamaño histórico configurado de la FAMILIA de
/// e-procesos: C(MAX_COINS,2) pares × ESCALAS_BANDA_PAR.
/// No certifica por sí solo el conjunto efectivo consultado por la política.
/// Alimenta el umbral Bonferroni M/α del gate Ville de la ruta del veto
/// (`coherencia_media_con_todas` → qo_613_rho_tau).
pub const FAMILIA_VETO_GRUPO: usize =
    (crate::state::MAX_COINS * (crate::state::MAX_COINS - 1) / 2) * ESCALAS_BANDA_PAR;

/// F1-078: Calcula el tamaño de la familia honesta de hipótesis de veto de grupo
/// para `n_activos`: C(n_activos, 2) × ESCALAS_BANDA_PAR. Si n <= 1, devuelve 1.
#[inline]
pub const fn familia_honesta(n_activos: usize) -> usize {
    if n_activos <= 1 {
        1
    } else {
        (n_activos * (n_activos - 1) / 2) * ESCALAS_BANDA_PAR
    }
}

/// Guardia de recencia del emparejamiento: los bloques de ambos deben
/// cerrar dentro de 0.5·τ el uno del otro (contemporáneos) (bloques de τ no solapados y
/// aproximadamente contemporáneos — sino el par mezcla regímenes).
pub const RECENCIA_X: f64 = 0.5;
/// Olvido del IC cruzado: media de ~64 muestras de par (vida media ≈ 44),
/// la misma ventana que la habilidad univariante de #594.
pub const OLVIDO: f64 = 1.0 / 64.0;
pub const MUESTRAS_MADURAS: u64 = 30;

/// Parámetros dinámicos desacoplados y adaptables para el Universo Espectral Multiactivo (Ola Ω127, Ola Ω182).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EspectralMultiactivoParams {
    /// Multiplicador de recencia para el emparejamiento contemporáneo (|Δts| ≤ recencia_x · τ).
    pub recencia_x: f64,
    /// Factor de olvido EWMA para los momentos no centrados de retornos cruzados.
    pub olvido: f64,
    /// Número mínimo de muestras acumuladas para considerar madura la escala-par.
    pub muestras_maduras: u64,
    /// Override opcional de la familia de hipótesis para el gate Ville de veto de grupo.
    /// Si es `None`, se evalúa honestamente según el roster activo o `FAMILIA_VETO_GRUPO`.
    pub familia_veto_override: Option<usize>,
    /// F1-078: Apuesta adaptativa causal/previsible (algoritmo GRAPA de Ville) para
    /// acelerar exponencialmente el cruce del umbral ante evidencia de co-movimiento real.
    pub lambda_adaptativa: bool,
}

impl Default for EspectralMultiactivoParams {
    fn default() -> Self {
        Self {
            recencia_x: RECENCIA_X,
            olvido: OLVIDO,
            muestras_maduras: MUESTRAS_MADURAS,
            familia_veto_override: None,
            lambda_adaptativa: false,
        }
    }
}

impl EspectralMultiactivoParams {
    pub fn from_registry_or_default(registry: &crate::state::OmniscientRegistry) -> Self {
        let mut p = Self::default();
        let rec = registry.get_value_or("espectral_recencia_x", p.recencia_x);
        if rec.is_finite() && rec > 0.0 {
            p.recencia_x = rec.clamp(0.05, 2.0);
        }
        let olv = registry.get_value_or("espectral_olvido", p.olvido);
        if olv.is_finite() && olv > 0.0 {
            p.olvido = olv.clamp(1e-4, 0.5);
        }
        let mm = registry.get_value_or("espectral_muestras_maduras", p.muestras_maduras as f64);
        if mm.is_finite() && mm >= 1.0 {
            p.muestras_maduras = mm as u64;
        }
        let fam = registry.get_value_or("espectral_familia_veto", 0.0);
        if fam.is_finite() && fam >= 1.0 {
            p.familia_veto_override = Some(fam as usize);
        } else {
            let active_n = crate::symbols::get_active_universe_size();
            if active_n > 1 {
                p.familia_veto_override = Some(familia_honesta(active_n));
            }
        }
        let adp = registry.get_value_or("espectral_lambda_adaptativa", 0.0);
        if adp.is_finite() && adp > 0.0 {
            p.lambda_adaptativa = true;
        }
        p
    }
}

/// F1-078: Snapshot serializable para persistencia y arranque en caliente de la evidencia par-escala.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SnapshotParEscala {
    pub coin_a: usize,
    pub coin_b: usize,
    pub escala: usize,
    pub n_muestras: u64,
    pub ea2: f64,
    pub eb2: f64,
    pub eab: f64,
    pub capital_ville: f64,
    pub aciertos: u64,
    pub fallos: u64,
}

/// Función suave C^1 de Hermite cúbico (smoothstep) para la credibilidad continua de la
/// coherencia espectral en función del número de muestras observadas vs madurez de diseño.
/// Erradica discontinuidades de umbral duro tipo acantilado (0.0 en n=0 hasta 1.0 en n>=muestras_maduras).
#[inline]
pub fn credibilidad_continua(n: u64, muestras_maduras: u64) -> f64 {
    if muestras_maduras == 0 {
        return 1.0;
    }
    let u = (n as f64 / muestras_maduras as f64).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[derive(Clone, Copy, Default)]
struct IcEscala {
    ea2: f64,
    eb2: f64,
    eab: f64,
    n: u64,
    /// #665 (F2-B8): apuesta sobre el signo de ra·rb orientado por una
    /// señal +/-1 basada en el historial anterior a observar el par.
    /// Para Ville debe ser previsible respecto de una filtración definida;
    /// este comentario no verifica esa filtración de mercado ni el nulo
    /// E[score_t | F_prev] <= 0. IC=0 o independencia con drift no bastan.
    /// Capital histórico y momentos con olvido no certifican vigencia actual.
    e: EProceso,
}

impl IcEscala {
    #[inline]
    #[allow(dead_code)]
    fn acumular(&mut self, ra: f64, rb: f64) {
        self.acumular_con_olvido(ra, rb, OLVIDO, false);
    }

    fn acumular_con_olvido(&mut self, ra: f64, rb: f64, olvido: f64, lambda_adaptativa: bool) {
        // Causal: la señal es el signo del IC VIGENTE (pre-observación).
        let senal = if self.eab >= 0.0 { 1.0 } else { -1.0 };
        // EProceso clasifica el signo y preserva cero/no-finito como abstención.
        let retorno = ra * rb;
        if lambda_adaptativa {
            self.e.observar_adaptativo(senal, retorno);
        } else {
            self.e.observar(senal, retorno);
        }
        self.ea2 += (ra * ra - self.ea2) * olvido;
        self.eb2 += (rb * rb - self.eb2) * olvido;
        self.eab += (ra * rb - self.eab) * olvido;
        self.n = self.n.saturating_add(1);
    }

    fn warm_start(
        &mut self,
        ea2: f64,
        eb2: f64,
        eab: f64,
        n: u64,
        capital: f64,
        aciertos: u64,
        fallos: u64,
    ) {
        if ea2.is_finite() && ea2 >= 0.0 {
            self.ea2 = ea2;
        }
        if eb2.is_finite() && eb2 >= 0.0 {
            self.eb2 = eb2;
        }
        if eab.is_finite() {
            self.eab = eab;
        }
        self.n = n;
        self.e.warm_start(capital, n, aciertos, fallos);
    }

    #[inline]
    #[allow(dead_code)]
    fn ic(&self) -> Option<f64> {
        self.ic_con_madurez(MUESTRAS_MADURAS)
    }

    fn ic_con_madurez(&self, min_muestras: u64) -> Option<f64> {
        if self.n < min_muestras {
            return None;
        }
        let den = self.ea2 * self.eb2;
        if !(den.is_finite() && den > 0.0) {
            return None;
        }
        let ic = self.eab / den.sqrt();
        if ic.is_finite() {
            Some(ic.clamp(-1.0, 1.0))
        } else {
            None
        }
    }

    /// #665 (F2-B8): gate histórico con umbral M/alfa. La garantía de
    /// Ville está condicionada al nulo del score y a cubrir la familia real;
    /// no prueba significancia de Pearson ni dependencia presente del grupo.
    #[inline]
    #[allow(dead_code)]
    fn ic_veto(&self) -> Option<f64> {
        self.ic_veto_con_params(FAMILIA_VETO_GRUPO, MUESTRAS_MADURAS)
    }

    fn ic_veto_con_params(&self, familia: usize, min_muestras: u64) -> Option<f64> {
        if !self.e.significativo_familia(familia) {
            return None;
        }
        self.ic_con_madurez(min_muestras)
    }
}

#[derive(Clone, Default)]
struct EnlacePar {
    escalas: [IcEscala; ESCALAS],
    /// H1-1 (RONDA 3): consumo de bloque por escala — los ts (moneda a,
    /// moneda b) de la ÚLTIMA muestra acumulada. Un bloque que ya alimentó
    /// una muestra de este par no puede re-alimentar: sin esta guardia, un
    /// desfase de fases δ≈0.5·τ hace que el mismo bloque participe en DOS
    /// muestras consecutivas (1-dependientes) — no solo infla n, rompe la
    /// supermartingala del e-proceso bajo H0 (apuesta doble sobre el mismo
    /// co-movimiento) y la madurez Ville llega ~2× rápido.
    consumido: [(u64, u64); ESCALAS],
}

#[inline(always)]
fn pair_idx(a: usize, b: usize, max_coins: usize) -> usize {
    debug_assert!(a < b && b < max_coins);
    a * max_coins - (a * (a + 1)) / 2 + (b - a - 1)
}

#[inline(always)]
fn total_pairs(max_coins: usize) -> usize {
    max_coins * max_coins.saturating_sub(1) / 2
}

/// El universo espectral multivariante: un IC cruzado por par y escala,
/// alimentado por las maduraciones de bloque de cada moneda.
///
/// Optimización cuántica (Fase 1 / Ω93): almacenamiento contiguo plano
/// en vector pre-dimensionado de pares sin asignaciones dinámicas en runtime
/// ni tabla hash en el camino caliente de eventos de profundidad.
#[derive(Clone)]
pub struct EspectralMultiactivo {
    max_coins: usize,
    enlaces: Vec<EnlacePar>,
    /// Último bloque maduro por (moneda, escala): (ts de cierre, retorno).
    ultimo: Vec<[(u64, f64); ESCALAS]>,
    params: EspectralMultiactivoParams,
}

impl Default for EspectralMultiactivo {
    fn default() -> Self {
        Self::new(crate::state::MAX_COINS)
    }
}

impl EspectralMultiactivo {
    pub fn new(max_coins: usize) -> Self {
        Self::with_params(max_coins, EspectralMultiactivoParams::default())
    }

    pub fn with_params(max_coins: usize, params: EspectralMultiactivoParams) -> Self {
        let num_pairs = total_pairs(max_coins);
        Self {
            max_coins,
            enlaces: vec![EnlacePar::default(); num_pairs],
            ultimo: vec![[(0u64, 0.0f64); ESCALAS]; max_coins],
            params,
        }
    }

    #[inline]
    pub fn params(&self) -> &EspectralMultiactivoParams {
        &self.params
    }

    #[inline]
    pub fn update_params(&mut self, params: EspectralMultiactivoParams) {
        self.params = params;
    }

    /// Registra la maduración del bloque `escala` de `moneda` (ts de cierre
    /// y retorno) y la empareja contra el último bloque maduro de cada otra
    /// moneda con guardia de recencia parametrizada (default 0.5·τ). Detecta borde por ts.
    pub fn observar_maduracion(
        &mut self,
        moneda: usize,
        tau_ms: f64,
        escala: usize,
        ts_ms: u64,
        r: f64,
    ) {
        if moneda >= self.max_coins
            || escala >= ESCALAS
            || !r.is_finite()
            || !(tau_ms.is_finite() && tau_ms > 0.0)
            || ts_ms == 0
        {
            return;
        }
        let previo = self.ultimo[moneda][escala];
        if ts_ms <= previo.0 {
            return; // duplicado o replay anterior: abstención antes de escribir
        }
        self.ultimo[moneda][escala] = (ts_ms, r);
        let tolerancia = (self.params.recencia_x * tau_ms) as u64;
        for otra in 0..self.max_coins {
            if otra == moneda {
                continue;
            }
            let (ts_b, r_b) = self.ultimo[otra][escala];
            if ts_b == 0 {
                continue; // esa moneda aún no maduró esta escala
            }
            let gap = ts_ms.abs_diff(ts_b);
            if gap > tolerancia {
                continue; // bloques no contemporáneos: mezclaría regímenes
            }
            let (a, b, ra, rb) = if moneda < otra {
                (moneda, otra, r, r_b)
            } else {
                (otra, moneda, r_b, r)
            };
            // Los ts en ORDEN CANÓNICO (a < b): el trigger y el partner
            // según quién es a y quién b — el consumo se registra por
            // posición de moneda, no por rol de evento.
            let (ts_a, ts_b) = if moneda < otra {
                (ts_ms, ts_b)
            } else {
                (ts_b, ts_ms)
            };
            let idx = pair_idx(a, b, self.max_coins);
            if idx >= self.enlaces.len() {
                continue;
            }
            let enlace = &mut self.enlaces[idx];
            let (ult_a, ult_b) = enlace.consumido[escala];
            if ts_a <= ult_a || ts_b <= ult_b {
                // H1-1: ambos cierres deben avanzar respecto al consumo
                // del par-escala. Ningún bloque igual o anterior puede
                // aportar otra muestra o reabrir historia ya consumida.
                continue;
            }
            enlace.consumido[escala] = (ts_a, ts_b);
            enlace.escalas[escala].acumular_con_olvido(
                ra,
                rb,
                self.params.olvido,
                self.params.lambda_adaptativa,
            );
        }
    }

    /// IC cruzado maduro de (a,b) en `escala`, o `None` sin evidencia.
    pub fn coherencia_par(&self, a: usize, b: usize, escala: usize) -> Option<f64> {
        if a >= self.max_coins || b >= self.max_coins || a == b || escala >= ESCALAS {
            return None;
        }
        let (min_c, max_c) = if a < b { (a, b) } else { (b, a) };
        let idx = pair_idx(min_c, max_c, self.max_coins);
        self.enlaces.get(idx)?.escalas[escala].ic_con_madurez(self.params.muestras_maduras)
    }

    /// Coherencia espectral par ponderada con factor de credibilidad continuo C^1.
    /// Retorna `Some((ic, peso_credibilidad))` donde `peso_credibilidad` se calcula
    /// con un smoothstep de Hermite cúbico entre 0.0 y 1.0 según las muestras acumuladas,
    /// permitiendo al decisor continuo evitar discontinuidades de borde.
    pub fn coherencia_ponderada_par(&self, a: usize, b: usize, escala: usize) -> Option<(f64, f64)> {
        if a >= self.max_coins || b >= self.max_coins || a == b || escala >= ESCALAS {
            return None;
        }
        let (min_c, max_c) = if a < b { (a, b) } else { (b, a) };
        let idx = pair_idx(min_c, max_c, self.max_coins);
        let enlace = self.enlaces.get(idx)?;
        let item = &enlace.escalas[escala];
        let den = item.ea2 * item.eb2;
        if !(den.is_finite() && den > 0.0) {
            return None;
        }
        let ic = (item.eab / den.sqrt()).clamp(-1.0, 1.0);
        let cred = credibilidad_continua(item.n, self.params.muestras_maduras);
        Some((ic, cred))
    }

    /// H1-1 (RONDA 3): n de muestras acumuladas del par-escala — el conteo
    /// HONESTO tras el consumo de bloque (cada muestra usa dos bloques que
    /// no participaron en la muestra anterior de este par). Telemetría de
    /// auditoría de madurez; `None` si el par aún no tiene enlace.
    pub fn muestras_par(&self, a: usize, b: usize, escala: usize) -> Option<u64> {
        if a >= self.max_coins || b >= self.max_coins || a == b || escala >= ESCALAS {
            return None;
        }
        let (min_c, max_c) = if a < b { (a, b) } else { (b, a) };
        let idx = pair_idx(min_c, max_c, self.max_coins);
        Some(self.enlaces.get(idx)?.escalas[escala].n)
    }

    /// #665 (F2-B8) / F1-078: versión de VETO — el IC sólo cuenta si su e-proceso
    /// cruza el umbral de FAMILIA (C(N_activo, 2)·banda o configurable). Telemetría pura sigue
    /// usando `coherencia_par`.
    pub fn coherencia_par_veto(&self, a: usize, b: usize, escala: usize) -> Option<f64> {
        if a >= self.max_coins || b >= self.max_coins || a == b || escala >= ESCALAS {
            return None;
        }
        let (min_c, max_c) = if a < b { (a, b) } else { (b, a) };
        let idx = pair_idx(min_c, max_c, self.max_coins);
        let familia = self.familia_efectiva();
        self.enlaces.get(idx)?.escalas[escala].ic_veto_con_params(familia, self.params.muestras_maduras)
    }

    fn escalas_en_banda(lo: f64, hi: f64) -> impl Iterator<Item = usize> {
        (0..ESCALAS).filter(move |&k| SPECTRUM_SCALES_MS[k] >= lo && SPECTRUM_SCALES_MS[k] <= hi)
    }

    /// Media de |IC| en banda a través de TODOS los pares vivos de `moneda`
    /// con evidencia madura; `None` si ninguna escala-par maduró.
    pub fn acople_banda(&self, moneda: usize, lo: f64, hi: f64) -> Option<f64> {
        if moneda >= self.max_coins {
            return None;
        }
        let mut suma = 0.0f64;
        let mut cuenta = 0u64;
        for otra in 0..self.max_coins {
            if otra == moneda {
                continue;
            }
            let (min_c, max_c) = if moneda < otra { (moneda, otra) } else { (otra, moneda) };
            let idx = pair_idx(min_c, max_c, self.max_coins);
            if let Some(enlace) = self.enlaces.get(idx) {
                for k in Self::escalas_en_banda(lo, hi) {
                    if let Some(ic) = enlace.escalas[k].ic_con_madurez(self.params.muestras_maduras) {
                        suma += ic.abs();
                        cuenta += 1;
                    }
                }
            }
        }
        if cuenta == 0 {
            None
        } else {
            Some(suma / cuenta as f64)
        }
    }

    /// El (otro, τ, IC) de mayor |IC| en banda para `moneda`.
    pub fn mejor_acople(&self, moneda: usize, lo: f64, hi: f64) -> Option<(usize, f64, f64)> {
        if moneda >= self.max_coins {
            return None;
        }
        let mut mejor: Option<(usize, f64, f64)> = None;
        for otra in 0..self.max_coins {
            if otra == moneda {
                continue;
            }
            let (min_c, max_c) = if moneda < otra { (moneda, otra) } else { (otra, moneda) };
            let idx = pair_idx(min_c, max_c, self.max_coins);
            if let Some(enlace) = self.enlaces.get(idx) {
                for k in Self::escalas_en_banda(lo, hi) {
                    if let Some(ic) = enlace.escalas[k].ic_con_madurez(self.params.muestras_maduras) {
                        if mejor.map(|(_, _, m)| ic.abs() > m.abs()).unwrap_or(true) {
                            mejor = Some((otra, SPECTRUM_SCALES_MS[k], ic));
                        }
                    }
                }
            }
        }
        mejor
    }

    /// Media de `|IC|` en banda y el `(otro, τ, IC)` de mayor `|IC|` en una sola
    /// pasada sobre los pares vivos de `moneda` con evidencia madura; bit a bit
    /// equivalente a llamar a `acople_banda` y `mejor_acople` por separado.
    pub fn acople_banda_y_mejor(
        &self,
        moneda: usize,
        lo: f64,
        hi: f64,
    ) -> (Option<f64>, Option<(usize, f64, f64)>) {
        if moneda >= self.max_coins {
            return (None, None);
        }
        let mut suma = 0.0f64;
        let mut cuenta = 0u64;
        let mut mejor: Option<(usize, f64, f64)> = None;
        for otra in 0..self.max_coins {
            if otra == moneda {
                continue;
            }
            let (min_c, max_c) = if moneda < otra {
                (moneda, otra)
            } else {
                (otra, moneda)
            };
            let idx = pair_idx(min_c, max_c, self.max_coins);
            if let Some(enlace) = self.enlaces.get(idx) {
                for k in Self::escalas_en_banda(lo, hi) {
                    if let Some(ic) = enlace.escalas[k].ic_con_madurez(self.params.muestras_maduras)
                    {
                        suma += ic.abs();
                        cuenta += 1;
                        if mejor.is_none_or(|(_, _, m)| ic.abs() > m.abs()) {
                            mejor = Some((otra, SPECTRUM_SCALES_MS[k], ic));
                        }
                    }
                }
            }
        }
        let acople = if cuenta == 0 {
            None
        } else {
            Some(suma / cuenta as f64)
        };
        (acople, mejor)
    }

    /// #613 — media del IC de precio SIGNED de `moneda` contra TODAS
    /// las otras monedas con evidencia que cruza el gate en `escala`.
    /// No filtra posiciones, tamaños ni signos de exposición; anticorrelación
    /// de precio no equivale a cobertura de PnL con lados opuestos.
    /// El consumidor conserva la política de sólo apretar; `None` sin pares.
    pub fn coherencia_media_con_todas(&self, moneda: usize, escala: usize) -> Option<f64> {
        if moneda >= self.max_coins || escala >= ESCALAS {
            return None;
        }
        let mut suma = 0.0f64;
        let mut cuenta = 0u64;
        for otra in 0..self.max_coins {
            if otra == moneda {
                continue;
            }
            if let Some(ic) = self.coherencia_par_veto(moneda, otra, escala) {
                suma += ic;
                cuenta += 1;
            }
        }
        if cuenta == 0 {
            None
        } else {
            Some(suma / cuenta as f64)
        }
    }

    /// Sincroniza la familia de Ville con el tamaño del roster de monedas activas (F1-078).
    /// Si n_activos > 1, fija familia_veto_override a C(n_activos, 2) × 5.
    pub fn dimensionar_por_roster(&mut self, n_activos: usize) {
        if n_activos > 1 {
            self.params.familia_veto_override = Some(familia_honesta(n_activos));
        }
    }

    /// Sincroniza automáticamente la familia con el número de monedas activas en `crate::symbols`.
    pub fn sincronizar_con_universo_activo(&mut self) {
        let n = crate::symbols::get_active_universe_size();
        if n > 1 {
            self.dimensionar_por_roster(n.min(self.max_coins));
        }
    }

    /// Retorna el tamaño efectivo de la familia de Ville utilizado para el veto de grupo.
    #[inline]
    pub fn familia_efectiva(&self) -> usize {
        self.params.familia_veto_override.unwrap_or(FAMILIA_VETO_GRUPO)
    }

    /// Exporta snapshots de todos los pares-escala con observaciones o capital acumulado (F1-078).
    pub fn exportar_snapshots(&self) -> Vec<SnapshotParEscala> {
        let mut res = Vec::new();
        for a in 0..self.max_coins {
            for b in (a + 1)..self.max_coins {
                let idx = pair_idx(a, b, self.max_coins);
                if let Some(enlace) = self.enlaces.get(idx) {
                    for escala in 0..ESCALAS {
                        let item = &enlace.escalas[escala];
                        if item.n > 0 || item.e.capital() > 1.0 {
                            res.push(SnapshotParEscala {
                                coin_a: a,
                                coin_b: b,
                                escala,
                                n_muestras: item.n,
                                ea2: item.ea2,
                                eb2: item.eb2,
                                eab: item.eab,
                                capital_ville: item.e.capital(),
                                aciertos: item.e.aciertos(),
                                fallos: item.e.fallos(),
                            });
                        }
                    }
                }
            }
        }
        res
    }

    /// Importa y restaura en caliente el estado acumulado de pares-escala (F1-078).
    pub fn importar_snapshots(&mut self, snapshots: &[SnapshotParEscala]) {
        for s in snapshots {
            if s.coin_a >= self.max_coins
                || s.coin_b >= self.max_coins
                || s.coin_a == s.coin_b
                || s.escala >= ESCALAS
            {
                continue;
            }
            let (min_c, max_c) = if s.coin_a < s.coin_b { (s.coin_a, s.coin_b) } else { (s.coin_b, s.coin_a) };
            let idx = pair_idx(min_c, max_c, self.max_coins);
            if let Some(enlace) = self.enlaces.get_mut(idx) {
                enlace.escalas[s.escala].warm_start(
                    s.ea2,
                    s.eb2,
                    s.eab,
                    s.n_muestras,
                    s.capital_ville,
                    s.aciertos,
                    s.fallos,
                );
            }
        }
    }

    /// Warm start granular para un par-escala individual (F1-078).
    pub fn warm_start_par(
        &mut self,
        a: usize,
        b: usize,
        escala: usize,
        n_muestras: u64,
        ea2: f64,
        eb2: f64,
        eab: f64,
        capital_ville: f64,
    ) {
        if a >= self.max_coins || b >= self.max_coins || a == b || escala >= ESCALAS {
            return;
        }
        let (min_c, max_c) = if a < b { (a, b) } else { (b, a) };
        let idx = pair_idx(min_c, max_c, self.max_coins);
        if let Some(enlace) = self.enlaces.get_mut(idx) {
            let aciertos = (n_muestras * 3) / 4;
            let fallos = n_muestras.saturating_sub(aciertos);
            enlace.escalas[escala].warm_start(
                ea2,
                eb2,
                eab,
                n_muestras,
                capital_ville,
                aciertos,
                fallos,
            );
        }
    }

    /// Persistencia atómica de snapshots a disco con rename seguro (F1-078).
    pub fn guardar_checkpoint(&self, path: &Path) -> Result<(), String> {
        let snaps = self.exportar_snapshots();
        let json = serde_json::to_vec_pretty(&snaps).map_err(|e| e.to_string())?;
        let temp_path = path.with_extension("tmp");
        let mut file = File::create(&temp_path).map_err(|e| e.to_string())?;
        file.write_all(&json).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        fs::rename(temp_path, path).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Carga y restaura snapshots desde un archivo de checkpoint si existe (F1-078).
    pub fn cargar_checkpoint(&mut self, path: &Path) -> Result<usize, String> {
        if !path.exists() {
            return Ok(0);
        }
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let mut data = Vec::new();
        file.read_to_end(&mut data).map_err(|e| e.to_string())?;
        let snaps: Vec<SnapshotParEscala> = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        let len = snaps.len();
        self.importar_snapshots(&snaps);
        Ok(len)
    }

    /// Diagnóstico de estado del gate de Ville para el par (a, b) en `escala`:
    /// Retorna `Some((capital, umbral, abierto))` o `None` si los parámetros son inválidos.
    pub fn estado_gate_ville(&self, a: usize, b: usize, escala: usize) -> Option<(f64, f64, bool)> {
        if a >= self.max_coins || b >= self.max_coins || a == b || escala >= ESCALAS {
            return None;
        }
        let (min_c, max_c) = if a < b { (a, b) } else { (b, a) };
        let idx = pair_idx(min_c, max_c, self.max_coins);
        let enlace = self.enlaces.get(idx)?;
        let item = &enlace.escalas[escala];
        let familia = self.familia_efectiva();
        let umbral = EProceso::umbral_familia(familia);
        let abierto = item.e.significativo_familia(familia) && item.n >= self.params.muestras_maduras;
        Some((item.e.capital(), umbral, abierto))
    }

    /// F1-078: Cuenta cuántos pares de `moneda` en `escala` tienen madurez estadística (n >= min_muestras)
    /// pero permanecen CERRADOS en el gate de veto por no haber alcanzado aún el capital de Ville exigido.
    pub fn pares_cerrados_por_capital(&self, moneda: usize, escala: usize) -> usize {
        if moneda >= self.max_coins || escala >= ESCALAS {
            return 0;
        }
        let familia = self.familia_efectiva();
        let mut cerrados = 0;
        for otra in 0..self.max_coins {
            if otra == moneda {
                continue;
            }
            let (min_c, max_c) = if moneda < otra { (moneda, otra) } else { (otra, moneda) };
            let idx = pair_idx(min_c, max_c, self.max_coins);
            if let Some(enlace) = self.enlaces.get(idx) {
                let item = &enlace.escalas[escala];
                if item.n >= self.params.muestras_maduras && !item.e.significativo_familia(familia) {
                    cerrados += 1;
                }
            }
        }
        cerrados
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(estado: &mut u64) -> f64 {
        *estado ^= *estado << 13;
        *estado ^= *estado >> 7;
        *estado ^= *estado << 17;
        ((*estado >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn gauss(estado: &mut u64) -> f64 {
        let u1 = xorshift(estado).max(1e-12);
        let u2 = xorshift(estado);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[test]
    fn qo_607_par_identico_da_ic_uno_e_independiente_da_chico() {
        let mut uni = EspectralMultiactivo::new(4);
        let mut indep = EspectralMultiactivo::new(4);
        let mut lcg = 0xC0FFEE123456789Au64;
        let tau = SPECTRUM_SCALES_MS[19];
        for i in 0..80u64 {
            let ts = ((i + 1) as f64 * tau) as u64;
            let r = gauss(&mut lcg);
            uni.observar_maduracion(0, tau, 19, ts, r);
            uni.observar_maduracion(1, tau, 19, ts, r); // mismas maduraciones
            let r0 = gauss(&mut lcg);
            let r1 = gauss(&mut lcg);
            indep.observar_maduracion(0, tau, 19, ts, r0);
            indep.observar_maduracion(1, tau, 19, ts, r1);
        }
        let ic_uni = uni.coherencia_par(0, 1, 19).expect("par idéntico madura");
        let ic_indep = indep.coherencia_par(0, 1, 19).expect("par indep madura");
        assert!(ic_uni > 0.95, "mismas maduraciones ⇒ ic≈1: {}", ic_uni);
        assert!(ic_indep.abs() < 0.4, "independientes ⇒ |ic| chico: {}", ic_indep);
        assert!(ic_uni > ic_indep.abs());
        // Simetría del par desordenado y banda.
        assert_eq!(uni.coherencia_par(1, 0, 19), uni.coherencia_par(0, 1, 19));
        let acople = uni.acople_banda(0, tau * 0.5, tau * 2.0).expect("banda con evidencia");
        assert!(acople > 0.9);
        assert!(uni.acople_banda(2, tau * 0.5, tau * 2.0).is_none(), "moneda sin pares");
        let (otro, tau_mejor, ic_mejor) = uni.mejor_acople(0, tau * 0.5, tau * 2.0).unwrap();
        assert_eq!(otro, 1);
        assert!(ic_mejor.abs() > 0.9 && tau_mejor == tau);
    }

    #[test]
    fn qo_607_recencia_y_borde_no_duplican() {
        let mut uni = EspectralMultiactivo::new(4);
        let tau = 1000.0;
        // Moneda 1 queda VIEJA: su bloque cierra en ts=1000 y la moneda 0
        // madura muy después (gap > 1.5·τ) — no se empareja.
        uni.observar_maduracion(1, tau, 19, 1000, 0.02);
        for i in 0..50u64 {
            uni.observar_maduracion(0, tau, 19, 100_000 + i * 1000, 0.01 * (i as f64 - 25.0));
        }
        assert_eq!(uni.coherencia_par(0, 1, 19), None, "la recencia veta el par viejo");
        // Borde: re-alimentar el MISMO ts de cierre no duplica muestra.
        let mut fresco = EspectralMultiactivo::new(4);
        fresco.observar_maduracion(0, tau, 19, 1000, 0.01);
        fresco.observar_maduracion(1, tau, 19, 1000, 0.02);
        fresco.observar_maduracion(0, tau, 19, 1000, 0.01); // mismo bloque
        // Con solo 2 muestras reales (< 30) no madura: el borde no sumó la 3ª.
        assert_eq!(fresco.coherencia_par(0, 1, 19), None);
    }

    /// H1-1 (RONDA 3): desfase de fases δ = 0.5·τ EXACTO — el caso donde
    /// la guardia de recencia admite cada bloque desde AMBOS lados. Sin
    /// consumo, cada bloque alimenta dos muestras consecutivas: n ≈ 2·rondas
    /// y las muestras son 1-dependientes (comparten un bloque). Con el
    /// consumo, n == rondas: cada bloque participa exactamente una vez.
    #[test]
    fn h1_1_defase_medio_tau_cada_bloque_participa_una_vez() {
        let tau = 1000.0f64;
        let rondas = 200u64;
        let mut uni = EspectralMultiactivo::new(4);
        let mut seed = 0x5EED_5EED_5EED_5EEDu64;
        for i in 0..rondas {
            // Grilla desde (i+1)·τ: ts=0 es el bloque semilla que el
            // contrato descarta (línea del `ts_ms == 0`).
            let ts_a = (i + 1) * 1000; // A cierra en 1000, 2000, ...
            let ts_b = (i + 1) * 1000 + 500; // B: 1500, 2500, ... (δ=0.5·τ)
            let ra = gauss(&mut seed);
            let rb = gauss(&mut seed);
            uni.observar_maduracion(0, tau, 19, ts_a, ra);
            uni.observar_maduracion(1, tau, 19, ts_b, rb);
        }
        let n = uni
            .muestras_par(0, 1, 19)
            .expect("el par (0,1) acumuló muestras");
        assert_eq!(n, rondas, "200 rondas ⇒ 200 muestras (una por bloque de B emparejado con su A contemporáneo); sin consumo serían ~2·rondas");
    }

    /// H1-1: jitter que CRUZA la frontera 0.5·τ — los gaps consecutivos
    /// (B→A y A→B) alternan alrededor de la tolerancia. Sin consumo, cada
    /// cruce produce una muestra que reutiliza el bloque previo. Con
    /// consumo: ninguna muestra comparte bloque con la anterior.
    #[test]
    fn h1_1_jitter_alrededor_de_la_frontera_no_reutiliza_bloques() {
        let tau = 1000.0f64;
        let mut uni = EspectralMultiactivo::new(4);
        let mut seed = 0xABAC_0FFE_2026_1004u64;
        // A cierra cada 1000 ms; B alterna δ = 0.45·τ / 0.55·τ. Las rondas
        // δ=550 no disparan desde B (gap 550 > 500) pero A de la ronda
        // siguiente dispara contra ese B (gap 450): alternancia viva, un
        // bloque por muestra, sin zona muerta y sin reutilización.
        for i in 0..300u64 {
            let ts_a = (i + 1) * 1000;
            let delta = if i % 2 == 0 { 450u64 } else { 550u64 };
            let ts_b = (i + 1) * 1000 + delta;
            let ra = gauss(&mut seed);
            let rb = gauss(&mut seed);
            uni.observar_maduracion(0, tau, 19, ts_a, ra);
            uni.observar_maduracion(1, tau, 19, ts_b, rb);
        }
        let n = uni.muestras_par(0, 1, 19).expect("par acumuló");
        // Los disparadores efectivos: B0, luego A2, A4, ..., A298 (los B
        // pares posteriores quedan vetados por consumo — su socio A ya fue
        // usado; los impares por recencia 550 > 500). Una muestra por DOS
        // rondas: 1 + 149 = 150. El código viejo contaba ~299 (cada A par
        // alimentaba DOS muestras) — exactamente el "n efectivo ~mitad
        // del contado" del hallazgo H1-1.
        assert_eq!(n, 150, "jitter de frontera: cero reutilizaciones");
    }


    /// H1-1: la alternación de disparadores NO crea zonas muertas — con
    /// δ > 0.5·τ fijo, las muestras llegan por los eventos de A (el socio
    /// temprano) y cada bloque sigue participando exactamente una vez.
    #[test]
    fn h1_1_defase_mayor_sin_zona_muerta() {
        let tau = 1000.0f64;
        let rondas = 150u64;
        let mut uni = EspectralMultiactivo::new(4);
        let mut seed = 0xDEAD_BEEF_0000_0001u64;
        for i in 0..rondas {
            let ts_a = (i + 1) * 1000; // A temprano
            let ts_b = (i + 1) * 1000 + 800; // B tardío (δ=0.8·τ > 0.5·τ)
            let ra = gauss(&mut seed);
            let rb = gauss(&mut seed);
            uni.observar_maduracion(0, tau, 19, ts_a, ra);
            uni.observar_maduracion(1, tau, 19, ts_b, rb);
        }
        // Disparadores: B@i+800 no ve a A@i (gap 800 > 500); A@(i+1)·1000
        // sí ve a B@i·1000+800 (gap 200). Una muestra por ronda vía A,
        // desde A1 (A0 no tiene socio) — el último B queda sin consumir.
        let n = uni.muestras_par(0, 1, 19).expect("par acumuló vía eventos de A");
        assert_eq!(n, rondas - 1, "δ=0.8·τ: una muestra por ronda sin zona muerta");
    }

    #[test]
    fn qo_607_extremo_a_extremo_con_dos_espectros_reales() {
        // DOS TemporalSpectrum reales sobre LA MISMA serie: el accessor
        // `ultimo_bloque_maduro` alimenta el módulo y la coherencia de
        // banda debe ser alta donde los bloques maduraron en ambos.
        use crate::temporal_spectrum::TemporalSpectrum;
        let mut a = TemporalSpectrum::new();
        let mut b = TemporalSpectrum::new();
        let mut ma = EspectralMultiactivo::new(4);
        let mut lcg = 0xABCDEF0123456789u64;
        let mut p_a = 100.0;
        let mut p_b = 100.0;
        for i in 0..4000u64 {
            let ts = (i + 1) * 4000;
            let paso = 0.004 * gauss(&mut lcg);
            p_a *= 1.0 + paso;
            p_b *= 1.0 + paso; // MISMA serie — co-movimiento total
            a.update(p_a, ts);
            b.update(p_b, ts);
            for escala in 0..32 {
                if let Some((ts_bloque, r)) = a.ultimo_bloque_maduro(escala) {
                    ma.observar_maduracion(
                        0,
                        crate::temporal_spectrum::SPECTRUM_SCALES_MS[escala],
                        escala,
                        ts_bloque,
                        r,
                    );
                }
                if let Some((ts_bloque, r)) = b.ultimo_bloque_maduro(escala) {
                    ma.observar_maduracion(
                        1,
                        crate::temporal_spectrum::SPECTRUM_SCALES_MS[escala],
                        escala,
                        ts_bloque,
                        r,
                    );
                }
            }
        }
        // Escala de banda con bloques madurados en ambos (τ≈4.6min: índice 19,
        // 30 bloques × 275 s ≈ 8250 s ≪ 16_000 s de la simulación).
        let ic = ma
            .coherencia_par(0, 1, 19)
            .expect("la escala 19 madura en ambas monedas con la misma serie");
        assert!(ic > 0.9, "misma serie ⇒ co-movimiento total: ic={}", ic);
        let acople = ma
            .acople_banda(0, crate::temporal_spectrum::TAU_ANCHOR_FAST_MS, crate::temporal_spectrum::TAU_ANCHOR_SLOW_MS)
            .expect("banda con evidencia");
        assert!(acople > 0.5, "acople de banda alto con co-movimiento total: {}", acople);
    }

    impl EspectralMultiactivo {
        fn acople_banda_antiguo(&self, moneda: usize, lo: f64, hi: f64) -> Option<f64> {
            if moneda >= self.max_coins {
                return None;
            }
            let mut suma = 0.0f64;
            let mut cuenta = 0u64;
            for otra in 0..self.max_coins {
                if otra == moneda {
                    continue;
                }
                let (min_c, max_c) = if moneda < otra {
                    (moneda, otra)
                } else {
                    (otra, moneda)
                };
                let idx = pair_idx(min_c, max_c, self.max_coins);
                if let Some(enlace) = self.enlaces.get(idx) {
                    for k in Self::escalas_en_banda(lo, hi) {
                        if let Some(ic) =
                            enlace.escalas[k].ic_con_madurez(self.params.muestras_maduras)
                        {
                            suma += ic.abs();
                            cuenta += 1;
                        }
                    }
                }
            }
            if cuenta == 0 {
                None
            } else {
                Some(suma / cuenta as f64)
            }
        }

        fn mejor_acople_antiguo(
            &self,
            moneda: usize,
            lo: f64,
            hi: f64,
        ) -> Option<(usize, f64, f64)> {
            if moneda >= self.max_coins {
                return None;
            }
            let mut mejor: Option<(usize, f64, f64)> = None;
            for otra in 0..self.max_coins {
                if otra == moneda {
                    continue;
                }
                let (min_c, max_c) = if moneda < otra {
                    (moneda, otra)
                } else {
                    (otra, moneda)
                };
                let idx = pair_idx(min_c, max_c, self.max_coins);
                if let Some(enlace) = self.enlaces.get(idx) {
                    for k in Self::escalas_en_banda(lo, hi) {
                        if let Some(ic) =
                            enlace.escalas[k].ic_con_madurez(self.params.muestras_maduras)
                        {
                            if mejor.map(|(_, _, m)| ic.abs() > m.abs()).unwrap_or(true) {
                                mejor = Some((otra, SPECTRUM_SCALES_MS[k], ic));
                            }
                        }
                    }
                }
            }
            mejor
        }
    }

    fn lcg_sig(estado: &mut u64) -> u64 {
        *estado = estado
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *estado
    }

    fn assert_depth1_bits_eq(uni: &EspectralMultiactivo, moneda: usize, lo: f64, hi: f64) {
        let nuevo = uni.acople_banda_y_mejor(moneda, lo, hi);
        let ant_acople = uni.acople_banda_antiguo(moneda, lo, hi);
        let ant_mejor = uni.mejor_acople_antiguo(moneda, lo, hi);
        assert_eq!(nuevo.0.map(f64::to_bits), ant_acople.map(f64::to_bits));
        assert_eq!(
            nuevo.1.map(|(o, t, ic)| (o, t.to_bits(), ic.to_bits())),
            ant_mejor.map(|(o, t, ic)| (o, t.to_bits(), ic.to_bits())),
        );
        assert_eq!(
            uni.acople_banda(moneda, lo, hi).map(f64::to_bits),
            ant_acople.map(f64::to_bits),
        );
        assert_eq!(
            uni.mejor_acople(moneda, lo, hi)
                .map(|(o, t, ic)| (o, t.to_bits(), ic.to_bits())),
            ant_mejor.map(|(o, t, ic)| (o, t.to_bits(), ic.to_bits())),
        );
    }

    #[test]
    fn depth1_bit_a_bit_contra_antiguo() {
        use crate::temporal_spectrum::{TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS};

        let bandas = [
            (TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS),
            (SPECTRUM_SCALES_MS[19], SPECTRUM_SCALES_MS[19]),
            (TAU_ANCHOR_SLOW_MS, TAU_ANCHOR_FAST_MS),
            (SPECTRUM_SCALES_MS[0], SPECTRUM_SCALES_MS[31]),
            (f64::NAN, TAU_ANCHOR_SLOW_MS),
        ];

        // 1. max_coins = 0 y max_coins = 1 (sin pares posibles y moneda fuera de rango).
        for max_c in [0usize, 1usize] {
            let uni = EspectralMultiactivo::new(max_c);
            for moneda in 0..=2 {
                for &(lo, hi) in &bandas {
                    assert_depth1_bits_eq(&uni, moneda, lo, hi);
                }
            }
        }

        // 2. Casos exactos: pares sin madurar, ic 0.0 y -0.0, empates de |ic| y dispersion cero/no finita.
        let mut exacto = EspectralMultiactivo::new(5);
        exacto.warm_start_par(0, 1, 18, 29, 1.0, 1.0, 0.99, 1.0);
        exacto.warm_start_par(0, 2, 18, 30, 1.0, 1.0, -0.0, 1.0);
        exacto.warm_start_par(0, 3, 19, 30, 1.0, 1.0, 0.0, 1.0);
        exacto.warm_start_par(1, 2, 18, 30, 1.0, 1.0, 0.0, 1.0);
        exacto.warm_start_par(1, 3, 19, 30, 1.0, 1.0, -0.0, 1.0);
        exacto.warm_start_par(0, 4, 18, 40, 0.0, 1.0, 0.5, 1.0);
        exacto.warm_start_par(0, 4, 19, 40, f64::MAX, f64::MAX, 0.5, 1.0);
        let (_, m0) = exacto.acople_banda_y_mejor(0, TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS);
        assert_eq!(
            m0.map(|(o, _, ic)| (o, ic.to_bits())),
            Some((2, (-0.0f64).to_bits())),
        );
        let (_, m1) = exacto.acople_banda_y_mejor(1, TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS);
        assert_eq!(
            m1.map(|(o, _, ic)| (o, ic.to_bits())),
            Some((2, 0.0f64.to_bits())),
        );
        for moneda in 0..=5 {
            for &(lo, hi) in &bandas {
                assert_depth1_bits_eq(&exacto, moneda, lo, hi);
            }
        }

        // Empates exactos de |ic| = 0.625 con signos opuestos en distintas escalas y pares.
        exacto.warm_start_par(0, 2, 20, 45, 1.0, 1.0, -0.625, 1.0);
        exacto.warm_start_par(0, 3, 20, 45, 1.0, 1.0, 0.625, 1.0);
        exacto.warm_start_par(0, 4, 21, 45, 1.0, 1.0, -0.625, 1.0);
        exacto.warm_start_par(1, 4, 20, 45, 1.0, 1.0, 0.625, 1.0);
        exacto.warm_start_par(2, 4, 21, 45, 1.0, 1.0, -0.625, 1.0);
        let (_, m0_tie) = exacto.acople_banda_y_mejor(0, TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS);
        assert_eq!(
            m0_tie.map(|(o, t, ic)| (o, t.to_bits(), ic.to_bits())),
            Some((2, SPECTRUM_SCALES_MS[20].to_bits(), (-0.625f64).to_bits())),
        );
        for moneda in 0..=5 {
            for &(lo, hi) in &bandas {
                assert_depth1_bits_eq(&exacto, moneda, lo, hi);
            }
        }

        // 3. Estados generados por LCG determinista para max_coins 1 y varios (1, 2, 4, 8, 12).
        let mut lcg = 0xD397_1B17_A001_2026u64;
        for max_c in [1usize, 2, 4, 8, 12] {
            let num_estados = if max_c <= 4 { 80 } else { 30 };
            for ronda in 0..num_estados {
                let madurez = match ronda & 3 {
                    0 => 0,
                    1 => 1,
                    2 => 10,
                    _ => 30,
                };
                let params = EspectralMultiactivoParams {
                    muestras_maduras: madurez,
                    ..EspectralMultiactivoParams::default()
                };
                let mut uni = EspectralMultiactivo::with_params(max_c, params);

                for a in 0..max_c {
                    for b in (a + 1)..max_c {
                        for k in 17..=23 {
                            let selector = lcg_sig(&mut lcg) & 7;
                            let n = if selector < 2 {
                                if madurez > 0 {
                                    lcg_sig(&mut lcg) % madurez
                                } else {
                                    0
                                }
                            } else {
                                madurez.saturating_add(lcg_sig(&mut lcg) & 63)
                            };
                            let (ea2, eb2, eab) = match selector {
                                2 => (1.0, 1.0, 0.0),
                                3 => (1.0, 1.0, -0.0),
                                4 | 5 => {
                                    let q = (lcg_sig(&mut lcg) & 7) as i32 - 3;
                                    let val = f64::from(q) * 0.25;
                                    (1.0, 1.0, val)
                                }
                                6 => (0.0, 1.0, 0.5),
                                _ => {
                                    let u_a =
                                        ((lcg_sig(&mut lcg) >> 11) as f64) / ((1u64 << 53) as f64);
                                    let u_b =
                                        ((lcg_sig(&mut lcg) >> 11) as f64) / ((1u64 << 53) as f64);
                                    let u_ab =
                                        ((lcg_sig(&mut lcg) >> 11) as f64) / ((1u64 << 53) as f64);
                                    (0.1 + u_a, 0.1 + u_b, (u_ab - 0.5) * 2.0)
                                }
                            };
                            uni.warm_start_par(a, b, k, n, ea2, eb2, eab, 1.0);
                        }
                    }
                }

                for moneda in 0..=max_c {
                    assert_depth1_bits_eq(&uni, moneda, TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS);
                    if (ronda & 7) == 0 {
                        for &(lo, hi) in &bandas {
                            assert_depth1_bits_eq(&uni, moneda, lo, hi);
                        }
                    }
                }
            }
        }

        // 4. Flujo por observar_maduracion con LCG determinista (series empatadas, 0.0/-0.0, pares inmaduros).
        let mut vivo = EspectralMultiactivo::new(6);
        let mut lcg_vivo = 0x5A17_C0DE_9988_7766u64;
        for step in 0..160u64 {
            let ts = (step + 1) * 60_000;
            for (k, &tau) in SPECTRUM_SCALES_MS.iter().enumerate().skip(18).take(5) {
                let r_compartido = if step == 0 {
                    -0.0
                } else {
                    match lcg_sig(&mut lcg_vivo) & 3 {
                        0 => 0.0,
                        1 => -0.0,
                        2 => 0.02,
                        _ => -0.02,
                    }
                };
                vivo.observar_maduracion(0, tau, k, ts, r_compartido);
                vivo.observar_maduracion(1, tau, k, ts, r_compartido);
                vivo.observar_maduracion(2, tau, k, ts, r_compartido);
                if step < 20 {
                    vivo.observar_maduracion(3, tau, k, ts, -r_compartido);
                }
                let r4 = if (lcg_sig(&mut lcg_vivo) & 1) == 0 {
                    0.015
                } else {
                    -0.015
                };
                vivo.observar_maduracion(4, tau, k, ts, r4);
            }
            if matches!(step, 0 | 28 | 29 | 30 | 59 | 119 | 159) {
                for moneda in 0..=6 {
                    assert_depth1_bits_eq(&vivo, moneda, TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS);
                }
            }
        }
    }
}

#[cfg(test)]
mod qo_613_tests {
    use super::*;

    #[test]
    fn qo_613_coherencia_media_con_todas_solo_cuenta_maduras() {
        let mut uni = EspectralMultiactivo::new(4);
        let tau = 1000.0;
        // Pares (0,1) y (0,2) maduros con la misma serie (ic→1); (0,3) sin
        // madurar. La media de 0 contra todas debe promediar SOLO las maduras.
        // Serie determinista alternante (r_i = ±a): ra y rb idénticos ⇒ ic=1.
        // #665: la ruta del veto exige además capital Ville de FAMILIA
        // (2175 celdas ⇒ umbral 43500 ⇒ 113 aciertos únicos con λ=0.10).
        for i in 0..120u64 {
            let ts = (i + 1) * 1000;
            let r = if i % 2 == 0 { 0.02 } else { -0.02 };
            uni.observar_maduracion(0, tau, 19, ts, r);
            uni.observar_maduracion(1, tau, 19, ts, r);
            uni.observar_maduracion(2, tau, 19, ts, r);
        }
        let media = uni.coherencia_media_con_todas(0, 19).expect("2 pares maduros");
        assert!(media > 0.9, "misma serie ⇒ media alta: {}", media);
        // La moneda 3 sin datos no aporta — el promedio no se diluye.
        assert!(media <= 1.0);
        // Escala sin evidencia en ninguna ⇒ None.
        assert_eq!(uni.coherencia_media_con_todas(0, 5), None);
    }
}

#[cfg(test)]
mod qo_665_tests {
    use super::*;

    /// #665 (F2-B8): el IC cruZado del VETO exige significancia Ville de
    /// familia — 40 muestras perfectamente correlacionadas NO bastan
    /// (capital 1.1^40≈45 < 43500); 113 sí. La telemetría pura
    /// (`coherencia_par`) sigue sin gate.
    #[test]
    fn qo_665_ic_veto_exige_capital_de_familia() {
        let mut uni = EspectralMultiactivo::new(4);
        let tau = 1000.0;
        let feed = |uni: &mut EspectralMultiactivo, rango: std::ops::Range<u64>| {
            for i in rango {
                let ts = (i + 1) * 1000;
                let r = if i % 2 == 0 { 0.02 } else { -0.02 };
                uni.observar_maduracion(0, tau, 19, ts, r);
                uni.observar_maduracion(1, tau, 19, ts, r);
            }
        };
        feed(&mut uni, 0..40);
        assert_eq!(uni.muestras_par(0, 1, 19), Some(40));
        assert!(uni.coherencia_par(0, 1, 19).is_some(), "telemetria pura sin gate");
        assert_eq!(uni.coherencia_par_veto(0, 1, 19), None, "40 perfectas no cruzan familia");
        // Repetir el prefijo no aporta otras 40 muestras.
        feed(&mut uni, 0..110);
        assert_eq!(uni.muestras_par(0, 1, 19), Some(110));
        assert_eq!(uni.coherencia_par_veto(0, 1, 19), None, "110 únicas no cruzan familia");
        feed(&mut uni, 110..112);
        assert_eq!(uni.muestras_par(0, 1, 19), Some(112));
        assert_eq!(uni.coherencia_par_veto(0, 1, 19), None, "1.1^112 < 43500");
        feed(&mut uni, 112..113);
        assert_eq!(uni.muestras_par(0, 1, 19), Some(113));
        assert!(uni.coherencia_par_veto(0, 1, 19).is_some(), "113 únicas cruzan (1.1^113 > 43500)");
    }

    /// #665: ruido independiente — el IC puro puede flotar, el gate del
    /// veto NUNCA abre aunque n≫30 (la patología que #663 cerró en τ*).
    #[test]
    fn qo_665_ruido_no_abre_el_veto() {
        let mut uni = EspectralMultiactivo::new(4);
        let tau = 1000.0;
        let mut lcg = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..600u64 {
            let ts = (i + 1) * 1000;
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let ra = if (lcg >> 63) & 1 == 0 { 0.02 } else { -0.02 };
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let rb = if (lcg >> 63) & 1 == 0 { 0.02 } else { -0.02 };
            uni.observar_maduracion(0, tau, 19, ts, ra);
            uni.observar_maduracion(1, tau, 19, ts, rb);
        }
        // La telemetría puede madurar; el veto NO declara acoplamiento.
        assert_eq!(
            uni.coherencia_par_veto(0, 1, 19),
            None,
            "600 muestras de ruido independiente no abren el veto de familia"
        );
    }
}

#[cfg(test)]
#[path = "espectral_zero_replay_contract.rs"]
mod zero_replay_contract;
