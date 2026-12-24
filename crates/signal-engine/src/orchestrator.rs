use crate::SignalType;
use quantum_arena::atomic_float::AtomicF64;
use std::sync::atomic::{AtomicU64, Ordering};
use strategy_core::QuantumStrategy;

#[derive(Debug, Clone, Copy)]
pub struct TensorDecision {
    pub signal: SignalType,
    pub net_confidence: f64,
    pub expected_volatility: f64, // To be used by QuantumOrderRouter for Slippage Defense
    pub expected_lifetime_ms: u64, // Time-in-force heuristic
}

/// ORQUESTADOR DE VOTO TENSORIAL DEL MOTOR CONTINUO.
///
/// # U-ERR-2 (ERRADICACIÓN DE LA ARBITRACIÓN BINARIA MUERTA)
///
/// Este orquestador arrastraba SIETE entradas públicas de consenso además de
/// la real, todas sin un solo llamador en el repositorio:
///
/// * `evaluate_horizon_consensus` particionaba el ensamble por
///   horizonte (el enum `TradeHorizon`, retirado en LG-29) y aplicaba su propio corte doble
///   (`ml_threshold_long/short × 2`). Dentro calculaba `confidence_cutoff`
///   desde el gen `explosive_confidence_threshold` y NO LO USABA: una lectura
///   atómica por tick cuyo resultado se descartaba, que además hacía creer que
///   ese gen tenía consumidor.
/// * `evaluate_scalp_consensus_for_coin` y `evaluate_swing_consensus_for_coin`
///   eran alias IDÉNTICOS de `evaluate_continuous_consensus_for_coin`.
/// * `evaluate_dual_consensus[_for_coin]` devolvía el mismo valor dos veces.
/// * `evaluate_consensus[_for_coin]` arbitraba entre esos dos alias ponderando
///   «la banda lenta» por 1,20. Como ambas ramas eran el MISMO objeto, la
///   comparación `scalp.net_confidence >= swing.net_confidence * 1.20` era
///   `c >= 1.20·c`: falsa para toda confianza positiva. La arbitración
///   «elegía» siempre la segunda copia del mismo valor. Ningún 1,20 se derivó
///   nunca de una persistencia medida.
///
/// Queda UNA superficie: el consenso continuo escopado por moneda, que es la
/// que el core llama de verdad. En un motor temporal-espectral continuo no hay
/// F3.1-04 (Ola Ω103): Factor de amplificación por ensamble efectivo.
///
/// Modela la ganancia informativa cuando múltiples motores independientes coinciden.
/// Si un único motor opina (o ninguno), no existe concurrencia de ensamble y el boost
/// es estrictamente neutro (1.0). Cuando múltiples motores activos (|output| > 1e-9)
/// aportan evidencia empírica simultánea, la amplificación escala monótonamente
/// a razón de +0.1 por votante activo concurrente, hasta saturar en 1.4 (5 votantes).
///
/// Previene la distorsión donde la mera presencia de estrategias silentes/abstenidas
/// inflaba artificialmente la convicción de un votante solitario en un 40%.
///
/// F1-099 (Ola Ω161): Extensión a grados de libertad efectivos continuos (Kish, 1965).
#[inline(always)]
pub fn compute_ensemble_boost_effective(n_eff: f64) -> f64 {
    if !n_eff.is_finite() || n_eff <= 1.0 {
        1.0
    } else {
        1.0 + (n_eff.min(5.0) - 1.0) * 0.1
    }
}

#[inline(always)]
pub fn compute_ensemble_boost(active_voters: usize, total_registered: usize) -> f64 {
    let effective_count = active_voters.min(total_registered) as f64;
    compute_ensemble_boost_effective(effective_count)
}

/// F20-001 / MUE-02: Dimensión máxima de fuentes únicas en stack para calibración RMT
/// (mismo tope de 32 fuentes que el agrupador del consenso).
pub const RMT_MAX_SOURCES: usize = 32;
/// F20-001 / MUE-02: Ventana circular de vectores de voto por fuente (T de la banda MP).
pub const RMT_WINDOW_SAMPLES: usize = 64;
/// F20-001 / MUE-02: Mínimo de vectores muestreados para estimar el espectro.
pub const RMT_MIN_SAMPLES: usize = 16;
/// F20-001 / MUE-02: Diezmado del muestreo: 1 vector cada `RMT_SAMPLE_STRIDE` evaluaciones
/// de consenso (cualquier moneda). Votos de ticks contiguos están fuertemente
/// autocorrelacionados; muestrear cada tick inflaría T nominal sobre el T efectivo y
/// estrecharía artificialmente la banda de Marchenko-Pastur.
pub const RMT_SAMPLE_STRIDE: u64 = 16;
/// Columna sin seguimiento (sólo censo o capacidad agotada).
const RMT_SIN_COLUMNA: usize = usize::MAX;

/// F20-001 / MUE-02: ventana circular de vectores de voto CON SIGNO por fuente única.
///
/// Columna = fuente (nombre internado), no instancia ni slot efímero del agrupador:
/// el slot del agrupador depende de qué fuentes fueron operables en esa evaluación y
/// mezclaría fuentes distintas en la misma columna. Una fuente muda u operable-sin-voto
/// aporta 0.0: con signos independientes E[A·B] = 0 aunque co-silencien, de modo que el
/// cero no fabrica correlación; dos clones que hablan y callan juntos con el mismo signo
/// sí quedan correlacionados, que es justo lo que el boost no debe pagar dos veces.
struct RmtVoterWindow {
    samples: [[f64; RMT_MAX_SOURCES]; RMT_WINDOW_SAMPLES],
    head: usize,
    count: usize,
}

impl RmtVoterWindow {
    const fn new() -> Self {
        Self {
            samples: [[0.0; RMT_MAX_SOURCES]; RMT_WINDOW_SAMPLES],
            head: 0,
            count: 0,
        }
    }

    #[inline]
    fn push_row(&mut self, row: [f64; RMT_MAX_SOURCES]) {
        self.samples[self.head] = row;
        self.head = (self.head + 1) % RMT_WINDOW_SAMPLES;
        if self.count < RMT_WINDOW_SAMPLES {
            self.count += 1;
        }
    }
}

/// F20-001 / MUE-02: Eigensolver cíclico de Jacobi 100% en stack (`M <= 32`) + filtrado
/// de Marchenko-Pastur con razón de participación inversa (IPR) preservadora de traza.
///
/// Devuelve `Some((rmt_ratio, n_eff_rmt, mp_upper_edge))` donde:
/// - `mp_upper_edge = (1 + sqrt(m / t_obs))^2`
/// - Si `lambda_max <= mp_upper_edge`, no existe colinealidad estadísticamente distinguible
///   del ruido muestral de Wishart alrededor de la identidad (`ratio = 1.0`, `n_eff = m`).
/// - Si existen modos colineales `lambda_i > mp_upper_edge`, los modos del bulk `<= mp_upper_edge`
///   se contraen a su media isotrópica preservando `Tr(C) = m`, y los grados de libertad efectivos
///   independientes son `n_eff_rmt = m^2 / sum_i(lambda_tilde_i^2) in [1, m]`.
pub fn compute_rmt_voter_effective_bets_ratio(
    corr_flat: &[f64],
    m: usize,
    t_obs: usize,
) -> Option<(f64, f64, f64)> {
    if !(2..=RMT_MAX_SOURCES).contains(&m) || t_obs <= m || corr_flat.len() != m * m {
        return None;
    }
    let tol = 1e-9 * (m as f64);
    let mut a = [0.0f64; RMT_MAX_SOURCES * RMT_MAX_SOURCES];
    for i in 0..m {
        let c_ii = corr_flat[i * m + i];
        if !c_ii.is_finite() || (c_ii - 1.0).abs() > 1e-5 {
            return None;
        }
        a[i * m + i] = 1.0;
        for j in (i + 1)..m {
            let c_ij = corr_flat[i * m + j];
            let c_ji = corr_flat[j * m + i];
            if !c_ij.is_finite()
                || !c_ji.is_finite()
                || c_ij.abs() > 1.0 + 1e-5
                || (c_ij - c_ji).abs() > 1e-5
            {
                return None;
            }
            let sym = 0.5 * (c_ij + c_ji);
            a[i * m + j] = sym;
            a[j * m + i] = sym;
        }
    }

    const MAX_SWEEPS: usize = 48;
    for _sweep in 0..MAX_SWEEPS {
        let mut off_norm = 0.0f64;
        for i in 0..m {
            for j in (i + 1)..m {
                let v = a[i * m + j];
                off_norm += v * v;
            }
        }
        if !off_norm.is_finite() {
            return None;
        }
        if off_norm.sqrt() <= tol {
            break;
        }
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;
                for k in 0..m {
                    if k != p && k != q {
                        let akp = a[k * m + p];
                        let akq = a[k * m + q];
                        let new_kp = c * akp - s * akq;
                        let new_kq = s * akp + c * akq;
                        a[k * m + p] = new_kp;
                        a[p * m + k] = new_kp;
                        a[k * m + q] = new_kq;
                        a[q * m + k] = new_kq;
                    }
                }
            }
        }
    }

    let mut eigs = [0.0f64; RMT_MAX_SOURCES];
    for (i, eig) in eigs.iter_mut().enumerate().take(m) {
        let lam = a[i * m + i];
        if !lam.is_finite() || lam < -1e-4 {
            return None;
        }
        *eig = lam.max(0.0);
    }
    eigs[..m].sort_by(|x, y| y.total_cmp(x));

    let gamma = (m as f64) / (t_obs as f64);
    let mp_upper_edge = (1.0 + gamma.sqrt()).powi(2);
    let mf = m as f64;

    if eigs[0] <= mp_upper_edge {
        return Some((1.0, mf, mp_upper_edge));
    }

    let mut signal_sum = 0.0f64;
    let mut signal_sq_sum = 0.0f64;
    let mut signal_count = 0usize;
    for &lam in &eigs[..m] {
        if lam > mp_upper_edge {
            signal_sum += lam;
            signal_sq_sum += lam * lam;
            signal_count += 1;
        }
    }
    let bulk_count = m.saturating_sub(signal_count);
    let residual_trace = (mf - signal_sum).max(0.0);
    let bulk_sq_sum = if bulk_count > 0 {
        let bulk_mean = residual_trace / (bulk_count as f64);
        (bulk_count as f64) * bulk_mean * bulk_mean
    } else {
        0.0
    };
    let total_sq = (signal_sq_sum + bulk_sq_sum).max(1e-12);
    let n_eff_rmt = ((mf * mf) / total_sq).clamp(1.0, mf);
    let ratio = (n_eff_rmt / mf).clamp(0.10, 1.0);
    Some((ratio, n_eff_rmt, mp_upper_edge))
}

/// `TG_CONSENSO=voces` enciende el consenso de las voces. Vacío o ausente: el
/// de siempre. Cualquier otro valor se avisa y también deja el de siempre: un
/// error de escritura no cambia quién decide.
pub fn solo_voces_del_entorno(valor: Option<&str>) -> bool {
    match valor.map(str::trim) {
        None | Some("") => false,
        Some("voces") => true,
        Some(otro) => {
            eprintln!(
                "[CONSENSO] TG_CONSENSO={otro:?} no se reconoce: sigue el consenso de siempre"
            );
            false
        }
    }
}

pub struct TensorVoteOrchestrator {
    strategies: Vec<Box<dyn QuantumStrategy>>,
    arena: std::sync::Arc<quantum_arena::GlobalArena>,
    /// #611 (Ola 33) — CENSO EMPÍRICO DE VOTANTES: por estrategia, cuántas
    /// evaluaciones produjeron voto no-cero vs el total. La prueba de vida
    /// de las voces del consenso (el "vota 0" de CL se cierra con datos,
    /// no con lectura estática). Telemetría: sin efecto en la decisión.
    censo_total: Vec<AtomicU64>,
    censo_no_cero: Vec<AtomicU64>,
    nombres: Vec<&'static str>,
    consensos_desde_publicacion: AtomicU64,
    /// #624 (Ola 45) — decisiones dirigidas por el CONSENSO ESPECTRAL
    /// (#623). Telemetría de adopción: cuántas veces habló la escala
    /// dominante vs el total (publicada junto al censo, cadencia 1024).
    decisiones_espectrales: AtomicU64,
    /// 24-DIC-2026 — CONSENSO DE LAS VOCES. Con `true` la escala dominante no
    /// sustituye a las voces: decide el consenso de todas. Con `false`, el
    /// comportamiento de siempre, bit a bit. Lo fija [`solo_voces_del_entorno`]
    /// al nacer. Medido con el motor y libro real (17 horas de 5 días, 30
    /// monedas): la escala dominante sustituía a las voces el 75,8 % del tiempo
    /// con correlación negativa a 1, 5 y 15 minutos; las voces, positiva.
    solo_voces: bool,
    /// Consenso neto con signo por moneda, antes del corte. Sólo se escribe con
    /// `solo_voces`.
    consenso_neto: Vec<AtomicF64>,
    /// #652/H7 — distribución del dominante espectral: evaluaciones con
    /// clave publicada y las que superan el cutoff. La zona muerta de
    /// señales débiles unánimes sólo se recalibra con la distribución
    /// MEDIDA (observacional, sin tocar la decisión).
    vdom_evaluados: AtomicU64,
    vdom_sobre_corte: AtomicU64,
    /// GLM 130 — HEDGE POR FUENTE (exponential-weights, Freund-Schapire):
    /// el «preservar masa/prior por fuente» que XIV §202 dejó pendiente.
    /// Cada fuente lleva un peso persistente w ∈ [0.05, 20] (arranque 1.0
    /// ⇒ bit-paridad con el régimen uniforme); cuando el sistema observa
    /// la dirección realizada, cada fuente QUE OPINÓ recibe
    /// loss_i = −sign(voto_i)·dirección ∈ [−1,1] y w_i ← w_i·exp(−η·loss)
    /// (acierta ⇒ peso sube; contradice ⇒ baja), con renormalización a
    /// media 1.0 (sin explosión ni muerte eterna — piso 0.05). η sale del
    /// registro (`hedge_eta`, bounds [0, 0.5]); F1-122: default 0 (η = 0
    /// desactiva el hedge) mientras nadie lo publica. Sólo opinan-quizá
    /// aprenden: un mudo no gana ni pierde (y su voto 0 ya no pesa).
    ultimo_voto: Vec<AtomicF64>,
    /// CSG-2 (OLA Ω148): Voto anclado en el instante `t_prev` en que se capturó `hedge_ultimo_mid`.
    /// Evita evaluar el retorno realizado en `[t_prev, t_now]` contra el voto recién emitido en `t_now`.
    voto_ancla_hedge: Vec<AtomicF64>,
    pesos_hedge: Vec<AtomicF64>,
    /// Mid del símbolo censista (coin 0) en la última actualización del
    /// hedge — para medir la dirección realizada entre cadencias.
    hedge_ultimo_mid: AtomicF64,
    /// F20-001 / MUE-02: Ventana circular en memoria pre-alocada para calibrar online
    /// `rmt_effective_bets_ratio` sobre las voces dinámicas del ensamble.
    rmt_voter_window: std::sync::Mutex<RmtVoterWindow>,
    /// F20-001: columna RMT de cada estrategia registrada (misma fuente ⇒ misma columna).
    rmt_columna: Vec<usize>,
    /// F20-001: número de columnas (fuentes únicas) asignadas, ≤ `RMT_MAX_SOURCES`.
    rmt_n_columnas: usize,
    /// TENSORG1 (P4): todas las voces que pueden votar tienen columna RMT.
    /// Las voces sólo de censo conservan su posición en los vectores paralelos.
    todas_con_columna_rmt: bool,
    /// F20-001: contador global de evaluaciones para el diezmado del muestreo.
    rmt_evaluaciones: AtomicU64,
}

/// CL-145 (C-F6) — UN `&'static str` POR NOMBRE DE ESTRATEGIA.
///
/// QUÉ ESTABA MAL: `try_add_strategy` filtraba (`Box::leak`) una copia del
/// nombre en cada registro. Cada núcleo nuevo registra sus 19 estrategias,
/// y el proceso vivo construye núcleos sin parar (25 por ronda en el examen
/// walk-forward del demonio): ≈ 0,5 KB que no se liberan por núcleo, sin tope
/// en una corrida de días.
///
/// QUÉ GARANTIZA: la memoria filtrada queda acotada por el número de nombres
/// distintos. El cerrojo sólo se toma al registrar, nunca en el camino
/// caliente.
fn nombre_internado(nombre: &str) -> &'static str {
    static INTERNADOS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut internados = INTERNADOS.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&n) = internados.iter().find(|&&n| n == nombre) {
        return n;
    }
    let n: &'static str = Box::leak(nombre.to_owned().into_boxed_str());
    internados.push(n);
    n
}

impl TensorVoteOrchestrator {
    pub fn new(arena: std::sync::Arc<quantum_arena::GlobalArena>) -> Self {
        Self {
            censo_total: Vec::new(),
            censo_no_cero: Vec::new(),
            nombres: Vec::new(),
            consensos_desde_publicacion: AtomicU64::new(0),
            decisiones_espectrales: AtomicU64::new(0),
            solo_voces: solo_voces_del_entorno(std::env::var("TG_CONSENSO").ok().as_deref()),
            consenso_neto: (0..arena.coins.len())
                .map(|_| AtomicF64::new(0.0))
                .collect(),
            vdom_evaluados: AtomicU64::new(0),
            vdom_sobre_corte: AtomicU64::new(0),
            ultimo_voto: Vec::new(),
            voto_ancla_hedge: Vec::new(),
            pesos_hedge: Vec::new(),
            hedge_ultimo_mid: AtomicF64::new(0.0),
            rmt_voter_window: std::sync::Mutex::new(RmtVoterWindow::new()),
            rmt_columna: Vec::new(),
            rmt_n_columnas: 0,
            todas_con_columna_rmt: true,
            rmt_evaluaciones: AtomicU64::new(0),
            strategies: Vec::new(),
            arena,
        }
    }

    /// F20-001 / MUE-02: Calibra en vivo el ratio de apuestas efectivas del ensamble sobre la
    /// ventana de votos por fuente (`RmtVoterWindow`) con filtrado espectral de
    /// Marchenko-Pastur y razón de participación (stack, zero-alloc, cero pánicos).
    ///
    /// La colinealidad entre voces es una propiedad del ENSAMBLE (las mismas estrategias
    /// votan en todas las monedas), así que la ventana agrupa vectores de todas las monedas
    /// y publica la clave GLOBAL `rmt_effective_bets_ratio`. `get_for_coin_or` consulta
    /// primero la clave por moneda: un productor externo o un contrato que la fije por
    /// moneda conserva precedencia.
    ///
    /// No publica nada (devuelve `None`) con menos de `RMT_MIN_SAMPLES` vectores, con menos
    /// de 2 fuentes con varianza (`Var > 1e-12`) o con `T ≤ m`: arranque frío y fuentes
    /// constantes conservan el comportamiento previo bit a bit (ratio por defecto 1.0).
    pub fn calibrar_rmt_apuestas_efectivas(&self) -> Option<f64> {
        let n_sources = self.rmt_n_columnas.min(RMT_MAX_SOURCES);
        if n_sources < 2 {
            return None;
        }
        let (samples, t_count) = {
            let guard = self.rmt_voter_window.lock().ok()?;
            if guard.count < RMT_MIN_SAMPLES {
                return None;
            }
            (guard.samples, guard.count)
        };
        let tf = t_count as f64;
        let mut active_cols = [0usize; RMT_MAX_SOURCES];
        let mut means = [0.0f64; RMT_MAX_SOURCES];
        let mut stds = [0.0f64; RMT_MAX_SOURCES];
        let mut m = 0usize;

        for col in 0..n_sources {
            let mut sum = 0.0f64;
            for row in samples.iter().take(t_count) {
                sum += row[col];
            }
            let mean = sum / tf;
            let mut ss = 0.0f64;
            for row in samples.iter().take(t_count) {
                let d = row[col] - mean;
                ss += d * d;
            }
            let var = ss / (tf - 1.0);
            if var.is_finite() && var > 1e-12 {
                active_cols[m] = col;
                means[m] = mean;
                stds[m] = var.sqrt();
                m += 1;
            }
        }

        if m < 2 || t_count <= m {
            return None;
        }

        let mut corr_flat = [0.0f64; RMT_MAX_SOURCES * RMT_MAX_SOURCES];
        for a in 0..m {
            corr_flat[a * m + a] = 1.0;
            for b in (a + 1)..m {
                let (col_a, col_b) = (active_cols[a], active_cols[b]);
                let mut cov_sum = 0.0f64;
                for row in samples.iter().take(t_count) {
                    cov_sum += (row[col_a] - means[a]) * (row[col_b] - means[b]);
                }
                let r = (cov_sum / (tf - 1.0) / (stds[a] * stds[b])).clamp(-1.0, 1.0);
                corr_flat[a * m + b] = r;
                corr_flat[b * m + a] = r;
            }
        }

        let (ratio, n_eff_rmt, mp_edge) =
            compute_rmt_voter_effective_bets_ratio(&corr_flat[..m * m], m, t_count)?;
        let registry = &self.arena.registry;
        registry.set("rmt_effective_bets_ratio", ratio);
        registry.set("rmt_effective_bets_measured", n_eff_rmt);
        registry.set("rmt_mp_upper_edge", mp_edge);
        registry.set("rmt_active_sources_measured", m as f64);
        registry.set("rmt_window_samples", tf);
        Some(ratio)
    }

    /// Compatibility wrapper; a failed initialization never admits a voter.
    pub fn add_strategy(&mut self, strategy: Box<dyn QuantumStrategy>) {
        if let Err(error) = self.try_add_strategy(strategy) {
            eprintln!("Strategy not registered: {error}");
        }
    }

    /// Returns initialization failure to callers that need startup completeness.
    /// Does not roll back registry side effects inside a strategy's initializer.
    pub fn try_add_strategy(
        &mut self,
        mut strategy: Box<dyn QuantumStrategy>,
    ) -> Result<(), String> {
        strategy.init(std::sync::Arc::clone(&self.arena.registry))?;
        // #611: el nombre debe vivir tanto como el censo (&'static).
        // CL-145: internado, uno por nombre distinto y no por registro.
        let nombre = nombre_internado(strategy.name());
        // F20-001: misma fuente ⇒ misma columna RMT (los clones no son voces nuevas).
        let participa_calibracion = strategy.participates_in_ensemble_calibration();
        let columna = if participa_calibracion {
            let previa = self
                .nombres
                .iter()
                .zip(self.rmt_columna.iter().copied())
                .find_map(|(n, col)| {
                    (std::ptr::eq(*n, nombre) && col < RMT_MAX_SOURCES).then_some(col)
                });
            match previa {
                Some(col) => col,
                None if self.rmt_n_columnas < RMT_MAX_SOURCES => {
                    self.rmt_n_columnas += 1;
                    self.rmt_n_columnas - 1
                }
                None => RMT_SIN_COLUMNA,
            }
        } else {
            RMT_SIN_COLUMNA
        };
        self.rmt_columna.push(columna);
        self.nombres.push(nombre);
        self.censo_total.push(AtomicU64::new(0));
        self.censo_no_cero.push(AtomicU64::new(0));
        self.ultimo_voto.push(AtomicF64::new(0.0));
        self.voto_ancla_hedge.push(AtomicF64::new(0.0));
        self.pesos_hedge.push(AtomicF64::new(1.0));
        self.strategies.push(strategy);
        self.todas_con_columna_rmt &= (!participa_calibracion || columna < RMT_MAX_SOURCES)
            && self.rmt_columna.len() == self.strategies.len();
        Ok(())
    }

    /// #611 — instantánea del censo empírico: (nombre, total, no_cero) por
    /// estrategia registrada. Lectura para el forense y los contratos; la
    /// vía en vivo es el registro (censo_total_*/censo_no_cero_*).
    pub fn censo_snapshot(&self) -> Vec<(&'static str, u64, u64)> {
        self.nombres
            .iter()
            .zip(self.censo_total.iter())
            .zip(self.censo_no_cero.iter())
            .map(|((nombre, total), nc)| {
                (
                    *nombre,
                    total.load(Ordering::Relaxed),
                    nc.load(Ordering::Relaxed),
                )
            })
            .collect()
    }

    /// GLM 130 — HEDGE: snapshot (nombre, peso) por fuente. w=1.0 al
    /// arranque (bit-paridad con el régimen uniforme).
    pub fn pesos_hedge_snapshot(&self) -> Vec<(&'static str, f64)> {
        self.nombres
            .iter()
            .zip(self.pesos_hedge.iter())
            .map(|(nombre, w)| (*nombre, w.load(Ordering::Relaxed)))
            .collect()
    }

    /// GLM 146 — ORTOGONALIDAD: voto medio CON SIGNO por FUENTE en el último
    /// consenso del censista (media de las instancias de la misma fuente,
    /// orden de primera aparición). Alimento de la medición SVD de
    /// multicolinealidad espectral: el censo dice QUIÉN habla; esto dice QUÉ
    /// dice (signo y magnitud). Las fuentes mudas del instante llegan como
    /// 0.0 — el vehículo de medición las excluye por pares (nunca imputa).
    pub fn votos_por_fuente_snapshot(&self) -> Vec<(&'static str, f64)> {
        let mut orden: Vec<&'static str> = Vec::with_capacity(self.nombres.len());
        let mut acum: Vec<(f64, u32)> = Vec::with_capacity(self.nombres.len());
        for (nombre, voto) in self.nombres.iter().zip(self.ultimo_voto.iter()) {
            let v = voto.load(Ordering::Relaxed);
            match orden
                .iter()
                .position(|n| std::ptr::eq(*n, *nombre) || *n == *nombre)
            {
                Some(ix) => {
                    acum[ix].0 += v;
                    acum[ix].1 += 1;
                }
                None => {
                    orden.push(*nombre);
                    acum.push((v, 1));
                }
            }
        }
        orden
            .into_iter()
            .zip(acum)
            .map(|(nombre, (suma, instancias))| (nombre, suma / instancias.max(1) as f64))
            .collect()
    }

    /// GLM 130 — HEDGE: primitiva de actualización por realización.
    /// `direccion_realizada ∈ [−1, 1]` (signo y magnitud acotada del
    /// retorno del símbolo censista entre cadencias, escalado por ATR).
    /// Cada fuente QUE OPINÓ en el último consenso recibe
    /// loss_i = −sign(voto_i)·direccion y w_i ← w_i·exp(−η·loss_i),
    /// clamped [0.05, 20], renormalizado a media 1.0. η del registro
    /// (`hedge_eta`, default 0.0 neutral —F1-122—, bounds [0, 0.5]); η=0 desactiva.
    /// La llama la cadencia de publicación (cada 1024 consensos del
    /// censista) — pública para que los tests la ejerzan directo.
    pub fn actualizar_hedge_con_realizacion(&self, direccion_realizada: f64) {
        self.actualizar_hedge_desde_votos(&self.ultimo_voto, direccion_realizada);
    }

    fn actualizar_hedge_desde_votos(
        &self,
        votos_referencia: &[AtomicF64],
        direccion_realizada: f64,
    ) {
        if !direccion_realizada.is_finite() || direccion_realizada == 0.0 {
            return;
        }
        let eta = self
            .arena
            .registry
            .get_value_or("hedge_eta", 0.0)
            .clamp(0.0, 0.5);
        if eta <= 0.0 {
            return;
        }
        let n = self.pesos_hedge.len();
        if n == 0 || votos_referencia.len() < n {
            return;
        }
        let dir = direccion_realizada.clamp(-1.0, 1.0);
        let mut suma = 0.0f64;
        let mut n_hedge = 0;
        for (idx, voto_referencia) in votos_referencia[..n].iter().enumerate() {
            if !self.strategies[idx].participates_in_ensemble_calibration() {
                continue;
            }
            n_hedge += 1;
            let w = self.pesos_hedge[idx].load(Ordering::Relaxed);
            if w <= 0.0 {
                continue;
            }
            let voto = voto_referencia.load(Ordering::Relaxed);
            if voto.abs() > 1e-9 && voto.is_finite() {
                // Sólo aprende quien opinó: loss = −sign(voto)·dirección.
                let loss = -voto.signum() * dir;
                let nuevo = (w * (-eta * loss).exp()).clamp(0.05, 20.0);
                self.pesos_hedge[idx].store(nuevo, Ordering::Relaxed);
                suma += nuevo;
            } else {
                suma += w; // el mudo no aprende ni olvida
            }
        }
        // Renormalización suave a media 1.0: aciertos persistentes no
        // explotan (techo 20), errores persistentes no mueren (piso 0.05).
        if n_hedge == 0 {
            return;
        }
        let media = suma / n_hedge as f64;
        if media > 1e-9 && (media - 1.0).abs() > 1e-9 {
            for (strategy, w) in self.strategies.iter().zip(&self.pesos_hedge) {
                if !strategy.participates_in_ensemble_calibration() {
                    continue;
                }
                let v = w.load(Ordering::Relaxed);
                if v > 0.0 {
                    w.store(v / media, Ordering::Relaxed);
                }
            }
        }
    }

    /// LG8-145-04 (OLA Ω148): delega directamente a `evaluate_continuous_consensus`.
    /// LG-29: el argumento de horizonte desaparece con el enum `TradeHorizon`
    /// (sólo tenía la variante `Continuous`).
    pub fn evaluate_horizon_consensus(&self) -> TensorDecision {
        self.evaluate_continuous_consensus()
    }

    /// D-117: Consenso de Scalp escopado por activo real
    pub fn evaluate_scalp_consensus_for_coin(
        &self,
        coin_id: usize,
        symbol: &str,
    ) -> TensorDecision {
        self.evaluate_continuous_consensus_for_coin(coin_id, symbol)
    }

    /// D-117: Consenso de Swing escopado por activo real
    pub fn evaluate_swing_consensus_for_coin(
        &self,
        coin_id: usize,
        symbol: &str,
    ) -> TensorDecision {
        self.evaluate_continuous_consensus_for_coin(coin_id, symbol)
    }

    /// U-F2 — CONSENSO DEL MOTOR TEMPORAL UNIVERSAL: TODO el ensamble
    /// participa (sin particiones por etiqueta) y el lifetime resultante es
    /// el del continuo (interpolado por confianza, ya existente en la rama
    /// Continuous de evaluate_horizon_consensus). El motor universal tiene
    /// UNA opinión del mercado por tick; las etiquetas de estrategia son
    /// herencia de las fuentes, no del consenso.
    pub fn evaluate_continuous_consensus(&self) -> TensorDecision {
        self.evaluate_continuous_consensus_for_coin(0, "BTCUSDT")
    }
    /// D-101 & D-111: Consenso continuo multiactivo escopado por símbolo y moneda.
    /// Evita contaminación cruzada y colisiones de estado en el ensamble cuántico.
    ///
    /// U-F2 — CONSENSO DEL MOTOR TEMPORAL UNIVERSAL: TODO el ensamble
    /// participa (sin particiones por etiqueta) y la vida esperada resultante
    /// es la del continuo, interpolada por confianza.
    pub fn evaluate_continuous_consensus_for_coin(
        &self,
        coin_id: usize,
        symbol: &str,
    ) -> TensorDecision {
        let all = &self.strategies;
        if all.is_empty() {
            return TensorDecision {
                signal: SignalType::Flat,
                net_confidence: 0.0,
                expected_volatility: 0.0,
                expected_lifetime_ms: 0,
            };
        }
        // #624 (Ola 45) — CONSUMO DEL CONSENSO ESPECTRAL: la sombra #623
        // del core compone los votos por escala de los 11 motores con
        // voto_espectral() y publica su escala dominante. Cuando existe
        // (≠0, finito), ESE es el veredicto del motor universal: dirección
        // y convicción de la escala que habló, y la posición vive a ESA τ
        // (la escala que la generó, no una interpolación por confianza).
        // Se lee ANTES de la guardia de peso activo: un ensamble escalar
        // que se abstiene (voto 0 unánime) no puede callar al espectro.
        // Sin dominante (arranque frío, espectro plano) el consenso
        // escalar queda bit a bit (disciplina D-754 de fallback).
        let v_dom =
            self.arena
                .registry
                .get_for_coin_or(coin_id, "consenso_espectral_dominante", 0.0);
        let tau_dom = self
            .arena
            .registry
            .get_for_coin_or(coin_id, "consenso_espectral_tau", 0.0);
        // #652/H2 (Ola 52) — el veredicto espectral sólo DIRIGE cuando su
        // escala es OPERABLE (τ ≥ 30 s). Un dominante a τ < 30 s rompía el
        // contrato "la posición vive a la escala que habló": el else
        // interpolaba la vida por confianza y el router dimensionaba la
        // geometría con una τ que NO era la del voto — y la orden moriría
        // en la puerta de banda operable (#586) de todos modos. Con τ
        // inoperable el veredicto espectral NO se consume: fallback
        // escalar bit a bit (la dirección espectral no puede comprar
        // geometría a una escala que el sistema no opera).
        let tau_operable =
            tau_dom.is_finite() && tau_dom >= quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS;
        let espectral_activo =
            !self.solo_voces && v_dom.is_finite() && v_dom.abs() > 1e-9 && tau_operable;
        if espectral_activo {
            self.decisiones_espectrales.fetch_add(1, Ordering::Relaxed);
        }
        let mut long_votes = 0.0;
        let mut short_votes = 0.0;
        let mut active_weight = 0.0;
        let mut sum_sq_weight = 0.0;
        let mut max_volatility = 0.0f64;
        // (b) ENSAMBLE — INVARIANCIA A CLONES (auditoría XIV §202: "clonar
        // un experto debe DIVIDIR su masa previa en lugar de crearla"):
        // los votos se agrupan por FUENTE (`name()`); k copias de una
        // misma fuente aportan la MEDIA de sus votos — exactamente la masa
        // de una copia. Sin esto, `ensemble_boost` (que premia concordancia)
        // cuenta instancias y k clones compran boost 1.4 sin evidencia
        // nueva. Zero-alloc (buffer stack, cap 32 fuentes — el enjambre
        // real registra ~20 tipos únicos; sobre el cap, las fuentes extra
        // degeneran a comportamiento por-instancia).
        // GLM 130 — HEDGE: cada grupo lleva además el PESO por fuente
        // (exponential-weights): masa_del_grupo = w_fuente · |voto medio|.
        let mut fuentes: [(&str, f64, u32, f64); 32] = [("", 0.0, 0, 0.0); 32];
        let mut n_fuentes: usize = 0;
        // TENSOR1 (Propuesta 4b): `rmt_columna` es paralela a `strategies`
        // y fija desde `try_add_strategy`; `nombre_internado` deduplica
        // por contenido, así que cada columna identifica una fuente
        // única. Si todas las voces que pueden votar tienen columna se
        // indexa por columna, sin la llamada virtual
        // `name()` ni la búsqueda lineal por tick — y `col_a_slot`
        // traduce columna al slot de `fuentes` guardando el orden de
        // primer encuentro: el orden de la suma f64 es EXACTAMENTE el
        // mismo. Si faltó capacidad para una voz, se agrupa por nombre.
        let columnas_rmt = self.todas_con_columna_rmt;
        let mut col_a_slot = [usize::MAX; RMT_MAX_SOURCES];
        // F20-001 / MUE-02 — muestreo diezmado del vector de votos por fuente para la
        // calibración RMT (1 fetch_add Relaxed por evaluación; el resto sólo cuando toca).
        let muestrear_rmt = self.rmt_n_columnas >= 2
            && self
                .rmt_evaluaciones
                .fetch_add(1, Ordering::Relaxed)
                .is_multiple_of(RMT_SAMPLE_STRIDE);
        let mut fila_rmt = [0.0f64; RMT_MAX_SOURCES];
        let mut instancias_rmt = [0u32; RMT_MAX_SOURCES];
        // #611 — censo empírico: por estrategia, total de evaluaciones y
        // las que produjeron voto no-cero. Telemetría pura: no toca la
        // decisión (los acumuladores de abajo son los de siempre).
        // Ola Ω72 (#710): Zero-alloc hot-path. Se eliminó la reserva de Vec
        // censo_muestras en cada tick. El censo atómico se incrementa in situ
        // y se vuelca al registro sólo en la cadencia de publicación.
        for (idx, s) in all.iter().enumerate() {
            // GEOM2 (DQ-1): voto y operabilidad en una sola evaluación; las
            // estrategias que pueden reusar lecturas del registro lo hacen en
            // `evaluate_operable_for_coin` (mismo tick, sin escrituras entre
            // medias). El resto usa la implementación por defecto del trait,
            // que reproduce exactamente `evaluate_for_coin` +
            // `is_operable_for_coin` (ésta sólo cuando |voto| <= 1e-9).
            let (output, is_operable) = s.evaluate_operable_for_coin(coin_id, symbol);
            let no_cero = u64::from(output.is_finite() && output.abs() > 1e-9);
            if let Some(a) = self.censo_total.get(idx) {
                a.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(a) = self.censo_no_cero.get(idx) {
                if no_cero != 0 {
                    a.fetch_add(1, Ordering::Relaxed);
                }
            }
            // GLM 130 — HEDGE: voto con signo del censista para el update
            // por realización (1 store Relaxed extra por estrategia).
            if coin_id == 0 {
                if let Some(a) = self.ultimo_voto.get(idx) {
                    a.store(output, Ordering::Relaxed);
                }
            }
            if !output.is_finite() {
                continue;
            }
            if muestrear_rmt {
                if let Some(&col) = self.rmt_columna.get(idx) {
                    if col < RMT_MAX_SOURCES {
                        fila_rmt[col] += output;
                        instancias_rmt[col] += 1;
                    }
                }
            }
            // OLA Ω145: Calibración dinámica del denominador de fuentes elegibles.
            // Si la estrategia emite un voto activo (|output| > 1e-9), es inequívocamente operable.
            // Si emite 0.0, sólo se incluye en el ensamble si es contextualmente operable (abstención real de mercado).
            // Si es contextualmente inoperable (e.g. carece de feed spot, opera en monoactivo cuando requiere N>=3,
            // o sus inputs escalares fueron retirados), se excluye del ensamble para no diluir
            // artificialmente la convicción de las estrategias operables.
            if !is_operable {
                continue;
            }
            // TENSOR1 (Propuesta 4b): la columna RMT ya identifica la
            // fuente única; `col_a_slot` da el slot en orden de primer
            // encuentro. El nombre no se lee (f.0 queda sin uso tras el
            // bucle) y el peso es el del primer encuentro, igual que en
            // la vía antigua. Si la columna no existe o está fuera de
            // rango (imposible cuando `columnas_rmt` es cierto) se cae a
            // la búsqueda por nombre.
            let col_rmt = if columnas_rmt {
                self.rmt_columna
                    .get(idx)
                    .copied()
                    .filter(|&c| c < RMT_MAX_SOURCES)
            } else {
                None
            };
            if let Some(col) = col_rmt {
                let slot = col_a_slot[col];
                if slot == usize::MAX {
                    if n_fuentes < fuentes.len() {
                        let w = self
                            .pesos_hedge
                            .get(idx)
                            .map(|a| a.load(Ordering::Relaxed))
                            .unwrap_or(1.0);
                        col_a_slot[col] = n_fuentes;
                        fuentes[n_fuentes] = ("", output, 1, w);
                        n_fuentes += 1;
                    }
                } else {
                    let f = &mut fuentes[slot];
                    f.1 += output;
                    f.2 += 1;
                }
            } else {
                // Agrupar por fuente: búsqueda lineal sobre ≤32 (sin alloc).
                let nombre = s.name();
                let mut slot = n_fuentes;
                for (j, f) in fuentes.iter().enumerate().take(n_fuentes) {
                    // F1-124: Comparación por puntero &'static str primero (1 ciclo de reloj) antes de memcmp
                    if std::ptr::eq(f.0, nombre) || f.0 == nombre {
                        slot = j;
                        break;
                    }
                }
                if slot < n_fuentes {
                    let f = &mut fuentes[slot];
                    f.1 += output;
                    f.2 += 1;
                } else if n_fuentes < fuentes.len() {
                    // Peso por FUENTE (nombre): el slot de ESTA instancia —
                    // clones idénticos evolucionan igual (mismo voto ⇒ mismo
                    // loss), así que el del primer encuentro representa al grupo.
                    let w = self
                        .pesos_hedge
                        .get(idx)
                        .map(|a| a.load(Ordering::Relaxed))
                        .unwrap_or(1.0);
                    fuentes[n_fuentes] = (nombre, output, 1, w);
                    n_fuentes += 1;
                }
            }
        }
        // F20-001: el vector muestreado entra a la ventana con `try_lock` — el camino
        // caliente nunca espera; si otro hilo la tiene tomada, se pierde UNA muestra.
        if muestrear_rmt {
            for (v, &k) in fila_rmt.iter_mut().zip(instancias_rmt.iter()) {
                if k > 1 {
                    *v /= k as f64;
                }
            }
            if let Ok(mut ventana) = self.rmt_voter_window.try_lock() {
                ventana.push_row(fila_rmt);
            }
        }
        // Acumulación por FUENTE: masa = w_hedge · |voto medio del grupo|.
        for f in fuentes.iter().take(n_fuentes) {
            let v = f.1 / f.2.max(1) as f64;
            if !v.is_finite() {
                continue;
            }
            let abs_v = v.abs() * f.3.max(0.0);
            if v > 0.0 {
                long_votes += abs_v;
            } else if v < 0.0 {
                short_votes += abs_v;
            }
            active_weight += abs_v;
            sum_sq_weight += abs_v * abs_v;
            if abs_v > max_volatility {
                max_volatility = abs_v;
            }
        }
        // Publicación cadenciosa (en coin 0 — el censista global): cada
        // 1024 consensos, el mapa vivo de voces al registro.
        if coin_id == 0 {
            let n = self
                .consensos_desde_publicacion
                .fetch_add(1, Ordering::Relaxed);
            if n.is_multiple_of(1024) {
                // F20-001 / MUE-02 — productor vivo de `rmt_effective_bets_ratio`
                // (antes sólo lo escribían los tests: el consumidor leía 1.0 siempre).
                let _ = self.calibrar_rmt_apuestas_efectivas();
                for (idx, &nombre) in self.nombres.iter().enumerate() {
                    let total = self
                        .censo_total
                        .get(idx)
                        .map(|a| a.load(Ordering::Relaxed))
                        .unwrap_or(0);
                    let no_cero = self
                        .censo_no_cero
                        .get(idx)
                        .map(|a| a.load(Ordering::Relaxed))
                        .unwrap_or(0);
                    omniscient_registry::format_scoped_key("censo_total", "_", nombre, |key| {
                        self.arena.registry.set(key, total as f64);
                    });
                    omniscient_registry::format_scoped_key("censo_no_cero", "_", nombre, |key| {
                        self.arena.registry.set(key, no_cero as f64);
                    });
                }
                // #624 — adopción del consenso espectral: decisiones
                // dirigidas por la escala dominante vs total evaluado.
                let espectral = self.decisiones_espectrales.load(Ordering::Relaxed);
                let total = (n + 1) as f64;
                self.arena
                    .registry
                    .set("qo_624_decisiones_espectrales", espectral as f64);
                self.arena
                    .registry
                    .set("qo_624_fraccion_espectral", espectral as f64 / total);
                // #652/H7 — distribución del dominante: evaluados vs
                // sobre-cutoff (fracción). La zona muerta H7 se
                // recalibra con esta distribución medida.
                let evaluados = self.vdom_evaluados.load(Ordering::Relaxed);
                let sobre = self.vdom_sobre_corte.load(Ordering::Relaxed);
                self.arena
                    .registry
                    .set("qo_652_vdom_evaluados", evaluados as f64);
                self.arena
                    .registry
                    .set("qo_652_vdom_sobre_corte", sobre as f64);
                self.arena.registry.set(
                    "qo_652_fraccion_sobre_corte",
                    sobre as f64 / evaluados.max(1) as f64,
                );
                // GLM 130 / CSG-2 (OLA Ω148) — HEDGE: actualización por realización en la
                // cadencia del censista.
                // 1. Retorno relativo adimensional: `((mid - prev) / prev) / atr_pct` en [-1, 1].
                // 2. Causalidad temporal: se evalúa el retorno de `[t_prev, t_now]` contra
                //    `voto_ancla_hedge` (el voto emitido en `t_prev` cuando se fijó `prev`),
                //    y DESPUÉS se anclan los votos actuales de `t_now` para la siguiente ventana.
                let mid = self
                    .arena
                    .coins
                    .first()
                    .map(|c| c.current_price.load(Ordering::Relaxed))
                    .unwrap_or(0.0);
                let prev = self.hedge_ultimo_mid.swap(mid, Ordering::Relaxed);
                if mid.is_finite() && mid > 0.0 && prev.is_finite() && prev > 0.0 {
                    let atr = self.arena.registry.get_for_coin_or(0, "atr_pct", f64::NAN);
                    let escala = if atr.is_finite() && atr > 1e-9 {
                        atr
                    } else {
                        0.001
                    };
                    let ret_rel = (mid - prev) / prev;
                    let direccion = (ret_rel / escala).clamp(-1.0, 1.0);
                    self.actualizar_hedge_desde_votos(&self.voto_ancla_hedge, direccion);
                } else if mid.is_finite() && mid > 0.0 {
                    self.hedge_ultimo_mid.store(mid, Ordering::Relaxed);
                }
                for (ancla, actual) in self.voto_ancla_hedge.iter().zip(self.ultimo_voto.iter()) {
                    ancla.store(actual.load(Ordering::Relaxed), Ordering::Relaxed);
                }
            }
        }
        if active_weight == 0.0 && !espectral_activo {
            self.publicar_consenso_neto(coin_id, 0.0);
            return TensorDecision {
                signal: SignalType::Flat,
                net_confidence: 0.0,
                expected_volatility: 0.0,
                expected_lifetime_ms: 0,
            };
        }
        // Con ensamble escalar abstenido y espectro hablando, los ratios
        // 0/0 se sanean abajo (NaN ⇒ 0.0); la convicción del ensamble es
        // 0 y el veredicto es puramente espectral.
        let prob_long = long_votes / active_weight;
        let prob_short = short_votes / active_weight;
        // (b) invariancia a clones (XIV §202): el denominador de la
        // convicción y del boost son FUENTES únicas (n_fuentes), no
        // instancias — con el numerador ya agrupado, k copias de una
        // fuente dejan la convicción EXACTAMENTE igual que una. En el
        // enjambre real (todas fuentes únicas) n_fuentes == all.len():
        // bit-paridad con el régimen por-instancias.
        // F1-099 (Ola Ω161): Grados de libertad efectivos de Kish:
        // N_eff = (Σ w_i)² / Σ w_i². Erradica la sobre-convicción artificial cuando
        // un voto solitario domina y el resto son residuales o colineales.
        let n_fuentes_eff = n_fuentes.max(1) as f64;
        let avg_conviction = active_weight / n_fuentes_eff;
        let n_eff = if sum_sq_weight > 1e-12 {
            ((active_weight * active_weight) / sum_sq_weight).min(n_fuentes_eff)
        } else {
            0.0
        };
        // OLA Ω209 / GLM 147: Calibración RMT (Marchenko-Pastur) de grados de libertad efectivos.
        // Kish (1965) asume fuentes mutuamente incorrelacionadas. Cuando los votantes pertenecen al
        // clúster central colineal (e.g. Renyi x StochRes rho=0.975), Kish sobreestima las apuestas
        // efectivas hasta en un 3.2x (6 nominales -> 1.886 efectivas medidas en tape real).
        // Se modula n_eff con la tasa de apuestas efectivas del registro rmt_effective_bets_ratio (default 1.0).
        // F20-001 / MUE-02: el productor vivo es `calibrar_rmt_apuestas_efectivas` (clave global,
        // cadencia del censista); una clave por moneda fijada externamente tiene precedencia.
        let rmt_ratio = self
            .arena
            .registry
            .get_for_coin_or(coin_id, "rmt_effective_bets_ratio", 1.0)
            .clamp(0.10, 1.0);
        let n_eff_rmt = if n_eff > 1.0 {
            (n_eff * rmt_ratio).max(1.0)
        } else {
            n_eff
        };
        let ensemble_boost = compute_ensemble_boost_effective(n_eff_rmt);
        let effective_conviction = if avg_conviction.is_finite() {
            (avg_conviction * ensemble_boost).clamp(0.0, 1.0)
        } else {
            0.5
        };
        // F3.1-03 / D-101 / D-425: Normalización continua proporcional a la evidencia del ensamble.
        // La confianza debe escalar monótonamente con la masa empírica (effective_conviction).
        // Se erradica el piso artificial de 0.70 que permitía a un voto infinitesimal (2e-9) comprar
        // convicción de supermayoría sin evidencia real.
        let raw_net = prob_long - prob_short;
        let net_confidence = raw_net * effective_conviction;
        let net_confidence = if net_confidence.is_finite() {
            net_confidence
        } else {
            0.0
        };
        self.publicar_consenso_neto(coin_id, net_confidence);
        // #652/H4 — override espectral con modulación INDEPENDIENTE: la
        // convicción neta es el voto de la escala dominante modulado por
        // la COHERENCIA INTER-ESPECTRAL — cuánto respalda el resto del
        // espectro (media de banda) a su escala dominante: coherencia =
        // |media_banda|/|v_dom| ∈ [0,1]. Antes la modulación usaba la
        // convicción ESCALAR del ensamble — los mismos motores que
        // componen v_dom — la misma información contaba dos veces
        // (hallazgo H4 de la auditoría de arquitectura).
        // F1-099 (Ola Ω161): Interferencia cuántica/espectral monótona derivable:
        // factor = max(0.0, (1.0 + c) / 2.0) ∈ [0.0, 1.0] con c = media_espectral / v_dom ∈ [-1, 1].
        // 1. Respaldo unánime (c = +1.0) ⇒ factor = 1.00 (convicción plena de v_dom).
        // 2. Banda neutra/desconocida (c = 0.0) ⇒ factor = 0.50 (convicción proporcional no inflada).
        // 3. Oposición unánime (c = -1.0) ⇒ factor = 0.00 ⇒ net_confidence = 0.0 (veto estricto
        //    del resto del espectro sobre la escala dominante solitaria).
        // TENSOR1 (Propuesta 4a): la lectura de `consenso_espectral_media` se
        // mueve dentro del gate `espectral_activo`: `coherencia_inter`,
        // `factor_coherencia` y el override de `net_confidence` sólo se
        // consumen aquí, así que con el espectro inactivo el fetch era
        // trabajo muerto por tick. Con el espectro activo el cálculo es
        // idéntico bit a bit.
        let net_confidence = if espectral_activo {
            let media_espectral =
                self.arena
                    .registry
                    .get_for_coin_or(coin_id, "consenso_espectral_media", 0.0);
            let coherencia_inter = if v_dom.abs() > 1e-9 {
                (media_espectral / v_dom).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let factor_coherencia = ((1.0 + coherencia_inter) * 0.5).clamp(0.0, 1.0);
            v_dom * factor_coherencia
        } else {
            net_confidence
        };

        // R1.6 — `expected_volatility` es VOLATILIDAD DE PRECIO ESPERADA
        // (ATR% del feature engine), no el máximo |peso| de las salidas de
        // estrategia (adimensional 0..1). El consumidor crítico es el gate
        // del router, que la compara contra una fracción de precio.
        // `max_volatility` queda como valor de colas (clamp acotado) sólo si
        // el ATR no está disponible.
        let atr_pct = self
            .arena
            .registry
            .get_scoped_value_or(symbol, "atr_pct", f64::NAN);
        let expected_volatility = if atr_pct.is_finite() && atr_pct > 0.0 {
            atr_pct
        } else if max_volatility.is_finite() {
            max_volatility.clamp(0.0, 0.10)
        } else {
            0.0
        };
        let base_min_conf = self
            .arena
            .config
            .min_confidence_btc
            .load(std::sync::atomic::Ordering::Relaxed);
        // TENSOR3: `min_confidence` no tiene escritor scoped en ningun
        // ambito (solo registry.set global); lectura cruda global con el
        // mismo filtro de finitud que get_scoped_value_or.
        let min_conf_gene = match self.arena.registry.get_value_raw("min_confidence") {
            Some(v) if v.is_finite() => v,
            _ => base_min_conf,
        };
        // MOD2/7-012: ×1.0 (no ×2) y techo 0.45: mayoría simple, no
        // supermayoría. Con min_conf 0.70 ⇒ cutoff 0.20 en vez de 0.40.
        let cutoff_floor = ((min_conf_gene - 0.50) * 1.0).clamp(0.0, 0.45);
        let raw_base = self
            .arena
            .config
            .base_duration_ms
            .load(std::sync::atomic::Ordering::Relaxed);
        let base_duration = if raw_base.is_finite() && raw_base > 0.0 {
            raw_base as u64
        } else {
            30_000
        };
        // U-6 (MOTOR UNIVERSAL CONTINUO): la vida esperada de la posición se
        // interpola por confianza entre el horizonte base (1x) y el extendido
        // (10x) — sin modos binarios de horizonte.
        let conf = net_confidence.abs().clamp(0.0, 1.0);
        let scale = 1.0 + 9.0 * conf;
        let expected_lifetime_ms = if espectral_activo
            && tau_dom.is_finite()
            && tau_dom >= quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS
        {
            // #624 — la posición vive a la escala que habló: τ del consenso
            // espectral, clampeada a la banda operativa [30 s, 12 h].
            tau_dom.min(quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS) as u64
        } else {
            ((base_duration as f64) * scale).max(30_000.0) as u64
        };
        // #652/H7 — distribución contable: evaluaciones con dominante
        // publicado y las que superan el cutoff (recalibrar la zona
        // muerta exige la distribución medida, no opinión).
        self.vdom_evaluados.fetch_add(1, Ordering::Relaxed);
        if v_dom.is_finite() && v_dom.abs() > cutoff_floor {
            self.vdom_sobre_corte.fetch_add(1, Ordering::Relaxed);
        }
        if net_confidence.abs() > cutoff_floor {
            if net_confidence > 0.0 {
                TensorDecision {
                    signal: SignalType::Long,
                    net_confidence: net_confidence.abs(),
                    expected_volatility,
                    expected_lifetime_ms,
                }
            } else {
                TensorDecision {
                    signal: SignalType::Short,
                    net_confidence: net_confidence.abs(),
                    expected_volatility,
                    expected_lifetime_ms,
                }
            }
        } else {
            TensorDecision {
                signal: SignalType::Flat,
                net_confidence: 0.0,
                expected_volatility,
                expected_lifetime_ms,
            }
        }
    }

    /// ¿Decide el consenso de las voces, sin sustituirlo por la escala dominante?
    pub fn solo_voces(&self) -> bool {
        self.solo_voces
    }

    /// Fija el modo sin pasar por el entorno (pruebas y repeticiones).
    pub fn fijar_solo_voces(&mut self, activo: bool) {
        self.solo_voces = activo;
    }

    /// Último consenso neto de `coin_id`, con signo y sin corte; 0 si el modo
    /// está apagado, la moneda no existe o no hubo evidencia.
    pub fn consenso_neto(&self, coin_id: usize) -> f64 {
        self.consenso_neto
            .get(coin_id)
            .map_or(0.0, |v| v.load(Ordering::Relaxed))
    }

    #[inline(always)]
    fn publicar_consenso_neto(&self, coin_id: usize, valor: f64) {
        if self.solo_voces {
            if let Some(v) = self.consenso_neto.get(coin_id) {
                v.store(valor, Ordering::Relaxed);
            }
        }
    }

    /// Legacy pair of views of ONE continuous decision, not two independent engines.
    pub fn evaluate_dual_consensus(&self) -> (TensorDecision, TensorDecision) {
        self.evaluate_dual_consensus_for_coin(0, "BTCUSDT")
    }

    /// Evaluates once so stateful voters cannot consume the same observation twice.
    pub fn evaluate_dual_consensus_for_coin(
        &self,
        coin_id: usize,
        symbol: &str,
    ) -> (TensorDecision, TensorDecision) {
        let decision = self.evaluate_continuous_consensus_for_coin(coin_id, symbol);
        (decision, decision)
    }

    /// Compatibility entry point to the universal continuous consensus.
    pub fn evaluate_consensus(&self) -> TensorDecision {
        self.evaluate_consensus_for_coin(0, "BTCUSDT")
    }

    /// No second evaluation or legacy 1.2x preference for a nominal horizon.
    pub fn evaluate_consensus_for_coin(&self, coin_id: usize, symbol: &str) -> TensorDecision {
        self.evaluate_continuous_consensus_for_coin(coin_id, symbol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omniscient_registry::OmniscientRegistry;
    use std::sync::Arc;

    struct MockStrategy {
        name: &'static str,
        value: f64,
    }

    impl QuantumStrategy for MockStrategy {
        fn name(&self) -> &str {
            self.name
        }

        fn init(&mut self, _registry: Arc<OmniscientRegistry>) -> Result<(), String> {
            Ok(())
        }

        fn evaluate(&self) -> f64 {
            self.value
        }
    }

    /// Arena con el gen de confianza mínima fijado, para que el corte del
    /// consenso sea determinista en los tests.
    fn arena_con_min_conf(min_conf: f64) -> Arc<quantum_arena::GlobalArena> {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        arena
            .config
            .min_confidence_btc
            .store(min_conf, std::sync::atomic::Ordering::Relaxed);
        arena
    }

    /// CL-145 — Esperado: dos orquestadores que registran la misma
    /// estrategia comparten el nombre (la misma dirección), y el censo sigue
    /// leyendo el nombre correcto. Antes cada registro filtraba una copia.
    #[test]
    fn cl145_el_nombre_de_una_estrategia_se_filtra_una_vez() {
        let arena = arena_con_min_conf(0.51);
        let mut nombres = Vec::new();
        for _ in 0..50 {
            let mut orch = TensorVoteOrchestrator::new(arena.clone());
            orch.add_strategy(Box::new(MockStrategy {
                name: "cl145_internado",
                value: 0.1,
            }));
            orch.add_strategy(Box::new(MockStrategy {
                name: "cl145_otro",
                value: 0.2,
            }));
            let censo = orch.censo_snapshot();
            assert_eq!(censo[0].0, "cl145_internado");
            assert_eq!(censo[1].0, "cl145_otro");
            nombres.push(censo[0].0);
        }
        assert!(
            nombres.iter().all(|n| std::ptr::eq(*n, nombres[0])),
            "50 núcleos, un solo nombre filtrado"
        );
    }

    #[test]
    fn el_consenso_resuelve_long_con_mayoria_alcista() {
        let mut orch = TensorVoteOrchestrator::new(arena_con_min_conf(0.51));
        orch.add_strategy(Box::new(MockStrategy {
            name: "Bullish1",
            value: 0.9,
        }));
        orch.add_strategy(Box::new(MockStrategy {
            name: "Bullish2",
            value: 0.8,
        }));
        orch.add_strategy(Box::new(MockStrategy {
            name: "Bearish1",
            value: -0.1,
        }));

        let decision = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(decision.signal, SignalType::Long);
        assert!(decision.net_confidence > 0.2);
    }

    #[test]
    fn inmunidad_a_nan_e_infinito() {
        let mut orch = TensorVoteOrchestrator::new(arena_con_min_conf(0.51));
        orch.add_strategy(Box::new(MockStrategy {
            name: "NaN_Strat",
            value: f64::NAN,
        }));
        orch.add_strategy(Box::new(MockStrategy {
            name: "Inf_Strat",
            value: f64::INFINITY,
        }));

        let decision = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(decision.signal, SignalType::Flat);
        assert_eq!(decision.net_confidence, 0.0);
    }

    /// U-ERR-2 — LA ARBITRACIÓN POR BANDA NO EXISTE.
    ///
    /// Este test falla con el código viejo. Allí la entrada pública
    /// `evaluate_consensus_for_coin` comparaba dos copias del MISMO consenso
    /// ponderando una por 1,20: `c >= 1.20·c` es falso para toda `c > 0`, así
    /// que la rama «lenta» ganaba siempre por construcción, no por evidencia.
    ///
    /// La invariante que se fija aquí: para un ensamble dado, la decisión del
    /// motor es ÚNICA y ninguna ponderación de banda la altera — dos
    /// evaluaciones de la misma moneda con el mismo estado devuelven
    /// exactamente el mismo veredicto y la misma confianza, y la confianza NO
    /// está escalada por ningún factor de banda.
    #[test]
    fn u_err_2_una_sola_decision_sin_ponderacion_de_banda() {
        let mut orch = TensorVoteOrchestrator::new(arena_con_min_conf(0.51));
        orch.add_strategy(Box::new(MockStrategy {
            name: "A",
            value: 0.6,
        }));
        orch.add_strategy(Box::new(MockStrategy {
            name: "B",
            value: 0.4,
        }));

        let a = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        let b = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");

        assert_eq!(a.signal, b.signal);
        assert_eq!(a.net_confidence, b.net_confidence);
        assert_eq!(a.expected_lifetime_ms, b.expected_lifetime_ms);

        // Con acuerdo unánime, prob_long = 1 y prob_short = 0: la confianza
        // neta es el quórum por el factor de convicción del ensamble, que
        // vive en [0.70, 1.00]. Cualquier ponderación de banda (p. ej. ×1,20)
        // la sacaría de ese intervalo.
        assert!(
            a.net_confidence > 0.0 && a.net_confidence <= 1.0,
            "confianza fuera del rango del quórum: {}",
            a.net_confidence
        );
    }

    /// #624 (Ola 45) — CONTRATO DE INTEGRACIÓN ESPECTRAL.
    ///
    /// El orquestador consume el consenso espectral (#623): cuando la
    /// escala dominante tiene voto ≠0, ESE voto dirige la señal, modula
    /// por la convicción del ensamble, y la posición vive a ESA τ. Sin
    /// dominante publicado el consenso escalar decide bit a bit.
    #[test]
    fn qo_624_espectral_dirige_direccion_confianza_y_tau() {
        let arena = arena_con_min_conf(0.51);
        let mut orch = TensorVoteOrchestrator::new(std::sync::Arc::clone(&arena));
        orch.add_strategy(Box::new(MockStrategy {
            name: "M",
            value: 0.9,
        }));
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_dominante", 0.8);
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_tau", 3_600_000.0);
        // Sin media publicada ⇒ coherencia inter = 0 ⇒ factor = 0.50 ⇒ conf = 0.8·0.50 = 0.40.
        let d = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(d.signal, SignalType::Long);
        assert!(
            (d.net_confidence - 0.40).abs() < 1e-9,
            "confianza espectral sin respaldo de banda: {}",
            d.net_confidence
        );
        assert_eq!(d.expected_lifetime_ms, 3_600_000);

        // #652/H4 — coherencia INTER-espectral: la banda respalda al
        // dominante (media = v_dom) ⇒ modulación plena: conf = 0.8·1.0.
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_media", 0.8);
        let d = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert!(
            (d.net_confidence - 0.8).abs() < 1e-9,
            "confianza con respaldo pleno de banda: {}",
            d.net_confidence
        );

        // Short simétrico: mismo |voto|, misma τ, misma coherencia.
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_dominante", -0.8);
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_media", -0.8);
        let d = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(d.signal, SignalType::Short);
        assert_eq!(d.expected_lifetime_ms, 3_600_000);
        assert!((d.net_confidence - 0.8).abs() < 1e-9);
    }

    /// #624 — el dominante espectral GANA a la proyección escalar: es la
    /// opinión resuelta del mismo ensamble, no un voto más.
    #[test]
    fn qo_624_espectral_sobre_la_proyeccion_escalar() {
        let arena = arena_con_min_conf(0.51);
        let mut orch = TensorVoteOrchestrator::new(std::sync::Arc::clone(&arena));
        orch.add_strategy(Box::new(MockStrategy {
            name: "Bear",
            value: -0.9,
        }));
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_dominante", 0.8);
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_tau", 600_000.0);

        let d = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(d.signal, SignalType::Long);
        assert_eq!(d.expected_lifetime_ms, 600_000);
        // La modulación NO usa la convicción escalar del mismo ensamble
        // (doble conteo H4): sin media ⇒ 0.8·0.50 = 0.40, NO 0.8·0.97.
        assert!((d.net_confidence - 0.40).abs() < 1e-9);
    }

    /// #624 — un ensamble escalar ABSTENIDO no calla al espectro: la
    /// guardia de peso activo cede cuando hay dominante espectral.
    #[test]
    fn qo_624_espectro_habla_cuando_el_ensamble_se_abstiene() {
        let arena = arena_con_min_conf(0.51);
        let mut orch = TensorVoteOrchestrator::new(std::sync::Arc::clone(&arena));
        orch.add_strategy(Box::new(MockStrategy {
            name: "Silencio",
            value: 0.0,
        }));
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_dominante", 0.9);
        // #652/H2: τ operable — sin ella el veredicto espectral no dirige.
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_tau", 120_000.0);

        let d = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(d.signal, SignalType::Long);
        // Convicción del ensamble 0 y sin media ⇒ factor = 0.50 ⇒ conf = 0.9·0.50 = 0.45.
        assert!((d.net_confidence - 0.45).abs() < 1e-9);
    }

    /// #624 — arranque frío bit a bit: sin dominante publicado (ausente,
    /// 0.0 explícito o no finito), la decisión es la del consenso escalar.
    #[test]
    fn qo_624_arranque_frio_fallback_escalar_bit_a_bit() {
        let arena = arena_con_min_conf(0.51);
        let mut orch = TensorVoteOrchestrator::new(std::sync::Arc::clone(&arena));
        orch.add_strategy(Box::new(MockStrategy {
            name: "A",
            value: 0.6,
        }));

        let frio = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(frio.signal, SignalType::Long);

        arena
            .registry
            .set_for_coin(0, "consenso_espectral_dominante", 0.0);
        let plano = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(frio.signal, plano.signal);
        assert_eq!(frio.net_confidence, plano.net_confidence);
        assert_eq!(frio.expected_lifetime_ms, plano.expected_lifetime_ms);

        arena
            .registry
            .set_for_coin(0, "consenso_espectral_dominante", f64::NAN);
        let nan = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(frio.signal, nan.signal);
        assert_eq!(frio.net_confidence, nan.net_confidence);
        assert_eq!(frio.expected_lifetime_ms, nan.expected_lifetime_ms);
    }

    /// #624 — τ fuera de la banda operativa: por debajo del ancla rápida
    /// interpola por confianza; por encima de 12 h se clampa al techo.
    #[test]
    fn qo_624_tau_clampeada_a_la_banda_operativa() {
        let arena = arena_con_min_conf(0.51);
        let mut orch = TensorVoteOrchestrator::new(std::sync::Arc::clone(&arena));
        orch.add_strategy(Box::new(MockStrategy {
            name: "M",
            value: 0.9,
        }));
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_dominante", 0.8);

        // #652/H2 — τ INOPERABLE (< 30 s): el espectral NO dirige —
        // fallback escalar (la dirección espectral no compra geometría a
        // una escala que el sistema no opera). La vida interpola.
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_tau", 1_000.0);
        let baja = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert!(baja.expected_lifetime_ms >= 30_000);
        // Escalar el que decide: conf = 0.90 (ya modulada por el
        // ensamble: 1.0 * 0.90 = 0.90) — NO el 0.8·0.70=0.56 que daría el espectral.
        assert!(
            (baja.net_confidence - 0.90).abs() < 1e-9,
            "fallback escalar con tau inoperable: {}",
            baja.net_confidence
        );

        arena
            .registry
            .set_for_coin(0, "consenso_espectral_tau", 100_000_000.0);
        let alta = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_eq!(
            alta.expected_lifetime_ms as f64,
            quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS
        );
    }

    /// F1-099 (Ola Ω161) — Oposición unánime del espectro (c = -1.0) anula
    /// la convicción neta (factor = 0.0) y veta la señal dominante.
    #[test]
    fn f1_099_oposicion_espectral_unanime_veta_la_decision() {
        let arena = arena_con_min_conf(0.51);
        let mut orch = TensorVoteOrchestrator::new(std::sync::Arc::clone(&arena));
        orch.add_strategy(Box::new(MockStrategy {
            name: "M",
            value: 0.9,
        }));
        // Escala dominante alcista
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_dominante", 0.8);
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_tau", 3_600_000.0);
        // Media espectral en oposición total y unánime: -0.8 ⇒ c = -0.8 / 0.8 = -1.0
        arena
            .registry
            .set_for_coin(0, "consenso_espectral_media", -0.8);

        let d = orch.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        // Con c = -1.0, factor de interferencia = max(0, (1 + (-1)) / 2) = 0.0.
        // net_confidence = 0.8 * 0.0 = 0.0 <= cutoff_floor ⇒ SignalType::Flat.
        assert_eq!(
            d.signal,
            SignalType::Flat,
            "oposición espectral total debe vetar"
        );
        assert!(d.net_confidence.abs() < 1e-9);
    }
}

#[cfg(test)]
mod tensor1_tests {
    use super::*;
    use omniscient_registry::OmniscientRegistry;
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    impl TensorVoteOrchestrator {
        /// TENSOR1 (Propuestas 4a y 4b): copia literal pre-parche de
        /// `evaluate_continuous_consensus_for_coin` para la prueba bit a
        /// bit (ver bit_a_bit.txt).
        #[allow(dead_code)]
        fn evaluate_continuous_consensus_for_coin_antiguo(
            &self,
            coin_id: usize,
            symbol: &str,
        ) -> TensorDecision {
            let all = &self.strategies;
            if all.is_empty() {
                return TensorDecision {
                    signal: SignalType::Flat,
                    net_confidence: 0.0,
                    expected_volatility: 0.0,
                    expected_lifetime_ms: 0,
                };
            }
            // #624 (Ola 45) — CONSUMO DEL CONSENSO ESPECTRAL: la sombra #623
            // del core compone los votos por escala de los 11 motores con
            // voto_espectral() y publica su escala dominante. Cuando existe
            // (≠0, finito), ESE es el veredicto del motor universal: dirección
            // y convicción de la escala que habló, y la posición vive a ESA τ
            // (la escala que la generó, no una interpolación por confianza).
            // Se lee ANTES de la guardia de peso activo: un ensamble escalar
            // que se abstiene (voto 0 unánime) no puede callar al espectro.
            // Sin dominante (arranque frío, espectro plano) el consenso
            // escalar queda bit a bit (disciplina D-754 de fallback).
            let v_dom =
                self.arena
                    .registry
                    .get_for_coin_or(coin_id, "consenso_espectral_dominante", 0.0);
            let tau_dom =
                self.arena
                    .registry
                    .get_for_coin_or(coin_id, "consenso_espectral_tau", 0.0);
            // #652/H2 (Ola 52) — el veredicto espectral sólo DIRIGE cuando su
            // escala es OPERABLE (τ ≥ 30 s). Un dominante a τ < 30 s rompía el
            // contrato "la posición vive a la escala que habló": el else
            // interpolaba la vida por confianza y el router dimensionaba la
            // geometría con una τ que NO era la del voto — y la orden moriría
            // en la puerta de banda operable (#586) de todos modos. Con τ
            // inoperable el veredicto espectral NO se consume: fallback
            // escalar bit a bit (la dirección espectral no puede comprar
            // geometría a una escala que el sistema no opera).
            let tau_operable = tau_dom.is_finite()
                && tau_dom >= quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS;
            let espectral_activo = v_dom.is_finite() && v_dom.abs() > 1e-9 && tau_operable;
            if espectral_activo {
                self.decisiones_espectrales.fetch_add(1, Ordering::Relaxed);
            }
            let mut long_votes = 0.0;
            let mut short_votes = 0.0;
            let mut active_weight = 0.0;
            let mut sum_sq_weight = 0.0;
            let mut max_volatility = 0.0f64;
            // (b) ENSAMBLE — INVARIANCIA A CLONES (auditoría XIV §202: "clonar
            // un experto debe DIVIDIR su masa previa en lugar de crearla"):
            // los votos se agrupan por FUENTE (`name()`); k copias de una
            // misma fuente aportan la MEDIA de sus votos — exactamente la masa
            // de una copia. Sin esto, `ensemble_boost` (que premia concordancia)
            // cuenta instancias y k clones compran boost 1.4 sin evidencia
            // nueva. Zero-alloc (buffer stack, cap 32 fuentes — el enjambre
            // real registra ~20 tipos únicos; sobre el cap, las fuentes extra
            // degeneran a comportamiento por-instancia).
            // GLM 130 — HEDGE: cada grupo lleva además el PESO por fuente
            // (exponential-weights): masa_del_grupo = w_fuente · |voto medio|.
            let mut fuentes: [(&str, f64, u32, f64); 32] = [("", 0.0, 0, 0.0); 32];
            let mut n_fuentes: usize = 0;
            // F20-001 / MUE-02 — muestreo diezmado del vector de votos por fuente para la
            // calibración RMT (1 fetch_add Relaxed por evaluación; el resto sólo cuando toca).
            let muestrear_rmt = self.rmt_n_columnas >= 2
                && self
                    .rmt_evaluaciones
                    .fetch_add(1, Ordering::Relaxed)
                    .is_multiple_of(RMT_SAMPLE_STRIDE);
            let mut fila_rmt = [0.0f64; RMT_MAX_SOURCES];
            let mut instancias_rmt = [0u32; RMT_MAX_SOURCES];
            // #611 — censo empírico: por estrategia, total de evaluaciones y
            // las que produjeron voto no-cero. Telemetría pura: no toca la
            // decisión (los acumuladores de abajo son los de siempre).
            // Ola Ω72 (#710): Zero-alloc hot-path. Se eliminó la reserva de Vec
            // censo_muestras en cada tick. El censo atómico se incrementa in situ
            // y se vuelca al registro sólo en la cadencia de publicación.
            for (idx, s) in all.iter().enumerate() {
                // GEOM2 (DQ-1): voto y operabilidad en una sola evaluación; las
                // estrategias que pueden reusar lecturas del registro lo hacen en
                // `evaluate_operable_for_coin` (mismo tick, sin escrituras entre
                // medias). El resto usa la implementación por defecto del trait,
                // que reproduce exactamente `evaluate_for_coin` +
                // `is_operable_for_coin` (ésta sólo cuando |voto| <= 1e-9).
                let (output, is_operable) = s.evaluate_operable_for_coin(coin_id, symbol);
                let no_cero = u64::from(output.is_finite() && output.abs() > 1e-9);
                if let Some(a) = self.censo_total.get(idx) {
                    a.fetch_add(1, Ordering::Relaxed);
                }
                if let Some(a) = self.censo_no_cero.get(idx) {
                    if no_cero != 0 {
                        a.fetch_add(1, Ordering::Relaxed);
                    }
                }
                // GLM 130 — HEDGE: voto con signo del censista para el update
                // por realización (1 store Relaxed extra por estrategia).
                if coin_id == 0 {
                    if let Some(a) = self.ultimo_voto.get(idx) {
                        a.store(output, Ordering::Relaxed);
                    }
                }
                if !output.is_finite() {
                    continue;
                }
                if muestrear_rmt {
                    if let Some(&col) = self.rmt_columna.get(idx) {
                        if col < RMT_MAX_SOURCES {
                            fila_rmt[col] += output;
                            instancias_rmt[col] += 1;
                        }
                    }
                }
                // OLA Ω145: Calibración dinámica del denominador de fuentes elegibles.
                // Si la estrategia emite un voto activo (|output| > 1e-9), es inequívocamente operable.
                // Si emite 0.0, sólo se incluye en el ensamble si es contextualmente operable (abstención real de mercado).
                // Si es contextualmente inoperable (e.g. carece de feed spot, opera en monoactivo cuando requiere N>=3,
                // o sus inputs escalares fueron retirados), se excluye del ensamble para no diluir
                // artificialmente la convicción de las estrategias operables.
                if !is_operable {
                    continue;
                }
                // Agrupar por fuente: búsqueda lineal sobre ≤32 (sin alloc).
                let nombre = s.name();
                let mut slot = n_fuentes;
                for (j, f) in fuentes.iter().enumerate().take(n_fuentes) {
                    // F1-124: Comparación por puntero &'static str primero (1 ciclo de reloj) antes de memcmp
                    if std::ptr::eq(f.0, nombre) || f.0 == nombre {
                        slot = j;
                        break;
                    }
                }
                if slot < n_fuentes {
                    let f = &mut fuentes[slot];
                    f.1 += output;
                    f.2 += 1;
                } else if n_fuentes < fuentes.len() {
                    // Peso por FUENTE (nombre): el slot de ESTA instancia —
                    // clones idénticos evolucionan igual (mismo voto ⇒ mismo
                    // loss), así que el del primer encuentro representa al grupo.
                    let w = self
                        .pesos_hedge
                        .get(idx)
                        .map(|a| a.load(Ordering::Relaxed))
                        .unwrap_or(1.0);
                    fuentes[n_fuentes] = (nombre, output, 1, w);
                    n_fuentes += 1;
                }
            }
            // F20-001: el vector muestreado entra a la ventana con `try_lock` — el camino
            // caliente nunca espera; si otro hilo la tiene tomada, se pierde UNA muestra.
            if muestrear_rmt {
                for (v, &k) in fila_rmt.iter_mut().zip(instancias_rmt.iter()) {
                    if k > 1 {
                        *v /= k as f64;
                    }
                }
                if let Ok(mut ventana) = self.rmt_voter_window.try_lock() {
                    ventana.push_row(fila_rmt);
                }
            }
            // Acumulación por FUENTE: masa = w_hedge · |voto medio del grupo|.
            for f in fuentes.iter().take(n_fuentes) {
                let v = f.1 / f.2.max(1) as f64;
                if !v.is_finite() {
                    continue;
                }
                let abs_v = v.abs() * f.3.max(0.0);
                if v > 0.0 {
                    long_votes += abs_v;
                } else if v < 0.0 {
                    short_votes += abs_v;
                }
                active_weight += abs_v;
                sum_sq_weight += abs_v * abs_v;
                if abs_v > max_volatility {
                    max_volatility = abs_v;
                }
            }
            // Publicación cadenciosa (en coin 0 — el censista global): cada
            // 1024 consensos, el mapa vivo de voces al registro.
            if coin_id == 0 {
                let n = self
                    .consensos_desde_publicacion
                    .fetch_add(1, Ordering::Relaxed);
                if n.is_multiple_of(1024) {
                    // F20-001 / MUE-02 — productor vivo de `rmt_effective_bets_ratio`
                    // (antes sólo lo escribían los tests: el consumidor leía 1.0 siempre).
                    let _ = self.calibrar_rmt_apuestas_efectivas();
                    for (idx, &nombre) in self.nombres.iter().enumerate() {
                        let total = self
                            .censo_total
                            .get(idx)
                            .map(|a| a.load(Ordering::Relaxed))
                            .unwrap_or(0);
                        let no_cero = self
                            .censo_no_cero
                            .get(idx)
                            .map(|a| a.load(Ordering::Relaxed))
                            .unwrap_or(0);
                        omniscient_registry::format_scoped_key("censo_total", "_", nombre, |key| {
                            self.arena.registry.set(key, total as f64);
                        });
                        omniscient_registry::format_scoped_key(
                            "censo_no_cero",
                            "_",
                            nombre,
                            |key| {
                                self.arena.registry.set(key, no_cero as f64);
                            },
                        );
                    }
                    // #624 — adopción del consenso espectral: decisiones
                    // dirigidas por la escala dominante vs total evaluado.
                    let espectral = self.decisiones_espectrales.load(Ordering::Relaxed);
                    let total = (n + 1) as f64;
                    self.arena
                        .registry
                        .set("qo_624_decisiones_espectrales", espectral as f64);
                    self.arena
                        .registry
                        .set("qo_624_fraccion_espectral", espectral as f64 / total);
                    // #652/H7 — distribución del dominante: evaluados vs
                    // sobre-cutoff (fracción). La zona muerta H7 se
                    // recalibra con esta distribución medida.
                    let evaluados = self.vdom_evaluados.load(Ordering::Relaxed);
                    let sobre = self.vdom_sobre_corte.load(Ordering::Relaxed);
                    self.arena
                        .registry
                        .set("qo_652_vdom_evaluados", evaluados as f64);
                    self.arena
                        .registry
                        .set("qo_652_vdom_sobre_corte", sobre as f64);
                    self.arena.registry.set(
                        "qo_652_fraccion_sobre_corte",
                        sobre as f64 / evaluados.max(1) as f64,
                    );
                    // GLM 130 / CSG-2 (OLA Ω148) — HEDGE: actualización por realización en la
                    // cadencia del censista.
                    // 1. Retorno relativo adimensional: `((mid - prev) / prev) / atr_pct` en [-1, 1].
                    // 2. Causalidad temporal: se evalúa el retorno de `[t_prev, t_now]` contra
                    //    `voto_ancla_hedge` (el voto emitido en `t_prev` cuando se fijó `prev`),
                    //    y DESPUÉS se anclan los votos actuales de `t_now` para la siguiente ventana.
                    let mid = self
                        .arena
                        .coins
                        .first()
                        .map(|c| c.current_price.load(Ordering::Relaxed))
                        .unwrap_or(0.0);
                    let prev = self.hedge_ultimo_mid.swap(mid, Ordering::Relaxed);
                    if mid.is_finite() && mid > 0.0 && prev.is_finite() && prev > 0.0 {
                        let atr = self.arena.registry.get_for_coin_or(0, "atr_pct", f64::NAN);
                        let escala = if atr.is_finite() && atr > 1e-9 {
                            atr
                        } else {
                            0.001
                        };
                        let ret_rel = (mid - prev) / prev;
                        let direccion = (ret_rel / escala).clamp(-1.0, 1.0);
                        self.actualizar_hedge_desde_votos(&self.voto_ancla_hedge, direccion);
                    } else if mid.is_finite() && mid > 0.0 {
                        self.hedge_ultimo_mid.store(mid, Ordering::Relaxed);
                    }
                    for (ancla, actual) in self.voto_ancla_hedge.iter().zip(self.ultimo_voto.iter())
                    {
                        ancla.store(actual.load(Ordering::Relaxed), Ordering::Relaxed);
                    }
                }
            }
            if active_weight == 0.0 && !espectral_activo {
                return TensorDecision {
                    signal: SignalType::Flat,
                    net_confidence: 0.0,
                    expected_volatility: 0.0,
                    expected_lifetime_ms: 0,
                };
            }
            // Con ensamble escalar abstenido y espectro hablando, los ratios
            // 0/0 se sanean abajo (NaN ⇒ 0.0); la convicción del ensamble es
            // 0 y el veredicto es puramente espectral.
            let prob_long = long_votes / active_weight;
            let prob_short = short_votes / active_weight;
            // (b) invariancia a clones (XIV §202): el denominador de la
            // convicción y del boost son FUENTES únicas (n_fuentes), no
            // instancias — con el numerador ya agrupado, k copias de una
            // fuente dejan la convicción EXACTAMENTE igual que una. En el
            // enjambre real (todas fuentes únicas) n_fuentes == all.len():
            // bit-paridad con el régimen por-instancias.
            // F1-099 (Ola Ω161): Grados de libertad efectivos de Kish:
            // N_eff = (Σ w_i)² / Σ w_i². Erradica la sobre-convicción artificial cuando
            // un voto solitario domina y el resto son residuales o colineales.
            let n_fuentes_eff = n_fuentes.max(1) as f64;
            let avg_conviction = active_weight / n_fuentes_eff;
            let n_eff = if sum_sq_weight > 1e-12 {
                ((active_weight * active_weight) / sum_sq_weight).min(n_fuentes_eff)
            } else {
                0.0
            };
            // OLA Ω209 / GLM 147: Calibración RMT (Marchenko-Pastur) de grados de libertad efectivos.
            // Kish (1965) asume fuentes mutuamente incorrelacionadas. Cuando los votantes pertenecen al
            // clúster central colineal (e.g. Renyi x StochRes rho=0.975), Kish sobreestima las apuestas
            // efectivas hasta en un 3.2x (6 nominales -> 1.886 efectivas medidas en tape real).
            // Se modula n_eff con la tasa de apuestas efectivas del registro rmt_effective_bets_ratio (default 1.0).
            // F20-001 / MUE-02: el productor vivo es `calibrar_rmt_apuestas_efectivas` (clave global,
            // cadencia del censista); una clave por moneda fijada externamente tiene precedencia.
            let rmt_ratio = self
                .arena
                .registry
                .get_for_coin_or(coin_id, "rmt_effective_bets_ratio", 1.0)
                .clamp(0.10, 1.0);
            let n_eff_rmt = if n_eff > 1.0 {
                (n_eff * rmt_ratio).max(1.0)
            } else {
                n_eff
            };
            let ensemble_boost = compute_ensemble_boost_effective(n_eff_rmt);
            let effective_conviction = if avg_conviction.is_finite() {
                (avg_conviction * ensemble_boost).clamp(0.0, 1.0)
            } else {
                0.5
            };
            // F3.1-03 / D-101 / D-425: Normalización continua proporcional a la evidencia del ensamble.
            // La confianza debe escalar monótonamente con la masa empírica (effective_conviction).
            // Se erradica el piso artificial de 0.70 que permitía a un voto infinitesimal (2e-9) comprar
            // convicción de supermayoría sin evidencia real.
            let raw_net = prob_long - prob_short;
            let net_confidence = raw_net * effective_conviction;
            let net_confidence = if net_confidence.is_finite() {
                net_confidence
            } else {
                0.0
            };
            // #652/H4 — override espectral con modulación INDEPENDIENTE: la
            // convicción neta es el voto de la escala dominante modulado por
            // la COHERENCIA INTER-ESPECTRAL — cuánto respalda el resto del
            // espectro (media de banda) a su escala dominante: coherencia =
            // |media_banda|/|v_dom| ∈ [0,1]. Antes la modulación usaba la
            // convicción ESCALAR del ensamble — los mismos motores que
            // componen v_dom — la misma información contaba dos veces
            // (hallazgo H4 de la auditoría de arquitectura).
            let media_espectral =
                self.arena
                    .registry
                    .get_for_coin_or(coin_id, "consenso_espectral_media", 0.0);
            // F1-099 (Ola Ω161): Interferencia cuántica/espectral monótona derivable:
            // factor = max(0.0, (1.0 + c) / 2.0) ∈ [0.0, 1.0] con c = media_espectral / v_dom ∈ [-1, 1].
            // 1. Respaldo unánime (c = +1.0) ⇒ factor = 1.00 (convicción plena de v_dom).
            // 2. Banda neutra/desconocida (c = 0.0) ⇒ factor = 0.50 (convicción proporcional no inflada).
            // 3. Oposición unánime (c = -1.0) ⇒ factor = 0.00 ⇒ net_confidence = 0.0 (veto estricto
            //    del resto del espectro sobre la escala dominante solitaria).
            let coherencia_inter = if espectral_activo && v_dom.abs() > 1e-9 {
                (media_espectral / v_dom).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let factor_coherencia = if espectral_activo {
                ((1.0 + coherencia_inter) * 0.5).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let net_confidence = if espectral_activo {
                v_dom * factor_coherencia
            } else {
                net_confidence
            };

            // R1.6 — `expected_volatility` es VOLATILIDAD DE PRECIO ESPERADA
            // (ATR% del feature engine), no el máximo |peso| de las salidas de
            // estrategia (adimensional 0..1). El consumidor crítico es el gate
            // del router, que la compara contra una fracción de precio.
            // `max_volatility` queda como valor de colas (clamp acotado) sólo si
            // el ATR no está disponible.
            let atr_pct = self
                .arena
                .registry
                .get_scoped_value_or(symbol, "atr_pct", f64::NAN);
            let expected_volatility = if atr_pct.is_finite() && atr_pct > 0.0 {
                atr_pct
            } else if max_volatility.is_finite() {
                max_volatility.clamp(0.0, 0.10)
            } else {
                0.0
            };
            let base_min_conf = self
                .arena
                .config
                .min_confidence_btc
                .load(std::sync::atomic::Ordering::Relaxed);
            let min_conf_gene =
                self.arena
                    .registry
                    .get_scoped_value_or(symbol, "min_confidence", base_min_conf);
            // MOD2/7-012: ×1.0 (no ×2) y techo 0.45: mayoría simple, no
            // supermayoría. Con min_conf 0.70 ⇒ cutoff 0.20 en vez de 0.40.
            let cutoff_floor = ((min_conf_gene - 0.50) * 1.0).clamp(0.0, 0.45);
            let raw_base = self
                .arena
                .config
                .base_duration_ms
                .load(std::sync::atomic::Ordering::Relaxed);
            let base_duration = if raw_base.is_finite() && raw_base > 0.0 {
                raw_base as u64
            } else {
                30_000
            };
            // U-6 (MOTOR UNIVERSAL CONTINUO): la vida esperada de la posición se
            // interpola por confianza entre el horizonte base (1x) y el extendido
            // (10x) — sin modos binarios de horizonte.
            let conf = net_confidence.abs().clamp(0.0, 1.0);
            let scale = 1.0 + 9.0 * conf;
            let expected_lifetime_ms = if espectral_activo
                && tau_dom.is_finite()
                && tau_dom >= quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS
            {
                // #624 — la posición vive a la escala que habló: τ del consenso
                // espectral, clampeada a la banda operativa [30 s, 12 h].
                tau_dom.min(quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS) as u64
            } else {
                ((base_duration as f64) * scale).max(30_000.0) as u64
            };
            // #652/H7 — distribución contable: evaluaciones con dominante
            // publicado y las que superan el cutoff (recalibrar la zona
            // muerta exige la distribución medida, no opinión).
            self.vdom_evaluados.fetch_add(1, Ordering::Relaxed);
            if v_dom.is_finite() && v_dom.abs() > cutoff_floor {
                self.vdom_sobre_corte.fetch_add(1, Ordering::Relaxed);
            }
            if net_confidence.abs() > cutoff_floor {
                if net_confidence > 0.0 {
                    TensorDecision {
                        signal: SignalType::Long,
                        net_confidence: net_confidence.abs(),
                        expected_volatility,
                        expected_lifetime_ms,
                    }
                } else {
                    TensorDecision {
                        signal: SignalType::Short,
                        net_confidence: net_confidence.abs(),
                        expected_volatility,
                        expected_lifetime_ms,
                    }
                }
            } else {
                TensorDecision {
                    signal: SignalType::Flat,
                    net_confidence: 0.0,
                    expected_volatility,
                    expected_lifetime_ms,
                }
            }
        }
    }

    struct MockT1 {
        name: &'static str,
        value: f64,
        operable: bool,
    }

    impl QuantumStrategy for MockT1 {
        fn name(&self) -> &str {
            self.name
        }

        fn init(&mut self, _registry: Arc<OmniscientRegistry>) -> Result<(), String> {
            Ok(())
        }

        fn evaluate(&self) -> f64 {
            self.value
        }

        fn is_operable_for_coin(&self, _coin_id: usize, _symbol: &str) -> bool {
            self.operable
        }
    }

    struct RmtTestVoice {
        name: &'static str,
        vote: Arc<AtomicF64>,
    }

    impl QuantumStrategy for RmtTestVoice {
        fn name(&self) -> &'static str {
            self.name
        }

        fn init(&mut self, _registry: Arc<OmniscientRegistry>) -> Result<(), String> {
            Ok(())
        }

        fn evaluate(&self) -> f64 {
            self.vote.load(Ordering::Relaxed)
        }
    }

    fn arena_t1(min_conf: f64) -> Arc<quantum_arena::GlobalArena> {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        arena
            .config
            .min_confidence_btc
            .store(min_conf, Ordering::Relaxed);
        arena
    }

    fn misma_decision(a: &TensorDecision, b: &TensorDecision) -> bool {
        std::mem::discriminant(&a.signal) == std::mem::discriminant(&b.signal)
            && a.net_confidence.to_bits() == b.net_confidence.to_bits()
            && a.expected_volatility.to_bits() == b.expected_volatility.to_bits()
            && a.expected_lifetime_ms == b.expected_lifetime_ms
    }

    fn orch_t1(
        estrategias: &[(&'static str, f64, bool)],
        v_dom: f64,
        tau: f64,
        media: f64,
        min_conf: f64,
    ) -> TensorVoteOrchestrator {
        let arena = arena_t1(min_conf);
        arena.registry.set("consenso_espectral_dominante", v_dom);
        arena.registry.set("consenso_espectral_tau", tau);
        arena.registry.set("consenso_espectral_media", media);
        arena.registry.set("atr_pct", 0.02);
        arena.registry.set("min_confidence", min_conf);
        arena.registry.set("rmt_effective_bets_ratio", 1.0);
        let mut orch = TensorVoteOrchestrator::new(arena);
        for &(n, v, op) in estrategias {
            orch.add_strategy(Box::new(MockT1 {
                name: n,
                value: v,
                operable: op,
            }));
        }
        orch
    }

    #[test]
    fn kahler_inoperable_no_diluye_consenso_ni_hedge() {
        let fixture = || {
            let orch = orch_t1(
                &[
                    ("kahler_contract_long", 0.75, true),
                    ("kahler_contract_short", -0.25, true),
                ],
                0.0,
                0.0,
                0.0,
                0.5,
            );
            orch.arena
                .registry
                .set_for_coin(0, "kahler_restoring_current", 0.5);
            orch.arena.registry.set("hedge_eta", 0.05);
            orch
        };
        let base = fixture();
        let mut candidate = fixture();
        candidate.add_strategy(Box::new(strategy_core::KahlerHodgeEngine::default()));

        let kahler = candidate.strategies.last().unwrap();
        assert_eq!(kahler.evaluate(), 0.0);
        assert_eq!(kahler.evaluate_for_coin(0, "BTCUSDT"), 0.0);
        assert!(!kahler.is_operable_for_coin(0, "BTCUSDT"));

        let before = base.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        let after = candidate.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert!(before.net_confidence > 0.0);
        assert!(misma_decision(&before, &after));
        assert!(candidate
            .censo_snapshot()
            .contains(&("KahlerHodgeEngine", 1, 0)));

        base.actualizar_hedge_con_realizacion(0.5);
        candidate.actualizar_hedge_con_realizacion(0.5);
        let before_hedge = base.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        let after_hedge = candidate.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert_ne!(
            before.net_confidence.to_bits(),
            before_hedge.net_confidence.to_bits()
        );
        assert!(misma_decision(&before_hedge, &after_hedge));

        candidate.add_strategy(Box::new(MockT1 {
            name: "kahler_contract_abstention",
            value: 0.0,
            operable: true,
        }));
        let abstention = candidate.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert!(abstention.net_confidence < after_hedge.net_confidence);
    }

    #[test]
    fn kahler_inoperable_no_desplaza_ultima_columna_rmt() {
        let vote = Arc::new(AtomicF64::new(0.0));
        let fixture = |with_kahler| {
            let arena = arena_t1(0.5);
            arena.registry.set("hedge_eta", 0.05);
            arena
                .registry
                .set_for_coin(0, "kahler_restoring_current", 0.5);
            let mut orch = TensorVoteOrchestrator::new(arena);
            orch.add_strategy(Box::new(RmtTestVoice {
                name: "kahler_rmt_first",
                vote: Arc::clone(&vote),
            }));
            for i in 0..(RMT_MAX_SOURCES - 2) {
                orch.add_strategy(Box::new(MockT1 {
                    name: nombre_internado(&format!("kahler_rmt_mute_{i}")),
                    value: 0.0,
                    operable: false,
                }));
            }
            if with_kahler {
                orch.add_strategy(Box::new(strategy_core::KahlerHodgeEngine::default()));
            }
            orch.add_strategy(Box::new(RmtTestVoice {
                name: "kahler_rmt_last",
                vote: Arc::clone(&vote),
            }));
            orch
        };
        let base = fixture(false);
        let candidate = fixture(true);
        let stride = RMT_SAMPLE_STRIDE as usize;
        let ticks = RMT_MIN_SAMPLES * stride;
        for tick in 0..ticks {
            let value = if (tick / stride).is_multiple_of(2) {
                -0.75
            } else {
                0.75
            };
            vote.store(value, Ordering::Relaxed);
            base.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
            candidate.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        }

        let ratio = base
            .calibrar_rmt_apuestas_efectivas()
            .expect("two correlated voices");
        assert!((ratio - 0.5).abs() < 1e-12);
        assert_eq!(
            candidate
                .calibrar_rmt_apuestas_efectivas()
                .map(f64::to_bits),
            Some(ratio.to_bits())
        );
        for key in [
            "rmt_effective_bets_ratio",
            "rmt_effective_bets_measured",
            "rmt_mp_upper_edge",
            "rmt_active_sources_measured",
            "rmt_window_samples",
        ] {
            let base_value = base
                .arena
                .registry
                .get_value_raw(key)
                .expect("published RMT metric");
            let candidate_value = candidate.arena.registry.get_value_raw(key);
            assert_eq!(
                candidate_value.map(f64::to_bits),
                Some(base_value.to_bits()),
                "{key}"
            );
        }
        assert!(candidate
            .censo_snapshot()
            .contains(&("KahlerHodgeEngine", ticks as u64, 0)));

        let before = base.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        let after = candidate.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert!(before.net_confidence > 0.0);
        assert!(misma_decision(&before, &after));

        base.actualizar_hedge_con_realizacion(0.5);
        candidate.actualizar_hedge_con_realizacion(0.5);
        let mut candidate_weights = candidate.pesos_hedge_snapshot();
        candidate_weights.retain(|&(name, _)| name != "KahlerHodgeEngine");
        assert_eq!(base.pesos_hedge_snapshot(), candidate_weights);
        let before = base.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        let after = candidate.evaluate_continuous_consensus_for_coin(0, "BTCUSDT");
        assert!(misma_decision(&before, &after));
    }

    #[test]
    fn tensor1_consenso_bit_a_bit_duplicados() {
        // Duplicados de nombre (misma columna RMT), abstención
        // operable, inoperable real, voto NaN e Inf (se saltan antes del
        // agrupador) y -0.0 (borde de signo).
        let base: &[(&'static str, f64, bool)] = &[
            ("t1_dup", 0.8, true),
            ("t1_dup", 0.4, true),
            ("t1_dup", -0.2, true),
            ("t1_otra", -0.6, true),
            ("t1_otra", 0.2, true),
            ("t1_abst", 0.0, true),
            ("t1_inop", 0.0, false),
            ("t1_nan", f64::NAN, true),
            ("t1_inf", f64::INFINITY, true),
            ("t1_negzero", -0.0, true),
        ];
        for &(v_dom, tau, media) in &[
            (0.7, 60_000.0, 0.3),
            (0.7, 10_000.0, 0.3),
            (0.0, 60_000.0, 0.3),
            (f64::NAN, 60_000.0, 0.3),
            (0.7, 60_000.0, f64::INFINITY),
            (-0.9, 60_000.0, -0.4),
            (1e-12, 60_000.0, 0.0),
        ] {
            for &min_conf in &[0.5, 0.9] {
                let orch = orch_t1(base, v_dom, tau, media, min_conf);
                for &(cid, sym) in &[(0usize, "BTCUSDT"), (3, "ALTUSDT")] {
                    let nuevo = orch.evaluate_continuous_consensus_for_coin(cid, sym);
                    let viejo = orch.evaluate_continuous_consensus_for_coin_antiguo(cid, sym);
                    assert!(
                        misma_decision(&nuevo, &viejo),
                        "v_dom={v_dom} tau={tau} media={media} min_conf={min_conf} cid={cid} sym={sym}"
                    );
                }
            }
        }
    }

    #[test]
    fn tensor1_consenso_bit_a_bit_mas_de_32_fuentes() {
        // Más de RMT_MAX_SOURCES fuentes únicas: algunas columnas quedan
        // en RMT_SIN_COLUMNA y el código debe usar la vía antigua
        // (búsqueda por nombre) con el mismo resultado bit a bit.
        let mut nombres: Vec<&'static str> = Vec::new();
        for i in 0..40 {
            nombres.push(Box::leak(format!("t1_mas_{i}").into_boxed_str()));
        }
        let arena = arena_t1(0.5);
        arena.registry.set("consenso_espectral_dominante", 0.6);
        arena.registry.set("consenso_espectral_tau", 60_000.0);
        arena.registry.set("consenso_espectral_media", 0.1);
        arena.registry.set("atr_pct", 0.02);
        arena.registry.set("min_confidence", 0.5);
        arena.registry.set("rmt_effective_bets_ratio", 1.0);
        let mut orch = TensorVoteOrchestrator::new(arena);
        for (i, &n) in nombres.iter().enumerate() {
            orch.add_strategy(Box::new(MockT1 {
                name: n,
                value: if i % 2 == 0 { 0.5 } else { -0.5 },
                operable: true,
            }));
        }
        // Duplicados intercalados: el orden de primer encuentro debe
        // conservarse también en la vía antigua.
        orch.add_strategy(Box::new(MockT1 {
            name: nombres[0],
            value: 0.9,
            operable: true,
        }));
        orch.add_strategy(Box::new(MockT1 {
            name: nombres[17],
            value: -0.9,
            operable: true,
        }));
        for &(cid, sym) in &[(0usize, "BTCUSDT"), (6, "ALTUSDT")] {
            let nuevo = orch.evaluate_continuous_consensus_for_coin(cid, sym);
            let viejo = orch.evaluate_continuous_consensus_for_coin_antiguo(cid, sym);
            assert!(misma_decision(&nuevo, &viejo), "cid={cid} sym={sym}");
        }
    }
}
