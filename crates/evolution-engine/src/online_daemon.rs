use parking_lot::RwLock;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use crate::return_evidence::{EvidenceEwma, ReturnEvidence, latch_degradation, summarize_returns};

const MIN_DELTAS_PERDIDA_INICIAL: usize = 5;
const MIN_DELTAS_STUDENT: usize = 20;

fn aviso_perdida_constante_postpromocion(evidencia: ReturnEvidence) -> Option<String> {
    (evidencia.n >= MIN_DELTAS_PERDIDA_INICIAL && evidencia.is_constant_loss()).then(|| {
        let fase = if evidencia.n < MIN_DELTAS_STUDENT {
            "inicial"
        } else {
            "vigilado"
        };
        format!(
            "[ROLLBACK EVIDENCE] Lote {fase} postpromocion de deltas iguales y negativos (n={}): activando degradacion y kill-switch.",
            evidencia.n
        )
    })
}

/// Estructura atómica que reside en la memoria compartida entre el Motor de Evolución y el Motor de Ejecución
#[derive(Clone)]
pub struct QuantumHotSwapState {
    pub has_new_genome: Arc<AtomicBool>,
    pub active_genome_id: Arc<AtomicUsize>,
    /// Legacy scalar: descriptive t-score, NaN when undefined. Prefer typed evidence.
    pub shadow_sharpe_ratio: Arc<RwLock<f64>>,
    pub shadow_return_evidence: Arc<RwLock<Option<ReturnEvidence>>>,
}

impl QuantumHotSwapState {
    pub fn new() -> Self {
        Self {
            has_new_genome: Arc::new(AtomicBool::new(false)),
            active_genome_id: Arc::new(AtomicUsize::new(0)),
            shadow_sharpe_ratio: Arc::new(RwLock::new(f64::NAN)),
            shadow_return_evidence: Arc::new(RwLock::new(None)),
        }
    }
}

impl Default for QuantumHotSwapState {
    fn default() -> Self {
        Self::new()
    }
}

use quantum_arena::GlobalArena;
use quantum_arena::genome::SuperGenotype;

/// Numerario de capital del PRE-SCREEN. No es una constante de decisión ni un
/// saldo: la simulación del pre-screen es puramente multiplicativa
/// (`cap += net_ret · cap · kelly`), de modo que `cap_final/cap_inicial` —y con
/// él `fitness::compute`, que sólo lee ese cociente en logaritmo— es INVARIANTE
/// frente a este valor. Cambiarlo no reordena a ningún candidato.
/// El JUEZ (`wf_evaluate_real`) no lo usa: arranca del capital VIVO del arena,
/// que `god_engine` extrae del balance real de la wallet por API (Demo y
/// Producción) con reintento fail-closed.
/// GLM 145: la invariancia está CERTIFICADA por
/// `tests/wf_numerario_invariancia_contract.rs` (13,0 / 100 / 1 000 / 1e6 dan
/// el mismo fitness), y el valor es parametrizable por `TG_WF_CAPITAL`
/// (precedente TG_SA_* de F1-122) para re-certificarla sin recompilar.
///
/// F1-089d (Sol): el valor por defecto es **1,0**, la unidad multiplicativa.
/// Antes era 13,0 —el «capital microscópico» del operador— y aunque era
/// numéricamente inocuo (invariante certificada), un 13,0 en el motor que
/// evoluciona estrategias se lee como un saldo ficticio y contradice la regla
/// de paridad: el capital REAL sólo entra por la wallet. La unidad neutra dice
/// la verdad: aquí no hay dólares, hay una escala.
const WF_INITIAL_CAPITAL_DEFAULT: f64 = 1.0;

/// Numeraire del pre-screen con override por entorno (TG_WF_CAPITAL).
/// Guardas CL-15: valor ausente/NaN/≤0 ⇒ default documentado, jamás pánico.
#[doc(hidden)]
pub fn wf_initial_capital() -> f64 {
    match std::env::var("TG_WF_CAPITAL") {
        Ok(txt) => match txt.trim().parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 => v,
            _ => WF_INITIAL_CAPITAL_DEFAULT,
        },
        Err(_) => WF_INITIAL_CAPITAL_DEFAULT,
    }
}

/// GLM 145 — evaluación de pre-screen EXTRAÍDA del bucle de mutación para
/// poder CERTIFICAR la invariancia del numeraire con un contrato real (el
/// test llama ESTA función, no una copia de la fórmula). Semántica idéntica
/// al bloque que sustituye: puramente multiplicativa en `capital`.
#[doc(hidden)]
pub fn prescreen_evaluate(
    tp: f64,
    sl: f64,
    kelly: f64,
    ml_thr_long: f64,
    ml_thr_short: f64,
    series: &[Vec<f64>],
    volatility: f64,
    roundtrip_fee: f64,
    capital: f64,
) -> f64 {
    let mut wf_wins = 0usize;
    let mut wf_losses = 0usize;
    let mut wf_capital = capital;
    let mut wf_peak = capital;
    let mut wf_dd = 0.0f64;

    for coin_ret in series {
        let n_returns = coin_ret.len();
        let train_end = (n_returns * 6) / 10;
        for i in train_end..n_returns {
            let r = coin_ret[i];
            let prev_r = if i > 0 { coin_ret[i - 1] } else { 0.0 };

            let prev_sigma = if volatility > 1e-12 {
                prev_r / volatility
            } else {
                0.0
            };
            let entry_bias = prescreen_entry_bias(prev_sigma, ml_thr_long, ml_thr_short);
            if entry_bias == 0.0 {
                continue;
            }

            let trade_ret = r * entry_bias;

            let eff_sigma = volatility.max(0.0005);
            let p_stop = if trade_ret <= -sl {
                1.0
            } else {
                let arg = (2.0 * sl * (sl + trade_ret)) / (eff_sigma * eff_sigma);
                (-arg.clamp(0.0, 50.0)).exp().clamp(0.0, 1.0)
            };
            let effective_ret = (-sl) * p_stop + trade_ret.min(tp) * (1.0 - p_stop);
            let net_ret = effective_ret - roundtrip_fee;

            wf_capital += net_ret * wf_capital * kelly;
            if wf_capital > wf_peak {
                wf_peak = wf_capital;
            }
            if wf_peak > 0.0 {
                wf_dd = wf_dd.max((wf_peak - wf_capital) / wf_peak);
            }
            if net_ret > 0.0 {
                wf_wins += 1;
            } else {
                wf_losses += 1;
            }
        }
    }

    let wf_trades = wf_wins + wf_losses;

    if wf_trades > 0 && (wf_trades as u32) < WF_MIN_TRADES {
        crate::fitness::compute_with_bayesian_prior(
            &crate::fitness::FitnessInputs {
                initial_capital: capital,
                final_capital: wf_capital,
                max_drawdown_pct: wf_dd,
                total_trades: wf_trades as u32,
                min_trades_required: WF_MIN_TRADES,
                oos_start_capital: wf_capital,
                oos_end_capital: wf_capital,
            },
            -0.05,
        )
    } else {
        crate::fitness::compute(&crate::fitness::FitnessInputs {
            initial_capital: capital,
            final_capital: wf_capital,
            max_drawdown_pct: wf_dd,
            total_trades: wf_trades as u32,
            min_trades_required: WF_MIN_TRADES,
            oos_start_capital: wf_capital,
            oos_end_capital: wf_capital,
        })
    }
}

/// C-10 / MOD3/5-012 (INFORME 14): mínimo estadístico de operaciones en la
/// ventana OOS del daemon. 3 trades en la partición fuera de muestra es el
/// mínimo para una señal direccional; por debajo, el genoma es INVIABLE
/// (D-654), no mediocre — la inacción no puede puntuar mejor que operar.
/// CERT-M8-H01: el mínimo era 3 — best-of-2000 sobre ≥3 OOS trades es
/// selección pura de estadística de orden (el mejor de 2000 tiradas de
/// 3 monedas supera cualquier umbral por azar). 30 es el mínimo de la
/// regla X-014 para significancia muestral básica.
const WF_MIN_TRADES: u32 = 30;

// CERT-M8-H01 — WALK-FORWARD CON EL MOTOR REAL. La simulación de momentum
// de abajo queda degradada a PRE-SCREEN (prior grueso, ventana corta); el
// JUEZ es GodEngineCore (consejo, ML gate, física de fees, envelope del
// host) — el MISMO mecanismo que opera, patrón shadow-forest + nativo.
const WF_REAL_TOP_K: usize = 24;
const WF_REAL_WINDOW: usize = 400;
const WF_REAL_MAX_COINS: usize = 8;
const WF_REAL_MICRO_TICKS: usize = 8;
/// CL-27 — duración de una barra del examen: `WF_REAL_MICRO_TICKS` micro-ticks
/// de 2 s. Las series del examen son retornos del MERCADO muestreados a este
/// reloj, así que cada retorno ocupa en el replay el tiempo que ocupó en vivo.
const WF_BAR_MS: u64 = WF_REAL_MICRO_TICKS as u64 * 2_000;

/// Numerario de precio del examen. Las series son de RETORNOS relativos, de
/// modo que el nivel de precio no afecta al PnL ni a la aptitud: sólo fija la
/// escala frente al tick del instrumento cuando el mercado vivo todavía no ha
/// publicado su propia rejilla (ver `WfMarketEnv::half_spread`).
const WF_SYNTH_PRICE_BASE: f64 = 100.0;

/// Tick del instrumento sintético WFD{i} del examen (en el numerario
/// `WF_SYNTH_PRICE_BASE`). Es la rejilla del examen mientras el universo vivo
/// no haya publicado la suya (`WfMarketEnv::tick_del_examen`).
const WF_SYNTH_TICK: f64 = 0.01;

struct RealWfOutcome {
    fitness: f64,
    net_returns: Vec<f64>,
    #[allow(dead_code)]
    trades: usize,
}

/// D-742 (DÉCIMA OLA) — EL ENTORNO DEL EXAMEN NO ES DEL EXAMINADO.
///
/// # Qué estaba mal
/// El semi-spread del mercado simulado salía del genoma evaluado
/// (`candidate.maker_spread_pct`): un mutante que declarase un spread menor
/// se examinaba en un mercado MÁS BARATO que sus competidores y ganaba por
/// eso, no por operar mejor. La presión selectiva apuntaba a «declara un
/// spread pequeño», que en vivo no abarata nada: el spread lo pone el libro.
/// El gen `maker_spread_pct` además entra en `omni[1]` (feature de spread que
/// el consejo lee), así que el candidato también se fabricaba su feature.
///
/// # Qué garantiza el arreglo
/// Todos los candidatos de la ronda se examinan con el MISMO entorno, medido
/// del arena vivo antes de clonar nada. Ningún campo de esta estructura
/// procede del genoma.
#[derive(Debug, Clone, Copy)]
pub struct WfMarketEnv {
    /// Semi-spread relativo (adimensional) observado en el libro vivo:
    /// mediana de (ask − bid)/(2·mid) sobre las monedas con cotización sana.
    /// Mediana y no media: un libro cruzado o rancio de un símbolo no
    /// contamina el examen de todos.
    pub observed_half_spread_pct: f64,
    /// Tick relativo (tick_size/mid) mediano del universo vivo. Es el paso de
    /// la rejilla de precios del exchange expresado sin unidades, de modo que
    /// transfiere a cualquier numerario de precio del examen.
    pub tick_pct: f64,
    /// Apalancamiento máximo PUBLICADO por el exchange (mediana del universo).
    /// Fija la mayor orden que el examen puede emitir y, con ella, la
    /// profundidad que el libro debe poder absorber.
    pub max_leverage: f64,
}

impl WfMarketEnv {
    /// Entorno neutro para un mercado del que no se ha observado nada todavía
    /// (arranque en frío). `max_leverage = 1` es la hipótesis más conservadora:
    /// un libro que sólo garantiza absorber el capital sin apalancar.
    pub fn unknown() -> Self {
        Self { observed_half_spread_pct: 0.0, tick_pct: 0.0, max_leverage: 1.0 }
    }

    /// Semi-spread efectivo. Es el observado en el mercado, con el piso físico
    /// de MEDIO TICK: ningún libro cotiza más fino que la rejilla de precios
    /// del instrumento, luego un spread menor que un tick es imposible.
    /// `exam_tick_pct` es la rejilla del propio instrumento del examen, usada
    /// sólo cuando el universo vivo aún no ha publicado ninguna.
    /// CL-88 (atr-2): tick del instrumento del examen, en el numerario
    /// `WF_SYNTH_PRICE_BASE`: la rejilla relativa del universo vivo
    /// (`tick_pct`) llevada a ese precio y, si aún no hay ninguna publicada,
    /// la del spec WFD. Antes el examen tomaba el tick del símbolo vivo que
    /// ocupa su slot (`tick_size_de(i)` lee `universe[i]`): con BTCUSDT
    /// (tick 0,1) en el slot, una serie de 100 USD tenía un piso de 10 pb en
    /// el ATR.
    #[inline]
    pub fn tick_del_examen(&self) -> f64 {
        if self.tick_pct.is_finite() && self.tick_pct > 0.0 {
            self.tick_pct * WF_SYNTH_PRICE_BASE
        } else {
            WF_SYNTH_TICK
        }
    }

    #[inline]
    pub fn half_spread(&self, exam_tick_pct: f64) -> f64 {
        let grid = if self.tick_pct > 0.0 { self.tick_pct } else { exam_tick_pct };
        self.observed_half_spread_pct.max(0.5 * grid.max(0.0))
    }

    /// Profundidad mostrada a CADA lado, en unidades base. Las series del
    /// examen sólo contienen retornos: no describen el racionamiento de cola,
    /// así que el examen supone un libro capaz de absorber la mayor orden que
    /// puede emitir — capital × apalancamiento máximo publicado / precio.
    /// Suponer menos sería inventar rechazos de fill que ningún dato sostiene.
    #[inline]
    pub fn depth_qty(&self, mid: f64, capital: f64) -> f64 {
        if mid <= 0.0 || !mid.is_finite() {
            return 0.0;
        }
        (capital.max(0.0) * self.max_leverage.max(1.0) / mid).max(0.0)
    }
}

/// Mediana (promedio de los dos centrales si n es par). Devuelve `None` con
/// muestra vacía — el llamador decide el fallback, aquí no se inventa un valor.
fn median(values: &[f64]) -> Option<f64> {
    let mut clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return None;
    }
    clean.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = clean.len();
    Some(if n % 2 == 1 {
        clean[n / 2]
    } else {
        0.5 * (clean[n / 2 - 1] + clean[n / 2])
    })
}

/// Mide el entorno de mercado con el que se examinará a TODOS los candidatos.
/// Se llama sobre el arena VIVO antes de lanzar la ronda; nada aquí depende de
/// ningún genoma.
pub fn observed_market_env(arena: &GlobalArena) -> WfMarketEnv {
    let mut half_spreads: Vec<f64> = Vec::new();
    let mut tick_pcts: Vec<f64> = Vec::new();
    let mut leverages: Vec<f64> = Vec::new();
    for (coin_id, coin) in arena.coins.iter().enumerate() {
        let bid = coin.spot_bid.load(Ordering::Relaxed);
        let ask = coin.spot_ask.load(Ordering::Relaxed);
        if !(bid > 0.0 && ask > bid) {
            continue;
        }
        let mid = 0.5 * (bid + ask);
        half_spreads.push((ask - bid) / (2.0 * mid));
        if let Some(spec) = quantum_arena::symbol_registry::try_spec(coin_id) {
            if spec.tick_size > 0.0 {
                tick_pcts.push(spec.tick_size / mid);
            }
            if spec.max_leverage > 0 {
                leverages.push(spec.max_leverage as f64);
            }
        }
    }
    let fallback = WfMarketEnv::unknown();
    WfMarketEnv {
        observed_half_spread_pct: median(&half_spreads)
            .unwrap_or(fallback.observed_half_spread_pct),
        tick_pct: median(&tick_pcts).unwrap_or(fallback.tick_pct),
        max_leverage: median(&leverages).unwrap_or(fallback.max_leverage),
    }
}

/// D-743 (DÉCIMA OLA) — PARTICIÓN TEMPORAL DEL EXAMEN.
///
/// Índice donde termina el entrenamiento y empieza la validación de una serie
/// de `len` observaciones. Corte por TIEMPO, sin barajar: el pasado entrena,
/// el futuro juzga.
///
/// La frontera es la mediana temporal, y eso NO es una fracción elegida a
/// mano: el punto que MAXIMIZA el tamaño de la partición menor — la que ata
/// la precisión de ambas estimaciones — es el punto medio. Cualquier otro
/// reparto empeora la peor de las dos muestras.
#[inline]
pub fn oos_split_index(len: usize) -> usize {
    len / 2
}

/// Longitud mínima de una serie para poder ser juzgada fuera de muestra: su
/// mitad de validación debe alcanzar el mínimo muestral que la aptitud exige
/// (`WF_MIN_TRADES`), y en el examen se cierra como mucho una operación por
/// barra. Por debajo, la serie no se examina — no se la juzga con menos
/// evidencia de la que el propio gate de viabilidad reclama.
#[inline]
pub fn wf_min_series_len() -> usize {
    2 * WF_MIN_TRADES as usize
}

/// CL-23 — series que el juez `wf_evaluate_real` puede juzgar: las de cada
/// moneda con al menos `wf_min_series_len()` observaciones (sus últimas
/// `WF_REAL_WINDOW`). Si ninguna llega, ninguna: la ronda no tiene nada que
/// juzgar. CL-27: ya no hay respaldo global — era la serie de deltas de PnL
/// del incumbente, que no es un precio (FMT-049). Una serie plana (precio
/// congelado, feed caído) tampoco se juzga: no contiene mercado.
pub fn series_del_examen(por_moneda: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let minimo = wf_min_series_len();
    por_moneda
        .iter()
        .filter(|sr| sr.len() >= minimo && sr.iter().any(|r| *r != 0.0))
        .map(|sr| sr[sr.len().saturating_sub(WF_REAL_WINDOW)..].to_vec())
        .collect()
}

/// CL-27 (FMT-049) — muestreo por RELOJ del precio de una moneda para el
/// examen. `ultimo` es el cierre de la barra anterior (instante, precio).
/// Devuelve el nuevo estado y, si se cerró una barra de `WF_BAR_MS`, su
/// retorno simple (el replay avanza el precio con `p·(1 + r)`). Un hueco de
/// más de cuatro barras (daemon parado, feed caído) reinicia la referencia
/// sin emitir: comprimirlo en una barra fabricaría un salto que no ocurrió en
/// ese tiempo.
pub fn barra_de_mercado(
    ultimo: Option<(u64, f64)>,
    ahora_ms: u64,
    precio: f64,
) -> (Option<(u64, f64)>, Option<f64>) {
    if !precio.is_finite() || precio <= 0.0 {
        return (ultimo, None);
    }
    match ultimo {
        None => (Some((ahora_ms, precio)), None),
        Some((t0, p0)) => {
            let dt = ahora_ms.saturating_sub(t0);
            if dt < WF_BAR_MS {
                (ultimo, None)
            } else if dt > 4 * WF_BAR_MS {
                (Some((ahora_ms, precio)), None)
            } else {
                (Some((ahora_ms, precio)), Some(precio / p0 - 1.0))
            }
        }
    }
}

/// Desviación típica poblacional de todos los retornos de las series.
fn volatilidad_de_series(series: &[Vec<f64>]) -> Option<f64> {
    let n = series.iter().map(Vec::len).sum::<usize>();
    if n == 0 {
        return None;
    }
    let media = series.iter().flatten().sum::<f64>() / n as f64;
    let var = series.iter().flatten().map(|r| (r - media).powi(2)).sum::<f64>() / n as f64;
    var.sqrt().is_finite().then(|| var.sqrt())
}

/// D-746 — pruebas acumuladas para la corrección por multiplicidad. Monótona
/// no decreciente y saturante: el número de experimentos realizados por el
/// proceso no puede bajar ni desbordar. Nunca devuelve 0 (el DSR necesita al
/// menos una prueba para que E[max SR] esté definido).
#[inline]
pub fn accumulated_trials(previas: usize, ronda: usize) -> usize {
    previas.saturating_add(ronda).max(ronda).max(1)
}

/// D-747 — estado de la ventana de vigilancia tras una promoción ACEPTADA por
/// el almacén. Devuelve `true` si la ventana se reinició.
///
/// Regla: la evidencia post-promoción describe al genoma que OPERA. Sólo se
/// descarta cuando ese genoma cambia. Re-registrar el mismo genoma (el
/// incumbente gana su propia ronda) no borra nada: de lo contrario el
/// watchdog de rollback jamás reúne las observaciones que necesita para
/// vencer y un genoma degradado sobrevive re-promoviéndose a sí mismo.
/// LXXXXI (A-H2 del barrido F5): ¿la generación ACTIVA del almacén es más
/// nueva que la que el watchdog vigila? Cubre promociones EXTERNAS al daemon
/// (cosecha del ShadowForest en el host, promoción manual): antes, la cosecha
/// promovía sin armar la vigilancia y el genoma cosechado corría SIN red de
/// seguridad post-promoción. Con esto el watchdog sigue a la generación activa,
/// quien sea que la haya promovido.
pub fn detectar_promocion_externa(
    activa: Option<u64>,
    vigilada: Option<u64>,
) -> Option<()> {
    match (activa, vigilada) {
        (Some(a), Some(v)) if a > v => Some(()),
        (Some(a), None) if a > 0 => Some(()),
        _ => None,
    }
}

pub fn armar_vigilancia(
    es_mismo_genoma: bool,
    promoted_generation: &mut Option<(u64, u64)>,
    post_promo_returns: &mut Vec<f64>,
    generation: u64,
    parent: u64,
) -> bool {
    if es_mismo_genoma {
        // El genoma que opera NO ha cambiado: la evidencia post-promoción
        // sigue describiéndolo y se conserva íntegra. Sólo si el watchdog no
        // estaba armado todavía (primera vez que se registra este genoma) se
        // arma ahora — sin borrar las observaciones ya recogidas — y se
        // conserva el par (generación, padre) original. Ese padre puede
        // llevar el MISMO genoma (re-registro): el destino real del rollback
        // lo resuelve `destino_de_rollback` (CL-25).
        if promoted_generation.is_none() {
            *promoted_generation = Some((generation, parent));
        }
        false
    } else {
        post_promo_returns.clear();
        *promoted_generation = Some((generation, parent));
        true
    }
}

/// Dirección de entrada del pre-examen a partir del momentum previo en sigmas.
///
/// CL-24: el umbral largo vive en [0,50; 0,95] y el corto en [0,05; 0,49]
/// (genes 22/23); en el núcleo un corto exige `p ≤ umbral corto`, así que su
/// exigencia es el ESPEJO `½ − umbral`. Antes se usaba `umbral − ½` también
/// para el corto: con el gen dentro de su banda salía siempre 0, el
/// pre-examen abría corto ante cualquier momentum negativo y la mutación del
/// gen 23 no movía su aptitud. Mismo invariante que `ml_gate_thresholds`.
pub fn prescreen_entry_bias(prev_sigma: f64, ml_thr_long: f64, ml_thr_short: f64) -> f64 {
    let (thr_long, thr_short) =
        god_engine_core::calibration::ml_gate_thresholds(ml_thr_long, ml_thr_short);
    let mom_long = (thr_long - 0.5) * 2.0;
    let mom_short = (0.5 - thr_short) * 2.0;
    if prev_sigma > mom_long {
        1.0
    } else if prev_sigma < -mom_short {
        -1.0
    } else {
        0.0
    }
}

/// CL-25 — generación a la que el watchdog debe volver: la más reciente del
/// linaje, desde `padre` hacia atrás, que NO lleva el genoma vigilado.
///
/// Cuando el incumbente gana su propia ronda, el almacén escribe otra
/// generación con el MISMO genoma cuyo padre es la anterior, también el mismo.
/// Con el watchdog desarmado (arranque, o tras un rollback) `armar_vigilancia`
/// guardaba ese par y el rollback «restauraba» el genoma degradado: borraba la
/// evidencia, anunciaba «padre restaurado» y no cambiaba nada. Ahora se salta
/// la cadena de re-registros hasta el genoma que el vigilado sustituyó. Si en
/// la cadena aparece un rollback, el vigilado YA es un genoma restaurado y lo
/// que hay detrás es justo el que se retiró por degradado: no hay destino.
pub fn destino_de_rollback(
    padre: u64,
    vigilado: &SuperGenotype,
    cargar: impl Fn(u64) -> Option<quantum_arena::genome_store::GenomeEnvelope>,
) -> Option<u64> {
    let mut generacion = padre;
    loop {
        let env = cargar(generacion)?;
        if !same_genome(&env.genome, vigilado) {
            return Some(env.generation);
        }
        if env.source == "rollback"
            || env.parent_generation == 0
            || env.parent_generation >= env.generation
        {
            return None;
        }
        generacion = env.parent_generation;
    }
}

/// Forma canónica de un genoma: su vector genético tras el roundtrip
/// `to_vector`/`from_vector`, que aplica los clamps y los invariantes (RR de
/// las curvas) de la fuente única R1.1. Dos genomas con la misma forma
/// canónica son EL MISMO genoma para el motor.
pub fn canonical_vector(g: &SuperGenotype) -> Vec<f64> {
    SuperGenotype::from_vector(&g.to_vector()).to_vector()
}

/// ¿Son el mismo genoma? Comparación EXACTA de la forma canónica. No hay
/// tolerancia que elegir: no se comparan dos medidas físicas sino el mismo
/// vector de parámetros pasado por la misma normalización.
pub fn same_genome(a: &SuperGenotype, b: &SuperGenotype) -> bool {
    let va = canonical_vector(a);
    let vb = canonical_vector(b);
    va.len() == vb.len() && va.iter().zip(vb.iter()).all(|(x, y)| x == y)
}

/// D-744 (DÉCIMA OLA) — RETORNO SOBRE EL CAPITAL DEL MOMENTO.
///
/// El retorno de una operación que alimenta Sharpe/DSR debe normalizarse por
/// el capital que estaba EN RIESGO al abrirla, no por el capital inicial de
/// la simulación. Con el capital inicial, una cuenta que dobla produce
/// retornos aparentes del doble para el mismo riesgo relativo, la varianza se
/// infla y el Sharpe queda sesgado por la trayectoria del capital en vez de
/// por la calidad de las decisiones. Sólo la serie de retornos geométricos es
/// aditiva en logaritmos y comparable entre tramos.
///
/// `capital_after` es el capital DESPUÉS de contabilizar `pnl_net`; el capital
/// en riesgo es por tanto `capital_after − pnl_net`.
#[inline]
pub fn trade_return_on_equity(pnl_net: f64, capital_after: f64) -> Option<f64> {
    let capital_before = capital_after - pnl_net;
    if !capital_before.is_finite() || capital_before <= 0.0 {
        return None;
    }
    let r = pnl_net / capital_before;
    if r.is_finite() { Some(r) } else { None }
}

/// F1-024: Resultado del cálculo de evaluación en hilo de trabajo desacoplado.
#[derive(Debug, Clone)]
pub struct ShadowEvalOutcome {
    pub best_genome: SuperGenotype,
    pub candidate_returns: Vec<f64>,
    pub trials_ronda: usize,
    pub current_shadow_sharpe: f64,
    pub genoma_activo: SuperGenotype,
    pub current_genome: SuperGenotype,
}

/// F1-026: Restaura los genes que no son observables en el examen walk-forward
/// del online_daemon (obi = 0.0, examen secuencial por moneda sin correlación cross-asset,
/// sin pase forward de red neuronal profunda en el examen).
/// Previene la deriva espuria (hitchhiking) de parámetros críticos de riesgo en producción.
pub fn restaurar_genes_no_observables_en_examen(
    candidate: &mut SuperGenotype,
    incumbent: &SuperGenotype,
) {
    candidate.weight_obi = incumbent.weight_obi;
    candidate.maker_obi_threshold = incumbent.maker_obi_threshold;
    candidate.maker_spread_pct = incumbent.maker_spread_pct;
    candidate.global_correlation_threshold = incumbent.global_correlation_threshold;
    candidate.topo_layer_1_activation = incumbent.topo_layer_1_activation;
    candidate.topo_layer_2_activation = incumbent.topo_layer_2_activation;
    candidate.tensor_dropout_rate = incumbent.tensor_dropout_rate;
    candidate.quantum_entropy_seed = incumbent.quantum_entropy_seed;
    // CL-162: el Kelly legado (genes 10 y 11) no fija el tamaño ni la pérdida
    // al stop de ninguna orden del examen (LH-04 o la orden mínima). El
    // pre-examen lo lee en `kelly_at_tau` y, sin esto, ordenaría a los
    // candidatos por una coordenada que en el examen real sólo elige el
    // apalancamiento de la orden mínima (D-130) y la puerta REJ_FEE_IMPACT.
    candidate.scalp_kelly_fraction = incumbent.scalp_kelly_fraction;
    candidate.swing_kelly_fraction = incumbent.swing_kelly_fraction;
}

/// F1-104 (Ø159, AGY): Asigna directamente los slots locales `0..n` para el examen
/// walk-forward sin mutar el `DYNAMIC_REGISTRY` global ni invocar `update_registry`.
/// Esto previene ~200 clones de Vec y llamadas a `nueva_generacion()` por ronda que
/// invalidaban la `piso_cache` del núcleo vivo en el hot-path (lib.rs:3760-3766).
fn wf_real_coin_ids(n: usize) -> Vec<usize> {
    (0..n).collect()
}

use god_engine_core::GodEngineCore;
use risk_engine::kelly_envelope::RiskEnvelope;

/// Estado mutable del replay walk-forward. Se conserva ENTRE la pasada de
/// entrenamiento y la de validación: el motor no se reinicia al cruzar la
/// frontera del examen, igual que en vivo nadie lo reinicia.
struct WfReplayState {
    ts: u64,
    vetoes: u64,
    avg_win: f64,
    avg_loss: f64,
    peak: f64,
    max_dd: f64,
    net_returns: Vec<f64>,
    pos_open_flags: [bool; quantum_arena::state::MAX_COINS],
    ruina: bool,
}

impl WfReplayState {
    fn new(capital: f64) -> Self {
        Self {
            ts: 60_000,
            vetoes: 0,
            avg_win: 0.0,
            avg_loss: 0.0,
            peak: capital,
            max_dd: 0.0,
            net_returns: Vec::new(),
            pos_open_flags: [false; quantum_arena::state::MAX_COINS],
            ruina: false,
        }
    }
}

/// Núcleo y arena del examen, con el genoma del candidato aplicado.
///
/// CL-88 (atr-2): los slots del examen son los del universo vivo, pero su
/// instrumento es el del examen. Cada moneda fija el tick del examen como
/// piso de resolución del ATR (`fijar_tick_propio`).
fn nucleo_del_examen(
    candidate: &SuperGenotype,
    initial_capital: f64,
    market: &WfMarketEnv,
    coin_ids: &[usize],
) -> (Arc<GlobalArena>, GodEngineCore) {
    // LG-28 (D-714): construir el arena en la pila de un hilo de tokio
    // (2 MiB) es lo que D-714 prohibió: con panic = "abort", desbordarla mata
    // el proceso vivo. `build_in_own_stack` usa un hilo con pila propia.
    // CL-142b: el arena nace del genoma del candidato; `build_in_own_stack`
    // leía el genoma activo del disco y lo anunciaba en el log en cada uno de
    // los 25 núcleos por ronda, para pisarlo justo después.
    let arena = GlobalArena::from_genome_in_own_stack(initial_capital, candidate);
    candidate.apply_to_arena(&arena);
    // CL-142: núcleo auxiliar, sin trazas en el log del host (25 por ronda).
    let mut core = GodEngineCore::new_auxiliar(arena.clone());
    let tick = market.tick_del_examen();
    for &c in coin_ids {
        core.fijar_tick_propio(c.min(quantum_arena::state::MAX_COINS - 1), tick);
    }
    (arena, core)
}

/// CL-142c: genoma que ve el núcleo del examen de `candidate`. Sólo lo usa la
/// prueba `cf6_arena_del_candidato`: el examen debe puntuar al candidato.
#[doc(hidden)]
pub fn genoma_del_examen(candidate: &SuperGenotype, market: &WfMarketEnv) -> SuperGenotype {
    let (arena, _core) = nucleo_del_examen(candidate, wf_initial_capital(), market, &[0]);
    SuperGenotype::current_from_arena(&arena)
}

/// CL-88 (atr-2): ATR relativo de la primera moneda del examen tras
/// reproducir `serie` entera sin puntuar, con el genoma por defecto. Sólo lo
/// usa la prueba `cf4_tick_del_examen`, que fija el universo vivo en su
/// propio proceso.
#[doc(hidden)]
pub fn atr_pct_del_examen(serie: &[f64], market: &WfMarketEnv) -> f64 {
    let coin_ids = wf_real_coin_ids(1);
    let coin_id = coin_ids[0].min(quantum_arena::state::MAX_COINS - 1);
    let capital = wf_initial_capital();
    let (arena, mut core) =
        nucleo_del_examen(&SuperGenotype::default(), capital, market, &coin_ids);
    let mut envelope = RiskEnvelope::new();
    let mut st = WfReplayState::new(capital);
    let mut precio = WF_SYNTH_PRICE_BASE;
    wf_replay_segment(
        &mut core, &arena, &mut envelope, &mut st, &mut precio, coin_id,
        serie, 0, serie.len(), market, capital, false,
    );
    core.feature_engines[coin_id].get_atr_pct()
}

/// F1-002: Generador pseudo-aleatorio determinista y reproducible sin heap allocations
/// para la perturbación browniana condicionada en el examen walk-forward.
#[inline]
pub fn pseudo_gaussian_noise(seed1: u64, seed2: u64, seed3: u64) -> f64 {
    let mut h = seed1
        .wrapping_mul(0x517cc1b727220a95)
        ^ seed2.wrapping_mul(0x4b7e1933)
        ^ seed3.wrapping_mul(0x9e3779b97f4a7c15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^= h >> 31;
    let u1 = ((h as i64) as f64) / (i64::MAX as f64);
    h = h.wrapping_add(0x9e3779b97f4a7c15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    let u2 = (((h as i64) as f64) / (i64::MAX as f64)).abs().max(1e-7);
    let r_bm = (-2.0 * u2.ln()).sqrt();
    let theta = 2.0 * std::f64::consts::PI * u1;
    (r_bm * theta.cos()).clamp(-3.0, 3.0)
}

/// Reproduce el tramo `[from, to)` de una serie contra el MOTOR REAL.
///
/// `puntua` separa las dos pasadas del walk-forward (D-743): en la de
/// ENTRENAMIENTO el motor calienta features, ML y envelope pero su resultado
/// NO entra en la aptitud; en la de VALIDACIÓN se contabilizan retornos,
/// drawdown y operaciones. El corte es temporal y sin barajar.
#[allow(clippy::too_many_arguments)]
fn wf_replay_segment(
    core: &mut GodEngineCore,
    arena: &Arc<GlobalArena>,
    envelope: &mut RiskEnvelope,
    st: &mut WfReplayState,
    price: &mut f64,
    coin_id: usize,
    rets: &[f64],
    from: usize,
    to: usize,
    market: &WfMarketEnv,
    capital_examen: f64,
    puntua: bool,
) {
    // Rejilla de precios del instrumento del examen — sólo se usa como piso
    // del spread cuando el universo vivo aún no ha publicado la suya.
    // CL-88 (atr-2): es la del examen, no la del símbolo vivo del slot.
    let tick_size = market.tick_del_examen();
    let to = to.min(rets.len());

    // F1-003: Captura causal de la instantánea macro congelada del registro
    let reg = &arena.registry;
    let macro_funding = reg.get_value_or("macro_funding", 0.0001).clamp(-0.01, 0.01);
    let macro_fear_greed = reg.get_value_or("macro_fear_greed", 50.0).clamp(0.0, 100.0);
    let macro_dxy = reg.get_value_or("macro_dxy", 100.0).clamp(50.0, 200.0);
    let macro_sp500 = reg.get_value_or("macro_sp500", 5000.0).clamp(1000.0, 10000.0);
    let macro_nasdaq = reg.get_value_or("macro_nasdaq", 18000.0).clamp(5000.0, 30000.0);
    let macro_vix = reg.get_value_or("macro_vix", 20.0).clamp(5.0, 100.0);
    let macro_gold = reg.get_value_or("macro_gold", 2500.0).clamp(500.0, 5000.0);

    let mut sum_r2 = 0.0;
    let mut n_r2 = 0u64;
    for ri in from..to {
        let r = rets[ri];
        let next_price = (*price * (1.0 + r)).max(1e-6);
        let base_price = *price;
        let mut prev_mid = base_price;
        // Varianza realizada expansiva de barras previas, sin piso ni tasa manual.
        let bar_sigma = if n_r2 == 0 {
            r.abs()
        } else {
            (sum_r2 / n_r2 as f64).sqrt()
        };
        let mut noises = [0.0; WF_REAL_MICRO_TICKS];
        let mut brownian_final = 0.0;
        for (t, noise) in noises.iter_mut().enumerate() {
            *noise = pseudo_gaussian_noise(ri as u64, t as u64, coin_id as u64);
            brownian_final += *noise;
        }
        let escala = bar_sigma / (WF_REAL_MICRO_TICKS as f64).sqrt();
        brownian_final *= escala;
        let mut brownian = 0.0;

        for t in 0..WF_REAL_MICRO_TICKS {
            st.ts += 2_000;
            let frac = (t + 1) as f64 / WF_REAL_MICRO_TICKS as f64;
            let drift_mid = base_price + (next_price - base_price) * frac;
            brownian += noises[t] * escala;
            let bridge = brownian - frac * brownian_final;
            let mid = if t == WF_REAL_MICRO_TICKS - 1 {
                next_price
            } else {
                (drift_mid + base_price * bridge).max(1e-6)
            };

            // D-742 — SPREAD DEL MERCADO, NO DEL EXAMINADO.
            let exam_tick_pct = if mid > 0.0 { tick_size / mid } else { 0.0 };
            let half_spread = market.half_spread(exam_tick_pct);
            let bid = mid * (1.0 - half_spread);
            let ask = mid * (1.0 + half_spread);

            // D-745 — LIBRO SIMÉTRICO, OBI NEUTRO.
            let depth = market.depth_qty(mid, capital_examen);
            let bid_qty = depth;
            let ask_qty = depth;
            let obi = 0.0f64;

            // F1-002: Clasificación del agresor por la REGLA DEL TICK (Lee & Ready):
            // fluctúa honestamente con el incremento local mid - prev_mid
            let is_buyer_maker = mid < prev_mid;
            prev_mid = mid;

            // F1-002: Fracción realista de volumen de trade en vez del 100% de la profundidad del libro
            let trade_qty = (depth * 0.125).max(0.0001);

            // F1-003: omni 54D causal — instantánea macro congelada sin síntesis espuria
            // y podadas las 9 escrituras huérfanas sin lector (omni[1],[13],[32],[34],[35],[39],[41],[43],[49])
            let mut omni = [0.0f64; 54];
            omni[11] = macro_funding;
            omni[14] = macro_fear_greed;
            omni[21] = macro_dxy;
            omni[22] = macro_sp500;
            omni[23] = macro_nasdaq;
            omni[24] = macro_vix;
            omni[26] = macro_gold;
            omni[30] = obi * 5.0;
            omni[31] = obi * 6.0;
            omni[33] = 0.0;

            let is_kline = t == WF_REAL_MICRO_TICKS - 1;
            let (_, closed) = core.process_event(
                coin_id, true, is_kline, true, mid, trade_qty,
                bid, ask, bid_qty, ask_qty, obi, 0.0, st.ts, false, &omni, is_buyer_maker,
            );
            // Envelope del host sobre cada entrada recién abierta
            let atr_now = core
                .feature_engines
                .get(coin_id)
                .map(|f| f.get_atr_pct())
                .unwrap_or(0.002);
            let was_open = st.pos_open_flags[coin_id];
            backtest_engine::booktick_replay::live_envelope_gate(
                arena, envelope, coin_id, mid, atr_now, was_open, &mut st.vetoes,
            );
            st.pos_open_flags[coin_id] = arena.coins[coin_id].positions.is_any_open();

            // F1-081: Registrar PnL neto individual directamente, erradicando la doble EMA.
            if let Some((_, pnl_net, _)) = closed {
                envelope.record_net_pnl(pnl_net);
                st.avg_win = envelope.avg_win;
                st.avg_loss = envelope.avg_loss;
                // D-744: normalizado por el capital del MOMENTO (el que estaba
                // en riesgo), no por el capital inicial de la simulación.
                if puntua {
                    let cap_after = arena.unified_capital.load(Ordering::Relaxed);
                    if let Some(ret) = trade_return_on_equity(pnl_net, cap_after) {
                        st.net_returns.push(ret);
                    }
                }
            }
        }
        sum_r2 += r * r;
        n_r2 += 1;
        *price = next_price;
        let cap = arena.unified_capital.load(Ordering::Relaxed);
        // El drawdown que puntúa es el de la ventana de VALIDACIÓN.
        if puntua {
            if cap > st.peak {
                st.peak = cap;
            }
            if st.peak > 0.0 {
                let dd = (st.peak - cap) / st.peak;
                if dd.is_finite() && dd > st.max_dd {
                    st.max_dd = dd;
                }
            }
        }
        if cap <= 0.0 {
            st.ruina = true;
            return;
        }
    }
}

/// Evalúa un candidato con el MOTOR REAL sobre micro-ticks Brownian-bridge
/// sintetizados de las series per-coin (contrato omni 54D causal, mismo
/// patrón que run_backtest_native). Envelope del host sobre cada entrada.
///
/// D-742 — `market` es el entorno MEDIDO del mercado, idéntico para todos los
/// candidatos de la ronda. Ningún parámetro del entorno sale del genoma.
/// D-743 — cada serie se parte por TIEMPO: la primera mitad entrena (calienta
/// el motor) y la segunda valida. La aptitud se calcula SÓLO sobre la
/// validación, con los capitales OOS reales. El motor NO se reinicia en la
/// frontera (features, ML y envelope llegan calientes, como en vivo) y cada
/// moneda conserva su precio; el reloj del examen sigue siendo monótono, pero
/// cada moneda ve un salto temporal al cruzar la frontera — el mismo tipo de
/// artefacto que ya producía el recorrido moneda-a-moneda anterior.
fn wf_evaluate_real(
    candidate: &SuperGenotype,
    series: &[Vec<f64>],
    initial_capital: f64,
    market: &WfMarketEnv,
) -> RealWfOutcome {
    // Una serie sólo es examinable si su mitad de validación alcanza el
    // mínimo muestral que la aptitud exige (ver `wf_min_series_len`).
    let min_len = wf_min_series_len();
    let mut ranked_series: Vec<&Vec<f64>> =
        series.iter().filter(|s| s.len() >= min_len).collect();
    ranked_series.sort_by_key(|s| std::cmp::Reverse(s.len()));
    ranked_series.truncate(WF_REAL_MAX_COINS);
    if ranked_series.is_empty() {
        return RealWfOutcome { fitness: f64::NEG_INFINITY, net_returns: Vec::new(), trades: 0 };
    }
    let coin_ids = wf_real_coin_ids(ranked_series.len());

    let (arena, mut core) = nucleo_del_examen(candidate, initial_capital, market, &coin_ids);
    let mut envelope = RiskEnvelope::new();
    let mut st = WfReplayState::new(initial_capital);
    let mut prices = vec![WF_SYNTH_PRICE_BASE; ranked_series.len()];

    // ── PASADA 1 — ENTRENAMIENTO (no puntúa) ─────────────────────────────
    for si in 0..ranked_series.len() {
        let rets = ranked_series[si];
        let coin_id = coin_ids[si].min(quantum_arena::state::MAX_COINS - 1);
        let split = oos_split_index(rets.len());
        wf_replay_segment(
            &mut core, &arena, &mut envelope, &mut st, &mut prices[si], coin_id,
            rets, 0, split, market, initial_capital, false,
        );
        if st.ruina {
            break;
        }
    }

    // Frontera del examen. El capital aquí es el punto de partida REAL de la
    // ventana fuera de muestra; los acumuladores que puntúan se reinician.
    let oos_start_capital = arena.unified_capital.load(Ordering::Relaxed);
    st.peak = oos_start_capital;
    st.max_dd = 0.0;
    st.net_returns.clear();

    // ── PASADA 2 — VALIDACIÓN (la única que puntúa) ──────────────────────
    if !st.ruina {
        for si in 0..ranked_series.len() {
            let rets = ranked_series[si];
            let coin_id = coin_ids[si].min(quantum_arena::state::MAX_COINS - 1);
            let split = oos_split_index(rets.len());
            wf_replay_segment(
                &mut core, &arena, &mut envelope, &mut st, &mut prices[si], coin_id,
                rets, split, rets.len(), market, initial_capital, true,
            );
            if st.ruina {
                break;
            }
        }
    }

    // LG-7 (Línea G, G049): lo abierto al final de cada tramo de validación
    // se valora a mercado con la fricción de salida taker. Antes quedaba
    // censurado: el capital del examen sólo cambia al cerrar, así que una
    // posición perdedora abierta al final no restaba aptitud ni drawdown.
    let oos_end_capital = arena.unified_capital.load(Ordering::Relaxed)
        + valor_a_mercado_de_lo_abierto(&arena, &coin_ids, &prices);
    if oos_end_capital.is_finite() && st.peak > 0.0 {
        let dd = (st.peak - oos_end_capital) / st.peak;
        if dd.is_finite() && dd > st.max_dd {
            st.max_dd = dd;
        }
    }
    let trades = st.net_returns.len();
    // D-743: la aptitud se mide ÍNTEGRAMENTE sobre la partición de validación
    // — capital inicial y final son los de esa ventana, y el mínimo de
    // operaciones (WF_MIN_TRADES, definido justamente como «mínimo en la
    // ventana OOS») se exige sobre ella. El rendimiento dentro de muestra ya
    // no puede comprar aptitud. `oos_start/oos_end` llevan esos mismos
    // capitales reales: el factor OOS vale 1 cuando la validación creció y
    // agrava el castigo cuando se degradó, que es su propósito.
    let fitness = crate::fitness::compute(&crate::fitness::FitnessInputs {
        initial_capital: oos_start_capital,
        final_capital: oos_end_capital,
        max_drawdown_pct: st.max_dd,
        total_trades: trades as u32,
        min_trades_required: WF_MIN_TRADES,
        oos_start_capital,
        oos_end_capital,
    });
    let _ = st.vetoes; // telemetría del envelope: contabilizada, no puntúa
    RealWfOutcome { fitness, net_returns: st.net_returns, trades }
}

/// LG-7 (Línea G, G049) — VALOR A MERCADO DE LAS RANURAS ABIERTAS DEL EXAMEN.
///
/// PnL bruto a `precios[i]` menos la comisión taker y el piso de
/// deslizamiento de la salida (los del genoma examinado), sumado sobre todas
/// las ranuras abiertas de las monedas del examen. La comisión de entrada ya
/// se descontó del capital al abrir. Una moneda sin precio finito positivo
/// no aporta (no se inventa un valor).
pub(crate) fn valor_a_mercado_de_lo_abierto(
    arena: &GlobalArena,
    coin_ids: &[usize],
    precios: &[f64],
) -> f64 {
    let taker = arena.config.live_taker_fee.load(Ordering::Relaxed);
    let deslizamiento = arena.config.base_slippage_floor.load(Ordering::Relaxed);
    let friccion = if taker.is_finite() && taker >= 0.0 { taker } else { 0.0 }
        + if deslizamiento.is_finite() && deslizamiento >= 0.0 { deslizamiento } else { 0.0 };
    let mut total = 0.0;
    for (i, &c) in coin_ids.iter().enumerate() {
        let precio = precios.get(i).copied().unwrap_or(f64::NAN);
        if !(precio.is_finite() && precio > 0.0) {
            continue;
        }
        let coin_id = c.min(quantum_arena::state::MAX_COINS - 1);
        let Some(coin) = arena.coins.get(coin_id) else { continue };
        for pos in coin.positions.slots() {
            if !pos.is_open() {
                continue;
            }
            let entrada = pos.entry_price.load(Ordering::Relaxed);
            let qty = pos.quantity.load(Ordering::Relaxed);
            if !(entrada.is_finite() && entrada > 0.0 && qty.is_finite() && qty > 0.0) {
                continue;
            }
            let bruto = if pos.is_long.load(Ordering::Relaxed) {
                (precio - entrada) * qty
            } else {
                (entrada - precio) * qty
            };
            total += bruto - precio * qty * friccion;
        }
    }
    total
}

/// D-689 (DÉCIMA OLA) — ARMADO EXPLÍCITO DE LA EVOLUCIÓN EN VIVO.
///
/// Los promotores en vivo cambiaban umbrales y genoma con evidencia de minutos:
/// la cosecha del Shadow Forest con 6,5 céntimos de ventaja sobre $13 y sin
/// mínimo de operaciones, y este daemon con una «confianza bayesiana» que con
/// N < 10 pasa casi siempre. La puerta del almacén valida sanidad (bounds y
/// RR), no rendimiento. Con la filosofía de D-651 y `MAINNET_ARMED`, ningún
/// proceso en vivo cambia umbrales ni genoma sin
/// `TG_LIVE_GENOME_EVOLUTION_ARMED=1`. La detección de deriva, el kill-switch
/// y el rollback post-promoción no dependen de este armado.
pub fn live_evolution_armed() -> bool {
    std::env::var("TG_LIVE_GENOME_EVOLUTION_ARMED")
        .map(|v| v.trim() == "1")
        .unwrap_or(false)
}

/// QO-E1 (QUINTA OLA): armado POR ENTORNO. El hallazgo central de la
/// auditoría evolutiva: `TG_LIVE_GENOME_EVOLUTION_ARMED` jamás se fijaba —
/// prod/history tenía 0 generaciones: el organismo NUNCA evolucionó pese
/// a tener los tres lazos cableados y sus redes de seguridad (rollback
/// t≤−2.0, kill-switch EWMA, validación de bounds/RR) vivas.
///
/// Semántica nueva:
/// - La variable explícita `TG_LIVE_GENOME_EVOLUTION_ARMED=1|0` MANDA
///   (siempre respetada — un operador puede armar prod a propósito).
/// - Sin variable: DEMO (TG_GENOME_ENV=demo) arma POR DEFECTO — es el
///   entorno de evaporación segura con capital de papel. Un kill-switch
///   de arming (`TG_LIVE_GENOME_EVOLUTION_DISARM=1`) permite apagarlo en
///   demo para A/B sin tocar el default.
/// - PROD sigue DESARMADO por defecto: la promoción demo→prod conserva el
///   paso humano (TG_GENOME_PROMOTE_ARMED) — doctrina D-651 intacta.
pub fn live_evolution_armed_for_env() -> bool {
    if let Ok(v) = std::env::var("TG_LIVE_GENOME_EVOLUTION_ARMED") {
        return v.trim() == "1";
    }
    if let Ok(v) = std::env::var("TG_LIVE_GENOME_EVOLUTION_DISARM") {
        if v.trim() == "1" {
            return false;
        }
    }
    std::env::var("TG_GENOME_ENV").map(|e| e.trim() == "demo").unwrap_or(false)
}

#[derive(Default)]
struct CoberturaTelemetria {
    interrumpida: bool,
    en_curso: bool,
    pendientes: usize,
}

impl CoberturaTelemetria {
    fn completa(&self) -> bool {
        !self.interrumpida && !self.en_curso
    }

    fn registrar(&mut self, lote: &storage_engine::mmap_bus::LoteTelemetria) {
        use storage_engine::mmap_bus::{FRAME_PREDICTION_VS_REALITY, SUBSYSTEM_TENSOR_PREDICTOR};
        self.en_curso = lote.en_curso;
        if lote.reinicio || !lote.omitidas.is_empty() {
            eprintln!(
                "[TELEMETRY] Generación {}, reinicio {}, {} tramas omitidas {:?}. Se conserva el modelo de esta sesión.",
                lote.generacion,
                lote.reinicio,
                lote.omitidas.len(),
                lote.omitidas
            );
            self.interrumpida = true;
        }
        if self.interrumpida {
            self.pendientes = 0;
            return;
        }
        // F1-004: sólo son avisos. Las etiquetas siguen entrando por sample_realized_returns.
        let avisos = lote
            .tramas
            .iter()
            .filter(|f| {
                f.subsystem_id == SUBSYSTEM_TENSOR_PREDICTOR
                    && f.frame_type == FRAME_PREDICTION_VS_REALITY
            })
            .count();
        self.pendientes = self.pendientes.saturating_add(avisos);
    }

    fn reentrenar(
        &mut self,
        observaciones: usize,
        iteracion: usize,
        entrenar: impl FnOnce() -> Result<(f64, f64), String>,
    ) -> Option<(f64, f64)> {
        if self.completa()
            && ((observaciones >= 10 && iteracion.is_multiple_of(20)) || self.pendientes >= 10)
        {
            let resultado = entrenar().ok()?;
            self.pendientes = 0;
            return Some(resultado);
        }
        None
    }
}

pub struct LiveEvolutionDaemon {
    pub state: QuantumHotSwapState,
    pub arena: Arc<GlobalArena>,
    pub iteration_count: usize,
    pub last_evolution: Instant,
    pub daemon_start_time: Instant,
    pub warmup_duration_secs: u64,
    pub is_demo: bool, // Identifica si estamos en Testnet para acelerar la evolución
    pub ledger: storage_engine::evolution_ledger::EvolutionLedger,
    pub champion_path: String,
    pub ewma_sharpe: f64, // Legacy view of descriptive t-score EWMA, NOT Sharpe.
    drift_evidence: EvidenceEwma,
    return_observation_revision: u64,
    pub forest: crate::online_random_forest::TrueOnlineRandomForest,
    cobertura: CoberturaTelemetria,
    /// F4.5: PnL realizado visto por coin en el ciclo anterior — para muestrear
    /// retornos de la ESTRATEGIA (deltas reales), no beta del mercado.
    pub last_realized_by_coin: std::collections::HashMap<usize, f64>,
    /// Rolling PnL-delta observations: not individually reconciled trade returns.
    pub returns_history: Vec<f64>,
    /// T-10 — retornos ETIQUETADOS por moneda: el walk-forward requiere que
    /// el momentum decida sobre el retorno de LA MISMA moneda (antes: el
    /// momentum de BTC decidía entradas sobre retornos de ETH — fitness
    /// cross-asset inválido).
    pub returns_by_coin: std::collections::HashMap<usize, Vec<f64>>,
    /// FASE 3 — watchdog de rollback: retornos posteriores a la última
    /// promoción y la generación promovida. Si el genoma nuevo demuestra edge
    /// NEGATIVO estadísticamente significativo, se revierte al padre.
    pub post_promo_returns: Vec<f64>,
    pub promoted_generation: Option<(u64, u64)>, // (generación, padre)
    /// Ω31 — Supermartingala de Ville para watchdog anytime-valid inmune a optional stopping.
    pub post_promo_ville: Option<crate::return_evidence::VigilanciaDegradacion>,
    /// D-746 (DÉCIMA OLA) — PRUEBAS ACUMULADAS PARA LA CORRECCIÓN POR
    /// MULTIPLICIDAD. El gate DSR recibía el literal `2_000` en cada ronda,
    /// como si cada evaluación de tres minutos fuese el primer experimento de
    /// la historia del proceso. La multiplicidad NO se reinicia: un daemon que
    /// lleva 40 rondas ha probado ~80 000 genomas y el máximo esperado bajo
    /// ruido crece con ln N. Este contador acumula los candidatos realmente
    /// evaluados desde el arranque del daemon.
    pub cumulative_trials: usize,
    /// CL-27 (FMT-049) — retornos del MERCADO por moneda, muestreados por
    /// reloj en barras de `WF_BAR_MS`: la entrada del examen y del
    /// pre-examen. Antes el examen reproducía `returns_by_coin` (deltas de PnL
    /// del incumbente) como si fueran precios: una racha perdedora del
    /// incumbente se convertía en una tendencia bajista limpia.
    pub market_returns_by_coin: std::collections::HashMap<usize, Vec<f64>>,
    market_last_bar: std::collections::HashMap<usize, (u64, f64)>,
    /// F1-024: Tarea asíncrona de evaluación shadow desacoplada del loop de 500ms
    pub eval_task: Option<tokio::task::JoinHandle<Option<ShadowEvalOutcome>>>,
}

impl LiveEvolutionDaemon {
    pub fn new(
        state: QuantumHotSwapState,
        arena: Arc<GlobalArena>,
        is_demo: bool,
        db_path: &str,
        champion_path: &str,
    ) -> Self {
        // En Testnet (Demo) calentamos rápido (60s), en Producción somos más rigurosos (15 min)
        let warmup = if is_demo { 60 } else { 900 };
        if let Some(parent) = std::path::Path::new(db_path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Some(parent) = std::path::Path::new(champion_path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let ledger = storage_engine::evolution_ledger::EvolutionLedger::new(db_path);
        Self {
            state,
            arena,
            iteration_count: 0,
            last_evolution: Instant::now(),
            daemon_start_time: Instant::now(),
            warmup_duration_secs: warmup,
            is_demo,
            ledger,
            champion_path: champion_path.to_string(),
            ewma_sharpe: 0.0,
            drift_evidence: EvidenceEwma::default(),
            return_observation_revision: 0,
            forest: crate::online_random_forest::TrueOnlineRandomForest::new(5000),
            cobertura: CoberturaTelemetria::default(),
            last_realized_by_coin: std::collections::HashMap::new(),
            returns_history: Vec::with_capacity(1024),
            returns_by_coin: std::collections::HashMap::new(),
            post_promo_returns: Vec::with_capacity(256),
            promoted_generation: None,
            post_promo_ville: None,
            cumulative_trials: 0,
            market_returns_by_coin: std::collections::HashMap::new(),
            market_last_bar: std::collections::HashMap::new(),
            eval_task: None,
        }
    }

    /// CL-27 — cierra, para cada moneda con precio, la barra de mercado del
    /// examen si ya transcurrió `WF_BAR_MS` (ver `barra_de_mercado`).
    pub fn sample_market_bars_at(&mut self, ahora_ms: u64) {
        for coin_id in 0..self.arena.coins.len() {
            let precio = self.arena.coins[coin_id].current_price.load(Ordering::Relaxed);
            let ultimo = self.market_last_bar.get(&coin_id).copied();
            let (estado, retorno) = barra_de_mercado(ultimo, ahora_ms, precio);
            if let Some(e) = estado {
                self.market_last_bar.insert(coin_id, e);
            }
            if let Some(r) = retorno {
                let ventana = self.market_returns_by_coin.entry(coin_id).or_default();
                ventana.push(r);
                if ventana.len() > WF_REAL_WINDOW {
                    ventana.drain(0..ventana.len() - WF_REAL_WINDOW);
                }
            }
        }
    }

    /// Ciclo asincrónico que corre paralelo al bot de producción
    /// Ingiere telemetría y entrena modelos clásicos auxiliares.
    /// F5.4: sin unwrap — telemetría ausente ⇒ ingesta deshabilitada con log,
    /// el resto del daemon (umbrales, drift) sigue vivo.
    pub async fn run_online_learning_loop(&mut self) {
        let mut telemetry_reader = Some(storage_engine::MmapTelemetryReader::new(
            quantum_arena::paths::data_join("telemetry.mmap"),
        ));
        // LXXXXIV (B-M3): sesión nueva = ventana de observación nueva — saltar
        // al head actual para NO re-ingresar frames de sesiones anteriores ya
        // aprendidos (duplicación sistemática del dataset del Shadow Forest).
        if let Some(reader) = telemetry_reader.as_mut() {
            match reader.skip_to_head() {
                Ok(n) if n > 0 => {
                    println!(
                        "⏭️ [TELEMETRY] sesión nueva: {n} frames de corridas previas NO re-ingeridos (B-M3)"
                    );
                }
                Ok(_) => {}
                Err(e) => {
                    self.cobertura.interrumpida = true;
                    eprintln!(
                        "⚠️ [TELEMETRY] Sin continuidad inicial ({e}). Se conserva el modelo."
                    );
                }
            }
        }

        let mut telemetry_read_failed = false;

        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let ahora_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);

            // Ingest Telemetry into the Shadow Forest
            if let Some(reader) = telemetry_reader.as_mut() {
                match reader.read_latest_frames() {
                    Ok(lote) => {
                        if telemetry_read_failed {
                            println!("ℹ️ [TELEMETRY] lectura recuperada; continuidad histórica NO acreditada");
                            telemetry_read_failed = false;
                        }
                        self.cobertura.registrar(&lote);
                    }
                    Err(error) => {
                        if !telemetry_read_failed {
                            eprintln!("⚠️ [TELEMETRY] evidencia no disponible: {error}; no equivale a cero observaciones");
                        }
                        self.cobertura.interrumpida = true;
                        telemetry_read_failed = true;
                    }
                }
            }

            // Reentrenar periódicamente el Shadow Forest cuando hay suficientes observaciones
            let obs_count = self
                .forest
                .observations
                .read()
                .map(|o| o.len())
                .unwrap_or(0);
            if let Some((acc, mse)) =
                self.cobertura
                    .reentrenar(obs_count, self.iteration_count, || {
                        self.forest.retrain_models()
                    })
            {
                println!(
                    "🌲 [SHADOW RANDOM FOREST] Reentrenado con éxito sobre {} observaciones! Accuracy: {:.2}%, MSE: {:.6}",
                    obs_count,
                    acc * 100.0,
                    mse
                );
            }

            // Aplicar thresholds óptimos del Shadow Forest a la Arena ÚNICAMENTE cuando está entrenado
            // D-689: y sólo con la evolución en vivo armada; sin armar, el bosque
            // aprende pero no sobrescribe los umbrales del genoma validado.
            // CL-18: sólo si la calibración identificó umbrales; si no, los
            // genes del genoma validado siguen gobernando la puerta ML.
            let calibrados = if self.forest.is_trained() && live_evolution_armed_for_env() {
                self.forest.get_optimal_thresholds()
            } else {
                None
            };
            if let Some((opt_l, opt_s)) = calibrados {
                self.arena
                    .registry
                    .set("forest_calibrated_threshold_long", opt_l as f64);
                self.arena
                    .registry
                    .set("forest_calibrated_threshold_short", opt_s as f64);

                // F1-025: Sólo almacenar en arena si NO hay un genoma recién promovido bajo vigilancia de watchdog activa.
                // Sobrescribir umbrales durante la ventana de evaluación degrada artificialmente el nuevo genoma.
                if self.promoted_generation.is_none() {
                    self.arena
                        .config
                        .ml_threshold_long
                        .store(opt_l as f64, Ordering::Relaxed);
                    self.arena
                        .config
                        .ml_threshold_short
                        .store(opt_s as f64, Ordering::Relaxed);
                }
            }

            // QO-E2a — EL APRENDIZAJE QUE DECIDE: el forest entrenado
            // PREDICE por símbolo (predict_6d, antes cero callers) y
            // publica al registry `forest6_prob`/`forest6_acc`. El core
            // modula la confianza de las entradas cuando el forest está
            // entrenado (acc > 0.55) y en DESACUERDO con la intención —
            // el aprendizaje deja de ser espectador de su propia señal.
            if self.forest.is_trained() {
                let acc = *self.forest.last_accuracy.read().unwrap_or_else(|e| e.into_inner());
                if acc.is_finite() && acc > 0.0 {
                    let reg = &self.arena.registry;
                    for coin_id in 0..self.arena.coins.len() {
                        let coin = &self.arena.coins[coin_id];
                        let spot_bid = coin.spot_bid.load(std::sync::atomic::Ordering::Relaxed);
                        let spot_ask = coin.spot_ask.load(std::sync::atomic::Ordering::Relaxed);
                        let spread_bps = if spot_bid > 0.0 && spot_ask > spot_bid {
                            ((spot_ask - spot_bid) / spot_bid * 10_000.0).clamp(0.0, 500.0)
                        } else {
                            1.0
                        };
                        let features = [
                            reg.get_for_coin_or(coin_id, "orderbook_imbalance", 0.0)
                                .clamp(-1.0, 1.0),
                            reg.get_for_coin_or(coin_id, "price_acceleration", 0.0)
                                .clamp(-10.0, 10.0),
                            spread_bps,
                            reg.get_for_coin_or(coin_id, "atr_pct", 0.002).clamp(0.0, 1.0),
                            coin.hurst_exponent
                                .load(std::sync::atomic::Ordering::Relaxed)
                                .clamp(0.0, 1.0),
                            reg.get_for_coin_or(coin_id, "price_velocity", 0.0)
                                .clamp(-10.0, 10.0),
                        ];
                        if let Some((prob, _pnl)) = self.forest.predict_6d(features) {
                            reg.set_for_coin(coin_id, "forest6_prob", prob);
                            reg.set_for_coin(coin_id, "forest6_acc", acc);
                            reg.set_for_coin(coin_id, "forest6_ts_ms", ahora_ms as f64);
                        }
                    }
                }
            }


            // Muestrear retornos realizados en tiempo real tras cada tick de 500ms
            self.sample_realized_returns();
            // CL-27: y el precio de mercado por reloj, entrada del examen.
            self.sample_market_bars_at(ahora_ms);

            // FASE 3: watchdog de rollback post-promoción
            self.check_post_promotion_degradation();

            self.iteration_count += 1;

            // F1-024: Pollear tarea asíncrona de evaluación shadow desacoplada sin bloquear el loop de 500ms
            if let Some(task) = &mut self.eval_task {
                if task.is_finished() {
                    if let Some(handle) = self.eval_task.take() {
                        if let Ok(Some(outcome)) = handle.await {
                            self.apply_eval_outcome(outcome);
                        }
                    }
                }
            }

            // Cada 3 minutos (o 60s en Demo) validamos si el entorno cambió
            let eval_interval = if self.is_demo { 60 } else { 180 };
            if self.eval_task.is_none() && self.last_evolution.elapsed() > Duration::from_secs(eval_interval) {
                self.last_evolution = Instant::now();
                self.spawn_shadow_evaluation();
            }
        }
    }

    fn sample_realized_returns(&mut self) {
        let capital = self
            .arena
            .unified_capital
            .load(std::sync::atomic::Ordering::Relaxed);

        for coin_id in 0..self.arena.coins.len() {
            let coin = &self.arena.coins[coin_id];
            let realized = coin
                .metrics
                .pnl_realized
                .load(std::sync::atomic::Ordering::Relaxed);

            if let Some(&prev) = self.last_realized_by_coin.get(&coin_id) {
                let delta = realized - prev;
                if delta.abs() > 0.0 && capital > 0.0 {
                    // D-744 — MISMA NORMALIZACIÓN QUE EL EXAMEN. `capital` es
                    // el saldo leído DESPUÉS de contabilizar `delta`, así que
                    // dividir por él medía el retorno contra un capital que ya
                    // incluye la propia ganancia (lo infravalora) o del que ya
                    // se restó la propia pérdida (la sobrevalora). El
                    // denominador correcto es el capital EN RIESGO al abrir:
                    // `capital − delta`. Con micro-capital ($13) el sesgo no
                    // es despreciable — una operación de +1 USD daba 7,7 % en
                    // vez del 8,3 % real — y estos retornos alimentan el
                    // Sharpe RANSAC y el watchdog de rollback.
                    //
                    // Aproximación declarada: si varias monedas cierran entre
                    // dos muestreos, `capital − delta` sólo es exacto para la
                    // última; el resto queda con el mismo error de signo que
                    // tenía antes, más pequeño. No se inventa un reparto que
                    // los datos del arena no permiten reconstruir.
                    let Some(ret) = trade_return_on_equity(delta, capital) else {
                        self.last_realized_by_coin.insert(coin_id, realized);
                        continue;
                    };
                    {
                        self.returns_history.push(ret);
                        self.return_observation_revision = self.return_observation_revision.saturating_add(1);
                        let coin_window = self.returns_by_coin.entry(coin_id).or_default();
                        coin_window.push(ret);
                        if coin_window.len() > 400 {
                            coin_window.drain(0..coin_window.len() - 400);
                        }
                        // FASE 3 + Ω31: evidencia post-promoción para el watchdog clásico y anytime-valid.
                        if self.promoted_generation.is_some() {
                            self.post_promo_returns.push(ret);
                            if let Some(ville) = self.post_promo_ville.as_mut() {
                                // R7-R6-IG-1: Escala unitaria canónica de riesgo por operación:
                                // `ret` en trade_return_on_equity se normaliza por el riesgo efectivo medido
                                // de la orden (`arena.riesgo_por_operacion`), convirtiendo los retornos en
                                // R-múltiplos reales. Si aún no está medido, recurre a la configuración del
                                // arena antes de caer al suelo numérico de 2% (0.02).
                                let unit_risk = {
                                    let measured_risk = self.arena.riesgo_por_operacion.load(std::sync::atomic::Ordering::Relaxed);
                                    if measured_risk.is_finite() && measured_risk > 1e-5 {
                                        measured_risk
                                    } else {
                                        let cfg_risk = self.arena.config.scalp_sl_base.load(std::sync::atomic::Ordering::Relaxed);
                                        if cfg_risk.is_finite() && cfg_risk > 1e-5 {
                                            cfg_risk
                                        } else {
                                            0.02
                                        }
                                    }
                                };
                                // LF-3: la vigilancia acota el soporte en [−1, RR máx]
                                // (`nueva_vigilancia_ville`); recortar aquí a +1 R
                                // vigilaba la tasa de acierto contra 0,5, no la esperanza.
                                let normalized_ret = ret / unit_risk;
                                ville.observe_r(normalized_ret);
                            }
                        }

                        // F1-004: Ingesta causal con rasgos fotografiados en la APERTURA.
                        // Erradica la fuga temporal post-hoc donde el bosque aprendía con microestructura
                        // post-movimiento leída del registro tras el cierre.
                        if self.cobertura.interrumpida {
                            // Ingerir un cierre también ajusta el GBDT en línea, aun sin reentreno.
                            let _ = coin.take_last_closed_trade();
                        } else if let Some(record) = coin.take_last_closed_trade() {
                            self.forest.shadow_evaluate_with_features_dir(
                                record.entry_shadow_features,
                                record.net_pnl_pct,
                                record.is_long,
                            );
                        } else {
                            // Fallback causal pre-movimiento para eventos sintéticos/reconciliados sin snapshot previo
                            let reg = &self.arena.registry;
                            let spot_bid = coin.spot_bid.load(std::sync::atomic::Ordering::Relaxed);
                            let spot_ask = coin.spot_ask.load(std::sync::atomic::Ordering::Relaxed);
                            let spread_bps = if spot_bid > 0.0 && spot_ask > spot_bid {
                                ((spot_ask - spot_bid) / spot_bid * 10_000.0).clamp(0.0, 500.0)
                            } else {
                                1.0
                            };
                            let is_long = coin
                                .positions
                                .slots()
                                .iter()
                                .find(|p| p.is_open())
                                .map(|p| p.is_long.load(std::sync::atomic::Ordering::Relaxed))
                                .unwrap_or_else(|| {
                                    coin.positions
                                        .slot_0
                                        .is_long
                                        .load(std::sync::atomic::Ordering::Relaxed)
                                });
                            let features = [
                                reg.get_for_coin_or(coin_id, "orderbook_imbalance", 0.0)
                                    .clamp(-1.0, 1.0),
                                reg.get_for_coin_or(coin_id, "price_acceleration", 0.0)
                                    .clamp(-10.0, 10.0),
                                spread_bps,
                                reg.get_for_coin_or(coin_id, "atr_pct", 0.002).clamp(0.0, 1.0),
                                coin.hurst_exponent
                                    .load(std::sync::atomic::Ordering::Relaxed)
                                    .clamp(0.0, 1.0),
                                reg.get_for_coin_or(coin_id, "price_velocity", 0.0)
                                    .clamp(-10.0, 10.0),
                            ];
                            self.forest.shadow_evaluate_with_features_dir(features, ret, is_long);
                        }
                    }
                }
            }
            self.last_realized_by_coin.insert(coin_id, realized);
        }

        // Bound to 1000 observed PnL deltas, not necessarily 1000 trades.
        if self.returns_history.len() > 1000 {
            let drain_count = self.returns_history.len() - 1000;
            self.returns_history.drain(0..drain_count);
        }
        if self.post_promo_returns.len() > 500 {
            let drain_count = self.post_promo_returns.len() - 500;
            self.post_promo_returns.drain(0..drain_count);
        }
    }

    /// FASE 3 — Watchdog de rollback automático: si el genoma recién
    /// promovido cruza la política heurística de degradación
    /// (t descriptivo <= -2.0 con >= 20 deltas post-promoción),
    /// revierte al padre vía el embudo versionado y lo reaplica al arena.
    /// Es el complemento operativo del gate de `promote`: sanidad antes,
    /// rendición de cuentas después.
    /// LF-3: vigilancia de degradación con el soporte de la geometría vigente.
    /// Los retornos llegan en R-múltiplos (riesgo al stop = 1 R): por abajo el
    /// soporte es −1 R y por arriba el TP/SL máximo de las curvas del genoma
    /// en la banda operable [τ rápida, τ lenta].
    fn nueva_vigilancia_ville(&self) -> Option<crate::return_evidence::VigilanciaDegradacion> {
        use quantum_arena::temporal_spectrum::{TAU_ANCHOR_FAST_MS, TAU_ANCHOR_SLOW_MS};
        let cfg = &self.arena.config;
        let soporte = crate::return_evidence::soporte_superior_en_r(&[
            (cfg.tp_at_tau(TAU_ANCHOR_FAST_MS), cfg.sl_at_tau(TAU_ANCHOR_FAST_MS)),
            (cfg.tp_at_tau(TAU_ANCHOR_SLOW_MS), cfg.sl_at_tau(TAU_ANCHOR_SLOW_MS)),
        ]);
        crate::return_evidence::VigilanciaDegradacion::new(0.05, 0.05, 0.50, soporte).ok()
    }

    fn check_post_promotion_degradation(&mut self) {
        let Some((generation_id, parent)) = self.promoted_generation else {
            return;
        };
        // R7-R6-EV-1: la vigilancia anytime-valid de Ville no espera al tamaño
        // asintótico N >= 20: es válida en cualquier tiempo de parada. Con LF-3
        // su velocidad depende de la magnitud de la pérdida (−0,67 R por
        // operación: ~27 operaciones; −0,19 R: cientos) y su error tipo I
        // (revertir un genoma con esperanza ≥ 0) queda acotado por α.
        let ville_degraded = self
            .post_promo_ville
            .as_ref()
            // LF-3: degradación = evidencia anytime-valid contra E[X] ≥ 0
            // (falsa reversión ≤ α). La caída del 50 % desde el pico de un
            // e-proceso a favor revertía también genomas rentables.
            .map(|v| v.degradada())
            .unwrap_or(false);

        // Prueba Studentizada descriptiva asintótica (requiere N >= 20 para estabilidad de varianza)
        let mut t_stat_opt: Option<f64> = None;
        let mut t_stat_degraded = false;

        if self.post_promo_returns.len() >= MIN_DELTAS_STUDENT {
            match summarize_returns(&self.post_promo_returns) {
                Ok(evidence) => {
                    if let Some(t) = evidence.studentized() {
                        t_stat_opt = Some(t);
                        t_stat_degraded = t <= -2.0;
                    } else if let Some(aviso) = aviso_perdida_constante_postpromocion(evidence) {
                        self.arena.latch_degradacion.store(true, Ordering::SeqCst);
                        let _ = latch_degradation(&self.arena.kill_switch_active, true);
                        eprintln!("{aviso}");
                        t_stat_degraded = true;
                    }
                }
                Err(error) => {
                    eprintln!(
                        "[ROLLBACK EVIDENCE] Lote inválido: {error:?}; no se inventa un t-stat."
                    );
                }
            }
        } else if self.post_promo_returns.len() >= MIN_DELTAS_PERDIDA_INICIAL
            && let Ok(evidence) = summarize_returns(&self.post_promo_returns)
            && let Some(aviso) = aviso_perdida_constante_postpromocion(evidence)
        {
            // Los deltas de PnL pueden agregar cierres y coexistir en el mismo sondeo.
            self.arena.latch_degradacion.store(true, Ordering::SeqCst);
            let _ = latch_degradation(&self.arena.kill_switch_active, true);
            eprintln!("{aviso}");
            t_stat_degraded = true;
        }

        if t_stat_degraded || ville_degraded {
            use quantum_arena::genome_store::GenomeEnvelope;
            let destino = GenomeEnvelope::load_generation(generation_id)
                .ok()
                .and_then(|vigilado| {
                    destino_de_rollback(parent, &vigilado.genome, |g| {
                        GenomeEnvelope::load_generation(g).ok()
                    })
                });
            let t_repr = t_stat_opt
                .map(|t| format!("{:.2}", t))
                .unwrap_or_else(|| "N/A".to_string());
            println!(
                "🚨 [ROLLBACK WATCHDOG] Generación {} degradada: t-stat {}, ville_degraded: {} sobre {} obs post-promoción. Destino del rollback: {:?} (padre registrado {}).",
                generation_id,
                t_repr,
                ville_degraded,
                self.post_promo_returns.len(),
                destino,
                parent
            );
            match destino.map(|d| (d, GenomeEnvelope::rollback(d))) {
                Some((d, Ok(env))) => {
                    env.genome.apply_to_arena(&self.arena);
                    println!(
                        "✅ [ROLLBACK WATCHDOG] Generación {} restaurada y aplicada al arena (nueva generación {}).",
                        d, env.generation
                    );
                    // QO-E2d — LEDGER: el rollback también se registra.
                    self.ledger.save_weight(
                        0,
                        format!("gen_rollback_{}", d),
                        "rollback".to_string(),
                        -1.0,
                    );
                }
                Some((d, Err(e))) => println!(
                    "⚠️ [ROLLBACK WATCHDOG] Rollback a la generación {} falló: {}. El genoma degradado sigue activo — INTERVENCIÓN MANUAL.",
                    d, e
                ),
                None => println!(
                    "⚠️ [ROLLBACK WATCHDOG] El linaje no tiene un genoma distinto al que volver (o el vigilado ya es un rollback). El genoma degradado sigue activo — INTERVENCIÓN MANUAL."
                ),
            }
            // Watchdog consumido: no re-revertir en cada ciclo sobre la misma evidencia.
            self.promoted_generation = None;
            self.post_promo_returns.clear();
            self.post_promo_ville = None;
        }
    }

    /// F1-024: Desacoplamiento asíncrono de la evaluación shadow.
    /// Prepara el entorno y lanza la búsqueda evolutiva walk-forward en `tokio::task::spawn_blocking`
    /// sin bloquear el event loop de 500 ms de `run_online_learning_loop`.
    pub fn spawn_shadow_evaluation(&mut self) {
        if self.eval_task.is_some() || !self.cobertura.completa() {
            return;
        }

        // FASE 3: Dynamic Batch Sizing adaptativo a la memoria del sistema
        let _batch_size = 5000;

        self.sample_realized_returns();

        // Retain the former estimator's minimum as a consumer policy, not a
        // significance theorem. These are PnL deltas, not identified trades.
        if self.returns_history.len() < 10 {
            return;
        }
        let evidence = match summarize_returns(&self.returns_history) {
            Ok(evidence) => evidence,
            Err(error) => {
                *self.state.shadow_return_evidence.write() = None;
                *self.state.shadow_sharpe_ratio.write() = f64::NAN;
                eprintln!(
                    "[EVOLUTION EVIDENCE] Lote inválido: {error:?}; sin búsqueda ni promoción."
                );
                return;
            }
        };
        *self.state.shadow_return_evidence.write() = Some(evidence);
        *self.state.shadow_sharpe_ratio.write() = evidence.studentized().unwrap_or(f64::NAN);
        let elapsed_warmup = self.daemon_start_time.elapsed().as_secs();
        if elapsed_warmup < self.warmup_duration_secs {
            println!(
                "[WARMUP POLICY] {}/{} segundos. Evidencia descriptiva: {:?}.",
                elapsed_warmup, self.warmup_duration_secs, evidence.statistic
            );
            return;
        }
        let Some(current_shadow_sharpe) = evidence.studentized() else {
            if evidence.n >= 25 {
                let degradado = evidence.is_constant_loss();
                if degradado {
                    self.arena.latch_degradacion.store(true, Ordering::SeqCst);
                }
                if latch_degradation(&self.arena.kill_switch_active, degradado) {
                    eprintln!(
                        "[DRIFT EVIDENCE] Pérdidas constantes observadas: kill-switch armado. No es un p-valor ni un Sharpe."
                    );
                }
            }
            return; // Zero dispersion cannot feed a fabricated promotion score.
        };
        println!(
            "[ONLINE EVOLUTION] {} deltas de PnL observados; media studentizada descriptiva: {:.2}",
            self.returns_history.len(),
            current_shadow_sharpe
        );
        // FMT-055/056: smooth only NEW observation revisions. Overlapping windows
        // are not independent evidence; this threshold is a policy, not a p-value.
        if self.returns_history.len() >= 25 {
            if let Err(error) = self.drift_evidence.observe(
                self.return_observation_revision,
                current_shadow_sharpe,
                0.1,
            ) {
                eprintln!("[DRIFT EVIDENCE] Suavizado rechazado: {error:?}");
                return;
            }
            self.ewma_sharpe = self
                .drift_evidence
                .value()
                .expect("valid evidence initialized EWMA");
            let degradado = self.ewma_sharpe < -1.50;
            if degradado {
                self.arena.latch_degradacion.store(true, Ordering::SeqCst);
            }
            if latch_degradation(&self.arena.kill_switch_active, degradado) {
                println!(
                    "[DRIFT POLICY] EWMA del score {:.2} sobre {} deltas. Kill-switch armado; rearme requiere la autoridad de seguridad.",
                    self.ewma_sharpe,
                    self.returns_history.len()
                );
                return;
            }
            // No auto-reset: latency, drawdown or an operator may own this latch.
            // Recovery of a strategy score does not resolve those causes.
        }

        // LF-4 (Línea F): la vigilancia de rollback se arma ANTES del gate de
        // armado de la evolución en vivo. Con la evolución desarmada (lo normal
        // en prod) el bloque quedaba detrás del `return` de abajo, nunca se
        // armaba y `check_post_promotion_degradation` salía en su primera
        // línea para siempre, aunque el doc de `live_evolution_armed_for_env`
        // y el log del host dicen que el rollback no depende del armado.
        // E2/HERENCIA: la semilla de la mutación es el GENOMA ACTIVO del
        // almacén versionado (champion real), no un champion_path que
        // nadie escribe. Antes: cada ciclo clonaba SuperGenotype::default()
        // y las promociones destruían el linaje evolutivo acumulado.
        let current_envelope = quantum_arena::genome_store::GenomeEnvelope::load_active();
        // LXXXXI (A-H2): watchdog sigue a la generación ACTIVA del almacén —
        // una promoción externa (shadow_forest_harvest del host, manual) arma
        // la vigilancia al ciclo siguiente (≤ un período del daemon).
        if let Some(env) = current_envelope.as_ref() {
            let vigilada = self.promoted_generation.map(|(g, _)| g);
            let needs_arm = detectar_promocion_externa(Some(env.generation), vigilada).is_some()
                || (vigilada.is_some() && self.post_promo_ville.is_none());
            if needs_arm {
                let es_mismo = vigilada == Some(env.generation);
                let reiniciada = armar_vigilancia(
                    es_mismo,
                    &mut self.promoted_generation,
                    &mut self.post_promo_returns,
                    env.generation,
                    env.parent_generation,
                );
                if reiniciada || self.post_promo_ville.is_none() {
                    self.post_promo_ville = self.nueva_vigilancia_ville();
                    println!(
                        "🐕 [WATCHDOG-EXTERN] Promoción/restauración externa detectada (gen {}, padre {}) — vigilancia de rollback ARMADA (Ville anytime-valid activo).",
                        env.generation, env.parent_generation
                    );
                }
            }
        }
        // D-689: la deriva y el kill-switch de arriba son protección y siguen
        // siempre activos; la búsqueda y promoción de mutaciones en vivo no.
        if !live_evolution_armed_for_env() {
            return;
        }

        println!(
            "[ADAPTIVE SEARCH] Evaluando mutaciones (t descriptivo actual: {:.2})...",
            current_shadow_sharpe
        );

        // FASE I: Random Forest / Thousands of Universes Evaluation (Estasis de Probabilidad)
        let current_genome = current_envelope
            .map(|env| env.genome)
            .or_else(|| {
                std::fs::read(&self.champion_path).ok().and_then(|bytes| {
                    serde_json::from_slice::<quantum_arena::genome::SuperGenotype>(&bytes).ok()
                })
            })
            .unwrap_or_else(quantum_arena::genome::SuperGenotype::default);

        // D-747 — copia del genoma ACTIVO para poder reconocer, tras la ronda,
        // si el «ganador» es el incumbente de siempre (ver el gate del
        // watchdog más abajo).
        let genoma_activo = current_genome.clone();

        // T-10: series POR MONEDA para el walk-forward. CL-23: con la
        // longitud que el juez exige (`wf_min_series_len`), no 40: entre 40 y
        // 59 observaciones la serie desplazaba al respaldo global y luego el
        // juez la descartaba — ninguna serie juzgada y la ronda perdida.
        // CL-27 (FMT-049): series de MERCADO por reloj, no deltas de PnL.
        let per_coin_series: Vec<Vec<f64>> = {
            let mut ids: Vec<&usize> = self.market_returns_by_coin.keys().collect();
            ids.sort();
            let por_moneda: Vec<Vec<f64>> =
                ids.iter().map(|id| self.market_returns_by_coin[*id].clone()).collect();
            series_del_examen(&por_moneda)
        };

        // FASE 13: Entropic Volatility Mutation. CL-27: volatilidad por barra
        // del MERCADO que se examina (la de los deltas de PnL no estaba en las
        // unidades de las series).
        let volatility = volatilidad_de_series(&per_coin_series).unwrap_or(0.0).max(0.0001);

        // E-04 — FRICCIÓN COHERENTE CON EL EV GATE: antes fee fijo
        // 0.0008 mientras el gate real incluye maker+taker+2×slip.
        // Leído ANTES del closure para evitar borrow de self.
        // C-10 (INFORME 14): el daemon seguía con fricción pre-D-645 —
        // maker+taker (el roundtrip real de una entrada de mercado es
        // TAKER×2), ATR literal 0.002 y latencia normalizada contra un
        // 150ms literal. Ahora replica la fricción del gate de entrada:
        // 2×taker (D-645) + 2×(slippage_floor + latencia difusiva).
        let slip_floor_g = self
            .arena
            .config
            .base_slippage_floor
            .load(Ordering::Relaxed)
            .max(0.00001);
        let lat_g = self
            .arena
            .config
            .latency_penalty_ms
            .load(Ordering::Relaxed)
            .max(0.0);
        // D-645 / CERT-PARIDAD: unificación estricta de fricción con el host vivo.
        // 1. Usar volatilidad real observada de la ventana bounded por el dynamic_atr_min del genoma.
        let atr_g = volatility.max(current_genome.dynamic_atr_min.max(0.0005));
        let taker_g = self
            .arena
            .config
            .live_taker_fee
            .load(Ordering::Relaxed)
            .max(0.0001);
        // 2. XLIV-8: fricción roundtrip con la MISMA función que el gate de
        //    entrada y los brackets del host (`tp_sl::roundtrip_friction`):
        //    latencia por difusión (D-747), no la ley lineal contra el
        //    umbral de pánico, que cobraba hasta 3,5× más por lado.
        let roundtrip_fee =
            risk_engine::tp_sl::roundtrip_friction(taker_g, slip_floor_g, atr_g, lat_g);

        // R7-8 (des-rigidización por DERIVACIÓN): el capital semilla del
        // walk-forward era el literal 13.0 — un genoma evaluado a escala de
        // $13ueba juega con regímenes de capital distintos al real si la
        // cuenta creció. Ahora usa el capital VIVO del arena (el mismo plano
        // contra el que el incumbente opera).
        let wf_live_capital = self
            .arena
            .unified_capital
            .load(Ordering::Relaxed)
            .max(1.0);

        // D-742 — ENTORNO DEL EXAMEN, MEDIDO DEL MERCADO VIVO ANTES DE CLONAR
        // NINGÚN GENOMA. Un único entorno para los 2 001 candidatos de la
        // ronda: spread, rejilla de precios y apalancamiento máximo son del
        // exchange, no del examinado.
        let wf_market = observed_market_env(&self.arena);
        // (Ola XLII·C3-wire) Snapshot de identificabilidad ANTES de clonar:
        // Fisher de escala por moneda (−1 = frío, sin masa). El gate vive en
        // el spawn (donde ya no hay self): se captura como el entorno.
        let wf_fisher_snapshot: Vec<f64> = self
            .arena
            .coins
            .iter()
            .map(|c| c.spectral_fisher.load(Ordering::Relaxed))
            .collect();
        println!(
            "📏 [WF-ENV] Entorno del examen medido del mercado: semi-spread {:.5} %, tick {:.6} %, apalancamiento máx {:.0}x",
            wf_market.observed_half_spread_pct * 100.0,
            wf_market.tick_pct * 100.0,
            wf_market.max_leverage
        );

        let handle = tokio::task::spawn_blocking(move || -> Option<ShadowEvalOutcome> {
            // CERT-M8-H01: el momentum-sim es PRE-SCREEN (ventana corta,
            // prior grueso). El JUEZ es wf_evaluate_real (motor completo)
            // sobre el top-K + el incumbente — nunca más el mejor de un
            // mundo simulado que no es el que opera.
            let mut prescreened: Vec<(f64, SuperGenotype)> = Vec::with_capacity(2_048);
            let real_series = per_coin_series.clone();
            if real_series.is_empty() {
                // CL-23: sin ninguna serie juzgable no hay selección, así que
                // la ronda no se juega ni se cargan pruebas al DSR (antes se
                // sumaban 2 001 por ronda de arranque sin juzgar nada).
                println!(
                    "🧬 [WF-REAL] Sin series juzgables (mínimo {} observaciones): ronda omitida, 0 pruebas.",
                    wf_min_series_len()
                );
                return None;
            }

            // Mutation scales dynamically based on real-time market entropy
            let dynamic_mutation_rate = (volatility * 50.0).clamp(0.01, 0.25);

            let mut rng = rand::rng();
            // FIX BLOQUEO #2: Reducir de 10,000 a 2,000 candidatos para micro-capital
            // Con CPU limitada (16GB RAM, no GPU), 2K iteraciones son suficientes.
            // D-740 (DÉCIMA OLA · auditoría integral): EL INCUMBENTE COMPITE.
            for _i in 0..=2_000 {
                let es_incumbente = _i == 0;
                let mut candidate = current_genome.clone();
                use rand::RngExt;
                if !es_incumbente {
                    // Mutación Vectorial de Tensores (DL/RL Vivo)
                    // FASE 9: Ajuste Adaptativo por Régimen de Mercado (Drift Recovery)
                    // FASE 13: Topological Evolution

                    // CL-162: scalp/swing_kelly_fraction no se mutan (congelados
                    // como en `mutate_with_rng`): el examen dimensiona con LH-04.

                    // C-10 (INFORME 14) — MUTAR LAS CURVAS, NO LAS ANCLAS
                    candidate.tp_horizon_curve.a +=
                        (rng.random::<f64>() - 0.5) * 0.1_f64.ln_1p(); // ≈ ±ln(1.05)
                    candidate.sl_horizon_curve.a +=
                        (rng.random::<f64>() - 0.5) * 0.1_f64.ln_1p();
                    candidate.tp_horizon_curve.b +=
                        (rng.random::<f64>() - 0.5) * dynamic_mutation_rate * 0.05;
                    candidate.sl_horizon_curve.b +=
                        (rng.random::<f64>() - 0.5) * dynamic_mutation_rate * 0.05;

                    candidate.ml_threshold_long +=
                        (rng.random::<f64>() - 0.5) * (dynamic_mutation_rate * 0.5);
                    candidate.ml_threshold_short +=
                        (rng.random::<f64>() - 0.5) * (dynamic_mutation_rate * 0.5);

                    candidate.tech_threshold +=
                        (rng.random::<f64>() - 0.5) * dynamic_mutation_rate * 0.001;

                    // F1-026: weight_obi, maker_spread_pct, maker_obi_threshold NO se mutan
                    // porque el examen walk-forward fija obi = 0.0 y usa spread del mercado (D-742, D-745).
                    candidate.explosive_confidence_threshold +=
                        (rng.random::<f64>() - 0.5) * dynamic_mutation_rate * 0.05;
                    // LG-30: explosive_leverage_multiplier (vec[34]) no tiene lector
                    // vivo (sólo VolatileMomentumBooster, llamado desde tests): no se
                    // perturba, igual que en SuperGenotype::mutate_with_rng.
                    candidate.trend_threshold +=
                        (rng.random::<f64>() - 0.5) * dynamic_mutation_rate * 0.1;
                    candidate.sl_atr_multiplier +=
                        (rng.random::<f64>() - 0.5) * dynamic_mutation_rate * 0.2;
                    candidate.tp_rr_ratio_btc +=
                        (rng.random::<f64>() - 0.5) * dynamic_mutation_rate * 0.2;
                    candidate.target_volatility +=
                        (rng.random::<f64>() - 0.5) * dynamic_mutation_rate * 0.01;

                    // F1-026: global_correlation_threshold NO se muta porque el examen evalúa
                    // las series de cada moneda de forma aislada (sin correlación cross-asset).
                    candidate.scalp_trail_act_atr +=
                        (rng.random::<f64>() - 0.5) * dynamic_mutation_rate * 0.05;

                    // F1-026: Genes topológicos (topo_layer_1/2_activation, tensor_dropout_rate, quantum_entropy_seed)
                    // NO se mutan en este examen de walk-forward porque el motor de replay no ejecuta inferencia profunda de red.
                }

                // Clamping automático delegando a la estructura cuántica central (SuperGenotype)
                let vec = candidate.to_vector();
                candidate = SuperGenotype::from_vector(&vec);
                // F1-026: Restauración defensiva de genes no observables
                restaurar_genes_no_observables_en_examen(&mut candidate, &current_genome);

                // EVALUACIÓN ESPECTRAL CONTINUA (C-10 / FMT-134): se evalúan las CURVAS
                // continuas al horizonte de la barra de examen (WF_BAR_MS = 16 000 ms),
                // no anclas escalares estáticas aisladas del continuo.
                // GLM 145: el bloque vive en `prescreen_evaluate` — testeable y con
                // numeraire CERTIFICADO invariante (contrato del test suite).
                let tau_bar = WF_BAR_MS as f64;
                let tp = candidate.tp_at_tau(tau_bar).max(0.0001);
                let sl = candidate.sl_at_tau(tau_bar).max(0.0001);
                let kelly = candidate.kelly_at_tau(tau_bar).clamp(0.05, 0.50);
                let ml_thr_long = candidate.ml_threshold_long;
                let ml_thr_short = candidate.ml_threshold_short;

                let series: Vec<Vec<f64>> = per_coin_series
                    .iter()
                    .map(|sr| sr[sr.len().saturating_sub(300)..].to_vec())
                    .collect();

                let fitness = prescreen_evaluate(
                    tp,
                    sl,
                    kelly,
                    ml_thr_long,
                    ml_thr_short,
                    &series,
                    volatility,
                    roundtrip_fee,
                    wf_initial_capital(),
                );
                prescreened.push((fitness, candidate));
            }

            // ── CERT-M8-H01: ETAPA REAL — el motor completo juzga al top-K ──
            prescreened.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

            {
                let con_masa: Vec<f64> = wf_fisher_snapshot
                    .iter()
                    .copied()
                    .filter(|f| *f >= 0.0)
                    .collect();
                let umbral = quantum_arena::temporal_spectrum::umbral_fisher_identificable();
                let identificados = con_masa.iter().filter(|f| **f > umbral).count();
                if con_masa.len() >= 2 {
                    println!(
                        "🌀 [WF-FISHER] identificables {}/{} (umbral {:.3}; telemetría, no aplaza la ronda)",
                        identificados,
                        con_masa.len(),
                        umbral
                    );
                }
            }

            let prescreen_count = prescreened.len();
            let mut best = current_genome.clone();
            let mut best_score = f64::NEG_INFINITY;
            let mut best_candidate_returns: Vec<f64> = Vec::new();
            let mut evaluated = 1usize;
            let inc = wf_evaluate_real(&current_genome, &real_series, wf_live_capital, &wf_market);
            if inc.fitness > best_score {
                best_score = inc.fitness;
                best_candidate_returns = inc.net_returns;
            }
            for (_pre, cand) in prescreened.into_iter().take(WF_REAL_TOP_K) {
                let out = wf_evaluate_real(&cand, &real_series, wf_live_capital, &wf_market);
                evaluated += 1;
                if out.fitness > best_score {
                    best_score = out.fitness;
                    best = cand;
                    best_candidate_returns = out.net_returns;
                }
            }
            let trials_ronda = prescreen_count.max(evaluated);
            println!(
                "🧬 [WF-REAL] {} candidatos evaluados con el MOTOR REAL (consejo+ML+fees+envelope) de {} probados en la ronda; mejor fitness {:.4}",
                evaluated, trials_ronda, best_score
            );

            Some(ShadowEvalOutcome {
                best_genome: best,
                candidate_returns: best_candidate_returns,
                trials_ronda,
                current_shadow_sharpe,
                genoma_activo,
                current_genome,
            })
        });

        self.eval_task = Some(handle);
    }

    /// F1-024 / F1-026: Aplica el resultado de la evaluación shadow en el hilo principal del daemon.
    /// Restaura defensivamente genes no observables en el examen, valida el gate DSR de Bailey-López de Prado
    /// y promueve el nuevo genoma hacia el almacén versionado y la arena en RAM.
    pub fn apply_eval_outcome(&mut self, outcome: ShadowEvalOutcome) {
        let ShadowEvalOutcome {
            mut best_genome,
            candidate_returns,
            trials_ronda,
            current_shadow_sharpe,
            genoma_activo,
            current_genome,
        } = outcome;

        // F1-026: Restaurar defensivamente genes no observables desde el incumbente (current_genome)
        restaurar_genes_no_observables_en_examen(&mut best_genome, &current_genome);

        // D-746 — MULTIPLICIDAD ACUMULADA
        self.cumulative_trials = accumulated_trials(self.cumulative_trials, trials_ronda);
        // La búsqueda pudo comenzar antes del salto. Conservar el recuento de ensayos.
        if !self.cobertura.completa() {
            return;
        }
        let dsr_verdict = crate::selection_stats::edge_survives_multiplicity(
            &candidate_returns,
            self.cumulative_trials,
        );
        if !dsr_verdict.passes {
            println!(
                "🚫 [QO-M1 DSR] {:.3} < {:.2} con {} pruebas acumuladas ({} en esta ronda) — {}",
                dsr_verdict.dsr,
                crate::selection_stats::DSR_THRESHOLD,
                dsr_verdict.n_trials,
                trials_ronda,
                dsr_verdict.note
            );
            return;
        }

        // 🔥 ACTUALIZACIÓN EN VIVO (HOT-SWAP) AL GOD ENGINE
        match quantum_arena::genome_store::GenomeEnvelope::promote(
            best_genome.clone(),
            "online_daemon",
            &format!(
                "DSR {:.3} con {} pruebas acumuladas; incumbente con t descriptivo {:.2} sobre {} deltas PnL; sin garantía de confianza posterior",
                dsr_verdict.dsr,
                dsr_verdict.n_trials,
                current_shadow_sharpe,
                self.returns_history.len()
            ),
        ) {
            Ok(env) => {
                env.apply_to_arena(&self.arena);
                self.state.active_genome_id.fetch_add(1, Ordering::SeqCst);
                self.state.has_new_genome.store(true, Ordering::Release);

                let es_mismo_genoma = same_genome(&best_genome, &genoma_activo);
                let reiniciada = armar_vigilancia(
                    es_mismo_genoma,
                    &mut self.promoted_generation,
                    &mut self.post_promo_returns,
                    env.generation,
                    env.parent_generation,
                );
                if reiniciada || self.post_promo_ville.is_none() {
                    self.post_promo_ville = self.nueva_vigilancia_ville();
                    println!(
                        "⚡ [HOT-SWAP] Genoma generación {} promovida (padre {}). Watchdog de rollback armado (Ville anytime-valid activo).",
                        env.generation, env.parent_generation
                    );
                } else {
                    println!(
                        "⚡ [HOT-SWAP] Generación {} registra el MISMO genoma activo (padre {}): la ventana de vigilancia NO se reinicia ({} observaciones acumuladas).",
                        env.generation,
                        env.parent_generation,
                        self.post_promo_returns.len()
                    );
                }

                self.ledger.save_weight(
                    0,
                    format!("gen_{}", env.generation),
                    "promote".to_string(),
                    current_shadow_sharpe,
                );
            }
            Err(e) => println!(
                "⚠️ [ONLINE] Promoción RECHAZADA por el gate del almacén (arena queda intacto): {}",
                e
            ),
        }
    }

    pub async fn evaluate_shadow_strategy(&mut self) {
        if self.eval_task.is_none() {
            self.spawn_shadow_evaluation();
        }
        if let Some(task) = self.eval_task.take() {
            if let Ok(Some(outcome)) = task.await {
                self.apply_eval_outcome(outcome);
            }
        }
        let _ = &self.champion_path; // conservado para compat de la struct
    }

    // Statistics live in return_evidence; no RANSAC or quantum estimator is claimed.
}

#[cfg(test)]
mod evidence_regressions {
    use super::*;
    use crate::return_evidence::{EvidenceError, MeanStatistic};

    #[test]
    fn con_salto_ni_el_reloj_ni_diez_avisos_sustituyen_el_modelo() {
        let mut cobertura = CoberturaTelemetria::default();
        let aviso = storage_engine::TelemetryFrame {
            subsystem_id: 12,
            frame_type: 30,
            ..Default::default()
        };
        let mut lote = storage_engine::mmap_bus::LoteTelemetria {
            tramas: vec![aviso; 10],
            ..Default::default()
        };
        let mut modelo = 1;
        let mut entrenar = || {
            modelo += 1;
            Ok((1.0, 0.0))
        };
        cobertura.registrar(&lote);
        assert!(cobertura.reentrenar(50, 1, &mut entrenar).is_some());
        lote.omitidas = 10..11;
        cobertura.registrar(&lote);
        assert!(cobertura.reentrenar(50, 20, &mut entrenar).is_none());
        lote.omitidas = 11..11;
        cobertura.registrar(&lote);
        assert!(cobertura.reentrenar(50, 40, &mut entrenar).is_none());
        assert!(!cobertura.completa());
        assert_eq!(modelo, 2);
    }

    #[test]
    fn tras_un_salto_se_vigila_el_pnl_sin_actualizar_el_bosque() {
        let arena = GlobalArena::build_in_own_stack(100.0);
        let mut d = LiveEvolutionDaemon::new(
            QuantumHotSwapState::new(),
            arena.clone(),
            true,
            ":memory:",
            "",
        );
        let pnl = &arena.coins[0].metrics.pnl_realized;
        d.sample_realized_returns();
        pnl.store(1.0, Ordering::Relaxed);
        d.sample_realized_returns();
        assert_eq!(d.forest.observations.read().unwrap().len(), 1);
        d.cobertura
            .registrar(&storage_engine::mmap_bus::LoteTelemetria {
                omitidas: 7..8,
                ..Default::default()
            });
        pnl.store(2.0, Ordering::Relaxed);
        d.sample_realized_returns();
        assert_eq!(d.returns_history.len(), 2);
        assert_eq!(d.forest.observations.read().unwrap().len(), 1);
    }

    #[test]
    fn reserva_en_curso_espera_y_reinicio_invalida_la_sesion() {
        let mut cobertura = CoberturaTelemetria::default();
        let mut lote = storage_engine::mmap_bus::LoteTelemetria {
            en_curso: true,
            tramas: vec![Default::default(); 10],
            ..Default::default()
        };
        cobertura.registrar(&lote);
        assert!(!cobertura.completa());
        lote.en_curso = false;
        cobertura.registrar(&lote);
        assert!(cobertura.completa());
        assert_eq!(cobertura.pendientes, 0);
        lote.reinicio = true;
        cobertura.registrar(&lote);
        assert!(!cobertura.completa());
    }

    #[test]
    fn studentized_mean_uses_sqrt_n_with_sample_variance() {
        let returns: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        let expected = 5.5 / (82.5_f64 / 9.0).sqrt() * 10.0_f64.sqrt();
        let actual = summarize_returns(&returns).unwrap().studentized().unwrap();
        assert!((actual - expected).abs() < 1e-12, "actual={actual}, expected={expected}");
    }

    #[test]
    fn evidence_is_invariant_to_positive_return_units() {
        let returns: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        let tiny: Vec<f64> = returns.iter().map(|r| r * 1e-20).collect();
        let base = summarize_returns(&returns).unwrap().studentized().unwrap();
        let scaled = summarize_returns(&tiny).unwrap().studentized().unwrap();
        assert!((base - scaled).abs() < 1e-12, "base={base}, scaled={scaled}");
    }

    #[test]
    fn kill2_degradacion_etiqueta_deltas_de_un_sondeo_sin_contar_trades() {
        // Deltas que podria aportar un solo sondeo sobre varias monedas.
        let lote = [-0.1; MIN_DELTAS_PERDIDA_INICIAL];
        let evidencia = summarize_returns(&lote).expect("fixture");
        let mensaje = aviso_perdida_constante_postpromocion(evidencia).expect("aviso");
        assert!(mensaje.contains("deltas iguales y negativos"));
        assert!(mensaje.contains(&format!("n={}", lote.len())));
        assert!(!mensaje.contains("operaciones"));
        for distinto in [
            vec![-0.1; MIN_DELTAS_PERDIDA_INICIAL - 1],
            vec![0.0; MIN_DELTAS_PERDIDA_INICIAL],
            vec![-0.1, -0.1, -0.1, -0.1, -0.2],
        ] {
            let evidencia = summarize_returns(&distinto).expect("fixture");
            assert!(aviso_perdida_constante_postpromocion(evidencia).is_none());
        }
    }

    #[test]
    fn constant_losses_are_not_a_neutral_student_statistic() {
        let evidence = summarize_returns(&[-0.01; 25]).unwrap();
        assert_eq!(evidence.statistic, MeanStatistic::Constant);
        assert_eq!(evidence.studentized(), None);
        assert!(evidence.is_constant_loss());
    }

    #[test]
    fn invalid_observation_cannot_be_silently_deleted() {
        let mut returns: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        returns.push(f64::NAN);
        assert_eq!(summarize_returns(&returns), Err(EvidenceError::NonFiniteObservation { index: 10 }));
    }
}

#[cfg(test)]
mod tests_lg7 {
    use super::*;

    /// G049: una ranura abierta al final del examen cuenta a mercado, con la
    /// fricción de salida taker; una moneda sin precio no aporta.
    #[test]
    fn lg7_lo_abierto_al_final_del_examen_se_valora_a_mercado() {
        let arena = GlobalArena::new(13.0);
        arena.config.live_taker_fee.store(0.0005, Ordering::Relaxed);
        arena.config.base_slippage_floor.store(0.0001, Ordering::Relaxed);
        let coin_ids = [3usize, 4usize];
        // Largo abierto a 100 con 0,05 de cantidad en la moneda 3.
        arena.coins[3].positions.slots()[0].open(true, 100.0, 0.05, 1.0, 1, 0.0, 0.0);
        // Corto abierto a 50 con 0,1 en la moneda 4, sin precio final.
        arena.coins[4].positions.slots()[0].open(false, 50.0, 0.1, 1.0, 1, 0.0, 0.0);
        let v = valor_a_mercado_de_lo_abierto(&arena, &coin_ids, &[98.0, f64::NAN]);
        let esperado = (98.0 - 100.0) * 0.05 - 98.0 * 0.05 * 0.0006;
        assert!((v - esperado).abs() < 1e-12, "v={v} esperado={esperado}");
        // Sin ranuras abiertas no aporta nada.
        let vacia = GlobalArena::new(13.0);
        assert_eq!(valor_a_mercado_de_lo_abierto(&vacia, &coin_ids, &[98.0, 50.0]), 0.0);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn lxxxxi_promocion_externa_detecta_salto_de_generacion() {
        use super::detectar_promocion_externa;
        // salto: activa > vigilada => promoción externa (cosecha/manual)
        assert!(detectar_promocion_externa(Some(6), Some(5)).is_some());
        assert!(detectar_promocion_externa(Some(7), None).is_some()); // nunca vigilada, gen>0
        // misma generación (la que el daemon acaba de promover) => nada
        assert!(detectar_promocion_externa(Some(6), Some(6)).is_none());
        // genoma más viejo (rollback del almacén) => la vigilancia NO se toca
        assert!(detectar_promocion_externa(Some(4), Some(5)).is_none());
        assert!(detectar_promocion_externa(None, Some(5)).is_none());
        assert!(detectar_promocion_externa(Some(0), None).is_none());
    }

    use super::*;

    /// D-742 — el semi-spread del examen sale del MERCADO. Con el código
    /// viejo el valor venía de `candidate.maker_spread_pct`: dos candidatos
    /// con genes distintos veían mercados distintos. Aquí se comprueba que el
    /// entorno es un dato medido y que el piso es físico (medio tick), no el
    /// literal 0,00005 que había escrito a mano.
    #[test]
    fn d742_el_spread_del_examen_es_del_mercado_con_piso_de_medio_tick() {
        // Mercado observado más ancho que la rejilla: manda lo observado.
        let ancho = WfMarketEnv {
            observed_half_spread_pct: 0.0008,
            tick_pct: 0.00002,
            max_leverage: 20.0,
        };
        assert!((ancho.half_spread(0.0001) - 0.0008).abs() < 1e-12);

        // Mercado observado imposiblemente fino: el libro no puede cotizar
        // por debajo de un tick, así que el piso es medio tick relativo.
        let fino = WfMarketEnv {
            observed_half_spread_pct: 0.0,
            tick_pct: 0.0002,
            max_leverage: 20.0,
        };
        assert!((fino.half_spread(0.0) - 0.0001).abs() < 1e-12);

        // Sin universo vivo, el piso lo pone la rejilla del propio
        // instrumento del examen (tick/mid): 0,01 sobre 100 ⇒ 5e-5.
        let ciego = WfMarketEnv::unknown();
        let tick_pct_examen = 0.01 / WF_SYNTH_PRICE_BASE;
        assert!((ciego.half_spread(tick_pct_examen) - 0.00005).abs() < 1e-12);
    }

    /// D-742 — la profundidad del libro del examen se deriva de la mayor
    /// orden que el examen puede emitir (capital × apalancamiento publicado),
    /// no de un 10,0 escrito a mano, y es simétrica.
    #[test]
    fn d742_profundidad_derivada_del_apalancamiento_publicado() {
        let m = WfMarketEnv { observed_half_spread_pct: 0.0005, tick_pct: 0.0, max_leverage: 50.0 };
        let depth = m.depth_qty(100.0, 13.0);
        assert!((depth - 13.0 * 50.0 / 100.0).abs() < 1e-12, "depth = {depth}");
        // Mercado desconocido ⇒ hipótesis conservadora: sin apalancar.
        let ciego = WfMarketEnv::unknown();
        assert!((ciego.depth_qty(100.0, 13.0) - 0.13).abs() < 1e-12);
    }

    /// La mediana ignora no-finitos y no inventa valor con muestra vacía.
    #[test]
    fn mediana_robusta() {
        assert_eq!(median(&[]), None);
        assert_eq!(median(&[f64::NAN, f64::INFINITY]), None);
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));
    }

    /// D-743 — el juez parte cada serie por tiempo. Con el código viejo
    /// `wf_evaluate_real` recorría la serie ENTERA y entregaba
    /// `oos_start_capital == oos_end_capital`: no había validación alguna.
    #[test]
    fn d743_particion_temporal_por_la_mediana() {
        assert_eq!(oos_split_index(100), 50);
        assert_eq!(oos_split_index(61), 30);
        assert_eq!(oos_split_index(0), 0);
        // La partición menor es la mayor posible: cualquier otro corte la
        // empeora.
        for len in [60usize, 61, 200, 401] {
            let s = oos_split_index(len);
            let menor = s.min(len - s);
            for alt in 1..len {
                let menor_alt = alt.min(len - alt);
                assert!(menor >= menor_alt, "len={len}: corte {s} peor que {alt}");
            }
        }
    }

    /// D-743 — una serie sólo se examina si su mitad de validación alcanza el
    /// mínimo muestral que la propia aptitud exige (WF_MIN_TRADES).
    #[test]
    fn d743_longitud_minima_derivada_del_minimo_de_operaciones() {
        assert_eq!(wf_min_series_len(), 2 * WF_MIN_TRADES as usize);
        let min = wf_min_series_len();
        assert!(min - oos_split_index(min) >= WF_MIN_TRADES as usize);
    }

    /// D-744 — el retorno se normaliza por el capital EN RIESGO en el momento
    /// de la operación. Con el código viejo se dividía por el capital inicial
    /// de la simulación: la misma operación producía un retorno distinto sólo
    /// porque la cuenta había crecido o encogido antes.
    #[test]
    fn d744_retorno_normalizado_por_el_capital_del_momento() {
        // Capital 10 en riesgo, gana 1 ⇒ +10 %, esté donde esté el inicial.
        let r = trade_return_on_equity(1.0, 11.0).unwrap();
        assert!((r - 0.1).abs() < 1e-12, "r = {r}");
        // La normalización VIEJA (por el capital inicial de la simulación,
        // 13.0) habría dado 7,69 %: un sesgo puro de trayectoria.
        let viejo = 1.0 / 13.0;
        assert!((r - viejo).abs() > 0.02, "el arreglo debe cambiar el número");
        // Capital en riesgo nulo o negativo ⇒ no hay retorno definible y no se
        // fabrica ninguno.
        assert!(trade_return_on_equity(1.0, 1.0).is_none());
        assert!(trade_return_on_equity(-1.0, -3.0).is_none());
        // Ruina: había 4 en riesgo y se perdieron 5 ⇒ −125 %. El número es
        // correcto y se reporta; ocultarlo con None escondería la pérdida.
        let ruina = trade_return_on_equity(-5.0, -1.0).unwrap();
        assert!((ruina + 1.25).abs() < 1e-12, "ruina = {ruina}");
        // Serie geométrica coherente: dos operaciones del mismo % dan el
        // mismo retorno aunque el capital haya crecido entre medias.
        let r1 = trade_return_on_equity(1.0, 11.0).unwrap();
        let r2 = trade_return_on_equity(1.1, 12.1).unwrap();
        assert!((r1 - r2).abs() < 1e-12, "{r1} vs {r2}");
    }

    /// D-744 (muestreo VIVO) — `sample_realized_returns` dividía el PnL de la
    /// operación por el capital leído DESPUÉS de contabilizarla. Ese
    /// denominador contiene la propia ganancia (o le falta la propia
    /// pérdida), de modo que la serie que alimenta el Sharpe RANSAC y el
    /// watchdog de rollback venía sesgada: las ganancias se infravaloraban y
    /// las pérdidas se sobrevaloraban, y el sesgo crece con el tamaño de la
    /// operación frente a la cuenta — justo el régimen de micro-capital en el
    /// que este daemon opera. Este test falla con la fórmula vieja.
    #[test]
    fn d744_el_muestreo_vivo_no_divide_por_el_capital_post_operacion() {
        // Cuenta de 12 USD que cierra una ganancia de 1 USD ⇒ saldo 13.
        let capital_post = 13.0;
        let delta = 1.0;
        let correcto = trade_return_on_equity(delta, capital_post).unwrap();
        let viejo = delta / capital_post; // fórmula anterior
        assert!((correcto - 1.0 / 12.0).abs() < 1e-12, "correcto = {correcto}");
        assert!(
            correcto > viejo,
            "la ganancia estaba INFRAVALORADA: {correcto:.6} vs {viejo:.6}"
        );

        // Y en pérdida el sesgo va al revés: −1 sobre 13 que quedan en 12.
        let correcto_p = trade_return_on_equity(-1.0, 12.0).unwrap();
        let viejo_p = -1.0 / 12.0;
        assert!((correcto_p + 1.0 / 13.0).abs() < 1e-12, "correcto_p = {correcto_p}");
        assert!(
            correcto_p > viejo_p,
            "la pérdida estaba SOBREVALORADA: {correcto_p:.6} vs {viejo_p:.6}"
        );

        // Ida y vuelta al mismo punto ⇒ los dos retornos se cancelan en
        // logaritmos, que es la propiedad que el viejo denominador rompía.
        let ida = trade_return_on_equity(1.0, 13.0).unwrap();
        let vuelta = trade_return_on_equity(-1.0, 12.0).unwrap();
        assert!(
            ((1.0 + ida) * (1.0 + vuelta) - 1.0).abs() < 1e-12,
            "ida {ida} y vuelta {vuelta} deben componer a capital idéntico"
        );
    }

    /// D-746 — la multiplicidad se ACUMULA entre rondas. Con el literal
    /// `2_000` el listón del DSR era el mismo en la ronda 1 que en la 500.
    #[test]
    fn d746_las_pruebas_se_acumulan_entre_rondas() {
        let mut acc = 0usize;
        for _ in 0..3 {
            acc = accumulated_trials(acc, 2_001);
        }
        assert_eq!(acc, 6_003);
        assert!(acc > 2_000, "tras 3 rondas la multiplicidad debe superar la de una");
        // Monótona y saturante.
        assert_eq!(accumulated_trials(usize::MAX, 10), usize::MAX);
        assert_eq!(accumulated_trials(0, 0), 1);
        // Y sube el listón del DSR de forma efectiva.
        let una = crate::selection_stats::expected_max_sharpe(2_001, 1.0);
        let muchas = crate::selection_stats::expected_max_sharpe(acc, 1.0);
        assert!(muchas > una, "{muchas:.4} debe superar {una:.4}");
    }

    /// D-747 — re-registrar el MISMO genoma no reinicia la ventana de
    /// vigilancia. Con el código viejo `post_promo_returns.clear()` corría en
    /// toda promoción: el watchdog de rollback (20 observaciones) no vencía
    /// jamás mientras el incumbente siguiera ganando sus propias rondas.
    #[test]
    fn d747_el_watchdog_no_se_reinicia_con_el_mismo_genoma() {
        let mut vigilancia = Some((7u64, 6u64));
        let mut obs: Vec<f64> = (0..19).map(|i| -0.001 * (i as f64 + 1.0)).collect();
        let reiniciada = armar_vigilancia(true, &mut vigilancia, &mut obs, 8, 7);
        assert!(!reiniciada, "el mismo genoma no reinicia la vigilancia");
        assert_eq!(obs.len(), 19, "la evidencia acumulada debe sobrevivir");
        assert_eq!(vigilancia, Some((7, 6)), "sigue vigilando la promoción original");

        // Un genoma DISTINTO sí invalida la evidencia anterior.
        let reiniciada = armar_vigilancia(false, &mut vigilancia, &mut obs, 9, 7);
        assert!(reiniciada);
        assert!(obs.is_empty());
        assert_eq!(vigilancia, Some((9, 7)));

        // Sin vigilancia previa, el mismo genoma la arma sin borrar nada.
        let mut vigilancia2: Option<(u64, u64)> = None;
        let mut obs2: Vec<f64> = vec![0.01, -0.02];
        let reiniciada = armar_vigilancia(true, &mut vigilancia2, &mut obs2, 3, 2);
        assert!(!reiniciada);
        assert_eq!(vigilancia2, Some((3, 2)));
        assert_eq!(obs2.len(), 2);
    }

    /// D-747 — identidad de genomas: el guardia sólo sirve si reconoce tanto
    /// la igualdad como la diferencia.
    #[test]
    fn d747_same_genome_reconoce_igualdad_y_diferencia() {
        let base = SuperGenotype::default();
        assert!(same_genome(&base, &base.clone()));
        // El roundtrip canónico no cambia la identidad.
        let canonico = SuperGenotype::from_vector(&base.to_vector());
        assert!(same_genome(&base, &canonico));

        // Y alguna perturbación del vector genético DEBE distinguirse.
        let v = canonical_vector(&base);
        let mut distingue = false;
        for i in 0..v.len() {
            let mut v2 = v.clone();
            v2[i] = if v[i].abs() > 1e-9 { v[i] * 0.5 } else { 0.5 };
            if !same_genome(&base, &SuperGenotype::from_vector(&v2)) {
                distingue = true;
                break;
            }
        }
        assert!(distingue, "same_genome debe distinguir genomas distintos");
    }
    /// CL-23 — entre 40 y 59 observaciones por moneda la serie desplazaba al
    /// respaldo global y el juez (mínimo `wf_min_series_len`) la descartaba:
    /// ninguna serie juzgada. Ahora el examen sólo lleva series juzgables.
    #[test]
    fn cl23_el_examen_solo_lleva_series_que_el_juez_puede_juzgar() {
        let minimo = wf_min_series_len();
        assert_eq!(minimo, 60);

        // Dos monedas con 50: nada juzgable, la ronda no carga pruebas.
        assert!(series_del_examen(&[vec![0.001; 50], vec![-0.001; 50]]).is_empty());

        // Mezcla: sólo la moneda que llega.
        let s = series_del_examen(&[vec![0.001; 70], vec![0.001; 50]]);
        assert_eq!(s.iter().map(Vec::len).collect::<Vec<_>>(), vec![70]);

        // Recorte a la ventana del juez.
        let s = series_del_examen(&[vec![0.001; 500]]);
        assert_eq!(s[0].len(), WF_REAL_WINDOW);
        assert!(s.iter().all(|x| x.len() >= minimo));

        // CL-27: una serie plana (precio congelado) no contiene mercado.
        assert!(series_del_examen(&[vec![0.0; 100]]).is_empty());
    }

    /// CL-27 (FMT-049) — las barras del examen son retornos del PRECIO por
    /// reloj, no deltas de PnL.
    #[test]
    fn cl27_la_barra_del_examen_es_el_retorno_del_precio_por_reloj() {
        let t0 = 1_000_000u64;
        let (e, r) = barra_de_mercado(None, t0, 100.0);
        assert_eq!((e, r), (Some((t0, 100.0)), None));
        // Antes de una barra completa, nada.
        let (e2, r) = barra_de_mercado(e, t0 + WF_BAR_MS - 1, 101.0);
        assert_eq!((e2, r), (e, None));
        // Al cerrar la barra, el retorno del precio.
        let (e3, r) = barra_de_mercado(e2, t0 + WF_BAR_MS, 99.0);
        assert_eq!(e3, Some((t0 + WF_BAR_MS, 99.0)));
        assert!((r.unwrap() - (-0.01)).abs() < 1e-12);
        // Un hueco largo reinicia la referencia sin emitir un salto.
        let (e4, r) = barra_de_mercado(e3, t0 + WF_BAR_MS + 5 * WF_BAR_MS, 120.0);
        assert_eq!((e4, r), (Some((t0 + 6 * WF_BAR_MS, 120.0)), None));
        // Precio no válido: nada cambia.
        assert_eq!(barra_de_mercado(e4, t0 + 7 * WF_BAR_MS, f64::NAN), (e4, None));
    }

    /// CL-27 — el daemon alimenta el examen con el precio de mercado, y el
    /// PnL del incumbente no entra en esas series.
    #[test]
    fn cl27_el_examen_del_daemon_se_alimenta_del_mercado_y_no_del_pnl() {
        let dir = std::env::temp_dir().join(format!("cl27_{}", std::process::id()));
        let arena = GlobalArena::build_in_own_stack(100.0);
        let mut d = LiveEvolutionDaemon::new(
            QuantumHotSwapState::new(),
            arena.clone(),
            true,
            dir.join("ledger.db").to_str().unwrap(),
            dir.join("champion.json").to_str().unwrap(),
        );
        let t0 = 1_000_000u64;
        let precios = [100.0, 101.0, 100.0, 102.0];
        for (k, p) in precios.iter().enumerate() {
            arena.coins[0].current_price.store(*p, Ordering::Relaxed);
            // Un incumbente que PIERDE en cada barra (p.ej. un corto en subida).
            arena.coins[0]
                .metrics
                .pnl_realized
                .store(-(k as f64), Ordering::Relaxed);
            d.sample_realized_returns();
            d.sample_market_bars_at(t0 + k as u64 * WF_BAR_MS);
        }
        let barras = &d.market_returns_by_coin[&0];
        assert_eq!(barras.len(), 3);
        assert!((barras[0] - 0.01).abs() < 1e-12);
        assert!((barras[1] - (100.0 / 101.0 - 1.0)).abs() < 1e-12);
        assert!((barras[2] - 0.02).abs() < 1e-12);
        // Las pérdidas del incumbente siguen en su propio registro.
        assert!(d.returns_by_coin.get(&0).map_or(true, |v| v.iter().all(|r| *r < 0.0)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// CL-24 — el corto del pre-examen exige el ESPEJO de su umbral.
    #[test]
    fn cl24_el_umbral_corto_del_pre_examen_es_el_espejo_del_largo() {
        // Umbral corto estricto (0,05) ⇒ exige 0,9σ de momentum bajista.
        assert_eq!(prescreen_entry_bias(-0.3, 0.6, 0.05), 0.0);
        assert_eq!(prescreen_entry_bias(-0.95, 0.6, 0.05), -1.0);
        // Umbral corto laxo (0,45) ⇒ exige 0,1σ.
        assert_eq!(prescreen_entry_bias(-0.3, 0.6, 0.45), -1.0);
        // El largo no cambia: 0,6 ⇒ 0,2σ.
        assert_eq!(prescreen_entry_bias(0.3, 0.6, 0.45), 1.0);
        assert_eq!(prescreen_entry_bias(0.1, 0.6, 0.45), 0.0);
        // La mutación del gen 23 dentro de su banda mueve la decisión.
        let decisiones: std::collections::BTreeSet<i32> = [0.05, 0.25, 0.49]
            .iter()
            .map(|&thr| prescreen_entry_bias(-0.5, 0.6, thr) as i32)
            .collect();
        assert_eq!(decisiones.len(), 2);
    }

    fn genoma_distinto(base: &SuperGenotype) -> SuperGenotype {
        let v = canonical_vector(base);
        for i in 0..v.len() {
            let mut v2 = v.clone();
            v2[i] = if v[i].abs() > 1e-9 { v[i] * 0.5 } else { 0.5 };
            let g = SuperGenotype::from_vector(&v2);
            if !same_genome(base, &g) {
                return g;
            }
        }
        panic!("sin perturbación distinguible");
    }

    fn sobre(
        generacion: u64,
        padre: u64,
        fuente: &str,
        genoma: &SuperGenotype,
    ) -> quantum_arena::genome_store::GenomeEnvelope {
        quantum_arena::genome_store::GenomeEnvelope {
            schema_version: 1,
            generation: generacion,
            created_ms: 0,
            source: fuente.to_string(),
            parent_generation: padre,
            promotion_reason: String::new(),
            genome: genoma.clone(),
        }
    }

    /// CL-25 — el rollback vuelve al genoma que el vigilado sustituyó, no a
    /// un re-registro de sí mismo; y nunca al que un rollback ya retiró.
    #[test]
    fn cl25_el_rollback_salta_los_re_registros_del_mismo_genoma() {
        let a = SuperGenotype::default();
        let c = genoma_distinto(&a);
        // C (11) → A promovido (12) → A re-registrado 13..=20 → A gana (21).
        let mut linaje = std::collections::HashMap::new();
        linaje.insert(11, sobre(11, 10, "online_daemon", &c));
        linaje.insert(12, sobre(12, 11, "online_daemon", &a));
        for g in 13..=20 {
            linaje.insert(g, sobre(g, g - 1, "online_daemon", &a));
        }
        let cargar = |g: u64| linaje.get(&g).cloned();
        // El par que arma `armar_vigilancia` tras el arranque es (21, 20), y
        // la generación 20 lleva el MISMO genoma: volver a ella no cambia nada.
        assert!(same_genome(&linaje[&20].genome, &a));
        assert_eq!(destino_de_rollback(20, &a, cargar), Some(11));
        // Promoción real (12, padre 11): destino inmediato.
        assert_eq!(destino_de_rollback(11, &a, cargar), Some(11));
        // Generación ausente: sin destino.
        assert_eq!(destino_de_rollback(99, &a, cargar), None);
    }

    #[test]
    fn cl25_el_rollback_no_vuelve_al_genoma_que_un_rollback_retiro() {
        let a = SuperGenotype::default();
        let b = genoma_distinto(&a);
        // A (4) → B (5) → rollback a A (6) → A re-registrado (7) → A gana (8).
        let mut linaje = std::collections::HashMap::new();
        linaje.insert(4, sobre(4, 3, "online_daemon", &a));
        linaje.insert(5, sobre(5, 4, "online_daemon", &b));
        linaje.insert(6, sobre(6, 5, "rollback", &a));
        linaje.insert(7, sobre(7, 6, "online_daemon", &a));
        let cargar = |g: u64| linaje.get(&g).cloned();
        assert_eq!(destino_de_rollback(7, &a, cargar), None);
        // Mientras B operaba, su watchdog (5, 4) sí volvía a A.
        assert_eq!(destino_de_rollback(4, &b, cargar), Some(4));
    }

    /// CL-28 — el umbral de la Fisher de escala no está calibrado contra un
    /// nulo, así que no separa el ruido de una tendencia. Antes de CL-35, sobre
    /// un paseo aleatorio y sobre el MISMO ruido con una tendencia fuerte
    /// (500 pb/h), las dos medianas quedaban bajo el umbral: un gate con él
    /// paraba la evolución en ambos casos. Desde CL-35 (la masa sólo pesa lo
    /// observado) el ruido lo supera (≈ 0,37 frente a 0,33) y la tendencia
    /// queda por debajo del ruido (≈ 0,32): el gate aprobaría el ruido y
    /// aplazaría la tendencia. En 3, 12 y 24 h y con tres semillas, la
    /// mediana del ruido está entre 0,36 y 0,40 y la de la tendencia entre
    /// 0,21 y 0,35.
    #[test]
    fn cl28_el_umbral_de_la_fisher_no_separa_el_ruido_de_una_tendencia() {
        use quantum_arena::temporal_spectrum::{umbral_fisher_identificable, TemporalSpectrum};
        fn fisher(deriva_por_paso: f64) -> f64 {
            let mut sp = TemporalSpectrum::new();
            let mut semilla: u64 = 0x9E37_79B9_7F4A_7C15;
            let mut uniforme = || {
                semilla ^= semilla << 13;
                semilla ^= semilla >> 7;
                semilla ^= semilla << 17;
                ((semilla >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let (dt_ms, sigma) = (300u64, 1e-4 * 0.3f64.sqrt());
            let mut ln_p = 60_000f64.ln();
            let mut fs = Vec::new();
            for k in 0..36_000u64 {
                let z = (-2.0 * uniforme().ln()).sqrt()
                    * (2.0 * std::f64::consts::PI * uniforme()).cos();
                ln_p += deriva_por_paso + sigma * z;
                sp.update(ln_p.exp(), 1_000_000 + k * dt_ms);
                if k >= 12_000 && k % 200 == 0 {
                    if let Some(f) = sp.fisher_scale_information() {
                        fs.push(f);
                    }
                }
            }
            fs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            fs[fs.len() / 2]
        }
        let umbral = umbral_fisher_identificable();
        let ruido = fisher(0.0);
        let tendencia = fisher(0.05 * 0.3 / 3_600.0);
        assert!(ruido > umbral, "ruido F={ruido} umbral={umbral}");
        assert!(tendencia < ruido, "tendencia F={tendencia} ruido F={ruido}");
    }

    /// CL-29 — la promoción no pasa por la puerta heurística del incumbente.
    #[test]
    fn cl29_la_promocion_no_depende_del_t_del_incumbente() {
        let codigo: String = include_str!("online_daemon.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap()
            .split_whitespace()
            .collect();
        let ronda = codigo
            .split("asyncfnevaluate_shadow_strategy(")
            .nth(1)
            .expect("ancla de la ronda");
        assert!(!ronda.contains("[HEURISTICGATE]"));
        assert!(!ronda.contains("heuristic_gate_score"));
    }

    /// F1-104: Aislamiento estricto de wf_real_coin_ids sin mutar generacion ni polucionar el registry.
    #[test]
    fn f1_104_wf_real_coin_ids_is_isolated_and_zero_churn() {
        let g_before = quantum_arena::symbol_registry::generacion();
        let ids = wf_real_coin_ids(8);
        let g_after = quantum_arena::symbol_registry::generacion();
        assert_eq!(ids, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(g_before, g_after, "wf_real_coin_ids no debe alterar la generacion del registry");
        assert!(quantum_arena::symbol_registry::try_index("WFD0").is_none());
    }
}
