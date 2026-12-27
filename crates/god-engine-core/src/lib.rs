/// CERT-M5-H01 — FUNCIÓN DE FITNESS UNIFICADA para Darwin (el core no puede
/// importar evolution-engine::fitness sin ciclo de dependencias). Misma
/// matemática que fitness::compute: crecimiento logarítmico (utilidad Kelly)
/// penalizado por drawdown². Inacción = INVIABLE (f64::NEG_INFINITY).
///
/// M5-H01 (2026-09-19): alineado con el canónico en los DOS mecanismos que
/// faltaban —
/// (1) gate min_trades: <30 cierres ⇒ evidencia insuficiente ⇒ INVIABLE
///     (D-654). 30 = WF_MIN_TRADES (online_daemon), el mismo estándar que la
///     promoción walk-forward exige al candidato vivo. Antes, un genoma con
///     1-2 trades de suerte podía liderar el leaderboard de Darwin.
/// (2) dd.clamp(0,1): λ·dd² no crece más allá del ancla "dd 50% = duplicar
///     capital" (paridad fitness::compute).
/// El factor OOS del canónico NO se replica: los evaluadores de período
/// único lo desactivan por convención (oos_start == oos_end ⇒ factor 1.0;
/// ver evolver.rs:443 "sin split IS/OOS aquí").
#[inline]
pub fn fitness_compute(initial: f64, final_cap: f64, max_dd: f64, total_trades: u32) -> f64 {
    const MIN_TRADES: u32 = 30;
    // Compatibility sentinel. New callers can retain the reason via checked_fitness.
    fitness_contract::checked_fitness(initial, final_cap, max_dd, total_trades, MIN_TRADES)
        .unwrap_or(f64::NEG_INFINITY)
}

pub mod avisos;
pub mod base_z;
pub mod bootloader;
pub mod calibration;
pub mod close_accounting;
pub mod conformal;
pub mod contagion_publisher;
pub mod darwin;
pub mod dataset_recorder;
pub mod diffusion;
pub mod direction_diag;
pub mod embudo_vivo;
pub mod ensemble;
pub mod entes_consejo;
pub mod entry_reservation;
pub mod estado_aprendido;
pub mod evidence_publication;
pub mod evidencia_ignicion;
pub mod fitness_contract;
pub mod latency_accelerator;
pub mod liquidation_feed;
pub mod math_kernels;
pub mod ml_coverage;
pub mod ml_inference;
pub mod ml_registry;
pub mod model_reload;
pub mod omniscient_living_graph;
pub mod orchestrator;
pub mod order_flow_aggregator;
pub mod outcome_context;
pub mod reality_physics;
pub mod recarga_genoma;
pub mod resultado_orden;
pub mod reexport_storage {
    pub use storage_engine::mmap_bus;
}
pub mod sigma_minuto;
pub mod slippage_predictor;
pub mod sombra_vetos;
// WB-4a (EN SOMBRA): libro de decisiones con los contrafactuales de lo vetado.
pub mod libro_decisiones;
pub mod puerta_libro;
pub mod stateful_engine;
pub mod topological_metamorphosis;
pub mod trailing;

pub use topological_metamorphosis::{
    METAMORPHOSIS_NODES, NODE_NAMES, TopologicalMetamorphosisEngine,
    TopologicalMetamorphosisParams, TopologicalMetamorphosisReport,
};

/// D-752 — TASA DE ACIERTO MEDIDA, CON SU INCERTIDUMBRE (intervalo de Wilson).
///
/// QUÉ ESTABA MAL: varias ramas de señal emitían una «confianza» LITERAL
/// (0,72 / 0,68 / 0,65) y el freno del bosque se armaba con `acc > 0,55` sin
/// mirar el tamaño de la muestra. Aguas abajo esa cifra se trata como una
/// PROBABILIDAD: pasa por el escalado de Platt que alimenta el Kelly y se
/// compara contra el gen `min_confidence_btc`. Una constante escrita a mano no
/// es una frecuencia observada, y una exactitud sin `n` no es evidencia.
///
/// POR QUÉ IMPORTABA: el tamaño de la posición es monótono en esa cifra, y el
/// ORDEN entre ramas (0,72 > 0,68 > 0,65) tampoco salía de dato alguno. Una
/// rama que acierta el 45 % dimensionaba como si acertara el 72 %, y ninguna
/// racha de pérdidas podía corregirla: un literal no aprende.
///
/// QUÉ GARANTIZA: la convicción de una rama es la frecuencia de acierto que
/// ESA rama demostró, penalizada por el tamaño de su muestra. Se usa el
/// intervalo de Wilson —no el normal de Wald— porque no degenera con `n`
/// pequeño ni con `p` en los extremos: con 3 aciertos de 3, Wald devuelve
/// [1, 1] («certeza» con tres datos) y Wilson devuelve un intervalo ancho que
/// todavía contiene ½.
#[derive(Debug, Clone, Copy, Default)]
pub struct TasaAcierto {
    /// Operaciones cerradas atribuidas a esta fuente.
    pub n: u32,
    /// De ellas, las que acabaron en ganancia NETA de comisiones.
    pub aciertos: u32,
}

impl TasaAcierto {
    #[inline]
    pub fn observar(&mut self, acierto: bool) {
        self.n = self.n.saturating_add(1);
        if acierto {
            self.aciertos = self.aciertos.saturating_add(1);
        }
    }

    /// Intervalo de Wilson al nivel `z`. Con `n = 0` devuelve `[0, 1]`: la
    /// ignorancia completa, que es exactamente lo que hay antes del primer
    /// cierre. `z` es el mismo `Z95` que usa el resto del núcleo para decidir
    /// significación, de modo que hay UN solo criterio en todo el motor.
    #[inline]
    pub fn intervalo(&self, z: f64) -> (f64, f64) {
        if self.n == 0 || !z.is_finite() || z <= 0.0 {
            return (0.0, 1.0);
        }
        let n = self.n as f64;
        let p = (self.aciertos as f64 / n).clamp(0.0, 1.0);
        let z2 = z * z;
        let denom = 1.0 + z2 / n;
        let centro = (p + z2 / (2.0 * n)) / denom;
        let radio = z * ((p * (1.0 - p) / n) + z2 / (4.0 * n * n)).sqrt() / denom;
        (
            (centro - radio).clamp(0.0, 1.0),
            (centro + radio).clamp(0.0, 1.0),
        )
    }

    /// `true` sólo si la muestra EXCLUYE la moneda al aire por arriba: la
    /// fuente demostró acierto mejor que el azar al nivel `z`.
    #[inline]
    pub fn mejor_que_el_azar(&self, z: f64) -> bool {
        self.intervalo(z).0 > 0.5
    }
}

/// CL-75 (F3.3-01) — PROBABILIDAD DE EQUILIBRIO DE UNA ORDEN.
///
/// Con brackets TP y SL y una fricción de ida y vuelta f (todo en fracción
/// del precio), la esperanza neta de una operación que gana con probabilidad
/// p es `E = p·TP − (1 − p)·SL − f`, que se anula en
/// `p* = (SL + f)/(TP + SL)`. Es el umbral del veto EV del risk-engine
/// (`p·tp − (1 − p)·sl` frente a la fricción) con multiplicador 1.
/// Supuesto declarado: la operación acaba en una de las dos barreras; las
/// salidas intermedias (trailing, zombi, decaimiento) no están en el modelo.
/// Devuelve `None` si la geometría no es válida.
#[inline]
pub fn p_equilibrio(tp: f64, sl: f64, friccion: f64) -> Option<f64> {
    if !(tp.is_finite() && sl.is_finite() && friccion.is_finite())
        || tp <= 0.0
        || sl <= 0.0
        || friccion < 0.0
    {
        return None;
    }
    let p = (sl + friccion) / (tp + sl);
    (p.is_finite() && p > 0.0 && p < 1.0).then_some(p)
}

/// D-752 / CL-75 — CONVICCIÓN DE UNA RAMA A PARTIR DE SU PROPIO HISTORIAL.
///
/// El criterio es «¿excluye el intervalo de Wilson (z = Z95) el equilibrio
/// p* de la geometría?» (`p_equilibrio`), no la moneda al aire:
///   · cota superior < p* ⇒ la rama DEMOSTRÓ esperanza negativa. Devuelve 0:
///     ningún multiplicador posterior (puerta ML ×1,5, modulación espectral
///     ×1,35) puede reinflarla por encima del gate (F3.3-02). Antes emitía
///     la cota superior y confiaba en que el gate la rechazara.
///   · cota inferior > p* ⇒ la rama DEMOSTRÓ esperanza positiva. Devuelve
///     máx(cota inferior, piso por magnitud): la evidencia a favor nunca deja
///     a la rama por debajo de una rama sin historial (F3.3-01). Antes
///     devolvía la cota inferior, y 21/30 (0,521) quedaba bajo el piso que
/// F1-089c (Sol) — acotado continuo que NO puede panizar.
///
/// `f64::clamp` PANICA cuando `min > max`, y con `panic = "abort"` ese pánico
/// mata el proceso vivo. Los temporizadores continuos de F1-039 tomaban como
/// piso el `tau` propio del trade y como techo un día (86_400_000 ms): con un
/// horizonte superior a un día el piso superaba el techo y el CIERRE de la
/// posición abortaba el motor —contrato
/// `close_kelly_retains_the_trade_horizon_instead_of_using_cleared_slot`, run
/// 39698060256—. La política escrita es «como mínimo el tau del trade, como
/// mucho un día»: cuando el tau ya excede el techo, manda el techo.
///
/// Un valor no finito NO se convierte en cero silencioso: cae al piso, que es
/// el comportamiento sin dato. El techo no finito o no positivo se sustituye
/// por `f64::MAX` para no degradar el temporizador a 0.
#[inline]
fn acotar_continuo(valor: f64, piso: f64, techo: f64) -> f64 {
    let techo = if techo.is_finite() && techo > 0.0 {
        techo
    } else {
        f64::MAX
    };
    let piso = if piso.is_finite() && piso > 0.0 {
        piso.min(techo)
    } else {
        0.0
    };
    if valor.is_finite() {
        valor.clamp(piso, techo)
    } else {
        piso
    }
}

/// F1-089e (Sol) — ARL del detector LG-22 sin suelo arbitrario.
///
/// ARL es la longitud media de racha bajo H0: cuántos cierres se esperan entre
/// falsas alarmas. Es una POLÍTICA del genoma (gobernanza `lg22_arl`, default
/// 200) y cualquier valor ≥ 1 es válido: ARL = 1 significa «alarma en el primer
/// cierre perdedor» y es el caso extremo con el que
/// `lg22_cableado_contract::lg22b_la_alarma_no_se_relaja_durante_el_hueco_entre_cierres`
/// certifica el cableado del detector.
///
/// Ω203 impuso `.max(10.0)`, un SUELO ARBITRARIO que pisaba la configuración y
/// rompió ese contrato (run 39710390608: con ARL 1 la alarma no disparaba).
/// Un límite artificial no puede sustituir a una política declarada. Sólo los
/// valores degenerados —0, negativos o no finitos, donde `1/ARL` y `log(ARL)`
/// no existen— caen al default documentado de la gobernanza.
#[inline]
fn lg22_arl_valido(arl: f64) -> f64 {
    if arl.is_finite() && arl >= 1.0 {
        arl
    } else {
        200.0
    }
}

/// recibía 16/30 (0,75). (Doc partido por el merge de sol/f1089d — ver
/// buzón GLM 149; la primera mitad de esta frase quedó huérfana arriba de
/// `acotar_continuo`.)
///   · el intervalo contiene p* ⇒ todavía no hay evidencia; decide la
///     magnitud MEDIDA del disparo.
/// La salida es monótona no decreciente en los aciertos con n, piso y p*
/// fijos. El tercer caso no es una concesión: sin él el motor nunca abriría
/// la primera operación de una rama ni reuniría la muestra con la que
/// juzgarla. Un p* no válido se trata como ½.
#[inline]
pub fn conviccion_de_rama_en(
    registro: &TasaAcierto,
    piso_por_magnitud: f64,
    p_equilibrio: f64,
) -> f64 {
    let p_star = if p_equilibrio.is_finite() && p_equilibrio > 0.0 && p_equilibrio < 1.0 {
        p_equilibrio
    } else {
        0.5
    };
    let (lo, hi) = registro.intervalo(crate::diffusion::Z95);
    if hi < p_star {
        0.0
    } else if lo > p_star {
        lo.max(piso_por_magnitud)
    } else {
        piso_por_magnitud
    }
}

/// [`conviccion_de_rama_en`] con p* = ½, para los llamadores que todavía no
/// conocen la geometría de su orden (las ramas 1-10, Línea E: pedido en el
/// buzón para que pasen `p_equilibrio_de_banda`).
#[inline]
pub fn conviccion_de_rama(registro: &TasaAcierto, piso_por_magnitud: f64) -> f64 {
    conviccion_de_rama_en(registro, piso_por_magnitud, 0.5)
}

/// Reparto de la nota final cuando deciden las voces: (flujo, modelos, voces).
/// El flujo baja a 0,1, el mínimo que ya admitía el gen `weight_obi`: las voces
/// ya leen el desequilibrio y el flujo. Los modelos entran sólo con acierto
/// demostrado: `z` es su habilidad de Brier sobre la tasa base, sin peso hasta
/// 0 y con la mitad del resto al llegar a z95. Suma 1.
pub fn pesos_de_voces(z: f64) -> (f64, f64, f64) {
    const FLUJO: f64 = 0.1;
    let acierto = if z.is_finite() {
        (z / crate::diffusion::Z95).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let modelos = (1.0 - FLUJO) * 0.5 * acierto;
    (FLUJO, modelos, 1.0 - FLUJO - modelos)
}

/// LG-1 — UNA INTENCIÓN SIN CONVICCIÓN NO ES UNA INTENCIÓN.
///
/// QUÉ ESTABA MAL: [`conviccion_de_rama_en`] devuelve 0 cuando la cota
/// superior de Wilson de una rama queda bajo p* (desventaja demostrada), pero
/// las ramas seguían construyendo un Long/Short con confianza 0. Cada banda es
/// una cascada que sólo evalúa la rama siguiente si la intención sigue `Flat`
/// (rápida: 20 → 21 → 22-24 y 1-10 → 11 → 12; lenta: 13 → 15 → 14), así que
/// una rama condenada tapaba en ese evento a las que venían detrás. En el
/// arbitraje de mismo armónico (|Δ ln τ| < 0,60, direcciones opuestas) podía
/// además ganar por densidad de energía a una intención viable de la otra
/// banda, y el gate la rechazaba después por confianza: la orden viable se
/// perdía.
///
/// QUÉ GARANTIZA: una intención con confianza no positiva o no finita se
/// convierte en `Flat` antes de cada punto de la cascada y del arbitraje.
/// Devuelve `true` si aplanó.
#[inline]
pub fn aplanar_sin_conviccion(intent: &mut SignalIntent) -> bool {
    if intent.signal != SignalType::Flat && !(intent.confidence > 0.0) {
        *intent = SignalIntent::flat();
        true
    } else {
        false
    }
}

/// LG-1b — OLVIDO DE LA EVIDENCIA POR RAMA.
///
/// QUÉ ESTABA MAL: [`TasaAcierto`] no olvidaba. Una rama con desventaja
/// demostrada recibe convicción 0, deja de operar, su registro no recibe
/// datos y la condena dura toda la sesión: un estado absorbente, el mismo
/// defecto que XLIV-5 corrigió en el calibrador (sin operar no hay datos que
/// corrijan la estimación). En un mercado no estacionario la desventaja de
/// ayer no es la de hoy.
///
/// QUÉ GARANTIZA: con la semivida del calibrador
/// ([`calibration::SEMIVIDA_EVIDENCIA_MS`], el borde lento de la banda
/// operable: un solo criterio de olvido en el motor), por cada semivida
/// transcurrida desde el ancla la muestra se reduce a la mitad conservando
/// la proporción de aciertos. El intervalo de Wilson se ensancha y una rama
/// condenada vuelve al piso de magnitud —sale a reunir evidencia nueva—
/// cuando su muestra ya no excluye p*. Un reloj que retrocede re-ancla sin
/// olvidar. El ancla es por moneda: el olvido depende del tiempo, no de la
/// rama.
#[inline]
pub fn envejecer_registro_ramas(registro: &mut [TasaAcierto], ancla_ms: &mut u64, ahora_ms: u64) {
    if ahora_ms == 0 {
        return;
    }
    if *ancla_ms == 0 || ahora_ms < *ancla_ms {
        *ancla_ms = ahora_ms;
        return;
    }
    let semivida = calibration::SEMIVIDA_EVIDENCIA_MS as u64;
    if semivida == 0 {
        return;
    }
    let k = (ahora_ms - *ancla_ms) / semivida;
    if k == 0 {
        return;
    }
    for reg in registro.iter_mut() {
        for _ in 0..k.min(32) {
            if reg.n == 0 {
                break;
            }
            let n = reg.n as u64;
            let n_nuevo = n / 2;
            // Redondeo al más cercano de aciertos·n_nuevo/n: conserva la
            // proporción observada.
            let a_nuevo = ((reg.aciertos as u64 * n_nuevo + n / 2) / n).min(n_nuevo);
            reg.n = n_nuevo as u32;
            reg.aciertos = a_nuevo as u32;
        }
    }
    *ancla_ms = ancla_ms.saturating_add(k.saturating_mul(semivida));
}

/// CL-91 (tau_conviccion-1): [`conviccion_de_rama_en`] con el p* perezoso.
/// Si el intervalo de la rama cubre [0, 1] (sin historial, n = 0), ningún p*
/// cambia el resultado (es el piso) y no se calcula. En otro caso devuelve
/// exactamente lo mismo que `conviccion_de_rama_en`.
#[inline]
pub fn conviccion_de_rama_con(
    registro: &TasaAcierto,
    piso_por_magnitud: f64,
    p_equilibrio: impl FnOnce() -> f64,
) -> f64 {
    let (lo, hi) = registro.intervalo(crate::diffusion::Z95);
    if lo <= 0.0 && hi >= 1.0 {
        return piso_por_magnitud;
    }
    conviccion_de_rama_en(registro, piso_por_magnitud, p_equilibrio())
}

/// CL-91: p* de la orden con la sonda de su τ (½ sin sonda válida, como
/// `p_equilibrio_de_banda`).
#[inline]
fn p_de_sonda(sonda: Option<(risk_engine::tp_sl::TpSl, f64)>) -> f64 {
    sonda
        .and_then(|(probe, friccion)| p_equilibrio(probe.tp_pct, probe.sl_pct, friccion))
        .unwrap_or(0.5)
}

/// CL-91 (tau_conviccion-1): la τ y la sonda de la orden de una banda en este
/// evento. La convicción de la rama (p*, CL-75) y las puertas (CL-74 y
/// QO-586) las leen de aquí; antes cada una volvía a calcular
/// `tau_de_la_orden` y `sonda_de_banda` con las mismas entradas.
#[derive(Clone, Copy)]
struct OrdenDeBanda {
    /// τ de la banda de la que salió (antes de Hurst y del centroide).
    tau_banda_ms: u64,
    /// τ con la que vivirá la orden.
    tau_orden_ms: u64,
    /// `sonda_de_banda` a `tau_orden_ms`.
    sonda: Option<(risk_engine::tp_sl::TpSl, f64)>,
}

/// D-105 / F1-036: Mapeo de convicción Bayesiana calibrada para Kelly sizing realista.
/// El piso por magnitud pura (sin historial Wilson) vive en [0.50, 0.90] sin un suelo
/// artificial > 0.50 cuando score == 0.0 (erradicando la fabricación de ventaja espuria > 0.50).
#[inline]
pub fn sig_conf(score: f64) -> f64 {
    (0.50 + 0.40 * score.abs().clamp(0.0, 1.0)).clamp(0.50, 0.90)
}

/// XLIV-9 — DIRECCIÓN QUE EL MERCADO TOMÓ DURANTE UNA POSICIÓN.
///
/// `pnl_pct` es el movimiento BRUTO del mid frente a la entrada, con el signo
/// de la posición. Devuelve `Some(true)` si el precio subió, `Some(false)` si
/// bajó y `None` si no se movió o el dato no es finito: sin movimiento no hay
/// dirección que puntuar. La usa el ensamble, cuyo otro canal de
/// calibración es también un signo terminal (la dirección de la vela). El
/// freno del bosque usa en cambio [`etiqueta_barrera`] (XLIV-9c).
#[inline]
pub fn direccion_realizada(is_long: bool, pnl_pct: f64) -> Option<bool> {
    if !pnl_pct.is_finite() || pnl_pct == 0.0 {
        return None;
    }
    Some(if is_long {
        pnl_pct > 0.0
    } else {
        pnl_pct < 0.0
    })
}

/// XLIV-9c — ETIQUETA DE BARRERA DE UN CIERRE, EN LA SEMÁNTICA DEL ENTRENADOR.
///
/// El bosque (`train_forest --label dir`) aprende P(el TP del LARGO se toca
/// antes que su SL) con TP ≥ 2·SL, y DESCARTA las muestras que no tocan
/// ninguna barrera dentro del horizonte. El signo del mid al cierre no es esa
/// etiqueta (observación de Codex en el PR #8): un +3 pb que cierra por
/// trailing o por decaimiento sería un timeout descartado, no un 1.
///
/// Traducción de los cierres vivos (`reason_code` del núcleo):
/// - largo por TP (1) ⇒ `Some(true)`; largo por SL (2) ⇒ `Some(false)`;
/// - corto por TP: el precio cayó al menos su TP, que supera el SL del largo
///   ⇒ el SL del largo se tocó antes ⇒ `Some(false)`;
/// - corto por SL: subir su SL no implica tocar el TP del largo ⇒ `None`;
/// - trailing, zombi, flujo tóxico, cosecha o decaimiento ⇒ `None`.
///
/// Aproximación declarada: los TP/SL vivos dependen de τ y del ATR del
/// momento; los del entrenador, de los genes al horizonte de la etiqueta.
#[inline]
pub fn etiqueta_barrera(is_long: bool, reason_code: u8) -> Option<bool> {
    match (is_long, reason_code) {
        (true, 1) => Some(true),
        (true, 2) => Some(false),
        (false, 1) => Some(false),
        _ => None,
    }
}

/// XLIV-11 — RETORNO NETO DE UNA POSICIÓN, EN FRACCIÓN DEL NOCIONAL.
///
/// `neto_usd` descuenta las comisiones de ambas piernas. Devuelve `None` si
/// el nocional no es positivo o el cociente no es finito.
#[inline]
pub fn retorno_neto_pct(neto_usd: f64, nocional_usd: f64) -> Option<f64> {
    if !(nocional_usd.is_finite() && nocional_usd > 0.0) {
        return None;
    }
    let r = neto_usd / nocional_usd;
    r.is_finite().then_some(r)
}

/// #592 — CADENCIA de la observación del régimen: una vela de referencia
/// (60 s). La deriva de τ* que alimenta el crash_flux se mide ENTRE
/// observaciones del régimen; por evento, la normalización por-hora de
/// `dominant_drift` satura con cualquier salto de τ* entre milisegundos —
/// ruido del feed, no migración de escala (señalización de Claude:
/// `prev = None` congelaba el 35 % del crash_flux).
pub const CADENCIA_REGIMEN_MS: f64 = 60_000.0;

/// CL-45b — la cantidad que se cierra es la que la ranura tenía bajo su
/// cerrojo al cerrar, no la que el núcleo leyó al empezar a evaluarla. La
/// confirmación de un llenado parcial (CL-45/CL-46, desde la tarea del envío)
/// puede reescalar la ranura entre esa lectura y `close_with_fee`: el PnL
/// bruto y la comisión de salida se habían calculado sobre la cantidad
/// reservada y la propuesta al host pedía cerrar más de lo que el exchange
/// tiene. Ambos son lineales en la cantidad al mismo precio de salida (la
/// comisión es nocional × tasa), así que se escalan por cerrada/leída.
/// Devuelve (pnl bruto, comisión de salida, cantidad); si no hubo cambio, o la
/// cantidad cerrada no es una cantidad válida, devuelve lo leído intacto.
pub fn escalar_a_lo_cerrado(
    pnl_bruto: f64,
    comision_salida: f64,
    cantidad_leida: f64,
    cantidad_cerrada: f64,
) -> (f64, f64, f64) {
    if cantidad_cerrada.is_finite()
        && cantidad_cerrada > 0.0
        && cantidad_leida.is_finite()
        && cantidad_leida > 0.0
        && cantidad_cerrada != cantidad_leida
    {
        let r = cantidad_cerrada / cantidad_leida;
        (pnl_bruto * r, comision_salida * r, cantidad_cerrada)
    } else {
        (pnl_bruto, comision_salida, cantidad_leida)
    }
}

/// #593 — UMBRAL DEL CONSEJO (decisión 2026-09-30): distancia armónica
/// mínima |Δlnτ| para CO-DESPACHAR dos candidatos como bandas
/// independientes. Misma dirección: 0.80 — exactamente la distancia que
/// `find_resonant_slot` ya exige para admitir el apilado; por debajo, el
/// segundo candidato same-direction moría en el slot como colisión (los
/// descartes silenciosos del hueco [0.60, 0.80), contables desde la Ola 14
/// vía `qo_slot_rechazo` razón 1). Aflojar el slot a 0.60 fue RECHAZADO:
/// habría apilado exposición correlacionada en escalas vecinas (ratio
/// < 2.23) contra la meta de crecimiento con tope de ruina. Direcciones
/// opuestas conservan 0.60: el slot nunca colisiona por dirección
/// contraria y el despacho concurrente D-431 queda íntegro para coberturas.
pub fn umbral_codespacho_armonico(misma_direccion: bool) -> f64 {
    if misma_direccion {
        0.80
    } else {
        0.60
    }
}

/// #592 — referencia de deriva para el campo de régimen a partir del ancla
/// por moneda: devuelve `(prev_ln_tau, elapsed_ms, actualizar_ancla)`.
/// Frío (ts=0 o bits=0) ⇒ sin previa y ancla nueva. Entre anclas la deriva
/// es un estimador continuo anclado: τ* actual contra la última vela de
/// referencia, normalizado por el tiempo REAL transcurrido.
pub fn referencia_de_regimen(
    prev_ln_bits: u64,
    prev_ts_ms: u64,
    now_ms: u64,
) -> (Option<f64>, f64, bool) {
    if prev_ts_ms == 0 || prev_ln_bits == 0 {
        return (None, 1.0, true);
    }
    let elapsed = now_ms.saturating_sub(prev_ts_ms) as f64;
    (
        Some(f64::from_bits(prev_ln_bits)),
        elapsed.max(1.0),
        elapsed >= CADENCIA_REGIMEN_MS,
    )
}

/// XLIV-10 — SUPERPOSICIÓN CONSTRUCTIVA SIN CONFIANZA FABRICADA.
///
/// Cuando las bandas rápida y lenta coinciden en dirección y armónico, la
/// fusión era `(max + 0,10·min).clamp(0,55, 0,96)`. El suelo 0,55 FABRICABA
/// confianza: dos ramas con desventaja demostrada (cota superior de Wilson
/// 0,40, que D-752 emite para que el gate las rechace) salían con 0,55, por
/// encima del gate con el gen de confianza en su cota baja (0,50) o con el
/// umbral epigenético rebajado. Y el término `+0,10·min` convertía dos
/// convicciones de 0,49 en 0,54: dos pruebas de NO ventaja sumaban ventaja.
///
/// XLIV-10 / F1-036 — Superposición constructiva armónica con evidencia causal.
/// El refuerzo `+ 0.10 * lo` exige que AMBAS bandas superen 0.50 Y que ambas
/// hayan demostrado ventaja estadística genuina (evidencia Wilson `lo > p*`).
/// Si alguna carece de historial comprobado o no supera 0.50, la fusión honesta
/// adopta `hi.min(0.96)` sin fabricar convicción espuria.
#[inline]
pub fn confianza_superpuesta_con_evidencia(
    a: f64,
    b: f64,
    a_evidencia: bool,
    b_evidencia: bool,
) -> f64 {
    let (hi, lo) = (a.max(b), a.min(b));
    if lo > 0.5 && a_evidencia && b_evidencia {
        (hi + 0.10 * lo).min(0.96)
    } else {
        hi.min(0.96)
    }
}

#[inline]
pub fn confianza_superpuesta(a: f64, b: f64) -> f64 {
    confianza_superpuesta_con_evidencia(a, b, true, true)
}

/// XLIV-10 — LA MODULACIÓN ESPECTRAL NO DESHACE LOS FRENOS.
///
/// `(confianza · multiplicador).clamp(0,45, 0,98)` se aplicaba DESPUÉS del
/// freno del bosque: un recorte de 0,70 a 0,35 volvía a 0,45 aunque el
/// multiplicador fuera neutro (1,0). El suelo también comprimía la entrada
/// del calibrador de Platt: todas las intenciones frenadas llegaban con la
/// misma puntuación 0,45. Se conserva el techo 0,98; sin suelo.
#[inline]
pub fn confianza_modulada(confianza: f64, multiplicador: f64) -> f64 {
    (confianza * multiplicador).clamp(0.0, 0.98)
}

/// H0-2 (RONDA 3) — LA FUSIÓN CONSTRUCTIVA ACREDITA LA EVIDENCIA A LA
/// RAMA QUE LA TRANSPORTA.
///
/// En la colisión de mismo armónico con misma señal, el candidato fusionado
/// llevaba `volume_flow_rate: fast.max(slow)` — y ese campo es el canal de
/// atribución de rama (D-752): la etiqueta congelada en apertura decide qué
/// `TasaAcierto` acumula el cierre, y ese registro alimenta la
/// `conviccion_de_rama` (Wilson) de cada motor. El `max()` acreditaba
/// SIEMPRE la evidencia al índice mayor — cualquier respaldo 20-24 ganaba
/// contra las ramas 1-10 del camino principal, que quedaban hambrientas de
/// muestra y con convicción eterna en el piso por magnitud.
///
/// Atribución honesta: la rama con MAYOR `confidence` en el momento de la
/// fusión es la que transporta la convicción. Empate → fast (determinista).
/// NO se acredita a ambas ramas: sería doble-conteo del mismo trade en dos
/// registros (la clase de defecto que H1-1 cerró en el e-proceso Ville).
#[inline]
pub fn etiqueta_fusion_constructiva(
    conf_fast: f64,
    etiqueta_fast: f64,
    conf_slow: f64,
    etiqueta_slow: f64,
) -> f64 {
    if conf_slow > conf_fast {
        etiqueta_slow
    } else {
        etiqueta_fast
    }
}

/// D-756 — ESCALADA DE EXIGENCIA TRAS UNA RACHA DE PÉRDIDAS.
///
/// QUÉ ESTABA MAL: la exigencia de desequilibrio de libro tras dos pérdidas
/// seguidas se elevaba con un escalón único y literal (`.max(0,22)` /
/// `.max(0,20)`), que además podía REBAJARLA si el umbral vigente ya era
/// mayor. Y una tercera o cuarta pérdida no cambiaba nada.
///
/// QUÉ GARANTIZA: la misma escalera binaria que gobierna el enfriamiento
/// (D-754). Cada pérdida consecutiva a partir de la segunda DUPLICA el
/// desequilibrio exigido, y el techo es 1 porque es lo que |OBI| puede valer
/// por construcción. Es monótona (nunca relaja) y no tiene escalones
/// inventados. El tope de 8 duplicaciones sólo evita el desbordamiento: a
/// partir de ahí el umbral ya está saturado en 1.
#[inline]
pub fn exigencia_tras_racha(umbral: f64, racha: u32) -> f64 {
    if !umbral.is_finite() {
        return umbral;
    }
    let niveles = racha.saturating_sub(1).min(8) as i32;
    (umbral * 2f64.powi(niveles)).min(1.0)
}

/// QS-K28 — EL RANGO ADMITE UNA REVERSIÓN DE ESE LADO (ramas 7–10).
///
/// QUÉ ESTABA MAL: la puerta de las cuatro ramas de reversión a la media
/// comparaba `macro_trend` con ±0,00010 y `secular_trend` con ±0,0025,
/// literales en unidades de precio. Las mismas magnitudes ya existen
/// tipificadas (`z_macro`, `z_secular`, D-758) y el resto del motor decide
/// «hay tendencia» con ellas: un pb de deriva es ruido en BTC tranquilo y
/// un movimiento grande en una alt dormida. Además
/// `!(h < 0 && s < 0)` era redundante tras `h >= 0`.
///
/// QUÉ GARANTIZA: el comentario D-745 de la puerta pide que «una dirección
/// macro clara» la cierre. Clara = significativa al 95 % en su propia escala:
/// la marea de 2 h no va en contra (signo), la deriva macro no va en contra
/// con |z| > Z95 y el precio no está ya estirado a favor en la escala secular
/// con z > Z95. Espejo exacto por construcción: corto(x) = largo(−x).
#[inline]
pub fn rango_admite_reversion(
    es_largo: bool,
    higher_trend: f64,
    z_macro: f64,
    z_secular: f64,
) -> bool {
    let s = if es_largo { 1.0 } else { -1.0 };
    let z95 = crate::diffusion::Z95;
    s * higher_trend >= 0.0 && s * z_macro >= -z95 && s * z_secular < z95
}

/// CL-4 — τ CON LA QUE NACE UNA POSICIÓN. Es la τ con la que el risk-engine
/// la dimensionó (`ValidatedOrder::tau_ms`, D-745); sólo si esa τ no es un
/// horizonte utilizable (no finita, ≤ 0 o menor que 1 ms tras truncar) se usa
/// el respaldo del llamador. Nunca devuelve 0: un horizonte nulo desarma la
/// gestión por τ de la posición.
#[inline]
pub fn tau_de_apertura(tau_dimensionada_ms: f64, respaldo_ms: u64) -> u64 {
    if tau_dimensionada_ms.is_finite() && tau_dimensionada_ms >= 1.0 {
        tau_dimensionada_ms.min(u64::MAX as f64) as u64
    } else {
        respaldo_ms.max(1)
    }
}

/// CL-19 — ACTIVACIONES DEL BREAKEVEN Y DEL TRAILING (D-727, S-3).
///
/// D-727 fijó que la protección se arma en una FRACCIÓN del recorrido real al
/// objetivo y que el TECHO es el propio objetivo; S-3 modula esa fracción con
/// la persistencia (BE lerp(0,45; 0,65), trailing lerp(0,60; 0,80)). Un volcado
/// de WIP (ac136633, sin número D ni nota) invirtió las cuatro fórmulas de
/// `.max(tp·frac)` a `.min(tp·frac)`: el TP pasó a ser un techo de la
/// activación y el piso físico (fricción + 1,25–1,75 ATR de 1 minuto) pasó a
/// gobernarla. Como el ATR es de 1 minuto y el TP escala con σ(τ), a τ largo
/// toda posición se volvía un scalp: con τ = 4 h (TP ≈ 535 pb) el BE se armaba
/// a +54 pb y el trailing a +61 pb, 20 pb por detrás del precio, mientras el
/// gate había certificado el EV sobre TP ≈ 535 / SL ≈ 238.
///
/// Ahora cada activación es `max(piso físico, fracción·TP)`, acotada por el TP
/// (BE ≤ 0,90·TP, trailing ≤ 0,95·TP) y con el trailing nunca por debajo del
/// BE. Devuelve `(activación_be, activación_trailing)` en fracción de precio.
#[inline]
pub fn activaciones_de_proteccion(
    tp: f64,
    be_frac: f64,
    trail_frac: f64,
    temporal_s: f64,
    piso_rapido: f64,
    piso_lento: f64,
    respiro_rapido: f64,
) -> (f64, f64) {
    let s = if temporal_s.is_finite() {
        temporal_s.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let techo_be = tp * 0.90;
    let techo_trail = tp * 0.95;
    let act_rapida = piso_rapido.max(tp * be_frac).min(techo_be);
    let act_lenta = piso_lento.max(tp * be_frac).min(techo_be);
    let be = (1.0 - s) * act_rapida + s * act_lenta;
    let trail_rapido = (be + respiro_rapido * 0.25)
        .max(tp * trail_frac)
        .min(techo_trail);
    let trail_lento = (be * 1.10).max(tp * trail_frac).min(techo_trail);
    let trail = (1.0 - s) * trail_rapido + s * trail_lento;
    (be, trail.max(be))
}

/// CL-34 — LA ESCALA DEL TRAILING ES LA DISPERSIÓN DEL HORIZONTE DE LA
/// POSICIÓN, NO EL ATR DE 1 MINUTO.
///
/// La escalera del trailing (1,20 / 0,90 / 0,65 / 0,45 «ATR», fases por
/// 1,5–4,5 «ATR», parabólico y contracción) medía en ATR de 1 minuto para
/// cualquier horizonte. CL-19 arma el trailing en fracciones del TP real; a
/// τ = 4 h (TP ≈ 535 pb, ATR ≈ 15 pb) se armaba a +375 pb con el stop a 7 pb
/// del precio, 0,05–0,09 σ del horizonte restante: toda posición larga
/// acababa como un scalp al primer retroceso, el RR realizado caía de 2,25 a
/// ≈ 1,6 y el acierto de equilibrio subía del 32 % al 41 %.
///
/// Ahora la unidad es `tp_sl::dispersion_al_horizonte(atr, τ, H)`, la misma
/// escala en la que el gate fijó el stop (`sl = k·dispersión`), así que la
/// escalera guarda la misma proporción con el stop a cualquier τ. Devuelve la
/// escala en precio (× entrada).
#[inline]
pub fn escala_del_trailing(atr_pct: f64, entrada: f64, tau_ms: f64, hurst: f64) -> f64 {
    risk_engine::tp_sl::dispersion_al_horizonte(atr_pct, tau_ms, hurst) * entrada
}

/// CL-31 — RAMA 15, RESONANCIA EN EL CENTROIDE τ*.
///
/// La persistencia espectral no tiene lado: +1 es continuación del movimiento
/// en curso, sea al alza o a la baja. La rama la comparaba con 0,52 para los
/// largos y con 0,48 para los cortos —la escala [0,1] de un Hurst— sobre un
/// valor en [−1,1]: con persistencia 0,55 el largo moderado pasaba y el corto
/// espejo no, y el corto moderado pedía ANTI-persistencia (reversión) para
/// seguir la señal. Con la persistencia sesgada a +0,9 (CL-30) la rama sólo
/// emitía largos en la zona moderada y el corto nunca cobraba el bono.
///
/// Ahora recibe el índice en [0,1] (`TemporalSpectrum::hurst_at`, 0,5 =
/// browniano) y exige lo mismo a los dos lados: |fused| > 0,38, o |fused| >
/// 0,22 con continuación (h ≥ 0,52); coherencia > 0,12 en su dirección; marea
/// macro no adversa. El bono de convicción es (h − 0,5)⁺·0,5 en ambos lados.
/// Devuelve `(es_largo, confianza)`.
///
/// H2-11 (G2-15, RONDA 3): los cinco cortes eran literales dispersos
/// calibrados a mano — ahora son constantes nombradas PINNEADAS con el
/// mismo valor (bit-exact; el contrato h2_11 los fija). Promoverlos a
/// knobs del genoma sería cambio de conducta: ola futura con oráculo si
/// el consejo lo pide.
pub const FUSED_UMBAL_PLENO: f64 = 0.38;
pub const FUSED_UMBAL_MODERADO: f64 = 0.22;
pub const HURST_CONTINUACION: f64 = 0.52;
pub const COHERENCIA_MINIMA: f64 = 0.12;
pub const MAREA_MACRO_TOLERANCIA: f64 = 0.00020;

#[inline]
pub fn confluencia_resonante(
    fused: f64,
    hurst_tau_star: f64,
    coherencia_larga: f64,
    coherencia_corta: f64,
    marea_macro: f64,
) -> Option<(bool, f64)> {
    confluencia_resonante_con_umbrales(
        fused,
        hurst_tau_star,
        coherencia_larga,
        coherencia_corta,
        marea_macro,
        FUSED_UMBAL_PLENO,
        FUSED_UMBAL_MODERADO,
        HURST_CONTINUACION,
        COHERENCIA_MINIMA,
        MAREA_MACRO_TOLERANCIA,
    )
}

/// Variante desacoplada y parametrizable de confluencia resonante (Ola Ω101).
/// Permite calibración continua, adaptativa y evolutiva preservando bit a bit el contrato canónico h2_11.
#[inline]
pub fn confluencia_resonante_con_umbrales(
    fused: f64,
    hurst_tau_star: f64,
    coherencia_larga: f64,
    coherencia_corta: f64,
    marea_macro: f64,
    fused_umbral_pleno: f64,
    fused_umbral_moderado: f64,
    hurst_continuacion: f64,
    coherencia_minima: f64,
    marea_macro_tolerancia: f64,
) -> Option<(bool, f64)> {
    let continuacion = hurst_tau_star >= hurst_continuacion;
    let bono = (hurst_tau_star - 0.50).max(0.0) * 0.50;
    let largo = (fused > fused_umbral_pleno || (fused > fused_umbral_moderado && continuacion))
        && coherencia_larga > coherencia_minima
        && marea_macro >= -marea_macro_tolerancia;
    let corto = (fused < -fused_umbral_pleno || (fused < -fused_umbral_moderado && continuacion))
        && coherencia_corta > coherencia_minima
        && marea_macro <= marea_macro_tolerancia;
    if largo {
        let conf_base = (0.50 + coherencia_larga * 0.35 + bono).clamp(0.50, 0.95);
        Some((true, conf_base))
    } else if corto {
        let conf_base = (0.50 + coherencia_corta * 0.35 + bono).clamp(0.50, 0.95);
        Some((false, conf_base))
    } else {
        None
    }
}

/// CL-33 — EL LIBRO DE UN EVENTO SIN LIBRO PROPIO.
///
/// El host sólo trae bid/ask en los eventos @depth5; en trades y klines los
/// pasa a 0 y el núcleo fabricaba un libro de ±1 pb alrededor del print. Las
/// entradas sólo se permiten en eventos que no son de depth, así que TODA
/// entrada viva se decidía con ese libro inventado: la puerta de spread veía
/// siempre 2 pb, el precio de entrada era el print ±1 pb y no el ask/bid, y el
/// OFI comparaba el libro inventado con el real del depth anterior (en un
/// libro quieto, cuyo OFI verdadero es 0, su EWMA llegaba a ±0,3 con el signo
/// del último agresor y cruzaba los umbrales de salida de ±0,20). D-707 ya
/// había llevado las CANTIDADES del último libro a estos eventos («el estado
/// del libro es del mercado, no del tipo de evento»); los precios no.
///
/// Regla: el libro del propio evento si trae los dos lados; si no, el último
/// libro medido de la moneda, trasladado lo justo para que el print quede
/// dentro (un print fuera del libro demuestra que el libro se movió) y con su
/// spread medido; sólo sin ningún libro medido, el respaldo de ±1 pb.
/// Devuelve `(bid, ask)`.
#[inline]
pub fn libro_efectivo(precio: f64, bid: f64, ask: f64, ultimo: Option<(f64, f64)>) -> (f64, f64) {
    if bid > 0.0 && ask > 0.0 {
        return (bid, ask);
    }
    if let Some((b, a)) = ultimo {
        let spread = (a - b).max(0.0);
        if precio > a {
            return (precio - spread, precio);
        }
        if precio < b {
            return (precio, precio + spread);
        }
        return (b, a);
    }
    (precio * 0.9999, precio * 1.0001)
}

/// #625 (Ola 46) — EXCESO DE EXCITACIÓN HAWKES λ/μ̂ sobre el estado
/// estacionario. #649 (Ola 49): la fuente única vive en signal-engine
/// (junto a STEADY_STATE_RATIO) y el core la RE-EXPORTA — sus call-sites
/// (#625 PPO, #649 votos espectrales) no cambian.
pub use signal_engine::hawkes_bessel::excitacion_hawkes_norm;

/// D-752 — etiquetas de rama. `SignalIntent::volume_flow_rate` YA transportaba
/// un identificador de rama (1..14) para la traza de apertura, y sobrevive a
/// la arbitración porque todas las fusiones usan `..fast_intent` / `..winner`.
/// Se reutiliza ese canal —en vez de abrir otro— para atribuir cada cierre a
/// la rama que lo originó. Las ramas de respaldo (ML re-centrado, espectro,
/// acción de precio) no lo rellenaban: quedaban todas en 0, indistinguibles.
pub const RAMA_ML_RECENTRADO: f64 = 20.0;
pub const RAMA_ESPECTRO_DIRECTO: f64 = 21.0;
pub const RAMA_TENDENCIA_PERSISTENTE: f64 = 22.0;
pub const RAMA_REVERSION_ANTIPERSISTENTE: f64 = 23.0;
pub const RAMA_MOMENTO_SIN_REGIMEN: f64 = 24.0;
/// Casillas del registro por moneda: cubre las etiquetas 0..=24 con holgura.
pub const N_RAMAS: usize = 32;

use crate::stateful_engine::StatefulEngine;
use quantum_arena::GlobalArena;

fn marcar_insolvencia_si_acreditada(arena: &GlobalArena) {
    let patrimonio = risk_engine::drawdown::capital_del_freno(arena);
    if patrimonio.is_finite() && patrimonio <= 0.0 {
        arena.latch_capital_cero.store(true, Ordering::SeqCst);
        arena.kill_switch_active.store(true, Ordering::SeqCst);
    }
}

use risk_engine::RiskEngine;
use signal_engine::{MakerEngine, MakerQuote, SignalIntent, SignalType};
use std::sync::Arc;
use std::sync::atomic::Ordering;

const CHROMODYNAMIC_GAUGE_SU3_OPERABLE: bool = false;
const DONALDSON_THOMAS_QUANTUM_OPERABLE: bool = false;
const KITAEV_QUANTUM_DOUBLE_OPERABLE: bool = false;

fn c3_reader_value(
    registry: &Option<Arc<omniscient_registry::OmniscientRegistry>>,
    coin_id: usize,
    symbol: &str,
    key: &str,
) -> Option<f64> {
    let sym = if symbol.is_empty() {
        None
    } else {
        Some(symbol)
    };
    registry.as_ref().and_then(|r| {
        r.get_scoped_parameter_value(sym, Some(coin_id), key, false)
            .filter(|value| value.is_finite())
    })
}

#[derive(Default)]
pub struct ChromodynamicGaugeSu3Reader {
    registry: Option<Arc<omniscient_registry::OmniscientRegistry>>,
}

impl strategy_core::QuantumStrategy for ChromodynamicGaugeSu3Reader {
    fn name(&self) -> &str {
        "ChromodynamicGaugeSu3Reader"
    }
    fn init(
        &mut self,
        registry: Arc<omniscient_registry::OmniscientRegistry>,
    ) -> Result<(), String> {
        self.registry = Some(registry);
        Ok(())
    }
    fn evaluate(&self) -> f64 {
        0.0
    }
    fn evaluate_for_coin(&self, coin_id: usize, symbol: &str) -> f64 {
        if !CHROMODYNAMIC_GAUGE_SU3_OPERABLE {
            return 0.0;
        }
        c3_reader_value(
            &self.registry,
            coin_id,
            symbol,
            "chromodynamic_gauge_su3_alpha",
        )
        .unwrap_or(0.0)
        .clamp(-1.0, 1.0)
    }
    fn is_operable_for_coin(&self, coin_id: usize, symbol: &str) -> bool {
        CHROMODYNAMIC_GAUGE_SU3_OPERABLE
            && c3_reader_value(
                &self.registry,
                coin_id,
                symbol,
                "chromodynamic_gauge_su3_alpha",
            )
            .is_some()
    }
}

#[derive(Default)]
pub struct DonaldsonThomasQuantumReader {
    registry: Option<Arc<omniscient_registry::OmniscientRegistry>>,
}

impl strategy_core::QuantumStrategy for DonaldsonThomasQuantumReader {
    fn name(&self) -> &str {
        "DonaldsonThomasQuantumEngine"
    }
    fn init(
        &mut self,
        registry: Arc<omniscient_registry::OmniscientRegistry>,
    ) -> Result<(), String> {
        self.registry = Some(registry);
        Ok(())
    }
    fn evaluate(&self) -> f64 {
        0.0
    }
    fn evaluate_for_coin(&self, coin_id: usize, symbol: &str) -> f64 {
        if !DONALDSON_THOMAS_QUANTUM_OPERABLE {
            return 0.0;
        }
        let veto = c3_reader_value(
            &self.registry,
            coin_id,
            symbol,
            "donaldson_thomas_wall_crossing_veto",
        )
        .unwrap_or(1.0);
        if veto > 0.5 {
            return 0.0;
        }
        c3_reader_value(
            &self.registry,
            coin_id,
            symbol,
            "donaldson_thomas_directional_conviction",
        )
        .unwrap_or(0.0)
        .clamp(-1.0, 1.0)
    }
    fn is_operable_for_coin(&self, coin_id: usize, symbol: &str) -> bool {
        if !DONALDSON_THOMAS_QUANTUM_OPERABLE {
            return false;
        }
        c3_reader_value(
            &self.registry,
            coin_id,
            symbol,
            "donaldson_thomas_directional_conviction",
        )
        .is_some()
            && c3_reader_value(
                &self.registry,
                coin_id,
                symbol,
                "donaldson_thomas_wall_crossing_veto",
            )
            .unwrap_or(1.0)
                <= 0.5
    }
}

#[derive(Default)]
pub struct KitaevQuantumDoubleReader {
    registry: Option<Arc<omniscient_registry::OmniscientRegistry>>,
}

impl strategy_core::QuantumStrategy for KitaevQuantumDoubleReader {
    fn name(&self) -> &str {
        "KitaevQuantumDoubleEngine"
    }
    fn init(
        &mut self,
        registry: Arc<omniscient_registry::OmniscientRegistry>,
    ) -> Result<(), String> {
        self.registry = Some(registry);
        Ok(())
    }
    fn evaluate(&self) -> f64 {
        0.0
    }
    fn evaluate_for_coin(&self, coin_id: usize, symbol: &str) -> f64 {
        if !KITAEV_QUANTUM_DOUBLE_OPERABLE {
            return 0.0;
        }
        let veto = c3_reader_value(
            &self.registry,
            coin_id,
            symbol,
            "kitaev_quantum_double_deconfinement_veto",
        )
        .unwrap_or(1.0);
        if veto > 0.5 {
            return 0.0;
        }
        c3_reader_value(
            &self.registry,
            coin_id,
            symbol,
            "kitaev_quantum_double_directional_signal",
        )
        .unwrap_or(0.0)
        .clamp(-1.0, 1.0)
    }
    fn is_operable_for_coin(&self, coin_id: usize, symbol: &str) -> bool {
        if !KITAEV_QUANTUM_DOUBLE_OPERABLE {
            return false;
        }
        c3_reader_value(
            &self.registry,
            coin_id,
            symbol,
            "kitaev_quantum_double_directional_signal",
        )
        .is_some()
            && c3_reader_value(
                &self.registry,
                coin_id,
                symbol,
                "kitaev_quantum_double_deconfinement_veto",
            )
            .unwrap_or(1.0)
                <= 0.5
    }
}

#[derive(Debug, Clone)]
pub struct ReservedEntryOrder {
    pub order: (bool, f64, f64, f64, f64),
    pub paredes: Option<execution_engine::paredes::Lectura>,
    pub reservation: entry_reservation::EntryReservation,
}

#[derive(Debug, Default)]
pub struct MultiEventEmissions {
    pub entries: Vec<ReservedEntryOrder>,
    pub closed_order: Option<(bool, f64, f64)>,
}

/// En cinta, 0 y 1 conservan el byte del antiguo indicador de pánico.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "u8")]
pub struct TurnoEntrada(u8);
impl TurnoEntrada {
    pub const EVALUAR: Self = Self(0);
    pub const PANICO: Self = Self(1);
    pub const INTERMEDIO: Self = Self(2);
}
impl From<bool> for TurnoEntrada {
    fn from(panico: bool) -> Self {
        Self(u8::from(panico))
    }
}
impl TryFrom<u8> for TurnoEntrada {
    type Error = &'static str;
    fn try_from(byte: u8) -> Result<Self, Self::Error> {
        (byte <= 2).then_some(Self(byte)).ok_or("turno inválido")
    }
}

// F1-077 usa pesos observables para la coherencia y espectrales para la duración.
fn espectro_directo(
    espectro: &quantum_arena::temporal_spectrum::TemporalSpectrum,
) -> Option<(SignalType, u64)> {
    let lado = if espectro.fused_score > 0.60 && espectro.spectral_coherence(true) > 0.15 {
        SignalType::Long
    } else if espectro.fused_score < -0.60 && espectro.spectral_coherence(false) > 0.15 {
        SignalType::Short
    } else {
        return None;
    };
    let tau = espectro.spectral_field(true).resonant_tau_ms;
    Some((lado, tau.clamp(500.0, 3_600_000.0).round() as u64))
}

fn foto_de_admision(
    arena: &GlobalArena,
    moneda: usize,
    multiple: bool,
    candidatos: usize,
) -> Option<(
    [Option<quantum_arena::position::PositionSnapshot>;
        quantum_arena::position::MAX_SPECTRAL_SLOTS],
    bool,
)> {
    if !multiple || candidatos == 0 {
        return None;
    }
    // Ambos candidatos deben ver el mismo estado anterior a la primera reserva.
    let ranuras = arena.coins[moneda].positions.slots().map(|p| p.snapshot());
    Some((ranuras, risk_engine::sonda::hay_sonda_abierta(arena)))
}

fn batch_resonant_slot(
    snapshot: &[Option<quantum_arena::position::PositionSnapshot>;
         quantum_arena::position::MAX_SPECTRAL_SLOTS],
    used: &[bool; quantum_arena::position::MAX_SPECTRAL_SLOTS],
    tau_ms: f64,
    is_long: bool,
) -> Option<usize> {
    let safe_tau = if tau_ms.is_finite() && tau_ms > 10.0 {
        tau_ms
    } else {
        30_000.0
    };
    let ln_target = safe_tau.ln();
    for position in snapshot.iter().flatten() {
        if position.is_long == is_long {
            let open_tau = (position.entry_tau_ms as f64).max(10.0);
            if (ln_target - open_tau.ln()).abs()
                < quantum_arena::position::PositionManager::DEFAULT_RESONANT_DELTA_LN
            {
                return None;
            }
        }
    }
    snapshot
        .iter()
        .enumerate()
        .position(|(index, position)| position.is_none() && !used[index])
}

fn batch_same_direction_unsecured(
    snapshot: &[Option<quantum_arena::position::PositionSnapshot>;
         quantum_arena::position::MAX_SPECTRAL_SLOTS],
    is_long: bool,
    mid_price: f64,
) -> bool {
    for position in snapshot
        .iter()
        .flatten()
        .filter(|position| position.is_long == is_long)
    {
        let entry = position.entry_price;
        if !(entry > 0.0) || !(mid_price > 0.0) {
            return true;
        }
        let pnl = if is_long {
            (mid_price - entry) / entry
        } else {
            (entry - mid_price) / entry
        };
        if !(pnl >= 0.0028) {
            return true;
        }
    }
    false
}

/// Local decision-to-position binding. Not an exchange fill or settlement proof.
/// The enclosing array supplies coin/slot; symbol guards against index reuse.
#[derive(Debug, Clone)]
pub struct CouncilEntryEvidence {
    pub symbol: String,
    pub generation: u64,
    pub is_long: bool,
    pub signals: [f64; 11],
}

/// Causal evidence for delayed branch/forest/ensemble feedback. Coin and slot
/// are supplied by the enclosing array; generation prevents slot-reuse credit.
/// This is local decision provenance, NOT an exchange settlement certificate.
#[derive(Debug, Clone)]
pub struct EntryLearningEvidence {
    pub symbol: String,
    pub generation: u64,
    pub is_long: bool,
    pub decision_time_ms: u64,
    pub branch: Option<usize>,
    pub forest_vote: Option<bool>,
    pub model_predictions: [Option<f64>; 2],
}

/// CL-135 (PR70-INT-04 de la revisión de la Línea G) — lo medido de la orden
/// que abrió una ranura (riesgo al stop y geometría en stops), atado a su
/// generación. Entra en las medias de la cuenta al CERRAR esa posición y sólo
/// si el cierre puede enseñar (entrada confirmada por el exchange, o
/// simulación aislada): una intención que el host vetó o el exchange rechazó
/// nunca llega a medirse.
#[derive(Debug, Clone, Copy)]
pub struct MedidaDeEntrada {
    pub generation: u64,
    pub is_long: bool,
    pub medida: risk_engine::MedidaOrden,
}

/// Axioma VII: God Engine Core
/// Este componente contiene la lógica dura del ciclo HFT,
/// unificando la Arena con los motores, y eliminando la duplicación
/// entre Backtest y Producción.
// ═══════════════════════════════════════════════════════════════════════
// Ola XLIII·A — OBSERVADOR BAYESIANO DE CAMBIO SOBRE EL TRANSPORTE W₁
//
// Contrato (protocolo del repo):
// - Variable: la serie W₁(t) del transporte de Wasserstein del espectro de
//   UN símbolo (publicada en cada actualización espectral).
// - Operador: BOCPD-lite (Adams & MacKay 2007, forma gaussiana): posterior
//   sobre la longitud de segmento (run-length) r con hazard constante
//   H=1/100 y modelo Normal(μ_r, σ) con σ fijado por la escala esperada del
//   transporte (0.35 ejes-log; un eje completo = reestructuración total).
//   p_transition = masa posterior de cambio en t (r=0).
// - Unidades: adimensional [0,1] (probabilidad predictiva de cambio).
// - Contorno: <8 observaciones → p_transition = None (calentamiento); W₁
//   no finito o negativo → observación descartada (sin inventar).
// - Coste: O(R) por observación con R = 128 segmentos truncados.
// - Falsación: W₁ constante bajo → p_transition ≈ hazard; salto brusco de
//   W₁ sostenido → p_transition > 0.5 (tests).
// ═══════════════════════════════════════════════════════════════════════
#[derive(Debug, Clone)]
pub struct W1ChangepointObserver {
    /// Posterior de run-length P(r), truncado a W1_R_MAX.
    run_length_posterior: [f64; 128],
    /// Media del segmento por run-length (estadística suficiente): la
    /// predictiva del segmento estable se aprieta alrededor de SU nivel;
    /// sin ella, un salto grande es igual de improbable bajo cambio y
    /// no-cambio y el detector es ciego (delatado por la falsación).
    segment_mean: [f64; 128],
    n_obs: usize,
    /// Último W₁ observado (para telemetría).
    last_w1: f64,
    /// Ola XLIV: instante del último evento observado. `process_event` y
    /// `process_tick_dual` publican el mismo espectro en el mismo evento; sin
    /// este guard el observador contaba DOS observaciones por evento en vivo
    /// y UNA en los backtests que llaman a dual directamente.
    last_ts: Option<u64>,
}

const W1_R_MAX: usize = 128;
const W1_HAZARD: f64 = 1.0 / 100.0;
/// σ del modelo de emisión del segmento estable: escala esperada del
/// transporte en ejes-log alrededor del nivel del propio segmento.
const W1_EMISSION_SD: f64 = 0.35;
/// σ del PRIOR de segmento nuevo: ancho (cubre hasta ~4 ejes-log, el rango
/// físico completo de W₁). Un W₁ grande es plausible sólo al empezar.
const W1_PRIOR_SD: f64 = 2.0;

impl W1ChangepointObserver {
    pub fn new() -> Self {
        let mut rl = [0.0f64; 128];
        rl[0] = 1.0;
        Self {
            run_length_posterior: rl,
            segment_mean: [0.0; 128],
            n_obs: 0,
            last_w1: 0.0,
            last_ts: None,
        }
    }

    /// Una actualización por timestamp creciente. Una entrada inválida no
    /// consume tiempo; duplicados/retrasos no reescriben evidencia posterior.
    /// El timestamp es la identidad legada: eventos distintos en el mismo ms
    /// necesitan una política de agregación/identidad más fina aguas arriba.
    pub fn observe_at(&mut self, event_time_ms: u64, w1: f64) -> Option<f64> {
        if !w1.is_finite() || w1 < 0.0 {
            return None;
        }
        if self.last_ts.is_some_and(|last| event_time_ms <= last) {
            return self.transition_probability();
        }
        let previous_count = self.n_obs;
        let result = self.observe(w1);
        if self.n_obs != previous_count {
            self.last_ts = Some(event_time_ms);
        }
        result
    }

    /// Actualización transaccional del filtro aproximado de run-length.
    /// Se mantiene el modelo de emisión de XLIV, pero se normaliza en escala
    /// logarítmica. Un error numérico devuelve None y preserva TODO el estado;
    /// no se convierte en posterior cero ni en certeza de estabilidad.
    pub fn observe(&mut self, w1: f64) -> Option<f64> {
        if !w1.is_finite() || w1 < 0.0 {
            return None;
        }
        let sd_new = (W1_PRIOR_SD * W1_PRIOR_SD + W1_EMISSION_SD * W1_EMISSION_SD).sqrt();
        let z_new = w1 / sd_new;
        let log_new = W1_HAZARD.ln() - 0.5 * z_new * z_new - sd_new.ln();
        let mut log_grow = [f64::NEG_INFINITY; W1_R_MAX];
        let mut log_change = [f64::NEG_INFINITY; W1_R_MAX];
        let mut max_log = f64::NEG_INFINITY;
        for r in 0..W1_R_MAX {
            let p = self.run_length_posterior[r];
            if !p.is_finite() || p < 0.0 {
                return None;
            }
            if p == 0.0 {
                continue;
            }
            let z = (w1 - self.segment_mean[r]) / W1_EMISSION_SD;
            log_grow[r] = p.ln() + (-W1_HAZARD).ln_1p() - 0.5 * z * z - W1_EMISSION_SD.ln();
            log_change[r] = p.ln() + log_new;
            max_log = max_log.max(log_grow[r]).max(log_change[r]);
        }
        if !max_log.is_finite() {
            return None;
        }
        let mut new_rl = [0.0; W1_R_MAX];
        let mut new_mean = [0.0; W1_R_MAX];
        for r in 0..W1_R_MAX {
            let grow = (log_grow[r] - max_log).exp();
            let change = (log_change[r] - max_log).exp();
            // El último bin representa la cola saturada, NO masa descartada.
            // La media de cola con edad acotada sigue siendo una aproximación;
            // no se presenta como posterior bayesiano exacto de edad infinita.
            let next = (r + 1).min(W1_R_MAX - 1);
            let grown_mean = self.segment_mean[r] + (w1 - self.segment_mean[r]) / (r as f64 + 2.0);
            new_rl[next] += grow;
            new_mean[next] += grow * grown_mean;
            new_rl[0] += change;
            new_mean[0] += change * (w1 * (W1_PRIOR_SD / sd_new).powi(2));
        }
        let total: f64 = new_rl.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return None;
        }
        for k in 0..W1_R_MAX {
            if new_rl[k] > 0.0 {
                new_mean[k] /= new_rl[k];
            }
            new_rl[k] /= total;
            if !new_mean[k].is_finite() || !new_rl[k].is_finite() {
                return None;
            }
        }
        self.run_length_posterior = new_rl;
        self.segment_mean = new_mean;
        self.last_w1 = w1;
        self.n_obs = self.n_obs.saturating_add(1);
        self.transition_probability()
    }

    /// P(cambio en la última observación) = masa posterior en r=0.
    /// None en calentamiento (<8 observaciones).
    pub fn transition_probability(&self) -> Option<f64> {
        (self.n_obs >= 8).then(|| self.run_length_posterior[0])
    }

    pub fn last_w1(&self) -> f64 {
        self.last_w1
    }
}

impl Default for W1ChangepointObserver {
    fn default() -> Self {
        Self::new()
    }
}

/// REG1 r2: numero de claves literales con indice fijo en los arreglos de
/// handles cacheados (regg!/regc!/reg3! mas los literales del bucle
/// sombra_wb5). REG2 anadio los literales de lectura (indices 198-218).
/// Cada literal `'static` tiene su posicion; una clave desconocida devuelve
/// None y el llamador usa el camino directo.
const REG_KEY_COUNT: usize = 198;

/// REG1 r2: indice fijo de cada clave literal de escritura al registro.
/// Un `match` sobre el literal resuelve la posicion sin SipHash ni heap:
/// sustituye a los HashMap<usize, ParameterHandle> de r1 (cambio MENOR 4).
#[inline(always)]
fn reg_key_idx(key: &str) -> Option<usize> {
    match key {
        "atr_pct" => Some(0),
        "bsd_conviction_modulation" => Some(1),
        "bsd_restoring_current" => Some(2),
        "cointegration_zscore" => Some(3),
        "conformal_accept_long" => Some(4),
        "conformal_accept_short" => Some(5),
        "conformal_alpha" => Some(6),
        "conformal_alpha_eff" => Some(7),
        "conformal_alpha_gauge" => Some(8),
        "conformal_gamma_aci" => Some(9),
        "conformal_gauge_veto_long" => Some(10),
        "conformal_gauge_veto_short" => Some(11),
        "conformal_p_value" => Some(12),
        "conformal_p_value_short" => Some(13),
        "conformal_ym_alignment_long" => Some(14),
        "conformal_ym_alignment_short" => Some(15),
        "consenso_espectral_dominante" => Some(16),
        "consenso_espectral_media" => Some(17),
        "consenso_espectral_tau" => Some(18),
        "cvpin" => Some(19),
        "d147_ev_neto_neg" => Some(20),
        "d147_ev_neto_pos" => Some(21),
        "d147_ev_neto_sin" => Some(22),
        "d147_ev_no_positivo" => Some(23),
        "d147_ev_positivo" => Some(24),
        "d147_ev_sin_ev" => Some(25),
        "dirac_chiral_current" => Some(26),
        "dirac_conviction_modulation" => Some(27),
        "dominant_tau_ms" => Some(28),
        "ema_trend" => Some(29),
        "ema_trend_swing" => Some(30),
        "ema_trend_swing_z" => Some(31),
        "espectral_concentracion" => Some(32),
        "espectral_masa_resuelta" => Some(33),
        "espectral_senal_proyectada" => Some(34),
        "feynman_coherence" => Some(35),
        "freno_duro_caida_en_stops" => Some(36),
        "hawkes_excitation_gene" => Some(37),
        "hawkes_intensity" => Some(38),
        "hebbian_weight" => Some(39),
        "helmholtz_conviction" => Some(40),
        "hidden_liquidity_conformal_scale" => Some(41),
        "hidden_liquidity_pressure" => Some(42),
        "hodge_curl_energy" => Some(43),
        "hodge_curl_share" => Some(44),
        "hodge_gradient_energy" => Some(45),
        "hurst_exponent" => Some(46),
        "hurst_std_error" => Some(47),
        "is_iceberg_active" => Some(48),
        "kahler_current_absent" => Some(49),
        "kahler_restoring_current" => Some(50),
        "kinematic_viscosity" => Some(51),
        "lg22_alarma" => Some(52),
        "lg22_cierres" => Some(53),
        "lg22_estadistico" => Some(54),
        "market_regime_directional_bias" => Some(55),
        "market_regime_p_bull" => Some(56),
        "market_regime_p_chaos" => Some(57),
        "market_regime_p_crash" => Some(58),
        "market_regime_p_range" => Some(59),
        "market_regime_renyi_entropy" => Some(60),
        "market_regime_shannon_entropy" => Some(61),
        "market_regime_turbulence_index" => Some(62),
        "microstructure_noise_variance" => Some(63),
        "mid_price" => Some(64),
        "ml_model_base" => Some(65),
        "ml_prob" => Some(66),
        "ml_prob_motor" => Some(67),
        "multiactivo_acople_banda" => Some(68),
        "multiactivo_mejor_ic" => Some(69),
        "multiactivo_mejor_tau" => Some(70),
        "multifractal_d0_gen" => Some(71),
        "multifractal_d0_media" => Some(72),
        "multifractal_d0_sq" => Some(73),
        "navier_laminar_share" => Some(74),
        "navier_reynolds_number" => Some(75),
        "obi_p80_medido" => Some(76),
        "obi_zscore_gene" => Some(77),
        "order_book_imbalance" => Some(78),
        "order_flow_direction" => Some(79),
        "order_flow_imbalance" => Some(80),
        "order_flow_velocity" => Some(81),
        "orderbook_imbalance" => Some(82),
        "price_acceleration" => Some(83),
        "price_velocity" => Some(84),
        "qo_626_maduros" => Some(85),
        "qo_626_peso_max" => Some(86),
        "qo_648_esc_excluidas" => Some(87),
        "qo_648_ttl_expirado_ts" => Some(88),
        "qo_slot_rechazo" => Some(89),
        "quantum_position_deviation" => Some(90),
        "red_team_clearance_long" => Some(91),
        "red_team_clearance_short" => Some(92),
        "red_team_compound_risk" => Some(93),
        "red_team_veto_long" => Some(94),
        "red_team_veto_short" => Some(95),
        "riemann_gue_conviction" => Some(96),
        "sombra_coax_consenso" => Some(97),
        "sombra_coax_tau_max" => Some(98),
        "sombra_coax_v_max" => Some(99),
        "sombra_confluence_consenso" => Some(100),
        "sombra_confluence_tau_max" => Some(101),
        "sombra_confluence_v_max" => Some(102),
        "sombra_conformal_consenso" => Some(103),
        "sombra_conformal_tau_max" => Some(104),
        "sombra_conformal_v_max" => Some(105),
        "sombra_entropia_consenso" => Some(106),
        "sombra_entropia_tau_max" => Some(107),
        "sombra_entropia_v_max" => Some(108),
        "sombra_feynman_consenso" => Some(109),
        "sombra_feynman_tau_max" => Some(110),
        "sombra_feynman_v_max" => Some(111),
        "sombra_flow_consenso" => Some(112),
        "sombra_flow_tau_max" => Some(113),
        "sombra_flow_v_max" => Some(114),
        "sombra_hawkes_consenso" => Some(115),
        "sombra_hawkes_tau_max" => Some(116),
        "sombra_hawkes_v_max" => Some(117),
        "sombra_nash_consenso" => Some(118),
        "sombra_nash_tau_max" => Some(119),
        "sombra_nash_v_max" => Some(120),
        "sombra_navier_consenso" => Some(121),
        "sombra_navier_tau_max" => Some(122),
        "sombra_navier_v_max" => Some(123),
        "sombra_osc_consenso" => Some(124),
        "sombra_osc_dominante_tau" => Some(125),
        "sombra_osc_dominante_v" => Some(126),
        "sombra_perceptron_consenso" => Some(127),
        "sombra_perceptron_tau_max" => Some(128),
        "sombra_perceptron_v_max" => Some(129),
        "sombra_res_consenso" => Some(130),
        "sombra_res_tau_max" => Some(131),
        "sombra_res_v_max" => Some(132),
        "sombra_shock_salto_banda" => Some(133),
        "sombra_shock_salto_max" => Some(134),
        "sombra_shock_tau_max" => Some(135),
        "sombra_soliton_amplitud_max" => Some(136),
        "sombra_soliton_tau_max" => Some(137),
        "sombra_trend_consenso" => Some(138),
        "sombra_trend_tau_max" => Some(139),
        "sombra_trend_v_max" => Some(140),
        "spectral_p_transition" => Some(141),
        "spectral_w1_transport" => Some(142),
        "spread_speed_of_sound" => Some(143),
        "statarb_beta" => Some(144),
        "statarb_half_life_ms" => Some(145),
        "statarb_ou_zscore" => Some(146),
        "tda_betti_0" => Some(147),
        "tda_betti_1" => Some(148),
        "tda_persistent_entropy" => Some(149),
        "tda_void_risk" => Some(150),
        "trend_direction" => Some(151),
        "tsallis_q_entropy" => Some(152),
        "vecm_zscore" => Some(153),
        "ville_estrategia_e" => Some(154),
        "vol_forecast_base" => Some(155),
        "vol_forecast_pct" => Some(156),
        "wasserstein_barycenter_velocity" => Some(157),
        "wasserstein_conviction_modulation" => Some(158),
        "weak_alpha_signal" => Some(159),
        "yang_mills_action" => Some(160),
        "yang_mills_active_triangles" => Some(161),
        "yang_mills_current" => Some(162),
        "yang_mills_current_absent" => Some(163),
        "sombra_wb5_b_lcb" => Some(164),
        "sombra_wb5_f" => Some(165),
        "sombra_wb5_n" => Some(166),
        "sombra_wb5_p_lcb" => Some(167),
        "sombra_wb5_s" => Some(168),
        // REG2: literales de lectura del inventario agy (indices 198-213).
        "bocpd_actuator_enabled" => Some(169),
        "coherencia_minima" => Some(170),
        "forest6_prob" => Some(171),
        "forest6_ts_ms" => Some(172),
        "fused_umbral_moderado" => Some(173),
        "fused_umbral_pleno" => Some(174),
        "hawkes_contagion_net_role" => Some(175),
        "hurst_continuacion" => Some(176),
        "internal_discrepancy" => Some(177),
        "ls_account_ratio" => Some(178),
        "macro_staleness_ms" => Some(179),
        "marea_macro_tolerancia" => Some(180),
        "ml_model_lift" => Some(181),
        "prospect_pressure" => Some(182),
        "soliton_amplitude" => Some(183),
        "taker_ratio" => Some(184),
        // REG2: get_value_or globales por tick que el inventario agy no listo
        // (su patron de escaneo no incluia get_value_or); indices 214-218.
        // conformal_alpha y microstructure_noise_variance ya tenian indice
        // por ser claves de escritura.
        "quantum_k_spring" => Some(185),
        "quantum_lambda_anharmonic" => Some(186),
        "quantum_alpha" => Some(187),
        "telemetria_sombras_forzada" => Some(188),
        "lh04_z_lcb" => Some(189),
        // SETREG1: escrituras antes sin macro, ahora con handle cacheado
        // (indice 190).
        "qo_613_rho_tau" => Some(190),
        "paredes_compra" => Some(191),
        "paredes_venta" => Some(192),
        "paredes_riesgo_compuesto" => Some(193),
        "paredes_aprueba_compra" => Some(194),
        "paredes_aprueba_venta" => Some(195),
        "paredes_veto_compra" => Some(196),
        "paredes_veto_venta" => Some(197),
        _ => None,
    }
}

/// REG3: claves de `reg_key_idx` con al menos un escritor directo en
/// produccion fuera de `RegCaches` (`set`, `set_for_coin`, `set_scoped`,
/// `register_or_update`, `publicar_coherencia`), por lo que NO se deduplican.
const CLAVES_EXCLUIDAS_DEDUP: [&str; 11] = [
    "forest6_prob",
    "forest6_ts_ms",
    "hawkes_contagion_net_role",
    "internal_discrepancy",
    "lg22_cierres",
    "lg22_estadistico",
    "ls_account_ratio",
    "macro_staleness_ms",
    "qo_613_rho_tau",
    "taker_ratio",
    "vecm_zscore",
];

#[inline(always)]
fn reg_clave_tiene_otro_escritor(key: &str) -> bool {
    CLAVES_EXCLUIDAS_DEDUP.contains(&key)
}

/// REG3: ranura de escritura cacheada con deduplicacion bit a bit (`last_bits`).
struct RegWriteSlot {
    handle: Option<omniscient_registry::ParameterHandle>,
    last_bits: u64,
}

impl RegWriteSlot {
    const EMPTY: Self = Self {
        handle: None,
        last_bits: 0,
    };
}

/// REG3: si la clave no tiene otro escritor en produccion, el handle sigue
/// vigente respecto a `reg.generation()` y los bits IEEE-754 coinciden con
/// `last_bits`, omite la escritura y devuelve `true`. Ante cualquier cambio de
/// bits, handle frio o generacion nueva ejecuta `write_fn` y refresca `last_bits`.
#[inline(always)]
fn reg_write_dedup<F>(
    reg: &omniscient_registry::OmniscientRegistry,
    slot: &mut RegWriteSlot,
    key: &'static str,
    val: f64,
    write_fn: F,
) -> bool
where
    F: FnOnce(&mut Option<omniscient_registry::ParameterHandle>, f64),
{
    let bits = val.to_bits();
    if !reg_clave_tiene_otro_escritor(key)
        && slot.last_bits == bits
        && slot
            .handle
            .as_ref()
            .is_some_and(|h| h.generation() == reg.generation())
    {
        return true;
    }
    write_fn(&mut slot.handle, val);
    slot.last_bits = bits;
    false
}

/// REG1 r2 + REG3: handles de escritura al registro omnisciente cacheados por
/// moneda. Arreglos fijos por indice de clave literal; `simbolo` se invalida
/// cuando `quantum_arena::symbol_registry::generacion()` cambia (guarda CL-89).
struct RegCoinCache {
    /// ámbito "c{coin_id}:{key}"
    moneda: [RegWriteSlot; REG_KEY_COUNT],
    /// CL-89: generacion de symbol_registry con la que se poblo `simbolo`.
    sym_gen: u64,
    /// ámbito "{sym}_{key}" (invalido si `sym_gen` difiere de la vigente)
    simbolo: [RegWriteSlot; REG_KEY_COUNT],
}

impl RegCoinCache {
    #[inline(always)]
    fn new() -> Self {
        Self {
            moneda: std::array::from_fn(|_| RegWriteSlot::EMPTY),
            sym_gen: 0,
            simbolo: std::array::from_fn(|_| RegWriteSlot::EMPTY),
        }
    }
}

/// REG1 r2 + REG3: caches de handles al registro omnisciente (global y por moneda).
struct RegCaches {
    /// ámbito global, indice fijo por clave literal
    global: [RegWriteSlot; REG_KEY_COUNT],
    /// ámbitos por moneda, indexados por coin_id
    coin: Vec<RegCoinCache>,
    /// REG3: contador de escrituras cacheadas omitidas por igualdad bit a bit.
    dedup_skips: u64,
}

impl RegCaches {
    fn new(n_coins: usize) -> Self {
        Self {
            global: std::array::from_fn(|_| RegWriteSlot::EMPTY),
            coin: (0..n_coins).map(|_| RegCoinCache::new()).collect(),
            dedup_skips: 0,
        }
    }
}

/// REG1 + REG3: `registry.set(key, val)` con handle cacheado y dedup bit a bit.
#[inline(always)]
fn reg_set_g(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegCaches,
    key: &'static str,
    val: f64,
) {
    let skipped = match reg_key_idx(key) {
        Some(i) => reg_write_dedup(reg, &mut caches.global[i], key, val, |h, v| {
            reg.set_cached(key, h, v);
        }),
        None => {
            reg.set(key, val);
            false
        }
    };
    if skipped {
        caches.dedup_skips += 1;
    }
}

/// REG1 + REG3: `registry.set_for_coin(coin_id, key, val)` con handle cacheado y dedup bit a bit.
#[inline(always)]
fn reg_set_c(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegCaches,
    coin_id: usize,
    key: &'static str,
    val: f64,
) {
    if caches.coin.len() <= coin_id {
        caches.coin.resize_with(coin_id + 1, RegCoinCache::new);
    }
    let skipped = match reg_key_idx(key) {
        Some(i) => reg_write_dedup(
            reg,
            &mut caches.coin[coin_id].moneda[i],
            key,
            val,
            |h, v| {
                reg.set_for_coin_cached(coin_id, key, h, v);
            },
        ),
        None => {
            reg.set_for_coin(coin_id, key, val);
            false
        }
    };
    if skipped {
        caches.dedup_skips += 1;
    }
}

/// REG1 + REG3: `registry.set_scoped(sym, key, val)` con handle cacheado y dedup bit a bit.
/// `sym_gen` es `symbol_registry::generacion()` leida con Acquire antes de
/// tomar `sym`: si difiere de la guardada, el ambito "{sym}_{key}" puede
/// apuntar a un simbolo que ya no es el del coin_id y se descarta (guarda 3).
#[inline(always)]
fn reg_set_s(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegCaches,
    coin_id: usize,
    sym: &str,
    sym_gen: u64,
    key: &'static str,
    val: f64,
) {
    if caches.coin.len() <= coin_id {
        caches.coin.resize_with(coin_id + 1, RegCoinCache::new);
    }
    let skipped = {
        let cc = &mut caches.coin[coin_id];
        if cc.sym_gen != sym_gen {
            cc.simbolo = std::array::from_fn(|_| RegWriteSlot::EMPTY);
            cc.sym_gen = sym_gen;
        }
        match reg_key_idx(key) {
            Some(i) => reg_write_dedup(reg, &mut cc.simbolo[i], key, val, |h, v| {
                reg.set_scoped_cached(sym, key, h, v);
            }),
            None => {
                reg.set_scoped(sym, key, val);
                false
            }
        }
    };
    if skipped {
        caches.dedup_skips += 1;
    }
}

/// REG1: equivalente al antiguo closure `set_reg`: escribe en los tres
/// âmbitos (global, por moneda y por simbolo) con handles cacheados.
/// Funciones libres para no tomar `&mut self` entero: solo se piden prestados
/// `self.arena.registry` y `self.reg_caches` (prestamos disjuntos de campo).
/// SETREG2 + REG3: escribe global y por moneda (omitiendo simbolo) manteniendo
/// el orden exacto `global -> coin_id` de `reg_set3`, con deduplicacion bit a
/// bit via `reg_set_g` y `reg_set_c` (`reg_write_dedup`).
#[inline(always)]
fn reg_set_gc(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegCaches,
    coin_id: usize,
    key: &'static str,
    val: f64,
) {
    reg_set_g(reg, caches, key, val);
    reg_set_c(reg, caches, coin_id, key, val);
}

/// SETREG2 + REG3: escribe solo por simbolo (cuando `!sym.is_empty()`) con la
/// misma guarda de `sym_gen` y orden que la tercera rama de `reg_set3`, y
/// deduplica bit a bit via `reg_set_s` (`reg_write_dedup`).
#[inline(always)]
fn reg_set_sn(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegCaches,
    coin_id: usize,
    sym: &str,
    sym_gen: u64,
    key: &'static str,
    val: f64,
) {
    if !sym.is_empty() {
        reg_set_s(reg, caches, coin_id, sym, sym_gen, key, val);
    }
}

#[inline(always)]
fn reg_set3(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegCaches,
    coin_id: usize,
    sym: &str,
    sym_gen: u64,
    key: &'static str,
    val: f64,
) {
    reg_set_g(reg, caches, key, val);
    reg_set_c(reg, caches, coin_id, key, val);
    if !sym.is_empty() {
        reg_set_s(reg, caches, coin_id, sym, sym_gen, key, val);
    }
}

/// REG1: macros de escritura al registro con handle cacheado. Reciben
/// `self` (e identificadores locales `coin_id`, `sym`, `sym_gen` segun
/// ambito) desde cada llamada para cumplir la higiene de `macro_rules!`
/// y pedir prestados solo los campos disjuntos `arena.registry` y `reg_caches`.
macro_rules! regg {
    ($self:ident, $key:expr, $val:expr $(,)?) => {
        reg_set_g(&$self.arena.registry, &mut $self.reg_caches, $key, $val)
    };
}
macro_rules! regc {
    ($self:ident, $coin_id:expr, $key:expr, $val:expr $(,)?) => {
        reg_set_c(
            &$self.arena.registry,
            &mut $self.reg_caches,
            $coin_id,
            $key,
            $val,
        )
    };
}
macro_rules! reg3 {
    ($self:ident, $coin_id:expr, $sym:expr, $sym_gen:expr, $key:expr, $val:expr $(,)?) => {
        reg_set3(
            &$self.arena.registry,
            &mut $self.reg_caches,
            $coin_id,
            $sym,
            $sym_gen,
            $key,
            $val,
        )
    };
}
macro_rules! reggc {
    ($self:ident, $coin_id:expr, $key:expr, $val:expr $(,)?) => {
        reg_set_gc(
            &$self.arena.registry,
            &mut $self.reg_caches,
            $coin_id,
            $key,
            $val,
        )
    };
}
macro_rules! regs {
    ($self:ident, $coin_id:expr, $sym:expr, $sym_gen:expr, $key:expr, $val:expr $(,)?) => {
        reg_set_sn(
            &$self.arena.registry,
            &mut $self.reg_caches,
            $coin_id,
            $sym,
            $sym_gen,
            $key,
            $val,
        )
    };
}

/// REG2: handles de LECTURA al registro omnisciente cacheados por moneda.
/// Misma disposicion que RegCaches pero con `ReadLevel`: ademas del handle
/// se cachea la AUSENCIA (revalida solo cuando sube la generacion de
/// inserciones del registro). El valor nunca se cachea: cada lectura lee
/// `value` fresco con el mismo Ordering que la lectura por nombre.
struct RegCoinReadCache {
    /// ámbito "c{coin_id}:{key}"
    moneda: [omniscient_registry::ReadLevel; REG_KEY_COUNT],
    /// CL-89/REG2: generacion de symbol_registry con la que se poblo `simbolo`.
    sym_gen: u64,
    /// ámbito "{sym}_{key}" (invalido si `sym_gen` difiere de la vigente)
    simbolo: [omniscient_registry::ReadLevel; REG_KEY_COUNT],
}

impl RegCoinReadCache {
    #[inline(always)]
    fn new() -> Self {
        Self {
            moneda: std::array::from_fn(|_| omniscient_registry::ReadLevel::Empty),
            sym_gen: 0,
            simbolo: std::array::from_fn(|_| omniscient_registry::ReadLevel::Empty),
        }
    }
}

/// REG2: caches de lectura al registro omnisciente (global y por moneda).
struct RegReadCaches {
    /// ámbito global, indice fijo por clave literal
    global: [omniscient_registry::ReadLevel; REG_KEY_COUNT],
    /// ámbitos por moneda, indexados por coin_id
    coin: Vec<RegCoinReadCache>,
}

impl RegReadCaches {
    fn new(n_coins: usize) -> Self {
        Self {
            global: std::array::from_fn(|_| omniscient_registry::ReadLevel::Empty),
            coin: (0..n_coins).map(|_| RegCoinReadCache::new()).collect(),
        }
    }
}

/// REG2: `registry.get_value_fast(key)` con slot global cacheado.
/// Devuelve Option<f64> igual que la version por nombre (sin filtro finito).
#[inline(always)]
fn reg_read_f(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegReadCaches,
    key: &'static str,
) -> Option<f64> {
    match reg_key_idx(key) {
        Some(i) => reg.read_level(key, &mut caches.global[i]),
        None => reg.get_value_fast(key),
    }
}

/// REG2: `registry.get_value_or(key, default)` con slot global cacheado.
#[inline(always)]
fn reg_read_go(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegReadCaches,
    key: &'static str,
    default: f64,
) -> f64 {
    match reg_key_idx(key) {
        Some(i) => reg.get_value_or_cached(key, default, &mut caches.global[i]),
        None => reg.get_value_or(key, default),
    }
}

/// REG2: `registry.get_for_coin_or(coin_id, key, default)` con slots
/// cacheados (ambito moneda -> global). Misma cadena de caida que por nombre.
#[inline(always)]
fn reg_read_co(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegReadCaches,
    coin_id: usize,
    key: &'static str,
    default: f64,
) -> f64 {
    match reg_key_idx(key) {
        Some(i) => {
            if caches.coin.len() <= coin_id {
                caches.coin.resize_with(coin_id + 1, RegCoinReadCache::new);
            }
            reg.get_for_coin_or_cached(
                coin_id,
                key,
                default,
                &mut caches.coin[coin_id].moneda[i],
                &mut caches.global[i],
            )
        }
        None => reg.get_for_coin_or(coin_id, key, default),
    }
}

/// REG2: `registry.get_for_coin_strict_or(coin_id, key, default)` con slot
/// cacheado del ambito moneda (sin fallback global, igual que por nombre).
#[inline(always)]
fn reg_read_cso(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegReadCaches,
    coin_id: usize,
    key: &'static str,
    default: f64,
) -> f64 {
    match reg_key_idx(key) {
        Some(i) => {
            if caches.coin.len() <= coin_id {
                caches.coin.resize_with(coin_id + 1, RegCoinReadCache::new);
            }
            reg.get_for_coin_strict_or_cached(
                coin_id,
                key,
                default,
                &mut caches.coin[coin_id].moneda[i],
            )
        }
        None => reg.get_for_coin_strict_or(coin_id, key, default),
    }
}

/// REG2: `registry.get_scoped_value_or(sym, key, default)` con slots
/// cacheados (ambito simbolo -> global). `sym_gen` es
/// `symbol_registry::generacion()` leida con Acquire antes de tomar `sym`:
/// si difiere de la guardada, los slots "{sym}_{key}" pueden apuntar a un
/// simbolo que ya no es el del coin_id y se descartan (misma guarda CL-89
/// que en escritura).
#[inline(always)]
fn reg_read_so(
    reg: &omniscient_registry::OmniscientRegistry,
    caches: &mut RegReadCaches,
    coin_id: usize,
    sym: &str,
    sym_gen: u64,
    key: &'static str,
    default: f64,
) -> f64 {
    match reg_key_idx(key) {
        Some(i) => {
            if caches.coin.len() <= coin_id {
                caches.coin.resize_with(coin_id + 1, RegCoinReadCache::new);
            }
            let cc = &mut caches.coin[coin_id];
            if cc.sym_gen != sym_gen {
                cc.simbolo = std::array::from_fn(|_| omniscient_registry::ReadLevel::Empty);
                cc.sym_gen = sym_gen;
            }
            reg.get_scoped_value_or_cached(
                sym,
                key,
                default,
                &mut cc.simbolo[i],
                &mut caches.global[i],
            )
        }
        None => reg.get_scoped_value_or(sym, key, default),
    }
}

/// REG2: macros de lectura al registro con handle cacheado. Mismo patron que
/// regg!/regc!/reg3!: resuelven `self`, `coin_id`, `sym` y `sym_gen` en el
/// sitio de cada llamada y solo piden prestados los campos disjuntos
/// `self.arena.registry` y `self.reg_read_caches`.
macro_rules! regr_f {
    ($self:ident, $key:expr $(,)?) => {
        reg_read_f(&$self.arena.registry, &mut $self.reg_read_caches, $key)
    };
}
macro_rules! regr_go {
    ($self:ident, $key:expr, $default:expr $(,)?) => {
        reg_read_go(
            &$self.arena.registry,
            &mut $self.reg_read_caches,
            $key,
            $default,
        )
    };
}
macro_rules! regr_co {
    ($self:ident, $coin_id:expr, $key:expr, $default:expr $(,)?) => {
        reg_read_co(
            &$self.arena.registry,
            &mut $self.reg_read_caches,
            $coin_id,
            $key,
            $default,
        )
    };
}
macro_rules! regr_cso {
    ($self:ident, $coin_id:expr, $key:expr, $default:expr $(,)?) => {
        reg_read_cso(
            &$self.arena.registry,
            &mut $self.reg_read_caches,
            $coin_id,
            $key,
            $default,
        )
    };
}
macro_rules! regr_so {
    ($self:ident, $coin_id:expr, $sym:expr, $sym_gen:expr, $key:expr, $default:expr $(,)?) => {
        reg_read_so(
            &$self.arena.registry,
            &mut $self.reg_read_caches,
            $coin_id,
            $sym,
            $sym_gen,
            $key,
            $default,
        )
    };
}

/// CALIENTE2: Entrada de cache por coin_id de bosques _MOTOR y _VOL con generaciones.
/// Tupla: `(Option<Arc<NanoForest>>, forest_gen, sym_gen)`. `None` interno cachea
/// ausencia de modelo para `(forest_gen, sym_gen)` observados; `sym_gen` invalida el
/// cache si cambia la identidad de simbolo del slot (`update_dynamic_universe` /
/// `update_registry`) sin mutar `GLOBAL_FORESTS`.
pub type ForestCacheEntry = (
    Option<std::sync::Arc<crate::ml_inference::NanoForest>>,
    u64,
    u64,
);

pub struct GodEngineCore {
    pub arena: Arc<GlobalArena>,
    outcome_context: outcome_context::OutcomeContext,
    /// Sólo el ejecutor vivo puede confiar la meta al libro. Las salidas defensivas siguen en el núcleo.
    pub objetivo_paciente: bool,
    /// P-A (Ola 23): estimador Cramér–Lundberg por moneda sobre cierres
    /// netos (observación al registro; sin consumidor de sizing).
    lundberg_siniestros: Vec<risk_engine::cramer_lundberg::EstimadorSiniestros>,
    /// LG-22 (Línea G, cableado GLM 121): detector e-CUSUM de pérdida de
    /// ventaja POR MONEDA sobre la R neta de cada cierre. Al alarmar
    /// (estadístico ≥ ARL, gobernanza `lg22_arl`, default 200) siembra el
    /// epigenetic_bias (×0.5) — la pausa via el mecanismo de régimen que
    /// LH-04/streak-118 ya consumen (el OU lo relaja si la fuente
    /// recupera: NO absorbente por diseño) — y se REINICIA para seguir
    /// midiendo (Claude: "quién consume la alarma es decisión de sus
    /// dueños": ésta es la de GLM — encoger el tamaño, no matar la fuente).
    pub lg22_detectores: Vec<resultado_orden::DetectorPerdidaDeVentaja>,
    /// #607 (Ola 29): IC cruzado por par×escala entre monedas (observación
    /// al registro; el ρ(τ*) de grupo es decisión del consejo con T-1).
    espectral_ma: quantum_arena::espectral_multiactivo::EspectralMultiactivo,
    /// Ola Ω127: Parámetros dinámicos desacoplados de régimen continuo sin re-alocación ni lookups en hot-path.
    regime_params: quantum_arena::spectral_regime::SpectralRegimeParams,
    /// #626 (Ola 47): habilidad prequential por motor×escala por moneda —
    /// alimenta los pesos de la composición del consenso espectral.
    skill_motores: Vec<signal_engine::skill_motores::SkillMotores>,
    /// #648/H3 (Ola 48): ts de la última composición espectral y su τ
    /// dominante por moneda — para EXPIRAR el veredicto si el stream de
    /// depth cae (sin esto, el último dominante no-cero pisaba el
    /// veredicto escalar en cada trade-tick indefinidamente).
    consenso_ts: Vec<u64>,
    consenso_tau_ms: Vec<f64>,
    /// Host-owned drift veto: blocks entries, not local defensive exits.
    /// Recovery cannot clear the independent arena/executor kill switches.
    drift_entry_veto: bool,
    entry_reservations: Vec<Option<entry_reservation::EntryReservation>>,
    /// Close proposals excluded from economic feedback for missing entry evidence.
    pub diag_unverified_close_total: u64,
    /// Eligible local closes that cannot be attributed to a council decision.
    pub diag_unattributed_council_closes: u64,
    pub risk_engine: RiskEngine,
    pub maker_engines: Vec<MakerEngine>,
    pub feature_engines: Vec<StatefulEngine>,
    pub helmholtz_engines: Vec<dark_alpha_engine::helmholtz_hodge::HelmholtzHodgeEngine>,
    pub hidden_liq_engines: Vec<dark_alpha_engine::hidden_liquidity::HiddenLiquidityEngine>,
    /// CL-88 (atr-2): tick propio por moneda, para núcleos cuyos slots no son
    /// los símbolos del universo vivo (el examen del demonio). Si está, manda
    /// sobre `tick_size_de` como piso de resolución del ATR.
    pub tick_propio: Vec<Option<f64>>,
    /// CL-89 (atr-3): (generación del registro, tick) por moneda. El piso de
    /// resolución se fija dos veces por evento; el tick sólo cambia cuando
    /// se republica el registro o el universo.
    piso_cache: Vec<(u64, f64)>,
    /// ESCRITOR de la física StatArb por moneda (OLA 73, R6-A3/B1). CL-97
    /// (F3.7-02 v2): prueba de reversión de la base ln F − ln S (β = 1) sobre
    /// pares síncronos futuro-spot, en el nodo de la malla τ_k ≤ τ*
    /// (`strategy_core::prueba_reversion`). Publica `statarb_ou_zscore`,
    /// `statarb_half_life_ms` (cota demostrada) y `statarb_beta`; la
    /// instancia del orquestador es lectora pura de esas claves.
    pub statarb_ou_engines: Vec<strategy_core::stat_arb::StatArbEngine>,
    /// CL-78 (F3.7-01): z de la base futuro-spot contra su propia media y
    /// dispersión, por moneda (`vecm_zscore` con spot).
    pub base_z: Vec<base_z::BaseZ>,
    pub tensor_orchestrator: signal_engine::orchestrator::TensorVoteOrchestrator,
    pub quantum_slot_orchestrator:
        signal_engine::quantum_slot_orchestrator::QuantumSlotOrchestrator,
    pub living_graph_orchestrator: omniscient_living_graph::OmniscientLivingGraphOrchestrator,
    /// REG1: handles de escritura al registro omniscente, resueltos una sola
    /// vez por clave literal (ámbitos global, por moneda y por símbolo).
    reg_caches: RegCaches,
    /// REG2: handles de LECTURA al registro omniscente, resueltos una sola
    /// vez por clave literal; cachean tambien la ausencia (revalidada por la
    /// generacion de inserciones) y nunca el valor.
    reg_read_caches: RegReadCaches,
    /// #592 — ancla de la deriva de régimen por moneda: (bits de ln(τ*),
    /// ts_ms de la observación anclada). El crash_flux necesita la deriva de
    /// la escala dominante ENTRE observaciones del régimen (cadencia de una
    /// vela de referencia); por evento, la normalización por-hora satura con
    /// cualquier salto de τ* en milisegundos — ruido del feed, no migración
    /// de escala (señalización de Claude: prev=None congelaba el 35 % del
    /// crash_flux).
    pub regime_drift_prev: Vec<(std::sync::atomic::AtomicU64, std::sync::atomic::AtomicU64)>,
    pub swing_nn: Option<dark_alpha_engine::DarkAlphaEngine>,
    /// F4.7: ensamble online — ambos modelos opinan y el peso emerge del
    /// Brier acumulado (Hedge). Antes: cadena if-else donde el segundo
    /// modelo solo opinaba si el primero no existía.
    pub ensemble: crate::ensemble::ModelEnsemble,
    /// D-432: Ensamble bayesiano escopado por símbolo (1 por moneda) para evitar
    /// contaminación cruzada causal entre activos del universo.
    pub ensembles: Vec<crate::ensemble::ModelEnsemble>,
    /// F8 — ESPECTRO TEMPORAL CONTINUO por símbolo: 32 escalas log-espaciadas
    /// (1ms → ~2.18 años) actualizadas en CADA evento. Reemplaza la visión
    /// binaria scalp/swing: el motor observa todas las escalas a la vez, con
    /// fusión por paridad de riesgo (w ∝ 1/vol_de_desviación).
    pub temporal_spectrum: Vec<quantum_arena::temporal_spectrum::TemporalSpectrum>,
    /// (Ola XLIII·A, F1-033) Observador bayesiano del TRANSPORTE espectral (W₁) por
    /// moneda: posterior de run-length del BOCPD-lite. p_transition alta =
    /// la masa del espectro está RESTRUCTURÁNDOSE. Actualizado a cadencia física de régimen (60s)
    /// o bajo gobernanza (bocpd_actuator_enabled) para eliminar 99% de sobrecarga en camino caliente.
    pub w1_bocpd: Vec<W1ChangepointObserver>,
    /// XXXIII: liquidation evidence belongs to this core and to an exact symbol.
    liquidation_states: Vec<Option<liquidation_feed::LiquidationState>>,
    pub liquidation_diagnostics: liquidation_feed::LiquidationDiagnostics,
    /// ESPECTRO PREDICTIVO por simbolo (D-742b): el tape a todas las escalas
    /// y el pronostico en linea de volatilidad y volumen a cualquier
    /// horizonte, con su habilidad medida fuera de muestra. Observacion pura
    /// por ahora: se publica al registry y NADIE decide todavia con ello -
    /// primero se mide en el forense, despues se conecta.
    pub spectral_forecast: Vec<quantum_arena::spectral_tape::SpectralForecastBank>,

    /// F4.7: último precio de kline CERRADO por coin — para calibrar el
    /// ensamble con la dirección realizada de cada vela.
    kline_close_memory: Vec<f64>,
    /// CL-33: último libro (bid, ask) medido por moneda, para los eventos que
    /// no traen libro propio (trades y klines del host).
    ultimo_libro: Vec<Option<(f64, f64)>>,
    paredes: Vec<(u64, execution_engine::paredes::Observador)>,
    pub model_rx: Option<std::sync::mpsc::Receiver<dark_alpha_engine::DarkAlphaEngine>>,
    pub last_ml_prob: f32,
    pub flight_recorder: Option<Arc<telemetry_server::FlightRecorder>>,
    /// F1-076: Bandera que evita la duplicación de publicaciones del campo espectral
    /// cuando `process_event` llama inmediatamente a `process_tick_dual` en el mismo tick.
    pub spectral_published_in_current_event: bool,
    pub reality: reality_physics::RealityPhysics,
    /// Last finite estimate by symbol; a different asset must never inherit it.
    reality_fee_history: Vec<Option<(String, f64, f64)>>,
    local_close_accounting: Vec<
        Option<(
            close_accounting::LocalCloseAccounting,
            quantum_arena::dimensionable::ClaveReserva,
        )>,
    >,
    pub last_fast_intent: Vec<SignalIntent>,
    pub last_slow_intent: Vec<SignalIntent>,
    /// Compatibility/diagnostic mirror only. Learning requires a generation binding.
    pub last_senior_signals: Vec<[[f64; 11]; quantum_arena::position::MAX_SPECTRAL_SLOTS]>,
    pub council_entry_evidence:
        Vec<[Option<CouncilEntryEvidence>; quantum_arena::position::MAX_SPECTRAL_SLOTS]>,
    pub entry_learning_evidence:
        Vec<[Option<EntryLearningEvidence>; quantum_arena::position::MAX_SPECTRAL_SLOTS]>,
    /// CL-135 — la medida de la orden de cada ranura, hasta su cierre.
    pub medida_de_entrada:
        Vec<[Option<MedidaDeEntrada>; quantum_arena::position::MAX_SPECTRAL_SLOTS]>,
    /// Por moneda y solo en esta sesión: generación de símbolos, cierres y f amortiguada.
    ultima_wb5: Vec<Option<(u64, f64, f64)>>,
    pub consejo_deliberacion: metacortex_engine::consejo_seniors::ConsejoDeliberacion,
    pub lead_lag_engine: feature_engine::LeadLagAlphaEngine,
    /// OLA Ω37/Ω38: Motor de descomposición ortogonal de Helmholtz-Hodge sobre flujos L2/L3
    pub hodge_flow_engine: feature_engine::HelmholtzHodgeFlowEngine,
    /// OLA Ω36/Ω38: Motor de fibrado gauge y curvatura de Yang-Mills sobre el universo multiactivo
    pub yang_mills_engine: strategy_core::yang_mills_gauge::YangMillsGaugeEngine,
    /// OLA Ω139: Motor cuántico de variedades de Kähler y conjetura de Hodge
    pub kahler_hodge_engine: strategy_core::KahlerHodgeEngine,
    /// OLA Ω140: Motor cuántico del espectro de ceros de Riemann Zeta y GUE (Montgomery-Odlyzko)
    pub riemann_zeta_gue_engines: Vec<risk_engine::RiemannZetaGueEngine>,
    /// OLA Ω141: Motor aritmético-modular de curvas elípticas y Conjetura de Birch y Swinnerton-Dyer (BSD)
    pub bsd_engines: Vec<strategy_core::BirchSwinnertonDyerEngine>,
    /// OLA Ω142: Motor cuántico-topológico del Teorema del Índice de Atiyah-Singer y Operador de Dirac
    pub dirac_engines: Vec<dark_alpha_engine::AtiyahSingerDiracEngine>,
    /// OLA Ω143: Motor cuántico-hidrodinámico de Transporte Óptimo de Wasserstein-Kantorovich W_2 (Benamou-Brenier)
    pub wasserstein_engines: Vec<quantum_arena::WassersteinKantorovichEngine>,
    /// OLA Ω220 (Átomo 4.3): Motor de Persistencia Topológica TDA y números de Betti en stack.
    pub topological_engines: Vec<quantum_arena::TopologicalPersistenceEngine>,
    /// OLA Ω220 (Átomo 4.3): Compuerta de defensa adversarial pre-trade determinista en tiempo real.
    pub red_team_gate: execution_engine::RedTeamPreTradeGate,
    /// El host instala una comparación para un solo evento y la retira al volver.
    pub puerta_libro: Option<puerta_libro::Comparacion>,
    /// OLA Ω53: Motor hidrodinámico de Navier-Stokes y número de Reynolds para flujos L2/L3
    pub navier_stokes_engines: Vec<feature_engine::NavierStokesReynoldsEngine>,
    pub latest_prices: Vec<f64>,
    pub latest_ofis: Vec<f64>,
    pub latest_timestamps: Vec<u64>,
    pub latest_returns: Vec<f64>,
    pub ppo_engine: dark_alpha_engine::online_ppo::OnlinePpoPolicyEngine,
    pub online_learner: metacortex_engine::online_learning::OnlineLearningModule,
    /// #26: Sistema inmune vivo para registro y amortiguación de traumas de predicción
    pub immune_system: metacortex_engine::immune_system::LivingImmuneSystem,
    /// OLA Ω120: Auditor Interno (El Anti-Sistema) para verificación independiente de fills y tribunal de autoengaño
    pub auditor_interno: audit_engine::auditor_interno::AuditorInterno,
    /// Cache de generación del genoma aplicado: refresh_models solo
    /// re-aplica el envelope de disco si su generación es MÁS NUEVA que la
    /// última aplicada. Antes re-aplicaba ciegamente cada 1000 ticks y PISABA
    /// todo hot-swap no promovido (cosecha del shadow forest, mutaciones de
    /// exploración) — el bloqueo #2 del genoma bt/prod.
    pub applied_generation: std::sync::atomic::AtomicU64,
    /// X-019: mtime del último sobre de genomas visto — evita disco+parse
    /// en el hot loop cuando no hay evolución nueva.
    genomes_mtime: Option<std::time::SystemTime>,
    /// CL-40: sólo el núcleo conectado a la ejecución sigue al almacén; el
    /// que evalúa un genoma concreto (examen, bosque sombra, backtests) lo
    /// conserva.
    pub recarga_genoma: recarga_genoma::RecargaGenoma,
    /// R4.3 — calibrador conformal real (antes: constante 0.95).
    pub conformal: conformal::ConformalCalibrator,
    /// D-619 (DÉCIMA OLA): mapa aprendido de la puntuación de confianza a la
    /// probabilidad real de acierto (escalado de Platt con prior identidad).
    pub confidence_calibrator: calibration::PlattCalibrator,
    /// CERT-M2-H03 — calibradores PER-SÍMBOLO: los globales arriba eran
    /// alimentados por TODAS las monedas (exchangeability rota cross-asset:
    /// el conformal aprendía un blend BTC+NEAR+ATOM). El índice es coin_id;
    /// si el slot no existe, se cae al global (compat).
    pub conformal_by_coin: Vec<conformal::ConformalCalibrator>,
    pub calibrator_by_coin: Vec<calibration::PlattCalibrator>,
    /// CL-108 — observaciones de los calibradores (por moneda y global),
    /// anotadas al alimentarlos para restaurarlos tras un reinicio
    /// (`estado_aprendido.rs`).
    pub(crate) registro_calibrador: Vec<std::collections::VecDeque<estado_aprendido::Observacion>>,
    pub(crate) registro_calibrador_global:
        std::collections::VecDeque<estado_aprendido::Observacion>,
    /// CL-108d (T2-3 de la Línea G) — PnL realizado y bruto de las sesiones
    /// anteriores, por moneda, restaurado del estado aprendido. No entra en
    /// `metrics.pnl_realized`/`pnl_gross`, que son acumuladores de la sesión
    /// (los leen el demonio, la deriva frente al control y el validador de
    /// paridad); se suma al guardar.
    pub(crate) pnl_previo: Vec<(f64, f64)>,
    /// CL-118 (T2-5 de la Línea G) — monedas del estado restaurado que no
    /// están en el universo de este arranque: se vuelven a guardar tal cual,
    /// para no perder su evidencia.
    pub(crate) monedas_fuera_del_universo: Vec<estado_aprendido::MonedaGuardada>,
    /// CERT-M2-C02 — proceso de Hawkes POR SÍMBOLO. Cada TRADE real excita
    /// el proceso (record_event); λ/μ verdadero se publica al registry.
    /// Antes el slot 'hawkes_intensity' llevaba un proxy de aceleración/ATR
    /// (mislabel documentado por la auditoría décima) y la matemática
    /// Σα·e^(−βΔt) de hawkes_bessel.rs vivía muerta sin callers.
    pub hawkes_by_coin: Vec<signal_engine::hawkes_bessel::HawkesBesselEngine>,
    /// DIAG R4 (transitorio): cuello post-orden.
    pub diag_council_vetoes: u64,
    /// LG-1: intenciones de rama aplanadas por convicción no positiva.
    pub diag_sin_conviccion: u64,
    pub diag_opened: u64,
    /// B3.18 — entradas vetadas por el gate de ensamble (la predicción
    /// decidió NO): diagnóstico de cuánto consume el sistema la predicción.
    pub diag_ml_vetoes: u64,
    /// RB-V1a: las intenciones que el riesgo validó y vetaron el consejo o el
    /// ML-GATE, juzgadas en sombra. Sólo se escribe: ninguna decisión lo lee.
    pub sombra_vetos: sombra_vetos::SombraVetos,
    /// WB-4a (EN SOMBRA): las mismas intenciones vetadas con su score y su p
    /// de hoy, etiquetadas por triple barrera, más las ejecutadas, en un
    /// calibrador propio. Sólo se escribe: ninguna decisión lo lee.
    pub libro_decisiones: libro_decisiones::LibroDecisiones,
    /// D147 (EN SOMBRA) — compuerta de valor esperado ex ante. Contadores de
    /// ENTRADAS abiertas por motivo (`ev_ex_ante` de la orden: >0 positivo,
    /// <=0 no positivo, None sin_ev) y, al cerrar, el PnL neto acumulado y el
    /// número de cierres por cohorte. Sólo se escribe: ninguna decisión lo lee
    /// y la repetición lo exporta en `ReplayStats`.
    pub d147_ev_positivo: u64,
    pub d147_ev_no_positivo: u64,
    pub d147_ev_sin_ev: u64,
    pub d147_ev_cierres_pos: u64,
    pub d147_ev_cierres_neg: u64,
    pub d147_ev_cierres_sin: u64,
    pub d147_ev_neto_pos: f64,
    pub d147_ev_neto_neg: f64,
    pub d147_ev_neto_sin: f64,
    /// F1-054 (Ola Ω168): órdenes aprobadas por Consejo y ML descartadas por falta de margen libre,
    /// por no alcanzar el notional mínimo o por exceder el colchón de capital.
    pub diag_margin_drops: u64,
    pub diag_cartera_margen_sin_evidencia: u64,
    /// MOD2/7-010 (DEC-14): declarados, exportados al backtest de evolución
    /// y JAMÁS incrementados — telemetría estructuralmente falsa (siempre 0).
    /// Conservados por compatibilidad del struct; su eliminación pertenece
    /// a la FASE 2 de erradicación swing/scalp.
    pub diag_close_wins: u64,
    pub diag_close_total: u64,
    pub diag_notional_sum: f64,
    pub diag_notional_max: f64,
    pub diag_pnl_sum: f64,
    /// Diagnóstico por dirección del embudo de entrada (sólo telemetría).
    pub diag_dir: direction_diag::DirectionDiag,
    /// RB-E2: lo que el embudo vivo cuenta y `diag_dir` no (ticks bloqueados
    /// por causa, intenciones sin ranura, rechazos del riesgo por motivo).
    /// Sólo telemetría: ninguna decisión lo lee.
    pub diag_embudo: embudo_vivo::ContadoresNucleo,
    /// CL-142: escribe las trazas de diagnóstico (OPEN/CLOSE TRACE, ML-GATE,
    /// ML-DIAG, ML-HEARTBEAT, DIAG, carga de DarkAlpha). `false` sólo en los
    /// núcleos auxiliares (`new_auxiliar`); no cambia ninguna decisión.
    pub trazas_diagnosticas: bool,
    pub cierres_de_prueba: Option<Arc<CierresDePrueba>>,
    /// CL-142b: tope por tiempo de los avisos que se contaban en eventos.
    avisos: avisos::AvisosDelNucleo,
    /// D-752 — HISTORIAL DE ACIERTO POR RAMA Y POR MONEDA. Índice externo:
    /// `coin_id`; interno: la etiqueta de rama que viaja en
    /// `SignalIntent::volume_flow_rate`. Esto NO es telemetría: es la fuente
    /// de la convicción que las ramas de respaldo emiten (ver
    /// `conviccion_de_rama`). Por moneda porque la exchangeabilidad se rompe
    /// entre activos, igual que ya ocurre con `conformal_by_coin`.
    pub rama_registro: Vec<[TasaAcierto; N_RAMAS]>,
    /// LG-1b: ancla temporal del olvido del registro por rama, por moneda.
    pub rama_registro_ancla_ms: Vec<u64>,
    /// Legacy last-opening mirror only: NOT evidence for any slot's close.
    /// Operational feedback uses `entry_learning_evidence` per position.
    pub rama_abierta: Vec<Option<usize>>,
    /// D-752 — HISTORIAL DIRECCIONAL DEL BOSQUE ONLINE, medido por el núcleo.
    /// El productor (`online_daemon`) publica `forest6_acc` SIN tamaño de
    /// muestra, así que esa cifra no admite cota inferior alguna. El núcleo
    /// mide lo único que puede medir por sí mismo: si el voto del bosque en la
    /// apertura coincidió con el resultado del cierre.
    pub bosque_registro: Vec<TasaAcierto>,
    /// Legacy last-opening mirror (`true` = up), not operational close evidence.
    pub bosque_voto_abierto: Vec<Option<bool>>,
    /// D-756 — DISTRIBUCIÓN MEDIDA DE |OFI|, |OBI| Y DEL SCORE MICRO, POR
    /// MONEDA, con los estimadores P² que ya existían en
    /// `quantum_arena::adaptive_quantiles` y que NO tenían ni un solo
    /// llamador fuera de sus propios tests: la maquinaria anti-hardcode del
    /// repositorio estaba construida y desconectada. Ahora alimenta los
    /// suelos de los umbrales de flujo y libro, de modo que «desequilibrio
    /// significativo» signifique el percentil 80 de lo que ESTE símbolo hace,
    /// y no un número escrito a mano.
    pub cuantiles: Vec<quantum_arena::adaptive_quantiles::AdaptiveQuantileEngine>,
    /// CALIENTE2: Cache por coin_id de los bosques _MOTOR y _VOL con generacion.
    pub forest_cache_motor: Vec<Option<ForestCacheEntry>>,
    pub forest_cache_vol: Vec<Option<ForestCacheEntry>>,
}

/// Una publicación por clave visible, compartida por las sombras del mismo host.
#[derive(Default)]
pub struct CierresDePrueba {
    recientes: std::sync::Mutex<std::collections::VecDeque<(u64, String, String)>>,
    siguiente: std::sync::atomic::AtomicU64,
}

impl CierresDePrueba {
    fn admitir(&self, ts: u64, simbolo: &str, precio: f64) -> Option<u64> {
        let clave = (ts, simbolo.to_owned(), format!("{precio:.6}"));
        let mut vistas = self.recientes.lock().unwrap_or_else(|e| e.into_inner());
        if vistas.contains(&clave) {
            return None;
        }
        if vistas.len() == 256 {
            vistas.pop_front();
        }
        vistas.push_back(clave);
        Some(self.siguiente.fetch_add(1, Ordering::Relaxed))
    }
}

impl GodEngineCore {
    /// Isolated local simulation by default. A live host must select its
    /// provenance explicitly; sharing the core does not imply sharing outputs.
    pub fn new(arena: Arc<GlobalArena>) -> Self {
        Self::new_with_outcome_context(arena, outcome_context::OutcomeContext::IsolatedSimulation)
    }

    pub fn new_with_outcome_context(
        arena: Arc<GlobalArena>,
        outcome_context: outcome_context::OutcomeContext,
    ) -> Self {
        Self::construir(arena, outcome_context, true)
    }

    /// CL-142 (C-F6): núcleo auxiliar del proceso vivo (examen walk-forward
    /// del demonio, universos sombra). Decide igual que `new`, pero no
    /// escribe trazas de diagnóstico en el log del host: el examen construye
    /// 25 núcleos por ronda y cada uno repetía la carga de DarkAlpha y sus
    /// primeras 100 OPEN/CLOSE TRACE, que además se contaban como órdenes
    /// reales en `scripts/monitor_demo.ps1`.
    pub fn new_auxiliar(arena: Arc<GlobalArena>) -> Self {
        Self::construir(
            arena,
            outcome_context::OutcomeContext::IsolatedSimulation,
            false,
        )
    }

    /// F1-106 (Ola Ω164): Configura explícitamente el modelo DarkAlpha para inferencia (patrón builder).
    pub fn with_swing_nn(mut self, nn: dark_alpha_engine::DarkAlphaEngine) -> Self {
        self.swing_nn = Some(nn);
        self
    }

    /// F1-106 (Ola Ω164): Carga explícitamente el modelo DarkAlpha para un símbolo desde models/ si existe.
    /// Cumple estrictamente la doctrina LG-23 ("construir el núcleo NO carga modelos del disco").
    pub fn load_dark_alpha_if_present(&mut self, symbol: &str) {
        if let Some(nn) = crate::model_reload::load_dark_alpha_model(symbol) {
            self.swing_nn = Some(nn);
        }
    }

    /// Sincroniza dinámicamente las comisiones de la física de ejecución con las observadas en el arena.
    /// Devuelve si ambas observaciones son finitas para admitir nuevas entradas.
    /// La última estimación finita puede conservarse para cierres defensivos.
    #[inline(always)]
    pub fn sync_reality_fees_from_arena(&mut self) -> bool {
        let maker = self
            .arena
            .config
            .live_maker_fee
            .load(std::sync::atomic::Ordering::Relaxed);
        let taker = self
            .arena
            .config
            .live_taker_fee
            .load(std::sync::atomic::Ordering::Relaxed);
        self.reality.sync_with_arena_fees(maker, taker);
        maker.is_finite() && taker.is_finite()
    }

    /// Devuelve las tasas (maker, taker) actualmente activas en la física de ejecución interna.
    #[inline(always)]
    pub fn reality_fees(&self) -> (f64, f64) {
        (self.reality.maker_fee(), self.reality.taker_fee())
    }

    fn sync_reality_fees_for_coin(&mut self, coin_id: usize) -> bool {
        // D-725: replay/forensic callers may register specs without publishing
        // a live universe. Resolve the same slot identity as the fee book and
        // the order/spec readers, without mutating either global registry.
        let rates = self.arena.config.fee_rates_for(coin_id);
        let Some(history) = self.reality_fee_history.get_mut(coin_id) else {
            return false;
        };
        let reality = &mut self.reality;
        let resolved = quantum_arena::symbol_registry::with_symbol(coin_id, |symbol| {
            if let Some((maker, taker)) = rates {
                reality.sync_with_arena_fees(maker, taker);
                match history {
                    Some((previous, m, t)) if previous.eq_ignore_ascii_case(symbol) => {
                        *m = maker;
                        *t = taker;
                    }
                    _ => *history = Some((symbol.to_owned(), maker, taker)),
                }
                true
            } else {
                if let Some((_, maker, taker)) = history
                    .as_ref()
                    .filter(|(s, _, _)| s.eq_ignore_ascii_case(symbol))
                {
                    reality.sync_with_arena_fees(*maker, *taker);
                } else {
                    // Explicit scenario for an unknown asset's defensive close only.
                    *reality = reality_physics::RealityPhysics::new(reality.mode);
                }
                false
            }
        });
        resolved.unwrap_or_else(|| {
            // An unidentified slot must not inherit another asset's last rates.
            *reality = reality_physics::RealityPhysics::new(reality.mode);
            false
        })
    }

    pub fn exigir_confirmacion_en_cinta(&mut self) {
        self.outcome_context = outcome_context::OutcomeContext::Reproduccion;
    }
    pub fn precio_cierre_para_cinta(&self, i: usize) -> Option<f64> {
        Some(self.local_close_accounting.get(i)?.as_ref()?.0.exit_price)
    }
    pub fn liquidacion_para_cinta(&self, i: usize) -> Option<liquidation_feed::LiquidationState> {
        self.liquidation_states.get(i)?.clone()
    }
    pub fn reponer_liquidacion(
        &mut self,
        i: usize,
        estado: Option<liquidation_feed::LiquidationState>,
    ) {
        if let Some(slot) = self.liquidation_states.get_mut(i) {
            *slot = estado;
        }
    }
    /// Consume this tick's local accounting without reconstructing fees at current rates.
    pub fn take_local_close_accounting(
        &mut self,
        coin_id: usize,
    ) -> Option<close_accounting::LocalCloseAccounting> {
        self.tomar_cierre_con_reserva(coin_id)
            .map(|(recibo, _)| recibo)
    }

    pub fn tomar_cierre_con_reserva(
        &mut self,
        coin_id: usize,
    ) -> Option<(
        close_accounting::LocalCloseAccounting,
        quantum_arena::dimensionable::ClaveReserva,
    )> {
        self.local_close_accounting
            .get_mut(coin_id)
            .and_then(Option::take)
    }

    fn construir(
        arena: Arc<GlobalArena>,
        outcome_context: outcome_context::OutcomeContext,
        trazas_diagnosticas: bool,
    ) -> Self {
        let initial_capital = arena.config.base_capital.load(Ordering::Relaxed);
        let initial_maker_fee = arena.config.live_maker_fee.load(Ordering::Relaxed);
        let initial_taker_fee = arena.config.live_taker_fee.load(Ordering::Relaxed);
        // LG-23: construir el núcleo NO carga modelos del disco. Ω144 lo hacía
        // aquí: la clave es el nombre del archivo y `store_global` sustituye la
        // entrada, así que pisaba el predictor que un oráculo (T-1/T-2/T-3)
        // acababa de registrar, sólo cuando `models/` era alcanzable desde la
        // carpeta de ejecución; y cada candidato del demonio/Darwin releía el
        // directorio. El host carga los suyos antes de construir el núcleo
        // (`refresh_ml_models`); las herramientas que quieran los del disco
        // llaman `model_reload::preload_models_from_disk()` explícitamente.

        // F1-108: Inicializar hilo grabador de datasets para evitar latencia de thread spawn en hot path
        crate::dataset_recorder::init_dataset_recorder();

        // D-605: una entrada por moneda del arena, con su misma capacidad.
        let n_coins = quantum_arena::state::MAX_COINS;
        let mut maker_engines = Vec::with_capacity(n_coins);
        let mut feature_engines = Vec::with_capacity(n_coins);
        let mut helmholtz_engines = Vec::with_capacity(n_coins);

        for _ in 0..n_coins {
            maker_engines.push(MakerEngine::new(0.0005));
            feature_engines.push(StatefulEngine::new());
            helmholtz_engines.push(
                dark_alpha_engine::helmholtz_hodge::HelmholtzHodgeEngine::new(
                    dark_alpha_engine::helmholtz_hodge::HelmholtzHodgeParams::default(),
                ),
            );
        }

        let mut tensor_orchestrator =
            signal_engine::orchestrator::TensorVoteOrchestrator::new(Arc::clone(&arena));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::coaxial_breakout::CoaxialBreakoutEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::game_theoretic_nash::GameTheoreticNashEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::hawkes_bessel::HawkesBesselEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::flow_excitation_confluence::FlowExcitationConfluenceEngine::default(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::proyeccion_espectral::ProyeccionEspectralEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::perceptron_gate::PerceptronGateEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::quantum_oscillator::QuantumOscillatorEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::renyi_tsallis_entropy::RenyiTsallisEntropyEngine::default(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::soliton_wave::SolitonWaveEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::stochastic_resonance::StochasticResonanceEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::supersonic_shockwave::SupersonicShockwaveEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::conformal_reversion_filter::ConformalReversionFilterEngine::default(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::trend_runner::HighPayoffTrendRunner::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::flow_impulse::FlowImpulseEngine::default(),
        ));
        // FIX #781: Registrar JohansenVecmEngine en el orquestador central
        tensor_orchestrator.add_strategy(Box::new(
            strategy_core::vecm_arbitrage::JohansenVecmEngine::default(),
        ));
        // OLA 73 (R6-A5): LECTOR PURO del registro. La fisica viva no vive
        // aqui: `statarb_ou_engines` (por moneda) es la unica instancia que
        // avanza en el hot-path (CL-97: prueba de reversion de la base) y
        // publica `statarb_ou_zscore`/`statarb_half_life_ms`/`statarb_beta`.
        tensor_orchestrator.add_strategy(Box::new(strategy_core::stat_arb::StatArbEngine::new(
            30, 1.5,
        )));
        tensor_orchestrator.add_strategy(Box::new(
            strategy_core::yang_mills_gauge::YangMillsGaugeEngine::new(n_coins),
        ));
        tensor_orchestrator.add_strategy(Box::new(strategy_core::KahlerHodgeEngine::new(n_coins)));
        // REV-5: Registrar NavierStokesManifoldEngine y FeynmanPropagatorEngine en el orquestador central
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::navier_stokes_manifold::NavierStokesManifoldEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(
            signal_engine::feynman_propagator::FeynmanPropagatorEngine::new(),
        ));
        tensor_orchestrator.add_strategy(Box::new(crate::ChromodynamicGaugeSu3Reader::default()));
        tensor_orchestrator.add_strategy(Box::new(
            strategy_core::chromodynamic_gauge_su3::ChromodynamicGaugeSu3Engine::default(),
        ));
        tensor_orchestrator.add_strategy(Box::new(crate::DonaldsonThomasQuantumReader::default()));
        tensor_orchestrator.add_strategy(Box::new(crate::KitaevQuantumDoubleReader::default()));

        // F1-106 (Ola Ω164): El constructor del núcleo NO carga modelos de disco (doctrina LG-23).
        // Evita lecturas síncronas de disco, parseo de JSON y alocación transitoria repetitiva en
        // cada candidato del demonio (nucleo_del_examen) y mutante de Darwin. El host vivo (god_engine.rs:3268)
        // inyecta el modelo al arranque y las herramientas usan load_dark_alpha_if_present o with_swing_nn.
        let swing_nn = None;

        let ppo_engine = dark_alpha_engine::online_ppo::OnlinePpoPolicyEngine::new([
            0.40, 0.40, 0.20, 0.15, 0.10,
        ]);
        let online_learner =
            metacortex_engine::online_learning::OnlineLearningModule::new(0.001, 0.9);

        let fb_ofi = arena.config.dynamic_ofi_threshold.load(Ordering::Relaxed);
        let fb_obi = arena.config.obi_threshold_at_tau(60_000.0);
        let fb_score = arena.config.tech_threshold.load(Ordering::Relaxed);

        let mut core = Self {
            arena,
            outcome_context,
            objetivo_paciente: false,
            lundberg_siniestros: (0..n_coins)
                .map(|_| risk_engine::cramer_lundberg::EstimadorSiniestros::new())
                .collect(),
            lg22_detectores: (0..n_coins)
                .map(|_| resultado_orden::DetectorPerdidaDeVentaja::nuevo())
                .collect(),
            espectral_ma: quantum_arena::espectral_multiactivo::EspectralMultiactivo::new(n_coins),
            regime_params: quantum_arena::spectral_regime::SpectralRegimeParams::default(),
            skill_motores: (0..n_coins)
                .map(|_| signal_engine::skill_motores::SkillMotores::new())
                .collect(),
            consenso_ts: vec![0; n_coins],
            consenso_tau_ms: vec![0.0; n_coins],
            drift_entry_veto: false,
            entry_reservations: vec![None; n_coins],
            diag_unverified_close_total: 0,
            diag_unattributed_council_closes: 0,
            risk_engine: RiskEngine::new(initial_capital),
            maker_engines,
            feature_engines,
            helmholtz_engines,
            hidden_liq_engines: (0..n_coins)
                .map(|_| dark_alpha_engine::hidden_liquidity::HiddenLiquidityEngine::default())
                .collect(),
            tick_propio: vec![None; n_coins],
            piso_cache: vec![(0, 0.0); n_coins],
            base_z: (0..n_coins).map(|_| base_z::BaseZ::new()).collect(),
            statarb_ou_engines: (0..n_coins)
                .map(|_| {
                    // CL-97: β fija en 1 (sin RLS): con β estimada sobre los
                    // mismos datos el residuo revierte por construcción.
                    strategy_core::stat_arb::StatArbEngine::new(30, 1.5).with_prueba_reversion()
                })
                .collect(),
            tensor_orchestrator,
            quantum_slot_orchestrator:
                signal_engine::quantum_slot_orchestrator::QuantumSlotOrchestrator::default(),
            living_graph_orchestrator:
                omniscient_living_graph::OmniscientLivingGraphOrchestrator::new(n_coins),
            reg_caches: RegCaches::new(n_coins),
            reg_read_caches: RegReadCaches::new(n_coins),
            swing_nn,
            ensemble: crate::ensemble::ModelEnsemble::new(),
            ensembles: (0..n_coins)
                .map(|_| crate::ensemble::ModelEnsemble::new())
                .collect(),
            temporal_spectrum: (0..n_coins)
                .map(|_| quantum_arena::temporal_spectrum::TemporalSpectrum::new())
                .collect(),
            w1_bocpd: (0..n_coins).map(|_| W1ChangepointObserver::new()).collect(),
            spectral_forecast: (0..n_coins)
                .map(|_| quantum_arena::spectral_tape::SpectralForecastBank::new())
                .collect(),
            kline_close_memory: vec![0.0; n_coins],
            ultimo_libro: vec![None; n_coins],
            paredes: (0..n_coins).map(|_| Default::default()).collect(),
            liquidation_states: vec![None; n_coins],
            liquidation_diagnostics: liquidation_feed::LiquidationDiagnostics::default(),
            model_rx: None,
            last_ml_prob: 0.5,
            flight_recorder: None,
            reality: reality_physics::RealityPhysics::with_fees(
                reality_physics::EngineMode::HyperRealistic,
                initial_maker_fee,
                initial_taker_fee,
            ),
            reality_fee_history: vec![None; n_coins],
            local_close_accounting: vec![None; n_coins],
            last_fast_intent: vec![SignalIntent::flat(); n_coins],
            last_slow_intent: vec![SignalIntent::flat(); n_coins],
            last_senior_signals: vec![
                [[0.0; 11]; quantum_arena::position::MAX_SPECTRAL_SLOTS];
                n_coins
            ],
            council_entry_evidence: (0..n_coins)
                .map(|_| std::array::from_fn(|_| None))
                .collect(),
            entry_learning_evidence: (0..n_coins)
                .map(|_| std::array::from_fn(|_| None))
                .collect(),
            medida_de_entrada: vec![[None; quantum_arena::position::MAX_SPECTRAL_SLOTS]; n_coins],
            ultima_wb5: vec![None; n_coins],
            consejo_deliberacion: metacortex_engine::consejo_seniors::ConsejoDeliberacion::new(),
            lead_lag_engine: feature_engine::LeadLagAlphaEngine::new(50),
            hodge_flow_engine: feature_engine::HelmholtzHodgeFlowEngine::new(n_coins),
            yang_mills_engine: strategy_core::yang_mills_gauge::YangMillsGaugeEngine::new(n_coins),
            kahler_hodge_engine: strategy_core::KahlerHodgeEngine::new(n_coins),
            riemann_zeta_gue_engines: (0..n_coins)
                .map(|_| risk_engine::RiemannZetaGueEngine::new())
                .collect(),
            bsd_engines: (0..n_coins)
                .map(|_| strategy_core::BirchSwinnertonDyerEngine::new())
                .collect(),
            dirac_engines: (0..n_coins)
                .map(|_| dark_alpha_engine::AtiyahSingerDiracEngine::new())
                .collect(),
            wasserstein_engines: (0..n_coins)
                .map(|_| quantum_arena::WassersteinKantorovichEngine::new())
                .collect(),
            topological_engines: (0..n_coins)
                .map(|_| quantum_arena::TopologicalPersistenceEngine::new())
                .collect(),
            red_team_gate: execution_engine::RedTeamPreTradeGate::default(),
            puerta_libro: None,
            navier_stokes_engines: (0..n_coins)
                .map(|_| feature_engine::NavierStokesReynoldsEngine::new())
                .collect(),
            latest_prices: vec![0.0; n_coins],
            latest_ofis: vec![0.0; n_coins],
            latest_timestamps: vec![0; n_coins],
            latest_returns: vec![0.0; n_coins],
            ppo_engine,
            online_learner,
            immune_system: metacortex_engine::immune_system::LivingImmuneSystem::new_deferred("."),
            auditor_interno: audit_engine::auditor_interno::AuditorInterno::with_capital(
                initial_capital,
            ),
            applied_generation: std::sync::atomic::AtomicU64::new(0),
            genomes_mtime: None,
            recarga_genoma: recarga_genoma::RecargaGenoma::para(outcome_context),
            conformal: conformal::ConformalCalibrator::new(),
            confidence_calibrator: calibration::PlattCalibrator::new(),
            conformal_by_coin: (0..n_coins)
                .map(|_| conformal::ConformalCalibrator::new())
                .collect(),
            calibrator_by_coin: (0..n_coins)
                .map(|_| calibration::PlattCalibrator::new())
                .collect(),
            registro_calibrador: (0..n_coins)
                .map(|_| std::collections::VecDeque::new())
                .collect(),
            registro_calibrador_global: std::collections::VecDeque::new(),
            pnl_previo: vec![(0.0, 0.0); n_coins],
            monedas_fuera_del_universo: Vec::new(),
            hawkes_by_coin: (0..n_coins)
                .map(|_| signal_engine::hawkes_bessel::HawkesBesselEngine::new())
                .collect(),
            regime_drift_prev: (0..n_coins)
                .map(|_| {
                    (
                        std::sync::atomic::AtomicU64::new(0),
                        std::sync::atomic::AtomicU64::new(0),
                    )
                })
                .collect(),
            diag_council_vetoes: 0,
            diag_sin_conviccion: 0,
            diag_opened: 0,
            diag_ml_vetoes: 0,
            sombra_vetos: sombra_vetos::SombraVetos::new(n_coins),
            libro_decisiones: libro_decisiones::LibroDecisiones::new(n_coins),
            d147_ev_positivo: 0,
            d147_ev_no_positivo: 0,
            d147_ev_sin_ev: 0,
            d147_ev_cierres_pos: 0,
            d147_ev_cierres_neg: 0,
            d147_ev_cierres_sin: 0,
            d147_ev_neto_pos: 0.0,
            d147_ev_neto_neg: 0.0,
            d147_ev_neto_sin: 0.0,
            diag_margin_drops: 0,
            diag_cartera_margen_sin_evidencia: 0,
            diag_close_wins: 0,
            diag_close_total: 0,
            diag_notional_sum: 0.0,
            diag_notional_max: 0.0,
            diag_pnl_sum: 0.0,
            diag_dir: direction_diag::DirectionDiag::default(),
            diag_embudo: embudo_vivo::ContadoresNucleo::default(),
            trazas_diagnosticas,
            cierres_de_prueba: None,
            avisos: avisos::AvisosDelNucleo::new(n_coins),
            rama_registro: vec![[TasaAcierto::default(); N_RAMAS]; n_coins],
            rama_registro_ancla_ms: vec![0; n_coins],
            rama_abierta: vec![None; n_coins],
            bosque_registro: vec![TasaAcierto::default(); n_coins],
            bosque_voto_abierto: vec![None; n_coins],
            cuantiles: (0..n_coins)
                .map(|_| {
                    quantum_arena::adaptive_quantiles::AdaptiveQuantileEngine::with_fallbacks(
                        fb_ofi, fb_obi, fb_score,
                    )
                })
                .collect(),
            spectral_published_in_current_event: false,
            forest_cache_motor: vec![None; n_coins],
            forest_cache_vol: vec![None; n_coins],
        };
        core.sync_council_params_from_arena();
        core
    }

    pub fn get_features(&self, coin_id: usize) -> [f32; 12] {
        self.feature_engines[coin_id].get_features()
    }

    /// Sincroniza los parámetros del Consejo Deliberativo (CouncilParams) desde la configuración
    /// lock-free del Arena (QuantumConfig), erradicando las constantes estáticas congeladas (Ola Ω95).
    #[inline]
    pub fn sync_council_params(
        params: &mut metacortex_engine::consejo_seniors::CouncilParams,
        cfg: &quantum_arena::QuantumConfig,
    ) {
        let approval = cfg.council_approval_threshold.load(Ordering::Relaxed);
        let override_sup = cfg.council_supermajority_override.load(Ordering::Relaxed);
        let floor = cfg.council_override_signal_floor.load(Ordering::Relaxed);
        let penalty = cfg.council_override_penalty.load(Ordering::Relaxed);
        let k = cfg.council_shrinkage_k.load(Ordering::Relaxed);
        let breaker = cfg.council_cascade_severity_breaker.load(Ordering::Relaxed);
        let veto_floor = cfg.council_utility_veto_floor.load(Ordering::Relaxed);
        let veto_wr = cfg.council_utility_veto_wr.load(Ordering::Relaxed);
        let slip_floor = cfg.council_fast_slippage_floor.load(Ordering::Relaxed);
        let slip_span = cfg.council_slow_slippage_span.load(Ordering::Relaxed);
        let max_dd = cfg.council_max_drawdown_limit.load(Ordering::Relaxed);
        let streak_decay = cfg.council_streak_decay_rate.load(Ordering::Relaxed);
        let causal_veto = cfg.council_causal_veto_threshold.load(Ordering::Relaxed);
        let causal_imbalance = cfg
            .council_causal_min_book_imbalance
            .load(Ordering::Relaxed);
        let causal_risk = cfg.council_causal_aligned_max_risk.load(Ordering::Relaxed);
        let curl_att = cfg.council_hodge_curl_attenuation.load(Ordering::Relaxed);
        let lam_floor = cfg.council_hodge_laminar_floor.load(Ordering::Relaxed);
        let ym_ref = cfg.council_ym_ref_current.load(Ordering::Relaxed);
        let ym_max_w = cfg.council_ym_max_weight.load(Ordering::Relaxed);
        let ml_dz = cfg.council_ml_dead_zone.load(Ordering::Relaxed);
        let ml_fe = cfg.council_ml_full_edge.load(Ordering::Relaxed);
        let meta_dd_m = cfg.council_meta_dd_penalty_mult.load(Ordering::Relaxed);
        let meta_max_dd = cfg.council_meta_max_dd_penalty.load(Ordering::Relaxed);
        let meta_maj_f = cfg.council_meta_majority_factor.load(Ordering::Relaxed);
        let meta_sol_f = cfg.council_meta_solitary_factor.load(Ordering::Relaxed);
        let whale_z_thresh = cfg.council_whale_z_threshold.load(Ordering::Relaxed);
        let whale_floor = cfg.council_whale_min_floor.load(Ordering::Relaxed);
        let liq_mult = cfg.council_liq_decay_mult.load(Ordering::Relaxed);
        let liq_floor = cfg.council_liq_min_floor.load(Ordering::Relaxed);
        let crowd_decay = cfg.council_crowd_imbalance_decay.load(Ordering::Relaxed);
        let crowd_floor = cfg.council_crowd_min_floor.load(Ordering::Relaxed);
        let devil_weight = cfg.council_devil_advocate_weight.load(Ordering::Relaxed);
        let disc_thresh = cfg
            .council_discrepancy_veto_threshold
            .load(Ordering::Relaxed);
        let tr_floor = cfg.council_tracker_weight_floor.load(Ordering::Relaxed);
        let tr_cap = cfg.council_tracker_weight_cap.load(Ordering::Relaxed);

        if (0.0..=1.0).contains(&approval) {
            params.approval_threshold = approval;
        }
        if (0.0..=1.0).contains(&override_sup) {
            params.supermajority_override = override_sup;
        }
        if (0.0..=1.0).contains(&floor) {
            params.override_signal_floor = floor;
        }
        if (0.0..=1.0).contains(&penalty) {
            params.override_penalty = penalty;
        }
        if k.is_finite() && k > 0.0 {
            params.shrinkage_k = k;
        }
        if (0.0..=1.0).contains(&breaker) {
            params.cascade_severity_breaker = breaker;
        }
        if (0.0..=0.50).contains(&veto_floor) {
            params.utility_veto_floor = veto_floor;
        }
        if (0.0..=1.0).contains(&veto_wr) {
            params.utility_veto_wr = veto_wr;
        }
        if (0.0..=500.0).contains(&slip_floor) {
            params.fast_slippage_floor = slip_floor;
        }
        if (0.0..=1000.0).contains(&slip_span) {
            params.slow_slippage_span = slip_span;
        }
        if (0.0..=1.0).contains(&max_dd) && max_dd > 0.0 {
            params.max_drawdown_limit = max_dd;
        }
        if (0.0..=10.0).contains(&streak_decay) {
            params.streak_decay_rate = streak_decay;
        }
        if (0.0..=1.0).contains(&causal_veto) && causal_veto > 0.0 {
            params.causal_veto_threshold = causal_veto;
        }
        if (0.0..=1.0).contains(&causal_imbalance) {
            params.causal_min_book_imbalance = causal_imbalance;
        }
        if (0.0..=1.0).contains(&causal_risk) {
            params.causal_aligned_max_risk = causal_risk;
        }
        if (0.0..=1.0).contains(&curl_att) {
            params.hodge_curl_attenuation = curl_att;
        }
        if (0.0..=1.0).contains(&lam_floor) {
            params.hodge_laminar_floor = lam_floor;
        }
        if (0.0..=1.0).contains(&ym_ref) && ym_ref > 0.0 {
            params.ym_ref_current = ym_ref;
        }
        if (0.0..=1.0).contains(&ym_max_w) {
            params.ym_max_weight = ym_max_w;
        }
        if (0.0..=0.40).contains(&ml_dz) {
            params.ml_dead_zone = ml_dz;
        }
        if (0.01..=0.80).contains(&ml_fe) && ml_fe > params.ml_dead_zone {
            params.ml_full_edge = ml_fe;
        }
        if (0.0..=20.0).contains(&meta_dd_m) {
            params.meta_dd_penalty_mult = meta_dd_m;
        }
        if (0.0..=1.0).contains(&meta_max_dd) {
            params.meta_max_dd_penalty = meta_max_dd;
        }
        if (0.0..=1.0).contains(&meta_maj_f) {
            params.meta_majority_factor = meta_maj_f;
        }
        if (0.0..=1.0).contains(&meta_sol_f) {
            params.meta_solitary_factor = meta_sol_f;
        }
        if (0.5..=10.0).contains(&whale_z_thresh) {
            params.whale_z_threshold = whale_z_thresh;
        }
        if (0.10..=0.99).contains(&whale_floor) {
            params.whale_min_floor = whale_floor;
        }
        if (0.1..=10.0).contains(&liq_mult) {
            params.liq_decay_mult = liq_mult;
        }
        if (0.05..=0.95).contains(&liq_floor) {
            params.liq_min_floor = liq_floor;
        }
        if (0.01..=5.0).contains(&crowd_decay) {
            params.crowd_imbalance_decay = crowd_decay;
        }
        if (0.10..=0.99).contains(&crowd_floor) {
            params.crowd_min_floor = crowd_floor;
        }
        if (0.5..=10.0).contains(&devil_weight) {
            params.devil_advocate_weight = devil_weight;
        }
        if (0.05..=0.50).contains(&disc_thresh) {
            params.discrepancy_veto_threshold = disc_thresh;
        }
        if (0.10..=0.90).contains(&tr_floor) && (1.10..=5.0).contains(&tr_cap) && tr_floor < tr_cap
        {
            params.tracker_weight_floor = tr_floor;
            params.tracker_weight_cap = tr_cap;
        }
    }

    /// Sincroniza los hiperparámetros del módulo de aprendizaje online continuo (Ola Ω119).
    #[inline]
    pub fn sync_online_learning_params(
        learner: &mut metacortex_engine::online_learning::OnlineLearningModule,
        cfg: &quantum_arena::QuantumConfig,
    ) {
        let lr = cfg.online_learning_rate.load(Ordering::Relaxed);
        let mom = cfg.online_momentum.load(Ordering::Relaxed);
        let q = cfg.online_q_noise.load(Ordering::Relaxed);
        let r = cfg.online_r_noise.load(Ordering::Relaxed);
        let l2 = cfg.online_l2_decay.load(Ordering::Relaxed);

        let opt_lr = if lr.is_finite() && lr > 0.0 {
            Some(lr as f32)
        } else {
            None
        };
        let opt_mom = if mom.is_finite() && mom >= 0.0 {
            Some(mom as f32)
        } else {
            None
        };
        let opt_q = if q.is_finite() && q > 0.0 {
            Some(q as f32)
        } else {
            None
        };
        let opt_r = if r.is_finite() && r > 0.0 {
            Some(r as f32)
        } else {
            None
        };
        let opt_l2 = if l2.is_finite() && l2 > 0.0 {
            Some(l2 as f32)
        } else {
            None
        };

        learner.update_hyperparameters(opt_lr, opt_mom, opt_q, opt_r, opt_l2);
    }

    #[inline]
    pub fn sync_auditor_interno_params(
        auditor: &mut audit_engine::auditor_interno::AuditorInterno,
        cfg: &quantum_arena::QuantumConfig,
    ) {
        let auto = cfg.tribunal_autoengaño_threshold.load(Ordering::Relaxed);
        let pelig = cfg
            .tribunal_culpable_peligroso_threshold
            .load(Ordering::Relaxed);
        let recup = cfg
            .tribunal_culpable_recuperable_threshold
            .load(Ordering::Relaxed);
        let of_rec = cfg.tribunal_overfitting_recent_min.load(Ordering::Relaxed);
        let of_oos = cfg.tribunal_overfitting_oos_max.load(Ordering::Relaxed);
        let mut t = auditor.thresholds;
        if (0.05..=1.0).contains(&auto) {
            t.autoengano_threshold = auto;
        }
        if (0.01..=0.50).contains(&pelig) {
            t.culpable_peligroso_threshold = pelig;
        }
        if (0.001..=0.25).contains(&recup) {
            t.culpable_recuperable_threshold = recup;
        }
        if (0.0..=1.0).contains(&of_rec) {
            t.overfitting_recent_min = of_rec;
        }
        if (-1.0..=0.0).contains(&of_oos) {
            t.overfitting_oos_max = of_oos;
        }
        auditor.update_thresholds(t);
    }

    /// F412/F413/F271 (Sol, censo C-F7b §3): registra en el canal
    /// INDEPENDIENTE del Auditor Interno un cierre confirmado por el
    /// exchange (fills del user-data stream del host). Fuente ajena al
    /// cierre interno del núcleo: sin ella, las tres patas de la
    /// discrepancia son tautológicas y el veto no debe dispararse.
    /// El journal del canal está acotado (MAX_FILLS_INDEPENDIENTES) y
    /// rechaza flotantes no finitos — Higiene de RAM del box de 16 GB.
    #[inline]
    pub fn registrar_fill_independiente_host(
        &mut self,
        fill: audit_engine::auditor_interno::ExchangeFillRecord,
    ) {
        self.auditor_interno.record_fill_independiente(fill);
    }

    pub fn drenar_auditor(
        &mut self,
        canal: &mut audit_engine::auditor_interno::CanalAuditor,
    ) -> Option<audit_engine::auditor_interno::CoberturaAuditor> {
        self.auditor_interno.observar_canal(canal);
        let (antes, cobertura) =
            canal.drenar(|cierre| self.registrar_fill_independiente_host(cierre));
        if antes == 0 && cobertura.faltan != 0 {
            // La muestra es de cartera. Una moneda sin otro cierre conservaría la nota anterior.
            let registro = &self.arena.registry;
            for moneda in 0..self.arena.coins.len() {
                for clave in [
                    "internal_discrepancy",
                    "sombra_wr_disc",
                    "sombra_wr_disc_ee",
                    "sombra_wr_disc_n",
                    "sombra_wr_disc_mitad_a",
                    "sombra_wr_disc_mitad_b",
                    "sombra_friccion_real_menos_modelada_bp",
                    "sombra_friccion_ee_bp",
                    "sombra_friccion_mitad_a_bp",
                    "sombra_friccion_mitad_b_bp",
                    "sombra_friccion_n",
                    "friccion_promovida_bp",
                ] {
                    if registro.get_for_coin_strict(moneda, clave).is_some() {
                        registro.set_for_coin(moneda, clave, f64::NAN);
                    }
                }
            }
        }
        (cobertura.faltan != 0 && cobertura.faltan != antes).then_some(cobertura)
    }

    /// F412/F413/F271 (censo C-F7b §3, prioridad 1, 2026-10-18): publica la
    /// discrepancia del Auditor Interno de `coin_id` con PUERTA DE EVIDENCIA.
    /// Sin canal independiente suficiente no se publica `internal_discrepancy`
    /// (se retira con NaN, que el consejo lee como ausente: no veta). Las tres
    /// patas eran tautológicas sin canal independiente (sharpe sin escritor ⇒
    /// claim 0.0; wr del mismo cierre con el mismo predicado; dd actual vs
    /// máximo histórico del diario de cartera) y el veto disparaba solo sin
    /// decaer (13 → 16,9 ⇒ 0,231 > 0,20 vetando todas las monedas). Sin
    /// `registry.set` global: contaminaba entre monedas vía el fallback al
    /// global de get_for_coin_or / get_scoped_value_or.
    ///
    /// LG-33b: la afirmación de drawdown es la caída máxima pico-valle del diario
    /// interno, la misma definición que la referencia independiente. Antes era la
    /// caída ACTUAL desde la base (0 con la cuenta sobre la base): tras una caída
    /// de más del 20 % desde un pico, el veto quedaba fijo y era absorbente.
    pub fn publicar_discrepancia_auditor(&self, coin_id: usize, internal_wr: f64) {
        // F1-006 (Ola Ω152): lectura estricta por moneda de internal_sharpe (0.0 si ausente).
        let internal_sharpe =
            self.arena
                .registry
                .get_for_coin_strict_or(coin_id, "internal_sharpe", 0.0);
        let dd_interno = self.auditor_interno.drawdown_maximo_interno();
        if let Some(disc) = self
            .auditor_interno
            .compute_internal_discrepancy_evidenciada(internal_sharpe, internal_wr, dd_interno)
        {
            self.arena
                .registry
                .set_for_coin(coin_id, "internal_discrepancy", disc);
        } else {
            // LG-33: sin evidencia (< MIN_FILLS_SOMBRA cierres independientes)
            // se retira cualquier valor anterior: NaN se lee como ausente y el
            // asiento no veta.
            self.arena
                .registry
                .set_for_coin(coin_id, "internal_discrepancy", f64::NAN);
        }
    }

    /// SOL (2026-10-19, censo C-F7b §3-2): publica las SOMBRAS del auditor
    /// para `coin_id` — sólo telemetría por moneda, NINGUNA decisión las lee
    /// hoy. Existen para medir con intervalo y estabilidad OOS las dos patas
    /// que el censo marcó ciegas: la discrepancia de win rate (F413, hoy
    /// calculada y descartada dentro de `calculate_max_discrepancy`) y la
    /// fricción real menos la modelada por el gate.
    ///
    /// Puertas de evidencia (igual que `internal_discrepancy`): sin canal
    /// independiente suficiente (MIN_FILLS_SOMBRA) no se publica nada, y sin
    /// fricción modelo sana (precio/ATR vivos) no se publica la de fricción.
    /// Clave ausente ⇒ ausencia de dato, jamás cero inventado.
    pub fn publicar_sombras_auditor(&self, coin_id: usize, internal_wr: f64) {
        if let Some(s) = self.auditor_interno.sombra_wr_disc(internal_wr) {
            self.arena
                .registry
                .set_for_coin(coin_id, "sombra_wr_disc", s.disc);
            self.arena
                .registry
                .set_for_coin(coin_id, "sombra_wr_disc_ee", s.ee_real);
            self.arena
                .registry
                .set_for_coin(coin_id, "sombra_wr_disc_n", s.n as f64);
            // SOL (2026-10-20, §3-4): estabilidad OOS de la pata de WR — el
            // veto ya la consume vía su cota inferior (disc − ee); las mitades
            // quedan publicadas para observabilidad y consumidores futuros.
            self.arena
                .registry
                .set_for_coin(coin_id, "sombra_wr_disc_mitad_a", s.disc_mitad_a);
            self.arena
                .registry
                .set_for_coin(coin_id, "sombra_wr_disc_mitad_b", s.disc_mitad_b);
        }
        let Some(friccion_bp) = self.friccion_modelada_rt_bp(coin_id) else {
            return;
        };
        if let Some(f) = self.auditor_interno.sombra_friccion_bp(friccion_bp) {
            self.arena.registry.set_for_coin(
                coin_id,
                "sombra_friccion_real_menos_modelada_bp",
                f.media_bp,
            );
            self.arena
                .registry
                .set_for_coin(coin_id, "sombra_friccion_ee_bp", f.ee_bp);
            // SOL (2026-10-20, §3-3): las mitades y el n que el contrato
            // de consumo necesita para promover (o no) la corrección.
            self.arena.registry.set_for_coin(
                coin_id,
                "sombra_friccion_mitad_a_bp",
                f.media_mitad_a_bp,
            );
            self.arena.registry.set_for_coin(
                coin_id,
                "sombra_friccion_mitad_b_bp",
                f.media_mitad_b_bp,
            );
            self.arena
                .registry
                .set_for_coin(coin_id, "sombra_friccion_n", f.n as f64);
            // Observabilidad de la promo: cuánto se promovió al gate.
            let promo = self.correccion_friccion_promovida_bp(coin_id, friccion_bp);
            self.arena
                .registry
                .set_for_coin(coin_id, "friccion_promovida_bp", promo);
        }
    }

    #[inline]
    pub fn sync_navier_stokes_and_microstructure_params(&mut self) {
        let crit_lam = self
            .arena
            .config
            .navier_critical_laminar
            .load(Ordering::Relaxed);
        let crit_turb = self
            .arena
            .config
            .navier_critical_turbulent
            .load(Ordering::Relaxed);
        let tau_relax = self
            .arena
            .config
            .navier_relaxation_time_s
            .load(Ordering::Relaxed);
        let ns_params = feature_engine::NavierStokesParams {
            critical_reynolds_laminar: crit_lam,
            critical_reynolds_turbulent: crit_turb,
            relaxation_time_s: tau_relax,
            ewma_alpha: 0.05,
        };
        for engine in self.navier_stokes_engines.iter_mut() {
            engine.update_params(ns_params);
        }

        let ofi_alpha = self.arena.config.ofi_ewma_alpha.load(Ordering::Relaxed);
        for fe in self.feature_engines.iter_mut() {
            fe.ofi_model.set_alpha(ofi_alpha);
        }

        // F1-079 (Ola Ω183): Sincronización de respaldos fríos de cuantiles adaptativos desde QuantumConfig
        let fb_ofi = self
            .arena
            .config
            .dynamic_ofi_threshold
            .load(Ordering::Relaxed);
        let fb_obi = self.arena.config.obi_threshold_at_tau(60_000.0);
        let fb_score = self.arena.config.tech_threshold.load(Ordering::Relaxed);
        for q in self.cuantiles.iter_mut() {
            q.configurar_fallbacks(fb_ofi, fb_obi, fb_score);
        }

        // OLA Ω122: Sincronización de Yang-Mills y Helmholtz-Hodge desde QuantumConfig
        let ym_rate = self
            .arena
            .config
            .yang_mills_adaptation_rate
            .load(Ordering::Relaxed);
        let ym_params = strategy_core::YangMillsParams {
            adaptation_rate: ym_rate,
            ..Default::default()
        };
        self.yang_mills_engine.update_params(ym_params);

        let hodge_ret_sens = self
            .arena
            .config
            .hodge_return_sensitivity
            .load(Ordering::Relaxed);
        let hodge_params = feature_engine::HelmholtzHodgeParams {
            return_sensitivity: hodge_ret_sens,
            ..Default::default()
        };
        self.hodge_flow_engine.update_params(hodge_params);

        // OLA Ω126: Sincronización de Hawkes-Bessel, Perceptrón y Proyección Espectral desde QuantumConfig
        let hk_alpha = self.arena.config.hawkes_alpha.load(Ordering::Relaxed);
        let hk_beta = self.arena.config.hawkes_beta.load(Ordering::Relaxed);
        let hk_params = signal_engine::HawkesBesselParams {
            alpha: hk_alpha,
            beta: hk_beta,
            ..Default::default()
        };
        for hk in self.hawkes_by_coin.iter_mut() {
            hk.update_params(hk_params);
        }

        let perc_ganancia = self
            .arena
            .config
            .perceptron_ganancia
            .load(Ordering::Relaxed);
        self.arena
            .registry
            .set("perceptron_ganancia", perc_ganancia);

        let esp_masa_min = self
            .arena
            .config
            .espectral_masa_minima
            .load(Ordering::Relaxed);
        let esp_masa_plena = self
            .arena
            .config
            .espectral_masa_plena
            .load(Ordering::Relaxed);
        self.arena
            .registry
            .set("espectral_masa_minima", esp_masa_min);
        self.arena
            .registry
            .set("espectral_masa_plena", esp_masa_plena);

        // OLA Ω127 / OLA Ω182 (F1-078): Sincronización de Espectral Multiactivo y Régimen Continuo desde QuantumConfig
        let esp_rec_x = self
            .arena
            .config
            .espectral_recencia_x
            .load(Ordering::Relaxed);
        let esp_olv = self.arena.config.espectral_olvido.load(Ordering::Relaxed);
        let esp_mm = self
            .arena
            .config
            .espectral_muestras_maduras
            .load(Ordering::Relaxed);
        let esp_fam = self
            .arena
            .config
            .espectral_familia_veto
            .load(Ordering::Relaxed);
        let esp_adp = self
            .arena
            .config
            .espectral_lambda_adaptativa
            .load(Ordering::Relaxed);
        let active_universe_size = quantum_arena::symbols::get_active_universe_size();
        let honest_family = if active_universe_size > 1 {
            Some(quantum_arena::espectral_multiactivo::familia_honesta(
                active_universe_size,
            ))
        } else {
            None
        };
        let ma_params = quantum_arena::espectral_multiactivo::EspectralMultiactivoParams {
            recencia_x: esp_rec_x,
            olvido: esp_olv,
            muestras_maduras: esp_mm as u64,
            familia_veto_override: if esp_fam > 0.0 {
                Some(esp_fam as usize)
            } else {
                honest_family
            },
            lambda_adaptativa: esp_adp > 0.0,
        };
        self.espectral_ma.update_params(ma_params);

        self.arena.registry.set("espectral_recencia_x", esp_rec_x);
        self.arena.registry.set("espectral_olvido", esp_olv);
        self.arena
            .registry
            .set("espectral_muestras_maduras", esp_mm);
        self.arena.registry.set("espectral_familia_veto", esp_fam);
        self.arena
            .registry
            .set("espectral_lambda_adaptativa", esp_adp);

        let reg_accel = self
            .arena
            .config
            .regime_w_accel_fast
            .load(Ordering::Relaxed);
        let reg_tide = self
            .arena
            .config
            .regime_w_adverse_tide
            .load(Ordering::Relaxed);
        let reg_col = self
            .arena
            .config
            .regime_w_coherence_collapse
            .load(Ordering::Relaxed);
        let reg_anti = self
            .arena
            .config
            .regime_w_micro_anti
            .load(Ordering::Relaxed);
        let reg_cad = self
            .arena
            .config
            .regime_cadence_regime_ms
            .load(Ordering::Relaxed);
        let reg_floor = self
            .arena
            .config
            .regime_min_margin_floor
            .load(Ordering::Relaxed);

        self.regime_params = quantum_arena::spectral_regime::SpectralRegimeParams {
            w_accel_fast: reg_accel,
            w_adverse_tide: reg_tide,
            w_coherence_collapse: reg_col,
            w_micro_anti: reg_anti,
            cadence_regime_ms: if reg_cad.is_finite() && reg_cad > 0.0 {
                reg_cad
            } else {
                60_000.0
            },
            min_margin_floor: reg_floor,
            ..Default::default()
        };

        self.arena.registry.set("regime_w_accel_fast", reg_accel);
        self.arena.registry.set("regime_w_adverse_tide", reg_tide);
        self.arena
            .registry
            .set("regime_w_coherence_collapse", reg_col);
        self.arena.registry.set("regime_w_micro_anti", reg_anti);
        self.arena.registry.set(
            "regime_cadence_regime_ms",
            if reg_cad.is_finite() && reg_cad > 0.0 {
                reg_cad
            } else {
                60_000.0
            },
        );
        self.arena
            .registry
            .set("regime_min_margin_floor", reg_floor);

        // OLA Ω128: Sincronización de Multifractal y Ráfagas Institucionales desde QuantumConfig
        let mf_mic = self
            .arena
            .config
            .multifractal_w_micro
            .load(Ordering::Relaxed);
        let mf_mes = self
            .arena
            .config
            .multifractal_w_meso
            .load(Ordering::Relaxed);
        let mf_mac = self
            .arena
            .config
            .multifractal_w_macro
            .load(Ordering::Relaxed);
        let mf_scale = self
            .arena
            .config
            .multifractal_tanh_scale
            .load(Ordering::Relaxed);
        let burst_th = self
            .arena
            .config
            .burst_threshold_zscore
            .load(Ordering::Relaxed);

        self.arena.registry.set("multifractal_w_micro", mf_mic);
        self.arena.registry.set("multifractal_w_meso", mf_mes);
        self.arena.registry.set("multifractal_w_macro", mf_mac);
        self.arena.registry.set("multifractal_tanh_scale", mf_scale);
        self.arena.registry.set("burst_threshold_zscore", burst_th);

        // OLA Ω129: Sincronización de VECM Cointegración, Solitón y Resonancia Estocástica
        let vecm_entry = self.arena.config.vecm_z_entry.load(Ordering::Relaxed);
        let vecm_sat = self.arena.config.vecm_z_saturation.load(Ordering::Relaxed);
        let sol_sat = self
            .arena
            .config
            .soliton_sat_momento
            .load(Ordering::Relaxed);
        let stoch_gain = self
            .arena
            .config
            .stochastic_res_peak_gain
            .load(Ordering::Relaxed);

        self.arena.registry.set("vecm_z_entry", vecm_entry);
        self.arena.registry.set("vecm_z_saturation", vecm_sat);
        self.arena.registry.set("soliton_sat_momento", sol_sat);
        self.arena
            .registry
            .set("stochastic_res_peak_gain", stoch_gain);

        // OLA Ω130: Sincronización de Parámetros Dinámicos de Micro-Apalancamiento y Coherencia Espectral
        let m_base = self.arena.config.micro_lev_base.load(Ordering::Relaxed);
        let m_bonus = self.arena.config.micro_lev_bonus.load(Ordering::Relaxed);
        let m_center = self
            .arena
            .config
            .micro_lev_conf_center
            .load(Ordering::Relaxed);
        let m_width = self
            .arena
            .config
            .micro_lev_conf_width
            .load(Ordering::Relaxed);
        let macro_cap = self.arena.config.macro_lev_cap.load(Ordering::Relaxed);
        let b_ratio = self.arena.config.base_micro_ratio.load(Ordering::Relaxed);
        let coh_sc = self.arena.config.spec_coh_scale.load(Ordering::Relaxed);
        let ent_sc = self.arena.config.spec_ent_scale.load(Ordering::Relaxed);

        self.arena.registry.set("micro_lev_base", m_base);
        self.arena.registry.set("micro_lev_bonus", m_bonus);
        self.arena.registry.set("micro_lev_conf_center", m_center);
        self.arena.registry.set("micro_lev_conf_width", m_width);
        self.arena.registry.set("macro_lev_cap", macro_cap);
        self.arena.registry.set("base_micro_ratio", b_ratio);
        self.arena.registry.set("spec_coh_scale", coh_sc);
        self.arena.registry.set("spec_ent_scale", ent_sc);

        // OLA Ω133: Sincronización de Parámetros Dinámicos de Liquidez Oculta y Compuerta Conformal
        let hid_liq_w = self
            .arena
            .config
            .hidden_liquidity_weight
            .load(Ordering::Relaxed);
        let conf_strict = self
            .arena
            .config
            .conformal_gate_strictness
            .load(Ordering::Relaxed);
        self.arena
            .registry
            .set("hidden_liquidity_weight", hid_liq_w);
        self.arena
            .registry
            .set("conformal_gate_strictness", conf_strict);

        // OLA Ω203 (F1-040): Sincronización de Gobernanza del Detector LG-22 e-CUSUM
        self.arena.registry.set(
            "lg22_arl",
            lg22_arl_valido(self.arena.config.lg22_arl.load(Ordering::Relaxed)),
        );
    }

    #[inline]
    pub fn sync_council_params_from_arena(&mut self) {
        // F1-009: Sincronización bidireccional y continua de atómicos de QuantumConfig desde el registro omnisciente
        self.arena.config.sync_from_registry(&self.arena.registry);
        Self::sync_council_params(&mut self.consejo_deliberacion.params, &self.arena.config);
        Self::sync_online_learning_params(&mut self.online_learner, &self.arena.config);
        Self::sync_auditor_interno_params(&mut self.auditor_interno, &self.arena.config);
        self.sync_navier_stokes_and_microstructure_params();
    }

    /// Accept a reported execution snapshot, not an incremental fill. No global fallback.
    pub fn observe_liquidation(
        &mut self,
        mut observation: liquidation_feed::LiquidationObservation,
    ) -> Result<liquidation_feed::ObservationUpdate, &'static str> {
        use liquidation_feed::{LiquidationState, ObservationUpdate};
        let Some(coin_id) = quantum_arena::symbol_registry::try_index(&observation.symbol)
            .filter(|&i| i < self.liquidation_states.len() && i < self.feature_engines.len())
        else {
            self.liquidation_diagnostics.unknown_symbol += 1;
            return Err("unknown liquidation symbol");
        };
        let Some(symbol) = quantum_arena::symbol_registry::try_symbol(coin_id)
            .filter(|s| s.eq_ignore_ascii_case(&observation.symbol))
        else {
            self.liquidation_diagnostics.unknown_symbol += 1;
            return Err("liquidation universe changed during lookup");
        };
        observation.symbol = symbol;
        let lambda = self.feature_engines[coin_id].dark_alpha.decay_lambda;
        let slot = &mut self.liquidation_states[coin_id];
        let result = match slot {
            Some(state) if state.latest().symbol == observation.symbol => {
                state.observe(observation, lambda)
            }
            _ => LiquidationState::new(observation, lambda).map(|state| {
                *slot = Some(state);
                ObservationUpdate::Accepted
            }),
        };
        match result {
            Ok(ObservationUpdate::Accepted) => self.liquidation_diagnostics.accepted += 1,
            Ok(ObservationUpdate::Duplicate) => self.liquidation_diagnostics.duplicates += 1,
            Ok(ObservationUpdate::Older) => self.liquidation_diagnostics.older += 1,
            Ok(ObservationUpdate::ConflictingTimestamp) => {
                self.liquidation_diagnostics.conflicting += 1
            }
            Err(_) => self.liquidation_diagnostics.invalid += 1,
        }
        result
    }

    /// None means no matching observation; it does NOT certify feed health.
    pub fn liquidation_severity_at(
        &self,
        coin_id: usize,
        as_of_ms: u64,
    ) -> Result<Option<f64>, &'static str> {
        let slot = self
            .liquidation_states
            .get(coin_id)
            .ok_or("invalid liquidation slot")?;
        match slot {
            Some(state) => {
                let matches_symbol = quantum_arena::symbol_registry::with_symbol(coin_id, |s| {
                    state.latest().symbol == s
                })
                .ok_or("unregistered liquidation slot")?;
                if matches_symbol {
                    state.severity_at(as_of_ms).map(Some)
                } else {
                    Ok(None)
                }
            }
            None => {
                if !quantum_arena::symbol_registry::with_symbol(coin_id, |_| ()).is_some() {
                    return Err("unregistered liquidation slot");
                }
                Ok(None)
            }
        }
    }

    /// Reinicio por reconexión del feed: estado de MERCADO (estimadores y
    /// último libro). CL-51: el riesgo es de la cuenta y no se toca; antes
    /// el pico del drawdown volvía a `base_capital` en cada reconexión.
    /// CL-xxx (F1-063, Ola Ω171): limpia buffers de micro-secuencia inmediata
    /// (order flow, OBI aceleración, micro-precio y kline en formación) pero PRESERVA
    /// el calentamiento de 1000 velas K-lines REST y la volatilidad calibrada
    /// de feature_engines (v_t, sigma60, hurst, EMAs de kline).
    pub fn reset_engines(&mut self) {
        for i in 0..quantum_arena::state::MAX_COINS {
            self.feature_engines[i].reset_on_reconnect();
        }
        self.ultimo_libro.fill(None);
        self.puerta_libro = None;
        self.reiniciar_paredes();
        // CL-87 (spot_z-1): la serie de la base se corta en la reconexión.
        for z in self.base_z.iter_mut() {
            *z = base_z::BaseZ::new();
        }
        // CL-109 (W-1 de la revisión del PR #60): StatArb sólo corta el
        // emparejamiento. Su prueba de reversión conserva lo acumulado (el
        // hueco ya decae las sumas); antes volvía a madurar desde cero en
        // cada reconexión y los nodos lentos no maduraban nunca.
        for e in self.statarb_ou_engines.iter_mut() {
            e.cortar_emparejamiento();
        }
        // F1-034 (Ola Ω199): Erradicación de retornos ficticios tras reconexión en calibración Hedge.
        // Se resetea el histórico de cierre kline y se limpian las opiniones de apertura
        // para que la primera vela post-reconexión no califique contra precios o barras de horas atrás.
        self.kline_close_memory.fill(0.0);
        for ens in self.ensembles.iter_mut() {
            ens.nuevo_bar();
        }
        self.ensemble.nuevo_bar();
    }

    pub fn reiniciar_paredes(&mut self) {
        self.paredes.fill_with(Default::default);
    }

    /// La historia de un slot no sobrevive a un cambio de universo.
    pub fn paredes_de(
        &mut self,
        id: usize,
        simbolo: &str,
    ) -> Option<&mut execution_engine::paredes::Observador> {
        let (generacion, observador) = self.paredes.get_mut(id)?;
        let actual = quantum_arena::symbol_registry::generacion();
        if !quantum_arena::symbol_registry::slot_es_simbolo(id, simbolo) {
            *observador = Default::default();
            return None;
        }
        if actual != *generacion {
            *observador = Default::default();
            *generacion = actual;
        }
        Some(observador)
    }

    /// Reinicio en frío total de todos los motores de mercado (StatefulEngine::new()).
    pub fn reset_engines_cold(&mut self) {
        for i in 0..quantum_arena::state::MAX_COINS {
            self.feature_engines[i] = StatefulEngine::new();
        }
        self.ultimo_libro.fill(None);
        self.puerta_libro = None;
        self.reiniciar_paredes();
        for z in self.base_z.iter_mut() {
            *z = base_z::BaseZ::new();
        }
        for e in self.statarb_ou_engines.iter_mut() {
            e.cortar_emparejamiento();
        }
        self.kline_close_memory.fill(0.0);
        for ens in self.ensembles.iter_mut() {
            ens.nuevo_bar();
        }
        self.ensemble.nuevo_bar();
    }

    pub fn set_model_rx(
        &mut self,
        rx: std::sync::mpsc::Receiver<dark_alpha_engine::DarkAlphaEngine>,
    ) {
        self.model_rx = Some(rx);
    }

    /// Legacy adapter: cancel only a captured proposal; never guess ownership by asset.
    /// Asynchronous consumers must retain entry_reservation() before the next tick.
    pub fn rollback_position(&self, coin_id: usize) {
        if let Some(reservation) = self.entry_reservation(coin_id) {
            if let Err(reason) = reservation.cancel(&self.arena) {
                telemetry_server::telemetry_log!("[RESERVATION] rollback refused: {:?}", reason);
            }
        }
    }

    pub fn entry_reservation(&self, coin_id: usize) -> Option<entry_reservation::EntryReservation> {
        self.entry_reservations.get(coin_id).cloned().flatten()
    }

    /// Construye el tensor unificado de 54 dimensiones para la Red Neuronal Dark Alpha (Swing)
    #[inline(always)]
    pub fn build_54d_tensor(
        &self,
        coin_id: usize,
        bid_qty: f64,
        ask_qty: f64,
        current_price: f64,
        omni_features: &[f64; 54],
    ) -> [f64; 54] {
        let stateful_feats = self.feature_engines[coin_id].get_universal_features();
        self.build_54d_tensor_con_universales(
            coin_id,
            &stateful_feats,
            bid_qty,
            ask_qty,
            current_price,
            omni_features,
        )
    }

    #[inline(always)]
    fn build_54d_tensor_con_universales(
        &self,
        coin_id: usize,
        stateful_feats: &[f32; 34],
        bid_qty: f64,
        ask_qty: f64,
        current_price: f64,
        omni_features: &[f64; 54],
    ) -> [f64; 54] {
        // C-02 (DEC-14) — MAPA DE FEATURES VIVAS vs MUERTAS del bloque
        // omni[34..54] y CONTRATO DE SERVIDO: toda feature SIN PRODUCTOR
        // en vivo se sirve como 0.0 (centinela "sin dato"), NUNCA como un
        // literal plausible (1.05, 1.00…). El NN fue entrenado con cierto
        // rango de valores: un literal que parece dato real contamina la
        // inferencia de forma silenciosa; el cero al menos señala ausencia.
        // Productores vivos confirmados: omni[11] funding (premiumIndex
        // poller) · omni[14] fear&greed (alternative.me) · omni[21-24]
        // VIX/SP500/DXY/NASDAQ (Yahoo B3.23) · omni[26] gold (PAXG
        // Binance). OJO: los defaults del constructor del multiplexer
        // (fed=5.5…; antes también us10y=4.2 y oil=80) son NO-cero, así que
        // el guard `> 0.0` los dejaba pasar por la rama "con datos" — por
        // eso las muertas se zeran aquí incondicionalmente. Para re-activar
        // un canal: cablear su productor y restaurar la lectura del slot.
        // omni[25] (us10Y) y omni[27] (WTI) ya tienen productor y arrancan
        // en 0.0: lectura restaurada en los slots 45 y 47; el 49 lee el
        // funding de OKX (omni[13]).
        let mut combined = [0.0; 54];
        for j in 0..34 {
            combined[j] = stateful_feats[j] as f64;
        }
        let cur_obi = if bid_qty + ask_qty > 0.0 {
            (bid_qty - ask_qty) / (bid_qty + ask_qty)
        } else {
            0.0
        };
        // CL-68: los rasgos del modelo leen el ATR legado congelado, no el de
        // las decisiones, hasta reentrenar (regla S-8).
        let cur_atr = self.feature_engines[coin_id].rasgo_atr_pct_ml();
        let cur_vol = bid_qty + ask_qty;
        let delta = self.feature_engines[coin_id].vt_rasgo_ml;

        combined[34] = (delta / current_price.max(1.0)).clamp(-0.1, 0.1);
        combined[35] = cur_atr;
        combined[36] = (cur_vol / 1000.0).tanh();
        combined[37] = cur_obi;
        combined[38] = (combined[34] * 10.0).tanh();
        combined[39] = (combined[35] * 100.0).min(5.0);
        // [40] DVOL de Deribit para BTC, desde omni[40].
        combined[40] = if omni_features[40].is_finite() {
            (omni_features[40] / 50.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        // F1-038 (Ola Ω201): Erradicadas constantes plausibles de fallback (1.04, 1.02, 1.00, 0.75, 1.0);
        // se sirve 0.0 estricto (ausencia de dato) cumpliendo C-02 en lugar de inventar neutralidad macro.
        combined[41] = if omni_features.len() > 21 && omni_features[21] > 0.0 {
            (omni_features[21] / 100.0).clamp(0.5, 2.0)
        } else {
            0.0
        };
        combined[42] = if omni_features.len() > 22 && omni_features[22] > 0.0 {
            (omni_features[22] / 5000.0).clamp(0.5, 2.0)
        } else {
            0.0
        };
        combined[43] = if omni_features.len() > 23 && omni_features[23] > 0.0 {
            (omni_features[23] / 18000.0).clamp(0.5, 2.0)
        } else {
            0.0
        };
        combined[44] = if omni_features.len() > 24 && omni_features[24] > 0.0 {
            (omni_features[24] / 20.0).clamp(0.1, 5.0)
        } else {
            0.0
        };
        // [45] us10Y: VIVA vía Yahoo ^TNX (omni[25], series lentas del poller
        // macro). Lectura original del slot; 0.0 si falta o no es finito.
        combined[45] =
            if omni_features.len() > 25 && omni_features[25].is_finite() && omni_features[25] > 0.0
            {
                (omni_features[25] / 4.0).clamp(0.1, 5.0)
            } else {
                0.0
            };
        // [46] gold: VIVA vía PAXG Binance (omni[26]). El fallback pasa a
        // 0.0: si PAXG aún no entregó, "sin dato" — no el 1.0 de antes.
        combined[46] = if omni_features.len() > 26 && omni_features[26] > 0.0 {
            (omni_features[26] / 2500.0).clamp(0.5, 2.0)
        } else {
            0.0
        };
        // [47] oil WTI: VIVA vía Yahoo CL=F (omni[27], series lentas del
        // poller macro). Lectura original del slot; 0.0 si falta o no es finito.
        combined[47] =
            if omni_features.len() > 27 && omni_features[27].is_finite() && omni_features[27] > 0.0
            {
                (omni_features[27] / 80.0).clamp(0.2, 3.0)
            } else {
                0.0
            };
        combined[48] = if omni_features.len() > 11 {
            (omni_features[11] * 1000.0).clamp(-5.0, 5.0)
        } else {
            0.0
        };
        // [49] funding de OKX: VIVA vía el poller del CSV externo (omni[13],
        // tasa por fracción, fila de 8 h). Escala x10.000 como el 48 usa
        // x1.000 sobre omni[11]; mismo recorte y 0.0 si no es finito (C-02).
        combined[49] = if omni_features.len() > 13 && omni_features[13].is_finite() {
            (omni_features[13] * 10_000.0).clamp(-5.0, 5.0)
        } else {
            0.0
        };
        combined[50] = if omni_features.len() > 14 && omni_features[14] > 0.0 {
            (omni_features[14] / 50.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        // [51]/[52]/[53] MUERTAS (CVD spot/futuros y basis premium: sin
        // productor). Los slots por defecto valen 0.0 en el multiplexer y
        // tanh(0)=0 / clamp(0)=0, así que HOY ya sirven exactamente 0.0 —
        // se conserva la lectura para que un productor futuro cablee solo,
        // pero cualquier default no-cero del multiplexer contaminaría el
        // tensor de nuevo (ver nota C-02 arriba).
        combined[51] = if omni_features.len() > 30 {
            (omni_features[30] / 100.0).tanh()
        } else {
            0.0
        };
        combined[52] = if omni_features.len() > 31 {
            (omni_features[31] / 100.0).tanh()
        } else {
            0.0
        };
        combined[53] = if omni_features.len() > 33 {
            (omni_features[33] * 100.0).clamp(-5.0, 5.0)
        } else {
            0.0
        };

        combined
    }

    #[inline(always)]
    fn construir_buffer_forest_48d(
        swing_feats: &[f32; 34],
        spectral_feats: &[f32; 10],
        omni_features: &[f64; 54],
    ) -> [f32; crate::ml_inference::NanoForest::ML_VECTOR_DIM] {
        const DIM: usize = crate::ml_inference::NanoForest::ML_VECTOR_DIM;
        let mut buf = [0f32; DIM];
        buf[..34].copy_from_slice(swing_feats);
        buf[34..44].copy_from_slice(spectral_feats);
        buf[44..].copy_from_slice(&crate::ml_inference::macro_ml_features(omni_features));
        for v in buf.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        buf
    }

    #[inline(always)]
    fn proyectar_espectro_temporal(
        spec: &quantum_arena::temporal_spectrum::TemporalSpectrum,
    ) -> Option<(f64, f64, f64)> {
        let w = spec.pesos_espectrales_ref();
        let mut sum_raw = 0.0;
        let mut sum_w = 0.0;
        let mut sum_w2 = 0.0;
        let mut proj = 0.0;
        for (&wi, escala) in w.iter().zip(spec.scales.iter()) {
            sum_raw += escala.fusion_weight();
            sum_w += wi;
            sum_w2 += wi * wi;
            proj += wi * escala.signal;
        }
        if sum_w.is_finite() && sum_w > 0.0 && sum_w2.is_finite() && sum_w2 > 0.0 {
            let senal = (proj / sum_w).clamp(-1.0, 1.0);
            let pr = (sum_w * sum_w) / (32.0 * sum_w2);
            let concentracion = (1.0 - pr).clamp(0.0, 1.0);
            let masa = if sum_raw.is_finite() && sum_raw > 0.0 {
                (sum_w / sum_raw).clamp(0.0, 1.0)
            } else {
                0.0
            };
            Some((senal, concentracion, masa))
        } else {
            None
        }
    }

    /// Actualiza los modelos y genomas cargados en caliente si hubieron reentrenamientos asíncronos o evolución genética.
    /// X-019 (REHAB-6): cache de mtime — antes CADA llamada (cada 1000 ticks)
    /// hacía fs::read + parse JSON del sobre en el hilo TIME_CRITICAL; ahora
    /// un stat() barato y parse solo si el archivo cambió.
    pub fn refresh_models(&mut self) {
        if !self
            .recarga_genoma
            .sigue_al_almacen(std::env::var_os("GOD_NO_HOT_RELOAD").is_some())
        {
            return;
        }
        let mtime_now = std::fs::metadata(quantum_arena::genome_store::active_json_path())
            .and_then(|m| m.modified())
            .ok();
        let changed = match (mtime_now, self.genomes_mtime) {
            (Some(a), Some(b)) => a != b,
            (Some(_), None) => true,
            _ => false,
        };
        if changed {
            self.genomes_mtime = mtime_now;
            if let Some(env) = quantum_arena::genome_store::GenomeEnvelope::load_active() {
                let last = self.applied_generation.load(Ordering::SeqCst);
                if env.generation > last {
                    // CERT-M5-H02: WRITER PROTOCOL — incrementar la generación
                    // ANTES de aplicar (seqlock write-begin). Un reader que
                    // capture la generación ANTES y la re-verifique DESPUÉS
                    // de computar su decisión detectará el swap si la gen
                    // cambió, evitando mezclar leverage viejo con SL nueva.
                    self.applied_generation
                        .store(env.generation + 1, Ordering::SeqCst);
                    env.genome.apply_to_arena(&self.arena);
                    self.sync_navier_stokes_and_microstructure_params();
                    self.sync_council_params_from_arena();
                    self.applied_generation
                        .store(env.generation, Ordering::SeqCst);
                }
                // Generación <= ya aplicada: los hot-swaps en vivo permanecen
                // hasta que el almacén sancione una generación superior.
            }
        }
    }

    /// Procesa un evento unificado continuo (trade, kline, depth) y devuelve las órdenes generadas.
    /// Retorna: (NuevoOrden, CerradoOrden) en arquitectura universal continua.
    #[inline(always)]
    /// PUERTAS DEL CONTINUO (D-743) — lo que invalida una entrada es del
    /// MERCADO, no de la banda que la produjo.
    ///
    /// El motor lee el espectro por dos ventanas —la rápida (microestructura,
    /// flujo del libro) y la lenta (tendencia, EMAs, stretch)— y arbitra entre
    /// ellas. Pero los filtros duros vivían sólo en el camino de la rápida: la
    /// lectura lenta podía abrir con el spread por encima del recorrido, sin
    /// volatilidad que recorrer, dentro del enfriamiento de reentrada, contra
    /// el consenso del tick, contra el modelo y contra el muro del libro. Con
    /// τ dominante por encima de la media geométrica de la banda operativa, la
    /// arbitración le entrega la decisión a esa lectura: el veto que el
    /// operador cree tener armado no existe en la mitad de los regímenes.
    ///
    /// Aquí están las cuatro puertas, aplicadas por igual a cualquier lectura:
    ///   1. viabilidad del mercado (ATR mínimo, spread, enfriamiento);
    ///   2. invariante bayesiano D-472 (nada contradice al consenso del tick);
    ///   3. ponderación continua del modelo F-009 / D-411 (veta si lo
    ///      contradice con fuerza y no hay acción de precio extrema; si no,
    ///      modula confianza). La dirección del modelo se mide RELATIVA a su
    ///      propia base (`ml_model_base`, ~0,30 con el etiquetado honesto), no
    ///      a 0,5: contra 0,5 un modelo con base 0,30 «contradecía» todo largo
    ///      por construcción;
    ///   4. vetos de flujo agregado (CVD) y de muro del libro (L2).
    /// QO-586 — SONDA DE BANDA OPERABLE. Repite el cálculo del suelo de
    /// viabilidad que hará el gate (`evaluate_quantum_order`) con la MISMA
    /// función pura (`compute_tp_sl_with_target_rr`) y las MISMAS entradas
    /// (ATR/precio/hurst del coin vivo, fricción del roundtrip con las
    /// comisiones publicadas, σ pronosticada al τ pedido): una lectura
    /// cuya τ no paga esa fricción será rechazada por REJ_TP_SL_FLOOR tras
    /// recorrer todo el pipeline de fusión y sizing.
    /// CL-74 (F3.2-01) — LA τ DE LA ORDEN, ANTES DE JUZGARLA.
    ///
    /// QO-586 (`banda_paga_friccion`) y el co-despacho juzgan la τ que lleva
    /// la intención. Hasta CL-74, la modulación de Hurst (D-609) y la media
    /// geométrica con el centroide resonante (#565) la reescribían DESPUÉS de
    /// las puertas, y la orden vivía a una τ que nadie había juzgado: σ(τ)
    /// crece con τ, así que la banda rápida quedaba sobre-vetada y la lenta
    /// sub-vetada (lo que pasaba moría en REJ_TP_SL_FLOOR). Misma fórmula,
    /// aplicada una sola vez y antes de juzgar. Sin espectro de la moneda
    /// sólo se aplica Hurst, como antes.
    pub fn tau_de_la_orden(&self, coin_id: usize, tau_banda_ms: u64, hurst: f64) -> u64 {
        let samples = self
            .feature_engines
            .get(coin_id)
            .map(|fe| fe.hurst.samples())
            .unwrap_or(1024);
        let modulada = hurst_duration_modulation_samples(tau_banda_ms, hurst, samples);
        match self.temporal_spectrum.get(coin_id) {
            Some(spec) => tau_hacia_el_centroide(modulada, spec.continuous_resonant_tau_ms()),
            None => modulada,
        }
    }

    /// CL-85 (F3.2-05) — LA ESCALA QUE HABLÓ. Si el consenso espectral dirige
    /// la decisión tensorial de la moneda, devuelve su τ_k, min(τ_k, 12 h) en
    /// ms. Es la misma condición con la que el orquestador consume el
    /// veredicto espectral (#652/H2: dominante no nulo y τ operable, ≥ 30 s)
    /// y con la que escribe `expected_lifetime_ms` (#624); la paridad la fija
    /// `cl85_la_escala_que_hablo_es_la_del_orquestador`. Sin veredicto
    /// espectral (arranque frío, espectro plano o τ < 30 s), `None`: el
    /// consenso escalar no tiene una escala propia. Con `TG_CONSENSO=voces`
    /// tampoco: deciden las voces y ninguna escala las sustituye.
    pub fn escala_que_hablo(&self, coin_id: usize) -> Option<u64> {
        if self.tensor_orchestrator.solo_voces() {
            return None;
        }
        let reg = &self.arena.registry;
        let v_dom = reg.get_for_coin_or(coin_id, "consenso_espectral_dominante", 0.0);
        let tau = reg.get_for_coin_or(coin_id, "consenso_espectral_tau", 0.0);
        (v_dom.is_finite()
            && v_dom.abs() > 1e-9
            && tau.is_finite()
            && tau >= quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS)
            .then(|| {
                tau.min(quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS)
                    .round() as u64
            })
    }

    fn banda_paga_friccion(&self, coin_id: usize, tau_ms: f64) -> bool {
        self.sonda_de_banda(coin_id, tau_ms)
            .is_some_and(|(probe, _)| !probe.below_tradeable_floor)
    }

    /// CL-75 (F3.3-01): equilibrio p* de la orden que saldría a esa τ, con la
    /// misma sonda que QO-586 (la geometría y la fricción del gate). Sin
    /// sonda válida devuelve ½; esa orden la veta QO-586 de todos modos.
    pub fn p_equilibrio_de_banda(&self, coin_id: usize, tau_ms: f64) -> f64 {
        p_de_sonda(self.sonda_de_banda(coin_id, tau_ms))
    }

    /// CL-91: τ de la orden y su sonda, de una vez.
    fn orden_de_banda(&self, coin_id: usize, tau_banda_ms: u64, hurst: f64) -> OrdenDeBanda {
        let tau_orden_ms = self.tau_de_la_orden(coin_id, tau_banda_ms, hurst);
        OrdenDeBanda {
            tau_banda_ms,
            tau_orden_ms,
            sonda: self.sonda_de_banda(coin_id, tau_orden_ms as f64),
        }
    }

    /// CL-91: la orden de una banda cuya τ ya es la final (la rama 11 con la
    /// escala que habló, CL-85).
    fn orden_a_tau_fija(&self, coin_id: usize, tau_ms: u64) -> OrdenDeBanda {
        OrdenDeBanda {
            tau_banda_ms: tau_ms,
            tau_orden_ms: tau_ms,
            sonda: self.sonda_de_banda(coin_id, tau_ms as f64),
        }
    }

    /// CL-91: p* de la orden de la banda (lo mismo que
    /// `p_equilibrio_de_la_orden`); guarda su τ y su sonda en `orden` para
    /// las puertas del mismo evento.
    fn p_de_la_orden(
        &self,
        orden: &mut Option<OrdenDeBanda>,
        coin_id: usize,
        tau_banda_ms: u64,
        hurst: f64,
    ) -> f64 {
        let o = self.orden_de_banda(coin_id, tau_banda_ms, hurst);
        *orden = Some(o);
        p_de_sonda(o.sonda)
    }

    /// CL-91: la τ con la que vivirá la orden de la banda; reutiliza la ya
    /// calculada para la convicción si la τ de la banda coincide.
    fn tau_de_la_orden_con(
        &self,
        orden: Option<OrdenDeBanda>,
        coin_id: usize,
        tau_banda_ms: u64,
        hurst: f64,
    ) -> u64 {
        match orden {
            Some(o) if o.tau_banda_ms == tau_banda_ms => o.tau_orden_ms,
            _ => self.tau_de_la_orden(coin_id, tau_banda_ms, hurst),
        }
    }

    /// CL-75: p* de la orden que saldría de una intención a `tau_banda_ms`,
    /// a la τ con la que vivirá (`tau_de_la_orden`, CL-74).
    pub fn p_equilibrio_de_la_orden(&self, coin_id: usize, tau_banda_ms: u64, hurst: f64) -> f64 {
        self.p_equilibrio_de_banda(
            coin_id,
            self.tau_de_la_orden(coin_id, tau_banda_ms, hurst) as f64,
        )
    }

    /// SOL (2026-10-19, censo C-F7b §3-2): fricción de ida y vuelta MODELADA
    /// por el gate (taker + suelo de slippage + ATR + latencia), en
    /// fracción. Fuente única: la usa `sonda_de_banda` y la sombra
    /// `sombra_friccion_real_menos_modelada_bp` — el gate y su auditor
    /// leen la MISMA receta, nunca dos.
    #[inline]
    fn friccion_rt_modelada(&self, coin_id: usize, atr_pct: f64) -> Option<f64> {
        if !atr_pct.is_finite() || atr_pct < 0.0 {
            return None;
        }
        let (_, taker_fee) = self.arena.config.fee_rates_for(coin_id)?;
        let slip_floor = self
            .arena
            .config
            .base_slippage_floor
            .load(Ordering::Relaxed)
            .max(0.00001);
        let lat_ms = self
            .arena
            .config
            .latency_penalty_ms
            .load(Ordering::Relaxed)
            .max(0.0);
        let roundtrip_fee =
            risk_engine::tp_sl::roundtrip_friction(taker_fee, slip_floor, atr_pct, lat_ms);
        if !roundtrip_fee.is_finite() || roundtrip_fee < 0.0 {
            return None;
        }
        Some(roundtrip_fee)
    }

    /// SOL (2026-10-19): misma fricción modelo en basis points, tomando
    /// precio y ATR vivos de la moneda. `None` si no hay precio/ATR sanos.
    pub fn friccion_modelada_rt_bp(&self, coin_id: usize) -> Option<f64> {
        if coin_id >= self.arena.coins.len() {
            return None;
        }
        let coin = &self.arena.coins[coin_id];
        let price = coin.current_price.load(Ordering::Relaxed);
        let atr = coin.current_atr.load(Ordering::Relaxed);
        if !price.is_finite() || price <= 0.0 || !atr.is_finite() || atr <= 0.0 {
            return None;
        }
        self.friccion_rt_modelada(coin_id, atr / price)
            .map(|f| f * 1e4)
    }

    /// SOL (2026-10-20, censo C-F7b §3-3): CONTRATO DE CONSUMO de la sombra
    /// de fricción — cuántos bp de corrección se promueven al gate. Devuelve
    /// 0.0 (sin promo) salvo que la corrección medida sostenga las cuatro
    /// condiciones, todas calculadas sobre información ya disponible:
    /// 1. EVIDENCIA: la sombra está publicada (n ≥ MIN_FILLS_SOMBRA, implícito
    ///    en su publicación) y todos sus valores son finitos.
    /// 2. SIGNIFICANCIA: |media| > ee — la corrección supera su propio ruido.
    /// 3. CONSISTENCIA OOS: ambas mitades temporales tienen el mismo signo que
    ///    la media (no es un artefacto de una mitad).
    /// 4. FAIL-SAFE: |media| ≤ modelo — un error mayor al 100 % del modelo
    ///    significa que el modelo no es corregible, no que la corrección sea
    ///    gigante; promoverla amplificaría el error en vez de corregirlo.
    pub fn correccion_friccion_promovida_bp(&self, coin_id: usize, modelo_bp: f64) -> f64 {
        if !(modelo_bp.is_finite() && modelo_bp > 0.0) {
            return 0.0;
        }
        let nan = f64::NAN;
        let media = self.arena.registry.get_for_coin_strict_or(
            coin_id,
            "sombra_friccion_real_menos_modelada_bp",
            nan,
        );
        let ee = self
            .arena
            .registry
            .get_for_coin_strict_or(coin_id, "sombra_friccion_ee_bp", nan);
        let mitad_a =
            self.arena
                .registry
                .get_for_coin_strict_or(coin_id, "sombra_friccion_mitad_a_bp", nan);
        let mitad_b =
            self.arena
                .registry
                .get_for_coin_strict_or(coin_id, "sombra_friccion_mitad_b_bp", nan);
        let n = self
            .arena
            .registry
            .get_for_coin_strict_or(coin_id, "sombra_friccion_n", nan);
        if !(media.is_finite()
            && ee.is_finite()
            && mitad_a.is_finite()
            && mitad_b.is_finite()
            && n.is_finite()
            && n > 0.0)
        {
            return 0.0;
        }
        // 2. significancia.
        if media.abs() <= ee {
            return 0.0;
        }
        // 3. consistencia OOS (cero estricto: una mitad neutra no sostiene).
        if !(mitad_a * media > 0.0 && mitad_b * media > 0.0) {
            return 0.0;
        }
        // 4. fail-safe de cordura.
        if media.abs() > modelo_bp {
            return 0.0;
        }
        media
    }

    /// SOL (2026-10-20, §3-3): fricción EFECTIVA de ida y vuelta (fracción) =
    /// modelo del gate + corrección promovida de la sombra, nunca negativa.
    /// Sin promo devuelve exactamente el modelo: el gate no cambia de
    /// comportamiento mientras la evidencia no sostenga la corrección.
    pub fn friccion_efectiva_rt(&self, coin_id: usize, atr_pct: f64) -> Option<f64> {
        let modelo = self.friccion_rt_modelada(coin_id, atr_pct)?;
        let correccion_bp = self.correccion_friccion_promovida_bp(coin_id, modelo * 1e4);
        Some(((modelo * 1e4 + correccion_bp) / 1e4).max(0.0))
    }

    /// QO-586 / CL-75: geometría TP/SL y fricción de ida y vuelta con las que
    /// el gate juzgará una orden a esa τ. `None` si no hay precio o ATR.
    fn sonda_de_banda(
        &self,
        coin_id: usize,
        tau_ms: f64,
    ) -> Option<(risk_engine::tp_sl::TpSl, f64)> {
        if coin_id >= self.arena.coins.len() || !tau_ms.is_finite() || tau_ms <= 0.0 {
            return None;
        }
        let coin = &self.arena.coins[coin_id];
        let price = coin.current_price.load(Ordering::Relaxed);
        let atr = coin.current_atr.load(Ordering::Relaxed);
        if !price.is_finite() || price <= 0.0 || !atr.is_finite() || atr <= 0.0 {
            return None;
        }
        let atr_pct = atr / price;
        // SOL (2026-10-20, §3-3): el gate consume la fricción EFECTIVA
        // (modelo + corrección promovida de la sombra). Sin promo es
        // exactamente el modelo de siempre: `friccion_efectiva_rt` sólo
        // añade corrección cuando el contrato de consumo la sostiene.
        let roundtrip_fee = self.friccion_efectiva_rt(coin_id, atr_pct)?;
        // CL-62: el mismo multiplicador que el gate de riesgo (por símbolo).
        let sl_mult = self.arena.sl_atr_multiplier_for(coin_id);
        let probe = risk_engine::tp_sl::compute_tp_sl_with_target_rr(
            risk_engine::tp_sl::TpSlInputs {
                tau_ms,
                atr_ratio: atr_pct,
                hurst: coin.hurst_exponent.load(Ordering::Relaxed),
                roundtrip_fee,
                sl_atr_multiplier: sl_mult,
                sigma_forecast: coin.sigma_forecast_at(tau_ms),
            },
            self.arena.config.tp_rr_ratio_btc.load(Ordering::Relaxed),
        );
        Some((probe, roundtrip_fee))
    }

    /// Las puertas sin orden precalculada. CL-91: el núcleo usa
    /// [`Self::puertas_del_continuo_con`]; ésta queda para las pruebas.
    /// CL-91b: no lleva el atributo de sólo pruebas porque los contratos de
    /// fuente leen el código de producción hasta el primero de esos
    /// atributos, y éste cortaba el núcleo por la mitad.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn puertas_del_continuo(
        &self,
        coin_id: usize,
        intent: SignalIntent,
        viable: bool,
        composite_score: f64,
        ml_prob: f64,
        ml_model_base: f64,
        price_stretch: f64,
    ) -> SignalIntent {
        self.puertas_del_continuo_con(
            coin_id,
            intent,
            viable,
            composite_score,
            ml_prob,
            ml_model_base,
            price_stretch,
            None,
        )
    }

    /// CL-91: [`Self::puertas_del_continuo`] con la orden ya calculada para
    /// la convicción; si su τ es la de la intención, QO-586 usa su sonda.
    #[allow(clippy::too_many_arguments)]
    fn puertas_del_continuo_con(
        &self,
        coin_id: usize,
        intent: SignalIntent,
        viable: bool,
        composite_score: f64,
        ml_prob: f64,
        ml_model_base: f64,
        _price_stretch: f64,
        orden: Option<OrdenDeBanda>,
    ) -> SignalIntent {
        if intent.signal == SignalType::Flat {
            return intent;
        }
        if !viable {
            return SignalIntent::flat();
        }
        let mut out = intent;

        // 1.5 QO-586 — PUERTA DE BANDA OPERABLE. La lectura de una banda
        // cuya τ no paga la fricción del roundtrip no compite en la
        // arbitración: sería rechazada por el gate (REJ_TP_SL_FLOOR, el
        // rechazo dominante del embudo) tras todo el pipeline, y mientras
        // tanto su τ doomed puede ganar la selección por densidad de
        // energía espectral o interferir destructivamente con una lectura
        // de banda operable, matando una orden que SÍ pagaba la fricción.
        // El ATR vivo ya está en la sonda: en calma la banda se cierra
        // sola; no es un veto fijo. `expected_duration_ms == 0` se remite
        // al gate, que resuelve τ por `horizon_tau_ms_coin`.
        let paga_friccion = || match orden {
            Some(o) if o.tau_orden_ms == out.expected_duration_ms => o
                .sonda
                .is_some_and(|(probe, _)| !probe.below_tradeable_floor),
            _ => self.banda_paga_friccion(coin_id, out.expected_duration_ms as f64),
        };
        if out.expected_duration_ms > 0 && !paga_friccion() {
            self.arena.registry.set_for_coin(
                coin_id,
                "qo_586_tau_inoperable",
                out.expected_duration_ms as f64,
            );
            return SignalIntent::flat();
        }

        // 2. Invariante bayesiano absoluto (D-472).
        if (out.signal == SignalType::Long && composite_score < 0.0)
            || (out.signal == SignalType::Short && composite_score > 0.0)
        {
            return SignalIntent::flat();
        }

        // 3. Ponderación continua por el modelo (F-009 / D-411, desasfixia
        //    direccional / K-06 resuelto en Ola Ω75): la divergencia direccional
        //    se normaliza simétricamente sobre los semi-intervalos [0, base] y
        //    [base, 1] mediante `normalized_directional_divergence`.
        //    Tanto Long como Short tienen rango d \in [-1.0, 1.0].
        //    Sólo una contradicción FUERTE (< -0,80) veta en ambos lados;
        //    la penalización blanda conserva convicción no nula (piso 0,20),
        //    y el impulso tiene el mismo tope simétrico (1,50x antes del min(0.99)).
        let ml_base = if ml_model_base > 0.05 && ml_model_base < 0.95 {
            ml_model_base
        } else {
            0.5
        };
        let ml_div = crate::calibration::normalized_directional_divergence(ml_prob, ml_base);
        let ml_directional = match out.signal {
            SignalType::Long => ml_div,
            SignalType::Short => -ml_div,
            _ => 0.0,
        };
        // F1-035 (Ola Ω201): Erradicado escalón C0 y exención perversa por price_stretch >= 2.5 ATR.
        // Contradicción fuerte del modelo (d < -0.80) veta incondicionalmente sin importar
        // el estiramiento del precio (preservando 'No Chasing Law' D-472/LH-05).
        // Contradicción blanda (d < 0.0) modula la confianza monótonamente en [0.20, 1.0] sin salto artificial.
        if ml_directional < -0.80 {
            return SignalIntent::flat();
        } else if ml_directional < 0.0 {
            out.confidence *= (1.0 + ml_directional * 0.5).clamp(0.20, 1.0);
        } else if ml_directional > 0.0 {
            out.confidence = (out.confidence * (1.0 + ml_directional * 0.5)).min(0.99);
        }

        // 4. Vetos duros de flujo agregado y muro del libro.
        let coin = &self.arena.coins[coin_id];
        let buy_vol = coin.agg_buy_vol.load(Ordering::Relaxed);
        let sell_vol = coin.agg_sell_vol.load(Ordering::Relaxed);
        let total_vol_cvd = buy_vol + sell_vol;
        let cvd_ratio = if total_vol_cvd > 0.0 {
            (buy_vol - sell_vol) / total_vol_cvd
        } else {
            0.0
        };
        let bid_wall = coin.l2_bid_wall.load(Ordering::Relaxed);
        let ask_wall = coin.l2_ask_wall.load(Ordering::Relaxed);
        let cvd_veto = self.arena.config.cvd_veto_threshold.load(Ordering::Relaxed);
        // D-749: el veto del muro se decide en el espacio del gen —una RAZÓN
        // entre muros— y no contrastando esa razón contra un desequilibrio
        // normalizado en [−1, 1], donde nunca podía dispararse.
        let wall_veto = self
            .arena
            .config
            .wall_veto_threshold
            .load(Ordering::Relaxed);
        let es_largo = out.signal == SignalType::Long;
        match out.signal {
            SignalType::Long | SignalType::Short => {
                let cvd_en_contra = if es_largo {
                    cvd_ratio < -cvd_veto
                } else {
                    cvd_ratio > cvd_veto
                };
                if cvd_en_contra
                    || crate::calibration::muro_en_contra(bid_wall, ask_wall, wall_veto, es_largo)
                {
                    return SignalIntent::flat();
                }
            }
            _ => {}
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process_event_multi(
        &mut self,
        coin_id: usize,
        is_trade: bool,
        is_kline_closed: bool,
        is_depth: bool,
        current_price: f64,
        trade_qty: f64,
        bid: f64,
        ask: f64,
        bid_qty: f64,
        ask_qty: f64,
        depth_obi: f64,
        depth_micro_div: f64,
        event_time_ms: u64,
        turno: impl Into<TurnoEntrada>,
        omni_features: &[f64; 54],
        is_buyer_maker: bool,
    ) -> MultiEventEmissions {
        self.process_event_inner(
            coin_id,
            is_trade,
            is_kline_closed,
            is_depth,
            current_price,
            trade_qty,
            bid,
            ask,
            bid_qty,
            ask_qty,
            depth_obi,
            depth_micro_div,
            event_time_ms,
            turno.into(),
            omni_features,
            is_buyer_maker,
            true,
        )
    }

    pub fn process_event(
        &mut self,
        coin_id: usize,
        is_trade: bool,
        is_kline_closed: bool,
        is_depth: bool,
        current_price: f64,
        trade_qty: f64,
        bid: f64,
        ask: f64,
        bid_qty: f64,
        ask_qty: f64,
        depth_obi: f64,
        depth_micro_div: f64,
        event_time_ms: u64,
        latency_panic: bool,
        omni_features: &[f64; 54],
        is_buyer_maker: bool,
    ) -> (Option<(bool, f64, f64, f64, f64)>, Option<(bool, f64, f64)>) {
        let emissions = self.process_event_inner(
            coin_id,
            is_trade,
            is_kline_closed,
            is_depth,
            current_price,
            trade_qty,
            bid,
            ask,
            bid_qty,
            ask_qty,
            depth_obi,
            depth_micro_div,
            event_time_ms,
            latency_panic.into(),
            omni_features,
            is_buyer_maker,
            false,
        );
        (
            emissions
                .entries
                .into_iter()
                .next()
                .map(|entry| entry.order),
            emissions.closed_order,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn process_event_inner(
        &mut self,
        coin_id: usize,
        is_trade: bool,
        is_kline_closed: bool,
        is_depth: bool,
        current_price: f64,
        trade_qty: f64,
        bid: f64,
        ask: f64,
        bid_qty: f64,
        ask_qty: f64,
        depth_obi: f64,
        _depth_micro_div: f64,
        event_time_ms: u64,
        turno: TurnoEntrada,
        omni_features: &[f64; 54],
        is_buyer_maker: bool,
        multi: bool,
    ) -> MultiEventEmissions {
        telemetry_server::profile_node!("GodEngineCore::process_event", {
            // Fast Invariant Check: Zero-cost anomaly rejection for invalid prices or out-of-bounds coin index
            if current_price <= 0.0
                || !current_price.is_finite()
                || coin_id >= self.arena.coins.len()
            {
                return MultiEventEmissions::default();
            }

            // Crossed Orderbook Guard: Reject corrupted L2 depth ticks where bid exceeds ask
            if is_depth && bid > 0.0 && ask > 0.0 && bid > ask {
                return MultiEventEmissions::default();
            }

            // P1: Actualizar reloj causal del registro omnisciente sin syscalls repetidas
            self.arena.registry.update_event_time(event_time_ms as i64);
            self.fijar_piso_resolucion(coin_id);

            // Zero-copy Hot-Reloading Check
            if let Some(rx) = &self.model_rx {
                if let Ok(mut new_model) = rx.try_recv() {
                    new_model.init_buffers();
                    new_model.sanitize_denormals();
                    new_model.freeze(); // T-04: inferencia siempre congelada
                    self.swing_nn = Some(new_model);
                    telemetry_server::telemetry_log!(
                        "🧠 [DARK ALPHA] Hot-Reload Successful! New weights absorbed and sanitized in Zero-Copy."
                    );
                }
            }

            // F8 — ESPECTRO CONTINUO: TODAS las escalas (1ms → ~2.18 años)
            // se actualizan en CADA evento del motor — la observación es
            // continua, no por buckets. O(19) ~ 120 FLOPs. La fusión
            // (paridad de riesgo) y la escala dominante quedan disponibles
            // para señales/telemetría; los caminos scalp/swing siguen
            // operando pero sus parámetros ya provienen de las CURVAS de
            // horizonte del genoma (ver apply_to_arena) — el binario se
            // vuelve una VISTA del continuo, no la fuente.
            if let Some(spec) = self.temporal_spectrum.get_mut(coin_id) {
                spec.update(current_price, event_time_ms);
                // #607 (Ola 29) — ESPECTRAL MULTIACTIVO: cada maduración de
                // bloque de ESTA moneda se empareja contra el último bloque
                // maduro de las otras a la misma escala (recencia 0.5·τ
                // desde la Ola 62, borde por ts, y consumo de bloque por
                // par-escala desde H1-1) — IC cruzado por par×escala.
                // Consumidor de política VIVO desde #651/#665: publica
                // qo_613_rho_tau (media SIGNED con gate Ville de familia)
                // para el veto de grupo — cambios de conducta ⇒ oráculo.
                for escala in 0..32 {
                    if let Some((ts, r)) = spec.ultimo_bloque_maduro(escala) {
                        self.espectral_ma.observar_maduracion(
                            coin_id,
                            quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[escala],
                            escala,
                            ts,
                            r,
                        );
                        // #648/H6 (Ola 48) — el score de habilidad ocurre
                        // AL CIERRE del bloque, en TODO evento (no sólo
                        // depth): el bloque que cierra entre libros se
                        // puntúa a tiempo contra el voto con el que nació.
                        // El re-arme con votos frescos ocurre en depth.
                        if coin_id < self.skill_motores.len() {
                            self.skill_motores[coin_id]
                                .observar_maduracion_sin_rearmar(escala, ts, r);
                        }
                    }
                }
                // #651/MG05: IC SIGNED a la escala dominante vigente en
                // TODO evento, también sin depth y antes de retornos por
                // kill-switch. Escala fría o tau inválida retira el IC
                // anterior; el lector conserva exactamente su rho escalar.
                // C-2 (R7-R2-C-2): IC SIGNED a la escala operativa unificada del tick
                evidence_publication::publicar_coherencia_cached(
                    &self.arena.registry,
                    &self.espectral_ma,
                    coin_id,
                    spec.tau_operativa_unificada(),
                    &mut self.reg_caches,
                );
                // #648/H3 (Ola 48) — EXPIRACIÓN del veredicto espectral:
                // si el stream de depth cayó, el último dominante no-cero
                // no puede pisar el veredicto escalar en cada trade-tick
                // indefinidamente. Sin depth fresco por más de un período
                // de la escala dominante (mín 30 s), el dominante caduca.
                if coin_id < self.consenso_ts.len()
                    && coin_id < self.consenso_tau_ms.len()
                    && self.consenso_ts[coin_id] > 0
                {
                    let ttl = signal_engine::skill_motores::ttl_consenso_ms(
                        self.consenso_tau_ms[coin_id],
                    );
                    let edad = event_time_ms.saturating_sub(self.consenso_ts[coin_id]);
                    if edad > ttl {
                        regc!(self, coin_id, "consenso_espectral_dominante", 0.0);
                        regc!(
                            self,
                            coin_id,
                            "qo_648_ttl_expirado_ts",
                            event_time_ms as f64
                        );
                    }
                }
                if coin_id < self.arena.coins.len() {
                    let field = spec.spectral_field(true);
                    // F1-077: Publicación canónica de coherencia espectral D-742 ("una sola verdad").
                    // Erradica discrepancia entre decisión de entrada (D-742, 1/vol) y riesgo/marea de arena (legacy).
                    let coh_d742 = spec.spectral_coherence(true);
                    self.arena.coins[coin_id].spectral_coherence.store(coh_d742, Ordering::Relaxed);
                    self.arena.coins[coin_id].spectral_entropy.store(field.spectral_entropy, Ordering::Relaxed);
                    self.arena.coins[coin_id].spectral_resonant_tau.store(field.resonant_tau_ms, Ordering::Relaxed);
                    // (Ola XLI·B1/C2/C3) Publicación del CAMPO DE RÉGIMEN
                    // continuo y los observables de teoría nueva: crash-ness
                    // (modula margen de largos), intermitencia de Kolmogorov
                    // (endurece pisos) y Fisher de escala (identificabilidad).
                    // #592 — la deriva de τ* se mide contra el ANCLA de
                    // régimen (cadencia 60 s): por evento, per-hora satura
                    // con saltos de τ* en ms (ruido del feed). La ancla se
                    // renueva cada vela de referencia; entre anclas, el
                    // estimador es continuo y normalizado por tiempo real.
                    let (regimen_prev_ln, regimen_elapsed, actualizar_regimen) = {
                        let ancla = &self.regime_drift_prev[coin_id];
                        let cur_ln = if field.resonant_tau_ms.is_finite()
                            && field.resonant_tau_ms > 0.0
                        {
                            field.resonant_tau_ms.ln()
                        } else {
                            0.0
                        };
                        let (prev, elapsed, actualizar) = referencia_de_regimen(
                            ancla.0.load(Ordering::Relaxed),
                            ancla.1.load(Ordering::Relaxed),
                            event_time_ms,
                        );
                        if actualizar && cur_ln > 0.0 {
                            ancla.0.store(cur_ln.to_bits(), Ordering::Relaxed);
                            ancla.1.store(event_time_ms, Ordering::Relaxed);
                        }
                        (prev, elapsed, actualizar)
                    };
                    let regime_field =
                        quantum_arena::spectral_regime::SpectralRegimeField::from_spectrum_with_field_and_params(
                            spec,
                            &field,
                            coh_d742,
                            regimen_prev_ln,
                            regimen_elapsed,
                            &self.regime_params,
                        );
                    self.arena.coins[coin_id].spectral_crash_flux.store(regime_field.crash_flux, Ordering::Relaxed);
                    let intermittency = spec
                        .structure_functions()
                        .map(|sf| sf.intermittency)
                        .unwrap_or(0.0);
                    self.arena.coins[coin_id].spectral_intermittency.store(intermittency, Ordering::Relaxed);
                    let fisher = spec.fisher_scale_information().unwrap_or(-1.0);
                    self.arena.coins[coin_id].spectral_fisher.store(fisher, Ordering::Relaxed);
                    // (Ola XLII·D / #662 F2-B3) Transporte W1 a 60 s de
                    // RELOJ FÍSICO del exchange (antes 64 updates: 0,64 s
                    // a 100 ev/s): reestructuración del régimen. Publicada
                    // al registry para telemetría; consumo de gates =
                    // próxima ola (frenar aperturas en τ en tránsito).
                    // F1-033: Mover cálculo intensivo de transporte W1 (bucle de 32 escalas)
                    // y observador BOCPD (128 ln + 256 exp) a la cadencia física de régimen
                    // (actualizar cada 60 s de reloj físico o calentamiento inicial) o bandera explícita.
                    if actualizar_regimen
                        || regr_f!(self, "bocpd_actuator_enabled").unwrap_or(0.0) > 0.0
                    {
                        let w1_medido = spec.spectral_transport_w1_fisico(
                            quantum_arena::temporal_spectrum::W1_LAG_FISICO_MS,
                        );
                        regc!(
                            self,
                            coin_id,
                            "spectral_w1_transport",
                            w1_medido.unwrap_or(0.0)
                        );
                        // (Ola XLIII·A) Observador bayesiano del transporte:
                        // p_transition alta = la masa espectral se está moviendo
                        // (cambio de régimen en curso). Publicada para gates.
                        // Ola XLIV: sólo con un W₁ MEDIDO (antes un None entraba
                        // como 0,0 inventado) y una vez por evento (`observe_at`).
                        if let (Some(obs), Some(w1)) = (self.w1_bocpd.get_mut(coin_id), w1_medido) {
                            let p_t = obs.observe_at(event_time_ms, w1).unwrap_or(0.0);
                            regc!(self, coin_id, "spectral_p_transition", p_t);
                        }
                    }
                    // F1-076: Marca de publicación completa del espectro para este evento
                    self.spectral_published_in_current_event = true;
                }
            }

            // F4.7 — CALIBRACIÓN CONTINUA DEL ENSAMBLE: cada kline CERRADO
            // evalúa las predicciones vivas contra la dirección realizada del
            // bar (y=1 subió / 0 bajó) y actualiza los pesos Hedge por Brier.
            // El flag is_kline_closed estaba IGNORADO desde el origen; ahora
            // es el reloj de calibración del sistema (stream continuo, no la
            // escasez de trades cerrados).
            // CERT-M2-H04: ANTES calificaba contra dirección de kline
            // (subió/bajó el 1m bar) — pero el forest MOTOR predice una
            // BARRERA TRIPLE (TP +0.36%/SL −0.18% a horizonte de minutos).
            // Los pesos Hedge castigaban/premiaban al forest por una pregunta
            // que no fue entrenado para responder. Ahora el label usa una
            // aproximación de barrera: retorno del bar comparado contra
            // el umbral de fee+SL (proxy de "superó la barrera" vs "no").
            if is_kline_closed && coin_id < self.kline_close_memory.len() {
                let prev_close = self.kline_close_memory[coin_id];
                if prev_close > 0.0 {
                    // Barrera aproximada: retorno del bar vs umbral de
                    // fricción (SL base del genoma). Si el retorno supera
                    // el umbral en la dirección predicha → win (1.0); si
                    // lo supera en contra → loss (0.0); entre ambos →
                    // neutral descartado (como el trainer descarta neutros).
                    let bar_ret = (current_price - prev_close) / prev_close;
                    let fee_hurdle = self
                        .arena
                        .config
                        .sl_at_tau(30_000.0) // τ rápida: horizonte del 1m bar
                        .max(0.001); // piso 10 bps
                    let y = if bar_ret > fee_hurdle {
                        1.0 // superó la barrera alcista
                    } else if bar_ret < -fee_hurdle {
                        0.0 // superó la barrera bajista
                    } else {
                        // R7-R4-B-1 & R7-R4-D-1: dentro del rango de fricción: neutro, DESCARTAR.
                        // El ensemble no aprende de samples sin resolución de fee.
                        f64::NAN
                    };
                    // Sólo calibrar con samples DECISIVOS (y ∈ {0.0, 1.0})
                    if (y == 0.0 || y == 1.0) && y.is_finite() {
                        if coin_id < self.ensembles.len() {
                            self.ensembles[coin_id].update_with_outcome(y);
                        } else {
                            self.ensemble.update_with_outcome(y);
                        }
                    } else {
                        // F1-060 (Ola Ω170): Bar neutro (|bar_ret| <= fee_hurdle).
                        // Reiniciar bar_open_predictions para que el próximo bar no califique
                        // una opinión obsoleta de k bares atrás con el retorno de un solo bar.
                        if coin_id < self.ensembles.len() {
                            self.ensembles[coin_id].nuevo_bar();
                        } else {
                            self.ensemble.nuevo_bar();
                        }
                    }
                } else {
                    // Primer bar observado: inicializar bar para el siguiente
                    if coin_id < self.ensembles.len() {
                        self.ensembles[coin_id].nuevo_bar();
                    } else {
                        self.ensemble.nuevo_bar();
                    }
                }
                self.kline_close_memory[coin_id] = current_price;
            }

            // CL-43 (FMT-232, ADR-0015): el kill-switch NO corta aquí. Antes
            // este `return (None, None)` saltaba la gestión de ranuras (SL,
            // trailing, BE, zombie, tóxico) de todas las monedas: con el latch
            // armado, una posición abierta se quedaba sin defensa local. El
            // latch se aplica como bloqueo de ENTRADAS dentro de
            // `process_tick_dual` (`entries_blocked`), donde el cierre viaja.

            if self
                .arena
                .tick_counter
                .load(Ordering::Relaxed)
                .is_multiple_of(1000)
            {
                self.refresh_models();
            }

            // CL-33: el último libro medido, no ±1 pb inventado (`libro_efectivo`).
            if bid > 0.0 && ask > 0.0 && bid.is_finite() && ask.is_finite() && ask >= bid {
                self.ultimo_libro[coin_id] = Some((bid, ask));
            }
            let (eff_bid, eff_ask) =
                libro_efectivo(current_price, bid, ask, self.ultimo_libro[coin_id]);
            let eff_bid_qty = if bid_qty > 0.0 {
                bid_qty
            } else {
                trade_qty.max(0.01)
            };
            let eff_ask_qty = if ask_qty > 0.0 {
                ask_qty
            } else {
                trade_qty.max(0.01)
            };

            if is_depth {
                // F-A1 (Fable, 2026-10-17): el funding YA NO entra por aquí.
                // Historia: MOD2/7-004 pasaba omni[11] (BTC) y QO-U1c leía
                // `funding_rate` per-símbolo del registry (un lookup por
                // string en el hot path) para alimentar `fr_elasticity`…
                // que ninguna dimensión ni decisión leía (arista muerta,
                // documentada en train_forest.rs). La arista se extirpó. El
                // funding per-símbolo vive ahora en
                // `CoinArena::funding_rate_next` (atómico, lo publica el
                // poller del host) y lo consume el risk-engine como coste
                // de carry esperado de la orden (E[carry] = d·f·τ/T_F).
                // dex_severity: SIN productor en vivo (feed MEV/DEX no
                // existe) — se documenta el 0.0 en vez de falsificar señal.
                // XXXIII: non-consuming, symbol-scoped as-of view. A level is not an impulse.
                let liq_severity = self.liquidation_severity_at(coin_id, event_time_ms)
                    .ok().flatten().unwrap_or(0.0);
                self.feature_engines[coin_id].dark_alpha.current_severity = liq_severity;
                self.feature_engines[coin_id].dark_alpha.last_timestamp_ms = event_time_ms;
                self.feature_engines[coin_id].update_macro_features(
                    depth_obi,
                    0.0,
                    event_time_ms,
                );
                let mid_price = (eff_bid + eff_ask) / 2.0;
                let raw_atr_pct = self.feature_engines[coin_id].get_atr_pct();
                self.arena.coins[coin_id]
                    .current_price
                    .store(mid_price, Ordering::Relaxed);
                self.arena.coins[coin_id]
                    .current_atr
                    .store(raw_atr_pct * mid_price, Ordering::Relaxed);
                // D-745: la τ dominante MEDIDA se publica al arena para que el
                // risk-engine dimensione en el mismo horizonte en el que el
                // núcleo gestionará la posición.
                if let Some(spec) = self.temporal_spectrum.get(coin_id) {
                    let tau_unificada = spec.tau_operativa_unificada();
                    self.arena.coins[coin_id]
                        .dominant_tau_ms
                        .store(tau_unificada, Ordering::Relaxed);
                    // #594: habilidad medida de la escala elegida (≤ 0 si τ*
                    // vino del respaldo de energía o no hay evidencia —
                    // contable para el consejo).
                    let habilidad = spec.habilidad_en(tau_unificada).unwrap_or(0.0);
                    self.arena.coins[coin_id]
                        .tau_habilidad
                        .store(habilidad, Ordering::Relaxed);
                    // #607 (Ola 29): acople espectral MULTIACTIVO de esta
                    // moneda — media |IC| de banda contra sus pares con
                    // evidencia madura, y el mejor acople par-escala.
                    // Observación contable (sin consumidor de política).
                    let (lo, hi) = (
                        quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS,
                        quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS,
                    );
                    let (acople_banda, mejor_acople) =
                        self.espectral_ma.acople_banda_y_mejor(coin_id, lo, hi);
                    if let Some(a) = acople_banda {
                        regc!(self, coin_id, "multiactivo_acople_banda", a);
                    }
                    if let Some((otro, tau, ic)) = mejor_acople {
                        regc!(self, coin_id, "multiactivo_mejor_ic", ic);
                        regc!(self, coin_id, "multiactivo_mejor_tau", tau);
                        let _ = otro; // el par específico: traza, no política
                    }
                    // #609 (Ola 31): SOMBRA ESPECTRAL del oscilador cuántico —
                    // el pozo anarmónico con confinamiento AGY-P14 evaluado en
                    // el desplazamiento de CADA escala (momentum_z de la malla).
                    // El voto VIVO del motor (registry escalar) queda bit a
                    // bit; el consenso espectral es la ola futura con oráculo.
                    let mut desplazamientos = [0.0f64; 32];
                    for (k, s) in spec.scales.iter().enumerate() {
                        desplazamientos[k] = if s.momentum_z.is_finite() {
                            s.momentum_z.clamp(-10.0, 10.0)
                        } else {
                            0.0
                        };
                    }
                    let k_osc = self.arena.config.quantum_osc_k.load(Ordering::Relaxed);
                    let l_osc = self.arena.config.quantum_osc_lambda.load(Ordering::Relaxed);
                    let a_osc = self.arena.config.quantum_osc_alpha.load(Ordering::Relaxed);
                    let osc_params = signal_engine::QuantumOscillatorParams {
                        k_spring: regr_go!(self, "quantum_k_spring", k_osc),
                        lambda_anharmonic: regr_go!(self, "quantum_lambda_anharmonic", l_osc),
                        alpha_confinement: regr_go!(self, "quantum_alpha", a_osc).clamp(0.01, 10.0),
                    };
                    // F1-043 (Ola Ω203): Muestreo de telemetría de sombras espectrales.
                    // Erradicación de ~45 escrituras DashMap per-coin en cada evento de depth sin consumidor vivo.
                    // Los votos en array de stack `votos_espectrales` se computan siempre para alimentar el consenso;
                    // las 45 claves `sombra_*` se publican en calentamiento (< 64 ticks), bajo muestreo (cada 64 ticks) o forzadas.
                    let current_tick = self.arena.tick_counter.load(Ordering::Relaxed);
                    let muestreo_sombras = current_tick < 64
                        || current_tick.is_multiple_of(64)
                        || regr_go!(self, "telemetria_sombras_forzada", 0.0) > 0.0;

                    let voto_sombra =
                        signal_engine::quantum_oscillator::QuantumOscillatorEngine::voto_espectral_with_params(
                            &desplazamientos,
                            &osc_params,
                        );
                    if muestreo_sombras {
                        if let Some((k_dom, v_dom)) = voto_sombra.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_osc_dominante_tau",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_dom],
                            );
                            regc!(self, coin_id, "sombra_osc_dominante_v", v_dom);
                        }
                        if let Some(media) = voto_sombra.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_osc_consenso", media);
                        }
                    }
                    // #610 (Ola 32): sombras del SOLITÓN (perfil sech firmado)
                    // y del CHOQUE supersónico (salto Rankine-Hugoniot
                    // M(τ)=|x(τ)|/c) — misma malla de desplazamientos.
                    // H2-10 (RONDA 3, GLM 112): la sombra leía el knob
                    // global `soliton_amplitude` (CERO escritores
                    // productivos ⇒ siempre 1.0) mientras el VIVO usa la
                    // cascada scoped soliton_amplitude → OFI → vol_delta
                    // (soliton_wave.rs). ESPEJO EXACTO: misma cascada
                    // per-coin — el sanitizado interno del motor
                    // (amp≤0→1.0, clamp [1e-3,10]) hace el resto idéntico.
                    // [Qoder Ola 72 — SEXTA CONVERGENCIA: G2-13 (mismo
                    // hallazgo, cadena global) CONVERGIDO con H2-10: se
                    // adopta el espejo per-coin de GLM, más fiel al vivo.]
                    // OFI firmado [-1,1]: negativo/0 → el motor lo
                    // sanea a 1.0 — misma semántica que el vivo.
                    // (El default se evaluaba siempre, antes de la llamada:
                    // se conserva ese orden evaluando OFI primero.)
                    let ofi_para_soliton = regr_co!(self, coin_id, "order_flow_imbalance", 0.0);
                    let amp_soliton =
                        regr_co!(self, coin_id, "soliton_amplitude", ofi_para_soliton);
                    let voto_soliton =
                        signal_engine::soliton_wave::SolitonWaveEngine::voto_espectral(
                            &desplazamientos,
                            amp_soliton,
                        );
                    if muestreo_sombras && let Some((k_sol, v_sol)) = voto_soliton.dominante() {
                        regc!(
                            self,
                            coin_id,
                            "sombra_soliton_tau_max",
                            quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_sol],
                        );
                        regc!(self, coin_id, "sombra_soliton_amplitud_max", v_sol.abs());
                    }
                    let sonic_z = self
                        .arena
                        .config
                        .shockwave_sonic_speed_z
                        .load(Ordering::Relaxed);
                    let mach_th = self
                        .arena
                        .config
                        .shockwave_mach_threshold
                        .load(Ordering::Relaxed);
                    let shock_params = signal_engine::SupersonicShockwaveParams {
                        sonic_speed_z: sonic_z,
                        mach_threshold: mach_th,
                        ..signal_engine::SupersonicShockwaveParams::default()
                    };
                    let voto_shock =
                        signal_engine::supersonic_shockwave::SupersonicShockwaveEngine::voto_espectral_with_params(
                            &desplazamientos,
                            &shock_params,
                        );
                    if muestreo_sombras {
                        if let Some(media_shock) = voto_shock.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_shock_salto_banda", media_shock);
                        }
                        if let Some((k_shock, v_shock)) = voto_shock.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_shock_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_shock],
                            );
                            regc!(self, coin_id, "sombra_shock_salto_max", v_shock.abs());
                        }
                    }
                    // #614: SOMBRA de RESONANCIA ESTOCÁSTICA
                    // #660 (F3-A3): lee la clave que el core SÍ escribe
                    // (`microstructure_noise_variance` = atr_pct·0.1 al
                    // tick). Antes leía `stochastic_noise_variance` —
                    // cero escritores en todo el workspace: la sombra del
                    // consenso vivo corría con el default 0.05 eterno,
                    // sorda a la volatilidad real.
                    let var_ruido = regr_go!(self, "microstructure_noise_variance", 0.05).max(1e-8);
                    let voto_res =
                        signal_engine::stochastic_resonance::StochasticResonanceEngine::voto_espectral(
                            &desplazamientos,
                            var_ruido,
                        );
                    if muestreo_sombras {
                        if let Some(media_res) = voto_res.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_res_consenso", media_res);
                        }
                        if let Some((k_res, v_res)) = voto_res.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_res_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_res],
                            );
                            regc!(self, coin_id, "sombra_res_v_max", v_res);
                        }
                    }

                    // #616: SOMBRA ESPECTRAL de COAXIAL BREAKOUT
                    let voto_coax =
                        signal_engine::coaxial_breakout::CoaxialBreakoutEngine::voto_espectral(
                            &desplazamientos,
                        );
                    if muestreo_sombras {
                        if let Some(media_coax) = voto_coax.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_coax_consenso", media_coax);
                        }
                        if let Some((k_coax, v_coax)) = voto_coax.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_coax_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_coax],
                            );
                            regc!(self, coin_id, "sombra_coax_v_max", v_coax);
                        }
                    }

                    // #649 (Ola 49) / F1-016 (Ola Ω198) — RATIO λ/μ̂ REAL, FRESCO y PREDECIBLE:
                    // La intensidad se evalúa como proceso predecible λ(t−)/μ̂, garantizando
                    // paridad matemática exacta con la lectura posterior en process_tick_dual
                    // y erradicando el sesgo de muestreo post-jump en activos de baja liquidez.
                    let ratio_hawkes_fresco = match self.hawkes_by_coin.get(coin_id) {
                        Some(hk) => hk.intensity_ratio(event_time_ms as f64 / 1000.0),
                        None => 1.0,
                    };
                    // #617→#649: SOMBRA ESPECTRAL de HAWKES-BESSEL
                    let voto_hawkes =
                        signal_engine::hawkes_bessel::HawkesBesselEngine::voto_espectral(
                            &desplazamientos,
                            ratio_hawkes_fresco,
                        );
                    if muestreo_sombras {
                        if let Some(media_hk) = voto_hawkes.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_hawkes_consenso", media_hk);
                        }
                        if let Some((k_hk, v_hk)) = voto_hawkes.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_hawkes_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_hk],
                            );
                            regc!(self, coin_id, "sombra_hawkes_v_max", v_hk);
                        }
                    }

                    // #618 / R5-A4: SOMBRA ESPECTRAL de GAME-THEORETIC NASH
                    // Presión adversarial escopada por moneda: el `cvpin` medido,
                    // como el motor escalar (evaluate_for_coin de
                    // game_theoretic_nash.rs). N10 / CL-175 (censo C-F7b): sale el
                    // primer eslabón, `game_theory_adversarial_pressure`, una clave
                    // que nunca tuvo escritor; con ella ausente la cadena ya era cvpin.
                    // K12 / CL-158 (censo C-F7b): sin presión medida la sombra se
                    // ABSTIENE (espectro nulo, como un motor sin dato). Antes caía a
                    // `nash_equilibrium_drift`, clave sin escritor, con un 0,50 sin
                    // cálculo. Ninguna p ∈ [0; 0,9] dice «adversario desconocido»: la
                    // escala 0 vota tanh(x₀) con cualquier p y las demás sólo se
                    // contraen. Sólo faltaba cvpin en el primer evento de un núcleo
                    // nuevo, con el espectro recién sembrado (x ≡ 0 ⇒ voto nulo con
                    // cualquier p): en vivo, replay y T-1 el voto no cambia.
                    let nash_presion_adv = regr_co!(self, coin_id, "cvpin", f64::NAN);
                    let voto_nash = if nash_presion_adv.is_finite() {
                        signal_engine::game_theoretic_nash::GameTheoreticNashEngine::voto_espectral(
                            &desplazamientos,
                            nash_presion_adv,
                        )
                    } else {
                        signal_engine::voto_espectral::VotoEspectral::default()
                    };
                    if muestreo_sombras {
                        if let Some(media_nash) = voto_nash.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_nash_consenso", media_nash);
                        }
                        if let Some((k_nash, v_nash)) = voto_nash.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_nash_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_nash],
                            );
                            regc!(self, coin_id, "sombra_nash_v_max", v_nash);
                        }
                    }

                    // #619→#649: SOMBRA ESPECTRAL de FLOW IMPULSE
                    let voto_flow = signal_engine::flow_impulse::FlowImpulseEngine::voto_espectral(
                        &desplazamientos,
                        ratio_hawkes_fresco,
                    );
                    if muestreo_sombras {
                        if let Some(media_flow) = voto_flow.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_flow_consenso", media_flow);
                        }
                        if let Some((k_flow, v_flow)) = voto_flow.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_flow_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_flow],
                            );
                            regc!(self, coin_id, "sombra_flow_v_max", v_flow);
                        }
                    }

                    // #620: SOMBRA ESPECTRAL de PERCEPTRON GATE
                    let voto_perceptron =
                        signal_engine::perceptron_gate::PerceptronGateEngine::voto_espectral(
                            &desplazamientos,
                        );
                    if muestreo_sombras {
                        if let Some(media_perc) = voto_perceptron.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_perceptron_consenso", media_perc);
                        }
                        if let Some((k_perc, v_perc)) = voto_perceptron.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_perceptron_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_perc],
                            );
                            regc!(self, coin_id, "sombra_perceptron_v_max", v_perc);
                        }
                    }

                    // #621: SOMBRA ESPECTRAL de CONFORMAL REVERSION FILTER
                    // R5-A3: la clave VIVA del genoma es conformal_alpha
                    // (publicada en :4566); conformal_epsilon tiene CERO
                    // escritores — el consenso corría con α fijo 0.10,
                    // sordo a la calibración [0.01, 0.30].
                    let conf_eps = regr_go!(self, "conformal_alpha", 0.10);
                    let voto_conformal =
                        signal_engine::conformal_reversion_filter::ConformalReversionFilterEngine::voto_espectral(
                            &desplazamientos,
                            conf_eps,
                        );
                    if muestreo_sombras {
                        if let Some(media_conf) = voto_conformal.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_conformal_consenso", media_conf);
                        }
                        if let Some((k_conf, v_conf)) = voto_conformal.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_conformal_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_conf],
                            );
                            regc!(self, coin_id, "sombra_conformal_v_max", v_conf);
                        }
                    }

                    // #622→#649 / Ω137→Ω144: SOMBRA ESPECTRAL de FLOW EXCITATION CONFLUENCE con
                    // FÍSICA CUÁNTICA COMPLETA: Helmholtz-Hodge, Gauge Yang-Mills, Kähler-Hodge,
                    // Riemann GUE, BSD, Atiyah-Singer Dirac y Wasserstein-Kantorovich W_2.
                    let h_lam_frac = self.helmholtz_engines.get(coin_id)
                        .map(|h| h.current_decomposition().laminar_fraction)
                        .unwrap_or(1.0);
                    // G8-OMEGA-12 (Línea G / Ola Ω151): Lectura estricta por moneda sin fallback global
                    // para erradicar fuga causal cruzada entre activos en arranques en frío.
                    let p_ice = regr_cso!(self, coin_id, "hidden_liquidity_pressure", 0.0);
                    let ym_current = regr_cso!(self, coin_id, "yang_mills_current", 0.0);
                    let kh_current = regr_cso!(self, coin_id, "kahler_restoring_current", 0.0);
                    let rz_conv = regr_cso!(self, coin_id, "riemann_gue_conviction", 1.0);
                    let bsd_current = regr_cso!(self, coin_id, "bsd_restoring_current", 0.0);
                    let bsd_conv = regr_cso!(self, coin_id, "bsd_conviction_modulation", 1.0);
                    let dirac_current = regr_cso!(self, coin_id, "dirac_chiral_current", 0.0);
                    let dirac_conv = regr_cso!(self, coin_id, "dirac_conviction_modulation", 1.0);
                    let wk_velocity =
                        regr_cso!(self, coin_id, "wasserstein_barycenter_velocity", 0.0);
                    let wk_conv =
                        regr_cso!(self, coin_id, "wasserstein_conviction_modulation", 1.0);

                    // F1-094 (Ola Ω197): Lectura de OBI y Lift Direccional ML para erradicar clonado de Hawkes/Impulse
                    let eff_obi = {
                        let obi_reg = regr_cso!(self, coin_id, "order_book_imbalance", f64::NAN);
                        if obi_reg.is_finite() {
                            obi_reg
                        } else {
                            let (b_q, a_q) = (eff_bid_qty, eff_ask_qty);
                            let denom = b_q + a_q;
                            if denom > 1e-9 {
                                (b_q - a_q) / denom
                            } else {
                                0.0
                            }
                        }
                    };
                    let ml_dir_lift = {
                        let ml_p = self.arena.coins[coin_id].ml_prob.load(Ordering::Relaxed);
                        let ml_b = regr_cso!(self, coin_id, "ml_model_base", 0.50);
                        let ml_l = regr_cso!(self, coin_id, "ml_model_lift", 0.05);
                        if ml_p.is_finite() && ml_b.is_finite() && ml_l.is_finite() && ml_l > 1e-4 {
                            ((ml_p - ml_b) / ml_l).clamp(-2.0, 2.0)
                        } else {
                            0.0
                        }
                    };

                    let voto_confluence =
                        signal_engine::flow_excitation_confluence::FlowExcitationConfluenceEngine::voto_espectral_con_obi_ml_wasserstein_y_fisica(
                            &desplazamientos,
                            ratio_hawkes_fresco,
                            p_ice,
                            h_lam_frac,
                            ym_current,
                            kh_current,
                            rz_conv,
                            bsd_current,
                            bsd_conv,
                            dirac_current,
                            dirac_conv,
                            wk_velocity,
                            wk_conv,
                            eff_obi,
                            ml_dir_lift,
                        );
                    if muestreo_sombras {
                        if let Some(media_conf_fl) = voto_confluence.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_confluence_consenso", media_conf_fl);
                        }
                        if let Some((k_conf_fl, v_conf_fl)) = voto_confluence.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_confluence_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_conf_fl],
                            );
                            regc!(self, coin_id, "sombra_confluence_v_max", v_conf_fl);
                        }
                    }

                    // SOMBRA ESPECTRAL de TREND-RUNNER (persistencia multiescala)
                    let hurst_tr = regr_co!(self, coin_id, "hurst_exponent", 0.50);
                    let hurst_se_tr = regr_co!(self, coin_id, "hurst_std_error", 0.05);
                    // N9 / CL-174 (censo C-F7b), la regla de K12: sin VPIN medido
                    // la sombra se ABSTIENE. El 0,50 de antes era una toxicidad
                    // media que nadie midió; el VPIN sólo contrae la convicción
                    // (penalización en [0,2; 1]), nunca la anula, así que ningún
                    // valor dice «desconocido». La guarda va aquí porque el motor
                    // devuelve un NaN a 0,50 (trend_runner.rs). Sólo faltaba cvpin
                    // en el primer evento de un núcleo nuevo, con H aún en 0,5
                    // (h_weight = 0) y el espectro recién sembrado: el voto ya era
                    // nulo, y en vivo, replay y T-1 no cambia.
                    let vpin_tr = regr_co!(self, coin_id, "cvpin", f64::NAN);
                    // CL-77 (F3.6-08) & F1-096: voto con incertidumbre analítica de persistencia
                    let voto_tr = if vpin_tr.is_finite() {
                        signal_engine::trend_runner::HighPayoffTrendRunner::voto_espectral_con_sigma(
                            &desplazamientos,
                            hurst_tr,
                            hurst_se_tr,
                            vpin_tr,
                        )
                    } else {
                        signal_engine::voto_espectral::VotoEspectral::default()
                    };
                    if muestreo_sombras {
                        if let Some(media_tr) = voto_tr.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_trend_consenso", media_tr);
                        }
                        if let Some((k_tr, v_tr)) = voto_tr.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_trend_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_tr],
                            );
                            regc!(self, coin_id, "sombra_trend_v_max", v_tr);
                        }
                    }

                    // #615: SOMBRA ESPECTRAL de RENYI-TSALLIS ENTROPY
                    let q_tsallis = self.arena.config.tsallis_q.load(Ordering::Relaxed);
                    let alpha_renyi = self.arena.config.renyi_alpha.load(Ordering::Relaxed);
                    let voto_entropy =
                        signal_engine::renyi_tsallis_entropy::RenyiTsallisEntropyEngine::new(
                            q_tsallis,
                            alpha_renyi,
                        )
                        .voto_espectral(&desplazamientos);
                    if muestreo_sombras {
                        if let Some(media_ent) = voto_entropy.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_entropia_consenso", media_ent);
                        }
                        if let Some((k_ent, v_ent)) = voto_entropy.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_entropia_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_ent],
                            );
                            regc!(self, coin_id, "sombra_entropia_v_max", v_ent);
                        }
                    }

                    // REV-5: SOMBRA ESPECTRAL de FEYNMAN PROPAGATOR (Integral de Camino de Hilbert)
                    let fey_hbar = self.arena.config.feynman_hbar.load(Ordering::Relaxed);
                    let fey_mass = self.arena.config.feynman_mass.load(Ordering::Relaxed);
                    let fey_k = self.arena.config.feynman_k_spring.load(Ordering::Relaxed);
                    let fey_params = signal_engine::feynman_propagator::FeynmanPropagatorParams {
                        hbar_effective: fey_hbar,
                        mass: fey_mass,
                        k_spring: fey_k,
                        ..Default::default()
                    };
                    let (voto_feynman, fey_coherence) =
                        signal_engine::feynman_propagator::FeynmanPropagatorEngine::voto_espectral_con_coherencia_with_params(
                            &desplazamientos,
                            &fey_params,
                        );
                    regc!(self, coin_id, "feynman_coherence", fey_coherence);
                    if muestreo_sombras {
                        if let Some(media_fey) = voto_feynman.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_feynman_consenso", media_fey);
                        }
                        if let Some((k_fey, v_fey)) = voto_feynman.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_feynman_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_fey],
                            );
                            regc!(self, coin_id, "sombra_feynman_v_max", v_fey);
                        }
                    }

                    // SOMBRA ESPECTRAL de NAVIER-STOKES MANIFOLD (Cascada de Kolmogorov L2/L3)
                    // LG8-146-04 / G8-OMEGA-12: Lectura estricta sin fallback global
                    let visc_ns = regr_cso!(self, coin_id, "kinematic_viscosity", 1.0);
                    let lam_ns = regr_cso!(self, coin_id, "navier_laminar_share", 1.0);
                    let voto_navier =
                        signal_engine::navier_stokes_manifold::NavierStokesManifoldEngine::voto_espectral(
                            &desplazamientos,
                            visc_ns,
                            lam_ns,
                        );
                    if muestreo_sombras {
                        if let Some(media_nav) = voto_navier.media_banda(0, 31) {
                            regc!(self, coin_id, "sombra_navier_consenso", media_nav);
                        }
                        if let Some((k_nav, v_nav)) = voto_navier.dominante() {
                            regc!(
                                self,
                                coin_id,
                                "sombra_navier_tau_max",
                                quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_nav],
                            );
                            regc!(self, coin_id, "sombra_navier_v_max", v_nav);
                        }
                    }

                    // #623 (Ola 44 & Antigravity) & Ola Ω146 / LG8-146-05: CONSENSO ESPECTRAL INTEGRAL (15 MOTORES):
                    // Todos los 15 motores con voto_espectral() componen en el consenso espectral
                    // (media ponderada por escala, normalizada) mapeados explícitamente a sus constantes MOTOR_*.
                    // DEPTH2/P2 — literal de array: Rust evalúa los elementos
                    // de izquierda a derecha (orden i=0..14, el mismo de las
                    // 15 asignaciones anteriores); un solo slot por motor,
                    // sin la doble inicialización con default()+sobrescritura.
                    let votos_espectrales = [
                        voto_sombra,
                        voto_soliton,
                        voto_shock,
                        voto_res,
                        voto_coax,
                        voto_hawkes,
                        voto_nash,
                        voto_flow,
                        voto_perceptron,
                        voto_conformal,
                        voto_confluence,
                        voto_tr,
                        voto_entropy,
                        voto_navier,
                        voto_feynman,
                    ];

                    // #626 (Ola 47, reconciliado con AGY 13/13) & Ola Ω146 (15/15) — PESOS POR
                    // HABILIDAD: el score ocurre AL CIERRE en el camino
                    // general (#648/H6); aquí, con votos frescos, sólo se
                    // RE-ARMA el snapshot de los bloques que nacieron. En
                    // frío todos al piso ⇒ composición equivalente a los
                    // pesos iguales; la ponderación SÓLO entra con evidencia
                    // madura. Es el cierre espectral de D-752: la convicción
                    // se GANA con historial propio, no se asume igual para
                    // quince físicas.
                    if coin_id < self.skill_motores.len() {
                        for escala in 0..32 {
                            self.skill_motores[coin_id]
                                .re_amar_con_votos(escala, &votos_espectrales);
                        }
                    }
                    // DEPTH2/P1 — consenso con gate de observabilidad de banda
                    // en una sola pasada: con SkillMotores lee cached_pesos por
                    // referencia (sin copia ni gate mutante); sin él, matriz piso
                    // + gate + consenso_por_escala como antes.
                    let (consenso_espectral, excluidas_inf, excluidas_sup) =
                        if coin_id < self.skill_motores.len() {
                            self.skill_motores[coin_id].consenso_gateado(
                                &votos_espectrales,
                                spec.resolucion_efectiva_ms(),
                                quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS,
                            )
                        } else {
                            let mut pesos = [[signal_engine::skill_motores::PISO_EXPLORACION; 32];
                                signal_engine::skill_motores::MOTORES];
                            let (ei, es) =
                                signal_engine::skill_motores::aplicar_gate_observabilidad_banda(
                                    &mut pesos,
                                    spec.resolucion_efectiva_ms(),
                                    quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS,
                                );
                            (
                                signal_engine::voto_espectral::VotoEspectral::consenso_por_escala(
                                    &votos_espectrales,
                                    &pesos,
                                ),
                                ei,
                                es,
                            )
                        };
                    let excluidas = excluidas_inf + excluidas_sup;
                    regc!(self, coin_id, "qo_648_esc_excluidas", excluidas as f64);
                    if coin_id < self.skill_motores.len() {
                        let (maduros, pmax) = self.skill_motores[coin_id].diagnostico_banda();
                        regc!(self, coin_id, "qo_626_maduros", maduros as f64);
                        regc!(self, coin_id, "qo_626_peso_max", pmax);
                    }
                    if let Some((k_dom, v_dom)) = consenso_espectral.dominante() {
                        let tau_dom_ms =
                            quantum_arena::temporal_spectrum::SPECTRUM_SCALES_MS[k_dom];
                        regc!(self, coin_id, "consenso_espectral_tau", tau_dom_ms);
                        regc!(self, coin_id, "consenso_espectral_dominante", v_dom);
                        // #648/H3 — sello de frescura: la expiración del
                        // camino general cuenta desde ESTA composición.
                        if coin_id < self.consenso_ts.len() && coin_id < self.consenso_tau_ms.len()
                        {
                            self.consenso_ts[coin_id] = event_time_ms;
                            self.consenso_tau_ms[coin_id] = tau_dom_ms;
                        }
                    } else {
                        // #624 — espectro plano ⇒ dominante 0 EXPLÍCITO: el
                        // valor del registro es SIEMPRE el del tick en curso.
                        // Sin esto, el orquestador leería el dominante del
                        // último tick con convicción (staleness).
                        regc!(self, coin_id, "consenso_espectral_dominante", 0.0);
                        if coin_id < self.consenso_ts.len() {
                            self.consenso_ts[coin_id] = event_time_ms;
                        }
                    }
                    // R7-R4-B-2: usar media de escalas activas para no diluir por ceros del gate de observabilidad
                    let media_opt = consenso_espectral
                        .media_banda_activa(0, 31)
                        .or_else(|| consenso_espectral.media_banda(0, 31));
                    if let Some(media) = media_opt {
                        regc!(self, coin_id, "consenso_espectral_media", media);
                    }
                }
                self.arena.update_market_data(
                    coin_id,
                    eff_bid,
                    eff_ask,
                    eff_bid_qty,
                    eff_ask_qty,
                    event_time_ms,
                );

                if coin_id == 0 {
                    // D-404: Conectar actualización en caliente de arena.market_regime basada en microestructura y tendencia de BTC
                    let btc_fe = &self.feature_engines[0];
                    let btc_trend = if btc_fe.ema_slow > 0.0 {
                        (btc_fe.ema_fast - btc_fe.ema_slow) / btc_fe.ema_slow
                    } else {
                        0.0
                    };
                    let btc_hurst = btc_fe.hurst.current();
                    // X-029 (REHAB-1b): cortes de Hurst desde el GENOMA — los
                    // genes existían y estaban huérfanos mientras el código
                    // usaba 0.52/0.42 congelados. Umbrales evolucionables:
                    // tendencia exige H > hurst_trend_threshold; caos/reversión
                    // bajo hurst_scalp_threshold (la banda rápida). El 0.5 de
                    // otras fórmulas es la frontera browniana TEÓRICA — física,
                    // no arbitrariedad — y se queda.
                    // LG-28: un gen NaN pasaba por `NaN.clamp(..)` (NaN) y luego
                    // `clamp(0.30, NaN)` abortaba el proceso en el primer tick de
                    // BTC; un umbral de caos NaN anulaba en silencio el peso del
                    // caos. NaN cae al valor del genoma base
                    // (`SuperGenotype::new_baseline`: φ − 1 y 0,7·(φ − 1)); ±∞
                    // satura en el `clamp` como antes.
                    let phi_menos_uno = (5.0_f64.sqrt() - 1.0) / 2.0;
                    let sin_nan = |v: f64, base: f64| if v.is_nan() { base } else { v };
                    let h_trend = sin_nan(
                        self.arena.config.hurst_trend_threshold.load(Ordering::Relaxed),
                        phi_menos_uno,
                    )
                    .clamp(0.50, 0.90);
                    let h_chaos = sin_nan(
                        self.arena.config.hurst_scalp_threshold.load(Ordering::Relaxed),
                        phi_menos_uno * 0.7,
                    )
                    .clamp(0.30, h_trend - 0.02);
                    // D-758 — EL RÉGIMEN GLOBAL NO PUEDE DECIDIRSE CON 150
                    // PUNTOS BÁSICOS ESCRITOS A MANO.
                    //
                    // QUÉ ESTABA MAL: `btc_trend > 0,015`. `btc_trend` es el
                    // diferencial relativo de las EMAs de 20 y 200 TICKS —una
                    // magnitud de microestructura, típicamente de unos pocos
                    // puntos básicos—, así que exigirle el 1,5 % declaraba
                    // «BullRun» o «Crash» prácticamente nunca: las dos ramas
                    // estaban muertas y el régimen global se reducía a
                    // Range/Chaotic. Y el 1,5 % es además absoluto: no
                    // distingue un mercado en calma de uno en pánico.
                    //
                    // QUÉ GARANTIZA: el mismo criterio de significación que ya
                    // usa el resto del núcleo —z al 95 %— aplicado con las
                    // unidades CORRECTAS: la σ del retorno POR TICK medida por
                    // el propio motor (D-758) escalada por la desviación
                    // estacionaria del diferencial de dos EMAs de esos mismos
                    // periodos. Sin calentamiento el z es 0 y no se declara
                    // tendencia: la ignorancia no es un régimen.
                    let z_btc = match btc_fe.sigma_retorno_tick() {
                        Some(sd) => {
                            let escala = sd
                                * crate::diffusion::ema_spread_sd(
                                    crate::stateful_engine::TICK_EMA_FAST_BARS,
                                    crate::stateful_engine::TICK_EMA_SLOW_BARS,
                                );
                            if escala > 0.0 && btc_trend.is_finite() {
                                btc_trend / escala
                            } else {
                                0.0
                            }
                        }
                        None => 0.0,
                    };
                    // AGY-ESPECTRAL: Régimen de Mercado como Símplex Continuo [p_range, p_bull, p_crash, p_chaos] in Δ³
                    // Erradica la discontinuidad de escalón rígido y provee soporte multivariante continuo temporal espectral.
                    let safe_z = if z_btc.is_finite() { z_btc } else { 0.0 };
                    let safe_h = if btc_hurst.is_finite() { btc_hurst } else { 0.50 };

                    // Activaciones suaves continuas C^∞ (sigmoides sin singularidad)
                    let w_trend = 1.0 / (1.0 + (-(safe_h - h_trend) / 0.03).clamp(-50.0, 50.0).exp());
                    let w_chaos = 1.0 / (1.0 + (-(h_chaos - safe_h) / 0.03).clamp(-50.0, 50.0).exp());
                    let w_bull = w_trend * (1.0 / (1.0 + (-(safe_z - crate::diffusion::Z95) / 0.5).clamp(-50.0, 50.0).exp()));
                    let w_crash = w_trend * (1.0 / (1.0 + (-(-safe_z - crate::diffusion::Z95) / 0.5).clamp(-50.0, 50.0).exp()));
                    let w_range = (1.0 - w_bull - w_crash - w_chaos).max(0.02);

                    let sum_w = (w_range + w_bull + w_crash + w_chaos).max(1e-9);
                    let spectral_regime = risk_engine::regime::SpectralMarketRegime::new(
                        w_range / sum_w,
                        w_bull / sum_w,
                        w_crash / sum_w,
                        w_chaos / sum_w,
                    );

                    // Publicación de la distribución espectral continua
                    self.arena
                        .regime_p_range
                        .store(spectral_regime.p_range, Ordering::Relaxed);
                    self.arena
                        .regime_p_bull
                        .store(spectral_regime.p_bull, Ordering::Relaxed);
                    self.arena
                        .regime_p_crash
                        .store(spectral_regime.p_crash, Ordering::Relaxed);
                    self.arena
                        .regime_p_chaos
                        .store(spectral_regime.p_chaos, Ordering::Relaxed);
                    regg!(self, "market_regime_p_range", spectral_regime.p_range);
                    regg!(self, "market_regime_p_bull", spectral_regime.p_bull);
                    regg!(self, "market_regime_p_crash", spectral_regime.p_crash);
                    regg!(self, "market_regime_p_chaos", spectral_regime.p_chaos);

                    // Publicación de métricas de teoría de información espectral continua
                    regg!(
                        self,
                        "market_regime_shannon_entropy",
                        spectral_regime.shannon_entropy()
                    );
                    regg!(
                        self,
                        "market_regime_renyi_entropy",
                        spectral_regime.renyi_entropy(2.0)
                    );
                    regg!(
                        self,
                        "market_regime_directional_bias",
                        spectral_regime.directional_bias()
                    );
                    regg!(
                        self,
                        "market_regime_turbulence_index",
                        spectral_regime.turbulence_index()
                    );

                    // Estimador MAP (Maximum A Posteriori) discreto para compatibilidad regresiva
                    let new_regime: u8 = spectral_regime.map_discrete().into();
                    self.arena
                        .market_regime
                        .store(new_regime, Ordering::Relaxed);
                }
            }

            // D-753 — LA CANTIDAD NEGOCIADA REAL LLEGA AL MOTOR DE FEATURES.
            // `trade_qty` ya venía en la firma y TODOS los llamadores la
            // rellenan con la cantidad del tape (vivo, `booktick_replay`,
            // forense). Sólo faltaba hacerla llegar al camino per-tick, que
            // fabricaba un sustituto a partir de la profundidad del libro.
            // En eventos que NO son trades queda en 0: no hubo volumen.
            self.feature_engines[coin_id].ultima_cantidad_trade =
                if is_trade && trade_qty.is_finite() && trade_qty > 0.0 {
                    trade_qty
                } else {
                    0.0
                };

            if is_trade {
                // CERT-M2-C02: cada trade real EXCITA el proceso de Hawkes
                // del símbolo (λ(t) = μ + Σα·e^(−β(t−tᵢ)) vivo, por fin).
                if let Some(hk) = self.hawkes_by_coin.get_mut(coin_id) {
                    hk.record_event(event_time_ms as f64 / 1000.0);
                }
                // D-220 & D-247: Ingesta física real de microestructura agresora (Taker Buy vs Taker Sell)
                self.feature_engines[coin_id].update_trade_flow(trade_qty, is_buyer_maker);
                // D-708 (DÉCIMA OLA · auditoría integral): EL FLUJO AGREGADO ES
                // ESTADO DEL NÚCLEO, NO DEL LLAMADOR.
                //
                // `agg_buy_vol`/`agg_sell_vol` —de donde sale `rolling_cvd`, que
                // en ausencia de libro SUSTITUYE al micro-score y pesa hasta el
                // 80 % del `composite_score`— los alimentaban los llamadores:
                // `god_engine` y el forense sí, `booktick_replay` (el motor de
                // `backtest_windows` y de `evolution`) NO. Allí el CVD era
                // idénticamente 0, las ramas que exigen |OBI efectivo| por encima
                // de su umbral eran inalcanzables y la aptitud se medía sobre un
                // motor mutilado. Con la actualización aquí, todo llamador
                // alimenta la misma fuente con el mismo dato; las llamadas
                // externas se retiran para no contar dos veces.
                self.arena.update_agg_trade(
                    coin_id,
                    is_buyer_maker,
                    trade_qty,
                    event_time_ms,
                );
                // ESPECTRO PREDICTIVO (D-742b): el mismo trade alimenta las
                // tasas de todas las escalas y madura los pronósticos cuyo
                // horizonte acaba de vencer. `is_buyer_maker` = el comprador
                // era el pasivo ⇒ el AGRESOR fue el vendedor.
                if let Some(bank) = self.spectral_forecast.get_mut(coin_id) {
                    bank.on_trade(event_time_ms, (eff_bid + eff_ask) * 0.5, trade_qty, !is_buyer_maker);
                    // D-754 — EL PRONÓSTICO SÓLO SALE AL MOTOR SI HA
                    // DEMOSTRADO HABILIDAD. `habilidad_volatilidad` es el R²
                    // fuera de muestra frente a la climatología, acumulado
                    // prequencialmente: cada muestra se puntúa ANTES de que el
                    // modelo vea su objetivo. Mientras sea None (sin muestras
                    // maduras) o ≤ 0 (no bate a su propia media), el arena
                    // conserva ceros y la geometría sigue usando el ATR hacia
                    // atrás de siempre. Publicar un pronóstico sin evidencia
                    // sería exactamente el pecado que esta ola vino a cerrar.
                    //
                    // Auditoría PR #5 (D-754b): cuando la habilidad deja de ser
                    // positiva (o vuelve a no haber muestras maduras), el arena
                    // VUELVE a ceros. Antes sólo se escribía en la rama con
                    // habilidad y los últimos σ quedaban congelados: el
                    // risk-engine seguía leyendo un pronóstico ya desautorizado.
                    let habilidad = bank.habilidad_volatilidad();
                    //
                    // Donde el banco calla, las anclas de más de una hora toman la σ
                    // prevista con velas (`sigma_prevista`), si el host la publica. Sin
                    // ella quedan a cero, como siempre.
                    let coin = &self.arena.coins[coin_id];
                    let banco = if habilidad.is_some_and(|h| h > 0.0) {
                        bank.sigmas_en_anclas(event_time_ms)
                    } else {
                        [None; 7]
                    };
                    for (i, (slot, s)) in coin.sigma_forecast.iter().zip(banco).enumerate() {
                        let sigma = s
                            .filter(|v| v.is_finite() && *v > 0.0)
                            .unwrap_or_else(|| coin.sigma_prevista_en_ancla(i, event_time_ms));
                        slot.store(sigma, Ordering::Relaxed);
                    }
                }
                self.arena.coins[coin_id]
                    .current_price
                    .store(current_price, Ordering::Relaxed);
            }

            // CERT-PARITY-FIX: Si hay pánico de latencia o es un evento puro de profundidad sin trade,
            // la bandera `allow_entries` se propaga DENTRO de `process_tick_dual`.
            // Esto garantiza que si las entradas están vetadas, la posición NUNCA se abre
            // en memoria (evitando Ghost Positions y desincronización de margen).
            // A la salida, todo new_order generado es legítimo y viaja sin censura.
            let intermedio = turno == TurnoEntrada::INTERMEDIO;
            let latency_panic = turno == TurnoEntrada::PANICO;
            let allow_entries = !latency_panic && (!is_depth || is_trade);
            // RB-E2: por qué el llamador no permite entradas en este evento.
            self.diag_embudo
                .registrar_llamada(is_depth && !is_trade, latency_panic);

            // (Ola XLV·I) LLAMADA al publicador de contagio Hawkes: cada 4096
            // ticks del arena (~2-15 min en vivo según densidad), computa la
            // matriz de contagio entre monedas activas y publica los roles.
            // El modulador XLV·G lee hawkes_contagion_net_role del registry.
            if self.arena.tick_counter.load(Ordering::Relaxed) % 4096 == 0 {
                crate::contagion_publisher::publish_contagion_roles(&self.arena);
            }

            let (emissions, _maker) = self.process_tick_dual_inner(
                coin_id,
                eff_bid,
                eff_ask,
                eff_bid_qty,
                eff_ask_qty,
                event_time_ms,
                omni_features,
                is_depth, // CERT-M2-H01: el depth path ya actualizó macro arriba
                allow_entries,
                intermedio,
                multi,
                None,
            );

            emissions
        })
    }

    /// Changes only this core's drift entry veto, never a shared risk latch.
    pub fn set_drift_entry_veto(&mut self, blocked: bool) {
        self.drift_entry_veto = blocked;
    }

    pub fn drift_entry_veto(&self) -> bool {
        self.drift_entry_veto
    }

    /// #657 (F3-A1) — UMBRALES DINÁMICOS DE PARIDAD evaluate/update: la
    /// fuente ÚNICA del denominador de obi_norm/ofi_norm. La entrada vota
    /// con estos umbrales (curva del genoma a τ + piso medido p80 con
    /// intermittency); el cierre del PPO aprende con los MISMOS. Antes el
    /// cierre usaba el literal 0.35: el peso 0/1 aprendía de una escala
    /// distinta de la que vota (clase #625, slots 0/1).
    fn intermittency_mult_de(&self, coin_id: usize) -> f64 {
        1.0 + 0.5
            * self.arena.coins[coin_id]
                .spectral_intermittency
                .load(Ordering::Relaxed)
                .clamp(0.0, 1.0)
    }

    fn umbral_obi_dinamico(&self, coin_id: usize, tau_ms: f64) -> f64 {
        let genome_val = self.arena.config.obi_threshold_at_tau(tau_ms);
        let piso = self.cuantiles[coin_id].dynamic_obi_threshold_con_fallback(genome_val)
            * self.intermittency_mult_de(coin_id);
        genome_val.max(piso).clamp(0.0, 1.0)
    }

    fn umbral_ofi_dinamico(&self, coin_id: usize) -> f64 {
        let genome_val = self
            .arena
            .config
            .dynamic_ofi_threshold
            .load(Ordering::Relaxed);
        let piso = self.cuantiles[coin_id].dynamic_ofi_threshold_con_fallback(genome_val)
            * self.intermittency_mult_de(coin_id);
        genome_val.max(piso).max(f64::MIN_POSITIVE)
    }

    /// CL-88 (atr-2): fija el tick de la moneda `coin_id` en este núcleo, en
    /// lugar del tick del símbolo vivo de su slot. Un valor no finito o no
    /// positivo lo retira.
    pub fn fijar_tick_propio(&mut self, coin_id: usize, tick: f64) {
        if let Some(t) = self.tick_propio.get_mut(coin_id) {
            *t = (tick.is_finite() && tick > 0.0).then_some(tick);
        }
    }

    /// CL-69: el piso de resolución del ATR de la moneda es su tick (0 sin
    /// spec). CL-88: el tick propio, si lo hay, manda. CL-89 (atr-3): el tick
    /// del registro se cachea por moneda y se vuelve a leer sólo cuando cambia
    /// la generación del registro o del universo; antes cada evento hacía dos
    /// veces una copia del universo y un barrido lineal del registro.
    #[inline]
    fn fijar_piso_resolucion(&mut self, coin_id: usize) {
        let Some(fe) = self.feature_engines.get_mut(coin_id) else {
            return;
        };
        if let Some(t) = self.tick_propio.get(coin_id).copied().flatten() {
            fe.piso_resolucion = t;
            return;
        }
        let Some(cache) = self.piso_cache.get_mut(coin_id) else {
            return;
        };
        let g = quantum_arena::symbol_registry::generacion();
        if cache.0 != g {
            let tick = quantum_arena::symbol_registry::tick_size_de(coin_id)
                .filter(|t| t.is_finite() && *t > 0.0)
                .unwrap_or(0.0);
            *cache = (g, tick);
        }
        fe.piso_resolucion = cache.1;
    }

    /// Procesa un tick en el motor universal continuo unificado.
    /// Retorna: (new_order, closed_order, maker_quote)
    #[inline(always)]
    pub fn process_tick_dual(
        &mut self,
        coin_id: usize,
        bid: f64,
        ask: f64,
        bid_qty: f64,
        ask_qty: f64,
        event_time_ms: u64,
        omni_features: &[f64; 54],
        skip_macro_update: bool,
        allow_entries: bool,
    ) -> (
        Option<(bool, f64, f64, f64, f64)>,
        Option<(bool, f64, f64)>,
        Option<MakerQuote>,
    ) {
        let (emissions, maker_quote) = self.process_tick_dual_inner(
            coin_id,
            bid,
            ask,
            bid_qty,
            ask_qty,
            event_time_ms,
            omni_features,
            skip_macro_update,
            allow_entries,
            false,
            false,
            None,
        );
        (
            emissions
                .entries
                .into_iter()
                .next()
                .map(|entry| entry.order),
            emissions.closed_order,
            maker_quote,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn process_tick_dual_inner(
        &mut self,
        coin_id: usize,
        bid: f64,
        ask: f64,
        bid_qty: f64,
        ask_qty: f64,
        event_time_ms: u64,
        omni_features: &[f64; 54],
        _skip_macro_update: bool,
        allow_entries: bool,
        intermedio: bool,
        multi: bool,
        candidate_override: Option<[SignalIntent; 2]>,
    ) -> (MultiEventEmissions, Option<MakerQuote>) {
        telemetry_server::profile_node!("GodEngineCore::process_tick_dual", {
            let mut entries = Vec::new();
            // Unknown fees veto new exposure. Retained finite estimates still
            // allow defensive closes; they are not fresh exchange observations.
            let observed_fees_valid = self.sync_reality_fees_for_coin(coin_id);
            let entry_fee_book = self.arena.config.live_fee_schedule.load_full();
            if let Some(accounting) = self.local_close_accounting.get_mut(coin_id) {
                *accounting = None;
            }
            // P1: Actualizar reloj causal del registro omnisciente sin syscalls repetidas
            self.arena.registry.update_event_time(event_time_ms as i64);
            self.fijar_piso_resolucion(coin_id);
            // RB-V1a: las intenciones vetadas en sombra avanzan con el mid de
            // este evento (O(1) si la moneda no tiene ninguna abierta).
            self.sombra_vetos.observar(
                coin_id,
                (bid + ask) * 0.5,
                event_time_ms,
                self.trazas_diagnosticas,
            );
            // WB-4a (EN SOMBRA): el libro de decisiones avanza con el mismo mid
            // (O(1) si la moneda no tiene filas abiertas). Sólo escribe.
            if self.libro_decisiones.observar(coin_id, (bid + ask) * 0.5, event_time_ms) > 0 {
                self.libro_decisiones.avisar(self.trazas_diagnosticas);
            }

            if let Some(reservation) = self.entry_reservations.get_mut(coin_id) {
                *reservation = None;
            }
            // X-016 (REHAB-1): el espectro se actualiza TAMBIÉN aquí — los
            // callers directos de dual (backtests) congelaban el espectro al
            // no pasar por process_event. Idempotente para producción (process_
            // event ya actualizó con el mismo tick: dt=0 ⇒ α=0, sin doble peso).
            // F1-076: Si process_event ya actualizó el espectro y publicó el campo para este
            // evento, evitamos la re-ejecución idéntica redundante (~1,900 exp() y escrituras atómicas).
            // Para callers directos (backtests o tests unitarios), la bandera es false y corre normalmente.
            if !self.spectral_published_in_current_event
                && let Some(spec) = self.temporal_spectrum.get_mut(coin_id)
            {
                let mid = (bid + ask) * 0.5;
                spec.update(mid, event_time_ms);
                evidence_publication::publicar_coherencia_cached(
                    &self.arena.registry,
                    &self.espectral_ma,
                    coin_id,
                    spec.tau_operativa_unificada(),
                    &mut self.reg_caches,
                );
                if coin_id < self.arena.coins.len() {
                    let field = spec.spectral_field(true);
                    // F1-077: Publicación canónica de coherencia espectral D-742 ("una sola verdad").
                    // Erradica discrepancia entre decisión de entrada (D-742, 1/vol) y riesgo/marea de arena (legacy).
                    let coh_d742 = spec.spectral_coherence(true);
                    self.arena.coins[coin_id]
                        .spectral_coherence
                        .store(coh_d742, Ordering::Relaxed);
                    self.arena.coins[coin_id]
                        .spectral_entropy
                        .store(field.spectral_entropy, Ordering::Relaxed);
                    self.arena.coins[coin_id]
                        .spectral_resonant_tau
                        .store(field.resonant_tau_ms, Ordering::Relaxed);
                    let (regimen_prev_ln, regimen_elapsed, actualizar_regimen) = {
                        let ancla = &self.regime_drift_prev[coin_id];
                        let cur_ln =
                            if field.resonant_tau_ms.is_finite() && field.resonant_tau_ms > 0.0 {
                                field.resonant_tau_ms.ln()
                            } else {
                                0.0
                            };
                        let (prev, elapsed, actualizar) = referencia_de_regimen(
                            ancla.0.load(Ordering::Relaxed),
                            ancla.1.load(Ordering::Relaxed),
                            event_time_ms,
                        );
                        if actualizar && cur_ln > 0.0 {
                            ancla.0.store(cur_ln.to_bits(), Ordering::Relaxed);
                            ancla.1.store(event_time_ms, Ordering::Relaxed);
                        }
                        (prev, elapsed, actualizar)
                    };
                    let regime_field =
                        quantum_arena::spectral_regime::SpectralRegimeField::from_spectrum_with_field_and_params(
                            spec,
                            &field,
                            coh_d742,
                            regimen_prev_ln,
                            regimen_elapsed,
                            &self.regime_params,
                        );
                    self.arena.coins[coin_id]
                        .spectral_crash_flux
                        .store(regime_field.crash_flux, Ordering::Relaxed);
                    let intermittency = spec
                        .structure_functions()
                        .map(|sf| sf.intermittency)
                        .unwrap_or(0.0);
                    self.arena.coins[coin_id]
                        .spectral_intermittency
                        .store(intermittency, Ordering::Relaxed);
                    let fisher = spec.fisher_scale_information().unwrap_or(-1.0);
                    self.arena.coins[coin_id]
                        .spectral_fisher
                        .store(fisher, Ordering::Relaxed);
                    if actualizar_regimen
                        || regr_f!(self, "bocpd_actuator_enabled").unwrap_or(0.0) > 0.0
                    {
                        let w1_medido = spec.spectral_transport_w1_fisico(
                            quantum_arena::temporal_spectrum::W1_LAG_FISICO_MS,
                        );
                        regc!(
                            self,
                            coin_id,
                            "spectral_w1_transport",
                            w1_medido.unwrap_or(0.0)
                        );
                        if let (Some(obs), Some(w1)) = (self.w1_bocpd.get_mut(coin_id), w1_medido) {
                            let p_t = obs.observe_at(event_time_ms, w1).unwrap_or(0.0);
                            regc!(self, coin_id, "spectral_p_transition", p_t);
                        }
                    }
                }
            }
            self.spectral_published_in_current_event = false;

            // 1. Quantum Kill-Switch Check
            // CL-43 (FMT-232, ADR-0015): el latch bloquea lo que AUMENTA el
            // riesgo (entradas y cotización maker), nunca las salidas. Antes
            // devolvía `(None, None, None)` aquí, antes de la sección 1: con
            // el latch armado ninguna ranura se gestionaba. Ahora entra en
            // `entries_blocked` y la frontera X-012 devuelve el cierre.
            let kill_latched = self.arena.kill_switch_active.load(Ordering::Acquire);

            // 2. Latency Interlock & Entry Permissions
            let latency_threshold_ms = self
                .arena
                .config
                .latency_ms_panic_threshold
                .load(Ordering::Relaxed)
                .max(50.0);
            let latency_ms = self.arena.last_ws_latency_ms.load(Ordering::Relaxed);
            // X-012 (REHAB-4): el interlock NUNCA bloquea salidas. Antes este
            // `return` saltaba la gestión de posición completa (SL/trailing/
            // zombie/toxic) justo durante picos de latencia — exactamente
            // cuando las salidas defensivas son vitales. Ahora: bandera; la
            // gestión corre; solo la GENERACIÓN de entradas se bloquea (abajo,
            // frontera de EVALUAR ENTRADAS).
            // X-010: stalled (watchdog del WS sin datos 5s) también bloquea
            // entradas — la muerte silenciosa del feed ya no es invisible.
            let is_latency_panic = latency_ms > latency_threshold_ms as u64;
            let liquidation_view = self.liquidation_severity_at(coin_id, event_time_ms);
            let liquidation_as_of_invalid = liquidation_view.is_err();
            if liquidation_as_of_invalid {
                self.liquidation_diagnostics.invalid_as_of += 1;
            }
            let liquidation_severity = liquidation_view.ok().flatten().unwrap_or(0.0);
            // RB-E2: la misma disyunción de antes (`allow_entries` es el permiso
            // del llamador; las comisiones sin observar vetan aparte;
            // `is_stalled` es una lectura atómica sin efectos), contada por su
            // primera causa activa en el orden de `embudo_vivo::NOMBRES_BLOQUEO`.
            // Un trato intermedio gestiona la posición hasta X-012, sin sumar un intento ni un veto.
            let entries_blocked = intermedio
                || self.diag_embudo.bloqueos.registrar([
                    !allow_entries,
                    !observed_fees_valid,
                    kill_latched,
                    self.drift_entry_veto,
                    quantum_arena::feed_health::is_stalled(),
                    is_latency_panic,
                    liquidation_as_of_invalid,
                ]);
            if is_latency_panic {
                if let Some(n) = self.avisos.latencia() {
                    telemetry_server::telemetry_log!(
                        "🚨 [LATENCY PANIC] Latencia {}ms > umbral {:.0}ms! ENTRADAS bloqueadas — salidas defensivas siguen activas. (+{} eventos sin aviso desde el anterior)",
                        latency_ms,
                        latency_threshold_ms,
                        n
                    );
                }
            }

            self.arena.increment_tick();

            let mid_price = (bid + ask) / 2.0;
            let total_vol = bid_qty + ask_qty;

            // D-119 / D-753: cvpin sólo debe recibir volumen NEGOCIADO.
            //
            // QUÉ ESTABA MAL: aquí se fabricaba `(bid_qty + ask_qty)·0,005`
            // acotado a [0,01; 10] y se llamaba «volumen del tick». Eso es el
            // 0,5 % de la PROFUNDIDAD del libro: ni es volumen negociado ni
            // guarda relación monótona con él —un libro grueso y quieto
            // producía «volumen» constante—, y el recorte a 10 lo saturaba
            // para cualquier símbolo líquido, dejando una cifra CASI
            // CONSTANTE.
            //
            // POR QUÉ IMPORTABA: el VPIN es un reloj de VOLUMEN. Con un
            // volumen casi constante, los buckets se cerraban a ritmo fijo y
            // el VPIN medía la cadencia del feed, no la toxicidad del flujo.
            // Y el VPIN gobierna el corte tóxico de posiciones, el asiento
            // causal del consejo y `vpin_risk` en el dimensionado.
            //
            // QUÉ GARANTIZA: la cantidad es la del trade REAL (0 cuando el
            // evento no es un trade), así que el reloj de volumen avanza
            // exactamente con el volumen que cruzó el mercado.
            let tick_vol = self.feature_engines[coin_id].ultima_cantidad_trade;
            let feature_engine = &mut self.feature_engines[coin_id];
            // Both tensor and council see this same captured score. Do not re-add
            // a snapshot on every tick, and never inject future evidence.
            feature_engine.dark_alpha.current_severity = liquidation_severity;
            feature_engine.dark_alpha.last_timestamp_ms = event_time_ms;
            feature_engine.process_tick(mid_price, tick_vol, event_time_ms);
            // D-220 & D-247: Depth snapshots must NOT corrupt OrderFlow with synthetic trades. Real trades update order flow via process_event when is_trade=true.

            let ofi_value = feature_engine.update_ofi(bid, ask, bid_qty, ask_qty);
            if coin_id < self.latest_prices.len() {
                let prev_p = self.latest_prices[coin_id];
                if prev_p > 0.0 && mid_price > 0.0 {
                    self.latest_returns[coin_id] = (mid_price - prev_p) / prev_p;
                }
                self.latest_prices[coin_id] = mid_price;
                self.latest_ofis[coin_id] = ofi_value;
                self.latest_timestamps[coin_id] = event_time_ms;
            }
            // LF-1 (Línea F): UNA identidad para todo el tick (Ω84 unificó las
            // tres que había), pero sin respaldo a BTC (ADR-0011, B3.18b). Un
            // slot fuera del universo y del registro (run_booktick_replay no
            // registra identidades a propósito) no hereda el bosque, las claves
            // `BTCUSDT_*` ni el papel de líder del lead-lag: con `""` la guarda
            // de `set_reg` salta las claves por símbolo y no hay bosque propio.
            // LF-1 (Línea F) & F1-042 (Ola Ω199): UNA identidad cero-copia para todo el tick.
            // Erradicación de la asignación String en heap en CADA evento (P5 camino caliente).
            // Uso de buffer en stack [u8; 32] y with_symbol: cero malloc/free en el loop crítico.
            // CL-89 / REG1 r2 (guarda 3): generacion de symbol_registry
            // leida con Acquire ANTES de tomar el simbolo del slot; si el
            // universo se republica, los handles "{sym}_{key}" cacheados caducan.
            let sym_gen = quantum_arena::symbol_registry::generacion();
            let mut sym_buf = [0u8; 32];
            let sym_len = quantum_arena::symbol_registry::with_symbol(coin_id, |s| {
                let bytes = s.as_bytes();
                let len = bytes.len().min(32);
                sym_buf[..len].copy_from_slice(&bytes[..len]);
                len
            })
            .unwrap_or(0);
            let sym = std::str::from_utf8(&sym_buf[..sym_len]).unwrap_or("");
            let is_btc = sym.starts_with("BTC");
            let is_eth = sym.starts_with("ETH");
            if is_btc {
                self.lead_lag_engine
                    .update_leader(true, ofi_value, event_time_ms as f64);
            } else if is_eth {
                self.lead_lag_engine
                    .update_leader(false, ofi_value, event_time_ms as f64);
            }
            // #658 (F2-C1) & G2-10 (Ola Ω11): lead-lag REAL sin auto-referencia.
            // BTC es el líder primario macro: no rezaga de sí mismo (div = 0.0).
            // ETH es líder secundario: sólo rezaga de BTC (no de sí mismo).
            // Altcoins: evalúan la propagación combinada contra ambos líderes (BTC y ETH).
            let (leader_mom, lead_lag_div) = if is_btc {
                (self.lead_lag_engine.momentum_lider(event_time_ms as f64), 0.0)
            } else if is_eth {
                self.lead_lag_engine
                    .predict_eth_impulse_con_reloj(coin_id, ofi_value, event_time_ms as f64)
            } else {
                self.lead_lag_engine
                    .predict_altcoin_impulse_con_reloj(coin_id, ofi_value, event_time_ms as f64)
            };

            let obi = if total_vol > 0.0 {
                (bid_qty - ask_qty) / total_vol
            } else {
                0.0
            };
            // F-A1 (Fable): el funding ya no pasa por las macro-features
            // (la elasticidad que alimentaba era una arista muerta); el
            // per-símbolo lo consume el risk-engine desde
            // `CoinArena::funding_rate_next` como coste de carry.
            // dex_severity: sin productor en vivo — 0.0 documentado.
            // CERT-M2-H01: ANTES el camino per-tick llamaba
            // update_macro_features SIEMPRE, duplicando la llamada que el
            // branch is_depth ya hizo arriba (~600) — obi_noise y
            // obi_accel se actualizaban al DOBLE en eventos depth pero una
            // vez en trades. Ahora: el per-tick SÓLO actualiza si el camino
            // is_depth NO corrió (para trades y klines).
            if !_skip_macro_update {
                feature_engine.update_macro_features(obi, 0.0, event_time_ms);
            }
            let raw_atr_pct = feature_engine.get_atr_pct();
            let hurst_val = feature_engine.hurst.current();
            let coin = &self.arena.coins[coin_id];
            coin.current_price.store(mid_price, Ordering::Relaxed);
            coin.current_atr
                .store(raw_atr_pct * mid_price, Ordering::Relaxed);
            coin.hurst_exponent.store(hurst_val, Ordering::Relaxed);
            // S-7 — Hurst multifractal SELECCIONADO POR τ: micro (<2min),
            // meso (<1h), macro (≥1h). Sólo telemetría: desde CL-26 la
            // geometría TP/SL usa el Hurst muestreado por reloj
            // (`hurst_exponent`, D-615b), porque estas ventanas son de eventos.
            {
                let tau_dom_h = self
                    .temporal_spectrum
                    .get(coin_id)
                    .map(|s| s.dominant_tau_ms)
                    .unwrap_or(600_000.0);
                let fe_h = &self.feature_engines[coin_id];
                // #658 (F2-B1) — H(τ) CONTINUA: interpolación smoothstep
                // en ln τ alrededor de las fronteras de banda (120 s y 1 h).
                // Antes: bandas DURAS — la H que dimensiona TP/SL saltaba
                // discontinuamente al cruzar la frontera. En los nodos de
                // banda (τ ≤ 60 s, τ ≥ 2 h) el valor es bit a bit con el
                // escalón viejo; en las transiciones es C¹.
                let h_scale = hurst_escala_continua(
                    tau_dom_h,
                    fe_h.hurst_micro,
                    fe_h.hurst_meso,
                    fe_h.hurst_macro,
                );
                let h_val = if h_scale.is_finite() && h_scale > 0.0 {
                    h_scale
                } else {
                    hurst_val as f32
                };
                coin.hurst_scale_matched
                    .store(h_val as f64, Ordering::Relaxed);
            }

            // #597 (P-B del consejo): espectro multifractal f(α) de
            // Gärtner–Ellis (Legendre sobre la medida de |retornos| macro).
            // OBSERVACIÓN pura — decidir su consumo de política es del
            // consejo; ausencia de las claves = sin evidencia madura.
            // `multifractal_d0`: capacidad del soporte (1 lleno, <1 huecos,
            // la magnitud falsable); `multifractal_ancho_falpha`: intermitencia
            // canónica (comparable sólo contra su propia historia).
            {
                let fe_obs = &mut self.feature_engines[coin_id];
                if let Some(e) = fe_obs.multifractal.espectro_cacheada() {
                    // #654 (Ola 54) — DISTRIBUCIÓN DE D₀ MEDIDA: EWMA de
                    // d0 y d0² (media ± sd con olvido 1/64, la misma
                    // memoria de la maquinaria #594/#626). Es el
                    // PRERREQUISITO que la casa exige antes de cablear
                    // cualquier consumidor del multifractal: sin
                    // distribución medida, cualquier umbral sería un
                    // literal disfrazado. Observación pura — sin
                    // consumidor de política (T-1 cero).
                    // #659 (F1-C2) — DEDUP por generación del cache: el
                    // espectro se refresca cada 16 consultas; sin esta
                    // guardia el mismo d0 contaba 16× y la memoria
                    // efectiva del olvido 1/64 era ~4 espectros.
                    let gen_cache = fe_obs.multifractal.cache_generation();
                    let gen_prev = regr_co!(self, coin_id, "multifractal_d0_gen", f64::NAN);
                    let es_fresco = !gen_prev.is_finite() || gen_cache as f64 != gen_prev;
                    if e.d0.is_finite() && es_fresco {
                        let prev_media = regr_co!(self, coin_id, "multifractal_d0_media", f64::NAN);
                        let prev_sq = regr_co!(self, coin_id, "multifractal_d0_sq", f64::NAN);
                        let (media, sq) = if prev_media.is_finite() && prev_sq.is_finite() {
                            (
                                prev_media + (e.d0 - prev_media) / 64.0,
                                prev_sq + (e.d0 * e.d0 - prev_sq) / 64.0,
                            )
                        } else {
                            (e.d0, e.d0 * e.d0)
                        };
                        let var = (sq - media * media).max(0.0);
                        let sd = var.sqrt();
                        if media.is_finite() && sd.is_finite() {
                            regc!(self, coin_id, "multifractal_d0_media", media);
                            regc!(self, coin_id, "multifractal_d0_sq", sq);
                            regc!(self, coin_id, "multifractal_d0_gen", gen_cache as f64);
                        }
                    }
                }
            }

            let mut closed_order = None;

            let atr_pct = self.feature_engines[coin_id].get_atr_pct();
            // CL-71: el suelo de la gestión es sólo el gen `dynamic_atr_min`
            // (más el tick, CL-69); el literal de 10 pb repetía el suelo que
            // ya no tiene el ATR.
            let min_atr_pct = self
                .arena
                .config
                .dynamic_atr_min
                .load(Ordering::Relaxed);
            let atr_pct_live = atr_pct.max(min_atr_pct);

            // --- 1. GESTIÓN MULTI-HORIZONTE CONTINUA INTEGRAL POR RANURAS ARMÓNICAS ---
            for (slot_idx, pos) in coin.positions.slots().into_iter().enumerate() {
                if !pos.is_open() {
                    continue;
                }
                let is_long = pos.is_long.load(Ordering::Relaxed);
                let position_generation = pos.generation.load(Ordering::Acquire);
                let entry = pos.entry_price.load(Ordering::Relaxed);
                let qty = pos.quantity.load(Ordering::Relaxed);
                let entry_time = pos.entry_time_ms.load(Ordering::Relaxed);

                let pnl_pct = if is_long {
                    (mid_price - entry) / entry
                } else {
                    (entry - mid_price) / entry
                };

                let side_int = if is_long { 1 } else { -1 };
                let position_age_ms = if event_time_ms > 0 {
                    event_time_ms.saturating_sub(entry_time)
                } else {
                    0
                };

                // #560: Espectro Continuo Universal Multivariante — longitud de onda tau_trade_ms y coordenada s in [0, 1]
                let tau_entry = pos.entry_tau_ms.load(Ordering::Relaxed) as f64;
                let tau_trade_ms = if tau_entry > 0.0 {
                    tau_entry
                } else {
                    self.temporal_spectrum
                        .get(coin_id)
                        .map(|s| s.dominant_tau_ms)
                        .filter(|&t| t > 0.0)
                        .unwrap_or_else(|| {
                            quantum_arena::temporal_spectrum::tau_from_temporal_scale(
                                self.arena.config.temporal_scale.load(Ordering::Relaxed),
                            )
                        })
                };
                let temporal_s = quantum_arena::temporal_spectrum::temporal_scale_from_tau(tau_trade_ms);

                let (sl, tp) = {
                    let pos_tp = pos.tp_price.load(Ordering::Relaxed);
                    let pos_sl = pos.sl_price.load(Ordering::Relaxed);
                    let sl_base = self.arena.config.sl_at_tau(tau_trade_ms).clamp(0.0005, 0.0500);
                    let tp_base = self.arena.config.tp_at_tau(tau_trade_ms).clamp(0.0010, 0.1000);
                    let fallback_sl = sl_base.max(atr_pct * 1.5).clamp(0.0010, 0.0300);
                    let rr_ratio = self
                        .arena
                        .config
                        .tp_rr_ratio_btc
                        .load(Ordering::Relaxed)
                        .clamp(1.0, 10.0);
                    let fallback_tp = tp_base.max(fallback_sl * rr_ratio).clamp(0.0020, 0.0800);
                    // B3.2: el fallback de gestión tampoco propone salidas que
                    // no pagan sus comisiones — pisos de viabilidad por
                    // fricción (mismo invariante que el gate y los brackets).
                    // Los pisos previos (0,05 % / 0,10 %) eran menores que la
                    // fricción roundtrip VIP0: TP garantizado en pérdida neta.
                    // B3.19: + deslizamiento por latencia, como el gate.
                    // XLIV-8c (portado de XLV-1, PR #9 de otra sesión Claude):
                    // XLIV-8 dejó este quinto sitio con la ley lineal
                    // `atr·lat/umbral_de_pánico`; ahora la MISMA función.
                    let fee_rt_mgmt = risk_engine::tp_sl::roundtrip_friction(
                        self.reality.taker_fee(),
                        self.arena
                            .config
                            .base_slippage_floor
                            .load(Ordering::Relaxed)
                            .max(0.00001),
                        atr_pct_live,
                        self.arena
                            .config
                            .latency_penalty_ms
                            .load(Ordering::Relaxed)
                            .max(0.0),
                    );
                    let (fallback_sl, fallback_tp) =
                        quantum_arena::genome::SuperGenotype::friction_floors(
                            fee_rt_mgmt,
                            fallback_sl,
                            fallback_tp,
                        );
                    if pos_tp > 0.0 && pos_sl > 0.0 {
                        if entry > 0.0 {
                            (
                                ((entry - pos_sl) / entry).abs(),
                                ((pos_tp - entry) / entry).abs(),
                            )
                        } else {
                            (fallback_sl, fallback_tp)
                        }
                    } else {
                        (fallback_sl, fallback_tp)
                    }
                };

                // D-464: Arquitectura Integrada de Breakeven & Trailing Ratchet
                let current_max_pnl = pos.max_pnl_pct.load(Ordering::Relaxed);
                if pnl_pct > current_max_pnl {
                    pos.max_pnl_pct.store(pnl_pct, Ordering::Relaxed);
                }
                let peak_pnl = pos.max_pnl_pct.load(Ordering::Relaxed);

                let live_taker_fee = self.reality.taker_fee();

                // D-465, D-472, D-474, D-475 & D-495: Escudo Breakeven Progresivo Calibrado Antiasfixia.
                // Activa cuando el recorrido ya cubre la fricción de ida y
                // vuelta y una fracción espectral del objetivo. S-3
                // (ESPECTRALIZACIÓN): las activaciones de BE y trailing
                // respiran con la persistencia de la escala dominante —
                // tendencial (pers→+1) activa TARDE (deja correr), mean-
                // revert (pers→−1) activa PRONTO (asegura el retroceso).
                // Fracción del TP: BE lerp(0.45,0.65), trail lerp(0.60,0.80);
                // pers=0 ⇒ 0.55/0.70 exactos (comportamiento B3.27).
                //
                // D-727 (DÉCIMA OLA · auditoría integral): LA PROTECCIÓN NO PUEDE
                // ARMARSE POR ENCIMA DEL OBJETIVO. Aquí había dos pisos ABSOLUTOS
                // —62 pb para el breakeven y 72 pb para el trailing— que no
                // dependían del TP ni de la volatilidad. La geometría de entrada
                // fija el objetivo en TP = 5,5·f (fricción): con la fricción de
                // referencia de 10 pb, TP = 0,55 % y el piso de 62 pb quedaba en
                // el 113 % del objetivo — el TP cierra la posición antes de que
                // exista protección alguna, y el trailing era inalcanzable por
                // construcción. Las activaciones son fracciones espectrales del
                // recorrido REAL al objetivo; el suelo es la única magnitud física
                // que justifica mover el stop (que la ganancia cubra la fricción
                // de ida y vuelta, o dos ATR de ruido) y el TECHO es el propio
                // objetivo: nada puede armarse por encima del TP.
                let pers_dom = self
                    .temporal_spectrum
                    .get(coin_id)
                    .map(|spec| spec.persistence_at(tau_trade_ms).clamp(-1.0, 1.0))
                    .unwrap_or(0.0);
                let s_t = (pers_dom + 1.0) * 0.5;
                let be_frac = 0.45 + 0.20 * s_t;
                let trail_frac = 0.60 + 0.20 * s_t;

                let slip_floor = self
                    .arena
                    .config
                    .base_slippage_floor
                    .load(Ordering::Relaxed)
                    .max(0.0001);

                // #544, #548, #555, #559 & #560: Breakeven Físico con Garantía EV >= 0 en Espectro Continuo Multivariante
                // Erradicada la dicotomía discreta (scalping vs swing).
                // A escala rápida (s=0, tau=30s): buffer ágil (7-11 bps) que garantiza ganancia neta post-fees sin redundancia,
                // activándose limpiamente a 12-16 bps (buf + 3.5 bps) para capturar micro-impulsos y blindar los $13 USD.
                // A escala lenta (s=1, tau=12h): buffer amplio (22-35 bps) y activación escalada con el objetivo TP.
                // En todo el continuo s in [0, 1]: interpolación suave lerp(fast, slow, s) sin escalones ni acantilados.
                // VIP0 Binance taker fee = 0.05% (5 bps). Roundtrip taker fee = 10 bps. Slippage floor + taker impact = ~6.0 bps.
                // H0-4 (fuente única): la noción local 1.5·fee+2·slip era
                // una SEGUNDA fricción de roundtrip distinta de la canónica
                // `tp_sl::roundtrip_friction` (XLIV-8). Unificada: la misma
                // función pura del gate, con el fee vivo y latencia 0 en el
                // contexto de gestión (XLIV-8b: ATR/latencia no finitos ⇒
                // latencia 0). El piso 0.00145 se conserva.
                // F1-040 (Ola Ω203): UNA SOLA definición de fricción roundtrip en la gestión de ranura.
                // Invocada con live_taker_fee puro por pierna (no maker+taker sumado) idéntica a la fórmula canónica del gate.
                let roundtrip_friction =
                    risk_engine::tp_sl::roundtrip_friction(live_taker_fee, slip_floor, atr_pct_live, 0.0)
                        .max(0.00145);
                let buf_fast = (roundtrip_friction + 0.00035).clamp(0.00180, 0.00250);
                // El espacio de respiración (breathing room) debe ser proporcional a la volatilidad real ATR(tau):
                let min_breathing_fast = (atr_pct_live * 1.25).max(0.00150);

                let buf_slow = (roundtrip_friction + 0.00060).clamp(0.00200, 0.00300);
                let min_breathing_slow = (atr_pct_live * 1.75).max(0.00250);

                let be_buffer = (1.0 - temporal_s) * buf_fast + temporal_s * buf_slow;
                // CL-19: activaciones como fracción del TP REAL, con el piso
                // físico debajo y el objetivo como techo (D-727, S-3).
                let (be_activation, trail_activation_pnl) = activaciones_de_proteccion(
                    tp,
                    be_frac,
                    trail_frac,
                    temporal_s,
                    buf_fast + min_breathing_fast,
                    buf_slow + min_breathing_slow,
                    min_breathing_fast,
                );

                let be_triggered = peak_pnl >= be_activation;
                let be_stop = if is_long {
                    entry * (1.0 + be_buffer)
                } else {
                    entry * (1.0 - be_buffer)
                };

                // COTA INVIOLABLE ANTI-TRAMPA RETROACTIVA (#564):
                // be_stop SOLO se arma si el precio actual de mercado está EN GANANCIA por delante de be_stop.
                // Si el mercado ya retrocedió por detrás de be_stop, NO se arma retroactivamente para evitar una salida inmediata a peor precio.
                let price_ahead_of_be = if is_long {
                    mid_price > be_stop
                } else {
                    mid_price < be_stop
                };

                if be_triggered && price_ahead_of_be {
                    let cur_stop = pos.trail_stop.load(Ordering::Relaxed);
                    if is_long {
                        if cur_stop == 0.0 || be_stop > cur_stop {
                            pos.trail_stop.store(be_stop, Ordering::Relaxed);
                        }
                    } else {
                        if cur_stop == 0.0 || be_stop < cur_stop {
                            pos.trail_stop.store(be_stop, Ordering::Relaxed);
                        }
                    }
                }

                // 2. Trailing Stop Ratchet Espectral Continuo (#559, #560, #584)
                // Se activa en cuanto Breakeven está asegurado y el trade expande hacia TP:
                // (activación calculada arriba por `activaciones_de_proteccion`)
                let trail_active = be_triggered && peak_pnl >= trail_activation_pnl;

                let mut force_close_trail = false;

                if trail_active {
                    let (trail_atr_mult, trail_act, trail_step, trail_max) =
                        self.arena.config.trail_params_at_tau(tau_trade_ms);

                    // CL-34: la escalera mide en la dispersión del horizonte.
                    let escala_trailing = escala_del_trailing(
                        atr_pct_live,
                        entry,
                        tau_trade_ms,
                        coin.hurst_exponent.load(Ordering::Relaxed),
                    );
                    let trail_res = crate::trailing::evaluate_quantum_trailing_with_fee(
                        side_int,
                        entry,
                        mid_price,
                        escala_trailing,
                        pos.trailing_phase.load(Ordering::Relaxed) as i32,
                        pos.mfe_atr.load(Ordering::Relaxed),
                        peak_pnl,
                        pos.trail_stop.load(Ordering::Relaxed),
                        trail_atr_mult,
                        trail_act,
                        trail_step,
                        trail_max,
                        trail_atr_mult,
                        live_taker_fee,
                        tp, // B3.27 — escalera relativa al TP
                        // S-2 / #560: persistencia continua de la longitud de onda tau_trade_ms
                        self.temporal_spectrum
                            .get(coin_id)
                            .map(|spec| {
                                spec.persistence_at(tau_trade_ms).clamp(-1.0, 1.0)
                            })
                            .unwrap_or(0.0),
                    );

                    let sl_floor = if is_long {
                        entry * (1.0 - sl)
                    } else {
                        entry * (1.0 + sl)
                    };
                    let safe_stop = if is_long {
                        trail_res.stop_price.max(sl_floor).max(be_stop)
                    } else {
                        if trail_res.stop_price > 0.0 {
                            trail_res.stop_price.min(sl_floor).min(be_stop)
                        } else {
                            be_stop
                        }
                    };

                    let current_stored = pos.trail_stop.load(Ordering::Relaxed);
                    let final_stop = if is_long {
                        if current_stored > 0.0 {
                            safe_stop.max(current_stored).max(be_stop)
                        } else {
                            safe_stop.max(be_stop)
                        }
                    } else {
                        if current_stored > 0.0 {
                            safe_stop.min(current_stored).min(be_stop)
                        } else {
                            safe_stop.min(be_stop)
                        }
                    };

                    let final_stop_valid = if is_long {
                        final_stop < mid_price
                    } else {
                        final_stop > mid_price
                    };
                    if final_stop_valid {
                        pos.trail_stop.store(final_stop, Ordering::Relaxed);
                        pos.trailing_phase
                            .store(trail_res.new_phase as u8, Ordering::Relaxed);
                        pos.mfe_atr.store(trail_res.mfe_atr, Ordering::Relaxed);
                    }
                    force_close_trail = trail_res.force_close;
                }

                // 3. Verificación Universal de Stop Ejecutado (Breakeven / Trailing)
                let active_trail_stop = pos.trail_stop.load(Ordering::Relaxed);
                let trail_hit = if active_trail_stop > 0.0 {
                    (is_long && mid_price <= active_trail_stop)
                        || (!is_long && mid_price >= active_trail_stop)
                } else {
                    false
                };

                let macro_t = self.feature_engines[coin_id].get_macro_trend();
                // D-455: Inversión de tendencia genuina (45 bps de pendiente EMA) en escala macro
                let trend_reversed =
                    (is_long && macro_t < -0.0045) || (!is_long && macro_t > 0.0045);

                // D-492: Dynamic Adverse Order Flow Stop Cutting (Toxic Flow Cutoff)
                let micro_t = self.feature_engines[coin_id].get_micro_trend();
                let ema_ofi = self.feature_engines[coin_id].ofi_model.ema_ofi;
                let cur_vpin = self.feature_engines[coin_id].cvpin.current_vpin();

                let ofi_adverse = (is_long && (ofi_value < -0.25 || ema_ofi < -0.20))
                    || (!is_long && (ofi_value > 0.25 || ema_ofi > 0.20));
                let trend_adverse = (is_long && micro_t < -0.00045)
                    || (!is_long && micro_t > 0.00045);

                // D-492 / #548 / F1-039 / F1-040: toxic_cut_sl relativo al SL y a la fricción roundtrip canónica
                // Corta pérdidas tempranamente ante toxicidad de libro confirmada (VPIN > 0.70 p80 y OFI adverso).
                let toxic_cut_sl = (sl * 0.75).max(roundtrip_friction * 1.5);
                let vpin_toxic = 0.70;
                let toxic_flow_exit = pnl_pct <= -toxic_cut_sl && cur_vpin > vpin_toxic && ofi_adverse;

                // F1-039 & F1-040: Alpha Decay y Peak Harvest Continuo Multivariante
                // Temporizadores estrictamente continuos y homogéneos en tau_trade_ms, erradicando los
                // suelos artificiales (12m/8m/30m/1h/2h) que congelaban la banda rápida (tau = 30s) en trades rotos.
                let harvest_age_ms =
                    acotar_continuo(tau_trade_ms * 8.0, tau_trade_ms, 86_400_000.0) as u64;
                let roundtrip_taker_friction = roundtrip_friction;
                // Garantía de ganancia neta sustancial en cosechas: al menos 70% del SL o 2.5x la fricción total
                let net_profit_min = (sl * 0.70).max(roundtrip_taker_friction * 2.5).max(0.00280);
                let peak_harvest_thresh = (net_profit_min * 1.15).max(tp * 0.40);
                let min_stagnant_ms = acotar_continuo(
                    tau_trade_ms * (5.0 + 3.0 * temporal_s),
                    tau_trade_ms * 2.0,
                    86_400_000.0,
                ) as u64;
                let hard_stagnant_ms = acotar_continuo(
                    tau_trade_ms * (10.0 + 6.0 * temporal_s),
                    tau_trade_ms * 4.0,
                    86_400_000.0,
                ) as u64;
                let absolute_trade_life_ms = acotar_continuo(
                    tau_trade_ms * (20.0 + 10.0 * temporal_s),
                    tau_trade_ms * 8.0,
                    86_400_000.0,
                ) as u64;

                let spec_alive = self.temporal_spectrum.get(coin_id).map(|spec| {
                    let sig = spec.signal_at(tau_trade_ms);
                    let sig_aligned = if is_long { sig >= -0.25 } else { sig <= 0.25 };
                    let fused_aligned = if is_long { spec.fused_score >= -0.15 } else { spec.fused_score <= 0.15 };
                    sig_aligned || fused_aligned
                }).unwrap_or(false);

                let mut is_peak_harvest = false;
                let alpha_decay_exit = if event_time_ms > 0 {
                    let peak_harvest_decay = position_age_ms > harvest_age_ms
                        && peak_pnl >= peak_harvest_thresh
                        && pnl_pct >= net_profit_min
                        && pnl_pct <= (peak_pnl * 0.80).max(net_profit_min);

                    if peak_harvest_decay {
                        is_peak_harvest = true;
                    }

                    // NUNCA liquidar un trade por fluctuación normal de spread (-2 bps).
                    // Solo cerrar si la tesis direccional se rompió con significancia estadística (> 50% del SL con flujo y microtendencia en contra)
                    // o si superó su tiempo de vida con pérdida y pérdida de coherencia espectral.
                    let time_stagnant_decay = if position_age_ms > min_stagnant_ms {
                        let ema_ofi_adverse = (is_long && ema_ofi < -0.20) || (!is_long && ema_ofi > 0.20);
                        let thesis_broken = pnl_pct < -sl * 0.85 && ema_ofi_adverse && trend_adverse;
                        let time_expired = position_age_ms > hard_stagnant_ms && pnl_pct < -sl * 0.75 && !spec_alive;
                        let absolute_expired = position_age_ms > absolute_trade_life_ms && pnl_pct < -roundtrip_friction && !spec_alive;

                        thesis_broken || time_expired || absolute_expired
                    } else {
                        false
                    };

                    peak_harvest_decay || time_stagnant_decay
                } else {
                    false
                };

                // F1-039 / D-649, #548 & #560: Timeout y Zombi adaptativo continuo proporcional a tau_trade_ms
                let dynamic_zombie_debounce_ms = acotar_continuo(
                    tau_trade_ms * (20.0 + 10.0 * temporal_s),
                    tau_trade_ms * 6.0,
                    86_400_000.0,
                ) as u64;
                let dynamic_hard_timeout_ms = acotar_continuo(
                    tau_trade_ms * (40.0 + 20.0 * temporal_s),
                    tau_trade_ms * 12.0,
                    86_400_000.0,
                ) as u64;
                let absolute_expiry_ms = acotar_continuo(
                    tau_trade_ms * (60.0 + 30.0 * temporal_s),
                    tau_trade_ms * 18.0,
                    86_400_000.0,
                ) as u64;
                let z_loss_hard = (sl * 0.90).max(roundtrip_friction * 1.5);
                let z_loss_trend = (sl * 0.80).max(roundtrip_friction * 1.5);

                let expired_by_age =
                    event_time_ms > 0 && position_age_ms > absolute_expiry_ms && pnl_pct <= -z_loss_hard && !spec_alive;
                let hard_timeout = position_age_ms > dynamic_hard_timeout_ms && pnl_pct <= -z_loss_hard && !spec_alive;
                let is_zombie = expired_by_age
                    || (event_time_ms > 0
                        && position_age_ms > dynamic_zombie_debounce_ms
                        && ((trend_reversed && pnl_pct <= -z_loss_trend) || hard_timeout));

                let tp_traded_through = !self.objetivo_paciente
                    && if is_long {
                        bid >= entry * (1.0 + tp)
                    } else {
                        ask <= entry * (1.0 - tp)
                    };

                if tp_traded_through
                    || pnl_pct <= -sl
                    || trail_hit
                    || force_close_trail
                    || alpha_decay_exit
                    || is_zombie
                    || toxic_flow_exit
                {
                    let sl_price = if is_long {
                        entry * (1.0 - sl)
                    } else {
                        entry * (1.0 + sl)
                    };
                    let tp_price = if is_long {
                        entry * (1.0 + tp)
                    } else {
                        entry * (1.0 - tp)
                    };

                    let mut exit_price = mid_price;
                    if is_long {
                        if pnl_pct <= -sl {
                            exit_price = exit_price.min(sl_price);
                        }
                        if trail_hit {
                            // D-120: Erradicar lookahead bias: el precio de salida es el precio de mercado real
                            exit_price = mid_price;
                        }
                        if pnl_pct >= tp {
                            exit_price = tp_price;
                        }
                    } else {
                        if pnl_pct <= -sl {
                            exit_price = exit_price.max(sl_price);
                        }
                        if trail_hit {
                            // D-120: Erradicar lookahead bias: el precio de salida es el precio de mercado real
                            exit_price = mid_price;
                        }
                        if pnl_pct >= tp {
                            exit_price = tp_price;
                        }
                    }

                    // N-02 — FÍSICA DE SALIDA CONECTADA: calculate_exit
                    // modela maker (precio límite exacto) vs taker (cruce
                    // adverso del book + latency-slippage + floor del genoma).
                    // El TP con trade-through califica como maker; el resto
                    // (SL, trailing, zombie, timeout) son taker. Antes: TODO
                    // exit llenaba a precio perfecto — asimetría que inflaba
                    // el edge de scalps con TP estrecho.
                    let exit_is_maker = pnl_pct >= tp;
                    let exit_nominal = qty * exit_price;
                    let (phys_exit_price, _) = self.reality.calculate_exit(
                        exit_price,
                        is_long,
                        exit_nominal,
                        exit_is_maker,
                        atr_pct, // fracción (N-01)
                        self.arena
                            .config
                            .base_slippage_floor
                            .load(Ordering::Relaxed)
                            .max(0.00001),
                        // XLVI·B (cierre DIV-2): misma cola lognormal que la
                        // entrada — el SL/trailing taker también cruza el libro
                        // un RTT después de la decisión.
                        risk_engine::tp_sl::sample_latency_lognormal_ms(
                            self.arena
                                .config
                                .latency_penalty_ms
                                .load(Ordering::Relaxed)
                                .max(0.0),
                            risk_engine::tp_sl::latency_seed(event_time_ms, coin_id),
                        ),
                    );
                    if phys_exit_price > 0.0 {
                        exit_price = phys_exit_price;
                    }

                    let gross_pnl = if is_long {
                        (exit_price - entry) * qty
                    } else {
                        (entry - exit_price) * qty
                    };

                    let (reason_code, reason) = if tp_traded_through {
                        (1u8, "TP")
                    } else if pnl_pct <= -sl {
                        (2u8, "SL")
                    } else if trail_hit {
                        (3u8, "TRAIL_HIT")
                    } else if force_close_trail {
                        (4u8, "FORCE_TRAIL")
                    } else if is_zombie {
                        // B3.19 — writer de zombie_promotions (auditoría: el
                        // contador existía y /api/state lo leía, pero NADIE
                        // lo escribía — zombie_count siempre 0). U-1: métrica
                        // unificada (el slot gemelo scalp ya no existe).
                        coin.metrics
                            .zombie_promotions
                            .fetch_add(1, Ordering::Relaxed);
                        (5u8, "ZOMBIE")
                    } else if toxic_flow_exit {
                        (6u8, "TOXIC_FLOW")
                    } else if is_peak_harvest {
                        (8u8, "PEAK_HARVEST")
                    } else {
                        (7u8, "ALPHA_DECAY")
                    };

                    if self.trazas_diagnosticas && self.diag_close_total < 100 {
                        telemetry_server::telemetry_log!(
                            "🚪 [CLOSE TRACE] #{} reason={} pnl_pct={:.4}% peak={:.4}% age={}s gross_pnl=${:.4} exit={:.2} entry={:.2} trail_stop={:.2} mid={:.2} h={:?} ts={}",
                            self.diag_close_total,
                            reason,
                            pnl_pct * 100.0,
                            pos.max_pnl_pct.load(Ordering::Relaxed) * 100.0,
                            position_age_ms / 1000,
                            gross_pnl,
                            exit_price,
                            entry,
                            active_trail_stop,
                            mid_price,
                            pos.horizon(),
                            event_time_ms
                        );
                    }
                    // Use the physics maker/taker rate on the final recorded
                    // notional, including its adverse exit-price movement.
                    let Some(close_fee) = self.reality
                        .commission_for_notional(qty * exit_price, exit_is_maker) else {
                            continue;
                        };

                    let ml_at_entry = pos.ml_prediction.load(Ordering::Relaxed);
                    // D-619: puntuación cruda con la que se abrió (se lee antes de
                    // que `close_with_fee` limpie la posición).
                    let score_at_entry = pos.confidence.load(Ordering::Relaxed);
                    // D-754: el horizonte con el que se dimensiono la posicion
                    // es la base del enfriamiento posterior. Se lee ANTES de
                    // cerrar, mientras el estado de la posicion sigue viva.
                    let tau_de_la_posicion = pos.entry_tau_ms.load(Ordering::Relaxed);
                    // CL-130: el SL PROPIO de la posición (0 si se adoptó del
                    // exchange sin él); `close_with_fee` lo borra.
                    let sl_propio = pos.sl_price.load(Ordering::Relaxed);
                    // CL-115 (T1-04 y T1-05 de la Línea G): qué cierres son
                    // evidencia del freno de la estrategia. Se lee ANTES de
                    // cerrar (la ranura se limpia) y antes de que suba el
                    // recuento: una posición sin TP ni SL propios (adoptada
                    // del exchange) se gestiona con un stop de respaldo y su R
                    // no es medible; una posición de una moneda en fase de
                    // sonda es exploración (D4), no una decisión de la
                    // estrategia.
                    let stop_propio = sl_propio > 0.0 && pos.tp_price.load(Ordering::Relaxed) > 0.0;
                    let era_sonda = risk_engine::sonda::en_fase_de_sonda(&self.arena, coin_id);
                    let (closed_side, closed_entry, closed_qty, margin_used, entry_fee_paid) = pos.close_with_fee();
                    // CL-45b: lo cerrado manda (un llenado parcial confirmado
                    // en paralelo pudo reescalar la ranura tras la lectura).
                    let (gross_pnl, close_fee, qty) =
                        escalar_a_lo_cerrado(gross_pnl, close_fee, qty, closed_qty);
                    // Consume even when economic eligibility later rejects this
                    // close. A subsequent adopted/reopened position must not
                    // inherit the previous occupant's learning evidence.
                    let council_evidence = self.council_entry_evidence
                        .get_mut(coin_id).and_then(|slots| slots.get_mut(slot_idx))
                        .and_then(Option::take)
                        .filter(|e| e.symbol == sym && e.generation == position_generation
                            && e.is_long == is_long && closed_side == is_long
                            && closed_entry == entry && closed_qty == qty && closed_qty > 0.0
                            && pos.generation.load(Ordering::Acquire) == position_generation.wrapping_add(1));
                    let learning_evidence = self.entry_learning_evidence
                        .get_mut(coin_id).and_then(|slots| slots.get_mut(slot_idx))
                        .and_then(Option::take)
                        .filter(|e| e.symbol == sym && e.generation == position_generation
                            && e.is_long == is_long && closed_side == is_long
                            && e.decision_time_ms == entry_time && event_time_ms >= e.decision_time_ms
                            && closed_entry == entry && closed_qty == qty && closed_qty > 0.0
                            && pos.generation.load(Ordering::Acquire) == position_generation.wrapping_add(1));
                    let medida_de_entrada = self.medida_de_entrada
                        .get_mut(coin_id).and_then(|slots| slots.get_mut(slot_idx))
                        .and_then(Option::take)
                        .filter(|m| m.generation == position_generation
                            && m.is_long == is_long && closed_side == is_long
                            && pos.generation.load(Ordering::Acquire) == position_generation.wrapping_add(1));


                    // B3.14 — ¿la entrada EXISTIÓ en el exchange? La
                    // posición local nace ANTES de la ejecución asíncrona;
                    // si la entrada fue vetada/rechazada y aun así el ciclo
                    // del core la cerró, el PnL es PAPEL y NO contabiliza
                    // (caso KOMA: +$36 con WR 1.0 jamás operados). El swap
                    // consume la confirmación; el host lee
                    // last_close_confirmed para su propia contabilidad.
                    let was_exchange_confirmed =
                        pos.exchange_confirmed.swap(false, Ordering::Relaxed);
                    pos.last_close_confirmed
                        .store(was_exchange_confirmed, Ordering::Relaxed);

                    // La decisión del núcleo no certifica un fill. Los reales los publica el stream.
                    if closed_qty > 0.0
                        && (!was_exchange_confirmed
                            || self.outcome_context
                                == outcome_context::OutcomeContext::IsolatedSimulation)
                    {
                        let id = match &self.cierres_de_prueba {
                            Some(pruebas) => pruebas.admitir(event_time_ms, sym, closed_entry),
                            None => self.trazas_diagnosticas.then_some(self.diag_close_total),
                        };
                        if let Some(id) = id {
                            telemetry_server::telemetry_log!(
                                "DEMO_TEL event=TRADE_CLOSE ts={} close_id={} symbol={} slot={} dir={} entry_price={:.6} exit_price={:.6} gross_pnl={:.6} reason={} origen=PRUEBA",
                                event_time_ms,
                                id,
                                sym,
                                slot_idx,
                                if is_long { "LONG" } else { "SHORT" },
                                closed_entry,
                                exit_price,
                                gross_pnl,
                                reason
                            );
                        }
                    }

                    let net_realized_pnl = gross_pnl - close_fee;
                    let net_trade_pnl = net_realized_pnl - entry_fee_paid;
                    self.local_close_accounting[coin_id] = Some((
                        close_accounting::LocalCloseAccounting {
                            event_time_ms,
                            quantity: qty,
                            entry_price: closed_entry,
                            exit_price,
                            gross_pnl,
                            entry_fee: entry_fee_paid,
                            exit_fee: close_fee,
                        },
                        quantum_arena::dimensionable::ClaveReserva {
                            coin_id,
                            slot: slot_idx,
                            generation: position_generation,
                        },
                    ));

                    // D-731: la rama `else` ponía el acumulador GLOBAL a cero
                    // —borrando el margen de las demás monedas— cuando el
                    // acumulado era menor que el margen de esta posición, que es
                    // justo el síntoma de una carrera previa. Resta atómica
                    // acotada en cero, sin tocar lo ajeno.
                    let _ = self.arena.used_margin.fetch_update(
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                        |v| Some((v - margin_used).max(0.0)),
                    );

                    // XXIX / FMT-225: a local close remains a defensive proposal
                    // for the host, not evidence that an unconfirmed entry earned
                    // money. Simulation has its own arena and may learn locally.
                    // Reservation settlement and exit-fill attribution remain
                    // separate contracts; this gate does not certify them.
                    if !self.outcome_context.permits_local_learning(was_exchange_confirmed) {
                        self.diag_unverified_close_total += 1;
                        // D147 (EN SOMBRA): el neto se acumula en la cohorte
                        // del EV ex ante con que abrió la posición.
                        let ev_cierre = pos.ev_ex_ante.load(Ordering::Relaxed);
                        if ev_cierre.is_nan() {
                            self.d147_ev_neto_sin += net_trade_pnl;
                            self.d147_ev_cierres_sin += 1;
                        } else if ev_cierre > 0.0 {
                            self.d147_ev_neto_pos += net_trade_pnl;
                            self.d147_ev_cierres_pos += 1;
                        } else {
                            self.d147_ev_neto_neg += net_trade_pnl;
                            self.d147_ev_cierres_neg += 1;
                        }
                        regg!(self, "d147_ev_neto_pos", self.d147_ev_neto_pos);
                        regg!(self, "d147_ev_neto_neg", self.d147_ev_neto_neg);
                        regg!(self, "d147_ev_neto_sin", self.d147_ev_neto_sin);
                        // D149 (EN SOMBRA): el neto del cierre queda en la
                        // ranura para el diario por operación, atado a la
                        // generación que cerró.
                        pos.ultimo_pnl_neto.store(net_trade_pnl, Ordering::Relaxed);
                        pos.ultimo_pnl_gen
                            .store(position_generation, Ordering::Relaxed);
                        closed_order = Some((is_long, net_trade_pnl, qty));
                        break; // stop slot scan, NOT downstream market analytics
                    }
                    let publish_estimate = self.outcome_context
                        .permits_shared_estimate_outputs(was_exchange_confirmed);

                    // FASE 23 / F-014 / C-07 (INFORME DECIMOCUARTO): métricas
                    // continuas unificadas — el PnL se escribe SOLO en
                    // coin.metrics (fuente única de verdad). Las escrituras
                    // gemelas a coin.scalp/coin.swing contaban cada trade TRES
                    // veces y hacían mentir el comentario F-014 de arriba;
                    // quedan en 0 (los readers D-441 de telemetría ya caen al
                    // fallback contra coin.metrics cuando scalp == 0).
                    // Simulation metrics stay inside their own arena. In the
                    // exchange context, the eligibility gate above has passed;
                    // an entry-confirmed estimate is still not exit settlement.
                    if was_exchange_confirmed
                        || self.outcome_context == outcome_context::OutcomeContext::IsolatedSimulation
                    {
                        // D-739 (DÉCIMA OLA · auditoría integral): el MISMO PnL se
                        // escribía en las tres celdas —`metrics`, `scalp` y
                        // `swing`—, de modo que una operación de +1,00 USD
                        // producía 1,00 en cada una: los consumidores que suman
                        // las dos piernas (el panel, el bus mmap, el simulador
                        // multiactivo) veían el DOBLE del PnL real, y el desglose
                        // por horizonte era ficción — dos motores con idéntico
                        // resultado donde sólo hubo una operación. El motor es
                        // continuo: la única celda es `metrics`, como ya declaraba
                        // el comentario de F-014 unas líneas más abajo.
                        coin.metrics
                            .pnl_realized
                            .fetch_add(net_trade_pnl, Ordering::Relaxed);
                    }

                    self.feature_engines[coin_id].last_exit_fastband_tick =
                        self.feature_engines[coin_id].tick_count;
                    // D-754: los dos relojes del enfriamiento - CUANDO se
                    // cerro (en ms de evento, no en cuenta de ticks) y CON QUE
                    // horizonte se habia dimensionado.
                    self.feature_engines[coin_id].last_exit_fastband_ms = event_time_ms;
                    if tau_de_la_posicion > 0 {
                        self.feature_engines[coin_id].tau_ultimo_cierre_ms = tau_de_la_posicion;
                    }
                    // CL-5: la racha la lleva SÓLO `record_trade_outcome`.
                    // Aquí se incrementaba antes con otra definición de
                    // pérdida (neto ≤ 0): una pérdida direccional contaba
                    // DOS veces y una pérdida por debajo del umbral
                    // direccional se sumaba para borrarse a continuación.
                    let is_directional_loss = net_trade_pnl < 0.0 && pnl_pct <= -0.0005;
                    let cur_tick = self.feature_engines[coin_id].tick_count;
                    self.feature_engines[coin_id].record_trade_outcome(
                        tau_trade_ms,
                        is_directional_loss,
                        is_long,
                        cur_tick,
                        event_time_ms,
                    );

                    // CAPITAL-UNICO V4G (INV-A): con el dimensionable derivado
                    // (arena vivo del host) el PnL de un cierre llega con el
                    // saldo del exchange, no se suma aqui. Sin activar, igual.
                    // V4H (INV-G): una perdida local de una posicion que existio en el
                    // exchange resta en el acto (debito estimado del libro) hasta que la
                    // reemplacen los fills de cierre; una ganancia no suma.
                    if !self.arena.config.dimensionable_derivado.load(Ordering::Acquire) {
                        self.arena
                            .unified_capital
                            .fetch_add(net_realized_pnl, Ordering::Relaxed);
                    } else if was_exchange_confirmed && net_realized_pnl < 0.0 {
                        // V4I (precision 1 de Qoder): solo una posicion ejecutada con cantidad
                        // mayor que cero deja un debito estimado.
                        if qty.is_finite() && qty > 0.0 {
                        self.arena
                            .config
                            .entry_publication_gate
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .debito_cierre_local(
                                &self.arena,
                                quantum_arena::dimensionable::ClaveReserva {
                                    coin_id,
                                    slot: slot_idx,
                                    generation: position_generation,
                                },
                                -net_realized_pnl,
                            );
                        }
                    }

                    let is_win = net_trade_pnl > 0.0;

                    // CONEXION EPIGENETICA MULTIVARIANTE ESPECTRAL (Fase 26 / Auto-Adaptacion Viva):
                    // 1. Adaptacion continua celular a nivel de moneda (epigenetic_bias y epigenetic_threshold_modifier):
                    // XLIV-11: el sesgo (tamano) y el umbral (gate de confianza)
                    // aprenden del retorno NETO. Con el movimiento bruto del mid,
                    // un cierre que ganaba menos que las comisiones contaba como
                    // victoria: bajaba la exigencia y subia el tamano tras un
                    // perdedor neto (comisiones medidas ~109 % del PnL bruto).
                    let pnl_epigenetico =
                        retorno_neto_pct(net_trade_pnl, entry * qty).unwrap_or(pnl_pct);

                    // P-A (Ola 23): el cierre alimenta el estimador Cramér–
                    // Lundberg (retorno neto por nocional). OBSERVACIÓN pura:
                    // R y el margen de la cota ψ ≤ e^{−R·m} se publican al
                    // registro por moneda — el consumo de sizing es decisión
                    // del consejo con T-1 propio. Sin deriva positiva no hay
                    // R (la cota no significa nada sin edge medido). MG02:
                    // publicar también None retira R/margen anteriores y
                    // enmascara el fallback global, sin cambiar ln(20)/R.
                    if let Some(est) = self.lundberg_siniestros.get_mut(coin_id) {
                        estado_aprendido::observar_siniestro(
                            est,
                            &self.arena.registry,
                            coin_id,
                            pnl_epigenetico,
                        );
                    }

                    // LG-22 (Línea G, cableado GLM 121): el cierre alimenta
                    // el detector e-CUSUM de pérdida de ventaja POR MONEDA.
                    // r = R neta del cierre (PnL neto / riesgo al stop);
                    // r_max = (TP − fricción)/SL de ESA orden (la mayor R
                    // conocida al abrir, λ predecible — contrato de Claude).
                    // Al alarmar: sembrar el bias (×0.5) — el tamaño se
                    // encoge vía LH-04/streak-118 y el OU lo relaja si la
                    // fuente recupera (no absorbente) — y reiniciar.
                    let lg22_sembrar = {
                        let riesgo_al_stop = (sl * entry * qty).max(1e-12);
                        // F1-040 (Ola Ω203): Unificación a la fricción roundtrip canónica para r_max del e-CUSUM
                        let friccion_rt = roundtrip_friction;
                        let r_max = ((tp - friccion_rt).max(1e-9)) / sl.max(1e-9);
                        let r_neta = net_trade_pnl / riesgo_al_stop;
                        let arl = lg22_arl_valido(self.arena.config.lg22_arl.load(Ordering::Relaxed));
                        let mut alarma_lg22 = false;
                        if let Some(det) = self.lg22_detectores.get_mut(coin_id) {
                            // LG-27b: sólo cierres con la geometría FIJADA AL
                            // ABRIR (SL propio). Una posición adoptada del
                            // exchange llega con SL 0 y su (tp, sl) se rehace al
                            // cerrar: λ dejaría de ser predecible. Mismo
                            // criterio que CL-130.
                            if sl_propio > 0.0 {
                                det.observar(r_neta, r_max);
                            }
                            alarma_lg22 = det.alarma(arl);
                            regc!(self, coin_id, "lg22_estadistico", det.estadistico());
                            regc!(self, coin_id, "lg22_cierres", det.cierres_totales as f64);
                            if alarma_lg22 {
                                det.reiniciar();
                            }
                        }
                        regc!(
                            self,
                            coin_id,
                            "lg22_alarma",
                            if alarma_lg22 { 1.0 } else { 0.0 }
                        );
                        alarma_lg22
                    };

                    coin.apply_spectral_epigenetic_feedback_with_time(
                        pnl_epigenetico,
                        position_age_ms,
                        tau_trade_ms,
                        event_time_ms,
                    );
                    if lg22_sembrar {
                        // Sembrar el bias: la pausa de régimen reutiliza el
                        // mecanismo OU que LH-04/streak-118 ya consumen —
                        // encoge el tamaño, no mata la fuente. LG-22b: se
                        // siembra DESPUÉS de la realimentación del cierre,
                        // sobre el sesgo ya avanzado a este instante; antes se
                        // sembraba sobre el valor con la marca del cierre
                        // anterior y la relajación OU lo devolvía hacia 1
                        // durante el hueco (≈ 0,78 con cierres cada 60 min).
                        // El suelo es el de los lectores (0,5).
                        let bias = coin.epigenetic_bias.load(Ordering::Relaxed);
                        coin.epigenetic_bias
                            .store((bias * 0.5).clamp(0.50, 2.00), Ordering::Relaxed);
                    }

                    // 2. Adaptacion continua tensorial de las 32 escalas espectrales en el espacio de Hilbert:
                    if let Some(spec) = self.temporal_spectrum.get_mut(coin_id) {
                        // F3.2-06 / F1-080: Solo aprender si la posición nació con un horizonte de decisión válido.
                        // Posiciones adoptadas sin tau o con entry_tau_ms = 0 no contaminan la ganancia de escalas.
                        if tau_de_la_posicion > 0 {
                            spec.apply_epigenetic_outcome(tau_trade_ms, is_win, pnl_pct);
                            // MG05: el feedback recalcula la dominante; retirar
                            // el IC anterior antes de una posible nueva admisión.
                            evidence_publication::publicar_coherencia_cached(
                                &self.arena.registry,
                                &self.espectral_ma,
                                coin_id,
                                spec.dominant_tau_ms,
                                &mut self.reg_caches,
                            );
                        }
                    }

                    // 3. Grade only opinions frozen at this position's opening.
                    // Adopted/unbound positions still close defensively but
                    // cannot train a model from another event's recent cache.
                    if let Some(evidence) = learning_evidence.as_ref() {
                        if let Some(subio) = direccion_realizada(is_long, pnl_pct) {
                            let selected = self.ensembles.get_mut(coin_id).unwrap_or(&mut self.ensemble);
                            selected.update_with_trade_snapshot(evidence.model_predictions, subio, pnl_pct);
                        }
                    }

                    // D-752 - ATRIBUCION DEL RESULTADO A QUIEN LO ORIGINO.
                    // La rama que abrio esta posicion aprende de su propio cierre.
                    if let Some(rama) = learning_evidence.as_ref().and_then(|e| e.branch) {
                        if rama < N_RAMAS {
                            self.rama_registro[coin_id][rama].observar(is_win);
                        }
                    }
                    // D-752 - Y EL BOSQUE APRENDE DE SU PROPIO VOTO.
                    // XLIV-9: no con el signo del PnL NETO (un largo que subia
                    // menos que las comisiones contaba como bajada y el voto
                    // CONTRARIO puntuaba como acierto: el freno se armaba por
                    // la friccion). XLIV-9c: tampoco con el signo terminal del
                    // mid, sino con la ETIQUETA DE BARRERA con la que se
                    // entrena (primer toque TP/SL del largo; el resto de
                    // salidas serian timeouts descartados).
                    if let Some(predijo_subida) = learning_evidence.as_ref().and_then(|e| e.forest_vote) {
                        if let Some(etiqueta) = etiqueta_barrera(is_long, reason_code) {
                            self.bosque_registro[coin_id].observar(predijo_subida == etiqueta);
                        }
                    }


                    // MMAP TELEMETRY BUS — PRODUCTOR CONECTADO (el feedback
                    // de autoevolución estaba muerto: el daemon leía un bus
                    // que nadie escribía). Cada cierre emite predicción-vs-
                    // realidad para el Shadow Forest del online_daemon.
                    // XXIX: isolated evaluators must never publish on this live
                    // bus. Legacy live estimates still need settlement provenance.
                    if publish_estimate {
                        let cap_pct = if entry > 0.0 {
                            net_trade_pnl / (entry * qty).max(1e-8)
                        } else {
                            0.0
                        };
                        let obi_val = self.feature_engines[coin_id].obi_accel.prev_obi;
                        let hurst_val = self.feature_engines[coin_id].hurst_macro as f64;
                        storage_engine::mmap_bus::write_prediction_vs_reality_ext(
                            ml_at_entry,
                            is_long,
                            cap_pct,
                            atr_pct,
                            obi_val,
                            hurst_val,
                        );

                        // F1-004: Extraer rasgos causales fotografiados en la APERTURA y registrar el trade cerrado
                        // en CoinArena para el aprendizaje sin fuga temporal del Shadow Forest.
                        if let Some(entry_feats) = pos.take_entry_shadow_features() {
                            let record = quantum_arena::state::ClosedTradeRecord {
                                is_long,
                                net_pnl_pct: cap_pct,
                                entry_shadow_features: entry_feats,
                                close_ts_ms: event_time_ms,
                                generation: pos.generation.load(Ordering::Acquire),
                            };
                            self.arena.coins[coin_id].record_closed_trade(record);
                        }
                    }
                    self.diag_close_wins += is_win as u64;
                    self.diag_close_total += 1;
                    self.diag_notional_sum += qty * exit_price;
                    self.diag_notional_max = self.diag_notional_max.max(qty * exit_price);
                    self.diag_pnl_sum += net_trade_pnl;

                    // OLA Ω120 / Ω152: Registrar fill en AuditorInterno independiente (El Anti-Sistema)
                    // y calcular la discrepancia real vs interna para alimentar el registro omnisciente.
                    // F1-006 (Ola Ω152): Pasar la comisión real `entry_fee_paid + close_fee` y `gross_pnl`
                    // para evitar descontar las comisiones dos veces en el verificador de resultados.
                    let fill_record = audit_engine::auditor_interno::ExchangeFillRecord {
                        timestamp_ns: event_time_ms.saturating_mul(1_000_000),
                        symbol_id: coin_id as u16,
                        is_buyer: !is_long,
                        price: exit_price,
                        qty,
                        fee_usd: entry_fee_paid + close_fee,
                        realized_pnl: gross_pnl,
                        is_closed_position: true,
                    };
                    self.auditor_interno.record_fill(fill_record);

                    let internal_wr = if self.diag_close_total > 0 {
                        self.diag_close_wins as f64 / self.diag_close_total as f64
                    } else {
                        0.0
                    };
                    self.publicar_discrepancia_auditor(coin_id, internal_wr);

                    // SOL (2026-10-19, censo C-F7b §3-2): SOMBRAS del auditor.
                    // Telemetría pura (ninguna decisión las lee hoy): la pata
                    // de win rate con su error estándar por bloques y la
                    // fricción real menos modelada, ambas sólo con evidencia
                    // independiente suficiente y estabilidad en dos mitades.
                    self.publicar_sombras_auditor(coin_id, internal_wr);

                    if ml_at_entry > 0.0 {
                        // K-26 (Ola Ω76 / D-676): la posición guarda `ml_prob` crudo (P(subida)).
                        // La convención del calibrador es la probabilidad direccional de éxito P(win).
                        // Se proyecta mediante `p_win_directional(is_long, ml_at_entry, ml_model_base)`.
                        let ml_model_base = {
                            let reg_base = regr_cso!(self, coin_id, "ml_model_base", f64::NAN);
                            if reg_base.is_finite() && reg_base > 0.05 && reg_base < 0.95 {
                                reg_base
                            } else {
                                crate::ml_inference::NanoForest::get_global_suffixed(&sym, "_MOTOR")
                                    .map(|f| f.base_prob())
                                    .unwrap_or(0.5)
                                    .clamp(0.05, 0.95)
                            }
                        };
                        let p_win_at_entry = crate::calibration::p_win_directional(is_long, ml_at_entry, ml_model_base);
                        let ym_action = self.yang_mills_engine.current_metrics().action_density;
                        if coin_id < self.conformal_by_coin.len() {
                            self.conformal_by_coin[coin_id].update_with_gauge(p_win_at_entry, is_win, ym_action);
                        } else {
                            self.conformal.update_with_gauge(p_win_at_entry, is_win, ym_action);
                        }
                    }
                    // D-619: el calibrador aprende de la puntuación CRUDA y del
                    // resultado neto de comisiones. Se actualizan SIEMPRE el calibrador
                    // específico de la moneda (para sesgos locales) Y el calibrador global
                    // (para transferencia de aprendizaje cross-asset).
                    // Ola XLIV: con su instante de evento, para el olvido por
                    // tiempo de `calibrate_at` (ver calibration.rs).
                    // CL-108: por `alimentar_calibradores`, que además anota
                    // la observación para restaurarlos tras un reinicio.
                    if score_at_entry > 0.0 {
                        estado_aprendido::alimentar(
                            &mut self.calibrator_by_coin,
                            &mut self.registro_calibrador,
                            &mut self.confidence_calibrator,
                            &mut self.registro_calibrador_global,
                            (coin_id, score_at_entry, is_win, event_time_ms),
                        );
                        // WB-4a (EN SOMBRA): la misma ejecutada, con su is_win real, a la
                        // calibración en sombra del libro de decisiones.
                        self.libro_decisiones.alimentar_ejecutada(coin_id, score_at_entry, is_win, event_time_ms);
                        self.libro_decisiones.avisar(self.trazas_diagnosticas);
                    }

                    // XXIX / FMT-228: one close is one reward observation.
                    // The policy update below consumes it once. The former
                    // second ingestion advanced the reward EMA twice and used
                    // incompatible feature coordinates for the same outcome.

                    // D-680 (DÉCIMA OLA): media posterior con prior de diseño. Antes
                    // `n` empezaba en 1 y la primera operación sobrescribía el
                    // prior entero: tras una pérdida inicial el win rate valía 0.
                    let n_prev = coin.metrics.trade_count.fetch_add(1, Ordering::Relaxed) as f64;
                    let old_wr = coin.metrics.win_rate.load(Ordering::Relaxed);
                    let new_wr = quantum_arena::genome::SuperGenotype::posterior_win_rate(
                        old_wr, n_prev, is_win,
                    );
                    coin.metrics.win_rate.store(new_wr, Ordering::Relaxed);

                    // F-014 FIX: Removed bifurcated writes to coin.scalp/coin.swing.
                    // All metric updates flow exclusively through coin.metrics (unified source of truth).

                    if is_win {
                        coin.metrics
                            .gross_wins
                            .fetch_add(net_trade_pnl, Ordering::Relaxed);
                    } else {
                        coin.metrics
                            .gross_losses
                            .fetch_add(net_trade_pnl.abs(), Ordering::Relaxed);
                    }
                    let total_wins = coin.metrics.gross_wins.load(Ordering::Relaxed);
                    let total_losses = coin.metrics.gross_losses.load(Ordering::Relaxed);
                    let new_pf = if total_losses > 0.0 {
                        (total_wins / total_losses).clamp(0.1, 10.0)
                    } else if total_wins > 0.0 {
                        5.0
                    } else {
                        1.50
                    };
                    coin.metrics.profit_factor.store(new_pf, Ordering::Relaxed);
                    // F-014 FIX: Removed bifurcated profit_factor writes to coin.scalp/coin.swing.

                    // QO-E2b — EMISOR: aparear el tensor congelado en la
                    // APERTURA con el retorno neto REALIZADO y appendar la
                    // fila al dataset del auto-trainer NN. Append directo:
                    // los cierres son eventos raros (segundos-minutos), el
                    // costo de abrir el archivo debe medirse, no suponerse
                    // irrelevante en un cierre síncrono del tick-path.
                    // XXIX: no shared training dataset from isolated simulations.
                    // F1-108 (Ola Ω163): Grabación asíncrona no bloqueante del dataset NN.
                    // Erradica llamadas síncronas a NTFS (OpenOptions, format!, writeln!) del hot path de cierre,
                    // reduciendo la latencia de ~2 ms a <150 ns y resolviendo la ruta canónica vía data_root().
                    // XXIX: no shared training dataset from isolated simulations.
                    if publish_estimate {
                        if let Ok(guard) = pos.nn_entry_tensor.lock() {
                            if guard.len() == 54 {
                                let notional = (qty * entry).max(1.0);
                                let target_ret = net_trade_pnl / notional;
                                if target_ret.is_finite() && !sym.is_empty() {
                                    let mut feats = [0.0f64; 54];
                                    feats.copy_from_slice(&guard[0..54]);
                                    crate::dataset_recorder::record_training_sample(
                                        sym.to_string(),
                                        target_ret,
                                        feats,
                                    );
                                }
                            }
                        }
                    }

                    let curr_cap = self.arena.unified_capital.load(Ordering::Relaxed);
                    let base_cap = self.arena.config.base_capital.load(Ordering::Relaxed);
                    let survival_ratio = self
                        .arena
                        .config
                        .kelly_survival_cap_ratio
                        .load(Ordering::Relaxed);
                    let exp_mult = self
                        .arena
                        .config
                        .kelly_expansion_mult
                        .load(Ordering::Relaxed);
                    let clamp_min = self.arena.config.kelly_clamp_min.load(Ordering::Relaxed);
                    let clamp_max = self.arena.config.kelly_clamp_max.load(Ordering::Relaxed);
                    // XXIX / FMT-229: close_with_fee has already cleared the
                    // slot. Reuse this trade's pre-close continuous horizon;
                    // reading the slot here silently replaced every tau by 30s.
                    let strategy_base = self.arena.config.kelly_at_tau(tau_trade_ms);
                    // S-1: confianza espectral — persistencia de la escala
                    // dominante mapeada de [-1,1] a [0,1] (0.5 = browniano
                    // neutral). La banda de Kelly respira con el régimen.
                    let spectral_conf = self
                        .temporal_spectrum
                        .get(coin_id)
                        .map(|spec| {
                            let pers = spec
                                .persistence_at(spec.dominant_tau_ms)
                                .clamp(-1.0, 1.0);
                            (0.5 + pers * 0.5).clamp(0.0, 1.0)
                        })
                        .unwrap_or(0.5);
                    // CL-10 (D-749 en el productor): Kelly se alimenta con la
                    // COTA INFERIOR del profit factor, no con `new_pf`, que
                    // vale el literal 5,0 tras UNA ganancia sin pérdidas: con
                    // él una sola operación afortunada llevaba la fracción a
                    // `kelly_clamp_max`, y el risk-engine la usa tal cual en
                    // cuanto hay historial (su cota inferior sólo decidía el
                    // arranque en frío).
                    let pf_para_kelly = risk_engine::evidence::profit_factor_lcb(
                        total_wins,
                        total_losses,
                        n_prev + 1.0,
                    );
                    // Modulación espectral Koopman/DMD (§57 / Ola Ω217)
                    let (koop_mod, koop_bif) = self
                        .feature_engines
                        .get(coin_id)
                        .map(|fe| (fe.koopman_modulo as f64, fe.koopman_bifurcacion as f64))
                        .unwrap_or((f64::NAN, f64::NAN));
                    let koopman_dampener = risk_engine::kelly_envelope::RiskEnvelope::koopman_stability_dampener(
                        koop_mod,
                        koop_bif,
                    );
                    let kelly_f = risk_engine::kelly::calculate_kelly_fraction(
                        new_wr,
                        pf_para_kelly,
                        curr_cap,
                        base_cap,
                        survival_ratio,
                        exp_mult,
                        clamp_min,
                        clamp_max,
                        strategy_base,
                        spectral_conf,
                    ) * koopman_dampener;
                    coin.metrics
                        .kelly_fraction
                        .store(kelly_f, Ordering::Relaxed);
                    // WB-5 (EN SOMBRA, especificación GLM-APP v3 §5.2): la fracción con la
                    // p_LCB de Wilson de LH-04, el pago desde `pf_para_kelly` (ya es la cota
                    // del PF: sin un segundo LCB) y el encogimiento S(n), bajo `clamp_ruin` y
                    // el mismo amortiguador de Koopman. Solo para medir aperturas posteriores.
                    let n_wb5 = n_prev + 1.0;
                    let sombra_wb5 = risk_engine::kelly::kelly_con_encogimiento(
                        new_wr,
                        n_wb5,
                        pf_para_kelly,
                        regr_go!(self, "lh04_z_lcb", risk_engine::evidence::Z_LCB),
                        risk_engine::ruin::conservative_loss_q(new_wr, n_wb5),
                    );
                    let f_sombra_wb5 = sombra_wb5.f_ajustada * koopman_dampener;
                    self.ultima_wb5[coin_id] = Some((sym_gen, n_wb5, f_sombra_wb5));
                    for (clave, valor) in [
                        ("sombra_wb5_f", f_sombra_wb5),
                        ("sombra_wb5_p_lcb", sombra_wb5.p_lcb),
                        ("sombra_wb5_b_lcb", sombra_wb5.b_lcb),
                        ("sombra_wb5_s", sombra_wb5.s),
                        ("sombra_wb5_n", n_wb5),
                    ] {
                        regc!(self, coin_id, clave, valor);
                    }
                    if self.trazas_diagnosticas {
                        telemetry_server::telemetry_log!(
                            "WB5_SOMBRA coin={} sym={} n={} p={:.6} p_lcb={:.6} pf_lcb={:.6} b_lcb={:.6} s={:.6} f_estrella={:.6} f_sombra={:.6} f_legado={:.6} koopman={:.6}",
                            coin_id,
                            sym,
                            n_wb5,
                            new_wr,
                            sombra_wb5.p_lcb,
                            pf_para_kelly,
                            sombra_wb5.b_lcb,
                            sombra_wb5.s,
                            sombra_wb5.f_estrella,
                            f_sombra_wb5,
                            kelly_f,
                            koopman_dampener
                        );
                    }
                    coin.last_close_ts.store(event_time_ms, Ordering::Relaxed);
                    coin.last_close_is_long.store(is_long, Ordering::Relaxed);
                    coin.last_close_was_win.store(is_win, Ordering::Relaxed);
                    coin.last_close_reason.store(reason_code, Ordering::Relaxed);
                    coin.last_close_exit_price.store(exit_price, Ordering::Relaxed);
                    coin.last_scalp_close_ts.store(event_time_ms, Ordering::Relaxed);
                    // MOD2/7-021 (INFORME DECIMOCUARTO): `last_swing_close_ts`
                    // se escribía con el MISMO valor que el scalp (timestamps
                    // gemelos — residuo de la bifurcación swing/scalp). Sin
                    // lectores en todo el workspace: se deja en 0 para siempre.

                    // D-181: closed_order debe reflejar el PnL neto definitivo deduciendo ambas comisiones (entry + close)
                    // D147 (EN SOMBRA): el neto se acumula en la cohorte del
                    // EV ex ante con que abrió la posición. Sólo se escribe.
                    let ev_cierre = pos.ev_ex_ante.load(Ordering::Relaxed);
                    if ev_cierre.is_nan() {
                        self.d147_ev_neto_sin += net_trade_pnl;
                        self.d147_ev_cierres_sin += 1;
                    } else if ev_cierre > 0.0 {
                        self.d147_ev_neto_pos += net_trade_pnl;
                        self.d147_ev_cierres_pos += 1;
                    } else {
                        self.d147_ev_neto_neg += net_trade_pnl;
                        self.d147_ev_cierres_neg += 1;
                    }
                    regg!(self, "d147_ev_neto_pos", self.d147_ev_neto_pos);
                    regg!(self, "d147_ev_neto_neg", self.d147_ev_neto_neg);
                    regg!(self, "d147_ev_neto_sin", self.d147_ev_neto_sin);
                    // D149 (EN SOMBRA): el neto del cierre queda en la ranura
                    // para el diario por operación, atado a la generación
                    // que cerró.
                    pos.ultimo_pnl_neto.store(net_trade_pnl, Ordering::Relaxed);
                    pos.ultimo_pnl_gen
                        .store(position_generation, Ordering::Relaxed);
                    closed_order = Some((is_long, net_trade_pnl, qty));

                    let notional = (qty * entry).max(1.0);
                    let realized_ret = net_trade_pnl / notional;
                    // C-07 (INFORME DECIMOCUARTO): record_outcome UNA VEZ por
                    // cierre. Antes se registraba con las señales scalp Y swing
                    // — idénticas tras la unificación— duplicando cada trade en
                    // el tracker (los pesos adaptativos aprendían de un dataset
                    // con cada observación repetida).
                    // XXXII: a slot's most recent candidate is not necessarily
                    // the decision which opened the position being closed.
                    if let Some(evidence) = council_evidence {
                        self.consejo_deliberacion.record_trade_outcome(
                            &evidence.signals,
                            realized_ret,
                            is_long,
                        );
                    } else {
                        self.diag_unattributed_council_closes += 1;
                    }

                    // #26: Registrar trauma en el sistema inmune vivo si la pérdida excede 1.5%
                    if publish_estimate && realized_ret < -0.015 {
                        let record = metacortex_engine::immune_system::TraumaRecord {
                            id: format!("trauma_{}_{}", sym, event_time_ms),
                            timestamp: chrono::Utc::now(),
                            symbol: sym.to_string(),
                            regime: format!("{:?}", self.feature_engines[coin_id].regime),
                            expected_pnl_pct: 0.01,
                            actual_pnl_pct: realized_ret,
                            predictor_name: "GodEngineCore".to_string(),
                            inputs_snapshot: self.feature_engines[coin_id]
                                .get_universal_features()
                                .iter()
                                .map(|&x| x as f64)
                                .collect(),
                        };
                        let _ = self.immune_system.record_trauma(&record);
                    }

                    // F1-098 / D-190: Evitar contaminación cruzada en Hebbian. Escopar por símbolo con neutro 1.0 estricto sin fallback global.
                    let mut cur_hebbian = self
                        .arena
                        .registry
                        .get_scoped_val_strict_or(Some(&sym), Some(coin_id), "hebbian_weight", 1.0);
                    // CL-76 (F3.3-06): el peso aprende el resultado en R (PnL
                    // neto / riesgo al stop), no el signo del PnL en USD.
                    let resultado_r = if sl.is_finite() && sl > 0.0 {
                        realized_ret / sl
                    } else {
                        f64::NAN
                    };
                    // CL-135: lo medido de esta operación entra en las medias
                    // de la cuenta ahora, tras la puerta de aprendizaje (una
                    // entrada que nunca llegó al exchange no cuenta) y antes
                    // del freno duro, cuyo umbral K lee esa geometría (el de
                    // la estrategia usa la de cada posición, CL-114).
                    if let Some(m) = medida_de_entrada {
                        risk_engine::RiskEngine::registrar_medida(&self.arena, &m.medida);
                        // CL-164: la sombra del Kelly legado frente a LH-04
                        // aprende de la misma operación, con su retorno neto.
                        risk_engine::RiskEngine::registrar_sombra_kelly(
                            &self.arena,
                            &m.medida,
                            realized_ret,
                        );
                    }
                    // CL-107: la R de cada cierre alimenta el freno de la
                    // estrategia (proceso e de Ville, H0 = +0,30 R).
                    // CL-114 (T1-01 y T1-06 de la Línea G): con la geometría
                    // de ESTA posición, no la media de las órdenes (EWMA). La
                    // salida no pasa de su TP, así que con su propia escala
                    // una ganancia no se recorta a −1 (recortar sólo el lado
                    // favorable a H0 rompía la supermartingala), y su R se
                    // normaliza con su propia l. La fricción es la que se
                    // conoce antes del resultado (comisión taker y
                    // deslizamiento base de la configuración, sin el término
                    // de latencia, que depende del ATR del cierre): la
                    // apuesta del proceso e tiene que ser predecible.
                    let friccion_previa = risk_engine::tp_sl::roundtrip_friction(
                        self.reality.taker_fee(),
                        self.arena.config.base_slippage_floor.load(Ordering::Relaxed).max(0.0),
                        0.0,
                        0.0,
                    );
                    let (ganancia_pos, perdida_pos) =
                        if sl.is_finite() && sl > 0.0 && friccion_previa.is_finite() {
                            ((tp - friccion_previa) / sl, (sl + friccion_previa) / sl)
                        } else {
                            (f64::NAN, f64::NAN)
                        };
                    // CL-115: sólo los cierres de la estrategia (con stop
                    // propio y fuera de la fase de sonda) son evidencia.
                    let r_freno = if stop_propio && !era_sonda { resultado_r } else { f64::NAN };
                    let e_estrategia = self.risk_engine.freno_estrategia.registrar(
                        r_freno,
                        ganancia_pos,
                        perdida_pos,
                    );
                    regg!(self, "ville_estrategia_e", e_estrategia);
                    // CL-130 (R1 de la revisión del PR #62): la caída del freno
                    // duro se cuenta en stops DE ESTA POSICIÓN, PnL neto /
                    // (cantidad × |entrada − SL propio|). Antes se medía en USD
                    // y se dividía por la EWMA del riesgo de las últimas
                    // órdenes, que encoge en una racha perdedora (LH-04). Una
                    // posición sin SL propio no cuenta: su caída la cubre d*.
                    let riesgo_al_stop_usd = qty * (entry - sl_propio).abs();
                    let resultado_en_stops = if sl_propio > 0.0
                        && riesgo_al_stop_usd.is_finite()
                        && riesgo_al_stop_usd > 0.0
                    {
                        net_trade_pnl / riesgo_al_stop_usd
                    } else {
                        f64::NAN
                    };
                    let caida_en_stops = risk_engine::drawdown::registrar_resultado_en_stops(
                        &self.arena,
                        resultado_en_stops,
                    );
                    regg!(self, "freno_duro_caida_en_stops", caida_en_stops);
                    signal_engine::perceptron_gate::PerceptronGateEngine::update_weight(
                        &mut cur_hebbian,
                        resultado_r,
                        atr_pct,
                    );
                    reg_set_s(
                        &self.arena.registry,
                        &mut self.reg_caches,
                        coin_id,
                        sym,
                        quantum_arena::symbol_registry::generacion(),
                        "hebbian_weight",
                        cur_hebbian,
                    );
                    regc!(self, coin_id, "hebbian_weight", cur_hebbian);
                    // F1-098: Se elimina la sobreescritura de la clave global "perceptron_hebbian_weight",
                    // preservando el aislamiento estricto de aprendizaje causal por moneda sin contaminación cruzada.

                    // #625 — PARIDAD EVALUATE/UPDATE del slot Hawkes: el
                    // gradiente del PPO aprende de la MISMA variable que
                    // vota a la entrada (λ/μ̂ real exceso sobre SS, firma
                    // del flujo). Antes el update usaba VPIN con nombre de
                    // hawkes_r: el peso 2 se acreditaba por una variable
                    // distinta de la que votaba.
                    let hawkes_ratio_close = match self.hawkes_by_coin.get(coin_id) {
                        Some(hk) => hk.intensity_ratio(event_time_ms as f64 / 1000.0),
                        None => 1.0,
                    };
                    let close_dir_sign = if obi.abs() > 0.05 {
                        obi.signum()
                    } else if ofi_value.abs() > 0.05 {
                        ofi_value.signum()
                    } else if is_long {
                        1.0
                    } else {
                        -1.0
                    };
                    let dir_macro = self.feature_engines[coin_id].get_macro_trend();
                    // #657 (F3-A1) — PARIDAD EVALUATE/UPDATE slots 0/1: el
                    // gradiente aprende de las MISMAS variables y en la MISMA
                    // escala con las que vota la entrada (ema_ofi/prev_obi
                    // contra los umbrales dinámicos medidos). Antes: ofi
                    // instantáneo contra el literal 0.35.
                    let ema_ofi_close = self.feature_engines[coin_id].ofi_model.ema_ofi;
                    let prev_obi_close = self.feature_engines[coin_id].obi_accel.prev_obi;
                    let ppo_close_features = [
                        (ema_ofi_close / self.umbral_ofi_dinamico(coin_id)).clamp(-1.5, 1.5),
                        (prev_obi_close / self.umbral_obi_dinamico(coin_id, tau_trade_ms))
                            .clamp(-1.5, 1.5),
                        excitacion_hawkes_norm(hawkes_ratio_close) * close_dir_sign,
                        lead_lag_div.clamp(-1.5, 1.5),
                        ((hurst_val - 0.50) * 2.0).clamp(-1.0, 1.0)
                            * (if dir_macro.abs() > 0.0005 {
                                dir_macro.signum()
                            } else {
                                close_dir_sign
                            }),
                    ];
                    let spectral_entropy_val = self.arena.coins[coin_id]
                        .spectral_entropy
                        .load(Ordering::Relaxed);
                    let safe_entropy = if spectral_entropy_val.is_finite() && spectral_entropy_val >= 0.0 {
                        spectral_entropy_val
                    } else {
                        self.feature_engines[coin_id].entropy.current()
                    };
                    let capital = self.arena.unified_capital.load(Ordering::Relaxed);
                    let plasticity_params = dark_alpha_engine::NeuroPlasticityParams {
                        min_multiplier: self.arena.config.plasticity_min_mult.load(Ordering::Relaxed),
                        max_multiplier: self.arena.config.plasticity_max_mult.load(Ordering::Relaxed),
                        center_entropy: 0.50,
                        steepness: self.arena.config.plasticity_steepness.load(Ordering::Relaxed),
                        micro_boost_cap: 0.25,
                        micro_capital_ref: 50.0,
                    };
                    let plasticity_mult = dark_alpha_engine::NeuroPlasticityEngine::compute_plasticity_multiplier_with_params(
                        &plasticity_params,
                        safe_entropy,
                        capital,
                    );
                    let ppo_params = dark_alpha_engine::PpoHyperParams {
                        alpha_ema: self.arena.config.ppo_alpha_ema.load(Ordering::Relaxed),
                        learning_rate: self.arena.config.ppo_learning_rate.load(Ordering::Relaxed),
                        clip_eps: self.arena.config.ppo_clip_eps.load(Ordering::Relaxed),
                        min_weight_clip: self.arena.config.ppo_weight_min_clip.load(Ordering::Relaxed),
                    };
                    self.ppo_engine.update_policy_with_params(
                        realized_ret,
                        &ppo_close_features,
                        if is_long { 1.0 } else { -1.0 },
                        plasticity_mult,
                        &ppo_params,
                    );
                    let cur_features = self.feature_engines[coin_id].get_features();
                    let mut online_feat = [0.0f32; 64];
                    for (idx, &f) in cur_features.iter().enumerate().take(64) {
                        online_feat[idx] = f;
                    }
                    // F8 / CUÁNTICO / K-26 (Ola Ω76): Corrección de coherencia dimensional y simetría en innovación online.
                    // Antes: (realized_ret - ml_at_entry) restaba una probabilidad (~0.50) de un retorno
                    // (~+0.0014), produciendo un sesgo sistemático de -0.4986 en el 100% de los casos.
                    // Ahora: Innovación en el espacio canónico de probabilidad de acierto direccional proyectada:
                    //   td_error = (if is_win { 1.0 } else { 0.0 }) - p_win_at_entry
                    // con esperanza matemática E[td_error] = 0.0 bajo calibración neutral (p_win = base para ambos lados).
                    let ml_model_base = {
                        let reg_base = regr_cso!(self, coin_id, "ml_model_base", f64::NAN);
                        if reg_base.is_finite() && reg_base > 0.05 && reg_base < 0.95 {
                            reg_base
                        } else {
                            crate::ml_inference::NanoForest::get_global_suffixed(&sym, "_MOTOR")
                                .map(|f| f.base_prob())
                                .unwrap_or(0.5)
                                .clamp(0.05, 0.95)
                        }
                    };
                    let p_win_at_entry = crate::calibration::p_win_directional(is_long, ml_at_entry, ml_model_base);
                    let outcome = if is_win { 1.0 } else { 0.0 };
                    let td_error = outcome - p_win_at_entry;
                    self.diag_dir.record_online_update(td_error);
                    self.online_learner.update_weights_with_kalman_adaptive_vol(
                        &online_feat,
                        td_error as f32,
                        (hurst_val as f32 - 0.5).abs(),
                        raw_atr_pct as f32,
                    );
                } else {
                    let notional = qty * entry;
                    let mut unrealized = pnl_pct * notional;
                    // B3.13 — GUARD DE MARCADO anclado a CAPITAL (no a
                    // notional: un entry local basura infla el notional con
                    // él). Medido: +$2.27M en cuenta de $2.2K (2026-09-15).
                    // El unrealized de UNA posición no puede exceder 2× el
                    // capital de la cuenta; si lo excede, el marcado local
                    // está roto (glitch de precio o posición fantasma de
                    // rotación) y se acota.
                    let cap_anchor = self.arena.unified_capital.load(Ordering::Relaxed).max(1.0);
                    let bound = cap_anchor * 2.0;
                    if !unrealized.is_finite() {
                        unrealized = 0.0;
                    } else if unrealized.abs() > bound {
                        unrealized = unrealized.clamp(-bound, bound);
                    }
                    coin.metrics
                        .pnl_unrealized
                        .store(unrealized, Ordering::Relaxed);
                }
                if closed_order.is_some() {
                    break;
                }
            }

            // --- 2. ANALÍTICA COMPLETA (ML + espectro + registro) ---
            // X-012 + B2.5-fix: antes, el interlock de entradas retornaba
            // AQUÍ — antes del bloque ML — y un feed marcado stalled/lento
            // congelaba TODA la analítica (ml_prob en 0.5 exacto por defecto,
            // espectro muerto): el síntoma "ml congelado" que perseguíamos
            // desde la primera auditoría. El interlock debe bloquear
            // ENTRADAS, jamás análisis. El return se movió a tras el bloque
            // ML, inmediatamente antes de la maquinaria de señales.
            let tick = self.arena.tick_counter.load(Ordering::Relaxed);

            // --- Inteligencia On-Chain (Spot vs Futures Correlation) ---
            let spot_bid = coin.spot_bid.load(Ordering::Relaxed);
            let spot_ask = coin.spot_ask.load(Ordering::Relaxed);
            // CL-79 (F3.7-03): TTL anti-staleness del spot (R6-C4) medido con
            // la EDAD DEL SPOT, no con la del último tick del futuro. Cuando
            // cae el stream, el escritor descarta bid/ask ≤ 0 y la arena
            // conserva el último spot: sin su marca de llegada, el TTL no
            // saltaba nunca y StatArb, el z de la base y el sesgo seguían
            // votando contra un spot fijo.
            const SPOT_TTL_MS: u64 = 30_000;
            let spot_presente = spot_bid > 0.0 && spot_ask > 0.0;
            let spot_ts = coin.spot_ts_ms.load(Ordering::Relaxed);
            let spot_fresco =
                spot_presente && event_time_ms.saturating_sub(spot_ts) <= SPOT_TTL_MS;
            // CL-97 (F3.7-02 v2): pares síncronos de la base para la prueba
            // de reversión de StatArb. Cada llegada del spot (cambio de su
            // marca) se empareja con el mid del futuro vigente cuando llegó.
            // Corre en todos los eventos, también con las entradas
            // bloqueadas: el mid previo debe ser el del evento anterior.
            if mid_price.is_finite() && mid_price > 0.0 {
                let spot_mid_par = if spot_presente { (spot_bid + spot_ask) / 2.0 } else { 0.0 };
                self.statarb_ou_engines[coin_id].observar_evento(
                    mid_price,
                    spot_mid_par,
                    spot_ts,
                    event_time_ms,
                );
            }
            // MOD2/7-028 (INFORME DECIMOCUARTO): el salto ±0.15 ABSOLUTO al
            // cruzar 1.5 bps no tenía base — 15 puntos de probabilidad por
            // 1.5 bps de spread podían mover el gate sin opinión de modelo.
            // Ahora el sesgo escala con la magnitud REAL del spread:
            // 10 bps ⇒ ±0.05 (la mitad del efecto anterior, proporcional al
            // fenómeno), con clamp simétrico ±0.05. Además (MOD2/7-029) el
            // gate B3.18 lee el ensamble PURO — este sesgo sólo ajusta las
            // ramas de señal.
            let mut spot_bias = 0.0;

            if spot_fresco {
                let spot_mid = (spot_bid + spot_ask) / 2.0;
                let spread_bps = ((spot_mid - mid_price) / mid_price) * 10000.0;
                spot_bias = (spread_bps / 10.0).clamp(-0.05, 0.05);
            }

            let hurst_val = coin.hurst_exponent.load(Ordering::Relaxed);
            let obi_val = if bid_qty + ask_qty > 0.0 {
                (bid_qty - ask_qty) / (bid_qty + ask_qty)
            } else {
                0.0
            };
            let flow_dir = if bid_qty > ask_qty {
                1.0
            } else if ask_qty > bid_qty {
                -1.0
            } else {
                0.0
            };
            let v_t = self.feature_engines[coin_id].v_t;
            let shannon_ent = self.feature_engines[coin_id].entropy.current();
            let vpin_val = self.feature_engines[coin_id].cvpin.current_vpin();
            let total_vol = (bid_qty + ask_qty).max(1e-8);
            let p_bid = (bid_qty / total_vol).clamp(0.0001, 0.9999);
            let p_ask = (ask_qty / total_vol).clamp(0.0001, 0.9999);
            // D-2 (R7-R2-D-2): Normalización exacta de Tsallis binario q=1.5 a [0, 1]
            // Para p=0.5, S_max = (1 - 2*(0.5)^1.5) / 0.5 ≈ 0.585786437626905
            const TSALLIS_Q15_BINARY_MAX: f64 = 0.585_786_437_626_905;
            let tsallis_raw = (1.0 - (p_bid.powf(1.5) + p_ask.powf(1.5))) / 0.5;
            let tsallis_ent = (tsallis_raw / TSALLIS_Q15_BINARY_MAX).clamp(0.0, 1.0);

            // CERT-M2-C02 / F1-016 (Ola Ω198) — λ/μ verdadero y PREDECIBLE del proceso excitado por TRADES
            // (evaluado con intensidad predecible λ(t−)/μ̂, en exacta paridad matemática con ratio_hawkes_fresco
            // del consenso espectral, eliminando el artefacto +α/μ̂ post-salto).
            let hawkes_ev_s = event_time_ms as f64 / 1000.0;
            let hawkes_ratio_real = match self.hawkes_by_coin.get(coin_id) {
                Some(hk) => hk.intensity_ratio(hawkes_ev_s),
                None => 1.0,
            };
            let dir_v = self.feature_engines[coin_id].dir_velocity;
            let a_t = self.feature_engines[coin_id].a_t;
            let spread_pct = if mid_price > 0.0 {
                (ask - bid) / mid_price
            } else {
                0.0002
            };
            let spread_val = (spread_pct * mid_price).max(0.0001);
            // CL-71: era `micro_v·mid` con micro_v = clamp(v_t/mid, …) = v_t/mid
            // (el clamp no hacía nada): es el ATR en precio.
            let speed_of_sound = spread_val.max(v_t.abs());
            reg3!(self, coin_id, sym, sym_gen, "mid_price", mid_price);
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "spread_speed_of_sound",
                speed_of_sound
            );
            // CL-73 (F3.6-01, FMT-001): `dir_v` lleva el signo del paso del
            // mid. Lectores vivos: solitón y choque (voto escalar), Navier
            // (AGY) y el bosque del demonio (`forest6`, se entrena en memoria
            // con la misma clave, así que no pierde paridad).
            reg3!(self, coin_id, sym, sym_gen, "price_velocity", dir_v);
            reg3!(self, coin_id, sym, sym_gen, "order_flow_velocity", dir_v);
            reggc!(self, coin_id, "price_acceleration", a_t);
            // CL-66 (LC-F3-02): ya no se publican `atr_1s`, `atr_5s` ni `atr_1m`.
            // Eran el mismo `v_t` con multiplicadores fijos (×1, ×1, ×√60 sobre
            // un ATR que ya es de 1 min) y suelos absolutos en USD: ninguna medía
            // 1 s ni 5 s. Su único lector, el coaxial, daba 0 con cualquier
            // precio normal y un voto fabricado por los suelos en monedas de
            // menos de ~0,22 USD. El coaxial se abstiene sin ellas hasta que haya
            // un ATR por escala medido (C-F7).
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "order_flow_direction",
                flow_dir
            );
            reg3!(self, coin_id, sym, sym_gen, "order_book_imbalance", obi_val);
            reg3!(self, coin_id, sym, sym_gen, "orderbook_imbalance", obi_val);
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "order_flow_imbalance",
                ofi_value
            );
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "weak_alpha_signal",
                (ofi_value * 0.5 + obi_val * 0.5).clamp(-1.0, 1.0)
            );
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "tsallis_q_entropy",
                tsallis_ent
            );
            reg3!(self, coin_id, sym, sym_gen, "hurst_exponent", hurst_val);
            let hurst_se = self.feature_engines[coin_id].hurst.std_error();
            reg3!(self, coin_id, sym, sym_gen, "hurst_std_error", hurst_se);
            reg3!(self, coin_id, sym, sym_gen, "atr_pct", atr_pct);
            reg3!(self, coin_id, sym, sym_gen, "cvpin", vpin_val);
            // CERT-M2-C02: λ/μ VERDADERO del proceso excitado por trades
            // (antes: proxy 1+|a_t|/ATR — aceleración, no intensidad).
            // Clamp [0.1, 10] sólo acota telemetría: ≈1 calma, >3 cascada.
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "hawkes_intensity",
                hawkes_ratio_real.clamp(0.1, 10.0)
            );
            // #535 (3ª iteración): el GEN de excitación al registro. El
            // renombre U-ERR-1 eliminó `should_trigger_micro_scalp` (0
            // llamadores) y con él el único lector de
            // `hawkes_scalp_threshold` — el gen quedó muerto y el gate
            // vivo del motor de confluencia cayó a la constante absoluta
            // 1.2 (por DEBAJO del estado estacionario ≈1.6: gate abierto
            // en cualquier símbolo activo). Sin este canal no hay
            // gradiente evolutivo sobre la exigencia de ráfaga.
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "hawkes_excitation_gene",
                self.arena
                    .config
                    .hawkes_scalp_threshold
                    .load(Ordering::Relaxed)
                    .clamp(0.50, 0.95),
            );
            // #590 — el gen `obi_zscore_threshold` [0.1, 3.0] llevaba huérfano
            // desde el renombre U-ERR-1 (su lector original era la función
            // muerta `should_trigger_micro_scalp`). Se publica junto con el
            // percentil-80 MEDIDO del OBI (AdaptiveQuantileEngine): el
            // consumidor exige |OBI| >= p80·gen — la versión empírica de la
            // rareza estadística que el gen anunciaba («z-score del OBI»),
            // sin fabricar un z gaussiano que la distribución real no
            // garantiza. Sin estos canales el gen era peso muerto que la
            // evolución arrastraba sin gradiente.
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "obi_zscore_gene",
                self.arena
                    .config
                    .obi_zscore_threshold
                    .load(Ordering::Relaxed)
                    .clamp(0.1, 3.0),
            );
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "obi_p80_medido",
                self.cuantiles[coin_id].dynamic_obi_threshold()
            );

            // OLA Ω133 & F1-041 (Ola Ω203): Detector de Absorción Institucional y Liquidez Oculta (Kyle-Hasbrouck)
            // Solo computar y actualizar ante trades reales con volumen > 0.
            // En eventos de solo profundidad (depth sin trade), NO pisar a 0 la presión detectada por el último trade.
            let tick_trade_vol = self.feature_engines[coin_id].ultima_cantidad_trade;
            if tick_trade_vol > 0.0 {
                let hidden_liq_engine = &self.hidden_liq_engines[coin_id];
                let abs_state = hidden_liq_engine.compute_absorption(
                    tick_trade_vol,
                    bid_qty,
                    ask_qty,
                    dir_v,
                    v_t.abs().max(1e-6),
                );
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "hidden_liquidity_pressure",
                    abs_state.net_iceberg_pressure
                );
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "is_iceberg_active",
                    if abs_state.is_iceberg_active {
                        1.0
                    } else {
                        0.0
                    }
                );
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "hidden_liquidity_conformal_scale",
                    abs_state.conformal_band_scale
                );
            }

            // OLA Ω137: Descomposición Hidrodinámica de Helmholtz-Hodge (L² = ∇φ ⊕ ∇×A ⊕ h)
            // Desacoplamiento ortogonal continuo de flujo potencial, vorticidad/spoofing y deriva armónica
            let price_delta_bps = if mid_price > 0.0 && dir_v.is_finite() {
                (dir_v / mid_price) * 10_000.0
            } else {
                0.0
            };
            let h_decomp = self.helmholtz_engines[coin_id].update(price_delta_bps, ofi_value);
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "helmholtz_conviction",
                h_decomp.conviction_factor
            );

            // #591 — PROYECCIÓN ESPECTRAL TEMPORAL al motor de señales. El
            // espectro (32 escalas) vivía confinado al núcleo: los motores
            // votaban sobre micro-features sin NINGUNA lectura del estado
            // espectral. Se publican tres proyecciones sobre la MISMA masa
            // canónica (`pesos_espectrales`, que ya integra la observación
            // D-742 y la resolución CL-32 — sin recomputar, sin drift):
            //   · señal proyectada = Σ w_k·s_k / Σ w_k (consenso de momentum
            //     ponderado por energía, s_k ∈ [-1,1]);
            //   · concentración = 1 − razón de participación (Σw)²/(N·Σw²):
            //     1 = un modo domina (señal limpia), 0 = masa difusa (ruido);
            //   · masa resuelta = fracción del peso bruto que sobrevivió a
            //     observación+resolución: cuánto espectro puede opinar.
            if let Some((senal, concentracion, masa)) =
                Self::proyectar_espectro_temporal(&self.temporal_spectrum[coin_id])
            {
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "espectral_senal_proyectada",
                    senal
                );
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "espectral_concentracion",
                    concentracion
                );
                reg3!(self, coin_id, sym, sym_gen, "espectral_masa_resuelta", masa);
            }
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "microstructure_noise_variance",
                (atr_pct * 0.1).max(0.00001)
            );

            // MOD2/7-005 (INFORME DECIMOCUARTO): key-mismatch — el cierre
            // escribe `{sym}_hebbian_weight` (ver bloque de cierre arriba)
            // pero aquí se leía `{sym}_perceptron_hebbian_weight`, clave que
            // NADIE escribió: la resolución caía SIEMPRE al global y el
            // aislamiento per-símbolo era inoperante (la racha perdedora de
            // DOGE reducía la convicción de BTC). Ahora se lee la clave que
            // el cierre realmente escribe; sin historia propia el símbolo
            // obtiene el neutro 1.0 — jamás el peso aprendido por otro.
            let hebbian_mult =
                regr_so!(self, coin_id, sym, sym_gen, "hebbian_weight", 1.0).clamp(0.5, 2.0);

            // 34D Macro+Micro Features for NanoForest (Indices 0..24 used by trained trees)
            let features = self.feature_engines[coin_id].get_features();
            // CL-74/CL-75: el Hurst de la τ de la orden (`tau_de_la_orden`) y de
            // su equilibrio p*; `features` no cambia hasta el final del evento.
            let hurst_exponent = features[1] as f64;
            let swing_feats = self.feature_engines[coin_id].get_universal_features();

            // D-406 & D-407: Soporte para modelo por activo ({sym}_SCALP).
            // B3.18b — SIN FALLBACK a BTC: los símbolos sin modelo validado
            // NO heredan la opinión de otro símbolo (transferencia
            // cross-símbolo jamás validada — ETH la falló; y el BTC rolling
            // delgado con init sesgado inyectaba sesgo long global como
            // fallback). El ensamble sigue opinando con NN + espectro; la
            // entrada además pasa el gate B3.18.
            // P5 (Camino Caliente): Búsqueda cero-alocaciones usando sym en stack y get_global_suffixed
            // CALIENTE2: Cache por coin_id con generacion de bosques y de simbolo (incluye None).
            let active_forest = {
                let current_gen = crate::ml_inference::NanoForest::global_generation();
                let cache_slot = &mut self.forest_cache_motor[coin_id];
                match cache_slot {
                    Some((cached_forest, cached_gen, cached_sym_gen))
                        if *cached_gen == current_gen && *cached_sym_gen == sym_gen =>
                    {
                        cached_forest.as_ref().map(std::sync::Arc::clone)
                    }
                    _ => {
                        let fresh =
                            crate::ml_inference::NanoForest::get_global_suffixed(sym, "_MOTOR");
                        *cache_slot = Some((
                            fresh.as_ref().map(std::sync::Arc::clone),
                            current_gen,
                            sym_gen,
                        ));
                        fresh
                    }
                }
            };
            // B3.25 — DISCIPLINA DE ROSTER: hueco medido en vivo (SOL, modelo
            // retirado, abrió posición nueva): sin forest, el NN SOLO puede
            // empujar el ml sobre el umbral del gate — el ensamble nunca es
            // neutral de verdad. La regla estructural: SIN MODELO VALIDADO
            // del roster, NO se opera (el gate B3.18 exigirá además este
            // flag). La opinión NN sigue viva para análisis/telemetría.
            let has_roster_model = active_forest.is_some();
            // B3.36 — base del PROPIO modelo (sigmoid(init_score)). Con el
            // etiquetado honesto HOST-010 la base es ~30%, no 50%: los gates
            // de entrada (B3.18, fallback F7, rama swing) se expresan como
            // LIFT sobre esta base, no como umbral absoluto — así un cambio
            // de geometría de labels NO cambia la selectividad del sistema.
            let ml_model_base = active_forest
                .as_ref()
                .map(|f| f.base_prob())
                .unwrap_or(0.5)
                .clamp(0.05, 0.95);
            // P-1 (PREDICTORES) — VOLATILIDAD FUTURA {SYM}_VOL: regresión
            // entrenada con --label vol (RMS de retornos a horizonte, ×100).
            // Se sirve con predict_raw (SIN sigmoid — es una σ, no una
            // probabilidad) sobre el MISMO vector 48D del motor. Publicada
            // al registry como `vol_forecast_pct`: los consumidores de
            // sizing/cooldowns/telemetría leen esa clave; 0.0 = sin modelo
            // (el gate del trainer ya bloqueó los símbolos sin edge).
            let vol_model = {
                let current_gen_vol = crate::ml_inference::NanoForest::global_generation();
                let cache_slot_vol = &mut self.forest_cache_vol[coin_id];
                match cache_slot_vol {
                    Some((cached_forest, cached_gen, cached_sym_gen))
                        if *cached_gen == current_gen_vol && *cached_sym_gen == sym_gen =>
                    {
                        cached_forest.as_ref().map(std::sync::Arc::clone)
                    }
                    _ => {
                        let fresh =
                            crate::ml_inference::NanoForest::get_global_suffixed(sym, "_VOL");
                        *cache_slot_vol = Some((
                            fresh.as_ref().map(std::sync::Arc::clone),
                            current_gen_vol,
                            sym_gen,
                        ));
                        fresh
                    }
                }
            };
            let shared_forest_input = if vol_model.is_some() || active_forest.is_some() {
                Some(Self::construir_buffer_forest_48d(
                    &swing_feats,
                    &self.feature_engines[coin_id].get_spectral_ml_features(),
                    omni_features,
                ))
            } else {
                None
            };
            {
                let (vol_forecast, vol_base) = vol_model
                    .as_ref()
                    .zip(shared_forest_input.as_ref())
                    .map(|(m, vin)| {
                        let (raw, _) = m.predict_raw(vin);
                        // P-1b: la BASE del modelo de regresión es su init
                        // (media del mes de entrenamiento) — el freno de
                        // sizing compara pronóstico contra base en unidades
                        // exactas (σ del régimen en que se entrenó).
                        let base = m.init_value();
                        (
                            if raw.is_finite() && raw > 0.0 {
                                raw as f64
                            } else {
                                0.0
                            },
                            if base.is_finite() && base > 0.0 {
                                base
                            } else {
                                0.0
                            },
                        )
                    })
                    .unwrap_or((0.0, 0.0));
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "vol_forecast_pct",
                    vol_forecast
                );
                reg3!(self, coin_id, sym, sym_gen, "vol_forecast_base", vol_base);
                // F1-112: Se retira el cálculo y publicación de oi_delta_forecast_pct en el camino
                // caliente. Búsqueda infructuosa por evento ({SYM}_OI) sin ningún consumidor en Rust.
            }
            let combined_tensor_opt = if matches!(
                self.swing_nn.as_ref(),
                Some(nn)
                    if sym == "BTCUSDT"
                        && nn.layer1.in_features != 34
                        && nn.layer1.in_features != 12
            ) {
                Some(self.build_54d_tensor_con_universales(
                    coin_id,
                    &swing_feats,
                    bid_qty,
                    ask_qty,
                    mid_price,
                    omni_features,
                ))
            } else {
                None
            };
            let coin_ensemble = if coin_id < self.ensembles.len() {
                &mut self.ensembles[coin_id]
            } else {
                &mut self.ensemble
            };
            // Diagnóstico: predicción de cada modelo del ensamble (sólo telemetría).
            let mut diag_forest_p: Option<f64> = None;
            let mut diag_nn_p: Option<f64> = None;
            if let Some(f) = &active_forest {
                // B2.3: el input del forest es swing(34) ⊕ espectral(10) —
                // idéntico al de train_forest. Los árboles entrenados con el
                // esquema viejo (splits <34) no se ven afectados; los nuevos
                // pueden explotar el bloque espectral (F8: el espectro decide).
                // B3.4: + macro(4) — niveles FRED vivos del omni_state con el
                // MISMO contrato del trainer (macro_ml_features). El vector
                // vivo es superconjunto: modelos viejos (splits <44)
                // siguen válidos; los nuevos pueden partir por régimen macro.
                // Saneo: un feature NaN (p.ej. omni sin feed macro para ese
                // símbolo) mataba predict() completo → ml congelado en 0.5.
                // NaN = "sin dato" ⇒ neutro 0.0, el resto del vector sigue
                // opinando. El trainer descarta esas muestras; aquí el
                // neutro preserva el flujo de análisis en vivo.
                if let Some(p) = shared_forest_input
                    .as_ref()
                    .and_then(|forest_input| f.predict(forest_input))
                {
                    diag_forest_p = Some(p as f64);
                    coin_ensemble.submit(crate::ensemble::ModelId::MotorForest, p as f64);
                } else if self.trazas_diagnosticas && self.avisos.modelo_degenerado(coin_id).is_some() {
                    // B2.5-aud: el input ya está saneado arriba (NaN ⇒ 0.0), así
                    // que predict()=None aquí SÓLO puede ser un modelo
                    // degenerado (tree_offsets ≤ 1: sin árboles usables). El
                    // viejo mensaje de "features no finitos" listaba siempre
                    // un vector vacío y ocultaba la causa real.
                    telemetry_server::telemetry_log!(
                        "🔬 [ML-DIAG] {} predict=None (modelo {}_MOTOR) — modelo degenerado (tree_offsets ≤ 1), sin splits evaluables; reciclar modelo",
                        sym, sym
                    );
                }
            } else if self.trazas_diagnosticas && tick % 100_000 == 0 {
                // D-748b: este diagnóstico se emitía cada 100 ticks. En una
                // corrida forense de 17 M de ticks sobre un símbolo sin modelo
                // son 170 000 líneas idénticas —37 807 en la primera media
                // hora— que ahogan el log donde vive el veredicto y frenan la
                // corrida por E/S. La ausencia de modelo es un estado, no un
                // evento: basta recordarlo de cuando en cuando.
                telemetry_server::telemetry_log!(
                    "🔬 [ML-DIAG] {} SIN forest activo (key {}_MOTOR sin modelo y sin fallback)",
                    sym, sym
                );
            }
            if let Some(nn) = self.swing_nn.as_mut() {
                // C-06 (INFORME DECIMOCUARTO): el swing_nn (DarkAlpha) es UN
                // modelo entrenado con datos de BTC; antes votaba en el
                // ensamble de TODAS las monedas vía predict_for_coin — la
                // entrada en un alt la podía decidir el modelo de BTC.
                // NN restringido a BTC hasta que exista un modelo por símbolo
                // (paridad con B3.18b del forest): fuera de su símbolo de
                // entrenamiento no se evalúa la inferencia, el modelo
                // simplemente no opina.
                //
                // CL-15: «no opina» es AUSENCIA, no un 0,5. Se enviaba 0,5 al
                // ensamble, que lo promediaba con el bosque como una opinión
                // más: con la base del bosque ≈ 0,30 (HOST-010) la ml_prob de
                // cada alt quedaba subida hacia 0,5 sin información, y todas
                // las puertas que miden el lift sobre `ml_model_base` (B3.18,
                // F-009, CL-13) veían un sesgo largo fabricado. El ensamble ya
                // normaliza sobre los modelos que opinaron.
                let nn_trained_for_symbol = sym == "BTCUSDT";
                let in_dim = nn.layer1.in_features;
                let p_opt = if nn_trained_for_symbol {
                    if in_dim == 34 {
                        let mut swing_feats_f64 = [0.0; 34];
                        for idx in 0..34 {
                            swing_feats_f64[idx] = swing_feats[idx] as f64;
                        }
                        nn.predict_for_coin(coin_id, &swing_feats_f64)
                    } else if in_dim == 12 {
                        let mut micro_f64 = [0.0; 12];
                        for idx in 0..12 {
                            micro_f64[idx] = features[idx] as f64;
                        }
                        nn.predict_for_coin(coin_id, &micro_f64)
                    } else {
                        combined_tensor_opt
                            .as_ref()
                            .and_then(|tensor| nn.predict_for_coin(coin_id, tensor))
                    }
                } else {
                    None
                };
                if let Some(p) = p_opt {
                    diag_nn_p = Some(p);
                    coin_ensemble.submit(crate::ensemble::ModelId::DarkAlphaNN, p);
                }
            }
            let mut online_feat = [0.0f32; 64];
            for (idx, &f) in features.iter().enumerate().take(64) {
                online_feat[idx] = f;
            }
            // F-026: Conectar Online Learning (Kalman Adaptive Module) a la inferencia activa
            let online_residual = self.online_learner.predict(&online_feat) as f64;
            let base_ml_prob = if let Some(p) = coin_ensemble.combined() {
                p
            } else {
                0.5
            };
            // D-693 (DÉCIMA OLA): el residuo online ya no entra en la probabilidad
            // (ver `calibration::compose_ml_prob`). Se sigue calculando para que el
            // diagnóstico muestre lo que habría sumado.
            // MOD2/7-029 (INFORME DECIMOCUARTO): `ml_prob_pure` es la opinión del
            // ensamble SIN el sesgo spot — el valor que evalúa el gate B3.18. El
            // spot_bias es una corrección de microestructura, no un modelo: con
            // ±0.15 absolutos podía cruzar el umbral B3.18 él solo, sin opinión de
            // modelo. Las ramas de señal (p.ej. la 13) siguen consumiendo la
            // versión con sesgo (`ml_prob`), que es la publicada en coin.ml_prob.
            let ml_prob_pure = base_ml_prob;
            let ml_prob = crate::calibration::compose_ml_prob(base_ml_prob, spot_bias);
            self.diag_dir.record_ml_components(
                base_ml_prob,
                online_residual.clamp(-0.15, 0.15),
                diag_forest_p,
                diag_nn_p,
            );
            self.last_ml_prob = ml_prob as f32;
            coin.ml_prob.store(ml_prob, Ordering::Relaxed);
            reggc!(self, coin_id, "ml_prob", ml_prob);
            reg3!(self, coin_id, sym, sym_gen, "ml_prob_motor", ml_prob);
            // CL-21 (FMT-159): los votantes del consenso que miden el lift
            // sobre la base del modelo (FlowExcitationConfluence, CERT-M2-C03)
            // leen `ml_model_base` del registro, y nadie la publicaba: caían a
            // 0,5 frente a bosques con base 0,18–0,23, y la pata corta quedaba
            // abierta casi siempre (sesgo corto estructural en el consenso).
            reg3!(self, coin_id, sym, sym_gen, "ml_model_base", ml_model_base);

            // CF-01/02/04: genoma, decisión y telemetría usan la MISMA instancia.
            // Publicar antes del interlock mantiene el diagnóstico actualizado
            // sin permitir entradas cuando allow_entries/latencia las vetan.
            let conf_alpha = self
                .arena
                .config
                .conformal_alpha
                .load(Ordering::Relaxed)
                .clamp(0.01, 0.30);
            let calibrator = self
                .conformal_by_coin
                .get_mut(coin_id)
                .unwrap_or(&mut self.conformal);
            calibrator.set_target_alpha(conf_alpha);
            // K-26 (Ola Ω76 / D-676): Proyección direccional simétrica con base honesta.
            // Para Long: p_win = ml_prob. Para Short: proyectado vía p_win_directional(false, ml_prob, ml_model_base).
            // Erradica el sesgo donde 1.0 - ml_prob en base ~0.25 inflaba la probabilidad corta neutral a 0.75.
            let p_win_long = crate::calibration::p_win_directional(true, ml_prob, ml_model_base);
            let p_win_short = crate::calibration::p_win_directional(false, ml_prob, ml_model_base);
            // OLA Ω220 (Átomo 4.2): Acoplamiento Causal Gauge Yang-Mills a Conformal ACI
            let ym_metrics = self.yang_mills_engine.current_metrics();
            let ym_currents = self.yang_mills_engine.current_currents();
            let ym_coin_curr = if coin_id < ym_currents.len() { ym_currents[coin_id] } else { 0.0 };

            let gauge_dual = calibrator.eval_prediction_gauge_dual(
                p_win_long,
                p_win_short,
                ym_metrics.holonomy_density,
                ym_coin_curr,
            );
            let conformal_p = gauge_dual.long.p_value;
            let accept_long = gauge_dual.long.accepts;
            let a_gauge_long = gauge_dual.long.alpha_gauge;
            let j_align_long = gauge_dual.long.j_align;
            let conformal_p_short = gauge_dual.short.p_value;
            let accept_short = gauge_dual.short.accepts;
            let j_align_short = gauge_dual.short.j_align;

            reggc!(self, coin_id, "conformal_p_value", conformal_p);
            reggc!(self, coin_id, "conformal_p_value_short", conformal_p_short);
            reg3!(self, coin_id, sym, sym_gen, "conformal_alpha", conf_alpha);
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "conformal_alpha_eff",
                calibrator.effective_alpha()
            );
            regc!(self, coin_id, "conformal_alpha_gauge", a_gauge_long);
            regc!(
                self,
                coin_id,
                "conformal_gamma_aci",
                calibrator.last_gamma()
            );
            regc!(self, coin_id, "conformal_ym_alignment_long", j_align_long);
            regc!(self, coin_id, "conformal_ym_alignment_short", j_align_short);
            regc!(
                self,
                coin_id,
                "conformal_gauge_veto_long",
                if j_align_long < -0.70 { 1.0 } else { 0.0 }
            );
            regc!(
                self,
                coin_id,
                "conformal_gauge_veto_short",
                if j_align_short < -0.70 { 1.0 } else { 0.0 }
            );
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "conformal_accept_long",
                if accept_long { 1.0 } else { 0.0 }
            );
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "conformal_accept_short",
                if accept_short { 1.0 } else { 0.0 }
            );

            // B3.37-diag — latido del camino ML completo para los símbolos
            // con modelo: forest→ensamble→store. Si este línea imprime
            // valores vivos pero ESPECTRO sigue en 0.5000, el defecto está
            // en el LECTOR; si imprime 0.5 vacío, está en el CAMINO.
            if matches!(sym, "NEARUSDT" | "ATOMUSDT" | "BNBUSDT")
                && self.trazas_diagnosticas
                && self.avisos.latido_ml(coin_id).is_some()
            {
                telemetry_server::telemetry_log!(
                    "🫀 [ML-HEARTBEAT] {} forest={:?} base={:.4} combined={:.4} stored={:.4} roster={}",
                    sym,
                    diag_forest_p,
                    ml_model_base,
                    base_ml_prob,
                    ml_prob,
                    has_roster_model
                );
            }

            // CL-13: la opinión se mide contra la base del propio modelo.
            let nn_score: f64 = self.feature_engines[coin_id]
                .update_ml_prediction(ml_prob, ml_model_base);

            // X-012 (reubicado por B2.5-fix): frontera REAL del bloqueo —
            // gestión de posiciones (sección 1) y analítica ML/espectral ya
            // corrieron completas. Con datos obsoletos no se EVALÚAN ni
            // abren posiciones nuevas desde aquí hacia abajo.
            // CERT-M2-C01: el return anterior `(None, None, None)`
            // DESCARTABA el `closed_order` ya computado en la sección 1
            // (~1200 líneas arriba) — durante tormentas de latencia/stalls
            // (exactamente cuando las salidas defensivas son VITALES), el
            // host nunca recibía el evento de cierre: estado divergente,
            // OCO rancio, contabilidad perdida. Ahora el cierre viaja.
            if entries_blocked {
                return (MultiEventEmissions { entries, closed_order }, None);
            }

            let current_obi = obi_val;
            let dynamic_atr_min = self.arena.config.dynamic_atr_min.load(Ordering::Relaxed);
            let tau_dom = self
                .temporal_spectrum
                .get(coin_id)
                .map(|s| s.dominant_tau_ms)
                .unwrap_or(30_000.0);
            reg3!(self, coin_id, sym, sym_gen, "dominant_tau_ms", tau_dom);
            // D-756 — LOS UMBRALES SALEN DE LA DISTRIBUCIÓN MEDIDA, NO DE UN
            // RECORTE A MANO.
            //
            // QUÉ ESTABA MAL, y era lo más grave de los tres:
            // `obi_threshold_at_tau` YA acota el gen a su banda evolutiva
            // [0,10; 0,95] — MOD3/5-005 subió ese techo de 0,60 a 0,95
            // precisamente porque «el campeón con OBI 0,797 llegaba al gate
            // leído como 0,60: el genoma evaluado no era el operado». Aquí se
            // volvía a recortar a 0,60 inmediatamente después, reintroduciendo
            // en el núcleo el defecto que el arena había corregido: el cuarto
            // superior de la banda que la evolución explora seguía siendo
            // invisible, y la evolución seguía premiando genomas que el motor
            // no podía ejecutar. Los suelos 0,12 / 0,0008 / 0,15 y el techo
            // 0,0040 eran además absolutos: la misma cifra para un libro
            // profundo y quieto que para uno fino y nervioso.
            //
            // QUÉ GARANTIZA: el gen pone la ambición y la DISTRIBUCIÓN MEDIDA
            // pone el suelo. Por debajo del percentil 80 de |OBI| o |OFI| de
            // ESTE símbolo, «desequilibrio» describe el estado típico del
            // libro, no un evento: ningún gen puede bajar de ahí. Se usan los
            // estimadores P² de `adaptive_quantiles`, que ya existían.
            // (Ola XLI·C2) La intermitencia de Kolmogorov χ = (1−ζ3)⁺
            // endurece los pisos medidos: colas más gruesas que la
            // autosimilaridad K41 ⇒ un «evento» del percentil 80/85 exige más
            // cuando el régimen es intermitente. χ=0 (K41) no cambia nada.
            let intermittency_mult = 1.0
                + 0.5 * self.arena.coins[coin_id]
                    .spectral_intermittency
                    .load(Ordering::Relaxed)
                    .clamp(0.0, 1.0);
            let fb_obi = self.arena.config.obi_threshold_at_tau(tau_dom);
            let piso_obi_medido = self.cuantiles[coin_id].dynamic_obi_threshold_con_fallback(fb_obi) * intermittency_mult;
            // D-756: el suelo del score analítico, por el mismo camino. Es el
            // percentil 85 MEDIDO de |composite_score| en este símbolo: por
            // debajo de él, «convicción analítica» describe lo que el score
            // hace el 85 % del tiempo, no un evento. Se lee aquí, junto a los
            // otros dos, para que TODAS las puertas de abajo usen el mismo
            // estado del estimador dentro del mismo tick.
            let fb_score = self.arena.config.tech_threshold.load(Ordering::Relaxed);
            let piso_score_medido = self.cuantiles[coin_id].dynamic_holistic_threshold_con_fallback(fb_score)
                * intermittency_mult;
            // D-752 (cierre del hueco) — EL HISTORIAL DE TODAS LAS RAMAS, NO
            // SÓLO EL DE LAS DE RESPALDO.
            //
            // QUÉ ESTABA MAL AÚN: las cinco ramas de respaldo ya consultaban su
            // propio historial, pero las DIEZ ramas del camino principal
            // —etiquetadas 1..10 en `volume_flow_rate`, que es justo el canal
            // que el cierre lee para atribuir el resultado— seguían emitiendo
            // `sig_conf(score)` a pelo. Su resultado SÍ se registraba, pero
            // nadie lo leía: el motor acumulaba la evidencia de que una rama
            // perdía y volvía a dimensionar igual en la siguiente entrada.
            //
            // QUÉ GARANTIZA: una sola regla para TODAS las ramas etiquetadas.
            // Mientras la muestra no decida manda la magnitud medida del
            // disparo (`sig_conf`), y en cuanto el intervalo de Wilson excluye
            // la moneda al aire —por arriba o por abajo— manda la cota que esa
            // muestra garantiza. Se copia la fila de la moneda (es `Copy`)
            // para no retener un préstamo de `self` dentro de las ramas.
            // LG-1b: olvido del registro por rama antes de leerlo.
            if coin_id < self.rama_registro_ancla_ms.len() {
                envejecer_registro_ramas(
                    &mut self.rama_registro[coin_id],
                    &mut self.rama_registro_ancla_ms[coin_id],
                    event_time_ms,
                );
            }
            let registro_ramas = self.rama_registro[coin_id];
            // #657 (F3-A1): fuente única — mismos umbrales vota la entrada
            // que aprende el cierre del PPO.
            let dynamic_obi_thr = self.umbral_obi_dinamico(coin_id, tau_dom);
            // El umbral de tendencia se compara con `macro_trend`, que es
            // (EMA₉ − EMA₂₁)/EMA₂₁ sobre velas de 1 min. Su suelo es el valor
            // que la difusión declara SIGNIFICATIVO al 95 % con la
            // volatilidad medida: por debajo de él, «tendencia» es ruido de
            // dos medias móviles sobre un paseo aleatorio.
            let piso_tendencia = crate::diffusion::Z95
                * crate::diffusion::sigma_from_atr(atr_pct)
                * crate::diffusion::ema_spread_sd(
                    crate::diffusion::EMA_FAST_BARS,
                    crate::diffusion::EMA_SLOW_BARS,
                );
            let dynamic_ema_thr = self
                .arena
                .config
                .dynamic_ema_trend
                .load(Ordering::Relaxed)
                .max(piso_tendencia)
                .max(0.0);
            let dynamic_ofi_thr = self.umbral_ofi_dinamico(coin_id);

            let micro_trend = self.feature_engines[coin_id].get_micro_trend();
            let macro_trend = self.feature_engines[coin_id].get_macro_trend();
            let higher_trend = self.feature_engines[coin_id].get_higher_trend();
            let secular_trend = self.feature_engines[coin_id].get_secular_trend();
            let is_bear = self.feature_engines[coin_id].is_macro_bear();
            let is_bull = self.feature_engines[coin_id].is_macro_bull();

            let bear_signal = is_bear && macro_trend < -dynamic_ema_thr;
            let bull_signal = is_bull && macro_trend > dynamic_ema_thr;

            let is_confirmed_downtrend = bear_signal && !bull_signal;
            let is_confirmed_uptrend = bull_signal && !bear_signal;

            regg!(self, "ema_trend", micro_trend);
            reg3!(self, coin_id, sym, sym_gen, "ema_trend_swing", macro_trend);
            // R5-A1: z CANÓNICA del macro-trend (spread EMA9/21 tipificado
            // con la volatilidad medida — el mismo ema_spread_z del piso
            // D-756). El consumidor vivo del conformal la prefiere: con el
            // trend CRUDO (fracción O(1e-3)) su acuerdo tanh(−z·trend/2)
            // era ≈0.005 — el fallback escalar estaba MUDO. Escritor y
            // lector entran en el MISMO commit (regla #613).
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "ema_trend_swing_z",
                crate::diffusion::ema_spread_z(
                    macro_trend,
                    atr_pct,
                    crate::diffusion::EMA_FAST_BARS,
                    crate::diffusion::EMA_SLOW_BARS,
                ),
            );
            // D-756: el signo de la tendencia superior se decidía con un
            // literal de 10 pb. Diez puntos básicos son un desplazamiento
            // enorme en un símbolo tranquilo y ruido puro en uno volátil. Se
            // exige significación al 95 % sobre la distancia a la EMA de 2 h,
            // tipificada con la volatilidad medida — el mismo criterio que ya
            // usan los escudos macro de más abajo.
            let z_higher_dir = crate::diffusion::ema_distance_z(
                higher_trend,
                atr_pct,
                crate::diffusion::EMA_TREND_BARS,
            );
            // D-758 — LOS CUATRO EJES DE TENDENCIA, TIPIFICADOS UNA SOLA VEZ Y
            // CADA UNO EN SU PROPIA ESCALA.
            //
            // QUÉ ESTABA MAL: los escudos de momento adverso comparaban los
            // cuatro ejes contra fracciones crudas (0,00005 / 0,00010 /
            // 0,00015 / 0,00040 / 0,0010 / 0,0020). Ninguna depende del
            // instrumento ni de su volatilidad, y —peor— se aplicaban a
            // magnitudes de escalas DISTINTAS: `micro_trend` es un diferencial
            // de EMAs por TICK, `macro_trend` uno de EMAs de vela de 1 min, y
            // `higher_trend`/`secular_trend` son distancias a las EMAs de 2 h y
            // 12 h. Cuatro escalas, y umbrales del mismo orden para todas.
            //
            // QUÉ GARANTIZA: cada eje se tipifica con la σ de SU propia escala
            // —la medida por tick para el micro (D-758), la del ATR de 1 min
            // para los tres de vela— y con la desviación estacionaria que le
            // corresponde según sus periodos. A partir de aquí los cuatro
            // hablan el mismo idioma, el de las desviaciones típicas, y pueden
            // compararse y combinarse entre sí.
            let z_micro = match self.feature_engines[coin_id].sigma_retorno_tick() {
                Some(sd) => {
                    let escala = sd
                        * crate::diffusion::ema_spread_sd(
                            crate::stateful_engine::TICK_EMA_FAST_BARS,
                            crate::stateful_engine::TICK_EMA_SLOW_BARS,
                        );
                    if escala > 0.0 && micro_trend.is_finite() {
                        micro_trend / escala
                    } else {
                        0.0
                    }
                }
                None => 0.0,
            };
            let z_macro = crate::diffusion::ema_spread_z(
                macro_trend,
                atr_pct,
                crate::diffusion::EMA_FAST_BARS,
                crate::diffusion::EMA_SLOW_BARS,
            );
            let z_secular = crate::diffusion::ema_distance_z(
                secular_trend,
                atr_pct,
                crate::diffusion::EMA_MACRO_BARS,
            );

            // INVARIANTE DE MOMENTUM ADVERSO MULTIESCALA (#564 + D-758, unificado Ola XLI·D5):
            // UNA sola definición viva. Antes coexistían los ocho literales en pb de las
            // ramas 1/4 y el Stouffer-z95 del tensor decidiendo lo mismo con otra verdad.
            // Ejes tipificados: UNO SOLO que grite (z > Z95) o VARIOS que susurren
            // (Stouffer Σz/√k > Z95); el eje secular (12 h) sigue siendo veto del veto.
            let z95_adv = crate::diffusion::Z95;
            let ejes_adv = [z_micro, z_macro, z_higher_dir];
            let stouffer_adv = ejes_adv.iter().sum::<f64>() / (ejes_adv.len() as f64).sqrt();
            #[allow(unused_assignments)]
            let mut is_adverse_momentum_short = false;
            #[allow(unused_assignments)]
            let mut is_adverse_momentum_long = false;
            {
                is_adverse_momentum_short = (ejes_adv.iter().any(|z| *z > z95_adv)
                    || stouffer_adv > z95_adv)
                    && z_secular > -z95_adv;
                is_adverse_momentum_long = (ejes_adv.iter().any(|z| *z < -z95_adv)
                    || stouffer_adv < -z95_adv)
                    && z_secular < z95_adv;
            }
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "trend_direction",
                if z_higher_dir.abs() > crate::diffusion::Z95 {
                    higher_trend.signum()
                } else if macro_trend > 0.0 {
                    1.0
                } else if macro_trend < 0.0 {
                    -1.0
                } else {
                    0.0
                },
            );
            let buy_vol = coin.agg_buy_vol.load(Ordering::Relaxed);
            let sell_vol = coin.agg_sell_vol.load(Ordering::Relaxed);
            let total_vol_cvd = buy_vol + sell_vol;
            let rolling_cvd = if total_vol_cvd > 0.0 {
                (buy_vol - sell_vol) / total_vol_cvd
            } else {
                0.0
            };
            // (Ola XLII·A3a) Z-TIPIFICACIÓN DEL CVD: media y segundo momento
            // EWMA (memoria ~500 eventos) convierten los literales en
            // puntos básicos de los gates de flujo en lecturas de SU PROPIA
            // distribución. cvd_z_warm=false durante el calentamiento: los
            // gates caen al literal histórico (fail-safe documentado, doctrina
            // del escudo L2 D-475: sin σ no se inventa umbral).
            //
            // Ola XLIV: momentos CORREGIDOS por sesgo (las EWMAs arrancan en
            // 0) y calentamiento de 30 eventos efectivos. Antes `sd > 1e-4`
            // se cumplía tras UN evento y el z salía ≈ ±22: el veto de CVD se
            // disparaba en cada arranque y al inicio de cada backtest.
            const ALPHA_CVD: f64 = 0.002;
            {
                let peso = coin.cvd_ewma_peso.load(Ordering::Relaxed);
                let (new_mean, new_peso) = crate::calibration::ewma_con_peso(
                    rolling_cvd,
                    coin.cvd_mean_ewma.load(Ordering::Relaxed),
                    peso,
                    ALPHA_CVD,
                );
                let (new_sq, _) = crate::calibration::ewma_con_peso(
                    rolling_cvd * rolling_cvd,
                    coin.cvd_sq_ewma.load(Ordering::Relaxed),
                    peso,
                    ALPHA_CVD,
                );
                coin.cvd_mean_ewma.store(new_mean, Ordering::Relaxed);
                coin.cvd_sq_ewma.store(new_sq, Ordering::Relaxed);
                coin.cvd_ewma_peso.store(new_peso, Ordering::Relaxed);
            }
            let cvd_momentos = crate::calibration::momentos_ewma_corregidos(
                coin.cvd_mean_ewma.load(Ordering::Relaxed),
                coin.cvd_sq_ewma.load(Ordering::Relaxed),
                coin.cvd_ewma_peso.load(Ordering::Relaxed),
                ALPHA_CVD,
            )
            .filter(|(_, sd)| sd.is_finite() && *sd > 1e-4);
            let cvd_z_warm = cvd_momentos.is_some();
            let cvd_z = match cvd_momentos {
                Some((cvd_mean, cvd_sd)) => (rolling_cvd - cvd_mean) / cvd_sd,
                None => 0.0,
            };
            let ofi = self.feature_engines[coin_id].ofi_model.ema_ofi;

            let obi_norm = (current_obi / dynamic_obi_thr).clamp(-1.5, 1.5);
            let ofi_norm = (ofi / dynamic_ofi_thr).clamp(-1.5, 1.5);
            // CL-78 (F3.7-01): con spot, `vecm_zscore` es el z de la base
            // b = (F − S)/F contra SU media y SU dispersión (promedios
            // temporales por nodo de la malla, leídos a la τ dominante, la
            // misma con que StatArb elige el nodo de su prueba de reversión;
            // piso de σ = un tick relativo; ver
            // `base_z`). Antes era el NIVEL de la
            // base entre el ATR del futuro: una prima constante votaba
            // reversión en cada evento. Sin una τ de historia, 0 (abstención).
            // CL-78 (F3.7-01): con spot, `vecm_zscore` es el z de la base
            // b = (F − S)/F contra SU media y SU dispersión (promedios
            // temporales por nodo de la malla, leídos a la τ dominante, la
            // misma con que StatArb elige el nodo de su prueba de reversión;
            // piso de σ = un tick relativo; ver `base_z`).
            // CL-79: con el spot caducado (> TTL) también 0: no hay base.
            // F1-050: Sin spot (spot_presente = false o !spot_fresco), NO existe
            // base futuro-spot. Se publica 0.0 («sin dato») para que
            // JohansenVecmEngine::is_operable_for_coin se declare inoperable
            // (LG8-145-03) y no aliase espuriamente pos_dev como cointegración.
            // Erradica la divergencia BT<->vivo donde el backtest (sin spot) votaba
            // reversión a la EMA mientras producción votaba la base F-S.
            let vecm_basis_z = if spot_presente && spot_fresco && mid_price > 0.0 {
                let spot_mid = (spot_bid + spot_ask) / 2.0;
                let base = (mid_price - spot_mid) / mid_price;
                let piso = self.feature_engines[coin_id].piso_resolucion / mid_price;
                self.base_z[coin_id]
                    .observar(event_time_ms, base, tau_dom, piso)
                    .map_or(0.0, |z| z.clamp(-3.0, 3.0))
            } else {
                0.0
            };
            reg3!(self, coin_id, sym, sym_gen, "vecm_zscore", vecm_basis_z);
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "cointegration_zscore",
                leader_mom.clamp(-3.0, 3.0)
            );
            let ema_macro = if self.feature_engines[coin_id].kline_ema_slow > 0.0 {
                self.feature_engines[coin_id].kline_ema_slow
            } else {
                mid_price
            };
            let pos_dev =
                ((mid_price - ema_macro) / (mid_price * atr_pct.max(0.0005))).clamp(-3.0, 3.0);
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "quantum_position_deviation",
                pos_dev
            );

            // CL-97 (F3.7-02 v2): ESCRITOR de StatArb. Veredicto de la prueba
            // de reversión de la base a la τ de decisión: z del último par y
            // cota de vida media demostrada (τ_k del nodo τ_k ≤ τ*), o z = 0
            // y t½ = ∞ sin demostración. Con el spot caducado (> TTL, CL-79)
            // la z es 0. Se publica en cada evento que llega hasta aquí y para
            // toda moneda (no con las entradas bloqueadas, que salen antes; W-5
            // de la revisión del PR #60): así una clave no queda con un
            // veredicto viejo (nodo que deja de estar maduro, spot que
            // desaparece). β = 1 fija. Sin la resolución de la base (sin spec
            // de tick) no hay voto (CL-111).
            {
                let piso_base = self.feature_engines[coin_id].piso_resolucion / mid_price;
                let eng_st = &self.statarb_ou_engines[coin_id];
                let (z_st, t_media_st) = match eng_st.veredicto(tau_dom, piso_base) {
                    Some(v) => (if spot_fresco { v.z } else { 0.0 }, v.t_media_cota_ms),
                    None => (0.0, f64::INFINITY),
                };
                let beta_st = eng_st.beta_hedge_ratio;
                reg3!(self, coin_id, sym, sym_gen, "statarb_ou_zscore", z_st);
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "statarb_half_life_ms",
                    t_media_st
                );
                regs!(self, coin_id, sym, sym_gen, "statarb_beta", beta_st);
            }

            // OLA Ω36/Ω38/Ω41/R6-C6/R7-R3-D-2: Evaluación de geometría gauge Yang-Mills y Helmholtz-Hodge en tiempo real
            // La adaptación LMS en YangMillsGaugeEngine ya es invariante a ticks inactivos (step ∝ r_j).
            // R7-R3-D-2: Constante única nombrada para TTL de frescura de buffers multiactivo (10_000 ms)
            const GEOMETRIA_MULTIACTIVO_TTL_MS: u64 = 10_000;
            // P5 (Camino Caliente): Búfer en stack fijo de 32 activos sin asignar en heap (0 bytes)
            let mut fresh_prices = [0.0f64; 32];
            let n_prices = self.latest_prices.len().min(32);
            for c in 0..n_prices {
                let last_ts = self.latest_timestamps.get(c).copied().unwrap_or(0);
                if event_time_ms.saturating_sub(last_ts) <= GEOMETRIA_MULTIACTIVO_TTL_MS {
                    fresh_prices[c] = self.latest_prices[c];
                }
            }
            let (ym_action, ym_currents) = self.yang_mills_engine.update_and_calculate_curvature(&fresh_prices[..n_prices]);
            let ym_metrics = self.yang_mills_engine.current_metrics();
            // R6-A13: Semántica no ambigua para monedas fuera de la matriz gauge (clave explícita yang_mills_current_absent)
            let (ym_coin_current, ym_current_absent) = if coin_id < ym_currents.len() {
                (ym_currents[coin_id], 0.0)
            } else {
                (0.0, 1.0)
            };
            regg!(self, "yang_mills_action", ym_action);
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "yang_mills_active_triangles",
                ym_metrics.active_triangles as f64
            );
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "yang_mills_current",
                ym_coin_current
            );
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "yang_mills_current_absent",
                ym_current_absent
            );

            // OLA Ω37/Ω38/Ω41: Descomposición ortogonal de Helmholtz-Hodge sobre flujos cruzados L2/L3 reales
            // (R6-A1/C1 resuelto: usa matriz de flujo cruzado microestructura asimétrica OFI x Retorno)
            // P5 (Camino Caliente): Búfers en stack fijos sin asignar en heap (0 bytes)
            let mut fresh_ofis = [0.0f64; 32];
            let mut fresh_returns = [0.0f64; 32];
            let n_flows = self
                .latest_ofis
                .len()
                .min(self.latest_returns.len())
                .min(32);
            for c in 0..n_flows {
                let last_ts = self.latest_timestamps.get(c).copied().unwrap_or(0);
                if event_time_ms.saturating_sub(last_ts) <= GEOMETRIA_MULTIACTIVO_TTL_MS {
                    fresh_ofis[c] = self.latest_ofis[c];
                    fresh_returns[c] = self.latest_returns[c];
                }
            }
            let (hodge_curl_share, hodge_grad_energy, hodge_curl_energy) = if let Some((
                flow_mat,
                n_nodes,
            )) =
                feature_engine::HelmholtzHodgeFlowEngine::build_cross_microstructure_flow_matrix(
                    &fresh_ofis[..n_flows],
                    &fresh_returns[..n_flows],
                ) {
                if let Some((decomp, _potentials)) =
                    self.hodge_flow_engine.decompose(&flow_mat, n_nodes)
                {
                    (
                        decomp.curl_share,
                        decomp.gradient_energy,
                        decomp.curl_energy,
                    )
                } else {
                    (0.0, 0.0, 0.0)
                }
            } else {
                (0.0, 0.0, 0.0)
            };
            reggc!(self, coin_id, "hodge_curl_share", hodge_curl_share);
            regg!(self, "hodge_gradient_energy", hodge_grad_energy);
            regg!(self, "hodge_curl_energy", hodge_curl_energy);

            // OLA Ω139: Variedades de Kähler y Conjetura de Hodge (geometría compleja multiactivo)
            let (_kh_metrics, kh_currents) = self
                .kahler_hodge_engine
                .update_and_calculate_manifold(&fresh_prices[..n_prices], &fresh_ofis[..n_flows]);
            let (kh_coin_current, kh_current_absent) = if coin_id < kh_currents.len() {
                (kh_currents[coin_id], 0.0)
            } else {
                (0.0, 1.0)
            };
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "kahler_restoring_current",
                kh_coin_current
            );
            reg3!(
                self,
                coin_id,
                sym,
                sym_gen,
                "kahler_current_absent",
                kh_current_absent
            );

            // OLA Ω140: Espectro de Ceros de Riemann Zeta y Matrices Aleatorias Cuánticas GUE (Montgomery-Odlyzko)
            if let Some(rz_engine) = self.riemann_zeta_gue_engines.get_mut(coin_id) {
                let energy_obs = (mid_price * (1.0 + ofi_value * 0.01)
                    + hawkes_ratio_real * spread_val)
                    .max(1e-9);
                let gue_state = rz_engine.observe_energy_level(energy_obs);
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "riemann_gue_conviction",
                    gue_state.gue_conviction_modulation
                );
            }

            // OLA Ω141: Conjetura de Birch y Swinnerton-Dyer (Curvas Elípticas de Weierstrass y Rango Analítico L(E, 1))
            if let Some(bsd_engine) = self.bsd_engines.get_mut(coin_id) {
                let bsd_metrics = bsd_engine.observe_phase_point(pos_dev, ofi_norm);
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "bsd_restoring_current",
                    bsd_metrics.bsd_restoring_current
                );
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "bsd_conviction_modulation",
                    bsd_metrics.bsd_conviction_modulation
                );
            }

            // OLA Ω142: Teorema del Índice de Atiyah-Singer y Modos Cero del Operador de Dirac
            if let Some(dirac_engine) = self.dirac_engines.get_mut(coin_id) {
                let dirac_metrics = dirac_engine.observe_spinor_state(pos_dev, ofi_norm);
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "dirac_chiral_current",
                    dirac_metrics.chiral_anomaly_current
                );
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "dirac_conviction_modulation",
                    dirac_metrics.dirac_conviction_modulation
                );
            }

            // OLA Ω143: Transporte Óptimo de Wasserstein-Kantorovich W_2 y Dinámica de Benamou-Brenier
            let shape_def = if let Some(wk_engine) = self.wasserstein_engines.get_mut(coin_id) {
                let spectral_coord = pos_dev + 0.50 * ofi_norm;
                let wk_metrics = wk_engine.observe_spectral_measure(spectral_coord);

                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "wasserstein_barycenter_velocity",
                    wk_metrics.barycenter_transport_velocity
                );
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "wasserstein_conviction_modulation",
                    wk_metrics.wasserstein_conviction_modulation,
                );
                wk_metrics.shape_deformation_energy
            } else {
                0.0
            };

            // OLA Ω220 (Átomo 4.3): Persistencia Topológica TDA & Números de Betti
            let (tda_void_risk, _tda_b0, _tda_b1, _tda_entropy) =
                if let Some(tda_engine) = self.topological_engines.get_mut(coin_id) {
                    let ret = self.latest_returns.get(coin_id).copied().unwrap_or(0.0);
                    let m = tda_engine.observe(ret, ofi_norm, spread_pct);
                    reggc!(self, coin_id, "tda_betti_0", m.betti_0);
                    reggc!(self, coin_id, "tda_betti_1", m.betti_1);
                    reggc!(
                        self,
                        coin_id,
                        "tda_persistent_entropy",
                        m.persistent_entropy
                    );
                    reggc!(self, coin_id, "tda_void_risk", m.void_risk);
                    (m.void_risk, m.betti_0, m.betti_1, m.persistent_entropy)
                } else {
                    (0.0, 1.0, 0.0, 0.0)
                };

            // OLA Ω220 (Átomo 4.3): Evaluación Pre-Trade de la Compuerta Adversarial RedTeam
            let same_side_depth = if ofi_norm >= 0.0 {
                bid_qty * bid
            } else {
                ask_qty * ask
            };
            let median_depth = (bid_qty * bid + ask_qty * ask).max(100.0);
            let cancellation_ratio = 0.15;
            let bbo_to_l2 = 1.2;

            let (puntos_compra, red_team_long) = self.red_team_gate.evaluar_con_puntuacion(
                true,
                spread_pct,
                atr_pct,
                ofi_norm,
                same_side_depth,
                median_depth,
                cancellation_ratio,
                bbo_to_l2,
                tda_void_risk,
                shape_def,
            );
            let (puntos_venta, red_team_short) = self.red_team_gate.evaluar_con_puntuacion(
                false,
                spread_pct,
                atr_pct,
                ofi_norm,
                same_side_depth,
                median_depth,
                cancellation_ratio,
                bbo_to_l2,
                tda_void_risk,
                shape_def,
            );

            let (rt_comp_risk, rt_clearance_long, rt_veto_long) = match red_team_long {
                Ok(c) => (c.compound_risk, 1.0, 0.0),
                Err(_) => (1.0, 0.0, 1.0),
            };
            let (rt_clearance_short, rt_veto_short) = match red_team_short {
                Ok(_) => (1.0, 0.0),
                Err(_) => (0.0, 1.0),
            };

            // La nota por lado se mide aparte. La referencia de RedTeam no cambia.
            let (generacion, observador) = &mut self.paredes[coin_id];
            let paredes = if *generacion == sym_gen {
                observador.medir(
                    event_time_ms,
                    &self.red_team_gate,
                    atr_pct,
                    tda_void_risk,
                    shape_def,
                )
            } else {
                None
            };
            // Los cinco diagnósticos del libro tienen claves propias. La falta
            // de evidencia no equivale a aprobar ni a vetar una orden.
            let diagnostico_paredes = |i: usize| {
                let Some(c) = paredes.and_then(|l| l.riesgos[i]) else {
                    return (f64::NAN, 0.0, 0.0);
                };
                let pasa = self.red_team_gate.veredicto(c).is_ok() as u8 as f64;
                (c.compound_risk, pasa, 1.0 - pasa)
            };
            let (paredes_riesgo_compuesto, paredes_aprueba_compra, paredes_veto_compra) =
                diagnostico_paredes(0);
            let (_, paredes_aprueba_venta, paredes_veto_venta) = diagnostico_paredes(1);
            reggc!(
                self,
                coin_id,
                "paredes_riesgo_compuesto",
                paredes_riesgo_compuesto
            );
            reggc!(
                self,
                coin_id,
                "paredes_aprueba_compra",
                paredes_aprueba_compra
            );
            reggc!(
                self,
                coin_id,
                "paredes_aprueba_venta",
                paredes_aprueba_venta
            );
            reggc!(self, coin_id, "paredes_veto_compra", paredes_veto_compra);
            reggc!(self, coin_id, "paredes_veto_venta", paredes_veto_venta);
            let compra = paredes.and_then(|l| l.nota(true));
            let venta = paredes.and_then(|l| l.nota(false));
            regc!(self, coin_id, "paredes_compra", compra.unwrap_or(f64::NAN));
            regc!(self, coin_id, "paredes_venta", venta.unwrap_or(f64::NAN));

            reggc!(self, coin_id, "red_team_compound_risk", rt_comp_risk);
            reggc!(self, coin_id, "red_team_clearance_long", rt_clearance_long);
            reggc!(
                self,
                coin_id,
                "red_team_clearance_short",
                rt_clearance_short
            );
            reggc!(self, coin_id, "red_team_veto_long", rt_veto_long);
            reggc!(self, coin_id, "red_team_veto_short", rt_veto_short);

            // OLA Ω53: Ecuaciones del Milenio - Hidrodinámica de Navier-Stokes y Número de Reynolds L2/L3
            if let Some(ns_engine) = self.navier_stokes_engines.get_mut(coin_id) {
                let tick_vol = self.feature_engines[coin_id].ultima_cantidad_trade;
                let _re_raw = ns_engine.update(feature_engine::NavierStokesInput {
                    bid_price: bid,
                    ask_price: ask,
                    bid_qty,
                    ask_qty,
                    trade_qty: tick_vol,
                    atr_pct,
                    event_time_ms,
                });
                let laminar_share = ns_engine.laminar_share;
                reggc!(
                    self,
                    coin_id,
                    "navier_reynolds_number",
                    ns_engine.ewma_reynolds
                );
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "navier_laminar_share",
                    laminar_share
                );
                reg3!(
                    self,
                    coin_id,
                    sym,
                    sym_gen,
                    "kinematic_viscosity",
                    ns_engine.kinematic_viscosity
                );
            }

            // #625 (Ola 46) — EL SLOT HAWKES DEL PPO LLEVA LA EXCITACIÓN
            // REAL λ/μ̂. La decisión de consejo abierta desde #554 se
            // ejecuta: el slot 2 llevaba la magnitud del OBI con nombre
            // de Hawkes (el proxy de aceleración que CERT-M2-C02
            // erradicó); ahora lleva el exceso de λ/μ̂ sobre el estado
            // estacionario (misma semántica que #582/#617), saturado con
            // tanh y firmado por el flujo: en régimen normal el slot es 0
            // (sin opinión), en cascada ±1. La política adaptada a la
            // distribución vieja queda invalidada — esta ola corre con
            // ORÁCULO T-1 propio antes del merge.
            // F1-048: Dead-bands tipificadas con cuantiles locales y volatilidad medida.
            // En lugar de umbrales hardcodeados (0.05 para OBI/OFI y 0.0005 para macro_trend),
            // se evalúa la significación relativa a los cuantiles dinámicos (dynamic_obi_thr, dynamic_ofi_thr)
            // y la tipificación z del macro-trend (z_macro) frente a la volatilidad medida ATR.
            let obi_thr_band = (dynamic_obi_thr * 0.50).max(1e-4);
            let ofi_thr_band = (dynamic_ofi_thr * 0.50).max(1e-4);
            let dir_flow_sign = if current_obi.abs() > obi_thr_band {
                current_obi.signum()
            } else if ofi.abs() > ofi_thr_band {
                ofi.signum()
            } else {
                z_macro.signum()
            };
            let dir_hawkes_excitacion =
                excitacion_hawkes_norm(hawkes_ratio_real) * dir_flow_sign;
            let regime_code = ((hurst_val - 0.50) * 2.0).clamp(-1.0, 1.0);
            let dir_regime = regime_code
                * (if z_macro.abs() > 0.50 {
                    z_macro.signum()
                } else {
                    dir_flow_sign
                });
            // D-643 (DÉCIMA OLA): el gen `min_confidence_btc` entra acotado a sus
            // bounds [0,50; 0,95] (`clamp_slot`). El `.max(0.70).clamp(0.70, 0.90)`
            // de lectura anulaba la parte de la banda que la evolución explora.
            let tensor_min_conf = self
                .arena
                .config
                .min_confidence_btc
                .load(Ordering::Relaxed);
            let ppo_state = [
                ofi_norm,
                obi_norm,
                dir_hawkes_excitacion,
                lead_lag_div.clamp(-1.5, 1.5),
                dir_regime,
            ];
            let ppo_score = self.ppo_engine.evaluate_policy(&ppo_state);
            // 70% política PPO aprendida + 30% flujo acumulado CVD
            let micro_score: f64 = (ppo_score * 0.70 + rolling_cvd * 0.30).clamp(-1.0, 1.0);

            // ── BACKTEST ADAPTATIVO & CIERRE M2-C05 ─────────────────────────────
            // Detección honesta de libro ausente: un libro solo está ausente si NO hay
            // liquidez en los niveles bid/ask ((bid_qty + ask_qty) <= 1e-9 o cantidades no positivas).
            // OBI ≈ 0 (|obi| < 0.005) es un libro BALANCEADO normal en pares líquidos (BTC, ETH),
            // NUNCA un libro ausente. Confundirlo provocaba bypass espurio de PPO y gates en vivo.
            let book_absent = (bid_qty + ask_qty) <= 1e-9 || bid_qty <= 0.0 || ask_qty <= 0.0;
            let adaptive_micro_score = if book_absent {
                // Sin libro real (trade-only): CVD del flujo de trades (dirección agresora ×
                // volumen) ES la señal de microestructura disponible.
                rolling_cvd.clamp(-1.0, 1.0)
            } else {
                micro_score
            };

            // FIX SESGO ML (auditoría): el forest entrenado con features de
            // libro predice 0.337-0.476 cuando 5/12 micro-features son cero
            // — sesgo bearish sistemático que bloquea toda señal Long. Con
            // libro ausente, RE-CENTRAR la predicción: si el forest dice
            // "menos de 0.5", eso es su offset, no su señal. Normalizamos
            // mapeando el rango observado [0.35, 0.50] a [0.30, 0.70] para
            // restaurar simetría direccional.
            // D-735 (DÉCIMA OLA · auditoría integral): SIN AMPLIFICACIÓN
            // ASIMÉTRICA DE LA PROBABILIDAD.
            //
            // Aquí se doblaba la distancia a la neutralidad SÓLO en el lado
            // bajista (`ml_prob < 0,50`) cuando falta el libro, y el comentario
            // afirmaba lo contrario —«re-centrar para restaurar simetría
            // direccional»—: con ml = 0,35 la transformación daba 0,20, no 0,30.
            // El consumidor largo comparaba el valor CRUDO contra su umbral y el
            // corto el valor DUPLICADO contra el suyo, de modo que un umbral corto
            // de 0,30 disparaba en realidad con ml < 0,40. Como sin libro (todo
            // evento de trade en producción, antes de D-707) esa rama era la
            // habitual, el efecto era un sesgo estructural a corto en la misma
            // magnitud que el motor usa para decidir.
            //
            // El sesgo del bosque cuando faltan features no se corrige con una
            // recta ad hoc en el consumidor: se corrige recalibrando el modelo
            // —`calibration::PlattCalibrator` existe para eso— o no inyectando
            // features sintéticas de libro (D-707).
            let ml_prob_adaptive = ml_prob;

            // S-08 — DES-DUPLICACIÓN: scalp y swing son ALIASES del consenso
            // continuo — evaluarlos por separado gastaba 42 evaluaciones de
            // estrategia por tick para obtener 1 señal idéntica. Ahora UNA
            // sola evaluación; las tres referencias son Copys del mismo valor.
            let tensor_cont = self
                .tensor_orchestrator
                .evaluate_continuous_consensus_for_coin(coin_id, &sym);

            let tensor_boost = match tensor_cont.signal {
                SignalType::Long => tensor_cont.net_confidence.clamp(0.0, 1.0),
                SignalType::Short => -tensor_cont.net_confidence.clamp(0.0, 1.0),
                SignalType::Flat => 0.0,
            };

            // F1-048: Reparto de peso residual entre NN y consenso tensorial derivado
            // de la habilidad estadística medida de Brier (skill_z del ensamble).
            // Retirado el adjetivo erróneo «Bayesiana».
            // En cold start o z = 0.0 (sin habilidad demostrada), reparte exactamente 60%/40% canónico.
            // Con z > 0 (habilidad demostrada sobre la tasa base), w_frac_ml sube suavemente hasta 0.70.
            // Con z < 0 (ensamble ruidoso o descalibrado), w_frac_ml baja suavemente hasta 0.30,
            // cediendo peso al consenso tensorial continuo.
            let w_micro = self
                .arena
                .config
                .weight_obi
                .load(Ordering::Relaxed)
                .clamp(0.1, 0.8);
            let remaining = 1.0 - w_micro;
            let skill_z = if coin_id < self.ensembles.len() {
                self.ensembles[coin_id].skill_z().unwrap_or(0.0)
            } else {
                self.ensemble.skill_z().unwrap_or(0.0)
            };
            let w_frac_ml = (0.50 + 0.20 / (1.0 + (-skill_z).exp())).clamp(0.30, 0.70);
            let w_nn = remaining * w_frac_ml;
            let w_tensor = remaining * (1.0 - w_frac_ml);
            // Consenso de las voces (TG_CONSENSO=voces): la nota usa su consenso neto,
            // sin el corte de la rama 11, y los modelos sólo pesan si demuestran acierto.
            // Apagado, los cuatro valores son los de arriba.
            let (w_micro, w_nn, w_tensor, tensor_boost) = if self.tensor_orchestrator.solo_voces() {
                let (flujo, modelos, voces) = pesos_de_voces(skill_z);
                let neto = self
                    .tensor_orchestrator
                    .consenso_neto(coin_id)
                    .clamp(-1.0, 1.0);
                (flujo, modelos, voces, neto)
            } else {
                (w_micro, w_nn, w_tensor, tensor_boost)
            };
            let raw_composite =
                adaptive_micro_score * w_micro + nn_score * w_nn + tensor_boost * w_tensor;
            let composite_score: f64 = (raw_composite * hebbian_mult).clamp(-1.0, 1.0);
            self.diag_dir.record_evaluation(
                composite_score,
                ml_prob,
                [
                    adaptive_micro_score * w_micro * hebbian_mult,
                    nn_score * w_nn * hebbian_mult,
                    tensor_boost * w_tensor * hebbian_mult,
                ],
                tensor_cont.signal,
            );

            // U-2 (MOTOR UNIVERSAL CONTINUO): lo que fue la rama "scalp" es la
            // LECTURA DE BANDA RÁPIDA del continuo (τ corto: microestructura,
            // flujo del libro, triggers de sub-segundo). Lo que fue "swing" es
            // la LECTURA DE BANDA LENTA (τ largo: tendencia, EMAs, stretch).
            // No son estrategias: son dos vistas del MISMO espectro temporal
            // (doctrina F8). La fusión final arbitra el ESPECTRO (banda más
            // cercana a τ dominante), no una etiqueta de horizonte.
            // D-756 — SE ALIMENTA LA DISTRIBUCIÓN MEDIDA. Los umbrales que
            // este mismo tick ha usado se leyeron ANTES (más arriba), con el
            // estado anterior del estimador: una magnitud no puede participar
            // en el cálculo del umbral que la juzga.
            self.cuantiles[coin_id].update(ofi, current_obi, composite_score, atr_pct);

            let mut fast_intent = SignalIntent::flat();
            // CL-85 (F3.2-05): τ_k de la rama 11 cuando decide con el
            // veredicto espectral; `tau_de_la_orden` no la mueve.
            let mut tau_rama_11_fija: Option<u64> = None;
            // CL-91: la τ y la sonda de la orden de la banda rápida.
            let mut orden_rapida: Option<OrdenDeBanda> = None;
            let micro_tau = self
                .temporal_spectrum
                .get(coin_id)
                .map(|s| s.micro_resonant_tau_ms())
                .unwrap_or(30_000.0);
            // Modo Espectral de Alta Frecuencia / Onda Micro (τ continuo acotado al suelo de viabilidad física TAU_ANCHOR_FAST_MS):
            let fast_duration_ms = (micro_tau.clamp(quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS, 1_800_000.0)).round() as u64;
            let spread_pct = if mid_price > 0.0 {
                (ask - bid) / mid_price
            } else {
                0.0
            };
            // D-755 — EL FILTRO DE HORQUILLA SALE DEL INSTRUMENTO Y DEL
            // HORIZONTE, NO DE DOS NÚMEROS.
            //
            // QUÉ ESTABA MAL: `(atr_pct·0,25).clamp(0,0006; 0,0025)`. Los dos
            // extremos son absolutos y no dependen del instrumento. Un símbolo
            // cuyo TICK vale más de 6 pb del precio no puede cotizar NUNCA una
            // horquilla por debajo del suelo: el filtro lo declaraba inviable
            // siempre, aun con el libro en su mejor estado posible. Y en un
            // símbolo de tick fino el techo de 25 pb dejaba pasar horquillas
            // que se comen varias veces el recorrido que la operación
            // persigue. El factor 0,25 sobre el ATR tampoco decía de dónde
            // salía ese cuarto.
            //
            // QUÉ GARANTIZA: dos magnitudes medidas.
            //  · SUELO — el TICK del símbolo relativo al precio
            //    (`symbol_registry`). Es la rejilla de cotización: ninguna
            //    horquilla puede ser menor, así que rechazar por debajo de
            //    ella es rechazar el mejor libro que el exchange permite.
            //  · TECHO — lo que deja la aritmética del viaje de ida y vuelta.
            //    Cruzar la horquilla y pagar las dos comisiones publicadas
            //    tiene que dejar algo del recorrido alcanzable a τ. El
            //    recorrido alcanzable es el MENOR entre lo que el motor
            //    persigue (`tp_at_tau`) y lo que la difusión puede entregar a
            //    ese horizonte (σ(τ) con el Hurst MEDIDO): si el objetivo es
            //    ambicioso pero el mercado no se mueve tanto, manda el
            //    mercado, y al revés. No hay fracción inventada: la fracción
            //    la impone el propio recorrido.
            let spec_simbolo = quantum_arena::symbol_registry::try_spec(coin_id);
            let tick_pct = spec_simbolo
                .as_ref()
                .map(|s| s.tick_size)
                .filter(|t| t.is_finite() && *t > 0.0)
                .map(|t| t / mid_price.max(1e-12))
                .unwrap_or(0.0);
            let friccion_ida_vuelta = spec_simbolo
                .as_ref()
                .map(|s| (s.maker_fee + s.taker_fee).max(0.0))
                .unwrap_or(0.0);
            // σ(τ): ley de escala de la difusión. σ(1 min) sale del ATR
            // relativo (factor de Parkinson) y se lleva a τ elevando el
            // cociente de horizontes al exponente de Hurst medido — la misma
            // ley fraccionaria que ya gobierna la geometría TP/SL del motor.
            let sigma_tau = crate::diffusion::sigma_from_atr(atr_pct)
                * (tau_dom / 60_000.0)
                    .max(1e-9)
                    .powf(hurst_val.clamp(0.05, 0.95));
            let recorrido_alcanzable = self
                .arena
                .config
                .tp_at_tau(tau_dom)
                .min(sigma_tau)
                .max(0.0);
            // Átomo 4.1 (Ola Omega220): Modulación hidrodinámica Navier-Stokes sobre fricción y spread
            let ns_laminar = self.navier_stokes_engines.get(coin_id)
                .map(|ns| ns.laminar_share)
                .filter(|s| s.is_finite() && *s >= 0.0)
                .unwrap_or(1.0);
            let friccion_hidrodinamica = friccion_ida_vuelta * (1.0 + (1.0 - ns_laminar.clamp(0.0, 1.0)) * 0.5);
            let dynamic_max_spread =
                (recorrido_alcanzable - friccion_hidrodinamica).max(tick_pct);
            let spread_ok = spread_pct <= dynamic_max_spread;

            // MOD2/7-014 / Ω99: clasificación continua de Hurst adaptada a la densidad muestral N.
            let hurst_samples = self.feature_engines[coin_id].hurst.samples();
            let (hurst_anti_thr, hurst_pers_thr) = dynamic_hurst_thresholds(hurst_samples);
            let is_anti_persistent = hurst_val < hurst_anti_thr;
            let is_persistent = hurst_val > hurst_pers_thr;

            // D-743: la VIABILIDAD de una entrada —que haya volatilidad que
            // recorrer, que el spread no se coma el recorrido y que la reentrada
            // no esté en enfriamiento— es una condición del MERCADO, no de la
            // banda que produjo la señal. Se calcula aquí, una vez, y la
            // comparten las dos lecturas del espectro (ver `puertas_del_continuo`).
            // D-754 — EL ENFRIAMIENTO ES TIEMPO, Y SU BASE ES UN HORIZONTE.
            //
            // QUÉ ESTABA MAL: `can_open_position(600)` contaba 600 TICKS. En
            // un tape denso son segundos; en uno ralo, horas. La misma línea
            // significaba cosas que diferían en tres órdenes de magnitud según
            // el símbolo, la hora del día y el entorno —vivo contra forense—,
            // de modo que el backtest medía una política distinta de la que
            // corre en producción.
            //
            // D-754 / Ω87 (Ficha #725) — ENFRIAMIENTO MULTIESCALA Y DESASFIXIA TEMPORAL.
            //
            // QUÉ ESTABA MAL: Si una posición cerraba con τ lento (p.ej. 4 h ó 12 h),
            // `tau_cierre` fijaba `enfriamiento_base_ms` en 4 ó 12 horas de forma
            // incondicional. Incluso tras un trade ganador (racha = 0), `requerido`
            // permanecía en 4–12 horas, congelando todas las bandas operables
            // (incluyendo micro-escalas vivas de τ ≈ 30 s) y silenciando el activo
            // por horas enteras (trampa de escala asimétrica).
            //
            // QUÉ GARANTIZA: El enfriamiento base desacopla las escalas dinámicas:
            // la base es el menor entre el horizonte del cierre previo (`tau_cierre`)
            // y la escala dominante viva del mercado (`tau_dom`). Si el trade previo
            // fue lento (4 h) pero el mercado resuena rápido (30 s), la descorrelación
            // activa se mide contra `tau_dom`, liberando inmediatamente las bandas
            // de alta frecuencia sin asfixia temporal cruzada.
            let enfriamiento_base_ms = {
                let tau_cierre = self.feature_engines[coin_id].tau_ultimo_cierre_ms;
                if tau_cierre > 0 {
                    (tau_cierre as f64).min(tau_dom)
                } else {
                    tau_dom
                }
            };
            let cooldown_ok =
                self.feature_engines[coin_id].can_open_position_ms(enfriamiento_base_ms);
            let atr_ok = atr_pct > dynamic_atr_min;
            // Átomo 4.1: Filtro anti-whipsaw por divergencia modal Koopman/DMD
            // Si el autovalor dominante de Koopman tiene modulo > 1.15 y ángulo próximo a Nyquist (> 2.85 rad),
            // el mercado está en régimen alternante explosivo de alta frecuencia (whipsaw tick-a-tick).
            let fe = &self.feature_engines[coin_id];
            let koopman_whipsaw = fe.koopman_modulo.is_finite()
                && fe.koopman_angulo.is_finite()
                && fe.koopman_modulo > 1.15
                && fe.koopman_angulo > 2.85;
            let viable_para_entrar = atr_ok && spread_ok && cooldown_ok && !koopman_whipsaw;
            // D-750: cuando el motor pasa un mes entero sin evaluar una sola
            // señal, hay que poder decir POR CUÁL de las tres condiciones. El
            // diagnóstico de abajo vive dentro del bloque viable, así que
            // guarda silencio justo en el caso que hay que explicar.
            if !viable_para_entrar
                && self.trazas_diagnosticas
                && self.arena.tick_counter.load(Ordering::Relaxed) % 50_000 == 0
            {
                telemetry_server::telemetry_log!(
                    "🚧 [VIABILIDAD] tick={} INVIABLE · atr {:.6} > min {:.6}? {} · spread {:.6} ≤ max {:.6}? {} · enfriamiento? {} · koopman_whipsaw? {}",
                    self.arena.tick_counter.load(Ordering::Relaxed),
                    atr_pct,
                    dynamic_atr_min,
                    atr_ok,
                    spread_pct,
                    dynamic_max_spread,
                    spread_ok,
                    cooldown_ok,
                    koopman_whipsaw,
                );
            }
            let ema_slow_continuo = if self.feature_engines[coin_id].kline_ema_slow > 0.0 {
                self.feature_engines[coin_id].kline_ema_slow
            } else {
                self.feature_engines[coin_id].ema_slow
            };
            let cur_atr_continuo = self.feature_engines[coin_id].v_t.max(mid_price * 0.001);
            let price_stretch_continuo = if ema_slow_continuo > 0.0 {
                (mid_price - ema_slow_continuo) / cur_atr_continuo
            } else {
                0.0
            };
            // CL-71: estiramiento con el ATR de las decisiones (σ de 60 s, piso
            // de tick). Lo usan las puertas del continuo y las ramas 11 y 12.
            // `price_stretch_continuo`, con el suelo viejo de 10 pb, queda sólo
            // para las ramas 1-10 (zona de Línea E) hasta que su dueño lo migre.
            let cur_atr_decision = self.feature_engines[coin_id].get_atr_pct() * mid_price;
            let price_stretch_decision = if ema_slow_continuo > 0.0 && cur_atr_decision > 0.0 {
                (mid_price - ema_slow_continuo) / cur_atr_decision
            } else {
                0.0
            };

            if viable_para_entrar {
                // (misma banda canónica: reversión a la media ≡ anti-persistencia)
                let is_mean_reverting = is_anti_persistent;

                let price_stretch = price_stretch_continuo;
                // D-472, D-474, D-478 & LH-05 (Ola Ω95): Disciplina Antiextensión y Cero Persecución (No Chasing Law)
                // - En reversión a la media (anti-persistencia):
                //   Exige retroceso/rebote previo contra la media:
                //   Long:  price_stretch <= -0.05 && stretch_z >= -Z95 (comprar descuento, sin colapso).
                //   Short: price_stretch >=  0.05 && stretch_z <=  Z95 (vender sobreprecio, sin explosión).
                // - En tendencia (!is_mean_reverting):
                //   Erradicación de LH-05: El antiguo max_stretch_long = 0.0 obligaba a que en tendencia alcista
                //   (macro >= 0, micro >= 0, composite > 0) el precio estuviera simultáneamente por debajo de
                //   la EMA slow (price_stretch <= 0.0), una contradicción algebraica de medida nula que bloqueó
                //   el 100% (604 de 604) de las entradas tendenciales.
                //   En tendencia, la anti-persecución canónica D-621 consiste en no perseguir fuera del
                //   envolvente difusivo del 95%: |stretch_z| <= Z95.
                let stretch_z = crate::diffusion::atr_stretch_z(
                    price_stretch,
                    crate::diffusion::EMA_SLOW_BARS,
                );
                let (not_overextended_long, not_overextended_short) = if is_mean_reverting {
                    (
                        price_stretch <= -0.05 && stretch_z >= -crate::diffusion::Z95,
                        price_stretch >= 0.05 && stretch_z <= crate::diffusion::Z95,
                    )
                } else {
                    (
                        stretch_z >= -crate::diffusion::Z95 && stretch_z <= crate::diffusion::Z95,
                        stretch_z >= -crate::diffusion::Z95 && stretch_z <= crate::diffusion::Z95,
                    )
                };
                // CL-71: los mismos límites con el estiramiento de decisión, para
                // las ramas 11 y 12.
                let stretch_z_decision = crate::diffusion::atr_stretch_z(
                    price_stretch_decision,
                    crate::diffusion::EMA_SLOW_BARS,
                );
                let (not_overextended_long_decision, not_overextended_short_decision) = if is_mean_reverting {
                    (
                        price_stretch_decision <= -0.05 && stretch_z_decision >= -crate::diffusion::Z95,
                        price_stretch_decision >= 0.05 && stretch_z_decision <= crate::diffusion::Z95,
                    )
                } else {
                    (
                        stretch_z_decision >= -crate::diffusion::Z95 && stretch_z_decision <= crate::diffusion::Z95,
                        stretch_z_decision >= -crate::diffusion::Z95 && stretch_z_decision <= crate::diffusion::Z95,
                    )
                };

                // D-105: Mapeo de convicción Bayesiana calibrada (ver fn sig_conf a nivel de crate)

                // MOD2/7-014: antes `hurst_val < 0.42` — un tercer literal
                // de banda que contradecía las demás ramas. Banda canónica.
                let mut dynamic_tech_thr = self
                    .arena
                    .config
                    .tech_threshold
                    .load(Ordering::Relaxed);

                if is_anti_persistent {
                    dynamic_tech_thr *= 1.20; // Elevar exigencia analítica 20% en régimen de ruido/chop
                }

                // D-756: los recortes 0,35 / 0,12 / 0,14 eran absolutos. El
                // suelo es ahora el percentil 80 MEDIDO de |OBI| de este
                // símbolo (por debajo de él, «desequilibrio» es el estado
                // habitual del libro) y el techo es 1, que es lo que el OBI
                // puede valer por construcción. La modulación por régimen
                // (±15 %) se conserva: es una preferencia del gen, no un
                // umbral disfrazado.
                let min_obi_trend: f64 = if is_anti_persistent {
                    (dynamic_obi_thr * 1.10).min(1.0)
                } else {
                    (dynamic_obi_thr * 0.85).max(piso_obi_medido)
                };
                let min_obi_pullback: f64 = if is_anti_persistent {
                    (dynamic_obi_thr * 1.10).min(1.0)
                } else {
                    dynamic_obi_thr.max(piso_obi_medido)
                };

                // D-500: Anti-Chop & Post-Loss Conviction Firewall con Direccionalidad y Decaimiento Temporal
                let short_streak = self.feature_engines[coin_id].get_active_directional_streak_ms(false, enfriamiento_base_ms);
                let long_streak = self.feature_engines[coin_id].get_active_directional_streak_ms(true, enfriamiento_base_ms);

                // F7-backtest: cuando el libro está AUSENTE, las condiciones
                // OBI (< -min_obi_trend) son imposibles de satisfacer (OBI=0).
                // Sustitución honesta: CVD del flujo de trades reemplaza OBI
                // como confirmación direccional. Con libro real, OBI original.
                let effective_obi_short = if book_absent { rolling_cvd } else { current_obi };
                let effective_obi_long = if book_absent { rolling_cvd } else { current_obi };

                // DIAGNÓSTICO (temporal — eliminar tras calibrar): ver por qué
                // no se generan señales en backtest trade-only.
                if self.trazas_diagnosticas && self.arena.tick_counter.load(Ordering::Relaxed) % 50_000 == 0 {
                    telemetry_server::telemetry_log!(
                        "🔍 [DIAG] tick={} atr_pct={:.6} atr_min={:.6} spread_ok={} can_tau={} hurst={:.3} ema_s={:.2} mid={:.2} ml={:.3} book_absent={} obi={:.3} ofi={:.3} cvd={:.3}",
                        self.arena.tick_counter.load(Ordering::Relaxed),
                        atr_pct,
                        dynamic_atr_min,
                        spread_ok,
                        cooldown_ok,
                        hurst_val,
                        self.feature_engines[coin_id].ema_slow,
                        mid_price,
                        ml_prob,
                        book_absent,
                        obi_val,
                        ofi_value,
                        rolling_cvd,
                    );
                }

                // ── F7-backtest: CANAL ML-ONLY + PRICE-ACTION FALLBACK ──────
                // Ruta 1: ML directo (umbral reducido cuando libro ausente —
                // el forest tiende a predecir ~0.5 sin features de libro).
                // Ruta 2: PRICE-ACTION puro (momentum/ATR/Hurst — funciona
                // SIN ML y SIN libro; computable de precio/volumen solos).
                // D-756: el respaldo exigia atr_pct > 0,00005 — cinco millonesimas,
                // absolutas y sin relacion con el instrumento. El minimo fisico
                // es el TICK: si el recorrido tipico del simbolo no llega a un
                // paso de su rejilla de cotizacion, no hay excursion que operar
                // por mucha senal que haya.
                if book_absent && fast_intent.signal == SignalType::Flat && atr_pct > tick_pct {
                    // B3.36 — mismos gates POR LIFT que el camino vivo: el
                    // fallback usa los MISMOS genes reinterpretados como lift
                    // sobre la base del modelo del símbolo.
                    // D-715 (unión): los genes pasan ANTES por
                    // ml_gate_thresholds — la reparación canónica (largo ≥ ½
                    // ≥ corto, no finitos neutralizados) — y el umbral YA
                    // reparado es el que se reinterpreta como lift. Un solo
                    // invariante para los mismos dos genes en todo el motor.
                    let (ml_thr_long, _ml_thr_short) = crate::calibration::ml_gate_thresholds(
                        self.arena.config.ml_threshold_long.load(Ordering::Relaxed),
                        self.arena.config.ml_threshold_short.load(Ordering::Relaxed),
                    );
                    let ml_lift = (ml_thr_long - 0.50).clamp(0.02, 0.25);
                    // Ruta 1: ML RE-CENTRADO (sesgo eliminado) con confianza
                    // proporcional al LIFT sobre la base del modelo.
                    // D-752: el suelo literal de 0,60 sobre la convicción
                    // REGALABA 10 puntos de probabilidad a un lift de 2 pb: un
                    // modelo que apenas se despega de su base entraba al Kelly
                    // declarando 0,60. La convicción por magnitud es el propio
                    // lift medido sobre la base del modelo (0,5 + lift), y
                    // sobre ella decide el historial de la rama.
                    let registro_ml = self.rama_registro[coin_id][RAMA_ML_RECENTRADO as usize];
                    if ml_prob_adaptive > ml_model_base + ml_lift {
                        let conviction =
                            0.5 + (ml_prob_adaptive - ml_model_base).abs().min(0.45);
                        fast_intent = SignalIntent {
                            signal: SignalType::Long,
                            confidence: conviccion_de_rama(&registro_ml, conviction.min(1.0)),
                            volume_flow_rate: RAMA_ML_RECENTRADO,
                            expected_duration_ms: fast_duration_ms,
                            ..Default::default()
                        };
                    } else if ml_prob_adaptive < ml_model_base - ml_lift {
                        let conviction =
                            0.5 + (ml_prob_adaptive - ml_model_base).abs().min(0.45);
                        fast_intent = SignalIntent {
                            signal: SignalType::Short,
                            confidence: conviccion_de_rama(&registro_ml, conviction.min(1.0)),
                            volume_flow_rate: RAMA_ML_RECENTRADO,
                            expected_duration_ms: fast_duration_ms,
                            ..Default::default()
                        };
                    }
                    // LG-1: una rama sin convicción no tapa la cascada.
                    self.diag_sin_conviccion += aplanar_sin_conviccion(&mut fast_intent) as u64;
                    // Ruta 1b: SEÑAL ESPECTRAL DIRECTA — la fusión por paridad
                    // de riesgo del espectro temporal (19 escalas) produce un
                    // score [-1,+1] computado SOLO de precios reales. Si el
                    // score es fuerte en una dirección Y la persistencia lo
                    // confirma, es una señal legítima independiente del ML.
                    if fast_intent.signal == SignalType::Flat {
                        // D-752: la convicción por magnitud de esta rama es el
                        // propio score fusionado del espectro, que ya vive en
                        // [-1, 1] y es una medida (paridad de riesgo sobre 32
                        // escalas). `sig_conf` lo lleva a la escala de
                        // confianza del motor; sobre ella decide el historial.
                        // Antes: `0,55 + |fused|·0,3` acotado a 0,90 — tres
                        // números sin origen.
                        let registro_esp =
                            self.rama_registro[coin_id][RAMA_ESPECTRO_DIRECTO as usize];
                        if let Some(spec) = self.temporal_spectrum.get(coin_id)
                            && let Some((lado, duracion)) = espectro_directo(spec)
                        {
                            fast_intent = SignalIntent {
                                signal: lado,
                                confidence: conviccion_de_rama(
                                    &registro_esp,
                                    sig_conf(spec.fused_score),
                                ),
                                volume_flow_rate: RAMA_ESPECTRO_DIRECTO,
                                expected_duration_ms: duracion,
                                ..Default::default()
                            };
                        }
                    }
                    // Ruta 2: PRICE-ACTION (cuando ML sigue neutral)
                    // FIX AUDIT: Hurst puede estar clavado en 0.5 (DFA sin
                    // datos suficientes). Rama A: Hurst activo (anti-persistente
                    // O persistente, bandas canónicas MOD2/7-014 — antes el
                    // par 0.49/0.51 creaba una tercera clasificación ad hoc).
                    // Rama B: Hurst neutral — momentum directo sin régimen.
                    //
                    // D-737 (DÉCIMA OLA · auditoría integral): este `else` se ligaba
                    // al `if` de la ruta 1b, no al bloque del ML. Consecuencia
                    // exactamente contraria a la declarada: si el ML NO opinaba se
                    // entraba en 1b y la ruta 2 no se evaluaba nunca —el respaldo
                    // estaba muerto justo en el caso para el que se escribió—, y si
                    // el ML SÍ opinaba se saltaba 1b y la ruta 2 podía REESCRIBIR la
                    // intención: un Long del ML con confianza 0,62 se convertía en un
                    // Short de confianza literal 0,68 cuando el Hurst caía por debajo
                    // de 0,45. El motor invertía la dirección de su propia señal.
                    //
                    // Ahora las tres rutas son una cascada explícita: cada respaldo
                    // se evalúa sólo si la intención sigue plana.
                    // LG-1: una rama sin convicción no tapa la cascada.
                    self.diag_sin_conviccion += aplanar_sin_conviccion(&mut fast_intent) as u64;
                    if fast_intent.signal == SignalType::Flat
                        && self.feature_engines[coin_id].ema_slow > 0.0
                    {
                        let ema_s = self.feature_engines[coin_id].ema_slow;
                        let atr_abs = (atr_pct * mid_price).max(0.01);
                        let dev_atr = (mid_price - ema_s) / atr_abs;
                        let hurst_active = is_anti_persistent || is_persistent;

                        // D-752 — LAS CONFIANZAS LITERALES POR RAMA.
                        //
                        // QUÉ ESTABA MAL: estas ramas emitían 0,72 / 0,68 /
                        // 0,65 fijos. Aguas abajo la cifra se trata como una
                        // PROBABILIDAD —pasa por el escalado de Platt que
                        // alimenta el Kelly y se compara contra el gen
                        // `min_confidence_btc`—, de modo que el tamaño de la
                        // posición es monótono en ella. Una rama que dispara
                        // con dev_atr = 1,51 declaraba exactamente lo mismo
                        // que una que dispara con 3,9, y el ORDEN entre las
                        // tres (0,72 > 0,68 > 0,65) no salía de ninguna
                        // medición: nadie había comprobado que la rama de
                        // tendencia acierte más que la de reversión.
                        //
                        // QUÉ GARANTIZA: dos fuentes medidas, en este orden.
                        //  1. El historial de ESA rama en ESA moneda, con su
                        //     intervalo de Wilson: si la muestra excluye la
                        //     moneda al aire, la convicción es la cota que la
                        //     muestra garantiza —por arriba o por abajo—.
                        //  2. Mientras la muestra no decida, la magnitud del
                        //     disparo: la desviación sobre la EMA lenta
                        //     tipificada (`atr_stretch_z`) y referida al mismo
                        //     z95 que el resto del núcleo usa para declarar
                        //     significación. Así una rama que dispara al
                        //     límite pide menos tamaño que una que dispara
                        //     lejos, que es lo que el literal impedía.
                        let magnitud_z = crate::diffusion::atr_stretch_z(
                            dev_atr,
                            crate::diffusion::EMA_SLOW_BARS,
                        );
                        let magnitud_norm =
                            (magnitud_z.abs() / crate::diffusion::Z95).clamp(0.0, 1.0);
                        let piso_magnitud = sig_conf(magnitud_norm);
                        let registro_tend =
                            self.rama_registro[coin_id][RAMA_TENDENCIA_PERSISTENTE as usize];
                        let registro_rev = self.rama_registro[coin_id]
                            [RAMA_REVERSION_ANTIPERSISTENTE as usize];

                        if hurst_active && is_persistent && dev_atr > 1.5 && dev_atr < 4.0 && rolling_cvd > 0.0 {
                            fast_intent = SignalIntent {
                                signal: SignalType::Long,
                                confidence: conviccion_de_rama(&registro_tend, piso_magnitud),
                                volume_flow_rate: RAMA_TENDENCIA_PERSISTENTE,
                                expected_duration_ms: fast_duration_ms,
                                ..Default::default()
                            };
                        } else if hurst_active && is_persistent && dev_atr < -1.5 && dev_atr > -4.0 && rolling_cvd < 0.0 {
                            fast_intent = SignalIntent {
                                signal: SignalType::Short,
                                confidence: conviccion_de_rama(&registro_tend, piso_magnitud),
                                volume_flow_rate: RAMA_TENDENCIA_PERSISTENTE,
                                expected_duration_ms: fast_duration_ms,
                                ..Default::default()
                            };
                        } else if hurst_active && is_anti_persistent && dev_atr > 2.5 {
                            fast_intent = SignalIntent {
                                signal: SignalType::Short,
                                confidence: conviccion_de_rama(&registro_rev, piso_magnitud),
                                volume_flow_rate: RAMA_REVERSION_ANTIPERSISTENTE,
                                expected_duration_ms: fast_duration_ms,
                                ..Default::default()
                            };
                        } else if hurst_active && is_anti_persistent && dev_atr < -2.5 {
                            fast_intent = SignalIntent {
                                signal: SignalType::Long,
                                confidence: conviccion_de_rama(&registro_rev, piso_magnitud),
                                volume_flow_rate: RAMA_REVERSION_ANTIPERSISTENTE,
                                expected_duration_ms: fast_duration_ms,
                                ..Default::default()
                            };
                        }
                        // Rama B: Hurst neutral (banda canónica [0.45, 0.52]) —
                        // momentum directo sin confirmación de régimen. Requiere
                        // desviación mayor (+0.5 ATR extra) y CVD alineado como
                        // substituto.
                        else if !hurst_active
                            && dev_atr > 2.0
                            && dev_atr < 5.0
                            // (A3a) acuerdo de flujo sobre su propio ruido
                            && if cvd_z_warm { cvd_z > 0.0 } else { rolling_cvd > 0.05 }
                        {
                            fast_intent = SignalIntent {
                                signal: SignalType::Long,
                                confidence: conviccion_de_rama(
                                    &self.rama_registro[coin_id]
                                        [RAMA_MOMENTO_SIN_REGIMEN as usize],
                                    piso_magnitud,
                                ),
                                volume_flow_rate: RAMA_MOMENTO_SIN_REGIMEN,
                                expected_duration_ms: fast_duration_ms,
                                ..Default::default()
                            };
                        } else if !hurst_active
                            && dev_atr < -2.0
                            && dev_atr > -5.0
                            && if cvd_z_warm { cvd_z < 0.0 } else { rolling_cvd < -0.05 }
                        {
                            fast_intent = SignalIntent {
                                signal: SignalType::Short,
                                confidence: conviccion_de_rama(
                                    &self.rama_registro[coin_id]
                                        [RAMA_MOMENTO_SIN_REGIMEN as usize],
                                    piso_magnitud,
                                ),
                                volume_flow_rate: RAMA_MOMENTO_SIN_REGIMEN,
                                expected_duration_ms: fast_duration_ms,
                                ..Default::default()
                            };
                        }
                    }
                }

                // D-460 & D-466: Unificación Continua del Generador de Señales (Multiscale Vector Field).
                // Confluencia de triple escala temporal: Micro (1m ticks), Intermedio (EMA 9 vs 21), y Macro Superior (2-Hour EMA 120).
                if is_confirmed_downtrend {
                    // RÉGIMEN BAJISTA CONFIRMADO (MULTISCALE DOWNTREND)
                    // D-756: el endurecimiento tras racha era `.max(0,30)` —un
                    // absoluto que además no hacía NADA si el gen ya pedía
                    // más, y que no crecía con la cuarta ni la quinta pérdida—.
                    // Suelo: el percentil 85 medido de |score| en este símbolo.
                    // Escalada: la escalera binaria del motor, desde el primer
                    // nivel en que esta puerta actúa (racha 2).
                    let d_tech_thr = if short_streak >= 2 {
                        exigencia_tras_racha(
                            dynamic_tech_thr.max(piso_score_medido),
                            short_streak.saturating_sub(1),
                        )
                    } else {
                        dynamic_tech_thr
                    };
                    let d_obi_trend = exigencia_tras_racha(min_obi_trend, short_streak);
                    // 1. Tendencial Short: Flujo institucional, confluencia L2 y ML apuntan a la baja
                    // F8-P9: Invariante de flujo y microtendencia — prohibido vender ante microtendencia adversa o flujo comprador
                    if composite_score < -d_tech_thr
                        && not_overextended_short
                        && effective_obi_short < -d_obi_trend
                        && !is_adverse_momentum_short
                        && macro_trend <= 0.0
                        // K-27 (Ola Ω76) — Espejo EXACTO de la rama tendencial larga 1 (micro_trend >= 0.0).
                        // Antes: <= 0.00003 relajaba asimétricamente +3 bps la microtendencia adversa en cortos.
                        && micro_trend <= 0.0
                        && ofi <= 0.05
                        // (A3a) techo de confluencia contraria: medio σ
                        && if cvd_z_warm { cvd_z <= 0.5 } else { rolling_cvd <= 0.15 }
                    {
                        fast_intent = SignalIntent {
                            signal: SignalType::Short,
                            confidence: conviccion_de_rama(
                                &registro_ramas[1],
                                sig_conf(composite_score),
                            ),
                            expected_duration_ms: fast_duration_ms,
                            volume_flow_rate: 1.0,
                            ..Default::default()
                        };
                    // 2. Pullback Short: Rebote hacia ema_slow vendido con confluencia estricta de flujo L2 Y composite score
                    // D-500 & D-501: Convicción analítica plena (composite_score <= -d_tech_thr),
                    // filtro de tendencia superior (para evitar vender en rallies)
                    // y desbalance de libro sólido.
                    //
                    // D-756: el filtro era `higher_trend <= -0,0010`. Diez
                    // puntos básicos sobre la EMA de 2 h son un desplome en un
                    // símbolo tranquilo y ruido puro en uno volátil: el mismo
                    // literal significaba cosas opuestas según el instrumento
                    // y la hora. Se exige lo mismo que ya decide
                    // `trend_direction` unas líneas más arriba —significación
                    // al 95 % de la distancia a la EMA de tendencia,
                    // tipificada con la volatilidad MEDIDA— y con signo
                    // bajista. Es el mismo criterio, medido una sola vez.
                    } else if short_streak < 2
                        && z_higher_dir <= -crate::diffusion::Z95
                        && price_stretch >= 0.15
                        && price_stretch <= 1.20
                        && effective_obi_short < -exigencia_tras_racha(min_obi_pullback, short_streak)
                        && composite_score <= -d_tech_thr
                        && micro_trend <= 0.0
                    {
                        fast_intent = SignalIntent {
                            signal: SignalType::Short,
                            confidence: conviccion_de_rama(
                                &registro_ramas[2],
                                sig_conf(composite_score.abs()),
                            ),
                            expected_duration_ms: fast_duration_ms,
                            volume_flow_rate: 2.0,
                            ..Default::default()
                        };
                    // 3. Reversión Long — ELIMINADA (MOD2/7-011, INFORME
                    // DECIMOCUARTO): esta rama duplicaba la excepción de
                    // capitulación extrema que el escudo macro (D-467/D-624,
                    // aguas abajo del flujo) ya evalúa de forma más tardía y
                    // mejor informada (z-secular/z-higher/z-macro de difusión
                    // + z95 sobre la distancia a la EMA de 21 velas, en vez
                    // del stretch ATR crudo −2,5). Dos implementaciones
                    // independientes de la misma tautología derivaban en
                    // bandas mutuamente excluyentes; la excepción vive AHORA
                    // SOLO en el escudo macro. Una capitulación Long debe
                    // nacer de otra rama (ML-only/price-action, neutra) y
                    // superar el escudo con `extreme_capitulation`.
                    }
                } else if is_confirmed_uptrend {
                    // RÉGIMEN ALCISTA CONFIRMADO (MULTISCALE UPTREND)
                    // D-756: simétrico del bajista — suelo por el percentil 85
                    // medido de |score| y escalada por la escalera binaria.
                    let u_tech_thr = if long_streak >= 2 {
                        exigencia_tras_racha(
                            dynamic_tech_thr.max(piso_score_medido),
                            long_streak.saturating_sub(1),
                        )
                    } else {
                        dynamic_tech_thr
                    };
                    let u_obi_trend = exigencia_tras_racha(min_obi_trend, long_streak);
                    // 1. Tendencial Long: Flujo institucional, confluencia L2 y ML apuntan al alza
                    // F8-P9: Invariante de flujo y microtendencia — prohibido comprar ante microtendencia adversa o flujo vendedor
                    if composite_score > u_tech_thr
                        && not_overextended_long
                        && effective_obi_long > u_obi_trend
                        && !is_adverse_momentum_long
                        && macro_trend >= 0.0
                        && micro_trend >= 0.0
                        && ofi >= -0.05
                        // (A3a, Ola XLIV) espejo EXACTO de la rama corta 1:
                        // suelo de confluencia contraria de medio σ. Antes el
                        // largo seguía con el literal y las dos direcciones
                        // filtraban con estadísticas distintas.
                        && if cvd_z_warm { cvd_z >= -0.5 } else { rolling_cvd >= -0.15 }
                    {
                        fast_intent = SignalIntent {
                            signal: SignalType::Long,
                            confidence: conviccion_de_rama(
                                &registro_ramas[4],
                                sig_conf(composite_score),
                            ),
                            expected_duration_ms: fast_duration_ms,
                            volume_flow_rate: 4.0,
                            ..Default::default()
                        };
                    // 2. Dip Long: Corrección hacia ema_slow comprada con confluencia estricta de flujo L2 Y composite score
                    // D-500 & D-501: Convicción analítica plena (composite_score >= u_tech_thr),
                    // filtro de tendencia superior y desbalance de libro
                    // sólido (current_obi > exigencia_tras_racha(min_obi_pullback, long_streak)).
                    //
                    // D-756: simétrico del pullback bajista — el literal de
                    // 10 pb se sustituye por significación al 95 % de la
                    // distancia a la EMA de tendencia con la volatilidad
                    // medida.
                    } else if long_streak < 2
                        && z_higher_dir >= crate::diffusion::Z95
                        && price_stretch <= -0.15
                        && price_stretch >= -1.20
                        && effective_obi_long > exigencia_tras_racha(min_obi_pullback, long_streak)
                        && composite_score >= u_tech_thr
                        && micro_trend >= 0.0
                    {
                        fast_intent = SignalIntent {
                            signal: SignalType::Long,
                            confidence: conviccion_de_rama(
                                &registro_ramas[5],
                                sig_conf(composite_score),
                            ),
                            expected_duration_ms: fast_duration_ms,
                            volume_flow_rate: 5.0,
                            ..Default::default()
                        };
                    // 3. Reversión Short — ELIMINADA (MOD2/7-011): espejo
                    // exacto de la rama 3 de downtrend; la excepción de
                    // euforia parabólica extrema (`extreme_blowoff`) vive
                    // SOLO en el escudo macro, más tardío y mejor informado.
                    }
                } else {
                    // RÉGIMEN NEUTRO / RANGO LATERAL (Disciplina de reversión a la media: comprar en soporte, vender en resistencia)
                    let range_thr = dynamic_tech_thr * 1.15;
                    // D-756: mismo criterio que min_obi_trend - suelo por el percentil
                    // 80 medido de |OBI|, techo por el maximo que |OBI| admite.
                    let range_obi = (dynamic_obi_thr * 0.85).max(piso_obi_medido).min(1.0);

                    // D-745 (UNDECIMA OLA - ALINEACION JERARQUICA MULTIESCALA EN RANGO):
                    // Las ramas de reversion a la media (7, 8, 9, 10) solo deben operar
                    // cuando el mercado esta GENUINAMENTE en rango o retroceso no impulsivo.
                    // Si higher_trend (2h) o secular_trend imponen una direccion macro clara,
                    // operar contra la marea produce perdidas directas por parada (SL).
                    // QS-K28: «clara» = significativa en su escala (z), no un
                    // literal en unidades de precio. Ver `rango_admite_reversion`.
                    let range_long_trend_ok =
                        rango_admite_reversion(true, higher_trend, z_macro, z_secular);
                    let range_short_trend_ok =
                        rango_admite_reversion(false, higher_trend, z_macro, z_secular);

                    if composite_score > range_thr
                        && effective_obi_long > range_obi
                        && price_stretch <= -0.15
                        && micro_trend >= 0.0
                        && range_long_trend_ok
                    {

                        fast_intent = SignalIntent {
                            signal: SignalType::Long,
                            confidence: conviccion_de_rama(
                                &registro_ramas[7],
                                sig_conf(composite_score),
                            ),
                            expected_duration_ms: fast_duration_ms,
                            volume_flow_rate: 7.0,
                            ..Default::default()
                        };
                    } else if composite_score < -range_thr
                        && effective_obi_short < -range_obi
                        && price_stretch >= 0.15
                        && micro_trend <= 0.0
                        && range_short_trend_ok
                    {
                        fast_intent = SignalIntent {
                            signal: SignalType::Short,
                            confidence: conviccion_de_rama(
                                &registro_ramas[8],
                                sig_conf(composite_score),
                            ),
                            expected_duration_ms: fast_duration_ms,
                            volume_flow_rate: 8.0,
                            ..Default::default()
                        };
                    } else if short_streak < 2
                        && price_stretch > 1.0
                        && effective_obi_short < -range_obi * 1.15
                        // QS-K27b: el umbral del gen (`tech_threshold`, ×1,20 en
                        // antipersistencia), no su valor por defecto 0,24
                        // congelado: el gen mutaba y estas dos ramas no lo veían.
                        && composite_score <= -dynamic_tech_thr
                        && micro_trend <= 0.0
                        && range_short_trend_ok
                    {
                        fast_intent = SignalIntent {
                            signal: SignalType::Short,
                            confidence: conviccion_de_rama(
                                &registro_ramas[9],
                                sig_conf(effective_obi_short.abs().min(composite_score.abs())),
                            ),
                            expected_duration_ms: fast_duration_ms,
                            volume_flow_rate: 9.0,
                            ..Default::default()
                        };
                    // D-736 (DÉCIMA OLA · auditoría integral): esta rama —reversión
                    // a la media alcista— leía `current_obi` mientras su espejo
                    // bajista y las otras ocho ramas del bloque leen
                    // `effective_obi_*`. Sin libro real, `current_obi` vale
                    // exactamente 0 y la condición era imposible: la rama alcista
                    // NUNCA disparaba mientras su simétrica bajista sí. Es una de
                    // las causas mecánicas del «un solo largo en ~140 operaciones».
                    } else if long_streak < 2
                        && price_stretch < -1.0
                        && effective_obi_long > range_obi * 1.15
                        && composite_score >= dynamic_tech_thr
                        && micro_trend >= 0.0
                        && range_long_trend_ok
                    {
                        fast_intent = SignalIntent {
                            signal: SignalType::Long,
                            confidence: conviccion_de_rama(
                                &registro_ramas[10],
                                sig_conf(effective_obi_long.abs().min(composite_score.abs())),
                            ),
                            expected_duration_ms: fast_duration_ms,
                            volume_flow_rate: 10.0,
                            ..Default::default()
                        };
                    }
                }

                // LG-1: una rama sin convicción no tapa la cascada.
                self.diag_sin_conviccion += aplanar_sin_conviccion(&mut fast_intent) as u64;
                // F1-100 (Ola Ω161): Unificación semántica de umbral con orchestrator.rs (MOD2/7-012).
                // El orquestador opera en espacio de exceso de convicción ΔP = P - 0.5 ∈ [0.0, 0.45].
                // Requerir probabilidad cruda [0.55, 0.85] bloqueaba estructuralmente la rama 11.
                let tensor_cutoff = ((tensor_min_conf - 0.50) * 1.0).clamp(0.0, 0.45);
                if fast_intent.signal == SignalType::Flat
                    && tensor_cont.signal != SignalType::Flat
                    && !is_anti_persistent
                    && tensor_cont.net_confidence.abs() >= tensor_cutoff
                {
                    // D-502, D-503 & D-505: Invariante de Momentum Jerárquico,
                    // Micro-Surge y Concurrencia Multiescala.
                    //
                    // D-758 — QUÉ ESTABA MAL: el escudo era una escalera de
                    // cuatro cláusulas con ocho fracciones crudas (0,00005 /
                    // 0,00010 / 0,00015 / 0,00040 / 0,0010 / 0,0020). Lo que
                    // esas cláusulas querían decir es muy simple —«hay momento
                    // en contra, sea porque un eje solo grita o porque varios
                    // susurran a la vez»— pero se escribió como una tabla de
                    // umbrales a mano, con el agravante de aplicar números del
                    // mismo orden a ejes que viven en escalas temporales
                    // distintas (tick, 1 min, 2 h, 12 h).
                    //
                    // QUÉ GARANTIZA: los mismos dos casos, dichos con la
                    // estadística que ya usa todo el núcleo y sobre los ejes ya
                    // tipificados (D-758).
                    //  · UN EJE SOLO: alguno de los tres ejes operativos supera
                    //    por sí mismo la significación del 95 %. Es la cláusula
                    //    del micro-spike, sin el «+4 pb».
                    //  · VARIOS A LA VEZ: la combinación de Stouffer —suma de
                    //    z's dividida por √k, que es la forma canónica de
                    //    agregar evidencia independiente— alcanza esa misma
                    //    significación. Es la cláusula de concurrencia
                    //    multiescala, sin la tabla de umbrales: tres ejes que
                    //    susurran a 1,2σ suman 2,08σ y levantan el escudo,
                    //    mientras que uno solo a 1,2σ no.
                    //  · EL EJE SECULAR conserva su papel de veto del veto: el
                    //    escudo NO se levanta si la estructura de 12 h apoya
                    //    significativamente la entrada que se quiere hacer.
                    // (Ola XLI·D5) is_adverse_momentum_* es UNA definición viva,
                    // la Stouffer-z95 compartida calculada junto a los ejes.
                    // D-756: el suelo 0,22 era absoluto. Se sustituye por el
                    // percentil 85 MEDIDO de |score| en este símbolo. El 0,90
                    // se conserva: es una preferencia de relajación del gen
                    // para la rama tensorial —no un umbral— y el suelo medido
                    // impide que relaje por debajo de lo que este activo hace
                    // el 85 % del tiempo.
                    let tensor_tech_thr = (dynamic_tech_thr * 0.90).max(piso_score_medido);
                    // D-756: mismo criterio que min_obi_trend — suelo por el percentil
                    // 80 medido de |OBI|, techo por el maximo que |OBI| admite.
                    let range_obi = (dynamic_obi_thr * 0.85).max(piso_obi_medido).min(1.0);

                    // Diagnóstico por dirección: las condiciones del gate se nombran una
                    // sola vez y el diagnóstico cuenta cuál falla. La semántica es la de la
                    // conjunción anterior: comparaciones puras, sin efectos laterales.
                    // D-758: los cuatro literales de estas dos listas
                    // (0,0002 / 0,0010 / 0,0008) pasan al espacio tipificado.
                    // Su tamaño delataba lo que realmente eran:
                    //  · 2 pb sobre la EMA de 2 h son ~0,06 σ y 8 pb ~0,24 σ
                    //    con la volatilidad típica del activo. Es decir: NO
                    //    eran umbrales, eran bandas muertas alrededor de cero
                    //    puestas a ojo. La banda muerta honesta es la que mide
                    //    el propio ruido — el signo cuando se quiere «se
                    //    inclina hacia», y el z95 cuando se quiere «no está
                    //    claramente en contra».
                    //  · el 0,0010 sobre la EMA de 12 h cumplía el papel de
                    //    «el eje secular no apoya claramente esta entrada»:
                    //    eso es exactamente una prueba de significación.
                    let long_conditions = [
                        long_streak < 2,
                        !is_confirmed_downtrend,
                        !is_adverse_momentum_long,
                        !(z_higher_dir < 0.0 && z_secular < 0.0),
                        !(price_stretch_decision < -0.80 && z_secular < crate::diffusion::Z95),
                        z_higher_dir >= -crate::diffusion::Z95,
                        composite_score >= tensor_tech_thr,
                        effective_obi_long > range_obi,
                        not_overextended_long_decision,
                    ];
                    let short_conditions = [
                        short_streak < 2,
                        !is_confirmed_uptrend,
                        !is_adverse_momentum_short,
                        !(z_higher_dir > 0.0 && z_secular > 0.0),
                        !(price_stretch_decision > 0.80 && z_secular > -crate::diffusion::Z95),
                        z_higher_dir <= crate::diffusion::Z95,
                        composite_score <= -tensor_tech_thr,
                        effective_obi_short < -range_obi,
                        not_overextended_short_decision,
                    ];
                    let tensor_allowed = match tensor_cont.signal {
                        SignalType::Long => {
                            self.diag_dir.record_gate(true, &long_conditions);
                            long_conditions.iter().all(|&ok| ok)
                        }
                        SignalType::Short => {
                            self.diag_dir.record_gate(false, &short_conditions);
                            short_conditions.iter().all(|&ok| ok)
                        }
                        SignalType::Flat => false,
                    };
                    if tensor_allowed {
                        // F1-100 (Ola Ω161): Mapeo continuo de exceso de convicción ΔP ∈ [0, 1]
                        // al espacio de probabilidad P = 0.50 + 0.50 * |ΔP| ∈ [0.50, 0.95].
                        let conf_base = (0.50 + 0.50 * tensor_cont.net_confidence.abs()).clamp(0.50, 0.95);
                        // CL-85 (F3.2-05). Decisión del dueño (tarjeta del
                        // 2026-10-12, «escala que habló»): con el veredicto
                        // espectral, la orden de la rama 11 vive a τ_k, la
                        // escala que decidió su dirección (contrato #624).
                        // Ni Hurst ni la convergencia al centroide (#565) la
                        // mueven, y las puertas juzgan τ_k (CL-74). Sin
                        // veredicto espectral sigue la micro τ.
                        let escala = self.escala_que_hablo(coin_id);
                        let confidence =
                            conviccion_de_rama_con(&registro_ramas[11], conf_base, || {
                                let o = match escala {
                                    Some(tau_k) => self.orden_a_tau_fija(coin_id, tau_k),
                                    None => self.orden_de_banda(
                                        coin_id,
                                        fast_duration_ms,
                                        hurst_exponent,
                                    ),
                                };
                                orden_rapida = Some(o);
                                p_de_sonda(o.sonda)
                            });
                        fast_intent = SignalIntent {
                            signal: tensor_cont.signal,
                            confidence,
                            expected_duration_ms: escala.unwrap_or(fast_duration_ms),
                            volume_flow_rate: 11.0,
                            ..Default::default()
                        };
                        tau_rama_11_fija = escala;
                    }
                }

                // LG-1: una rama sin convicción no tapa la cascada.
                self.diag_sin_conviccion += aplanar_sin_conviccion(&mut fast_intent) as u64;
                if fast_intent.signal == SignalType::Flat {
                    // #657 (F2-A5/F3-A2) — UNIDADES: flow_impulse espera el
                    // RATIO λ/μ̂ (estado estacionario 1.6); se le pasaba VPIN
                    // (probabilidad ∈[0,1]): con el umbral el camino quedaba
                    // muerto. Ratio fresco del proceso por moneda.
                    let hawkes_r = match self.hawkes_by_coin.get(coin_id) {
                        Some(hk) => {
                            hk.intensity_ratio(event_time_ms as f64 / 1000.0)
                        }
                        None => 1.0,
                    };
                    if let Some(mut impulso_intent) =
                        signal_engine::flow_impulse::FlowImpulseEngine::evaluate_flow_impulse(
                            &self.arena,
                            current_obi,
                            ofi,
                            hawkes_r,
                            shannon_ent,
                            mid_price,
                            atr_pct,
                            event_time_ms,
                        )
                    {
                        let impulso_streak = if impulso_intent.signal == SignalType::Long {
                            long_streak
                        } else {
                            short_streak
                        };
                        let impulso_alineado_con_regimen = if is_confirmed_downtrend {
                            impulso_intent.signal == SignalType::Short
                        } else if is_confirmed_uptrend {
                            impulso_intent.signal == SignalType::Long
                        } else if is_mean_reverting {
                            (impulso_intent.signal == SignalType::Long
                                && price_stretch < -0.5
                                && macro_trend >= -dynamic_ema_thr)
                                || (impulso_intent.signal == SignalType::Short
                                    && price_stretch > 0.5
                                    && macro_trend <= dynamic_ema_thr)
                        } else {
                            (impulso_intent.signal == SignalType::Long && macro_trend >= 0.0)
                                || (impulso_intent.signal == SignalType::Short && macro_trend <= 0.0)
                        };

                        if impulso_streak < 2
                            && impulso_alineado_con_regimen
                            && ((impulso_intent.signal == SignalType::Long
                                && not_overextended_long_decision)
                                || (impulso_intent.signal == SignalType::Short
                                    && not_overextended_short_decision))
                        {
                            // CL-81 (F3.3-09): la convicción de la rama 12
                            // pasa por su propio historial (D-752), contra
                            // el equilibrio p* de la orden (CL-75), como
                            // las ramas 11, 13, 14 y 15. Antes su registro
                            // se escribía al cerrar y nunca se leía.
                            let tau_impulso = impulso_intent.expected_duration_ms;
                            impulso_intent.confidence = conviccion_de_rama_con(
                                &registro_ramas[12],
                                impulso_intent.confidence,
                                || {
                                    self.p_de_la_orden(
                                        &mut orden_rapida,
                                        coin_id,
                                        tau_impulso,
                                        hurst_exponent,
                                    )
                                },
                            );
                            impulso_intent.volume_flow_rate = 12.0;
                            fast_intent = impulso_intent;
                        }
                    }
                }


                // D-622 (DÉCIMA OLA): el cooldown binario del lado scalp (20 s tras
                // ganar; 90 s o 180 s tras perder según volatilidad) se retira. El
                // guard unificado D-463 cubre la reentrada tras cualquier cierre
                // —dirección, ganancia o pérdida, racha— con ventanas iguales o
                // mayores, y sin distinguir de qué «motor» vino la señal.
            }

            // D-743 — PUERTAS DEL CONTINUO sobre la banda rápida. Los vetos de
            // flujo agregado y muro del libro, el invariante bayesiano y la
            // ponderación continua del modelo vivían aquí, aplicados SÓLO a esta
            // banda: la lectura lenta del mismo espectro entraba sin pasar por
            // ninguno. Ahora son una función única que se aplica a las DOS
            // lecturas antes de arbitrar.
            // CL-74 (F3.2-01): las puertas juzgan la τ con la que vivirá la orden.
            // CL-85: la de la rama 11 con veredicto espectral ya es la final (τ_k).
            // LG-1: una rama sin convicción no tapa la cascada.
            self.diag_sin_conviccion += aplanar_sin_conviccion(&mut fast_intent) as u64;
            let tau_fija = tau_rama_11_fija.is_some() && fast_intent.volume_flow_rate == 11.0;
            if fast_intent.signal != SignalType::Flat && !tau_fija {
                fast_intent.expected_duration_ms = self.tau_de_la_orden_con(
                    orden_rapida,
                    coin_id,
                    fast_intent.expected_duration_ms,
                    hurst_exponent,
                );
            }
            fast_intent = self.puertas_del_continuo_con(
                coin_id,
                fast_intent,
                viable_para_entrar,
                composite_score,
                ml_prob,
                ml_model_base,
                price_stretch_decision,
                orden_rapida,
            );

            if let Some(fr) = &self.flight_recorder {
                let mut payload = [0u8; 47];
                let prob_bytes = (ml_prob as f32).to_le_bytes();
                payload[0..4].copy_from_slice(&prob_bytes);
                fr.record(telemetry_server::FlightEvent {
                    timestamp: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_nanos() as u64,
                    trace_id: tick,
                    event_type: 1,
                    payload,
                });
            }

            // X-024 (REHAB-5): el gate swing YA NO consume la NN cruda — pasa
            // por el ENSAMBLE (pesos aprendidos por Brier real). Antes: doble
            // inferencia por tick (2× actualización Welford) y los pesos del
            // ensamble solo afectaban el scalp — el swing ignoraba el aprendizaje.
            let mut swing_nn_pred = coin.ml_prob.load(Ordering::Relaxed);
            if let Some(ens) = self.ensembles.get(coin_id) {
                if let Some(p) = ens.combined() {
                    swing_nn_pred = p.clamp(0.01, 0.99);
                }
            }

            // --- EVALUACIÓN DE SEÑAL SWING / TENDENCIAL NATIVA (MOTOR UNIFICADO CONTINUO) ---
            let mut slow_intent = SignalIntent::flat();
            // CL-91: la τ y la sonda de la orden de la banda lenta.
            let mut orden_lenta: Option<OrdenDeBanda> = None;
            let trend_threshold = self
                .arena
                .config
                .trend_threshold
                .load(Ordering::Relaxed);

            // B3.36 + D-715 (unión): la rama swing gatea por LIFT sobre la
            // base del modelo (ml_model_base) — los umbrales absolutos
            // mataban los largos con la base ~30% del etiquetado honesto.
            // Los genes se reparan por la MISMA función que la puerta de
            // entrada (ml_gate_thresholds): un solo invariante, sin la doble
            // reparación divergente (reflejar 1−ml_long) que D-715 extirpó.
            let (ml_thr_long, ml_thr_short) = crate::calibration::ml_gate_thresholds(
                self.arena.config.ml_threshold_long.load(Ordering::Relaxed),
                self.arena.config.ml_threshold_short.load(Ordering::Relaxed),
            );
            let ml_lift_long = (ml_thr_long - 0.50).clamp(0.02, 0.25);
            let ml_lift_short = (0.50 - ml_thr_short).clamp(0.02, 0.25);
            // Ola Ω75: Escala simétrica continua acorde a los semi-intervalos [0, base] y [base, 1]
            let effective_ml_long = ml_model_base + 2.0 * ml_lift_long * (1.0 - ml_model_base);
            let effective_ml_short = ml_model_base - 2.0 * ml_lift_short * ml_model_base;

            let macro_tau = self
                .temporal_spectrum
                .get(coin_id)
                .map(|s| s.macro_resonant_tau_ms())
                .unwrap_or(3_600_000.0);
            // Modo Espectral de Baja Frecuencia / Onda Macro (τ continuo sin piso discreto en 180s):
            let swing_duration_ms = (macro_tau.clamp(10_000.0, 86_400_000.0)).round() as u64;

            let ema_fast = if self.feature_engines[coin_id].kline_ema_fast > 0.0 {
                self.feature_engines[coin_id].kline_ema_fast
            } else {
                self.feature_engines[coin_id].ema_fast
            };
            let ema_slow = if self.feature_engines[coin_id].kline_ema_slow > 0.0 {
                self.feature_engines[coin_id].kline_ema_slow
            } else {
                self.feature_engines[coin_id].ema_slow
            };
            let macd_diff = if ema_slow > 0.0 {
                (ema_fast - ema_slow) / ema_slow
            } else {
                0.0
            };
            let z_macd = crate::diffusion::ema_spread_z(
                macd_diff,
                atr_pct,
                crate::diffusion::EMA_FAST_BARS,
                crate::diffusion::EMA_SLOW_BARS,
            );
            // MOD2/7-014: antes `hurst_exponent >= 0.48` — quinto literal de
            // banda. Candidato a tendencia = NO anti-persistente (banda
            // canónica 0.45; el umbral fino lo pone trend_threshold/EMA).
            //
            // CL-22: la rama ya no exige además `can_open_at_tau(macro_tau,
            // 120_000)`. Ese enfriamiento legado (escalones fijos, escalón
            // `v_t > 0,0015` en unidades de precio, cuenta de ticks antes del
            // primer cierre) es el que D-754 sustituyó; sobrevivió aquí por un
            // merge (#568 frente a D-754). El enfriamiento de esta intención lo
            // aplica `puertas_del_continuo` vía `viable_para_entrar` (D-743),
            // igual que a las demás.
            // F1-046: Tipificación por difusión del macro-trend y macd_diff (erradica literal crudo 0.0020 de 20 pb)
            let is_trend_candidate = hurst_exponent >= hurst_anti_thr
                && (hurst_exponent >= trend_threshold || z_macro.abs() >= crate::diffusion::Z95 || z_macd.abs() >= crate::diffusion::Z95);

            if is_trend_candidate {
                if ema_slow > 0.0 {
                    let cur_atr = self.feature_engines[coin_id].get_atr_pct() * mid_price;
                    let price_stretch = (mid_price - ema_slow) / cur_atr;
                    // D-621 (DÉCIMA OLA): antes 0,20 ATR a favor y 1,50 ATR en contra, una
                    // asimetría de 7,5× sin derivación. La regla declarada es no comprar
                    // por encima de la media ni vender por debajo (cota 0), y no
                    // entrar si el desplazamiento en contra ya es significativo (z95).
                    let swing_stretch_z = crate::diffusion::atr_stretch_z(
                        price_stretch,
                        crate::diffusion::EMA_SLOW_BARS,
                    );
                    let not_chasing_swing_long =
                        swing_stretch_z <= 0.0 && swing_stretch_z >= -crate::diffusion::Z95;
                    let not_chasing_swing_short =
                        swing_stretch_z >= 0.0 && swing_stretch_z <= crate::diffusion::Z95;

                    // F1-046: Umbral continuo en z-score estandarizado con modulación de memoria Hurst.
                    // Sustituye el dead-band fijo de 1 pb (0.0001) por la significancia estadística Z95 normalizada.
                    let z_threshold = crate::diffusion::Z95 * (0.50 / hurst_exponent.clamp(0.30, 0.75));

                    let is_bull_trend = is_confirmed_uptrend && ema_fast > ema_slow;
                    let is_bear_trend = is_confirmed_downtrend && ema_fast < ema_slow;

                    if z_macd > z_threshold
                        && swing_nn_pred >= effective_ml_long
                        && is_bull_trend
                        && not_chasing_swing_long
                    {
                        // CL-82 (F3.3-07): el piso es sólo la magnitud de la tendencia.
                        // F1-046: Piso de magnitud tipificado sin factor mágico x50,
                        // idéntico al estándar canónico de price-action (:7456).
                        let magnitud_norm = (z_macd.abs() / crate::diffusion::Z95).clamp(0.0, 1.0);
                        let piso_magnitud = sig_conf(magnitud_norm);
                        let confidence =
                            conviccion_de_rama_con(&registro_ramas[13], piso_magnitud, || {
                                self.p_de_la_orden(
                                    &mut orden_lenta,
                                    coin_id,
                                    swing_duration_ms,
                                    hurst_exponent,
                                )
                            });
                        slow_intent = SignalIntent {
                            signal: SignalType::Long,
                            confidence,
                            expected_duration_ms: swing_duration_ms,
                            // D-678: rama 13 · camino de tendencia.
                            volume_flow_rate: 13.0,
                            ..Default::default()
                        };
                    } else if z_macd < -z_threshold
                        && swing_nn_pred <= effective_ml_short
                        && is_bear_trend
                        && not_chasing_swing_short
                    {
                        // CL-82 (F3.3-07): el piso es sólo la magnitud de la tendencia.
                        // F1-046: Piso de magnitud tipificado sin factor mágico x50,
                        // idéntico al estándar canónico de price-action (:7456).
                        let magnitud_norm = (z_macd.abs() / crate::diffusion::Z95).clamp(0.0, 1.0);
                        let piso_magnitud = sig_conf(magnitud_norm);
                        let confidence =
                            conviccion_de_rama_con(&registro_ramas[13], piso_magnitud, || {
                                self.p_de_la_orden(
                                    &mut orden_lenta,
                                    coin_id,
                                    swing_duration_ms,
                                    hurst_exponent,
                                )
                            });
                        slow_intent = SignalIntent {
                            signal: SignalType::Short,
                            confidence,
                            expected_duration_ms: swing_duration_ms,
                            // D-678: rama 13 · camino de tendencia.
                            volume_flow_rate: 13.0,
                            ..Default::default()
                        };
                    }
                }
            }

            // LG-1: una rama sin convicción no tapa la cascada.
            self.diag_sin_conviccion += aplanar_sin_conviccion(&mut slow_intent) as u64;
            // Ruta de Resonancia Cuántica Espectral Continua (Centroide de Hilbert tau* de 32 Escalas)
            // C-2 (R7-R2-C-2): Reconciliación con tau_operativa_unificada del tick
            if slow_intent.signal == SignalType::Flat
                && let Some(spec) = self.temporal_spectrum.get(coin_id)
            {
                let tau_star = spec.tau_operativa_unificada();
                let fused = spec.fused_score;
                let tau_star_hurst = spec.hurst_at(tau_star);
                let tau_star_duration = tau_star.round() as u64;
                // F1-077: Coherencia canónica D-742 ("una sola verdad") para confluencia resonante.
                let coh_long = spec.spectral_coherence(true);
                let coh_short = spec.spectral_coherence(false);

                // F1-045: Confluencia armónica constructiva en el centroide espectral tau*.
                // Fast path: Si |fused| está bajo el suelo físico mínimo de confluencia (0.15)
                // y ninguna coherencia supera el suelo, es analíticamente imposible que largo o corto activen.
                // Evita 5 búsquedas hash en el registro (10 lookups SkipMap) por tick en el >95% de eventos planos.
                let res_confluencia = if fused.abs() < 0.15
                    && coh_long <= COHERENCIA_MINIMA
                    && coh_short <= COHERENCIA_MINIMA
                {
                    None
                } else {
                    let fused_pleno =
                        regr_co!(self, coin_id, "fused_umbral_pleno", FUSED_UMBAL_PLENO);
                    let fused_moderado =
                        regr_co!(self, coin_id, "fused_umbral_moderado", FUSED_UMBAL_MODERADO);
                    let hurst_cont =
                        regr_co!(self, coin_id, "hurst_continuacion", HURST_CONTINUACION);
                    let coh_min = regr_co!(self, coin_id, "coherencia_minima", COHERENCIA_MINIMA);
                    // F1-045: Marea macro tolerancia fundamentada en difusión si no hay override explícito en registro:
                    // piso_tendencia = Z95 * sigma * ema_spread_sd.
                    let marea_tol_default = piso_tendencia.max(MAREA_MACRO_TOLERANCIA);
                    let marea_tol =
                        regr_co!(self, coin_id, "marea_macro_tolerancia", marea_tol_default);

                    confluencia_resonante_con_umbrales(
                        fused,
                        tau_star_hurst,
                        coh_long,
                        coh_short,
                        macro_trend,
                        fused_pleno,
                        fused_moderado,
                        hurst_cont,
                        coh_min,
                        marea_tol,
                    )
                };

                if let Some((is_long, conf_base)) = res_confluencia {
                    let confidence = conviccion_de_rama_con(&registro_ramas[15], conf_base, || {
                        self.p_de_la_orden(
                            &mut orden_lenta,
                            coin_id,
                            tau_star_duration,
                            hurst_exponent,
                        )
                    });
                    slow_intent = SignalIntent {
                        signal: if is_long {
                            SignalType::Long
                        } else {
                            SignalType::Short
                        },
                        confidence,
                        expected_duration_ms: tau_star_duration,
                        volume_flow_rate: 15.0,
                        ..Default::default()
                    };
                }
            }

            // LG-1: una rama sin convicción no tapa la cascada.
            self.diag_sin_conviccion += aplanar_sin_conviccion(&mut slow_intent) as u64;
            // D-685: rama de consenso tensorial contenida (ver
            // `CONSENSUS_BRANCH_ENABLED`).
            if CONSENSUS_BRANCH_ENABLED && slow_intent.signal == SignalType::Flat {
                let ema_fast = if self.feature_engines[coin_id].kline_ema_fast > 0.0 {
                    self.feature_engines[coin_id].kline_ema_fast
                } else {
                    self.feature_engines[coin_id].ema_fast
                };
                let ema_slow = if self.feature_engines[coin_id].kline_ema_slow > 0.0 {
                    self.feature_engines[coin_id].kline_ema_slow
                } else {
                    self.feature_engines[coin_id].ema_slow
                };
                let is_bull = is_confirmed_uptrend && ema_fast > ema_slow;
                let is_bear = is_confirmed_downtrend && ema_fast < ema_slow;

                let cur_atr = self.feature_engines[coin_id].get_atr_pct() * mid_price;
                let price_stretch = if ema_slow > 0.0 {
                    (mid_price - ema_slow) / cur_atr
                } else {
                    0.0
                };
                // D-621 (DÉCIMA OLA): mismas cotas en z que el camino de tendencia.
                let consensus_stretch_z = crate::diffusion::atr_stretch_z(
                    price_stretch,
                    crate::diffusion::EMA_SLOW_BARS,
                );
                let not_chasing_long =
                    consensus_stretch_z <= 0.0 && consensus_stretch_z >= -crate::diffusion::Z95;
                let not_chasing_short =
                    consensus_stretch_z >= 0.0 && consensus_stretch_z <= crate::diffusion::Z95;

                // D-458 & D-462: Desbloquear consenso continuo evitando la persecución tardía (anti-chase guard)
                // F1-100 (Ola Ω161): Unificación semántica de umbral para rama lenta 14.
                // En exceso de convicción ΔP ∈ [0.0, 0.45], el umbral proporcional al gen min_conf
                // es ((tensor_min_conf - 0.50) * 0.95).clamp(0.0, 0.45).
                // La convicción base en espacio de probabilidad se mapea vía 0.50 + 0.50 * |ΔP|.
                let slow_cutoff = ((tensor_min_conf - 0.50) * 0.95).clamp(0.0, 0.45);
                if tensor_cont.signal == SignalType::Long
                    && is_bull
                    && not_chasing_long
                    && tensor_cont.net_confidence.abs() >= slow_cutoff
                {
                    let conf_base = (0.50 + 0.50 * tensor_cont.net_confidence.abs()).clamp(0.50, 0.95);
                    slow_intent = SignalIntent {
                        signal: tensor_cont.signal,
                        confidence: conviccion_de_rama_con(&registro_ramas[14], conf_base, || {
                            self.p_de_la_orden(
                                &mut orden_lenta,
                                coin_id,
                                swing_duration_ms,
                                hurst_exponent,
                            )
                        }),
                        expected_duration_ms: swing_duration_ms,
                        // D-678: rama 14 · consenso tensorial.
                        volume_flow_rate: 14.0,
                        ..Default::default()
                    };
                } else if tensor_cont.signal == SignalType::Short
                    && is_bear
                    && not_chasing_short
                    && tensor_cont.net_confidence.abs() >= slow_cutoff
                {
                    let conf_base = (0.50 + 0.50 * tensor_cont.net_confidence.abs()).clamp(0.50, 0.95);
                    slow_intent = SignalIntent {
                        signal: tensor_cont.signal,
                        confidence: conviccion_de_rama_con(&registro_ramas[14], conf_base, || {
                            self.p_de_la_orden(
                                &mut orden_lenta,
                                coin_id,
                                swing_duration_ms,
                                hurst_exponent,
                            )
                        }),
                        expected_duration_ms: swing_duration_ms,
                        // D-678: rama 14 · consenso tensorial.
                        volume_flow_rate: 14.0,
                        ..Default::default()
                    };
                }
            }

            // D-622 (DÉCIMA OLA): el cooldown del lado swing dependía de que el
            // ÚLTIMO CIERRE SCALP hubiera perdido — una pérdida de 30 segundos
            // bloqueaba una tesis de horas. Contaminación cruzada entre horizontes
            // que el sistema declara unificados. Lo cubre el guard D-463.

            // LG-1: una rama sin convicción no tapa la cascada.
            self.diag_sin_conviccion += aplanar_sin_conviccion(&mut slow_intent) as u64;
            // D-743: la lectura LENTA pasa por las MISMAS puertas que la rápida
            // —viabilidad de mercado, invariante bayesiano, ponderación del
            // modelo y vetos de flujo y muro— antes de competir en la
            // arbitración. Hasta aquí entraba sin ninguna: un motor universal
            // con una puerta para cada mitad no es un motor universal.
            // CL-74 (F3.2-01): las puertas juzgan la τ con la que vivirá la orden.
            if slow_intent.signal != SignalType::Flat {
                slow_intent.expected_duration_ms = self.tau_de_la_orden_con(
                    orden_lenta,
                    coin_id,
                    slow_intent.expected_duration_ms,
                    hurst_exponent,
                );
            }
            slow_intent = self.puertas_del_continuo_con(
                coin_id,
                slow_intent,
                viable_para_entrar,
                composite_score,
                ml_prob,
                ml_model_base,
                price_stretch_decision,
                orden_lenta,
            );

            if coin_id < self.last_fast_intent.len() {
                self.last_fast_intent[coin_id] = fast_intent;
            }
            if coin_id < self.last_slow_intent.len() {
                self.last_slow_intent[coin_id] = slow_intent;
            }

            // D-431 & #565: Despacho Concurrente Integral Multi-Banda (Sin Canibalismo ni Anulación Ciega).
            // El universo multivariante continuo temporal espectral de 32 partes reconoce que
            // ondas en escalas desacopladas (|Δ ln τ| >= 0.60) transportan energía de forma ortogonal.
            // Por lo tanto, no se canibalizan ni se fuerza un "winner-take-all":
            // - Si ambas bandas ven oportunidades en escalas ortogonales, ambas se preparan como candidatas
            //   para ser evaluadas y despachadas a sus respectivas ranuras armónicas independientes.
            // - Si compiten por la misma banda de frecuencia (|Δ ln τ| < 0.60), la interferencia destructiva
            //   se resuelve seleccionando la de mayor densidad de energía espectral viva.
            // LG-1: ninguna intención sin convicción entra al arbitraje.
            self.diag_sin_conviccion += aplanar_sin_conviccion(&mut fast_intent) as u64;
            self.diag_sin_conviccion += aplanar_sin_conviccion(&mut slow_intent) as u64;
            let mut candidates = candidate_override.unwrap_or([SignalIntent::flat(), SignalIntent::flat()]);
            let mut num_candidates = if candidate_override.is_some() { 2 } else { 0 };

            if num_candidates == 0 && fast_intent.signal != SignalType::Flat && slow_intent.signal != SignalType::Flat {
                let tau_f = if fast_intent.expected_duration_ms > 0 {
                    fast_intent.expected_duration_ms as f64
                } else {
                    micro_tau
                };
                let tau_s = if slow_intent.expected_duration_ms > 0 {
                    slow_intent.expected_duration_ms as f64
                } else {
                    macro_tau
                };
                let diff_ln = ((tau_f.max(10.0)).ln() - (tau_s.max(10.0)).ln()).abs();

                // #593 — UMBRAL DEL CONSEJO: same-direction co-despacha a
                // >= 0.80 (la distancia que el slot admite); opuestas
                // conservan 0.60 (D-431 íntegro para coberturas). Antes,
                // un segundo candidato same-direction en [0.60, 0.80) se
                // despachaba y moría en el slot como colisión silenciosa.
                let umbral_despacho = umbral_codespacho_armonico(
                    fast_intent.signal == slow_intent.signal,
                );
                if diff_ln >= umbral_despacho {
                    // DESACOPLAMIENTO ARMÓNICO CONTINUO:
                    // Frecuencias ortogonales (|Δ ln τ| >= 0.60) representan dinámicas físicas independientes.
                    // Ambas ondas pueden coexistir simultáneamente en ranuras armónicas separadas.
                    candidates[0] = fast_intent;
                    candidates[1] = slow_intent;
                    num_candidates = 2;
                } else {
                    // Mismo armónico: colisión de frecuencias. Arbitrar por coherencia y energía.
                    if fast_intent.signal == slow_intent.signal {
                        // XLIV-10 / F1-036: sin suelo 0,55 y refuerzo constructivo condicionado a evidencia Wilson genuina en ambas ramas.
                        let fast_rama_idx = (fast_intent.volume_flow_rate.round() as usize).min(N_RAMAS - 1);
                        let slow_rama_idx = (slow_intent.volume_flow_rate.round() as usize).min(N_RAMAS - 1);
                        let fast_has_ev = coin_id < self.rama_registro.len()
                            && self.rama_registro[coin_id][fast_rama_idx].mejor_que_el_azar(crate::diffusion::Z95);
                        let slow_has_ev = coin_id < self.rama_registro.len()
                            && self.rama_registro[coin_id][slow_rama_idx].mejor_que_el_azar(crate::diffusion::Z95);
                        let boosted_conf = confianza_superpuesta_con_evidencia(
                            fast_intent.confidence,
                            slow_intent.confidence,
                            fast_has_ev,
                            slow_has_ev,
                        );
                        let (fast_energy, slow_energy) = self
                            .temporal_spectrum
                            .get(coin_id)
                            .map(|s| {
                                (
                                    s.continuous_energy_density(tau_f),
                                    s.continuous_energy_density(tau_s),
                                )
                            })
                            .unwrap_or((1.0, 1.0));
                        let best_duration = if fast_energy >= slow_energy {
                            fast_intent.expected_duration_ms
                        } else {
                            slow_intent.expected_duration_ms
                        };

                        // H0-2 (RONDA 3): atribución honesta — la rama
                        // con mayor convicción transporta la evidencia
                        // (ver `etiqueta_fusion_constructiva`).
                        let etiqueta_conviccion = etiqueta_fusion_constructiva(
                            fast_intent.confidence,
                            fast_intent.volume_flow_rate,
                            slow_intent.confidence,
                            slow_intent.volume_flow_rate,
                        );

                        candidates[0] = SignalIntent {
                            signal: fast_intent.signal,
                            confidence: boosted_conf,
                            expected_duration_ms: best_duration,

                            volume_flow_rate: etiqueta_conviccion,

                            ..fast_intent
                        };
                        num_candidates = 1;
                    } else {
                        let (fast_energy, slow_energy) = self
                            .temporal_spectrum
                            .get(coin_id)
                            .map(|s| {
                                (
                                    s.continuous_energy_density(tau_f),
                                    s.continuous_energy_density(tau_s),
                                )
                            })
                            .unwrap_or((1.0, 1.0));
                        candidates[0] = if fast_energy >= slow_energy {
                            fast_intent
                        } else {
                            slow_intent
                        };
                        num_candidates = 1;
                    }
                }
            } else if num_candidates == 0 && fast_intent.signal != SignalType::Flat {
                candidates[0] = fast_intent;
                num_candidates = 1;
            } else if num_candidates == 0 && slow_intent.signal != SignalType::Flat {
                candidates[0] = slow_intent;
                num_candidates = 1;
            }


            let (admission_snapshot, probe_occupied_at_batch_start) =
                foto_de_admision(&self.arena, coin_id, multi, num_candidates).unzip();
            let mut batch_slots_used = [false; quantum_arena::position::MAX_SPECTRAL_SLOTS];
            let mut batch_probe_admitted = false;

            for c_idx in 0..num_candidates {
                let mut unified_intent = candidates[c_idx];
                if unified_intent.signal == SignalType::Flat {
                    continue;
                }

                // D-474 / CL-74: la modulación de Hurst de la duración se aplica ya
                // antes de las puertas (`tau_de_la_orden`), no aquí.

                // QO-E2a — EL APRENDIZAJE MODULA: el forest online (entrenado
                // con los resultados REALES de cierres previos vía telemetry
                // mmap) opinaba sólo sobre 2 umbrales — su predictor predict_6d
                // no lo llamaba nadie. Ahora: cuando está entrenado (acc>0.55)
                // y predice DESACUERDO fuerte con la intención (prob<0.40 para
                // largo / >0.60 para corto), la confianza se reduce ×0.8.
                // UNILATERAL: el forest nunca AMPLÍA confianza (su acc de
                // clasificación binaria no justifica más agresividad) — sólo
                // puede frenar. Sin desacuerdo o sin entrenamiento: intacto.
                // D-752 — EL FRENO DEL BOSQUE EXIGE EVIDENCIA, NO UNA EXACTITUD
                // SUELTA.
                //
                // QUÉ ESTABA MAL: el freno se armaba con `forest6_acc > 0,55`. Esa
                // cifra la publica el daemon SIN tamaño de muestra, así que 0,56
                // podía venir de 9 aciertos sobre 16 —indistinguible de una moneda
                // al aire— y aun así recortaba un 20 % la confianza, es decir el
                // tamaño de la posición. Los umbrales de desacuerdo (0,40 / 0,60)
                // y el recorte (×0,8) eran tres literales más, sin relación con lo
                // buena que el bosque hubiera demostrado ser.
                //
                // QUÉ GARANTIZA: la autoridad del bosque es su exactitud
                // DIRECCIONAL medida por el propio núcleo sobre las operaciones
                // que el motor ejecutó (apertura: voto; cierre: dirección
                // realizada), leída por su cota inferior de Wilson. Sólo frena si
                // esa cota excluye la moneda al aire al 95 %. Y entonces todo lo
                // demás sale de la misma cota `c`:
                //   · desacuerdo: el bosque debe apartarse de ½ al menos tanto
                //     como su propia ventaja demostrada (`p < 1 − c` para un
                //     largo, `p > c` para un corto);
                //   · recorte: `2·(1 − c)`, que vale 1 (sin freno) cuando el
                //     bosque no demuestra nada y 0 (veto total) cuando acierta
                //     siempre.
                // Con `c = 0,60` la regla reproduce EXACTAMENTE los tres literales
                // antiguos: eran el caso particular de un bosque con un 60 % de
                // acierto demostrado, escrito como si fuera universal.
                // F1-024: Verificación de frescura temporal de forest6_prob.
                // Si forest6_ts_ms es mayor a 15_000 ms respecto al evento (o ausente),
                // la predicción está obsoleta (stale) y se asume neutra 0.5 (sin recorte de confianza).
                let f6_ts = regr_co!(self, coin_id, "forest6_ts_ms", 0.0);
                let f6_stale = f6_ts <= 0.0
                    || (event_time_ms > 0 && event_time_ms.saturating_sub(f6_ts as u64) > 15_000);
                let f6_prob_actual = if f6_stale {
                    0.5
                } else {
                    regr_co!(self, coin_id, "forest6_prob", 0.5)
                };
                // Voto direccional del bosque para esta moneda, o `None` si no
                // opina (el valor por defecto del registry es justo ½).
                let voto_bosque: Option<bool> = if (f6_prob_actual - 0.5).abs() > f64::EPSILON {
                    Some(f6_prob_actual > 0.5)
                } else {
                    None
                };
                if unified_intent.signal != SignalType::Flat {
                    let (cota_bosque, _) =
                        self.bosque_registro[coin_id].intervalo(crate::diffusion::Z95);
                    if cota_bosque > 0.5 {
                        let disagrees = match unified_intent.signal {
                            SignalType::Long => f6_prob_actual < 1.0 - cota_bosque,
                            SignalType::Short => f6_prob_actual > cota_bosque,
                            SignalType::Flat => false,
                        };
                        if disagrees && unified_intent.confidence.is_finite() {
                            let recorte = (2.0 * (1.0 - cota_bosque)).clamp(0.0, 1.0);
                            unified_intent.confidence =
                                (unified_intent.confidence * recorte).clamp(0.0, 1.0);
                        }
                    }
                }

                // D-467, D-472, D-488 & D-496: Escudo Invariante Macro Multiescala (Secular 12h, Superior 2h y Macro 1m/15m).
                // Erradica operaciones a contratendencia del régimen mayor (e.g. comprar Longs en caída o vender Shorts en rally)
                // D-624 (DÉCIMA OLA): antes −3, −8 y −6 pb para tres horizontes (0,04 σ,
                // 0,24 σ y 0,87 σ con ATR del 0,10 %): el escudo bloqueaba largos en
                // cuanto el precio bajaba unos puntos básicos de la EMA de 12 h. Cada
                // tendencia se estandariza con su propia desviación de difusión y se
                // exige significación al 95 %, el mismo criterio para los tres horizontes.
                let shield_atr_ratio = self.feature_engines[coin_id].get_atr_pct();
                let z_secular = crate::diffusion::ema_distance_z(
                    secular_trend,
                    shield_atr_ratio,
                    crate::diffusion::EMA_MACRO_BARS,
                );
                let z_higher = crate::diffusion::ema_distance_z(
                    higher_trend,
                    shield_atr_ratio,
                    crate::diffusion::EMA_TREND_BARS,
                );
                let z_macro = crate::diffusion::ema_spread_z(
                    macro_trend,
                    shield_atr_ratio,
                    crate::diffusion::EMA_FAST_BARS,
                    crate::diffusion::EMA_SLOW_BARS,
                );
                self.diag_dir
                    .funnel_begin(unified_intent.signal, !coin.positions.is_any_open());
                let z95 = crate::diffusion::Z95;
                if (is_confirmed_downtrend || z_secular < -z95 || z_higher < -z95 || z_macro < -z95)
                    && unified_intent.signal == SignalType::Long
                {
                    let cur_atr = self.feature_engines[coin_id].get_atr_pct() * mid_price;
                    let ema_ref = if self.feature_engines[coin_id].kline_ema_slow > 0.0 {
                        self.feature_engines[coin_id].kline_ema_slow
                    } else {
                        self.feature_engines[coin_id].ema_slow
                    };
                    let p_stretch = if ema_ref > 0.0 {
                        (mid_price - ema_ref) / cur_atr
                    } else {
                        0.0
                    };
                    let dynamic_tech_thr = self.arena.config.tech_threshold.load(Ordering::Relaxed);
                    // D-624: capitulación = desplazamiento significativo bajo la EMA de 21 velas.
                    // MOD2/7-011: tras eliminar la rama 3 de downtrend, esta es la
                    // ÚNICA excepción de capitulación extrema del motor (la más
                    // tardía y mejor informada del flujo).
                    let extreme_capitulation =
                        crate::diffusion::atr_stretch_z(p_stretch, crate::diffusion::EMA_SLOW_BARS)
                            < -z95
                            && current_obi > dynamic_obi_thr * 0.8
                            && composite_score > dynamic_tech_thr;
                    if !extreme_capitulation {
                        unified_intent = SignalIntent::flat();
                    }
                } else if (is_confirmed_uptrend
                    || z_secular > z95
                    || z_higher > z95
                    || z_macro > z95)
                    && unified_intent.signal == SignalType::Short
                {
                    let cur_atr = self.feature_engines[coin_id].get_atr_pct() * mid_price;
                    let ema_ref = if self.feature_engines[coin_id].kline_ema_slow > 0.0 {
                        self.feature_engines[coin_id].kline_ema_slow
                    } else {
                        self.feature_engines[coin_id].ema_slow
                    };
                    let p_stretch = if ema_ref > 0.0 {
                        (mid_price - ema_ref) / cur_atr
                    } else {
                        0.0
                    };
                    let dynamic_tech_thr = self.arena.config.tech_threshold.load(Ordering::Relaxed);
                    // D-624: euforia = desplazamiento significativo sobre la EMA de 21 velas.
                    // MOD2/7-011: única excepción de blow-off tras eliminar la
                    // rama 3 de uptrend.
                    let extreme_blowoff =
                        crate::diffusion::atr_stretch_z(p_stretch, crate::diffusion::EMA_SLOW_BARS)
                            > z95
                            && current_obi < -dynamic_obi_thr * 0.8
                            && composite_score < -dynamic_tech_thr;
                    if !extreme_blowoff {
                        unified_intent = SignalIntent::flat();
                    }
                }

                self.diag_dir
                    .funnel_checkpoint(unified_intent.signal, direction_diag::STAGE_MACRO);
                // X-016 plenitud (REHAB-1b): ACONDICIONAMIENTO ESPECTRAL de la
                // entrada unificada. La persistencia de la escala dominante
                // (medida: autocorrelación de sorpresas — tendencia +1, reversión
                // −1, ruido 0) modula la confianza: tendencia confirmada la
                // preserva (×1), ruido la modula suavemente, reversión la castiga si es tendencial.
                // X-016 & #563: ACONDICIONAMIENTO BAJO EL CAMPO MULTIVARIANTE CONTINUO TEMPORAL ESPECTRAL
                // El mercado se comprende en todas sus 32 partes espectrales (1 ns a 146 años) como un campo continuo.
                // X-016 & #564: ACONDICIONAMIENTO INTEGRAL DEL CAMPO CONTINUO TEMPORAL ESPECTRAL
                // Evalúa el tensor espectral en todas sus dimensiones físicas:
                // 1. Marea macro (swing 60% + secular 40%): portadora de energía de fondo.
                // 2. Coherencia espectral multiescala (táctico 40% + swing 35% + secular 25%).
                // 3. Alineación táctica inmediata (no entrar en cuchillo cayendo o clímax).
                // 4. Entropía de Shannon del campo (rechazar desorden térmico).
                if unified_intent.signal != SignalType::Flat
                    && let Some(spec) = self.temporal_spectrum.get(coin_id)
                {
                    let is_long = unified_intent.signal == SignalType::Long;
                    let sign = if is_long { 1.0 } else { -1.0 };
                    let coherence = spec.spectral_coherence(is_long);
                    let macro_tide =
                        (spec.swing_score() * 0.60 + spec.secular_score() * 0.40) * sign;
                    let tactical_align = spec.tactical_score() * sign;
                    let field = spec.spectral_field(is_long);
                    let tau_dom = spec.dominant_tau_ms;
                    let persist = spec.persistence_at(tau_dom);

                    // LEY DE RESONANCIA CUÁNTICA ESPECTRAL MULTIVARIANTE (#565, #566 & #567):
                    // El mercado se comprende en todas sus 32 partes como un continuo ondulatorio.
                    // En lugar de un veto binario booleano rígido (que destruía el 97% del flujo y prohibía comprar pullbacks),
                    // el tensor espectral clasifica el régimen continuo y MODULA LA CONVICCIÓN analíticamente:
                    // 1. Régimen de Continuación / Impulso: marea macro >= -0.05 && alineación táctica >= 0.0.
                    // 2. Régimen de Absorción / Compra en Retroceso (Pullback): marea macro > 0.05 && táctico < 0.0 && soporte de fase.
                    let carrier_tau_ms = spec.macro_resonant_tau_ms();
                    let resonant_tau_ms = spec.continuous_resonant_tau_ms();
                    let z_carrier = spec.momentum_z_at(carrier_tau_ms);
                    let z_resonant = spec.momentum_z_at(resonant_tau_ms);

                    let wave_phase_ok = if is_long {
                        (z_carrier <= 0.35 && z_resonant <= 0.55) || persist > 0.50
                    } else {
                        (z_carrier >= -0.35 && z_resonant >= -0.55) || persist > 0.50
                    };

                    let is_momentum_expansion = macro_tide >= -0.05 && tactical_align >= 0.0;
                    let is_dip_pullback =
                        macro_tide > 0.02 && tactical_align < 0.0 && wave_phase_ok;
                    let directional_flow_ok = is_momentum_expansion || is_dip_pullback;

                    // Condiciones extremas de degradación física (únicas que justifican cancelación de señal):
                    // - Operar contra marea macro profunda (macro_tide < -0.15)
                    // - Caos térmico desacoplado puro (entropía > 0.98)
                    // - Coherencia colapsada a cero (< 0.02)
                    // (Ola XLII·A3b) EXTREMOS Z-TIPIFICADOS contra la historia
                    // del propio campo: una entropía de 0,97 es extrema en un
                    // mercado que suele vivir en 0,80 y no lo es en uno de 0,97
                    // crónico; una marea de −0,20 es profunda si el campo suele
                    // moverse a ±0,08. EWMAs por símbolo (α≈1/300 intents),
                    // fallback a los literales históricos en calentamiento.
                    //
                    // Ola XLIV: momentos corregidos por sesgo + 30 eventos
                    // efectivos de calentamiento (mismo defecto que el CVD:
                    // tras UN intent la σ de la marea valía ≈ 0,057·|marea| y
                    // cualquier marea contraria quedaba «extrema»).
                    const ALPHA_CAMPO: f64 = 0.0033;
                    let coin_f = &self.arena.coins[coin_id];
                    {
                        let tide_neutral = spec.swing_score() * 0.60 + spec.secular_score() * 0.40;
                        let peso = coin_f.campo_ewma_peso.load(Ordering::Relaxed);
                        let (new_tide_sq, new_peso) = crate::calibration::ewma_con_peso(
                            tide_neutral * tide_neutral,
                            coin_f.tide_sq_ewma.load(Ordering::Relaxed),
                            peso,
                            ALPHA_CAMPO,
                        );
                        let ent = field.spectral_entropy;
                        let (new_m, _) = crate::calibration::ewma_con_peso(
                            ent,
                            coin_f.entropy_mean_ewma.load(Ordering::Relaxed),
                            peso,
                            ALPHA_CAMPO,
                        );
                        let (new_sq, _) = crate::calibration::ewma_con_peso(
                            ent * ent,
                            coin_f.entropy_sq_ewma.load(Ordering::Relaxed),
                            peso,
                            ALPHA_CAMPO,
                        );
                        coin_f.tide_sq_ewma.store(new_tide_sq, Ordering::Relaxed);
                        coin_f.entropy_mean_ewma.store(new_m, Ordering::Relaxed);
                        coin_f.entropy_sq_ewma.store(new_sq, Ordering::Relaxed);
                        coin_f.campo_ewma_peso.store(new_peso, Ordering::Relaxed);
                    }
                    let campo_peso = coin_f.campo_ewma_peso.load(Ordering::Relaxed);
                    let extreme_entropy = match crate::calibration::momentos_ewma_corregidos(
                        coin_f.entropy_mean_ewma.load(Ordering::Relaxed),
                        coin_f.entropy_sq_ewma.load(Ordering::Relaxed),
                        campo_peso,
                        ALPHA_CAMPO,
                    ) {
                        Some((ent_mean, ent_sd)) if ent_sd.is_finite() && ent_sd > 1e-3 => {
                            field.spectral_entropy > ent_mean + 2.0 * ent_sd
                        }
                        _ => field.spectral_entropy > 0.98,
                    };
                    // La marea se mide alrededor de 0 (RMS): media nula,
                    // segundo momento corregido.
                    let tide_rms = crate::calibration::momentos_ewma_corregidos(
                        0.0,
                        coin_f.tide_sq_ewma.load(Ordering::Relaxed),
                        campo_peso,
                        ALPHA_CAMPO,
                    )
                    .map(|(_, sd)| sd)
                    .filter(|sd| sd.is_finite() && *sd > 1e-3);
                    let extreme_counter_tide = match tide_rms {
                        Some(tide_sd) => (-macro_tide) > 2.0 * tide_sd,
                        None => macro_tide < -0.15,
                    };
                    // (Ola XLI·D3) La incoherencia sólo veta con campo CALIENTE: el
                    // espectro recién nacido tiene coherencia 0 por construcción y el
                    // veto era un never-start (agudizaba el bloqueo del oráculo). Sin
                    // τ resonante aún no hay campo que declarar incoherente: se modula.
                    let extreme_incoherence = coherence < 0.02 && field.total_energy > 1e-12;

                    if !directional_flow_ok
                        || extreme_entropy
                        || extreme_counter_tide
                        || extreme_incoherence
                    {
                        unified_intent.signal = SignalType::Flat;
                    } else {
                        // MODULACIÓN ARMÓNICA CONTINUA DE CONFIANZA (#573):
                        // La convicción respira armónicamente con el tensor espectral (coherencia, marea macro y entropía)
                        // centrada en la identidad (1.0), amplificando en resonancia constructiva y atenuando en ruido térmico.
                        let is_trending_mode = is_confirmed_uptrend || is_confirmed_downtrend;
                        let directional_persist = if is_trending_mode { persist } else { -persist };
                        let mod_coherence = (1.0 + 0.40 * (coherence - 0.15)).clamp(0.75, 1.25);
                        let mod_tide =
                            (1.0 + 0.25 * macro_tide.clamp(-0.80, 0.80)).clamp(0.80, 1.20);
                        let mod_entropy =
                            (1.0 - 0.20 * (field.spectral_entropy - 0.65)).clamp(0.85, 1.15);
                        let mod_persist = (1.0 + 0.15 * directional_persist).clamp(0.85, 1.15);
                        let spectral_multiplier =
                            (mod_coherence * mod_tide * mod_entropy * mod_persist)
                                .clamp(0.65, 1.35);

                        // (Ola XLIII·A — ACTUADOR EN TELEMETRÍA, tras medir 2×)
                        // El detector (W₁ + BOCPD) se queda; el DESCUENTO de
                        // convicción se retira hasta calibrar sobre tape real.
                        // Medido en el oráculo: con la estadística de trans-
                        // porte del fixture sintético (W₁ fluctuante, saltos
                        // constantes), p_transition vive arriba y el descuento
                        // grava la sesión entera — 20→15 genes (dos calibra-
                        // ciones probadas, piso incluido). Calibrar el actuador
                        // contra las estadísticas de un fixture es la clase de
                        // número inventado que la doctrina D-751 prohíbe: la
                        // door vuelve a OBSERVACIÓN y se reactiva con la
                        // distribución de p_transition medida en vivo.
                        let p_transition = self
                            .w1_bocpd
                            .get(coin_id)
                            .and_then(|o| o.transition_probability())
                            .unwrap_or(0.0);
                        // F1-033: Actuador de transición gobernado: si está habilitado por gobernanza
                        // (bocpd_actuator_enabled > 0.0) y p_transition > 0.50, atenúa suavemente la confianza
                        // hasta 20% protegiendo contra rupturas violentas en transición espectral.
                        let transition_penalty =
                            if regr_f!(self, "bocpd_actuator_enabled").unwrap_or(0.0) > 0.0
                                && p_transition > 0.50
                            {
                                (1.0 - 0.40 * (p_transition - 0.50)).clamp(0.80, 1.0)
                            } else {
                                1.0
                            };

                        // XLIV-10: sin suelo 0,45 (deshacía el freno del bosque).
                        unified_intent.confidence = confianza_modulada(
                            unified_intent.confidence,
                            spectral_multiplier * transition_penalty,
                        );

                        // (Ola XLV·G) MODULACIÓN POR CONTAGIO: si ESTE símbolo
                        // es un SEGUIDOR neto (recibe más contagio Hawkes del
                        // que emite), parte de su movimiento ya está explicado
                        // por el líder — el edge propio es menor. El
                        // modulador descuenta hasta 30% por sigmoide.
                        // #598 (revisión cruzada CL): el publicador escribe el
                        // slot POR MONEDA `c{id}:…` (set_for_coin) y la lectura
                        // scoped `{SYM}_…`/global jamás lo encuentra — el
                        // modulador nació muerto. El slot del escritor es el
                        // mismo que lee correlation_guard (get_for_coin_or).
                        let contagion_net_role =
                            regr_co!(self, coin_id, "hawkes_contagion_net_role", 0.0);
                        unified_intent.confidence =
                            signal_engine::contagion_modulator::modulate_by_net_role(
                                unified_intent.confidence,
                                contagion_net_role,
                            );

                        // CL-74 (F3.2-01): la convergencia hacia el centroide τ*
                        // (#565) ya está en `tau_de_la_orden`, antes de las puertas.
                    }
                }

                // D-620 (DÉCIMA OLA): aquí había un segundo gate de confianza sobre el
                // mismo gen, `(min_confidence_btc·0,85).clamp(0,48; 0,72)`. El
                // risk-engine exige después `min_confidence_btc·[1; 1,0645]`, que
                // siempre es mayor: este gate nunca decidía nada y sólo repetía con
                // otra fórmula una regla que vive en un único sitio.

                let current_cap = self.arena.unified_capital.load(Ordering::Relaxed);
                let _global_leverage = self
                    .arena
                    .config
                    .global_leverage
                    .load(Ordering::Relaxed)
                    .clamp(1.0, 50.0);

                // Capacidad agotada veta este intento. Solo el patrimonio acreditado arma el latch.
                if current_cap <= 0.0 {
                    marcar_insolvencia_si_acreditada(&self.arena);
                    return (
                        MultiEventEmissions {
                            entries,
                            closed_order,
                        },
                        None,
                    );
                }

                self.diag_dir
                    .funnel_checkpoint(unified_intent.signal, direction_diag::STAGE_SPECTRAL);
                // D-463: Unified Anti-Whiplash & Cycle Reset Guard (Erradicación del Chopping Post-Salida)
                if unified_intent.signal != SignalType::Flat {
                    let last_close = coin.last_close_ts.load(Ordering::Relaxed);
                    if last_close > 0 {
                        let elapsed_ms = event_time_ms.saturating_sub(last_close);
                        let last_is_long = coin.last_close_is_long.load(Ordering::Relaxed);
                        let last_was_win = coin.last_close_was_win.load(Ordering::Relaxed);
                        let is_same_dir = (unified_intent.signal == SignalType::Long
                            && last_is_long)
                            || (unified_intent.signal == SignalType::Short && !last_is_long);

                        let cur_atr = self.feature_engines[coin_id].get_atr_pct() * mid_price;
                        let ema_ref = if self.feature_engines[coin_id].kline_ema_slow > 0.0 {
                            self.feature_engines[coin_id].kline_ema_slow
                        } else {
                            self.feature_engines[coin_id].ema_slow
                        };
                        let p_stretch = if ema_ref > 0.0 {
                            (mid_price - ema_ref) / cur_atr
                        } else {
                            0.0
                        };

                        // D-757 — LAS VENTANAS DEL ANTI-WHIPLASH RESPIRAN CON τ.
                        //
                        // QUÉ ESTABA MAL: 45 s, 60 s, 3 min, 20 min, 1 h y 2 h
                        // escritos a mano, más tres estiramientos en ATR crudo
                        // (0,25 / 0,30 / 0,10). Un motor que declara operar un
                        // CONTINUO de horizontes no puede llevar un calendario
                        // fijo: tres minutos son una eternidad para una tesis de
                        // 30 s y un parpadeo para una de doce horas. La misma
                        // línea protegía de más en la banda rápida y de menos en
                        // la lenta, y el escalón de racha (180 s → 20 min → 1 h →
                        // 2 h) ni siquiera era regular.
                        //
                        // QUÉ GARANTIZA: la unidad es τ —el horizonte con el que
                        // se dimensionó la operación que acaba de cerrarse— y la
                        // escalada por racha es la misma escalera binaria del
                        // enfriamiento (D-754), con el mismo techo: más allá del
                        // horizonte más lento que el motor opera, esto deja de ser
                        // un veto y pasa a ser un apagado.
                        //
                        // Los estiramientos pasan a ser pruebas de SIGNO. Lo que
                        // las tres reglas querían decir es «el precio todavía no
                        // ha vuelto de donde lo dejamos», y eso es el signo de la
                        // distancia a la media, no una fracción de ATR: 0,25 ATR
                        // equivale a 0,18 σ en la distribución de esa distancia —
                        // ni siquiera es un desplazamiento distinguible de cero—,
                        // así que el número no aportaba el matiz que aparentaba.
                        let ventana_base_ms = enfriamiento_base_ms;
                        let transcurrido_ms = elapsed_ms as f64;
                        let whiplash_veto = if last_was_win {
                            // POST-WIN: la pata impulsiva se monetizó. Prohibido
                            // recomprar el techo del rally (o revender el suelo
                            // del desplome) mientras no haya pasado un horizonte
                            // completo Y el precio siga extendido en la misma
                            // dirección que se acaba de cobrar.
                            if is_same_dir {
                                transcurrido_ms < ventana_base_ms
                                    && ((unified_intent.signal == SignalType::Long
                                        && p_stretch > 0.0)
                                        || (unified_intent.signal == SignalType::Short
                                            && p_stretch < 0.0))
                            } else {
                                // Giro a contratendencia post-win: es una tesis
                                // nueva, y como cualquier otra necesita que el
                                // mercado haya tenido un horizonte para producirla.
                                transcurrido_ms < ventana_base_ms
                            }
                        } else if !is_same_dir {
                            // POST-LOSS (SL) a contratendencia: prohibido vender la
                            // capitulación que acaba de saltar un stop de largo, o
                            // comprar la euforia que saltó uno de corto, durante un
                            // horizonte; pasado éste, sólo mientras el precio siga
                            // extendido en esa misma dirección adversa.
                            // F1-047: Acotado con techo temporal max_ventana_ms =
                            // (ventana_base_ms * 2.0).min(TAU_ANCHOR_SLOW_MS).
                            // Erradica la parálisis infinita donde un stop de largo
                            // bloqueaba indefinidamente los cortos mientras el precio
                            // permaneciera bajo la EMA en un tramo tendencial bajista.
                            let ventana_max_ms = (ventana_base_ms * 2.0)
                                .min(quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS);
                            transcurrido_ms < ventana_base_ms
                                || (transcurrido_ms < ventana_max_ms
                                    && ((unified_intent.signal == SignalType::Short
                                        && p_stretch < 0.0)
                                        || (unified_intent.signal == SignalType::Long
                                            && p_stretch > 0.0)))
                        } else {
                            // POST-LOSS en la MISMA dirección: retroceso binario
                            // sobre el horizonte, idéntico al del enfriamiento.
                            let is_scalp_long = unified_intent.signal == SignalType::Long;
                            let streak = self.feature_engines[coin_id]
                                .get_active_directional_streak_ms(
                                    is_scalp_long,
                                    enfriamiento_base_ms,
                                );
                            let requerido_ms = (ventana_base_ms * (streak.min(8) as f64).exp2())
                                .min(quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS);
                            let time_veto = transcurrido_ms < requerido_ms;
                            // Con racha demostrada, además se exige que la entrada
                            // esté en el lado correcto de la media: prohibido
                            // vender por debajo de ella o comprar por encima.
                            let stretch_veto = streak >= 2
                                && ((unified_intent.signal == SignalType::Short
                                    && p_stretch < 0.0)
                                    || (unified_intent.signal == SignalType::Long
                                        && p_stretch > 0.0));
                            time_veto || stretch_veto
                        };

                        if whiplash_veto {
                            unified_intent = SignalIntent::flat();
                        }
                    }
                }

                self.diag_dir
                    .funnel_checkpoint(unified_intent.signal, direction_diag::STAGE_WHIPLASH);
                // MOD2/7-011 (INFORME DECIMOCUARTO, FOCO 2 «Rigidez de filtros»):
                // aquí existía una SEGUNDA evaluación del veto Bayesiano D-472 —
                // la repetición literal de la que ya aplicó al `fast_intent`
                // aguas arriba (misma condición: Long ⇒ composite ≥ 0, Short ⇒
                // composite ≤ 0). Tautología serial: cualquier intención que la
                // primera ya mató no llega aquí, y la que pasa la primera no
                // aporta información nueva al flujo. Se elimina la segunda
                // evaluación; la única vive junto a la generación de señales.
                self.diag_dir
                    .funnel_checkpoint(unified_intent.signal, direction_diag::STAGE_BAYES);
                // D-499: Invariante de Convicción Post-Racha Direccional Universal
                // (Cross-Horizon Directional Loss Streak Firewall).
                //
                // D-756 — QUÉ ESTABA MAL: la «convicción institucional» se escribía
                // como cuatro números absolutos —(|score| ≥ 0,28; |OBI| ≥ 0,18) a
                // partir de dos pérdidas y (0,32; 0,22) a partir de tres—. Ninguno
                // depende del instrumento: en un libro grueso y quieto |OBI| = 0,18
                // es el estado HABITUAL —el cortafuegos no cortaba nada— y en uno
                // fino y nervioso es inalcanzable —cortaba siempre—. Además el
                // escalón entre dos y tres pérdidas era del 14 %, una cifra sin
                // origen, y una cuarta o quinta pérdida no cambiaba nada.
                //
                // QUÉ GARANTIZA: los dos suelos salen de la DISTRIBUCIÓN MEDIDA de
                // este símbolo con los estimadores P² que ya existían —el percentil
                // 85 de |composite_score| y el 80 de |OBI|—, de modo que «convicción»
                // significa un EVENTO en la distribución propia del activo y no un
                // número escrito a mano. La escalada es la misma escalera binaria
                // del enfriamiento (D-754) y de la exigencia de libro, leída desde
                // el primer nivel en que este cortafuegos actúa: como sólo engancha
                // a partir de la segunda pérdida, la racha efectiva es `streak − 1`,
                // así que dos pérdidas piden el suelo medido, tres lo duplican,
                // cuatro lo cuadruplican. El techo de 1 es físico: tanto
                // `composite_score` (acotado a [−1, 1] en su construcción) como
                // |OBI| no pueden valer más, de modo que saturar es vetar.
                if unified_intent.signal == SignalType::Short {
                    let streak = self.feature_engines[coin_id]
                        .get_active_directional_streak_ms(false, enfriamiento_base_ms);
                    if streak >= 2 {
                        let nivel = streak.saturating_sub(1);
                        let min_score = exigencia_tras_racha(piso_score_medido, nivel);
                        let min_obi = exigencia_tras_racha(piso_obi_medido, nivel);
                        if composite_score > -min_score || current_obi > -min_obi {
                            unified_intent = SignalIntent::flat();
                        }
                    }
                } else if unified_intent.signal == SignalType::Long {
                    let streak = self.feature_engines[coin_id]
                        .get_active_directional_streak_ms(true, enfriamiento_base_ms);
                    if streak >= 2 {
                        let nivel = streak.saturating_sub(1);
                        let min_score = exigencia_tras_racha(piso_score_medido, nivel);
                        let min_obi = exigencia_tras_racha(piso_obi_medido, nivel);
                        if composite_score < min_score || current_obi < min_obi {
                            unified_intent = SignalIntent::flat();
                        }
                    }
                }

                self.diag_dir
                    .funnel_checkpoint(unified_intent.signal, direction_diag::STAGE_STREAK);
                // D-475: Escudo Invariante de Microestructura L2 Universal (Cross-Horizon OBI Veto)
                // Prohibido abrir Long si el libro L2 muestra presión vendedora pasiva y prohibido abrir
                // Short si muestra soporte comprador pasivo, salvo capitulación/euforia estadística.
                // D-688 (DÉCIMA OLA): la presión se exigía con |OBI| > 0,10 y la excepción con
                // «|Z| > 2,5», que en realidad eran 2,5 ATR. Ahora la presión debe superar z95 veces
                // la desviación del ruido del propio libro, y la excepción es el mismo z95 sobre la
                // distancia a la EMA de 21 velas. Durante el calentamiento del ruido no hay veto.
                let obi_pressure_threshold = self.feature_engines[coin_id]
                    .obi_noise
                    .sd()
                    .map(|sd| crate::diffusion::Z95 * sd)
                    .unwrap_or(f64::INFINITY);
                if unified_intent.signal == SignalType::Long
                    && current_obi < -obi_pressure_threshold
                {
                    let cur_atr = self.feature_engines[coin_id].get_atr_pct() * mid_price;
                    let ema_ref = if self.feature_engines[coin_id].kline_ema_slow > 0.0 {
                        self.feature_engines[coin_id].kline_ema_slow
                    } else {
                        self.feature_engines[coin_id].ema_slow
                    };
                    let p_stretch = if ema_ref > 0.0 {
                        (mid_price - ema_ref) / cur_atr
                    } else {
                        0.0
                    };
                    if crate::diffusion::atr_stretch_z(p_stretch, crate::diffusion::EMA_SLOW_BARS)
                        >= -crate::diffusion::Z95
                    {
                        unified_intent = SignalIntent::flat();
                    }
                } else if unified_intent.signal == SignalType::Short
                    && current_obi > obi_pressure_threshold
                {
                    let cur_atr = self.feature_engines[coin_id].get_atr_pct() * mid_price;
                    let ema_ref = if self.feature_engines[coin_id].kline_ema_slow > 0.0 {
                        self.feature_engines[coin_id].kline_ema_slow
                    } else {
                        self.feature_engines[coin_id].ema_slow
                    };
                    let p_stretch = if ema_ref > 0.0 {
                        (mid_price - ema_ref) / cur_atr
                    } else {
                        0.0
                    };
                    if crate::diffusion::atr_stretch_z(p_stretch, crate::diffusion::EMA_SLOW_BARS)
                        <= crate::diffusion::Z95
                    {
                        unified_intent = SignalIntent::flat();
                    }
                }

                // F8-P10: Invariante Universal de Flujo Institucional y Agresión de Mercado (CVD Universal Guard)
                // La cinta de transacciones ejecutadas reales (CVD) es la huella digital inmutable del capital agresor.
                // Prohibido comprar (Long) si el volumen agresor neto es fuertemente vendedor (rolling_cvd < -0.12).
                // Prohibido vender (Short) si el volumen agresor neto es fuertemente comprador (rolling_cvd > 0.12).
                // (Ola XLII·A3a) El veto lee la z del CVD: significación del 95 %
                // CONTRA SU PROPIA DISTRIBUCIÓN (un −0,12 fijo vetaba ruido en
                // libros tranquilos y pasaba extremos en libros ruidosos). Con
                // σ aún en calentamiento, fallback al literal histórico.
                let cvd_adverso_long = if cvd_z_warm {
                    cvd_z < -crate::diffusion::Z95
                } else {
                    rolling_cvd < -0.12
                };
                let cvd_adverso_short = if cvd_z_warm {
                    cvd_z > crate::diffusion::Z95
                } else {
                    rolling_cvd > 0.12
                };
                if (unified_intent.signal == SignalType::Long && cvd_adverso_long)
                    || (unified_intent.signal == SignalType::Short && cvd_adverso_short)
                {
                    unified_intent = SignalIntent::flat();
                }

                self.diag_dir
                    .funnel_checkpoint(unified_intent.signal, direction_diag::STAGE_L2);
                // D-696 (DÉCIMA OLA · auditoría integral): UN SOLO SITIO DECIDE SI LA
                // PREDICCIÓN ESTÁ DE ACUERDO CON LA DIRECCIÓN.
                //
                // Aquí vivía el escudo neuronal (D-473/D-477, con su banda D-688 y la
                // puerta de habilidad D-695): vetaba un largo con `ml_prob < 0,5` y un
                // corto con `ml_prob > 0,5`. B3.18 puso el mismo juicio —con los
                // umbrales del GENOMA, no con el literal ½— en el punto único de
                // entrada. Los dos umbrales salen del mismo `ml_prob` (línea 1717) y
                // `ml_gate_thresholds` garantiza `largo ≥ ½ ≥ corto`, de modo que todo
                // lo que este escudo vetaba lo veta después la puerta genómica: era
                // una segunda fuente de verdad, más laxa, con una excepción de
                // extensión que no cambiaba ninguna apertura.
                //
                // Medición sobre datos reales (junio-julio 2026, 34 M de eventos por
                // ventana) de la puerta de habilidad D-695 frente al escudo sin
                // puerta: aptitud media −0,1428 con la puerta y −0,1290 sin ella. La
                // regla pre-registrada era conservar D-695 sólo si no empeoraba; no la
                // supera, y al unificar el juicio en la puerta genómica desaparece.
                // El `SkillTracker` se conserva como TELEMETRÍA: mide si el ensamble
                // tiene habilidad, sin decidir nada.
                let neural_skill = if coin_id < self.ensembles.len() {
                    self.ensembles[coin_id].has_significant_skill()
                } else {
                    self.ensemble.has_significant_skill()
                };
                let (ml_gate_long, ml_gate_short) = crate::calibration::ml_gate_thresholds(
                    self.arena.config.ml_threshold_long.load(Ordering::Relaxed),
                    self.arena.config.ml_threshold_short.load(Ordering::Relaxed),
                );
                let neural_against_long =
                    unified_intent.signal == SignalType::Long && ml_prob < ml_gate_long;
                let neural_against_short =
                    unified_intent.signal == SignalType::Short && ml_prob > ml_gate_short;
                if neural_against_long || neural_against_short {
                    self.diag_dir
                        .record_neural_gate(neural_against_long, neural_skill);
                }

                // F8-P11: Invariante de Alineación Predictiva Neural y Ensamble ML
                // Si el ensamble completo ha demostrado habilidad estadística (neural_skill):
                // aplicar estrictamente los umbrales de puerta del genoma (ml_gate_long / ml_gate_short).
                // Si el ensamble aún no demuestra habilidad (cold start / red descalibrada) pero existe
                // un bosque del roster validado (has_roster_model), la alineación la dicta la convicción
                // del propio bosque (diag_forest_p vs ml_model_base), impidiendo que una red fría inhiba al bosque.
                // (Ola XLI·D4) UNA SOLA PUERTA ML: este shield duplicaba el ML-GATE
                // de abajo (B3.18/B3.36/S-6, lift espectral y lectura pura) decidiendo
                // con entradas DISTINTAS (ml_prob con spot_bias / bosque / 0.50 literal):
                // el tardío siempre ganaba y las dos puertas podían discrepar sin
                // telemetría que lo delatara. Pasa a diagnóstico de desalineación; la
                // decisión la toma el ML-GATE S-6 (único).
                let ml_align_desalineado = if neural_skill {
                    (unified_intent.signal == SignalType::Long && ml_prob < ml_gate_long)
                        || (unified_intent.signal == SignalType::Short && ml_prob > ml_gate_short)
                } else if has_roster_model {
                    let forest_p = diag_forest_p.unwrap_or(0.5);
                    (unified_intent.signal == SignalType::Long && forest_p < ml_model_base)
                        || (unified_intent.signal == SignalType::Short && forest_p > ml_model_base)
                } else {
                    (unified_intent.signal == SignalType::Long && ml_prob < 0.50)
                        || (unified_intent.signal == SignalType::Short && ml_prob > 0.50)
                };
                if ml_align_desalineado {
                    // Sólo diagnóstico: cuenta la desalineación de la vista legacy;
                    // NO aplana la intención (decide el ML-GATE).
                }

                self.diag_dir
                    .funnel_checkpoint(unified_intent.signal, direction_diag::STAGE_NEURAL);

                let is_long_intent = unified_intent.signal == SignalType::Long;
                let tau_intent_ms = if unified_intent.expected_duration_ms > 0 {
                    unified_intent.expected_duration_ms as f64
                } else {
                    self.temporal_spectrum
                        .get(coin_id)
                        .map(|s| s.dominant_tau_ms)
                        .unwrap_or(30_000.0)
                };

                // Legacy scale-distance admission over three physical slots.
                // The 0.80 log-distance policy is not measured spectral independence.
                let maybe_slot = if let Some(snapshot) = &admission_snapshot {
                    batch_resonant_slot(snapshot, &batch_slots_used, tau_intent_ms, is_long_intent)
                } else {
                    coin.positions
                        .find_resonant_slot(tau_intent_ms, is_long_intent)
                };
                let raw_slot_available = maybe_slot.is_some();
                // QO-589 — telemetría del rechazo de slot (observabilidad, no
                // política): un candidato no plano que no consigue slot muere
                // en silencio; sin esta razón el hueco de despacho [0.60, 0.80)
                // de la fusión D-431 es inmedible y la decisión de consejo sobre
                // el umbral vuela a ciegas.
                if unified_intent.signal != SignalType::Flat && !raw_slot_available {
                    let razon = coin.positions.razon_sin_slot(tau_intent_ms, is_long_intent) as f64;
                    regc!(self, coin_id, "qo_slot_rechazo", razon);
                }
                let target_pos_slot = maybe_slot.unwrap_or(0);

                // QO-588 — GATE DE PIRÁMIDE LIMPIA (restauración). Historia del
                // defecto: el contrato legacy exigía retorno no realizado >= 28 pb
                // para apilar en la misma dirección; el D9 (Ola XLI) estrechó su
                // banda de 1.50 a 0.80 para eliminar la contradicción con el
                // despacho multi-banda — pero 0.80 es EXACTAMENTE la distancia que
                // `find_resonant_slot` ya exige para devolver un slot, así que la
                // rama `diff_ln < 0.80` quedó inalcanzable y la disciplina
                // «piramidar sólo en ganancia» murió en silencio (señalización de
                // Claude). Aquí la regla es uniforme e independiente de la
                // distancia: |Δlnτ| grande declara energía ortogonal (D-431), no
                // riesgo independiente — escalas distantes del mismo símbolo y
                // signo comparten cartera. No acredita stop protector ni ganancia
                // asegurada: sólo exige que la apuesta previa pague antes de
                // doblarle la exposición.
                let same_dir_unsecured = raw_slot_available
                    && if let Some(snapshot) = &admission_snapshot {
                        batch_same_direction_unsecured(snapshot, is_long_intent, mid_price)
                    } else {
                        coin.positions.misma_direccion_sin_asegurar(
                            tau_intent_ms,
                            is_long_intent,
                            mid_price,
                        )
                    };
                let slot_available = raw_slot_available && !same_dir_unsecured;
                // RB-E2: la intención que muere aquí no llega al riesgo; se cuenta.
                if unified_intent.signal != SignalType::Flat && !slot_available {
                    self.diag_embudo
                        .registrar_sin_ranura(!coin.positions.is_any_open(), same_dir_unsecured);
                }

                // --- APERTURA MULTI-HORIZONTE CONTINUA INTEGRAL ---
                if unified_intent.signal != SignalType::Flat && slot_available {
                    // D-619 (DÉCIMA OLA): la confianza que entra en el Kelly era una
                    // puntuación heurística tratada como probabilidad. La posición guarda
                    // la puntuación cruda para que el calibrador aprenda de ella.
                    // D-690: la probabilidad calibrada NO sustituye a la puntuación. Con
                    // ella en `confidence`, el gate del risk-engine (en la escala de la
                    // puntuación) lo rechazaba todo tras las primeras pérdidas y el
                    // calibrador —que sólo aprende de lo ejecutado— dejaba de recibir
                    // datos: 2 operaciones por ventana frente a 56 y 40. Viaja aparte y
                    // sólo alimenta el Kelly, donde reducir tamaño no crea un estado
                    // absorbente. Calibrar la selección exige resultados contrafactuales.
                    let raw_confidence_score = unified_intent.confidence;
                    let mut calibrated_intent = unified_intent;
                    // Cierre del lazo adaptativo por moneda con fallback bayesiano al calibrador global:
                    // Ola XLIV: `calibrate_at` olvida la evidencia con el tiempo
                    // sin operar; sin él, una p hundida vetaba la moneda en el EV
                    // para siempre (estado absorbente: sin operaciones no hay datos
                    // que la corrijan).
                    let cal_prob = if coin_id < self.calibrator_by_coin.len()
                        && self.calibrator_by_coin[coin_id].observations() >= 5
                    {
                        self.calibrator_by_coin[coin_id]
                            .calibrate_at(raw_confidence_score, event_time_ms)
                    } else {
                        self.confidence_calibrator
                            .calibrate_at(raw_confidence_score, event_time_ms)
                    };
                    calibrated_intent.win_probability = cal_prob;
                    let candidate_is_probe =
                        risk_engine::sonda::en_fase_de_sonda(&self.arena, coin_id);
                    let order = self.risk_engine.evaluate_quantum_order_impl(
                        coin_id,
                        &calibrated_intent,
                        &self.arena,
                        probe_occupied_at_batch_start
                            .map(|ocupada| ocupada || (candidate_is_probe && batch_probe_admitted)),
                        if calibrated_intent.signal == SignalType::Long {
                            compra
                        } else {
                            venta
                        },
                    );
                    // CAPITAL-UNICO V4H (INV-F): el dimensionable con el que Risk decidio;
                    // se revalida bajo la puerta al reservar.
                    let capital_de_la_decision = self.risk_engine.capital_evaluado();
                    self.diag_dir.record_risk(
                        calibrated_intent.signal == SignalType::Long,
                        calibrated_intent.confidence,
                        order.signal != SignalType::Flat,
                    );
                    // RB-E2: el motivo de ESTE núcleo (lectura local al hilo, justo
                    // tras su evaluación), no el contador global del proceso.
                    self.diag_embudo.registrar_riesgo(
                        !coin.positions.is_any_open(),
                        order.signal != SignalType::Flat,
                        risk_engine::ultimo_rechazo(),
                    );
                    // RB-V1b: lo que el riesgo rechaza DESPUÉS de calcular la
                    // geometría (confianza, EV, viabilidad, nocional, fee…) se
                    // juzga en sombra con esa misma geometría. Sólo se escribe.
                    if let Some(fuente) = risk_engine::ultimo_rechazo()
                        .filter(|_| order.signal == SignalType::Flat)
                        .and_then(sombra_vetos::fuente_juzgable)
                    {
                        self.sombra_vetos.registrar(sombra_vetos::Veto {
                            fuente,
                            moneda: coin_id,
                            es_largo: calibrated_intent.signal == SignalType::Long,
                            entrada: coin.current_price.load(Ordering::Relaxed),
                            geometria: self.risk_engine.geometria_evaluada(coin_id),
                            promesa_bruta: self.risk_engine.promesa_evaluada(coin_id),
                            t0_ms: event_time_ms,
                        });
                        // WB-4a (EN SOMBRA): la misma intención, con su score crudo y la p
                        // calibrada de hoy, al libro de decisiones. Sólo se escribe.
                        let _ = self.libro_decisiones.registrar_vetada(
                            libro_decisiones::Decision::desde_geometria(
                                coin_id,
                                calibrated_intent.signal == SignalType::Long,
                                coin.current_price.load(Ordering::Relaxed),
                                self.risk_engine.geometria_evaluada(coin_id),
                                raw_confidence_score,
                                cal_prob,
                                fuente,
                                event_time_ms,
                            ),
                        );
                    }
                    if order.signal != SignalType::Flat {
                        // F1-049: Unificar definición de drawdown con risk_engine::drawdown::capital_del_freno
                        // y arena.pico_capital. Erradica la discordancia donde SeniorRiesgo medía DD con
                        // unified_capital contra peak_capital mientras el freno duro medía con capital_del_freno.
                        let capital_freno = risk_engine::drawdown::capital_del_freno(&self.arena);
                        let peak_cap = self
                            .risk_engine
                            .peak_capital
                            .max(self.arena.pico_capital.load(Ordering::Relaxed));
                        let drawdown = if peak_cap > 0.0 {
                            ((peak_cap - capital_freno) / peak_cap).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let vpin_risk = self.feature_engines[coin_id]
                            .cvpin
                            .current_vpin()
                            .clamp(0.0, 1.0);

                        // F1-049: Fail-closed estricto ante libro cruzado o corrupto (ask < bid o mid <= 0)
                        // fijando 500.0 bps para vetar ejecución inmediatamente en SeniorEjecucion.
                        // Honra el gen base_slippage_floor como suelo mínimo del coste modelado.
                        let base_slip_floor = self
                            .arena
                            .config
                            .base_slippage_floor
                            .load(Ordering::Relaxed)
                            * 10_000.0;
                        let slip_bps = if mid_price <= 1e-8 || ask < bid {
                            500.0
                        } else {
                            let current_spread_bps = ((ask - bid) / mid_price) * 10_000.0;
                            ((current_spread_bps * 0.5) + 0.5)
                                .max(base_slip_floor)
                                .clamp(0.5, 500.0)
                        };

                        // MOD2/7-006 (INFORME DECIMOCUARTO): el consejo delibera
                        // ahora sobre perspectivas GENUINAMENTE diversas, cada una
                        // con su propio dato crudo. El asiento "grafos" leía
                        // impulse_mom del lead_lag_engine — computado A PARTIR del
                        // OBI, colineal por construcción — y fue retirado del
                        // payload. Fuentes nuevas, todas ya en scope del tick:
                        //   - fused_score/persistence: espectro temporal (X-016);
                        //   - atr_pct: v_t relativo al precio;
                        //   - loss_streak: racha de pérdidas de la dirección;
                        //   - ml_prob: ensamble PURO (sin spot_bias, MOD2/7-029) —
                        //     un despegue del spot no puede mover al asiento ML;
                        //   - intended_direction: la entrada bajo deliberación
                        //     (contexto de los moduladores Riesgo/Volatilidad).
                        let (council_fused, council_persistence) = self
                            .temporal_spectrum
                            .get(coin_id)
                            .map(|spec| {
                                (
                                    spec.fused_score.clamp(-1.0, 1.0),
                                    spec.persistence_at(spec.dominant_tau_ms).clamp(-1.0, 1.0),
                                )
                            })
                            .unwrap_or((0.0, 0.0));
                        // F1-008 (Fable / Ola Ω151): Desacoplamiento de identidad council_atr_pct.
                        // El Consejo y sus asientos (SeniorVolatilidad y SeniorEjecucion) reciben
                        // el ATR propio de la moneda (raw_atr_pct) sin destruirlo mediante la identidad
                        // cancelante raw/(raw/btc) == btc_atr_pct, erradicando barridos de cadena O(N).
                        let raw_atr_pct =
                            self.feature_engines[coin_id].get_atr_pct().clamp(0.0, 1.0);
                        let council_loss_streak = self.feature_engines[coin_id]
                            .get_active_directional_streak_ms(
                                order.signal == SignalType::Long,
                                enfriamiento_base_ms,
                            );
                        let council_intended_dir = match order.signal {
                            SignalType::Long => 1.0,
                            SignalType::Short => -1.0,
                            SignalType::Flat => 0.0,
                        };

                        Self::sync_council_params(
                            &mut self.consejo_deliberacion.params,
                            &self.arena.config,
                        );
                        Self::sync_online_learning_params(
                            &mut self.online_learner,
                            &self.arena.config,
                        );
                        Self::sync_auditor_interno_params(
                            &mut self.auditor_interno,
                            &self.arena.config,
                        );

                        let council_snapshot =
                            metacortex_engine::consejo_seniors::MarketSnapshotPayload {
                                book_imbalance: obi,
                                hurst_exponent: hurst_val.clamp(0.0, 1.0),
                                ml_prob: ml_prob_pure.clamp(0.0, 1.0),
                                fused_score: council_fused,
                                persistence: council_persistence,
                                atr_pct: raw_atr_pct,
                                loss_streak: council_loss_streak,
                                intended_direction: council_intended_dir,
                                do_calculus_risk: vpin_risk,
                                // F1-053 (Ola Ω168): Lectura directa sin ~60 lookups hash de cadena que no tienen escritor por moneda.
                                causal_veto_threshold: self
                                    .consejo_deliberacion
                                    .params
                                    .causal_veto_threshold,
                                current_drawdown_pct: drawdown,
                                estimated_slippage_bps: slip_bps,
                                // U-4: τ dominante — los asientos interpolan sus
                                // umbrales en el continuo, sin etiquetas de horizonte.
                                dominant_tau_ms: self
                                    .temporal_spectrum
                                    .get(coin_id)
                                    .map(|s| s.dominant_tau_ms)
                                    // F1-110: Respaldo unificado canónico (60s), erradicando el literal divergente 1_138_000.0.
                                    .unwrap_or(
                                        quantum_arena::temporal_spectrum::TAU_DEFAULT_DOMINANT_MS,
                                    ),
                                // P-5b / R7-R4-A-2: datos EXCLUSIVOS del asiento Ente del
                                // Mercado — lectura robusta bidireccional (coin_id y símbolo scoped).
                                // CL-49: escritura y lectura viven en `entes_consejo`.
                                whale_burst_z: entes_consejo::leer(
                                    &self.arena.registry,
                                    coin_id,
                                    sym,
                                    entes_consejo::BALLENA,
                                ),
                                liquidation_severity,
                                open_interest_norm: coin.open_interest_norm.load(Ordering::Relaxed),
                                spoof_score: entes_consejo::leer(
                                    &self.arena.registry,
                                    coin_id,
                                    sym,
                                    entes_consejo::SPOOF,
                                ),
                                // QO-U2: sentimiento de masas contrarian
                                crowd_ls_ratio: regr_so!(
                                    self,
                                    coin_id,
                                    sym,
                                    sym_gen,
                                    "ls_account_ratio",
                                    1.0
                                ),
                                crowd_taker_ratio: regr_so!(
                                    self,
                                    coin_id,
                                    sym,
                                    sym_gen,
                                    "taker_ratio",
                                    1.0
                                ),
                                ml_model_base,
                                hodge_curl_share: regr_co!(self, coin_id, "hodge_curl_share", 0.0),
                                yang_mills_current: regr_co!(
                                    self,
                                    coin_id,
                                    "yang_mills_current",
                                    0.0
                                ),
                                macro_staleness_ms: regr_go!(self, "macro_staleness_ms", 0.0)
                                    as u64,
                                navier_reynolds_number: regr_co!(
                                    self,
                                    coin_id,
                                    "navier_reynolds_number",
                                    0.0
                                ),
                                navier_laminar_share: regr_co!(
                                    self,
                                    coin_id,
                                    "navier_laminar_share",
                                    1.0
                                ),
                                // OLA Ω69/Ω70/Ω73: Presión psicológica continua anti-simétrica de Kahneman-Tversky (Prospect Theory)
                                // FIX C-10b: Lectura firmada robusta sin .max(0.0) que destruía las lecturas negativas de pánico.
                                // FIX C-10: Fallback anti-simétrico basado en sentimiento de masas (LS ratio real), eliminando el sesgo contra cortos.
                                prospect_pressure: {
                                    let reg_coin =
                                        regr_co!(self, coin_id, "prospect_pressure", f64::NAN);
                                    let reg_sym = regr_so!(
                                        self,
                                        coin_id,
                                        sym,
                                        sym_gen,
                                        "prospect_pressure",
                                        f64::NAN
                                    );
                                    let reg_p = if reg_coin.is_finite() && reg_coin.abs() > 1e-6 {
                                        reg_coin
                                    } else if reg_sym.is_finite() && reg_sym.abs() > 1e-6 {
                                        reg_sym
                                    } else {
                                        f64::NAN
                                    };
                                    if reg_p.is_finite() {
                                        reg_p.clamp(-50.0, 50.0)
                                    } else {
                                        // OLA Ω89 (Ficha #727 / F2.5-02): Sin escritor independiente en el registry,
                                        // prospect_pressure es 0.0 (neutral) para evitar duplicar el dato de ls_account_ratio
                                        // que ya viaja en crowd_ls_ratio hacia el asiento EnteMercado.
                                        0.0
                                    }
                                },
                                // F1-053 (Ola Ω168): Lectura directa O(1) de parámetros del Consejo sincronizados
                                // desde QuantumConfig (eliminando 27 lookups de registry por candidato sin escritor).
                                utility_veto_floor: self
                                    .consejo_deliberacion
                                    .params
                                    .utility_veto_floor,
                                utility_veto_wr: self.consejo_deliberacion.params.utility_veto_wr,
                                fast_slippage_floor: self
                                    .consejo_deliberacion
                                    .params
                                    .fast_slippage_floor,
                                slow_slippage_span: self
                                    .consejo_deliberacion
                                    .params
                                    .slow_slippage_span,
                                max_drawdown_limit: self
                                    .consejo_deliberacion
                                    .params
                                    .max_drawdown_limit,
                                streak_decay_rate: self
                                    .consejo_deliberacion
                                    .params
                                    .streak_decay_rate,
                                causal_min_book_imbalance: self
                                    .consejo_deliberacion
                                    .params
                                    .causal_min_book_imbalance,
                                causal_aligned_max_risk: self
                                    .consejo_deliberacion
                                    .params
                                    .causal_aligned_max_risk,
                                hodge_curl_attenuation: self
                                    .consejo_deliberacion
                                    .params
                                    .hodge_curl_attenuation,
                                hodge_laminar_floor: self
                                    .consejo_deliberacion
                                    .params
                                    .hodge_laminar_floor,
                                ym_ref_current: self.consejo_deliberacion.params.ym_ref_current,
                                ym_max_weight: self.consejo_deliberacion.params.ym_max_weight,
                                ml_dead_zone: self.consejo_deliberacion.params.ml_dead_zone,
                                ml_full_edge: self.consejo_deliberacion.params.ml_full_edge,
                                meta_dd_penalty_mult: self
                                    .consejo_deliberacion
                                    .params
                                    .meta_dd_penalty_mult,
                                meta_max_dd_penalty: self
                                    .consejo_deliberacion
                                    .params
                                    .meta_max_dd_penalty,
                                meta_majority_factor: self
                                    .consejo_deliberacion
                                    .params
                                    .meta_majority_factor,
                                meta_solitary_factor: self
                                    .consejo_deliberacion
                                    .params
                                    .meta_solitary_factor,
                                cascade_severity_breaker: self
                                    .consejo_deliberacion
                                    .params
                                    .cascade_severity_breaker,
                                whale_z_threshold: self
                                    .consejo_deliberacion
                                    .params
                                    .whale_z_threshold,
                                whale_min_floor: self.consejo_deliberacion.params.whale_min_floor,
                                liq_decay_mult: self.consejo_deliberacion.params.liq_decay_mult,
                                liq_min_floor: self.consejo_deliberacion.params.liq_min_floor,
                                crowd_imbalance_decay: self
                                    .consejo_deliberacion
                                    .params
                                    .crowd_imbalance_decay,
                                crowd_min_floor: self.consejo_deliberacion.params.crowd_min_floor,
                                devil_advocate_weight: self
                                    .consejo_deliberacion
                                    .params
                                    .devil_advocate_weight,
                                discrepancy_veto_threshold: self
                                    .consejo_deliberacion
                                    .params
                                    .discrepancy_veto_threshold,
                                internal_discrepancy: {
                                    let coin_disc =
                                        regr_co!(self, coin_id, "internal_discrepancy", f64::NAN);
                                    let sym_disc = regr_so!(
                                        self,
                                        coin_id,
                                        sym,
                                        sym_gen,
                                        "internal_discrepancy",
                                        f64::NAN
                                    );
                                    if coin_disc.is_finite() && coin_disc >= 0.0 {
                                        coin_disc.clamp(0.0, 1.0)
                                    } else if sym_disc.is_finite() && sym_disc >= 0.0 {
                                        sym_disc.clamp(0.0, 1.0)
                                    } else {
                                        0.0
                                    }
                                },
                            };
                        let wr = coin.metrics.win_rate.load(Ordering::Relaxed);
                        let council_decision =
                            self.consejo_deliberacion
                                .deliberar_traced(&council_snapshot, wr, None);
                        let deliberation = &council_decision.consensus;
                        // D-738 (DÉCIMA OLA · auditoría integral): EL CONSEJO APRUEBA
                        // UNA OPERACIÓN, NO «TENGO UNA OPINIÓN».
                        //
                        // `approved` sólo decía que existía supermayoría de ALGO: su
                        // dirección viaja en `final_signal`, que no leía nadie en todo
                        // el repositorio. Con el libro dado la vuelta (OBI −0,40,
                        // momento −0,35) el Consejo alcanzaba un 92 % de consenso
                        // BAJISTA, marcaba `approved = true`, y el llamador abría el
                        // LARGO que traía el risk-engine: el órgano que existe para
                        // vetar entradas contra la microestructura las bendecía.
                        // Ahora se exige que el consenso sea del lado que se va a
                        // operar.
                        let quiere_largo = order.signal == SignalType::Long;
                        let consejo_en_la_misma_direccion = if quiere_largo {
                            deliberation.final_signal > 0.0
                        } else {
                            deliberation.final_signal < 0.0
                        };
                        let aprobado_por_consejo =
                            deliberation.approved && consejo_en_la_misma_direccion;
                        if !aprobado_por_consejo {
                            self.diag_council_vetoes += 1;
                            self.diag_dir.record_council(quiere_largo, false);
                        }

                        // B3.18 — LA PREDICCIÓN DECIDE. Descubrimiento 2026-09-15:
                        // el PnL era INSENSIBLE al forest (BNB sept idéntico al
                        // centavo con modelos distintos) porque las ramas de
                        // entrada gatean con NN/flujo/tendencia y el ensamble
                        // (forest validado ⊕ NN ⊕ espectro) no consumía nadie.
                        // Ahora TODA entrada exige el acuerdo del ensamble:
                        // long ⇒ ml ≥ umbral genómico, short ⇒ ml ≤ umbral.
                        //
                        // B3.18-aud (FRESCURA): se lee la variable LOCAL ml_prob_pure
                        // — computada en el bloque de ANALÍTICA COMPLETA ~1.5k
                        // líneas arriba, DENTRO de esta misma invocación, ANTES de
                        // las ramas de señal/deliberación (orden verificado).
                        // MOD2/7-029: el gate lee el ensamble PURO (sin
                        // spot_bias); la versión con sesgo alimenta las ramas de
                        // señal. B3.25: sin modelo validado del roster, no se opera.
                        // B3.36 — GATE POR LIFT sobre la base del SÍMBOLO: con el
                        // etiquetado honesto (base ~30%) el gate absoluto volvía
                        // el sistema short-only por artefacto de escala.
                        // D-715 (unión): los genes se reparan ANTES por
                        // ml_gate_thresholds (largo ≥ ½ ≥ corto, finitud) — la
                        // ÚNICA reparación de esos dos genes en el motor — y el
                        // umbral YA reparado es el que se reinterpreta como lift.
                        // F8-P11: En cold start o sin habilidad estadística probada en la red secundaria,
                        // la convicción la dicta el bosque del roster validado para que una red descalibrada
                        // no inhiba destructivamente las aperturas en largo del GBDT.
                        let ml_now = if neural_skill {
                            ml_prob_pure
                        } else if let Some(fp) = diag_forest_p {
                            fp
                        } else {
                            ml_prob_pure
                        };
                        let (ml_thr_long_gate, ml_thr_short_gate) =
                            crate::calibration::ml_gate_thresholds(
                                self.arena.config.ml_threshold_long.load(Ordering::Relaxed),
                                self.arena.config.ml_threshold_short.load(Ordering::Relaxed),
                            );
                        let ml_lift_long = (ml_thr_long_gate - 0.50).clamp(0.02, 0.25);
                        let ml_lift_short = (0.50 - ml_thr_short_gate).clamp(0.02, 0.25);
                        // S-6 (ESPECTRALIZACIÓN): el lift exigido respira con el
                        // ACUERDO espectral — cuando la fusión del espectro apunta
                        // en la MISMA dirección que la orden, la exigencia baja
                        // (×0.7); cuando divergen, sube (×1.3). agree ∈ [-1,1].
                        let dir_sign = if order.signal == SignalType::Long {
                            1.0
                        } else {
                            -1.0
                        };
                        let agree = (council_fused * dir_sign).clamp(-1.0, 1.0);
                        // F1-051: Autoadaptabilidad Epigenética Continua: modulación simétrica por predictibilidad fractal |H - 0.50|.
                        // En Mandelbrot/DFA, la predictibilidad depende de la distancia al ruido browniano puro (|H - 0.50|).
                        // Si el proceso es ruido browniano puro (H ≈ 0.50), la predictibilidad es nula y el lift requerido se eleva
                        // (hasta +15% a H=0.50) para proteger el capital contra martingala aleatoria.
                        // Si el proceso exhibe memoria no browniana (persistencia H > 0.50 o anti-persistencia H < 0.50),
                        // existe estructura estadística predecible y el lift requerido se relaja suavemente (hasta -15% a |H-0.5| >= 0.20).
                        // Simetría exacta garantizada: hurst_mod(0.50 + d) == hurst_mod(0.50 - d).
                        let predictibilidad_h = (hurst_val - 0.50).abs().clamp(0.0, 0.40);
                        let hurst_mod = (1.0 + 1.50 * (0.10 - predictibilidad_h)).clamp(0.70, 1.30);
                        let lift_eff_long =
                            (ml_lift_long * (1.0 - 0.3 * agree) * hurst_mod).clamp(0.01, 0.30);
                        let lift_eff_short =
                            (ml_lift_short * (1.0 - 0.3 * agree) * hurst_mod).clamp(0.01, 0.30);
                        // (Ola XLI·D1) ARRANQUE FRÍO SIN ROSTER = SONDA, no parálisis:
                        // misma doctrina que D-751b en el risk-engine. Con historial y sin
                        // modelo el veto permanece (B3.25); con CERO historial del símbolo,
                        // la primera orden ES la sonda que genera la evidencia que el gate
                        // exige — sin ella el motor jamás arrancaría (oráculo 0/144).
                        //
                        // Ola XLIV: UNA sonda a la vez. `trade_count` sólo sube al
                        // CERRAR (y entonces no se persistía), así que sin este límite la
                        // «sonda» podía llenar los 3 slots espectrales de la moneda
                        // antes del primer cierre, y tras cada reinicio las monedas
                        // sin modelo (27 de 30 hoy) abrían de nuevo saltándose el
                        // gate ML de B3.25.
                        // D4 (ADR-0016, CL-98): la puerta es la de la CARTERA,
                        // `risk_engine::sonda::admite_sonda`, la misma función del
                        // veto del riesgo. Con una sonda abierta en cualquier
                        // moneda, también una posición adoptada tras un reinicio,
                        // la evidencia se espera, no se multiplica. Aquí es
                        // redundante: el riesgo ya rechazó (`sonda_ocupada`).
                        let arranque_frio_sin_roster = risk_engine::sonda::sonda_sin_modelo(
                            &self.arena,
                            coin_id,
                            has_roster_model,
                        );
                        // F1-052: Unificación dimensional del ML gate (B3.18 / K-23 corregido).
                        // Se evalúa la ventaja predictiva en unidades honestas de probabilidad |p - b| >= lift_eff.
                        // Con la base del etiquetado (e.g. b = 1/3 para TP = 2·SL), exigir normalized_directional_divergence >= 2·lift
                        // exigía (1/3 - p)/(1/3) >= 2·lift para cortos pero (p - 1/3)/(2/3) >= 2·lift para largos,
                        // permitiendo a los cortos entrar con exactamente la mitad de deriva estadística que a los largos.
                        // Al comparar la ventaja (|p - b|) directamente en la misma escala dimensional [0.01, 0.30] que lift_eff,
                        // tanto largos como cortos compiten con idéntico rigor estadístico simétrico.
                        // En base b = 0.50 coincide con exactitud matemática con la semántica canónica (|p - 0.50| >= lift).
                        let ml_edge_now = if order.signal == SignalType::Long {
                            ml_now - ml_model_base
                        } else {
                            ml_model_base - ml_now
                        };
                        let required_edge = (if order.signal == SignalType::Long {
                            lift_eff_long
                        } else {
                            lift_eff_short
                        }) - 1e-9;
                        let ml_gate_ok = arranque_frio_sin_roster
                            || (has_roster_model && ml_edge_now >= required_edge);
                        if aprobado_por_consejo && !ml_gate_ok {
                            self.diag_ml_vetoes += 1;
                            if self.trazas_diagnosticas && self.avisos.veto_ml().is_some() {
                                telemetry_server::telemetry_log!(
                                    "🧠 [ML-GATE] {} entradas vetadas por el ensamble (última: {} ml={:.3}) — la predicción decide",
                                    self.diag_ml_vetoes,
                                    sym,
                                    ml_now
                                );
                            }
                        }

                        // RB-V1a: lo que el riesgo validó y vetan el consejo o el
                        // ML-GATE se juzga en sombra, con la geometría y la
                        // fricción con que el riesgo lo evaluó. Sólo se escribe.
                        if !(aprobado_por_consejo && ml_gate_ok) {
                            self.sombra_vetos.registrar(sombra_vetos::Veto {
                                fuente: sombra_vetos::fuente_del_veto(
                                    aprobado_por_consejo,
                                    has_roster_model,
                                ),
                                moneda: coin_id,
                                es_largo: order.signal == SignalType::Long,
                                entrada: coin.current_price.load(Ordering::Relaxed),
                                geometria: self.risk_engine.geometria_evaluada(coin_id),
                                promesa_bruta: self.risk_engine.promesa_evaluada(coin_id),
                                t0_ms: event_time_ms,
                            });
                            // WB-4a (EN SOMBRA): la misma intención al libro de decisiones,
                            // con la MISMA atribución de la fuente. Sólo se escribe.
                            let _ = self.libro_decisiones.registrar_vetada(
                                libro_decisiones::Decision::desde_geometria(
                                    coin_id,
                                    order.signal == SignalType::Long,
                                    coin.current_price.load(Ordering::Relaxed),
                                    self.risk_engine.geometria_evaluada(coin_id),
                                    raw_confidence_score,
                                    cal_prob,
                                    libro_decisiones::fuente_vetada(
                                        aprobado_por_consejo,
                                        has_roster_model,
                                    ),
                                    event_time_ms,
                                ),
                            );
                        }

                        if aprobado_por_consejo && ml_gate_ok {
                            let is_long = order.signal == SignalType::Long;
                            // MOD6/8-010: lector saturado — un used_margin
                            // levemente negativo (drift de doble liberación)
                            // NO puede inflamar free_cap ni el chequeo de
                            // colchón.
                            let total_used = self.arena.used_margin_saturated();
                            let free_cap = (current_cap - total_used).max(0.0);
                            // F1-054 (Ola Ω168): Unificación del cálculo de margen en risk-engine (available_margin_headroom),
                            // erradicando el segundo corte redundante del 95% con spectral_crash_flux que contradecía
                            // el dimensionamiento del motor de riesgo y provocaba descartes silenciosos de órdenes.

                            let eff_leverage = order.leverage.clamp(1.0, 50.0);
                            // D-634/D-635 (DÉCIMA OLA): aquí se revalidaba la orden con
                            // literales propios —notional 5,05, techo de 50 000 y colchón
                            // 0,98— que ignoraban el gen `margin_cushion_pct` que el
                            // risk-engine acababa de respetar, y ganaba el más permisivo.
                            // El risk-engine valida notional mínimo, colchón y límite por
                            // operación con UNA función compartida; aquí sólo queda lo que
                            // él no puede ver: el margen que otras monedas hayan comprometido
                            // desde que validó la orden.
                            let min_notional = risk_engine::capital_regime::effective_min_notional(
                                quantum_arena::symbol_registry::try_spec(coin_id)
                                    .map(|s| s.min_notional)
                                    .unwrap_or(0.0),
                            );
                            let cushion = risk_engine::capital_regime::margin_cushion(
                                self.arena.config.margin_cushion_pct.load(Ordering::Relaxed),
                                risk_engine::capital_regime::micro_weight(
                                    current_cap,
                                    min_notional,
                                ),
                            );
                            let margin_req = order.volume_usd;
                            if margin_req > 0.0 && margin_req <= free_cap {
                                if margin_req * eff_leverage >= min_notional
                                    && total_used + margin_req <= current_cap * cushion
                                {
                                    // CL-14 — LA ENTRADA SIMULADA ES LA QUE EL VIVO
                                    // ENVÍA: MARKET. Con τ ≥ 60 s se simulaba un maker
                                    // (precio del lado pasivo, 2 pb, sin deslizamiento
                                    // ni condición de llenado) mientras el host envía
                                    // MARKET siempre (B3.29: 0 % de llenados pasivos
                                    // medidos) y el gate de riesgo ya cobra taker en
                                    // las dos piernas (D-645). El backtest —y con él la
                                    // aptitud que selecciona genomas— se ahorraba la
                                    // comisión taker y todo el deslizamiento en cada
                                    // entrada de banda lenta que el vivo sí paga.
                                    let base_price = if is_long { ask } else { bid };
                                    let nominal_size = margin_req * eff_leverage;
                                    // O-01/O-02 — REALITY PHYSICS CONECTADO: entrada
                                    // taker con impacto de libro y latencia.
                                    let tick_vol = atr_pct;
                                    let slip_floor = self
                                        .arena
                                        .config
                                        .base_slippage_floor
                                        .load(Ordering::Relaxed)
                                        .max(0.00001);
                                    // XLVI·B (cierre DIV-2, auditoría bt↔vivo): el
                                    // gen calibra la MEDIANA del RTT y la física
                                    // añade la cola lognormal (σ=0.35). Muestreo
                                    // determinista por (evento, activo): el replay
                                    // conserva mismo-input ⇒ mismo-output.
                                    let lat_ms = risk_engine::tp_sl::sample_latency_lognormal_ms(
                                        self.arena
                                            .config
                                            .latency_penalty_ms
                                            .load(Ordering::Relaxed)
                                            .max(0.0),
                                        risk_engine::tp_sl::latency_seed(event_time_ms, coin_id),
                                    );
                                    let (real_entry_price, _) =
                                        self.reality.calculate_market_entry(
                                            base_price,
                                            is_long,
                                            nominal_size,
                                            tick_vol,
                                            slip_floor,
                                            lat_ms,
                                        );
                                    let real_entry_price = if real_entry_price <= 0.0 {
                                        base_price
                                    } else {
                                        real_entry_price
                                    };

                                    // Revisión del PR #61 (F1): la cantidad nunca baja
                                    // de la orden mínima ejecutable al precio de entrada
                                    // (el ejecutor redondea hacia abajo al paso; ver
                                    // `capital_regime::cantidad_de_la_orden`).
                                    let qty = match quantum_arena::symbol_registry::try_spec(
                                        coin_id,
                                    ) {
                                        Some(s) => {
                                            risk_engine::capital_regime::cantidad_de_la_orden(
                                                nominal_size,
                                                real_entry_price,
                                                risk_engine::capital_regime::effective_min_notional(
                                                    s.min_notional,
                                                ),
                                                s.step_size,
                                                s.min_qty,
                                            )
                                        }
                                        None => nominal_size / real_entry_price,
                                    };

                                    // U-ERR-5 (merge con F-009 de main): F-009 volvia a
                                    // partir la apertura en Swing/Scalping segun la
                                    // rama (vfr >= 13) o la duracion declarada. El
                                    // binario de horizonte esta erradicado: el
                                    // horizonte REAL de la posicion es `entry_tau_ms`
                                    // (tau dimensionada, D-745), no esta etiqueta.
                                    let pos_h =
                                        quantum_arena::position::PositionHorizon::Continuous;
                                    let tau_coin = self
                                    .temporal_spectrum
                                    .get(coin_id)
                                    .map(|s| s.dominant_tau_ms)
                                    .unwrap_or(quantum_arena::temporal_spectrum::TAU_DEFAULT_DOMINANT_MS);
                                    let tau_respaldo = if calibrated_intent.expected_duration_ms > 0
                                    {
                                        calibrated_intent.expected_duration_ms
                                    } else {
                                        tau_coin
                                        .clamp(
                                            quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS,
                                            quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS,
                                        )
                                        .round() as u64
                                    };
                                    // D-745 + CL-4: la posición NACE con el horizonte
                                    // CON EL QUE SE DIMENSIONÓ (`order.tau_ms`), y lo
                                    // recibe en la MISMA publicación atómica que abre
                                    // su ranura. Antes la τ dimensionada se escribía
                                    // tras la apertura en `positions.slot_2` (la
                                    // ranura 2) cualquiera que fuera la ranura abierta:
                                    // como `find_resonant_slot` devuelve la primera
                                    // libre, casi todas las posiciones (ranura 0)
                                    // vivían con la τ de la intención y no con la del
                                    // tamaño, y una posición abierta en la ranura 2
                                    // perdía su propio horizonte al abrirse otra.
                                    let tau_entry = tau_de_apertura(order.tau_ms, tau_respaldo);
                                    let target_pos = coin.positions.get_slot(target_pos_slot);
                                    // Preserve reservation-before-publication ordering.
                                    // Invalid local prices/quantities cannot charge capital.
                                    if !real_entry_price.is_finite()
                                        || real_entry_price <= 0.0
                                        || !qty.is_finite()
                                        || qty <= 0.0
                                    {
                                        continue;
                                    }
                                    // The grid may reduce quantity. Charge the same
                                    // notional stored in this position, not its budget.
                                    let Some(fee_paid) = self
                                        .reality
                                        .commission_for_notional(qty * real_entry_price, false)
                                    else {
                                        continue;
                                    };
                                    // Sin reservar margen ni publicar posición. Una abstención
                                    // deja intacto el camino anterior, incluidos todos sus filtros.
                                    if let Some(libro) = &mut self.puerta_libro {
                                        let (hoy, veto) = if is_long {
                                            (puntos_compra, red_team_long.is_err())
                                        } else {
                                            (puntos_venta, red_team_short.is_err())
                                        };
                                        if libro.decidir(
                                            &self.red_team_gate,
                                            c_idx,
                                            is_long,
                                            qty,
                                            target_pos_slot,
                                            hoy,
                                            veto,
                                            atr_pct,
                                            tda_void_risk,
                                            shape_def,
                                        ) {
                                            continue;
                                        }
                                    }
                                    // OMS must not scan an empty slot and then erase
                                    // a newly published reservation as a phantom.
                                    let publication_arena = Arc::clone(&self.arena);
                                    let mut _publication = publication_arena
                                        .config
                                        .entry_publication_gate
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    let current_book =
                                        publication_arena.config.live_fee_schedule.load_full();
                                    let same_book = match (&entry_fee_book, &current_book) {
                                        (Some(before), Some(now)) => Arc::ptr_eq(before, now),
                                        (None, None) => true,
                                        _ => false,
                                    };
                                    if publication_arena.config.entry_publication_paused.load(Ordering::Acquire)
                                    || !same_book
                                    || publication_arena.config.fee_rates_for(coin_id) != Some(self.reality_fees())
                                    // CAPITAL-UNICO V4H (INV-F): misma revision del capital que vio
                                    // Risk, o se descarta (veto del puente o del libro, o el
                                    // dimensionable bajo desde la decision).
                                    || !_publication.admite(&publication_arena, capital_de_la_decision)
                                    {
                                        continue;
                                    }
                                    if publication_arena.cartera_uso.load(Ordering::Acquire) {
                                        let minimo =
                                            quantum_arena::symbol_registry::try_spec(coin_id)
                                                .map(|s| s.min_notional);
                                        let cartera_admite = minimo.is_some_and(|minimo| {
                                            let margen = risk_engine::orchestrator::PortfolioOrchestrator::new(&publication_arena)
                                                .available_margin_headroom(is_long, minimo);
                                            margin_req > 0.0 && margin_req <= margen
                                        });
                                        if !cartera_admite {
                                            self.diag_margin_drops += 1;
                                            if minimo.is_none()
                                                || publication_arena
                                                    .margen_cartera_publicado()
                                                    .is_none()
                                            {
                                                self.diag_cartera_margen_sin_evidencia += 1;
                                            }
                                            continue;
                                        }
                                    }
                                    let expected_generation = target_pos
                                        .generation
                                        .load(Ordering::Acquire)
                                        .wrapping_add(1);
                                    // CAPITAL-UNICO V4G: la comision va al libro del
                                    // dimensionable, bajo esta misma puerta (en el arena
                                    // vivo se deriva: saldo aceptado - reservas; sin
                                    // activar, la misma resta de siempre).
                                    let clave_reserva =
                                        quantum_arena::dimensionable::ClaveReserva {
                                            coin_id,
                                            slot: target_pos_slot,
                                            generation: expected_generation,
                                        };
                                    self.arena
                                        .used_margin
                                        .fetch_add(margin_req, Ordering::Relaxed);
                                    _publication.reservar_con_base(
                                        &self.arena,
                                        clave_reserva,
                                        fee_paid,
                                        capital_de_la_decision,
                                    );

                                    // Publicación ATÓMICA e inmutable de la posición junto con su tau espectral:
                                    if !target_pos.open_with_tau_and_fee(
                                        is_long,
                                        real_entry_price,
                                        qty,
                                        margin_req,
                                        event_time_ms,
                                        order.tp_target,
                                        order.sl_target,
                                        pos_h,
                                        ml_prob,
                                        raw_confidence_score,
                                        fee_paid,
                                        tau_entry,
                                    ) {
                                        // Compensate only this attempted local reservation.
                                        self.arena
                                            .used_margin
                                            .fetch_add(-margin_req, Ordering::Relaxed);
                                        _publication.cancelar(&self.arena, clave_reserva, fee_paid);
                                        continue; // No order, success counter or learning trace.
                                    }
                                    self.diag_opened += 1;
                                    self.diag_dir.record_open(is_long);
                                    // D147+D149 (EN SOMBRA): la medición ex ante
                                    // completa viaja con la posición (EV para
                                    // las cohortes; rama, p, TP, SL y coste para
                                    // el diario por operación) y cuenta la
                                    // entrada por motivo. Sólo se escribe: no
                                    // veta ni dimensiona. NaN o ausencia ⇒
                                    // `sin_ev`/`sin_p`, rama 255.
                                    let ex_ante = self.risk_engine.tomar_ex_ante(coin_id);
                                    let ev_ex_ante = ex_ante.map(|ex| ex.ev);
                                    match ev_ex_ante {
                                        Some(ev) if ev.is_finite() && ev > 0.0 => {
                                            self.d147_ev_positivo += 1;
                                        }
                                        Some(ev) if ev.is_finite() => self.d147_ev_no_positivo += 1,
                                        _ => self.d147_ev_sin_ev += 1,
                                    }
                                    target_pos
                                        .ev_ex_ante
                                        .store(ev_ex_ante.unwrap_or(f64::NAN), Ordering::Relaxed);
                                    if let Some(ex) = ex_ante {
                                        target_pos.diario_rama.store(ex.rama, Ordering::Relaxed);
                                        target_pos
                                            .diario_p_ganar
                                            .store(ex.p_ganar, Ordering::Relaxed);
                                        target_pos.diario_tp.store(ex.tp, Ordering::Relaxed);
                                        target_pos.diario_sl.store(ex.sl, Ordering::Relaxed);
                                        target_pos.diario_coste.store(ex.costo, Ordering::Relaxed);
                                        // D150 (EN SOMBRA): p_final por rama
                                        // y su EV, sólo para el diario; con el
                                        // flag apagado ninguna decisión los lee.
                                        target_pos.diario_p_cal.store(ex.p_cal, Ordering::Relaxed);
                                        target_pos
                                            .diario_ev_cal
                                            .store(ex.ev_cal, Ordering::Relaxed);
                                    } else {
                                        target_pos.diario_rama.store(u8::MAX, Ordering::Relaxed);
                                        target_pos
                                            .diario_p_ganar
                                            .store(f64::NAN, Ordering::Relaxed);
                                        target_pos.diario_tp.store(f64::NAN, Ordering::Relaxed);
                                        target_pos.diario_sl.store(f64::NAN, Ordering::Relaxed);
                                        target_pos.diario_coste.store(f64::NAN, Ordering::Relaxed);
                                        target_pos.diario_p_cal.store(f64::NAN, Ordering::Relaxed);
                                        target_pos.diario_ev_cal.store(f64::NAN, Ordering::Relaxed);
                                    }
                                    regg!(self, "d147_ev_positivo", self.d147_ev_positivo as f64);
                                    regg!(
                                        self,
                                        "d147_ev_no_positivo",
                                        self.d147_ev_no_positivo as f64
                                    );
                                    regg!(self, "d147_ev_sin_ev", self.d147_ev_sin_ev as f64);
                                    // CL-131/CL-135: lo medido de la orden
                                    // (riesgo al stop y geometría) viaja con la
                                    // posición y entra en las medias de la cuenta
                                    // al cerrarla. Aquí la apertura es LOCAL: el
                                    // host todavía puede vetarla y revertirla.
                                    let medida_validada =
                                        self.risk_engine.tomar_medida_validada(coin_id);
                                    self.medida_de_entrada[coin_id][target_pos_slot] =
                                        medida_validada
                                            .filter(|_| {
                                                target_pos.generation.load(Ordering::Acquire)
                                                    == expected_generation
                                                    && target_pos.is_open()
                                            })
                                            .map(|medida| MedidaDeEntrada {
                                                generation: expected_generation,
                                                is_long,
                                                medida: medida.con_kelly_encogido(
                                                    self.ultima_wb5[coin_id],
                                                    sym_gen,
                                                    coin.metrics
                                                        .trade_count
                                                        .load(Ordering::Relaxed),
                                                    nominal_size.min(qty * real_entry_price),
                                                    capital_de_la_decision.unwrap_or(f64::NAN),
                                                ),
                                            });
                                    // Fail closed for attribution if another transition
                                    // interleaved. This is not a transactional fill ledger.
                                    self.council_entry_evidence[coin_id][target_pos_slot] =
                                        if target_pos.generation.load(Ordering::Acquire)
                                            == expected_generation
                                            && target_pos.is_open()
                                        {
                                            self.last_senior_signals[coin_id][target_pos_slot] =
                                                council_decision.signals;
                                            Some(CouncilEntryEvidence {
                                                symbol: sym.to_string(),
                                                generation: expected_generation,
                                                is_long,
                                                signals: council_decision.signals,
                                            })
                                        } else {
                                            None
                                        };
                                    // D-752 - QUIEN ABRIO ESTA POSICION. La
                                    // etiqueta de rama viaja en `volume_flow_rate` y
                                    // sobrevive a la arbitracion. Se anota junto con
                                    // el voto del bosque hasta el cierre, que es quien
                                    // los juzga.
                                    let etiqueta_rama = unified_intent.volume_flow_rate;
                                    self.rama_abierta[coin_id] = if etiqueta_rama.is_finite()
                                        && etiqueta_rama >= 0.0
                                        && etiqueta_rama.fract() == 0.0
                                        && (etiqueta_rama as usize) < N_RAMAS
                                    {
                                        Some(etiqueta_rama as usize)
                                    } else {
                                        None
                                    };
                                    self.bosque_voto_abierto[coin_id] = voto_bosque;
                                    self.entry_learning_evidence[coin_id][target_pos_slot] =
                                        if target_pos.generation.load(Ordering::Acquire)
                                            == expected_generation
                                            && target_pos.is_open()
                                        {
                                            Some(EntryLearningEvidence {
                                                symbol: sym.to_string(),
                                                generation: expected_generation,
                                                is_long,
                                                decision_time_ms: event_time_ms,
                                                branch: self.rama_abierta[coin_id],
                                                forest_vote: voto_bosque,
                                                model_predictions: self
                                                    .ensembles
                                                    .get(coin_id)
                                                    .unwrap_or(&self.ensemble)
                                                    .prediction_snapshot(),
                                            })
                                        } else {
                                            None
                                        };

                                    // QO-E2b — PRODUCTOR DEL DATASET NN: congelar
                                    // el tensor 54D de la APERTURA. El cierre lo
                                    // empareja con el retorno neto realizado y
                                    // appenda la fila a data/dark_alpha_dataset_
                                    // {SYM}.csv — el auto-trainer NN esperaba ese
                                    // archivo desde su creación y NADIE lo
                                    // escribía (lazo doble-muerto).
                                    {
                                        let tensor_snapshot = self.build_54d_tensor(
                                            coin_id,
                                            bid_qty,
                                            ask_qty,
                                            mid_price,
                                            omni_features,
                                        );
                                        if let Ok(mut t) = target_pos.nn_entry_tensor.lock() {
                                            *t = tensor_snapshot.to_vec();
                                        }
                                    }

                                    // F1-004: Fotografiar rasgos 6D en la APERTURA de la posición para el Shadow Forest
                                    {
                                        let obi_val = regr_co!(
                                            self,
                                            coin_id,
                                            "orderbook_imbalance",
                                            self.feature_engines[coin_id].obi_accel.prev_obi,
                                        );
                                        let accel =
                                            regr_co!(self, coin_id, "price_acceleration", 0.0);
                                        let vel = regr_co!(self, coin_id, "price_velocity", 0.0);
                                        let spread_bps = if bid > 0.0 && ask > bid {
                                            ((ask - bid) / bid * 10_000.0).clamp(0.0, 500.0)
                                        } else {
                                            1.0
                                        };
                                        let hurst_val =
                                            self.feature_engines[coin_id].hurst_macro as f64;
                                        let shadow_feats = [
                                            obi_val.clamp(-1.0, 1.0),
                                            accel.clamp(-10.0, 10.0),
                                            spread_bps,
                                            atr_pct.clamp(0.0, 1.0),
                                            hurst_val.clamp(0.0, 1.0),
                                            vel.clamp(-10.0, 10.0),
                                        ];
                                        target_pos.set_entry_shadow_features(shadow_feats);
                                    }
                                    let order = (
                                        is_long,
                                        real_entry_price,
                                        qty,
                                        order.tp_target,
                                        order.sl_target,
                                    );
                                    let reservation = entry_reservation::EntryReservation {
                                        coin_id,
                                        slot: target_pos_slot,
                                        generation: expected_generation,
                                        symbol: sym.to_string(),
                                    };
                                    if let Some(libro) = &mut self.puerta_libro {
                                        libro.reservada(c_idx, expected_generation);
                                    }
                                    if entries.is_empty() {
                                        entries.reserve_exact(if multi { 2 } else { 1 });
                                    }
                                    entries.push(ReservedEntryOrder {
                                        order,
                                        paredes,
                                        reservation: reservation.clone(),
                                    });
                                    self.entry_reservations[coin_id] = Some(reservation);
                                    if multi {
                                        batch_slots_used[target_pos_slot] = true;
                                        batch_probe_admitted |= candidate_is_probe;
                                    }

                                    if self.trazas_diagnosticas && self.diag_opened <= 100 {
                                        telemetry_server::telemetry_log!(
                                            "🚀 [OPEN TRACE] #{} dir={} slot={} tau={}ms rama={:.0} conf={:.4} lev={:.1}x margin=${:.2} notional=${:.2} sc={:.3} obi={:.3} ofi={:.3} cvd={:.3} ht={:.5} st={:.5} mac={:.5} mic={:.5} ts={}",
                                            self.diag_opened,
                                            if is_long { "LONG" } else { "SHORT" },
                                            target_pos_slot,
                                            tau_entry,
                                            unified_intent.volume_flow_rate,
                                            unified_intent.confidence,
                                            eff_leverage,
                                            margin_req,
                                            nominal_size,
                                            composite_score,
                                            current_obi,
                                            ofi,
                                            rolling_cvd,
                                            higher_trend,
                                            secular_trend,
                                            macro_trend,
                                            micro_trend,
                                            event_time_ms
                                        );
                                    }
                                    // DEMO_TEL (T1): una vez por orden de apertura admitida, no por tick.
                                    if self.trazas_diagnosticas {
                                        telemetry_server::telemetry_log!(
                                            "DEMO_TEL event=DECISION_MID ts={} signal_id={} symbol={} slot={} dir={} mid={:.6} bid={:.6} ask={:.6}",
                                            event_time_ms,
                                            self.diag_opened,
                                            sym,
                                            target_pos_slot,
                                            if is_long { "LONG" } else { "SHORT" },
                                            mid_price,
                                            bid,
                                            ask
                                        );
                                    }
                                } else {
                                    self.diag_margin_drops += 1;
                                    if self.trazas_diagnosticas && self.diag_margin_drops <= 100 {
                                        telemetry_server::telemetry_log!(
                                            "⚠️ [MARGIN DROP] #{} coin={} notional={:.2} min={:.2} used={:.2} req={:.2} cap_cushion={:.2}",
                                            self.diag_margin_drops,
                                            sym,
                                            margin_req * eff_leverage,
                                            min_notional,
                                            total_used,
                                            margin_req,
                                            current_cap * cushion
                                        );
                                    }
                                }
                            } else {
                                self.diag_margin_drops += 1;
                                if self.trazas_diagnosticas && self.diag_margin_drops <= 100 {
                                    telemetry_server::telemetry_log!(
                                        "⚠️ [MARGIN DROP] #{} coin={} margin_req={:.2} > free_cap={:.2}",
                                        self.diag_margin_drops,
                                        sym,
                                        margin_req,
                                        free_cap
                                    );
                                }
                            }
                        }
                    }
                    // The legacy API returns ONE proposal. Multi owns each reservation.
                    if !multi && !entries.is_empty() {
                        break;
                    }
                }
            } // Fin de iteración concurrente de candidatos espectrales

            // --- 3. MARKET MAKING ---
            let mut final_maker_quote = None;
            let latency_ms = self.arena.last_ws_latency_ms.load(Ordering::Relaxed);

            if latency_ms <= 25 {
                // CL-68: el maker es un consumidor de decisión, no del modelo:
                // lee el ATR de las decisiones. Con el f32 de antes (el de
                // get_features()[3]) para que este commit sea identidad.
                let volatility =
                    (self.feature_engines[coin_id].get_atr_pct().clamp(0.0, 1.0) as f32) as f64;

                let mut inventory_delta_usd = 0.0;
                for p in coin.positions.slots() {
                    if p.is_open() {
                        let is_long = p.is_long.load(Ordering::Relaxed);
                        let notional = p.quantity.load(Ordering::Relaxed) * mid_price;
                        inventory_delta_usd += if is_long { notional } else { -notional };
                    }
                }

                let maker_spread_pct = self.arena.config.maker_spread_pct.load(Ordering::Relaxed);
                let maker_obi_threshold = self
                    .arena
                    .config
                    .maker_obi_threshold
                    .load(Ordering::Relaxed);

                let tensor_poly_a = self.arena.config.tensor_poly_a.load(Ordering::Relaxed);
                let tensor_poly_b = self.arena.config.tensor_poly_b.load(Ordering::Relaxed);

                final_maker_quote = Some(self.maker_engines[coin_id].generate_quote(
                    bid,
                    ask,
                    bid_qty,
                    ask_qty,
                    inventory_delta_usd,
                    volatility,
                    maker_spread_pct,
                    maker_obi_threshold,
                    tensor_poly_a,
                    tensor_poly_b,
                ));
            }

            (
                MultiEventEmissions {
                    entries,
                    closed_order,
                },
                final_maker_quote,
            )
        })
    }

    /// Procesa un tick y devuelve las órdenes generadas (si hay).
    /// Retorna: (new_order, closed_order, maker_quote)
    #[inline(always)]
    pub fn process_tick(
        &mut self,
        coin_id: usize,
        bid: f64,
        ask: f64,
        bid_qty: f64,
        ask_qty: f64,
        event_time_ms: u64,
        omni_features: &[f64; 54],
    ) -> (
        Option<(bool, f64, f64, f64, f64)>,
        Option<(bool, f64, f64)>,
        Option<MakerQuote>,
    ) {
        self.process_tick_dual(
            coin_id,
            bid,
            ask,
            bid_qty,
            ask_qty,
            event_time_ms,
            omni_features,
            false, // CERT-M2-H01: wrapper legacy — siempre actualiza macro
            true,  // allow_entries: por defecto permitido en wrapper legacy
        )
    }

    /// FASE 28 (§28): Evaluación continua multi-slot del estado de mercado sobre los tres slots espectrales
    /// (MicroScalp, MesoTactical, MacroSwing) sin anulación ni canibalización de órdenes.
    pub fn evaluate_quantum_multi_slot(
        &mut self,
        coin_id: usize,
        bid: f64,
        ask: f64,
        bid_qty: f64,
        ask_qty: f64,
        event_time_ms: u64,
    ) -> signal_engine::MultiSlotEvaluationReport {
        if coin_id >= self.arena.coins.len() {
            return signal_engine::MultiSlotEvaluationReport {
                decisions: [
                    signal_engine::QuantumSlotDecision::flat(
                        signal_engine::SpectralSlot::MicroScalp,
                        signal_engine::SpectralSlot::MicroScalp.typical_tau_ms(),
                        0.0,
                    ),
                    signal_engine::QuantumSlotDecision::flat(
                        signal_engine::SpectralSlot::MesoTactical,
                        signal_engine::SpectralSlot::MesoTactical.typical_tau_ms(),
                        0.0,
                    ),
                    signal_engine::QuantumSlotDecision::flat(
                        signal_engine::SpectralSlot::MacroSwing,
                        signal_engine::SpectralSlot::MacroSwing.typical_tau_ms(),
                        0.0,
                    ),
                ],
                active_slots_count: 0,
                coherent_superposition: false,
                ricci_curvature_scalar: 0.0,
                liquidity_pareto_mu: 1.0,
                stoikov_microprice: 0.0,
                dynamic_recv_window_ms: 1000,
                behavioral_resonance: 0.0,
            };
        }

        let mid_price = if bid > 0.0 && ask > 0.0 {
            (bid + ask) * 0.5
        } else {
            1.0
        };

        let ofi = if coin_id < self.feature_engines.len() {
            self.feature_engines[coin_id].ofi_model.ema_ofi
        } else {
            0.0
        };

        let obi = if (bid_qty + ask_qty) > 0.0 {
            (bid_qty - ask_qty) / (bid_qty + ask_qty)
        } else {
            0.0
        };

        let cvd = if coin_id < self.feature_engines.len() {
            self.feature_engines[coin_id].order_flow.cumulative_buy_vol
                - self.feature_engines[coin_id].order_flow.cumulative_sell_vol
        } else {
            0.0
        };

        let atr_pct = if coin_id < self.feature_engines.len() {
            self.feature_engines[coin_id].get_atr_pct()
        } else {
            0.01
        };

        let dominant_tau_ms = self
            .temporal_spectrum
            .get(coin_id)
            .map(|s| s.dominant_tau_ms)
            .unwrap_or(30_000.0);

        let coin = &self.arena.coins[coin_id];
        let slots = coin.positions.slots();
        let open_positions_slots = [slots[0].is_open(), slots[1].is_open(), slots[2].is_open()];
        let open_positions_taus = [
            slots[0]
                .entry_tau_ms
                .load(std::sync::atomic::Ordering::Relaxed) as f64,
            slots[1]
                .entry_tau_ms
                .load(std::sync::atomic::Ordering::Relaxed) as f64,
            slots[2]
                .entry_tau_ms
                .load(std::sync::atomic::Ordering::Relaxed) as f64,
        ];
        let open_positions_is_long = [
            slots[0].is_long.load(std::sync::atomic::Ordering::Relaxed),
            slots[1].is_long.load(std::sync::atomic::Ordering::Relaxed),
            slots[2].is_long.load(std::sync::atomic::Ordering::Relaxed),
        ];

        let report = self.quantum_slot_orchestrator.evaluate_multi_slot_signals(
            mid_price,
            bid,
            ask,
            bid_qty,
            ask_qty,
            event_time_ms,
            ofi,
            obi,
            cvd,
            atr_pct,
            dominant_tau_ms,
            &open_positions_slots,
            &open_positions_taus,
            &open_positions_is_long,
        );

        // Registro de observabilidad omnisciente
        self.arena
            .registry
            .set_for_coin(coin_id, "stoikov_microprice", report.stoikov_microprice);
        self.arena.registry.set_for_coin(
            coin_id,
            "dynamic_recv_window_ms",
            report.dynamic_recv_window_ms as f64,
        );
        self.arena
            .registry
            .set_for_coin(coin_id, "bouchaud_pareto_mu", report.liquidity_pareto_mu);
        self.arena.registry.set_for_coin(
            coin_id,
            "perelman_ricci_scalar",
            report.ricci_curvature_scalar,
        );

        report
    }

    /// FASE 28 (§28): Síntesis de propuestas de órdenes concurrentes multi-slot sin colisión de cartera.
    pub fn synthesize_quantum_multi_slot_emissions(
        &self,
        report: &signal_engine::MultiSlotEvaluationReport,
        capital_available_usd: f64,
        max_leverage: f64,
        risk_fraction: f64,
    ) -> signal_engine::MultiSlotOrderEmission {
        self.quantum_slot_orchestrator.synthesize_order_emissions(
            report,
            capital_available_usd,
            max_leverage,
            risk_fraction,
        )
    }

    /// FASE 39 (§39): Evaluación holística del grafo vivo omnisciente en tiempo real continuo.
    /// Conecta y sincroniza en nanosegundos:
    /// - CWT Morlet y Operador Hermítico de Volatilidad Continua (Fase 34)
    /// - Shockwaves Riemann-Burgers y Convección de Cole-Hopf (Fase 35)
    /// - Gobernanza Adaptativa Conformal y Elasticidad de Riesgo (Fase 36)
    /// - Teoría Gauge No Abeliana SU(3) y Curvatura Yang-Mills (Fase 37)
    /// - Mean Field Games HJB+FPK y Psicología de Masas (Fase 38)
    /// - Despacho tri-slot coordinado sin canibalización (Fase 28 / Fase 33)
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_omniscient_living_graph(
        &mut self,
        coin_id: usize,
        bid: f64,
        ask: f64,
        bid_qty: f64,
        ask_qty: f64,
        event_time_ms: u64,
        triad_assets: &[strategy_core::AssetColorState; strategy_core::SU3_COLORS],
        capital_available_usd: f64,
        max_leverage: f64,
        risk_fraction: f64,
    ) -> omniscient_living_graph::OmniscientLivingGraphReport {
        // Exposición bruta real de los slots abiertos en unidades de equity, valorada al mid
        // (o al precio de entrada si el libro no da mid). La curva de Page la usa en lugar de la
        // cota del dimensionado cuando es mayor.
        let mid = (bid + ask) * 0.5;
        let marca_valida = bid > 0.0 && ask > 0.0 && mid.is_finite();
        let exposicion_real_moneda = if coin_id < self.arena.coins.len() {
            let mut nocional = 0.0;
            for slot in self.arena.coins[coin_id].positions.slots().iter() {
                if slot.is_open() {
                    let marca = if marca_valida {
                        mid
                    } else {
                        slot.entry_price.load(std::sync::atomic::Ordering::Relaxed)
                    };
                    nocional +=
                        (slot.quantity.load(std::sync::atomic::Ordering::Relaxed) * marca).abs();
                }
            }
            Some(nocional / capital_available_usd)
        } else {
            None
        };

        let (open_slots, open_taus, open_is_long) = if coin_id < self.arena.coins.len() {
            let coin = &self.arena.coins[coin_id];
            let slots = coin.positions.slots();
            (
                [slots[0].is_open(), slots[1].is_open(), slots[2].is_open()],
                [
                    slots[0]
                        .entry_tau_ms
                        .load(std::sync::atomic::Ordering::Relaxed) as f64,
                    slots[1]
                        .entry_tau_ms
                        .load(std::sync::atomic::Ordering::Relaxed) as f64,
                    slots[2]
                        .entry_tau_ms
                        .load(std::sync::atomic::Ordering::Relaxed) as f64,
                ],
                [
                    slots[0].is_long.load(std::sync::atomic::Ordering::Relaxed),
                    slots[1].is_long.load(std::sync::atomic::Ordering::Relaxed),
                    slots[2].is_long.load(std::sync::atomic::Ordering::Relaxed),
                ],
            )
        } else {
            (
                [false, false, false],
                [0.0, 0.0, 0.0],
                [false, false, false],
            )
        };

        self.living_graph_orchestrator.evaluar_con_libro(
            omniscient_living_graph::EntradaGrafoVivo {
                coin_id,
                bid,
                ask,
                bid_qty,
                ask_qty,
                event_time_ms,
                triad_assets,
                capital_available_usd,
                max_leverage,
                risk_fraction,
                open_positions_slots: &open_slots,
                open_positions_taus: &open_taus,
                open_positions_is_long: &open_is_long,
                exposicion_real_moneda,
            },
            &mut self.quantum_slot_orchestrator,
        )
    }

    #[cfg(test)]
    fn process_tick_dual_with_candidates(
        &mut self,
        coin_id: usize,
        bid: f64,
        ask: f64,
        bid_qty: f64,
        ask_qty: f64,
        event_time_ms: u64,
        omni_features: &[f64; 54],
        allow_entries: bool,
        candidates: [SignalIntent; 2],
        multi: bool,
    ) -> (MultiEventEmissions, Option<MakerQuote>) {
        self.process_tick_dual_inner(
            coin_id,
            bid,
            ask,
            bid_qty,
            ask_qty,
            event_time_ms,
            omni_features,
            false,
            allow_entries,
            false,
            multi,
            Some(candidates),
        )
    }
}

/// CL-74 (F3.2-01) — la τ de una intención se acerca al centroide resonante
/// por media geométrica (#565), con el mismo recorte a [30 s, 12 h] que
/// tenía la mezcla en línea. Una duración no declarada (0) toma el centroide.
pub fn tau_hacia_el_centroide(tau_ms: u64, resonante_ms: f64) -> u64 {
    let ancla = quantum_arena::temporal_spectrum::TAU_ANCHOR_FAST_MS;
    let raw_base = if tau_ms > 0 {
        tau_ms as f64
    } else {
        resonante_ms
    };
    let safe_base = if raw_base.is_finite() && raw_base > 0.0 {
        raw_base.max(ancla)
    } else {
        ancla
    };
    let safe_resonant = if resonante_ms.is_finite() && resonante_ms > 0.0 {
        resonante_ms.max(ancla)
    } else {
        ancla
    };
    let continuous_tau = (safe_base.ln() * 0.50 + safe_resonant.ln() * 0.50).exp();
    if continuous_tau.is_finite() {
        acotar_continuo(
            continuous_tau,
            ancla,
            quantum_arena::temporal_spectrum::TAU_ANCHOR_SLOW_MS,
        )
        .round() as u64
    } else {
        ancla as u64
    }
}

/// D-609 (DÉCIMA OLA) / F1-055 (Ola Ω168) — modulación continua adaptativa de la duración esperada
/// por el exponente de Hurst, escalada por la incertidumbre de muestra N del estimador DFA.
///
/// QUÉ: Modula la duración esperada `expected_duration_ms` por un factor continuo en [0.5, 2.0].
/// POR QUÉ: Bajo la hipótesis nula de paseo aleatorio (H = 0.50), la incertidumbre del estimador
/// DFA es σ_H ~ 1/√N. La antigua rampa estática de anchura 0.02 saturaba a ±0.64σ (52% de saturación
/// bajo ruido browniano puro).
/// PARA QUÉ: Preservar intacta la duración en el régimen neutral [anti_thr, pers_thr] determinado
/// por `dynamic_hurst_thresholds(samples)`, y escalar la rampa suavemente con factor 2^(z/z_ref)
/// donde el factor mediano bajo paseo aleatorio es 1.0 (en [0.9, 1.1]) y la saturación es <= 10%.
/// CÓMO:
///   (anti_thr, pers_thr) = dynamic_hurst_thresholds(samples);
///   scale = (1024.0 / max(64, samples)).sqrt().min(2.0);
///   ramp_width = (0.10 * scale).max(0.01);
///   Si hurst > pers_thr: factor = 2^((hurst - pers_thr) / ramp_width).clamp(1.0, 2.0);
///   Si hurst < anti_thr: factor = 2^(-(anti_thr - hurst) / ramp_width).clamp(0.5, 1.0);
///   Si anti_thr <= hurst <= pers_thr: factor = 1.0;
///   bounded = modulated.clamp([15s, 1h] en la dirección del cambio).
pub fn hurst_duration_modulation_samples(
    expected_duration_ms: u64,
    hurst: f64,
    samples: usize,
) -> u64 {
    if expected_duration_ms == 0 || !hurst.is_finite() {
        return expected_duration_ms;
    }
    let dur = expected_duration_ms as f64;
    let (anti_thr, pers_thr) = dynamic_hurst_thresholds(samples);
    let n_clamped = samples.max(64) as f64;
    let scale = (1024.0 / n_clamped).sqrt().min(2.0);
    let ramp_width = (0.10 * scale).max(0.01);

    let factor = if hurst > pers_thr {
        let excess = (hurst - pers_thr) / ramp_width;
        2f64.powf(excess).clamp(1.0, 2.0)
    } else if hurst < anti_thr {
        let deficit = (anti_thr - hurst) / ramp_width;
        2f64.powf(-deficit).clamp(0.5, 1.0)
    } else {
        1.0
    };

    let modulated = dur * factor;
    let bounded = if factor > 1.0 {
        modulated.min(3_600_000.0).max(dur)
    } else {
        modulated.max(15_000.0).min(dur)
    };
    bounded.round() as u64
}

#[inline]
pub fn hurst_duration_modulation(expected_duration_ms: u64, hurst: f64) -> u64 {
    hurst_duration_modulation_samples(expected_duration_ms, hurst, 1024)
}

#[cfg(test)]
mod tests_qo_625 {
    use super::excitacion_hawkes_norm;
    use signal_engine::hawkes_bessel::STEADY_STATE_RATIO as SS;

    /// #625 — el mapeo del slot Hawkes del PPO: 0 en régimen normal
    /// (abstención), positivo en cascada, negativo en calma, acotado.
    #[test]
    fn qo_625_mapeo_de_excitacion() {
        // Régimen normal = estado estacionario ⇒ sin opinión.
        assert_eq!(excitacion_hawkes_norm(SS), 0.0);
        // Cascada (3× el ritmo) ⇒ positivo creciente.
        let cascada = excitacion_hawkes_norm(3.0);
        assert!(cascada > 0.5 && cascada < 1.0, "cascada: {cascada}");
        // Calma extrema (0.1) ⇒ negativo, acotado.
        let calma = excitacion_hawkes_norm(0.1);
        assert!(calma < -0.5 && calma > -1.0, "calma: {calma}");
        // Saturación monótona: nunca escapa de (−1, 1).
        assert!(excitacion_hawkes_norm(1000.0) <= 1.0);
        // No finito o ≤0 ⇒ 0 (sin inventar).
        assert_eq!(excitacion_hawkes_norm(f64::NAN), 0.0);
        assert_eq!(excitacion_hawkes_norm(0.0), 0.0);
        assert_eq!(excitacion_hawkes_norm(-3.0), 0.0);
    }

    /// #625 — continuidad C^∞ alrededor del estado estacionario (sin
    /// escalón: doctrina del continuo espectral) y forma analítica tanh
    /// del exceso relativo.
    #[test]
    fn qo_625_continua_y_forma_analitica() {
        let a = excitacion_hawkes_norm(SS - 1e-9);
        let b = excitacion_hawkes_norm(SS + 1e-9);
        assert!(a.abs() < 1e-9 && b.abs() < 1e-9);
        // Ratio 2·SS ⇒ exceso relativo 1.0 ⇒ tanh(1.0).
        assert!((excitacion_hawkes_norm(SS * 2.0) - 1.0_f64.tanh()).abs() < 1e-12);
        // Antisimetría en coordenada relativa: SS·(1+e) vs SS·(1−e).
        let up = excitacion_hawkes_norm(SS * 1.5);
        let dn = excitacion_hawkes_norm(SS * 0.5);
        assert!((up + dn).abs() < 1e-12);
    }
}

#[cfg(test)]
mod tests_d609 {
    use super::{hurst_duration_modulation, hurst_duration_modulation_samples};

    #[test]
    fn neutral_bajo_ruido_browniano() {
        // En la zona neutral [0.45, 0.52] para N=1024, el factor es 1.0 idéntico.
        assert_eq!(hurst_duration_modulation(600_000, 0.50), 600_000);
        assert_eq!(hurst_duration_modulation(600_000, 0.48), 600_000);
        assert_eq!(hurst_duration_modulation(600_000, 0.52), 600_000);
        assert_eq!(hurst_duration_modulation(600_000, 0.45), 600_000);
    }

    #[test]
    fn modula_ante_persistencia_y_antipersistencia_genuina() {
        // A H = 0.62 (0.52 + 0.10 de rampa), el factor es 2.0 (1_200_000).
        assert_eq!(hurst_duration_modulation(600_000, 0.62), 1_200_000);
        // A H = 0.35 (0.45 - 0.10 de rampa), el factor es 0.5 (300_000).
        assert_eq!(hurst_duration_modulation(600_000, 0.35), 300_000);
    }

    #[test]
    fn es_continua_alrededor_de_los_umbrales() {
        for &h in &[0.45, 0.52] {
            let a = hurst_duration_modulation(600_000, h - 1e-6) as f64;
            let b = hurst_duration_modulation(600_000, h + 1e-6) as f64;
            assert!(
                (a - b).abs() / 600_000.0 < 1e-3,
                "salto en H = {h}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn no_inventa_duracion_para_intenciones_sin_duracion() {
        assert_eq!(hurst_duration_modulation(0, 0.30), 0);
    }

    #[test]
    fn respeta_los_limites_solo_en_la_direccion_del_cambio() {
        assert_eq!(hurst_duration_modulation(7_200_000, 0.70), 7_200_000);
        assert_eq!(hurst_duration_modulation(10_000, 0.30), 10_000);
    }

    #[test]
    fn adaptacion_por_tamano_de_muestra() {
        // Con muestras pequeñas (ej. N=256), scale = 2.0 y la rampa es más ancha (0.20),
        // protegiendo contra falsos positivos ante ruido de muestra.
        let dur_256 = hurst_duration_modulation_samples(600_000, 0.58, 256);
        let dur_1024 = hurst_duration_modulation_samples(600_000, 0.58, 1024);
        assert!(
            dur_256 <= dur_1024,
            "dur_256: {dur_256} <= dur_1024: {dur_1024}"
        );
    }
}

#[cfg(test)]
mod tests_cl45b {
    use super::escalar_a_lo_cerrado;

    /// Reserva de 0,010 a 100 con salida a 101 y comisión 0,0005·nocional;
    /// la confirmación del parcial deja 0,004 antes del cierre.
    #[test]
    fn cl45b_el_cierre_se_contabiliza_con_lo_cerrado() {
        let (bruto, comision, cantidad) =
            escalar_a_lo_cerrado(1.0 * 0.010, 101.0 * 0.010 * 0.0005, 0.010, 0.004);
        assert!((bruto - 1.0 * 0.004).abs() < 1e-15);
        assert!((comision - 101.0 * 0.004 * 0.0005).abs() < 1e-15);
        assert_eq!(cantidad, 0.004);
    }

    #[test]
    fn cl45b_sin_cambio_o_sin_cantidad_valida_no_toca_nada() {
        assert_eq!(escalar_a_lo_cerrado(2.0, 0.1, 0.5, 0.5), (2.0, 0.1, 0.5));
        assert_eq!(escalar_a_lo_cerrado(2.0, 0.1, 0.5, 0.0), (2.0, 0.1, 0.5));
        assert_eq!(
            escalar_a_lo_cerrado(2.0, 0.1, 0.5, f64::NAN),
            (2.0, 0.1, 0.5)
        );
        assert_eq!(escalar_a_lo_cerrado(2.0, 0.1, 0.0, 0.3), (2.0, 0.1, 0.0));
    }

    /// El núcleo escala lo calculado ANTES de usar la cantidad: evidencia,
    /// PnL neto y la propuesta de cierre al host salen de lo cerrado.
    #[test]
    fn cl45b_el_nucleo_usa_lo_cerrado() {
        let codigo: String = include_str!("lib.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap()
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<String>()
            .split_whitespace()
            .collect();
        assert!(codigo.contains(
            "pos.close_with_fee();let(gross_pnl,close_fee,qty)=escalar_a_lo_cerrado(gross_pnl,close_fee,qty,closed_qty);"
        ));
    }
}

#[cfg(test)]
mod tests_cl4 {
    use super::tau_de_apertura;

    #[test]
    fn cl4_la_posicion_nace_con_la_tau_dimensionada() {
        assert_eq!(tau_de_apertura(45_000.0, 600_000), 45_000);
        assert_eq!(tau_de_apertura(7_200_000.9, 30_000), 7_200_000);
    }

    #[test]
    fn cl4_sin_tau_dimensionada_usa_el_respaldo_y_nunca_cero() {
        assert_eq!(tau_de_apertura(f64::NAN, 30_000), 30_000);
        assert_eq!(tau_de_apertura(0.0, 30_000), 30_000);
        assert_eq!(tau_de_apertura(-5.0, 30_000), 30_000);
        assert_eq!(tau_de_apertura(0.4, 30_000), 30_000);
        assert_eq!(tau_de_apertura(f64::INFINITY, 0), 1);
    }

    /// El núcleo no puede volver a escribir la τ de entrada fuera de la
    /// publicación atómica de la ranura abierta: cualquier `store` directo
    /// sobre `entry_tau_ms` en este archivo es la regresión de CL-4 (se
    /// escribía siempre en `positions.slot_2`, la ranura 2).
    #[test]
    fn cl4_el_nucleo_no_escribe_la_tau_fuera_de_la_apertura() {
        let codigo: String = include_str!("lib.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap()
            .split_whitespace()
            .collect();
        assert!(
            !codigo.contains("entry_tau_ms.store("),
            "la τ de entrada sólo se publica en open_with_tau_and_fee"
        );
        assert!(codigo.contains("lettau_entry=tau_de_apertura(order.tau_ms,tau_respaldo);"));
    }
}

/// CL-19: BE y trailing se arman en fracciones del TP real, bajo el TP.
#[cfg(test)]
mod tests_cl19 {
    use super::activaciones_de_proteccion;

    /// τ = 4 h: TP ≈ 535 pb certificado por el gate. Antes el BE se armaba a
    /// ≈ +54 pb y el trailing a ≈ +61 pb (el ATR de 1 minuto gobernaba).
    #[test]
    fn cl19_a_tau_largo_la_proteccion_sigue_al_objetivo() {
        let tp = 0.0535;
        let (be, trail) = activaciones_de_proteccion(tp, 0.55, 0.70, 0.85, 0.0045, 0.0060, 0.0025);
        assert!(
            be >= 0.55 * tp - 1e-12,
            "BE {be} por debajo de su fracción del TP"
        );
        assert!(
            trail >= 0.70 * tp - 1e-12,
            "trailing {trail} por debajo de su fracción"
        );
        assert!(be <= 0.90 * tp && trail <= 0.95 * tp);
    }

    /// Nada se arma por encima del objetivo, aunque el piso físico lo supere,
    /// y el trailing nunca se activa antes que el BE.
    #[test]
    fn cl19_el_tp_es_el_techo_y_el_trailing_no_precede_al_be() {
        for &(tp, s) in &[(0.0040, 0.0), (0.0040, 1.0), (0.0124, 0.3), (0.08, 0.7)] {
            let (be, trail) = activaciones_de_proteccion(tp, 0.45, 0.60, s, 0.0045, 0.0060, 0.0025);
            assert!(
                be <= 0.90 * tp + 1e-15,
                "BE {be} sobre el techo con TP {tp}"
            );
            assert!(
                trail <= 0.95 * tp + 1e-15,
                "trailing {trail} sobre el techo"
            );
            assert!(trail >= be);
        }
        // Con TP holgado el piso físico (fricción + ruido) sigue mandando si
        // es mayor que la fracción.
        let (be, _) = activaciones_de_proteccion(0.0090, 0.45, 0.60, 0.0, 0.0050, 0.0060, 0.0025);
        assert!((be - 0.0050).abs() < 1e-12);
    }
}

/// CL-14: la entrada simulada del núcleo es la que el host envía (MARKET).
#[cfg(test)]
mod tests_cl14 {
    /// El host envía siempre a mercado (`force_maker = false`, B3.29) y el
    /// gate cobra taker en las dos piernas (D-645). Si el núcleo vuelve a
    /// simular una entrada pasiva (precio del lado pasivo, 2 pb, sin
    /// deslizamiento ni condición de llenado), el backtest y la aptitud que
    /// selecciona genomas se ahorran lo que el vivo sí paga.
    #[test]
    fn cl14_la_entrada_simulada_es_market_como_la_del_host() {
        let codigo: String = include_str!("lib.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap()
            .split_whitespace()
            .collect();
        assert!(!codigo.contains("calculate_maker_entry("));
        assert!(!codigo.contains("entry_is_maker"));
        assert!(codigo.contains("letbase_price=ifis_long{ask}else{bid};"));
        let host: String = include_str!("../../../src/bin/god_engine.rs")
            .split_whitespace()
            .collect();
        assert!(
            host.contains("letforce_maker=false;"),
            "si el host vuelve a enviar pasivas, el núcleo debe simularlas con su llenado"
        );
    }
}

/// CL-15: fuera de su símbolo el NN no opina (ausencia, no 0,5).
#[cfg(test)]
mod tests_cl15 {
    use crate::ensemble::{ModelEnsemble, ModelId};

    /// Un 0,5 «neutral» enviado al ensamble arrastra la opinión del bosque
    /// hacia 0,5; la ausencia la deja intacta.
    #[test]
    fn cl15_un_modelo_que_no_opina_no_arrastra_al_bosque() {
        let mut con_neutral = ModelEnsemble::new();
        con_neutral.submit(ModelId::MotorForest, 0.30);
        con_neutral.submit(ModelId::DarkAlphaNN, 0.5);
        let mut sin_voto = ModelEnsemble::new();
        sin_voto.submit(ModelId::MotorForest, 0.30);
        assert!(con_neutral.combined().unwrap() > 0.35);
        assert!((sin_voto.combined().unwrap() - 0.30).abs() < 1e-12);
    }

    #[test]
    fn cl15_el_nucleo_no_envia_un_voto_nn_fuera_de_su_simbolo() {
        let codigo: String = include_str!("lib.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap()
            .split_whitespace()
            .collect();
        let rama = codigo
            .split("letnn_trained_for_symbol=sym==\"BTCUSDT\";")
            .nth(1)
            .expect("ancla del NN por símbolo");
        let fin = rama.find("ifletSome(p)=p_opt").expect("envío del voto NN");
        let rama = &rama[..fin];
        assert!(
            rama.ends_with("}else{None};"),
            "fuera de BTC el voto NN es None"
        );
        assert!(!rama.contains("Some(0.5)"));
    }
}

#[cfg(test)]
mod tests_cl22 {
    use crate::stateful_engine::StatefulEngine;

    /// El enfriamiento legado contradice al unificado de D-754: tras un cierre
    /// GANADOR de τ = 10 s, a los 60 s el unificado ya permite entrar y el
    /// legado de la rama 13 sigue exigiendo 120 s planos; y antes del primer
    /// cierre el legado cuenta ticks (100 ticks ⇒ «10 s»).
    #[test]
    fn cl22_el_enfriamiento_legado_contradice_al_unificado() {
        let mut e = StatefulEngine::new();
        let t0 = 1_000_000u64;
        e.last_exit_fastband_ms = t0;
        e.last_exit_fastband_ts = t0;
        e.last_exit_tau_ms = 10_000;
        e.fastband_loss_streak = 0;
        e.last_event_ms = t0 + 60_000;
        e.current_ts = t0 + 60_000;
        assert!(e.can_open_position_ms(10_000.0));
        assert!(!e.can_open_at_tau(3_600_000.0, 120_000));

        let mut frio = StatefulEngine::new();
        frio.tick_count = 100;
        assert!(frio.can_open_position_ms(10_000.0));
        assert!(!frio.can_open_at_tau(3_600_000.0, 120_000));
    }

    #[test]
    fn cl22_la_rama_de_tendencia_lenta_no_lleva_un_segundo_enfriamiento() {
        let codigo: String = include_str!("lib.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap()
            .split_whitespace()
            .collect();
        let rama = codigo
            .split("letis_trend_candidate=")
            .nth(1)
            .expect("ancla de la rama 13");
        let rama = &rama[..rama.find(';').expect("fin del predicado")];
        assert!(!rama.contains("can_open_at_tau"), "{rama}");
    }
}

/// MOD2/7-014 (INFORME DECIMOCUARTO, FOCO 2 «Rigidez de filtros»):
/// definición CANÓNICA única de las bandas del exponente de Hurst.
/// Antes convivían seis literales (0.42/0.45/0.48/0.49/0.51/0.52)
/// clasificando el MISMO estimador con solapes mutuamente excluyentes
/// según la rama (p.ej. H=0.43 era «anti-persistente» para el fallback
/// price-action pero «neutral» para el gate de OBI). Una sola semántica:
/// anti-persistente = H < 0.45 · persistente = H > 0.52 · neutral = [0.45, 0.52].
pub const HURST_ANTI_PERSISTENT: f64 = 0.45;
pub const HURST_PERSISTENT: f64 = 0.52;

/// OLA Ω99: Adaptación continua de bandas de Hurst según densidad muestral N.
///
/// QUÉ: Modula los umbrales de anti-persistencia y persistencia en función del
/// número de retornos acumulados en el estimador DFA.
/// POR QUÉ: Bajo la hipótesis nula browniana (H = 0.50), el error estándar del
/// estimador escala como σ_H ~ 1/√N. Con N < 1024 (fase de calentamiento o tapes
/// dispersos), una banda estática fija produce falsos positivos espurios.
/// PARA QUÉ: Evitar clasificaciones de tendencia/reversión sin suficiente potencia
/// estadística, manteniendo simultáneamente la compatibilidad canónica exacta a N >= 1024.
/// CÓMO: Factor de escala κ_N = min(2.0, √(1024 / max(64, N))).
///   anti_thr = max(0.30, 0.50 - (0.50 - HURST_ANTI_PERSISTENT) * κ_N)
///   pers_thr = min(0.70, 0.50 + (HURST_PERSISTENT - 0.50) * κ_N)
/// A N >= 1024, κ_N = 1.0 y los umbrales coinciden con exactitud bit a bit
/// con (HURST_ANTI_PERSISTENT = 0.45, HURST_PERSISTENT = 0.52).
/// CUÁNDO: En cada evaluación del camino caliente de señal en `god-engine-core`.
/// DÓNDE: `crates/god-engine-core/src/lib.rs`.
/// QUIÉN: Orquestador central de ejecución y confluencia espectral.
#[inline(always)]
pub fn dynamic_hurst_thresholds(samples: usize) -> (f64, f64) {
    if samples >= 1024 {
        (HURST_ANTI_PERSISTENT, HURST_PERSISTENT)
    } else {
        let n_clamped = samples.max(64) as f64;
        let scale = (1024.0 / n_clamped).sqrt().min(2.0);
        let anti = (0.50 - (0.50 - HURST_ANTI_PERSISTENT) * scale).max(0.30);
        let pers = (0.50 + (HURST_PERSISTENT - 0.50) * scale).min(0.70);
        (anti, pers)
    }
}

/// D-685 (DÉCIMA OLA) — CONTENCIÓN DE LA RAMA DE CONSENSO TENSORIAL (rama 14).
///
/// Cuando ninguna otra rama emite señal, el consenso tensorial abre una
/// posición si hay tendencia confirmada, EMAs ordenadas y confianza suficiente,
/// sin ninguna medida de cuánto se ha extendido ya la tendencia. En la
/// verificación forense perdió en todas las corridas medidas, con aperturas en
/// tendencias ya desplazadas (|st| medio 1,6–5,5 %).
///
/// Una guarda de extensión en unidades de difusión (z > 1,96 respecto a la EMA
/// de 12 h) resultó inerte: sus aperturas quedan justo por debajo del umbral, y
/// bajarlo sería ajustar un literal al backtest. La decisión se tomó con una
/// regla fijada antes de ver los datos —elegir por aptitud en entrenamiento
/// (ticks [0, 628 992)) y adoptar sólo si la validación ([628 992, 1 048 320))
/// no empeora—, y se repitió sobre el motor con el lote de literales:
///
/// | Motor | Variante | Entrenamiento (aptitud) | Validación (aptitud) |
/// |---|---|---|---|
/// | 16f37ccd | activa | −17,92 % · 65 ops · DD 17,9 % (−0,287) | −5,15 % · 37 ops (−0,070) |
/// | 16f37ccd | contenida | −5,15 % · 45 ops · DD 6,0 % (−0,063) | −4,84 % · 36 ops (−0,061) |
/// | 3f484361 | activa | −14,86 % · 64 ops · DD 15,3 % (−0,226) | −8,04 % · 41 ops (−0,108) |
/// | 3f484361 | contenida | −5,62 % · 56 ops · DD 6,7 % (−0,070) | −7,14 % · 40 ops (−0,090) |
///
/// El código se conserva para su rediseño: una entrada de consenso necesita
/// una medida de ventaja propia, validada del mismo modo, antes de reactivarse.
const CONSENSUS_BRANCH_ENABLED: bool = false;

#[cfg(test)]
mod tests_b3_ml_wiring {
    //! B3.18-aud — regresiones del cableado ML del core:
    //! 1. el ml_prob que lee el gate es del MISMO tick (frescura),
    //! 2. el forest ({SYM}_SCALP) realmente pesa en ese ml_prob vía el
    //!    ensamble (con el bloque MACRO del contrato 48D en dims 44..48),
    //! 3. la analítica ML sigue viva con el feed stalled (X-012/B2.5-fix):
    //!    el bloqueo es de ENTRADAS, jamás de análisis.

    use super::*;
    use crate::ml_inference::{NanoForest, NanoForestData, GLOBAL_FORESTS};
    use std::sync::atomic::Ordering;

    /// Forest cuyo ÚNICO split vive en la dim 44 — el primer slot del bloque
    /// MACRO (B3.4) del vector 48D. VIX<20 ⇒ macro[0]<0 ⇒ hoja -3 (p≈0.047);
    /// VIX>20 ⇒ macro[0]>0 ⇒ hoja +3 (p≈0.953). Si el vector vivo no llevara
    /// el bloque macro de ESTE tick, el split leería 0.0 y la predicción no
    /// podría moverse entre ticks.
    fn macro_split_forest() -> NanoForestData {
        NanoForestData {
            children_left: vec![1, -1, -1],
            children_right: vec![2, -1, -1],
            feature: vec![44, -1, -1],
            threshold: vec![0.0, 0.0, 0.0],
            value: vec![0.0, -3.0, 3.0],
            tree_offsets: vec![0, 3],
            init_score: 0.0,
        }
    }

    fn install_testusdt_forest() {
        quantum_arena::symbols::update_dynamic_universe(vec!["TESTUSDT".into()]);
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("TESTUSDT"),
        ]);
        let forest = NanoForest::from_data(macro_split_forest()).unwrap();
        let current = GLOBAL_FORESTS.load();
        let mut map = (**current).clone();
        map.insert("TESTUSDT_MOTOR".to_string(), Arc::new(forest));
        NanoForest::replace_global_map(Arc::new(map));
    }

    fn tick(core: &mut GodEngineCore, omni: &[f64; 54], t_ms: u64) {
        core.process_event(
            0, true, false, false, 100.0, 1.0, 99.99, 100.01, 5.0, 5.0, 0.0, 0.0, t_ms, false,
            omni, false,
        );
    }

    #[test]
    fn b3_18_el_ml_prob_del_gate_es_del_mismo_tick_y_lleva_al_forest() {
        let _model_guard = crate::GlobalModelTestGuard::new();
        install_testusdt_forest();
        // D-714: pila suficiente para construir el arena.
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let mut core = GodEngineCore::new(Arc::clone(&arena));
        // Ensamble forest-only: sin NN la opinión combinada ES la del forest
        // (peso Hedge inicial 1.0) — determinista para la aserción.
        core.swing_nn = None;

        // Tick 1 — VIX=10 ⇒ macro dim44 = (10-20)/10 = -1 ⇒ hoja -3.
        let mut omni = [0.0f64; 54];
        omni[24] = 10.0;
        tick(&mut core, &omni, 1_000);
        let ml_bear = arena.coins[0].ml_prob.load(Ordering::Relaxed);
        let exp_bear = 1.0 / (1.0 + (3.0f64).exp()); // sigmoid(-3) ≈ 0.04743
        assert!(
            (ml_bear - exp_bear).abs() < 1e-6,
            "ml_prob={} debía ser la opinión del forest {}",
            ml_bear,
            exp_bear
        );
        assert_eq!(core.last_ml_prob as f64, ml_bear);

        // Tick 2 — MISMA cadena, VIX=30 ⇒ dim44 = +1 ⇒ hoja +3. El valor que
        // lee el gate (ml_prob local / coin.ml_prob) debe ser el de ESTE tick:
        // si el gate leyera el del tick anterior, veríamos 0.047.
        omni[24] = 30.0;
        tick(&mut core, &omni, 2_000);
        let ml_bull = arena.coins[0].ml_prob.load(Ordering::Relaxed);
        let exp_bull = 1.0 / (1.0 + (-3.0f64).exp()); // sigmoid(+3) ≈ 0.95257
        assert!(
            (ml_bull - exp_bull).abs() < 1e-6,
            "ml_prob={} es stale: el gate habría leído el tick anterior",
            ml_bull
        );
        // El ensamble que alimenta el gate refleja la mezcla de ESTE tick.
        assert!((core.ensembles[0].combined().unwrap() - exp_bull).abs() < 1e-6);
    }

    #[test]
    fn b2_5_ml_prob_sigue_vivo_con_feed_stalled() {
        let _model_guard = crate::GlobalModelTestGuard::new();
        install_testusdt_forest();
        // D-714: pila suficiente para construir el arena.
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let mut core = GodEngineCore::new(Arc::clone(&arena));
        core.swing_nn = None;

        quantum_arena::feed_health::stall();
        let mut omni = [0.0f64; 54];
        omni[24] = 30.0;
        // Con el feed stalled las ENTRADAS se bloquean (ninguna orden)…
        let (new_order, closed_order) = core.process_event(
            0, true, false, false, 100.0, 1.0, 99.99, 100.01, 5.0, 5.0, 0.0, 0.0, 1_000, false,
            &omni, false,
        );
        assert!(new_order.is_none(), "entradas bloqueadas con feed stalled");
        assert!(closed_order.is_none());
        // …pero la analítica ML corrió completa: ml_prob fresco del forest,
        // no el 0.5 por defecto ni un valor stale. Al recuperar el feed, el
        // PRIMER tick ya decide el gate con predicción viva.
        let ml = arena.coins[0].ml_prob.load(Ordering::Relaxed);
        let exp_bull = 1.0 / (1.0 + (-3.0f64).exp());
        assert!(
            (ml - exp_bull).abs() < 1e-6,
            "analítica ML no debe congelarse con feed stalled: ml={ml}"
        );
        quantum_arena::feed_health::clear();
    }

    #[test]
    fn caliente2_god_engine_core_invalida_cache_en_recarga_y_retirada() {
        let _model_guard = crate::GlobalModelTestGuard::new();
        install_testusdt_forest();
        NanoForest::remove_global("TESTUSDT_VOL");
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let mut core = GodEngineCore::new(Arc::clone(&arena));
        core.swing_nn = None;

        let mut omni = [0.0f64; 54];
        omni[24] = 30.0;
        tick(&mut core, &omni, 1_000);
        let gen1 = NanoForest::global_generation();
        let motor_arc_1 = core.forest_cache_motor[0]
            .as_ref()
            .and_then(|(f, g, _)| {
                if *g == gen1 {
                    f.as_ref().map(Arc::clone)
                } else {
                    None
                }
            })
            .expect("cache _MOTOR poblada");
        assert_eq!(
            core.forest_cache_vol[0]
                .as_ref()
                .map(|(f, g, _)| (f.is_none(), *g)),
            Some((true, gen1))
        );
        assert!(arena.coins[0].ml_prob.load(Ordering::Relaxed) > 0.9);

        tick(&mut core, &omni, 2_000);
        assert!(Arc::ptr_eq(
            &motor_arc_1,
            core.forest_cache_motor[0]
                .as_ref()
                .and_then(|(f, _, _)| f.as_ref())
                .unwrap()
        ));

        let motor_v2 = NanoForest::from_data(NanoForestData {
            value: vec![0.0, 3.0, -3.0],
            ..macro_split_forest()
        })
        .unwrap();
        let vol_v1 = NanoForest::from_data(NanoForestData {
            init_score: 0.25,
            value: vec![0.0, 0.1, 0.2],
            ..macro_split_forest()
        })
        .unwrap();
        NanoForest::store_global("TESTUSDT_MOTOR", motor_v2);
        NanoForest::store_global("TESTUSDT_VOL", vol_v1);
        tick(&mut core, &omni, 3_000);
        let gen2 = NanoForest::global_generation();
        assert_eq!(gen2, gen1 + 2);
        let motor_arc_2 = core.forest_cache_motor[0]
            .as_ref()
            .and_then(|(f, g, _)| {
                if *g == gen2 {
                    f.as_ref().map(Arc::clone)
                } else {
                    None
                }
            })
            .expect("cache _MOTOR recargada");
        assert!(!Arc::ptr_eq(&motor_arc_1, &motor_arc_2));
        assert!(arena.coins[0].ml_prob.load(Ordering::Relaxed) < 0.1);
        let vol_arc_1 = core.forest_cache_vol[0]
            .as_ref()
            .and_then(|(f, g, _)| {
                if *g == gen2 {
                    f.as_ref().map(Arc::clone)
                } else {
                    None
                }
            })
            .expect("cache _VOL poblada");
        assert!((vol_arc_1.init_value() - 0.25).abs() < 1e-6);
        assert!(
            arena
                .registry
                .get_scoped_value_or("TESTUSDT", "vol_forecast_pct", 0.0)
                > 0.4
        );

        NanoForest::remove_global("TESTUSDT_MOTOR");
        NanoForest::remove_global("TESTUSDT_VOL");
        tick(&mut core, &omni, 4_000);
        let gen3 = NanoForest::global_generation();
        assert_eq!(gen3, gen2 + 2);
        assert_eq!(
            core.forest_cache_motor[0]
                .as_ref()
                .map(|(f, g, _)| (f.is_none(), *g)),
            Some((true, gen3))
        );
        assert_eq!(
            core.forest_cache_vol[0]
                .as_ref()
                .map(|(f, g, _)| (f.is_none(), *g)),
            Some((true, gen3))
        );
        assert_eq!(
            arena
                .registry
                .get_scoped_value_or("TESTUSDT", "vol_forecast_pct", -1.0),
            0.0
        );
    }

    #[test]
    fn caliente2_god_engine_core_invalida_cache_en_cambio_de_simbolo() {
        fn tick_sin_cache(core: &mut GodEngineCore, omni: &[f64; 54], t_ms: u64) {
            core.forest_cache_motor[0] = None;
            core.forest_cache_vol[0] = None;
            tick(core, omni, t_ms);
        }

        fn assert_paridad_sin_cache(
            arena: &quantum_arena::GlobalArena,
            arena_sin_cache: &quantum_arena::GlobalArena,
            sym: &str,
        ) {
            assert_eq!(
                arena.coins[0].ml_prob.load(Ordering::Relaxed).to_bits(),
                arena_sin_cache.coins[0]
                    .ml_prob
                    .load(Ordering::Relaxed)
                    .to_bits(),
                "ml_prob diverge de la version sin cache para {sym}"
            );
            for clave in ["ml_model_base", "vol_forecast_pct", "vol_forecast_base"] {
                let con_cache = arena
                    .registry
                    .get_scoped_strict(sym, clave)
                    .expect("clave scoped con cache");
                let sin_cache = arena_sin_cache
                    .registry
                    .get_scoped_strict(sym, clave)
                    .expect("clave scoped sin cache");
                assert_eq!(
                    con_cache.to_bits(),
                    sin_cache.to_bits(),
                    "{sym}_{clave} diverge de la version sin cache"
                );
            }
        }

        let _model_guard = crate::GlobalModelTestGuard::new();
        quantum_arena::symbols::update_dynamic_universe(vec![
            "TESTUSDT".into(),
            "TEST2USDT".into(),
        ]);
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("TESTUSDT"),
            quantum_arena::symbol_registry::get_official_binance_spec("TEST2USDT"),
            quantum_arena::symbol_registry::get_official_binance_spec("TEST3USDT"),
        ]);
        let motor_a = NanoForest::from_data(macro_split_forest()).unwrap();
        let motor_b = NanoForest::from_data(NanoForestData {
            value: vec![0.0, 3.0, -3.0],
            ..macro_split_forest()
        })
        .unwrap();
        let vol_a = NanoForest::from_data(NanoForestData {
            init_score: 0.25,
            value: vec![0.0, 0.1, 0.2],
            ..macro_split_forest()
        })
        .unwrap();
        let vol_b = NanoForest::from_data(NanoForestData {
            init_score: 0.75,
            value: vec![0.0, 0.6, 0.9],
            ..macro_split_forest()
        })
        .unwrap();
        NanoForest::store_global("TESTUSDT_MOTOR", motor_a);
        NanoForest::store_global("TEST2USDT_MOTOR", motor_b);
        NanoForest::store_global("TESTUSDT_VOL", vol_a);
        NanoForest::store_global("TEST2USDT_VOL", vol_b);
        NanoForest::remove_global("TEST3USDT_MOTOR");
        NanoForest::remove_global("TEST3USDT_VOL");

        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let mut core = GodEngineCore::new(Arc::clone(&arena));
        core.swing_nn = None;

        let arena_sin_cache = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let mut core_sin_cache = GodEngineCore::new(Arc::clone(&arena_sin_cache));
        core_sin_cache.swing_nn = None;

        let mut omni = [0.0f64; 54];
        omni[24] = 30.0;
        tick(&mut core, &omni, 1_000);
        tick_sin_cache(&mut core_sin_cache, &omni, 1_000);
        let gen_forests = NanoForest::global_generation();
        let motor_slot0_a = core.forest_cache_motor[0]
            .as_ref()
            .and_then(|(f, _, _)| f.as_ref().map(Arc::clone))
            .expect("cache _MOTOR poblada para TESTUSDT");
        let vol_slot0_a = core.forest_cache_vol[0]
            .as_ref()
            .and_then(|(f, _, _)| f.as_ref().map(Arc::clone))
            .expect("cache _VOL poblada para TESTUSDT");
        assert!(arena.coins[0].ml_prob.load(Ordering::Relaxed) > 0.9);
        assert!((vol_slot0_a.init_value() - 0.25).abs() < 1e-6);
        assert_paridad_sin_cache(&arena, &arena_sin_cache, "TESTUSDT");

        quantum_arena::symbols::update_dynamic_universe(vec![
            "TEST2USDT".into(),
            "TESTUSDT".into(),
        ]);
        assert_eq!(NanoForest::global_generation(), gen_forests);
        tick(&mut core, &omni, 2_000);
        tick_sin_cache(&mut core_sin_cache, &omni, 2_000);
        let motor_slot0_b = core.forest_cache_motor[0]
            .as_ref()
            .and_then(|(f, _, _)| f.as_ref().map(Arc::clone))
            .expect("cache _MOTOR actualizada para TEST2USDT");
        let vol_slot0_b = core.forest_cache_vol[0]
            .as_ref()
            .and_then(|(f, _, _)| f.as_ref().map(Arc::clone))
            .expect("cache _VOL actualizada para TEST2USDT");
        assert!(!Arc::ptr_eq(&motor_slot0_a, &motor_slot0_b));
        assert!(!Arc::ptr_eq(&vol_slot0_a, &vol_slot0_b));
        assert!(arena.coins[0].ml_prob.load(Ordering::Relaxed) < 0.1);
        assert!((vol_slot0_b.init_value() - 0.75).abs() < 1e-6);
        assert_paridad_sin_cache(&arena, &arena_sin_cache, "TEST2USDT");

        quantum_arena::symbols::update_dynamic_universe(vec![
            "TEST3USDT".into(),
            "TEST2USDT".into(),
        ]);
        assert_eq!(NanoForest::global_generation(), gen_forests);
        tick(&mut core, &omni, 3_000);
        tick_sin_cache(&mut core_sin_cache, &omni, 3_000);
        assert_eq!(
            core.forest_cache_motor[0]
                .as_ref()
                .map(|(f, g, _)| (f.is_none(), *g)),
            Some((true, gen_forests))
        );
        assert_eq!(
            core.forest_cache_vol[0]
                .as_ref()
                .map(|(f, g, _)| (f.is_none(), *g)),
            Some((true, gen_forests))
        );
        assert_paridad_sin_cache(&arena, &arena_sin_cache, "TEST3USDT");
        assert_eq!(
            arena
                .registry
                .get_scoped_strict("TEST3USDT", "vol_forecast_pct")
                .unwrap()
                .to_bits(),
            0.0_f64.to_bits()
        );

        quantum_arena::symbols::update_dynamic_universe(vec![
            "TESTUSDT".into(),
            "TEST2USDT".into(),
        ]);
        assert_eq!(NanoForest::global_generation(), gen_forests);
        tick(&mut core, &omni, 4_000);
        tick_sin_cache(&mut core_sin_cache, &omni, 4_000);
        let motor_slot0_rec = core.forest_cache_motor[0]
            .as_ref()
            .and_then(|(f, _, _)| f.as_ref().map(Arc::clone))
            .expect("cache _MOTOR repoblada al volver a TESTUSDT");
        let vol_slot0_rec = core.forest_cache_vol[0]
            .as_ref()
            .and_then(|(f, _, _)| f.as_ref().map(Arc::clone))
            .expect("cache _VOL repoblada al volver a TESTUSDT");
        assert!(Arc::ptr_eq(&motor_slot0_a, &motor_slot0_rec));
        assert!(Arc::ptr_eq(&vol_slot0_a, &vol_slot0_rec));
        assert!(arena.coins[0].ml_prob.load(Ordering::Relaxed) > 0.9);
        assert!((vol_slot0_rec.init_value() - 0.25).abs() < 1e-6);
        assert_paridad_sin_cache(&arena, &arena_sin_cache, "TESTUSDT");
    }
}

#[cfg(test)]
mod tests_m5_h01 {
    //! M5-H01 — paridad del fitness de Darwin con el canónico
    //! (evolution-engine::fitness::compute). El core no puede importarlo
    //! (ciclo de deps), así que este módulo CLAVA el contrato: gate
    //! min_trades=30, clamp de dd∈[0,1], curva base growth − λ·dd².

    use super::fitness_compute;

    #[test]
    fn m5_h01_gate_min_trades() {
        // <30 cierres ⇒ INVIABLE aunque el crecimiento sea espectacular:
        // 1-2 trades de suerte no pueden liderar el leaderboard de Darwin.
        assert_eq!(fitness_compute(100.0, 200.0, 0.0, 0), f64::NEG_INFINITY);
        assert_eq!(fitness_compute(100.0, 200.0, 0.0, 29), f64::NEG_INFINITY);
        // Exactamente 30 ⇒ viable, y sin dd el fitness es el crecimiento log.
        let f = fitness_compute(100.0, 200.0, 0.0, 30);
        assert!((f - std::f64::consts::LN_2).abs() < 1e-12);
    }

    #[test]
    fn m5_h01_dd_clamp_y_lambda() {
        // Ancla λ=4·ln2: dd 50% con crecimiento 0 cuesta exactamente ln(2).
        let f = fitness_compute(100.0, 100.0, 0.5, 100);
        assert!((f + std::f64::consts::LN_2).abs() < 1e-12);
        // dd>100% se clampa a 1: el castigo no crece más allá del ancla.
        let f_clamped = fitness_compute(100.0, 100.0, 1.7, 100);
        let f_full = fitness_compute(100.0, 100.0, 1.0, 100);
        assert!((f_clamped - f_full).abs() < 1e-12);
        // Ruina / datos inválidos siguen siendo INVIABLE con trades de sobra.
        assert_eq!(fitness_compute(0.0, 100.0, 0.0, 100), f64::NEG_INFINITY);
        assert_eq!(fitness_compute(100.0, -1.0, 0.0, 100), f64::NEG_INFINITY);
    }
}

#[cfg(test)]
mod tests_d743_puertas_del_continuo {
    use super::*;
    use signal_engine::{SignalIntent, SignalType};
    use std::sync::Arc;

    fn intencion_larga() -> SignalIntent {
        SignalIntent {
            signal: SignalType::Long,
            confidence: 0.80,
            ..Default::default()
        }
    }

    /// D-743: las cuatro puertas valen para CUALQUIER lectura del espectro.
    /// Antes vivían sólo en el camino de la banda rápida y la lenta —que gana
    /// la arbitración siempre que τ dominante supera la media geométrica de la
    /// banda operativa— entraba sin pasar por ninguna.
    #[test]
    fn d743_una_intencion_no_viable_queda_plana_venga_de_donde_venga() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let core = GodEngineCore::new(Arc::clone(&arena));
        let i = intencion_larga();

        // 1. Mercado inviable (spread, ATR o enfriamiento).
        assert_eq!(
            core.puertas_del_continuo(0, i, false, 0.5, 0.60, 0.5, 0.0)
                .signal,
            SignalType::Flat
        );
        // 2. Consenso del tick en contra (invariante bayesiano D-472).
        assert_eq!(
            core.puertas_del_continuo(0, i, true, -0.20, 0.60, 0.5, 0.0)
                .signal,
            SignalType::Flat
        );
        // 3. El modelo la contradice con fuerza (< −0,80 bajo su base):
        //    F1-035 (Ola Ω201): Veto incondicional estricto por contradicción fuerte,
        //    incluso con estiramiento extremo del precio (eliminado bypass perverso de persecución).
        assert_eq!(
            core.puertas_del_continuo(0, i, true, 0.50, 0.05, 0.5, 0.0)
                .signal,
            SignalType::Flat
        );
        assert_eq!(
            core.puertas_del_continuo(0, i, true, 0.50, 0.05, 0.5, 3.0)
                .signal,
            SignalType::Flat
        );
        // 4. Flujo agregado en contra: veto duro.
        arena.coins[0].agg_buy_vol.store(1.0, Ordering::Relaxed);
        arena.coins[0].agg_sell_vol.store(99.0, Ordering::Relaxed);
        assert_eq!(
            core.puertas_del_continuo(0, i, true, 0.50, 0.60, 0.5, 0.0)
                .signal,
            SignalType::Flat
        );
        arena.coins[0].agg_buy_vol.store(50.0, Ordering::Relaxed);
        arena.coins[0].agg_sell_vol.store(50.0, Ordering::Relaxed);
        // 4b. Muro del libro en contra: veto duro.
        arena.coins[0].l2_bid_wall.store(1.0, Ordering::Relaxed);
        arena.coins[0].l2_ask_wall.store(99.0, Ordering::Relaxed);
        assert_eq!(
            core.puertas_del_continuo(0, i, true, 0.50, 0.60, 0.5, 0.0)
                .signal,
            SignalType::Flat
        );
    }

    /// F-009 / D-411 — la dirección del modelo se mide contra SU base. Con
    /// base 0,30 (etiquetado honesto), ml = 0,30 es neutral para un largo: ni
    /// veta ni penaliza. Una contradicción moderada (−0,60) sólo penaliza, con
    /// piso de convicción, en vez de aplanar la intención.
    #[test]
    fn f009_d411_modelo_relativo_a_su_base_y_penalizacion_blanda() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let core = GodEngineCore::new(Arc::clone(&arena));
        arena.coins[0].agg_buy_vol.store(50.0, Ordering::Relaxed);
        arena.coins[0].agg_sell_vol.store(50.0, Ordering::Relaxed);
        let i = intencion_larga();

        let neutral = core.puertas_del_continuo(0, i, true, 0.50, 0.30, 0.30, 0.0);
        assert_eq!(neutral.signal, SignalType::Long);
        assert!((neutral.confidence - i.confidence).abs() < 1e-12);

        // ml 0,20 con base 0,50 ⇒ dirección −0,60: penaliza, no veta.
        let blanda = core.puertas_del_continuo(0, i, true, 0.50, 0.20, 0.5, 0.0);
        assert_eq!(blanda.signal, SignalType::Long);
        assert!((blanda.confidence - i.confidence * 0.70).abs() < 1e-12);

        // Base fuera de (0,05, 0,95) no es base: se cae a 0,5.
        let degenerada = core.puertas_del_continuo(0, i, true, 0.50, 0.05, 0.99, 0.0);
        assert_eq!(degenerada.signal, SignalType::Flat);
    }

    /// Una intención que pasa las cuatro conserva su dirección, y el modelo a
    /// favor sólo puede modular la confianza dentro de [0, 0.99].
    #[test]
    fn d743_lo_que_pasa_las_puertas_conserva_direccion_y_confianza_acotada() {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let core = GodEngineCore::new(Arc::clone(&arena));
        arena.coins[0].agg_buy_vol.store(50.0, Ordering::Relaxed);
        arena.coins[0].agg_sell_vol.store(50.0, Ordering::Relaxed);
        let out = core.puertas_del_continuo(0, intencion_larga(), true, 0.50, 0.95, 0.5, 0.0);
        assert_eq!(out.signal, SignalType::Long);
        assert!(
            out.confidence > 0.80 && out.confidence <= 0.99,
            "{}",
            out.confidence
        );
    }
}

/// Tests de los defectos D-752 (confianzas literales por rama y freno del
/// bosque sin muestra) y D-756 (escalada de exigencia tras racha). Afirman la
/// propiedad que el código ANTERIOR violaba: un literal no aprende y una
/// exactitud sin `n` no es evidencia.
#[cfg(test)]
mod tests_d752_d756 {
    use super::*;
    use crate::diffusion::Z95;

    fn registro(n: u32, aciertos: u32) -> TasaAcierto {
        TasaAcierto { n, aciertos }
    }

    /// XLIV-9c — EL FRENO DEL BOSQUE SÓLO PUNTÚA CIERRES CON ETIQUETA DE BARRERA.
    #[test]
    fn xliv_el_bosque_se_puntua_con_la_etiqueta_de_barrera_del_entrenador() {
        assert_eq!(etiqueta_barrera(true, 1), Some(true), "largo por TP");
        assert_eq!(etiqueta_barrera(true, 2), Some(false), "largo por SL");
        assert_eq!(
            etiqueta_barrera(false, 1),
            Some(false),
            "corto por TP: tocó el SL del largo"
        );
        assert_eq!(etiqueta_barrera(false, 2), None, "corto por SL: ambiguo");
        // Trailing, forzado, zombi, flujo tóxico, decaimiento, cosecha: el
        // entrenador los descartaría como timeout.
        for rc in 3u8..=8 {
            assert_eq!(etiqueta_barrera(true, rc), None, "largo rc={rc}");
            assert_eq!(etiqueta_barrera(false, rc), None, "corto rc={rc}");
        }
    }

    /// XLIV-11 — LA EPIGENÉTICA APRENDE DEL RETORNO NETO.
    ///
    /// Un cierre con +3 pb brutos y 10 pb de comisiones pierde dinero. Con el
    /// bruto, el umbral epigenético BAJABA (gate más permisivo) y el sesgo de
    /// tamaño SUBÍA; con el neto, el umbral sube y el sesgo baja.
    #[test]
    fn xliv_la_epigenetica_aprende_del_retorno_neto() {
        let nocional = 100.0;
        let bruto = 0.0003;
        let neto_usd = bruto * nocional - 0.0010 * nocional;
        let neto = retorno_neto_pct(neto_usd, nocional).expect("nocional válido");
        assert!(
            neto < 0.0 && bruto > 0.0,
            "premisa: gana bruto, pierde neto"
        );

        // `CoinArena` no cabe en la pila de un hilo de test: arena propia.
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let (con_bruto, con_neto) = (&arena.coins[0], &arena.coins[1]);
        con_bruto.apply_spectral_epigenetic_feedback_with_time(bruto, 10_000, 30_000.0, 1);
        con_neto.apply_spectral_epigenetic_feedback_with_time(neto, 10_000, 30_000.0, 1);
        let umbral = |c: &quantum_arena::state::CoinArena| {
            c.epigenetic_threshold_modifier.load(Ordering::Relaxed)
        };
        let sesgo = |c: &quantum_arena::state::CoinArena| c.epigenetic_bias.load(Ordering::Relaxed);
        assert!(
            umbral(con_bruto) < 1.0,
            "premisa: el bruto relajaba el gate"
        );
        assert!(
            umbral(con_neto) > 1.0,
            "el neto endurece el gate: {}",
            umbral(con_neto)
        );
        assert!(sesgo(con_neto) < sesgo(con_bruto));
        assert!(!con_neto.last_close_was_win.load(Ordering::Relaxed));

        assert_eq!(retorno_neto_pct(1.0, 0.0), None);
        assert_eq!(retorno_neto_pct(f64::NAN, 10.0), None);
    }

    /// XLIV-10 — NINGÚN SUELO POSTERIOR A LAS PUERTAS FABRICA CONFIANZA.
    #[test]
    fn xliv_la_fusion_y_la_modulacion_no_fabrican_confianza() {
        // Dos bandas con desventaja demostrada (cota sup. de Wilson 0,40):
        // antes 0,55; ahora la mayor de las dos, que el gate rechaza.
        assert_eq!(confianza_superpuesta(0.40, 0.40), 0.40);
        let vieja = (0.40_f64.max(0.40) + 0.10 * 0.40).clamp(0.55, 0.96);
        assert_eq!(vieja, 0.55, "premisa: el suelo viejo fabricaba 0,55");
        // Dos «no ventaja» no suman ventaja.
        assert!(confianza_superpuesta(0.49, 0.49) <= 0.5);
        // Con evidencia en ambas, el refuerzo de siempre (techo 0,96).
        let (a, b) = (0.70_f64, 0.60_f64);
        assert!((confianza_superpuesta(a, b) - (0.70 + 0.10 * 0.60)).abs() < 1e-12);
        assert_eq!(confianza_superpuesta(0.95, 0.90), 0.96);
        // Simétrica.
        assert_eq!(
            confianza_superpuesta(0.3, 0.8),
            confianza_superpuesta(0.8, 0.3)
        );

        // El freno del bosque recorta 0,70 → 0,35; un multiplicador neutro
        // ya no la devuelve a 0,45.
        let frenada = 0.70 * 0.5;
        assert_eq!(confianza_modulada(frenada, 1.0), frenada);
        assert_eq!(
            (frenada * 1.0_f64).clamp(0.45, 0.98),
            0.45,
            "premisa: el suelo viejo"
        );
        assert_eq!(confianza_modulada(0.9, 1.35), 0.98);
        assert_eq!(confianza_modulada(0.5, -1.0), 0.0);
    }

    /// XLIV-9 — EL BOSQUE SE PUNTÚA CON LA DIRECCIÓN DEL MERCADO.
    ///
    /// Un largo cuyo mid sube 3 pb y cierra en pérdida neta por 10 pb de
    /// comisiones: el mercado SUBIÓ. La regla anterior (`is_long == is_win`)
    /// lo contaba como bajada y daba por acertado el voto bajista del bosque.
    #[test]
    fn xliv_la_direccion_realizada_es_la_del_mid_no_la_del_pnl_neto() {
        let (sube_bruto, pnl_neto) = (0.0003_f64, 0.0003 - 0.0010);
        assert!(pnl_neto < 0.0, "premisa: pérdida neta");
        let (is_long, is_win) = (true, pnl_neto > 0.0);
        let subio_viejo = is_long == is_win;
        assert!(!subio_viejo, "la regla vieja decía «bajó»");
        assert_eq!(direccion_realizada(true, sube_bruto), Some(true));
        // Corto con el mid bajando: pnl_pct positivo ⇒ bajó.
        assert_eq!(direccion_realizada(false, 0.0003), Some(false));
        // Corto con el mid subiendo: pnl_pct negativo ⇒ subió.
        assert_eq!(direccion_realizada(false, -0.0003), Some(true));
        // Sin movimiento, o dato inválido, no se puntúa.
        assert_eq!(direccion_realizada(true, 0.0), None);
        assert_eq!(direccion_realizada(true, f64::NAN), None);

        // Consecuencia en el registro: un bosque que siempre vota «baja»
        // frente a largos marginales (suben menos que las comisiones) ya no
        // acumula aciertos ficticios.
        let mut r = TasaAcierto::default();
        for _ in 0..200 {
            if let Some(subio) = direccion_realizada(true, sube_bruto) {
                // Voto del bosque: «baja» (predijo_subida = false).
                r.observar(!subio);
            }
        }
        let (_, hi) = r.intervalo(Z95);
        assert!(
            hi < 0.5,
            "el voto bajista fue siempre erróneo: cota sup {hi}"
        );
    }

    /// D-752 — CON TRES DATOS NO HAY CERTEZA.
    ///
    /// Es la razón de usar Wilson y no Wald: con 3 aciertos de 3, el intervalo
    /// normal degenera en [1, 1] («certeza» con tres observaciones) y el motor
    /// dimensionaría al máximo. Wilson devuelve un intervalo que todavía
    /// contiene la moneda al aire, así que la rama NO puede declarar ventaja.
    #[test]
    fn d752_wilson_no_declara_certeza_con_tres_datos() {
        let r = registro(3, 3);
        let (lo, hi) = r.intervalo(Z95);
        assert!(
            lo < 0.5 && hi > 0.5,
            "3/3 no puede excluir el azar: [{lo}, {hi}]"
        );
        assert!(!r.mejor_que_el_azar(Z95));

        // Sin muestra: ignorancia completa, no optimismo.
        let (lo0, hi0) = registro(0, 0).intervalo(Z95);
        assert_eq!((lo0, hi0), (0.0, 1.0));

        // Con muestra suficiente, la MISMA proporción sí excluye el azar.
        let r2 = registro(300, 300);
        assert!(r2.mejor_que_el_azar(Z95), "300/300 debe excluir el azar");
    }

    /// D-752 — UNA RAMA QUE DEMUESTRA PERDER NO PUEDE SEGUIR DECLARANDO 0,72.
    ///
    /// QUÉ ESTABA MAL: las ramas de acción de precio emitían 0,72 / 0,68 /
    /// 0,65 FIJOS, y aguas abajo esa cifra se trata como una PROBABILIDAD (la
    /// come el escalado de Platt que alimenta el Kelly y se compara contra el
    /// gen `min_confidence_btc`). El motor podía perder mil veces con la misma
    /// rama y ésta seguiría pidiendo el mismo tamaño de posición.
    ///
    /// QUÉ GARANTIZA ESTE TEST: los tres estados de `conviccion_de_rama` son
    /// los que la muestra permite, y ninguno de ellos es un literal.
    #[test]
    fn d752_la_conviccion_de_rama_sale_de_su_propio_historial() {
        let piso = 0.58; // convicción por magnitud del disparo

        // 1) Sin evidencia: manda la magnitud medida del disparo, no un literal.
        assert_eq!(conviccion_de_rama(&registro(0, 0), piso), piso);
        assert_eq!(conviccion_de_rama(&registro(5, 3), piso), piso);

        // 2) Ventaja DEMOSTRADA: la convicción es la cota que la muestra
        //    garantiza, no la media optimista.
        let ganadora = registro(400, 280); // 70 % con n grande
        let c_gana = conviccion_de_rama(&ganadora, piso);
        let (lo, _) = ganadora.intervalo(Z95);
        assert_eq!(c_gana, lo);
        assert!(c_gana > 0.5 && c_gana < 0.70, "cota {c_gana} vs media 0,70");

        // 3) Desventaja DEMOSTRADA: la convicción es 0 (CL-75), y ningún
        //    multiplicador posterior la devuelve sobre el gate. ESTE es el
        //    caso que el literal 0,72 hacía imposible.
        let perdedora = registro(400, 120); // 30 % con n grande
        let c_pierde = conviccion_de_rama(&perdedora, piso);
        assert!(
            c_pierde < 0.5,
            "una rama que pierde el 70 % de las veces declaró {c_pierde}"
        );
        assert!(
            c_pierde < 0.72 && c_pierde < piso,
            "la evidencia adversa debe mandar sobre la magnitud del disparo"
        );

        // Monotonía: más aciertos con la misma n ⇒ más convicción.
        let a = conviccion_de_rama(&registro(400, 240), piso);
        let b = conviccion_de_rama(&registro(400, 300), piso);
        assert!(
            a < b,
            "la convicción no es monótona en la tasa medida: {a} / {b}"
        );
    }

    /// Ola Ω13 (G0-3 [MED]) — RAMAS 13 Y 15 SIN SUELOS LITERALES DUROS.
    ///
    /// QUÉ GARANTIZA:
    /// 1. `confluencia_resonante` ya no impone un suelo literal hardcodeado de 0.58.
    ///    La confianza se origina suavemente en la cota neutral Bayesiana 0.50 y modula
    ///    continuamente según la coherencia armónica y la persistencia de Hurst.
    /// 2. Ambas ramas (13 y 15) conectan con `conviccion_de_rama`, permitiendo que
    ///    la evidencia empírica observada por sus cierres gobierne la dimensión de la
    ///    confianza, cerrando el bucle adaptativo de D-752.
    /// 3. `sig_conf` es monótona, C¹ suave y acotada en [0.51, 0.90].
    #[test]
    fn omega13_g0_3_ramas_13_15_conviccion_continua_sin_suelo_literal() {
        // 1. confluencia_resonante en el umbral no clava 0.58
        let res_long = confluencia_resonante(0.40, 0.50, 0.15, 0.10, 0.0);
        assert!(res_long.is_some());
        let (is_long, conf_base) = res_long.unwrap();
        assert!(is_long);
        // Base = 0.50 + 0.15 * 0.35 = 0.5525 (menor que el viejo suelo 0.58)
        assert!(
            conf_base < 0.58,
            "conf_base {conf_base} debería ser continuo y menor que 0.58 cuando la coherencia es moderada"
        );
        assert!(
            conf_base >= 0.50,
            "conf_base {conf_base} no debe ser inferior a la probabilidad neutral 0.50"
        );

        // 2. Modulación continua por coherencia y Hurst
        let res_alta_coherencia = confluencia_resonante(0.40, 0.60, 0.40, 0.10, 0.0).unwrap();
        assert!(
            res_alta_coherencia.1 > conf_base,
            "Mayor coherencia y Hurst deben incrementar monótonamente la convicción"
        );

        // 3. conviccion_de_rama gobierna las ramas 13 y 15
        let reg_vacio = registro(0, 0);
        let reg_ganador = registro(300, 240); // 80% acierto
        let reg_perdedor = registro(300, 60); // 20% acierto

        // Ante rama joven / sin datos, manda la magnitud física continua del disparo
        assert_eq!(conviccion_de_rama(&reg_vacio, conf_base), conf_base);

        // Ante rama probadamente ganadora, la convicción asciende a la cota de Wilson
        let (lo_gana, _) = reg_ganador.intervalo(Z95);
        assert_eq!(conviccion_de_rama(&reg_ganador, conf_base), lo_gana);
        assert!(lo_gana > conf_base);

        // Ante rama probadamente perdedora (cota superior bajo ½), la
        // convicción es 0 desde CL-75 (F3.3-02): antes era esa cota superior,
        // y la modulación posterior podía reinflarla sobre el gate.
        let (_, hi_pierde) = reg_perdedor.intervalo(Z95);
        assert!(
            hi_pierde < 0.50,
            "Rama perdedora debe descender por debajo de 0.50 (dio {hi_pierde})"
        );
        assert_eq!(conviccion_de_rama(&reg_perdedor, conf_base), 0.0);

        // 4. sig_conf (F1-036: piso en 0.50 exacto ante score 0.0)
        assert_eq!(sig_conf(0.0), 0.50);
        assert!(sig_conf(0.50) > 0.50);
        assert!(sig_conf(1.0) <= 0.90);
    }

    /// D-752 — EL FRENO DEL BOSQUE EXIGE TAMAÑO DE MUESTRA.
    ///
    /// QUÉ ESTABA MAL: se armaba con `forest6_acc > 0,55`, una cifra que el
    /// daemon publica SIN `n`. 9 aciertos de 16 dan 0,5625 —indistinguible de
    /// una moneda al aire— y aun así recortaban un 20 % la confianza, es decir
    /// el tamaño de la posición.
    ///
    /// QUÉ GARANTIZA ESTE TEST: con esa misma muestra el freno NO se arma, y
    /// el recorte derivado `2·(1−c)` reproduce el ×0,8 antiguo exactamente
    /// cuando el bosque demuestra el 60 % que aquel literal presuponía.
    #[test]
    fn d752_el_freno_del_bosque_exige_evidencia_no_una_exactitud_suelta() {
        // 9/16 = 0,5625 > 0,55: el criterio viejo frenaba. El nuevo, no.
        let flojo = registro(16, 9);
        assert!(9.0 / 16.0 > 0.55, "premisa del test");
        assert!(
            !flojo.mejor_que_el_azar(Z95),
            "9 de 16 no distinguen al bosque de una moneda al aire"
        );

        // Con muestra que sí demuestra ventaja, el freno se arma y su
        // intensidad sale de la propia cota.
        let solido = registro(2_000, 1_240); // 62 % con n grande
        let (c, _) = solido.intervalo(Z95);
        assert!(c > 0.5, "62 % con n=2000 debe excluir el azar");
        let recorte = (2.0 * (1.0 - c)).clamp(0.0, 1.0);
        assert!(recorte < 1.0 && recorte > 0.0, "recorte {recorte}");

        // Identidad de calibración: c = 0,60 reproduce el ×0,8 y los umbrales
        // de desacuerdo 0,40 / 0,60 que estaban escritos a mano — eran el caso
        // particular de un bosque con 60 % de acierto DEMOSTRADO.
        let c60 = 0.60_f64;
        assert!(((2.0 * (1.0 - c60)) - 0.8).abs() < 1e-12);
        assert!(((1.0 - c60) - 0.40).abs() < 1e-12);
    }

    /// D-752 — EL CANAL DE ATRIBUCIÓN Y EL REGISTRO TIENEN QUE CUADRAR.
    ///
    /// La convicción de una rama sólo puede salir de su historial si la
    /// etiqueta que viaja en `SignalIntent::volume_flow_rate` cae dentro del
    /// registro que el cierre actualiza. Si alguien añade una rama con una
    /// etiqueta fuera de rango, la apertura no se anota, el cierre no enseña
    /// nada y esa rama vuelve en silencio a dimensionar con un número fijo —
    /// exactamente el defecto que D-752 corrige. Este test fija el contrato.
    #[test]
    fn d752_todas_las_etiquetas_de_rama_caben_en_el_registro() {
        // Camino principal: etiquetas 1..=14 escritas como literales en los
        // `SignalIntent` de las ramas de régimen.
        for etiqueta in 1..=14usize {
            assert!(
                etiqueta < N_RAMAS,
                "la etiqueta {etiqueta} del camino principal no cabe en el registro"
            );
        }
        // Ramas de respaldo: constantes nombradas.
        for etiqueta in [
            RAMA_ML_RECENTRADO,
            RAMA_ESPECTRO_DIRECTO,
            RAMA_TENDENCIA_PERSISTENTE,
            RAMA_REVERSION_ANTIPERSISTENTE,
            RAMA_MOMENTO_SIN_REGIMEN,
        ] {
            assert!(etiqueta.is_finite() && etiqueta >= 0.0, "{etiqueta}");
            assert!(
                (etiqueta as usize) < N_RAMAS,
                "la etiqueta de respaldo {etiqueta} no cabe en el registro"
            );
            // La conversión f64 → usize del canal de atribución debe ser
            // exacta: una etiqueta con parte decimal se anotaría en la casilla
            // equivocada y una rama aprendería del resultado de otra.
            assert_eq!(etiqueta, (etiqueta as usize) as f64, "etiqueta no entera");
        }
        // Y no colisionan con las del camino principal.
        assert!(RAMA_ML_RECENTRADO as usize > 14);
    }

    /// H0-2 (RONDA 3) — LA FUSIÓN CONSTRUCTIVA NO HAMBREA A LAS RAMAS BAJAS.
    ///
    /// `volume_flow_rate` es el canal de atribución (D-752): la etiqueta del
    /// candidato fusionado decide qué `TasaAcierto` aprende del cierre. El
    /// `max()` viejo acreditaba SIEMPRE al índice mayor — una rama 2 del
    /// camino principal fusionada con un respaldo 20-24 perdía su evidencia
    /// aunque fuese ella la que transportaba toda la convicción, y su cota
    /// de Wilson nunca acumulaba muestra. Este test fija la atribución
    /// honesta: la rama con mayor `confidence` en la fusión.
    #[test]
    fn h0_2_la_fusion_constructiva_acredita_a_la_rama_con_conviccion() {
        // La rama 2 (camino principal) tiene TODA la convicción; el respaldo
        // 22 apenas la respalda. La evidencia del cierre es de la 2.
        assert_eq!(
            etiqueta_fusion_constructiva(0.80, 2.0, 0.52, RAMA_REVERSION_ANTIPERSISTENTE),
            2.0,
            "la rama con la convicción transporta la evidencia, no el índice mayor"
        );
        // Simétrico: el respaldo con mayor convicción gana legítimamente —
        // el fix no sesga contra los respaldos, sólo contra el índice.
        assert_eq!(
            etiqueta_fusion_constructiva(0.55, 2.0, 0.85, RAMA_REVERSION_ANTIPERSISTENTE),
            RAMA_REVERSION_ANTIPERSISTENTE
        );
        // Empate EXACTO → fast (determinista, documentado en el contrato).
        assert_eq!(etiqueta_fusion_constructiva(0.70, 3.0, 0.70, 13.0), 3.0);
        // Contraste con el defecto: el max() viejo habría dado 22.0 y 13.0
        // en los dos primeros casos SIN importar la convicción.
        assert!(
            (2.0f64.max(RAMA_REVERSION_ANTIPERSISTENTE) - RAMA_REVERSION_ANTIPERSISTENTE).abs()
                < 1e-12,
            "sanity: el max() viejo sí elegía al respaldo — el defecto era real"
        );
    }

    /// D-756 — LA EXIGENCIA TRAS RACHA ESCALA Y NUNCA RELAJA.
    ///
    /// QUÉ ESTABA MAL: `min_obi_trend.max(0,22)`. Con un umbral vigente ya
    /// mayor que 0,22 el «endurecimiento» no hacía NADA, y una tercera, cuarta
    /// o décima pérdida consecutiva tampoco cambiaba nada: el escalón era
    /// único y literal.
    ///
    /// QUÉ GARANTIZA ESTE TEST: la misma escalera binaria del enfriamiento
    /// (D-754), monótona y con techo en 1, que es lo que |OBI| puede valer por
    /// construcción.
    #[test]
    fn d756_la_exigencia_tras_racha_escala_y_nunca_relaja() {
        let umbral = 0.30_f64;

        // Sin racha (0 y 1): la exigencia es la del umbral vigente.
        assert_eq!(exigencia_tras_racha(umbral, 0), umbral);
        assert_eq!(exigencia_tras_racha(umbral, 1), umbral);

        // A partir de la segunda pérdida, cada una DUPLICA.
        assert!((exigencia_tras_racha(umbral, 2) - 0.60).abs() < 1e-12);
        assert!((exigencia_tras_racha(umbral, 3) - 1.0).abs() < 1e-12); // 1,20 → techo

        // ESTA es la propiedad que el `.max(0,22)` viejo violaba: con un
        // umbral vigente de 0,30 daba 0,30 para CUALQUIER racha.
        assert!(
            exigencia_tras_racha(umbral, 5) > exigencia_tras_racha(umbral, 2),
            "una racha más larga debe exigir más, no lo mismo"
        );

        // Monotonía general y no-relajación, con un umbral pequeño.
        let pequeno = 0.05_f64;
        let mut anterior = exigencia_tras_racha(pequeno, 0);
        for racha in 1..=12u32 {
            let actual = exigencia_tras_racha(pequeno, racha);
            assert!(
                actual >= anterior,
                "la exigencia RELAJÓ en la racha {racha}: {anterior} → {actual}"
            );
            assert!(actual <= 1.0, "|OBI| no puede exigir más de 1: {actual}");
            anterior = actual;
        }
        assert!(
            (anterior - 1.0).abs() < 1e-12,
            "debe saturar en el techo físico"
        );

        // Un umbral no finito no se inventa: se propaga tal cual.
        assert!(exigencia_tras_racha(f64::NAN, 4).is_nan());
    }
}

#[cfg(test)]
mod w1_bocpd_tests {
    use super::W1ChangepointObserver;

    /// Falsación: W₁ bajo y constante → p_transition ≈ hazard (1%) —
    /// el reposo no fabrica transiciones.
    #[test]
    fn xliii_a_reposo_no_fabrica_transiciones() {
        let mut obs = W1ChangepointObserver::new();
        let mut last = None;
        for _ in 0..200 {
            last = obs.observe(0.02);
        }
        let p = last.expect("calentado");
        assert!(p < 0.05, "reposo dio p_transition={p}");
    }

    /// Falsación: salto brusco SOSTENIDO de W₁ → p_transition > 0.5 —
    /// la reestructuración masiva se detecta en cuanto llega.
    #[test]
    fn xliii_a_salto_sostenido_se_detecta() {
        let mut obs = W1ChangepointObserver::new();
        for _ in 0..100 {
            obs.observe(0.02);
        }
        // régimen roto: transporte de 2 ejes-log sostenido
        let p = obs.observe(2.0).expect("calentado");
        assert!(p > 0.5, "salto sostenido dio p_transition={p}");
    }

    /// Ola XLIV — un W₁ estacionario pero RUIDOSO no es un cambio de régimen.
    /// Con la media de segmento encogida por la evidencia y las densidades sin
    /// su 1/σ, W₁ ~ N(1, 0,25) daba p_transition ≈ 0,40 de media.
    #[test]
    fn xliv_w1_estacionario_ruidoso_no_es_transicion() {
        let mut obs = W1ChangepointObserver::new();
        // Generador determinista (LCG) + Box–Muller.
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut u = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (mut suma, mut n, mut altos) = (0.0, 0usize, 0usize);
        for i in 0..2_000 {
            let z = (-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos();
            let w1 = (1.0 + 0.25 * z).max(0.0);
            if let Some(p) = obs.observe(w1) {
                if i >= 200 {
                    suma += p;
                    n += 1;
                    if p > 0.3 {
                        altos += 1;
                    }
                }
            }
        }
        let media = suma / n as f64;
        assert!(
            media < 0.05,
            "p_transition media en reposo ruidoso = {media}"
        );
        assert!(
            (altos as f64) / (n as f64) < 0.02,
            "{altos}/{n} observaciones con p > 0,3"
        );
        // Y el nivel sigue detectándose: un salto sostenido a W₁ = 3 dispara.
        let p = obs.observe(3.0).expect("calentado");
        assert!(p > 0.5, "salto tras reposo ruidoso dio {p}");
    }

    /// Ola XLIV — un mismo evento publicado dos veces (process_event y
    /// process_tick_dual) cuenta como UNA observación.
    #[test]
    fn xliv_un_evento_una_observacion() {
        let mut a = W1ChangepointObserver::new();
        let mut b = W1ChangepointObserver::new();
        for t in 0..50u64 {
            let w1 = 0.1 + (t % 5) as f64 * 0.05;
            a.observe_at(t, w1);
            b.observe_at(t, w1);
            b.observe_at(t, w1);
        }
        assert_eq!(a.transition_probability(), b.transition_probability());
        assert_eq!(a.n_obs, b.n_obs);
    }

    /// Contorno: <8 observaciones → None (no se afirma cambio en frío).
    #[test]
    fn xliii_a_frio_no_afirma() {
        let mut obs = W1ChangepointObserver::new();
        assert!(obs.observe(5.0).is_none());
        assert!(obs.transition_probability().is_none());
    }

    #[test]
    fn posterior_mass_is_conserved_past_the_run_length_capacity() {
        let mut obs = W1ChangepointObserver::new();
        for t in 0..2048 {
            let x = if t % 257 == 256 { 40.0 } else { 0.2 };
            obs.observe(x);
            let mass: f64 = obs.run_length_posterior.iter().sum();
            assert!((mass - 1.0).abs() < 1e-12, "t={t}: mass={mass}");
            assert!(
                obs.run_length_posterior
                    .iter()
                    .all(|p| p.is_finite() && *p >= 0.0)
            );
            assert!(obs.segment_mean.iter().all(|m| m.is_finite()));
        }
    }
}

#[cfg(test)]
mod tests_qo_598 {
    //! QO-598 (revisión cruzada CL) — el modulador XLV·G consume el slot
    //! POR MONEDA `c{id}:hawkes_contagion_net_role` (set_for_coin del
    //! publicador de contagio, el MISMO que lee correlation_guard). La
    //! lectura scoped `{SYM}_…`/global del cable original jamás encuentra
    //! ese slot: el modulador nació muerto (siempre factor 1).

    #[test]
    fn qo_598_el_slot_del_publicador_es_de_moneda_no_scoped() {
        let registry = omniscient_registry::OmniscientRegistry::new();
        // El publicador (contagion_publisher) escribe por coin_id…
        registry.set_for_coin(0, "hawkes_contagion_net_role", -8.0);
        // …y el cable original (get_scoped_value_or con el símbolo) NO lo
        // encuentra: el testigo del defecto.
        assert_eq!(
            registry.get_scoped_value_or("BTCUSDT", "hawkes_contagion_net_role", 0.0),
            0.0,
            "la lectura scoped no ve el slot de moneda — por eso el modulador estaba muerto"
        );
        // El consumidor corregido (y el de correlation_guard) SÍ lo lee.
        assert_eq!(
            registry.get_for_coin_or(0, "hawkes_contagion_net_role", 0.0),
            -8.0
        );
        // Y el contrato de fuente: el call site del modulador usa la lectura
        // de moneda con la clave del publicador.
        let src: String = include_str!("lib.rs").split_whitespace().collect();
        assert!(
            src.contains("regr_co!(self,coin_id,\"hawkes_contagion_net_role\",0.0)"),
            "el modulador XLV·G debe leer el slot de moneda del publicador"
        );
    }
}

#[cfg(test)]
mod tests_qo_586 {
    //! QO-586 — PUERTA DE BANDA OPERABLE en `puertas_del_continuo`
    //! (D-743: UNA puerta para las dos lecturas del espectro). Contrato:
    //! una lectura cuya τ no paga la fricción del roundtrip —la misma que
    //! el gate rechazaría con REJ_TP_SL_FLOOR, el rechazo dominante del
    //! embudo— queda plana ANTES de competir en la arbitración espectral;
    //! una τ que SÍ la paga atraviesa intacta. Sin la puerta, el τ doomed
    //! puede ganar la selección por densidad de energía (matando la orden
    //! completa de una banda operable) o interferir destructivamente.
    //! La sonda repite el cálculo del gate con la MISMA función pura:
    //! paridad por construcción, física viva del régimen, no veto fijo.

    use super::*;
    use std::sync::atomic::Ordering;

    fn arena_en_regimen(atr_pct: f64) -> std::sync::Arc<quantum_arena::GlobalArena> {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        arena.config.live_taker_fee.store(0.0004, Ordering::Relaxed);
        arena
            .config
            .base_slippage_floor
            .store(0.0001, Ordering::Relaxed);
        arena
            .config
            .latency_penalty_ms
            .store(50.0, Ordering::Relaxed);
        arena.config.sl_atr_mult_btc.store(2.0, Ordering::Relaxed);
        arena.config.tp_rr_ratio_btc.store(2.0, Ordering::Relaxed);
        let coin = &arena.coins[0];
        coin.current_price.store(100.0, Ordering::Relaxed);
        coin.current_atr.store(100.0 * atr_pct, Ordering::Relaxed);
        coin.hurst_exponent.store(0.5, Ordering::Relaxed);
        arena
    }

    fn intencion(tau_ms: u64) -> SignalIntent {
        SignalIntent {
            signal: SignalType::Long,
            confidence: 0.70,
            expected_duration_ms: tau_ms,
            ..SignalIntent::default()
        }
    }

    fn puertas_de(core: &GodEngineCore, tau_ms: u64) -> SignalIntent {
        // Entradas neutras: bayesiano y ML no opinan (score>0 en largo,
        // ml_prob = base), CVD 0/0 y muros 0/0 no vetan. Lo único que
        // decide aquí es la puerta de banda operable.
        core.puertas_del_continuo(0, intencion(tau_ms), true, 0.5, 0.5, 0.5, 0.0)
    }

    #[test]
    fn qo_586_la_sonda_sigue_el_regimen_no_es_veto_fijo() {
        let calma = arena_en_regimen(0.00001);
        let core_calma = GodEngineCore::new(Arc::clone(&calma));
        assert!(
            !core_calma.banda_paga_friccion(0, 30_000.0),
            "calma extrema (1 pb de ATR): σ(30 s)·k no paga la fricción"
        );
        let volatil = arena_en_regimen(0.10);
        let core_volatil = GodEngineCore::new(Arc::clone(&volatil));
        assert!(
            core_volatil.banda_paga_friccion(0, 30_000.0),
            "ATR del 10 %: la MISMA τ paga la fricción con holgura"
        );
    }

    #[test]
    fn qo_586_puerta_aplasta_tau_inoperable_y_deja_pasar_la_operable() {
        let calma = arena_en_regimen(0.00001);
        let core = GodEngineCore::new(Arc::clone(&calma));

        let aplastada = puertas_de(&core, 30_000);
        assert_eq!(
            aplastada.signal,
            SignalType::Flat,
            "la lectura con τ inoperable muere antes de competir"
        );
        assert_eq!(
            calma
                .registry
                .get_for_coin_or(0, "qo_586_tau_inoperable", -1.0),
            30_000.0,
            "el τ aplastado queda telemetrizado por moneda para el forense"
        );

        let volatil = arena_en_regimen(0.10);
        let core_vol = GodEngineCore::new(Arc::clone(&volatil));
        let viva = puertas_de(&core_vol, 30_000);
        assert_eq!(viva.signal, SignalType::Long);
        assert!(
            (viva.confidence - 0.70).abs() < 1e-12,
            "la τ operable atraviesa SIN penalización (ML neutral)"
        );
        assert_eq!(
            volatil
                .registry
                .get_for_coin_or(0, "qo_586_tau_inoperable", -1.0),
            -1.0,
            "la telemetría sólo registra τ inoperables: la banda viva no toca el registro"
        );
    }

    #[test]
    fn qo_586_tau_cero_se_remite_al_gate() {
        // `horizon_tau_ms_coin` resuelve τ por dominant_tau_ms cuando la
        // intención no trae duración: la puerta NO decide en ese caso.
        let calma = arena_en_regimen(0.00001);
        let core = GodEngineCore::new(Arc::clone(&calma));
        let remitida = puertas_de(&core, 0);
        assert_eq!(remitida.signal, SignalType::Long);
        assert!(
            (remitida.confidence - 0.70).abs() < 1e-12,
            "τ=0 atraviesa sin tocar confianza: la resolverá el gate"
        );
    }
}

#[cfg(test)]
mod tests_qo_593 {
    use super::*;

    /// #593 — UMBRAL DEL CONSEJO. La unificación cierra el hueco
    /// [0.60, 0.80): un par same-direction a |Δlnτ| = ln(2) ≈ 0.693 (τ
    /// 30 s vs 60 s — el caso exacto del hueco) YA NO co-despacha: el
    /// umbral same-direction (0.80) supera 0.693, así que la fusión
    /// arbitra a un candidato en vez de despachar uno que el slot
    /// mataría como colisión (qo_589 prueba esa colisión).
    #[test]
    fn qo_593_umbral_del_consejo_unifica_el_hueco() {
        assert_eq!(
            umbral_codespacho_armonico(true),
            0.80,
            "same-direction: la distancia del slot, no menos"
        );
        assert_eq!(
            umbral_codespacho_armonico(false),
            0.60,
            "opuestas: despacho concurrente D-431 íntegro para coberturas"
        );
        // El caso exacto del hueco (30 s vs 60 s) queda FUERA del
        // co-despacho same-direction:
        let hueco = (60_000.0f64 / 30_000.0).ln();
        assert!(
            (0.60..0.80).contains(&hueco),
            "el caso de prueba debe estar en [0.60, 0.80): {hueco}"
        );
        assert!(
            hueco < umbral_codespacho_armonico(true),
            "el hueco ya no co-despacha same-direction"
        );
        assert!(
            hueco >= umbral_codespacho_armonico(false),
            "el mismo par en direcciones opuestas SÍ co-despacha (cobertura)"
        );
    }
}

#[cfg(test)]
mod tests_qo_592 {
    use super::*;

    #[test]
    fn qo_592_referencia_de_regimen_cadencia_y_frio() {
        // Frío: sin ancla ⇒ sin previa, elapsed neutro, ancla nueva.
        assert_eq!(referencia_de_regimen(0, 0, 1_000), (None, 1.0, true));

        // Ancla fresca (<60 s): previa presente, elapsed real, NO renueva.
        let bits = (0.5f64).to_bits();
        let (prev, elapsed, actualizar) = referencia_de_regimen(bits, 60_000, 90_000);
        assert_eq!(prev, Some(0.5));
        assert!((elapsed - 30_000.0).abs() < 1e-9);
        assert!(
            !actualizar,
            "renovar el ancla antes de la cadencia mataría la ventana de medición"
        );

        // Ancla vencida (>=60 s): se renueva.
        let (_, _, actualizar2) = referencia_de_regimen(bits, 60_000, 120_001);
        assert!(actualizar2);

        // Reloj retrocedido (now < prev_ts): elapsed clamp 1 ms, no renueva.
        let (prev3, elapsed3, act3) = referencia_de_regimen(bits, 120_000, 119_999);
        assert_eq!(prev3, Some(0.5));
        assert_eq!(elapsed3, 1.0);
        assert!(!act3);
    }

    #[test]
    fn qo_592_la_deriva_viva_alimenta_el_crash_flux() {
        // Contrato del arreglo: con previa y deriva hacia lo rápido, el
        // término de aceleración YA no está congelado. τ* migra 45s→30s en
        // 60 s ⇒ per_hour = ln(30/45) ≈ −0.405 ⇒ accel_fast ≈ 0.405 (antes
        // era SIEMPRE 0 con prev=None).
        use quantum_arena::spectral_regime::SpectralRegimeField;
        let mut spec = quantum_arena::temporal_spectrum::TemporalSpectrum::new();
        // Precio con movimiento real: un espectro plano tiene energía total
        // 0 y el guard de campo frío pone crash_flux=0 (guard honesto que
        // este fixture debe respetar).
        for t in 0..200u64 {
            let p = 100.0 + 0.5 * ((t % 10) as f64);
            spec.update(p, 1_000 + t * 1_000);
        }
        // La previa está anclada al τ* REAL del espectro +1 e-fold: migrar a
        // cur = τ*/e en 60 s ⇒ per_hour = −60·(3.6e6/6e4 escalado)… en todo
        // caso fuertemente negativo, sin depender del ancla por defecto.
        let cur_ln = spec.spectral_field(true).resonant_tau_ms.max(1e-6).ln();
        let campo = SpectralRegimeField::from_spectrum(&spec, Some(cur_ln + 1.0), 60_000.0);
        assert!(
            campo.dominant_drift < 0.0,
            "migración hacia escalas rápidas ⇒ deriva negativa, obtuve {}",
            campo.dominant_drift
        );
        assert!(
            campo.crash_flux > 0.0,
            "la aceleración rápida debe empujar el crash_flux, obtuve {}",
            campo.crash_flux
        );
        // Y con prev=None (el comportamiento viejo) la deriva era 0:
        let campo_frio = SpectralRegimeField::from_spectrum(&spec, None, 1.0);
        assert_eq!(campo_frio.dominant_drift, 0.0);
    }
    /// #654 — la distribución EWMA de D₀ converge: media ≈ valor constante,
    /// sd → 0; con dos valores alternantes, media ≈ promedio y sd refleja
    /// la dispersión. La semilla del primer valor no inventa dispersión.
    #[test]
    fn qo_654_d0_distribucion_ewma() {
        let media = |a: f64, x: f64| a + (x - a) / 64.0;
        // Constante 0.8: la media converge y la varianza decae a 0.
        let mut m = 0.8;
        let mut q = 0.8 * 0.8;
        for _ in 0..500 {
            m = media(m, 0.8);
            q = q + (0.8 * 0.8 - q) / 64.0;
        }
        let var = (q - m * m).max(0.0);
        assert!(var < 1e-9, "constante ⇒ varianza 0: {var}");
        // Alternante 0.6/1.0: la media tiende a 0.8, la sd a ~0.2.
        let mut m2 = 0.6;
        let mut q2 = 0.6 * 0.6;
        for i in 0..2000 {
            let x = if i % 2 == 0 { 1.0 } else { 0.6 };
            m2 = media(m2, x);
            q2 = q2 + (x * x - q2) / 64.0;
        }
        assert!((m2 - 0.8).abs() < 0.01, "media alternante: {m2}");
        let sd2 = (q2 - m2 * m2).max(0.0).sqrt();
        assert!(sd2 > 0.15 && sd2 < 0.25, "sd alternante ~0.2: {sd2}");
        // La semilla del primer valor: sin historia previa, media = x, sd = 0.
        let primer = 0.9f64;
        let q_prim = primer * primer;
        assert_eq!((q_prim - primer * primer).max(0.0).sqrt(), 0.0);
    }
}

/// #658 (F2-B1) — H(τ) CONTINUA: el Hurst que dimensiona la geometría
/// TP/SL como función SUAVE de la τ dominante, no bandas duras. En los
/// nodos de banda (τ ≤ 60 s ⇒ micro; τ ≥ 2 h ⇒ macro) es BIT A BIT con
/// el escalón viejo; entre 60 s–4 min transiciona micro→meso y entre
/// 30 min–2 h meso→macro con smoothstep en ln τ (C¹). Las fronteras
/// viejas (120 s / 1 h) quedan como CENTROS de las transiciones.
#[inline]
pub fn hurst_escala_continua(tau_ms: f64, h_micro: f32, h_meso: f32, h_macro: f32) -> f32 {
    fn smoothstep_ln(tau: f64, lo: f64, hi: f64) -> f64 {
        if !tau.is_finite() || tau <= lo {
            return 0.0;
        }
        if tau >= hi {
            return 1.0;
        }
        let u = ((tau / lo).ln() / (hi / lo).ln()).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    }
    let t1 = smoothstep_ln(tau_ms, 60_000.0, 240_000.0); // micro → meso
    let t2 = smoothstep_ln(tau_ms, 1_800_000.0, 7_200_000.0); // meso → macro
    let h = h_micro as f64
        + t1 * (h_meso as f64 - h_micro as f64)
        + t2 * (h_macro as f64 - h_meso as f64);
    h as f32
}

#[cfg(test)]
mod tests_qo_658 {
    use super::hurst_escala_continua;

    /// #658 (F2-B1): nodos de banda bit a bit con el escalón viejo,
    /// transición C¹ en las fronteras (sin salto al cruzar 120 s / 1 h).
    #[test]
    fn qo_658_hurst_escala_continua() {
        let (m, me, ma) = (0.42f32, 0.55f32, 0.62f32);
        // Nodos: bit a bit con el escalón.
        assert_eq!(hurst_escala_continua(30_000.0, m, me, ma), m);
        assert_eq!(hurst_escala_continua(120_000.0 * 3.0, m, me, ma), me);
        assert_eq!(hurst_escala_continua(7_200_000.0 * 4.0, m, me, ma), ma);
        // Continuidad en las fronteras viejas: el salto duro era
        // |meso−micro| = 0.13; ahora la diferencia entre vecinos es
        // una fracción pequeña de eso.
        let a = hurst_escala_continua(119_000.0, m, me, ma);
        let b = hurst_escala_continua(121_000.0, m, me, ma);
        assert!(
            (b - a).abs() < 0.02,
            "sin salto en 120 s: {a} → {b} (antes saltaba |meso−micro|)"
        );
        let c = hurst_escala_continua(3_540_000.0, m, me, ma);
        let d = hurst_escala_continua(3_660_000.0, m, me, ma);
        assert!((d - c).abs() < 0.02, "sin salto en 1 h: {c} → {d}");
        // Acotación y no-finitos.
        let h = hurst_escala_continua(600_000.0, m, me, ma);
        assert!(h >= m.min(me.min(ma)) - 1e-6 && h <= m.max(me.max(ma)) + 1e-6);
        assert!(hurst_escala_continua(f64::NAN, m, me, ma) == m);
    }

    #[test]
    fn ola99_dynamic_hurst_thresholds_continuous_and_canonical() {
        use super::{dynamic_hurst_thresholds, HURST_ANTI_PERSISTENT, HURST_PERSISTENT};
        // A capacidad nominal N >= 1024, bit-exacto con las constantes canónicas:
        let (anti_1024, pers_1024) = dynamic_hurst_thresholds(1024);
        assert_eq!(anti_1024, HURST_ANTI_PERSISTENT);
        assert_eq!(pers_1024, HURST_PERSISTENT);
        let (anti_2048, pers_2048) = dynamic_hurst_thresholds(2048);
        assert_eq!(anti_2048, HURST_ANTI_PERSISTENT);
        assert_eq!(pers_2048, HURST_PERSISTENT);

        // A menor N (fase de calentamiento o baja densidad), la banda nula se ensancha continuamente:
        let (anti_512, pers_512) = dynamic_hurst_thresholds(512);
        assert!(
            anti_512 < anti_1024,
            "anti debe ser más estricto con menos datos"
        );
        assert!(
            pers_512 > pers_1024,
            "pers debe ser más estricto con menos datos"
        );

        // Monotonía continua:
        let mut prev_anti = 0.0;
        let mut prev_pers = 1.0;
        for n in [64, 128, 256, 512, 1024] {
            let (a, p) = dynamic_hurst_thresholds(n);
            assert!(a >= 0.30 && a <= HURST_ANTI_PERSISTENT);
            assert!(p <= 0.70 && p >= HURST_PERSISTENT);
            if n > 64 {
                assert!(
                    a >= prev_anti,
                    "anti-threshold debe crecer monótonamente hacia 0.45"
                );
                assert!(
                    p <= prev_pers,
                    "pers-threshold debe decrecer monótonamente hacia 0.52"
                );
            }
            prev_anti = a;
            prev_pers = p;
        }
    }
}

/// QS-K27/K27b/K28: simetría y umbrales de las ramas rápidas.
#[cfg(test)]
mod tests_qs_k {
    use super::rango_admite_reversion;
    use crate::diffusion::Z95;

    /// Espejo: el corto de x es el largo de −x en toda la rejilla.
    #[test]
    fn qs_k28_la_puerta_de_rango_es_espejo_exacto() {
        let ejes = [-3.0, -Z95, -1.0, -1e-9, 0.0, 1e-9, 1.0, Z95, 3.0];
        let mareas = [-1e-3, -1e-9, 0.0, 1e-9, 1e-3];
        for &h in &mareas {
            for &zm in &ejes {
                for &zs in &ejes {
                    assert_eq!(
                        rango_admite_reversion(true, h, zm, zs),
                        rango_admite_reversion(false, -h, -zm, -zs),
                        "h={h} z_macro={zm} z_secular={zs}"
                    );
                }
            }
        }
    }

    /// «Dirección macro clara» = significativa al 95 % en su escala.
    #[test]
    fn qs_k28_la_puerta_cierra_solo_con_tendencia_significativa() {
        // Rango genuino: los dos lados.
        assert!(rango_admite_reversion(true, 0.0, 0.0, 0.0));
        assert!(rango_admite_reversion(false, 0.0, 0.0, 0.0));
        // Deriva macro en contra pero no significativa: admite.
        assert!(rango_admite_reversion(true, 0.0, -1.0, 0.0));
        // Deriva macro en contra significativa: cierra el largo, no el corto.
        assert!(!rango_admite_reversion(true, 0.0, -2.5, 0.0));
        assert!(rango_admite_reversion(false, 0.0, -2.5, 0.0));
        // Precio ya estirado al alza en la escala secular: no hay largo de
        // reversión que comprar.
        assert!(!rango_admite_reversion(true, 0.0, 0.0, 2.5));
        // Marea de 2 h en contra: cierra.
        assert!(!rango_admite_reversion(true, -1e-4, 0.0, 0.0));
        // Entradas no finitas: nunca admite.
        assert!(!rango_admite_reversion(true, f64::NAN, 0.0, 0.0));
        assert!(!rango_admite_reversion(true, 0.0, f64::NAN, 0.0));
        assert!(!rango_admite_reversion(false, 0.0, 0.0, f64::NAN));
    }

    /// Contrato de fuente: sin los literales asimétricos o congelados.
    #[test]
    fn qs_k27_ramas_rapidas_sin_literales_asimetricos() {
        let codigo: String = include_str!("lib.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap()
            .split_whitespace()
            .collect();
        for prohibido in [
            "micro_trend<=0.00003",
            "composite_score<=-0.24",
            "composite_score>=0.24",
            "macro_trend>=-0.00010",
            "macro_trend<=0.00010",
            "secular_trend<0.0025",
            "secular_trend>-0.0025",
        ] {
            assert!(!codigo.contains(prohibido), "literal de rama: {prohibido}");
        }
        // Rama 1 (corto) y rama 4 (largo): microtendencia y OFI en espejo.
        assert!(codigo.contains("&&micro_trend<=0.0&&ofi<=0.05"));
        assert!(codigo.contains("&&micro_trend>=0.0&&ofi>=-0.05"));
        // Ramas 9 y 10: el umbral del gen.
        assert!(codigo.contains("&&composite_score<=-dynamic_tech_thr"));
        assert!(codigo.contains("&&composite_score>=dynamic_tech_thr"));
    }
}

/// C-F3.8 (Línea C): las puertas del continuo (`puertas_del_continuo`, privada)
/// contra soluciones conocidas.
///
/// Teoría que se prueba:
/// - La p del bosque es P(TP del largo antes que SL) con la etiqueta del
///   entrenador (TP = 2·SL). Bajo un browniano con deriva μ y volatilidad σ,
///   la probabilidad de primer toque es la de `risk_engine::tp_sl::
///   probabilidad_tocar_sl_antes_de_tp` (la física del propio repo). Un corto
///   con deriva −μ tiene exactamente las probabilidades del largo con +μ, así
///   que el espejo de p_largo(μ) para el corto es p_largo(−μ), y la base
///   honesta es p_largo(0) = SL/(TP + SL) = 1/3. Las puertas deben dar el
///   mismo veto y la misma confianza a un largo con p_largo(μ) y a un corto
///   con p_largo(−μ) (F3.8-02). Hoy reflejan la probabilidad linealmente
///   alrededor de la base (divergencia normalizada), que no es ese espejo
///   cuando la base no es ½.
/// - Fuente única de la base (F3.8-04): el núcleo publica la base ya
///   recortada a [0,05; 0,95]; el gate ML la usa tal cual, pero las puertas
///   exigen el intervalo ABIERTO (0,05; 0,95) y caen a 0,5 en el borde. La
///   misma decisión se lee con dos bases distintas según el camino.
///
/// Convención: un test que hoy falla por la causa de un hallazgo lleva
/// `#[ignore = "OPEN F3.x-nn (dueño): causa"]` con el assert intacto. Para
/// correrlos: `cargo test -p god-engine-core --lib tests_cf3_puertas_espejo
/// -- --include-ignored`.
#[cfg(test)]
mod tests_cf3_puertas_espejo {
    use super::*;
    use signal_engine::{SignalIntent, SignalType};
    use std::sync::Arc;

    /// Geometría de la etiqueta del bosque (train_forest: TP = 2·SL) y σ del
    /// mismo orden que el SL, como en el hallazgo.
    const TP: f64 = 0.0036;
    const SL: f64 = 0.0018;
    const SIGMA: f64 = 0.0018;

    fn intencion(s: SignalType) -> SignalIntent {
        SignalIntent {
            signal: s,
            confidence: 0.80,
            ..Default::default()
        }
    }

    /// P(TP del largo antes que SL) bajo browniano con deriva: la física del
    /// propio repo.
    fn p_largo(mu: f64) -> f64 {
        1.0 - risk_engine::tp_sl::probabilidad_tocar_sl_antes_de_tp(TP, SL, mu, SIGMA)
    }

    /// Núcleo con CVD 50/50 y sin muros: los vetos de flujo y de muro no
    /// disparan, y `expected_duration_ms = 0` deja fuera la puerta QO-586.
    fn nucleo() -> (Arc<quantum_arena::GlobalArena>, GodEngineCore) {
        let arena = quantum_arena::GlobalArena::build_in_own_stack(13.0);
        let core = GodEngineCore::new(Arc::clone(&arena));
        arena.coins[0].agg_buy_vol.store(50.0, Ordering::Relaxed);
        arena.coins[0].agg_sell_vol.store(50.0, Ordering::Relaxed);
        (arena, core)
    }

    /// F3.8-02. Base p_largo(0) = 1/3 y μ ∈ {1e-4; 4e-4; −1,1e-3}; composite
    /// ±0,5 a favor de cada lado y price_stretch 0. Largo con p_largo(μ) y
    /// corto con p_largo(−μ): mismo veto y misma confianza (tolerancia 1e-9,
    /// error de redondeo de una cadena de pocas operaciones en f64).
    ///
    /// Predicción del hallazgo: μ = 1e-4 da 0,8226 frente a 0,8435; μ = 4e-4,
    /// 0,8924 frente a 0,9596; μ = −1,1e-3 veta el largo (d = −0,81) y deja
    /// vivo el corto con ×0,707 (d = −0,586).
    #[test]
    #[ignore = "OPEN F3.8-02 (Línea C): las puertas reflejan p linealmente alrededor de la base (divergencia normalizada) y no con el espejo de primer toque p_largo(−μ): con base 1/3 favorecen al corto en confianza y en el veto"]
    fn cf3_puertas_espejo_bajo_primer_toque() {
        let (_arena, core) = nucleo();
        let base = p_largo(0.0); // 1/3: base de la etiqueta TP = 2·SL
        assert!((base - 1.0 / 3.0).abs() < 1e-12, "premisa: base = {base}");
        let mut filas = Vec::new();
        for &mu in &[1e-4, 4e-4, -1.1e-3] {
            let (pl, pc) = (p_largo(mu), p_largo(-mu));
            let l =
                core.puertas_del_continuo(0, intencion(SignalType::Long), true, 0.5, pl, base, 0.0);
            let c = core.puertas_del_continuo(
                0,
                intencion(SignalType::Short),
                true,
                -0.5,
                pc,
                base,
                0.0,
            );
            println!(
                "observado: μ = {mu}: p_largo(μ) = {pl:.4} ⇒ largo {:?} {:.4}; p_largo(−μ) = {pc:.4} ⇒ corto {:?} {:.4}",
                l.signal, l.confidence, c.signal, c.confidence
            );
            filas.push((mu, l, c));
        }
        for (mu, l, c) in filas {
            assert_eq!(
                l.signal == SignalType::Flat,
                c.signal == SignalType::Flat,
                "mu={mu}: veto en un solo lado (largo {:?}, corto {:?})",
                l.signal,
                c.signal
            );
            assert!(
                (l.confidence - c.confidence).abs() < 1e-9,
                "mu={mu}: largo {} frente a corto {}",
                l.confidence,
                c.confidence
            );
        }
    }

    /// F3.8-04. Base 0,05 — la que publica el núcleo para cualquier bosque con
    /// base ≤ 0,05 (`.clamp(0.05, 0.95)`) — y p = 0,04, largo con confianza
    /// 0,80. El gate ML mide d = (0,04 − 0,05)/0,05 = −0,2 con esa base, una
    /// penalización. Las puertas deben leer la misma base: Long con confianza
    /// 0,80·(1 + 0,5·(−0,2)) = 0,72 (tolerancia 1e-12, misma aritmética).
    /// Hoy exigen base > 0,05 en sentido estricto, caen a 0,5, miden
    /// d = −0,92 < −0,80 y vetan.
    #[test]
    #[ignore = "OPEN F3.8-04 (Línea C): puertas_del_continuo exige la base en el intervalo abierto (0,05; 0,95) y cae a 0,5 en el borde que publica el núcleo, mientras el gate ML usa 0,05: con p = 0,04 las puertas vetan (d = −0,92) y el gate sólo penaliza (d = −0,2)"]
    fn cf3_puertas_y_gate_ml_leen_la_misma_base() {
        let (_arena, core) = nucleo();
        // El núcleo publica la base ya recortada a [0,05; 0,95].
        let (base, p) = (0.05, 0.04);
        // Lo que mide el gate ML con esa misma base.
        let d_gate = crate::calibration::normalized_directional_divergence(p, base);
        assert!(
            (d_gate + 0.2).abs() < 1e-12,
            "premisa: d del gate = {d_gate}"
        );
        let out =
            core.puertas_del_continuo(0, intencion(SignalType::Long), true, 0.5, p, base, 0.0);
        println!(
            "observado: d del gate = {d_gate:.4}; puertas ⇒ {:?} con confianza {:.4}",
            out.signal, out.confidence
        );
        assert_eq!(
            out.signal,
            SignalType::Long,
            "las puertas caen a base 0,5 (d = -0,92) y vetan"
        );
        assert!((out.confidence - 0.80 * (1.0 + 0.5 * d_gate)).abs() < 1e-12);
    }
}

#[cfg(test)]
mod tests_lg1 {
    //! LG-1 / LG-1b (Línea G, 2026-10-12): una rama con desventaja demostrada
    //! no tapa la cascada ni queda condenada para siempre.
    use super::*;

    fn semivida() -> u64 {
        calibration::SEMIVIDA_EVIDENCIA_MS as u64
    }

    /// La intención que construían las ramas con convicción 0 (Wilson hi < p*)
    /// era un Long/Short con confianza 0 que la cascada trataba como «ya hay
    /// intención». Debe quedar plana; la viable y la plana no cambian.
    #[test]
    fn lg1_una_rama_condenada_emite_flat_y_no_tapa_la_cascada() {
        // 13/40 = 32,5 % contra p* = ½ (ramas 1-10): hi de Wilson < ½.
        let perdedora = TasaAcierto {
            n: 40,
            aciertos: 13,
        };
        let conf = conviccion_de_rama(&perdedora, 0.70);
        assert_eq!(conf, 0.0, "precondición: la rama está condenada");
        let mut condenada = SignalIntent {
            signal: SignalType::Short,
            confidence: conf,
            volume_flow_rate: RAMA_TENDENCIA_PERSISTENTE,
            ..Default::default()
        };
        assert!(aplanar_sin_conviccion(&mut condenada));
        assert_eq!(condenada.signal, SignalType::Flat);

        for mala in [f64::NAN, -0.1, 0.0] {
            let mut i = SignalIntent {
                signal: SignalType::Long,
                confidence: mala,
                ..Default::default()
            };
            assert!(
                aplanar_sin_conviccion(&mut i),
                "confianza {mala} debe aplanar"
            );
            assert_eq!(i.signal, SignalType::Flat);
        }
        let mut viable = SignalIntent {
            signal: SignalType::Long,
            confidence: 0.62,
            ..Default::default()
        };
        assert!(!aplanar_sin_conviccion(&mut viable));
        assert_eq!(viable.signal, SignalType::Long);
        assert!((viable.confidence - 0.62).abs() < 1e-15);
        let mut plana = SignalIntent::flat();
        assert!(!aplanar_sin_conviccion(&mut plana));
    }

    /// Sin olvido la condena es permanente: la rama no opera, su registro no
    /// recibe datos y su convicción sigue en 0. Con la semivida del
    /// calibrador la muestra se reduce a la mitad por semivida conservando la
    /// proporción, y la rama vuelve al piso de magnitud cuando su intervalo ya
    /// no excluye p*.
    #[test]
    fn lg1b_el_olvido_saca_a_la_rama_del_estado_absorbente() {
        let mut fila = [TasaAcierto::default(); N_RAMAS];
        fila[7] = TasaAcierto {
            n: 40,
            aciertos: 13,
        };
        fila[3] = TasaAcierto { n: 10, aciertos: 9 };
        let mut ancla = 0u64;
        let t0 = 1_700_000_000_000u64;

        envejecer_registro_ramas(&mut fila, &mut ancla, t0);
        assert_eq!(ancla, t0, "primer evento: ancla sin olvidar");
        assert_eq!(fila[7].n, 40);
        assert_eq!(conviccion_de_rama(&fila[7], 0.70), 0.0);

        // Menos de una semivida: nada cambia.
        envejecer_registro_ramas(&mut fila, &mut ancla, t0 + semivida() - 1);
        assert_eq!(fila[7].n, 40);

        // Una semivida: la mitad, misma proporción (13/40 → 7/20 por redondeo).
        envejecer_registro_ramas(&mut fila, &mut ancla, t0 + semivida());
        assert_eq!((fila[7].n, fila[7].aciertos), (20, 7));
        assert_eq!((fila[3].n, fila[3].aciertos), (5, 5));
        assert_eq!(ancla, t0 + semivida());
        // Con 7/20 el intervalo ya contiene ½: la rama vuelve al piso.
        assert_eq!(conviccion_de_rama(&fila[7], 0.70), 0.70);

        // Muchas semividas de golpe: la muestra se vacía (ignorancia total).
        envejecer_registro_ramas(&mut fila, &mut ancla, t0 + 40 * semivida());
        assert_eq!(fila[7].n, 0);
        assert_eq!(fila[7].aciertos, 0);
        assert_eq!(ancla, t0 + 40 * semivida());

        // Reloj que retrocede: re-ancla sin olvidar.
        fila[7] = TasaAcierto {
            n: 40,
            aciertos: 13,
        };
        envejecer_registro_ramas(&mut fila, &mut ancla, t0);
        assert_eq!(ancla, t0);
        assert_eq!(fila[7].n, 40);
        // Reloj ausente (0): no toca nada.
        envejecer_registro_ramas(&mut fila, &mut ancla, 0);
        assert_eq!((ancla, fila[7].n), (t0, 40));
    }

    /// El olvido es monótono: nunca inventa aciertos ni cambia una
    /// proporción en más de medio acierto por paso.
    #[test]
    fn lg1b_el_olvido_conserva_la_proporcion() {
        for n in 1u32..=200 {
            for a in 0..=n {
                let mut fila = [TasaAcierto { n, aciertos: a }];
                let mut ancla = 1u64;
                envejecer_registro_ramas(&mut fila, &mut ancla, 1 + semivida());
                let r = fila[0];
                assert!(r.aciertos <= r.n);
                assert_eq!(r.n, n / 2);
                if r.n > 0 {
                    let antes = a as f64 / n as f64;
                    let despues = r.aciertos as f64 / r.n as f64;
                    assert!(
                        (antes - despues).abs() <= 0.5 / r.n as f64 + 1e-12,
                        "n={n} a={a}: {antes} → {despues}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
static GLOBAL_MODEL_TEST_ENVIRONMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
struct GlobalModelTestGuard {
    previous_universe: Vec<String>,
    previous_forests: std::sync::Arc<
        std::collections::HashMap<String, std::sync::Arc<crate::ml_inference::NanoForest>>,
    >,
    previous_feed_stalled: bool,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl GlobalModelTestGuard {
    fn new() -> Self {
        let lock = GLOBAL_MODEL_TEST_ENVIRONMENT
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let previous_universe = quantum_arena::symbols::get_active_universe();
        let previous_forests = crate::ml_inference::GLOBAL_FORESTS.load_full();
        let previous_feed_stalled = quantum_arena::feed_health::is_stalled();
        Self {
            previous_universe,
            previous_forests,
            previous_feed_stalled,
            _lock: lock,
        }
    }
}

#[cfg(test)]
impl Drop for GlobalModelTestGuard {
    fn drop(&mut self) {
        crate::ml_inference::NanoForest::replace_global_map(std::sync::Arc::clone(
            &self.previous_forests,
        ));
        quantum_arena::symbols::update_dynamic_universe(self.previous_universe.clone());
        if self.previous_feed_stalled {
            quantum_arena::feed_health::stall();
        } else {
            quantum_arena::feed_health::clear();
        }
    }
}

#[cfg(test)]
mod f28_multi_e2e_tests {
    use super::*;

    type ModelGuard = crate::GlobalModelTestGuard;

    fn fresh_core() -> GodEngineCore {
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("BTCUSDT"),
        ]);
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into()]);
        quantum_arena::feed_health::clear();
        let data = crate::ml_inference::NanoForestData {
            children_left: vec![1, -1, -1],
            children_right: vec![2, -1, -1],
            feature: vec![0, -1, -1],
            threshold: vec![0.0, 0.0, 0.0],
            value: vec![0.0, 3.0, 3.0],
            tree_offsets: vec![0, 3],
            init_score: 0.0,
        };
        let forest = crate::ml_inference::NanoForest::from_data(data).unwrap();
        crate::ml_inference::NanoForest::store_global("BTCUSDT_MOTOR", forest);
        let baseline = quantum_arena::genome::SuperGenotype::new_baseline(0.0002, 0.0005);
        let genome = quantum_arena::genome::SuperGenotype::from_vector(&baseline.to_vector());
        let arena = GlobalArena::from_genome_in_own_stack(1_000.0, &genome);
        arena
            .config
            .live_maker_fee
            .store(1.0 / 8192.0, Ordering::Relaxed);
        arena
            .config
            .live_taker_fee
            .store(1.0 / 2048.0, Ordering::Relaxed);
        arena.coins[0]
            .metrics
            .trade_count
            .store(100, Ordering::Relaxed);
        let mut core = GodEngineCore::new_with_outcome_context(
            arena,
            outcome_context::OutcomeContext::IsolatedSimulation,
        );
        core.swing_nn = None;
        core.trazas_diagnosticas = false;
        core
    }

    fn orthogonal_longs() -> [SignalIntent; 2] {
        [
            SignalIntent {
                signal: SignalType::Long,
                confidence: 0.98,
                expected_duration_ms: 15_000,
                volume_flow_rate: 4.0,
                win_probability: 0.98,
                ..Default::default()
            },
            SignalIntent {
                signal: SignalType::Long,
                confidence: 0.98,
                expected_duration_ms: 900_000,
                volume_flow_rate: 13.0,
                win_probability: 0.98,
                ..Default::default()
            },
        ]
    }

    fn warm_without_entries(core: &mut GodEngineCore) {
        for index in 0..64 {
            let price = 100.0 + index as f64 * 0.1;
            let (emissions, _) = core.process_tick_dual_inner(
                0,
                price,
                price + 0.02,
                5.0,
                5.0,
                1_699_999_936_000 + index * 1_000,
                &[0.0; 54],
                false,
                false,
                false,
                false,
                None,
            );
            assert!(emissions.entries.is_empty());
        }
    }

    #[test]
    fn puerta_libro_sombra_conserva_bits_y_activa_no_publica_la_reserva() {
        let _model_guard = ModelGuard::new();
        let ms = 1_700_000_000_000;
        let mut libro = puerta_libro::Libro::nuevo();
        for i in 0..=120 {
            let t = ms - 60_000 + 500 * i;
            let compras = std::array::from_fn(|j| (106.4 - j as f64 * 0.01, 1.0));
            let ventas = std::array::from_fn(|j| (106.42 + j as f64 * 0.01, 100.0));
            libro.observar(t, t - 1, i + 1, Some(i), [compras, ventas]);
        }
        let lectura = libro.leer(ms).unwrap();
        let ejecutar = |modo: Option<bool>| {
            let mut core = fresh_core();
            warm_without_entries(&mut core);
            core.puerta_libro =
                modo.map(|activa| puerta_libro::Comparacion::nueva(activa, Some(lectura)));
            let (salida, _) = core.process_tick_dual_with_candidates(
                0,
                106.4,
                106.42,
                5.0,
                5.0,
                ms,
                &[0.0; 54],
                true,
                orthogonal_longs(),
                true,
            );
            let ordenes: Vec<_> = salida
                .entries
                .iter()
                .map(|entrada| {
                    let (lado, precio, cantidad, tp, sl) = entrada.order;
                    (
                        lado,
                        [precio, cantidad, tp, sl].map(f64::to_bits),
                        entrada.reservation.slot,
                        entrada.reservation.generation,
                    )
                })
                .collect();
            let registro = [
                "red_team_compound_risk",
                "red_team_clearance_long",
                "red_team_clearance_short",
                "red_team_veto_long",
                "red_team_veto_short",
            ]
            .map(|k| core.arena.registry.get_for_coin_or(0, k, -1.0).to_bits());
            let margen = core.arena.used_margin.load(Ordering::Relaxed);
            (ordenes, registro, margen.to_bits(), core.diag_opened)
        };
        let base = ejecutar(None);
        assert_eq!(base.0.len(), 2);
        assert_eq!(ejecutar(Some(false)), base);
        let activa = ejecutar(Some(true));
        assert!(activa.0.is_empty());
        assert_eq!(activa.1, base.1);
        assert_eq!(activa.2, 0.0_f64.to_bits());
        assert_eq!(activa.3, 0);
    }

    #[test]
    fn f2_diez_sombras_emiten_un_cierre_y_no_mezclan_entradas() {
        let pruebas = super::CierresDePrueba::default();
        let ts = 1_798_325_336_906;
        let emitidas = (0..10)
            .filter_map(|_| pruebas.admitir(ts, "OPUSDT", 0.063395))
            .collect::<Vec<_>>();
        assert_eq!(emitidas, [0]);
        assert_eq!(pruebas.admitir(ts, "DOTUSDT", 0.538557), Some(1));
        assert_eq!(pruebas.admitir(ts, "DOTUSDT", 0.538057), Some(2));
        assert_eq!(pruebas.admitir(ts, "OPUSDT", 0.0633951), None);
        assert_eq!(pruebas.admitir(ts + 1, "OPUSDT", 0.063395), Some(3));
    }

    #[test]
    fn espectro_directo_conserva_lado_y_duracion_en_los_limites() {
        let mut espectro = quantum_arena::temporal_spectrum::TemporalSpectrum::new();
        let mut alcanzados = [false; 2];
        for impulso in [-0.8, -0.15, 0.0, 0.15, 0.8] {
            for escala in &mut espectro.scales {
                escala.ewma_dev_vol = 0.01;
                escala.signal = impulso;
            }
            espectro.set_test_time_window(1, 3_600_001, 36_001);
            for fusion in [-0.61, -0.60, 0.0, 0.60, 0.61, f64::NAN] {
                espectro.fused_score = fusion;
                // Oráculo anterior, con los tres recorridos incondicionales.
                let tau = espectro.spectral_field(true).resonant_tau_ms;
                let ms = tau.clamp(500.0, 3_600_000.0).round() as u64;
                let largo = espectro.spectral_coherence(true);
                let corto = espectro.spectral_coherence(false);
                let anterior = if fusion > 0.60 && largo > 0.15 {
                    alcanzados[0] = true;
                    Some((SignalType::Long, ms))
                } else if fusion < -0.60 && corto > 0.15 {
                    alcanzados[1] = true;
                    Some((SignalType::Short, ms))
                } else {
                    None
                };
                assert_eq!(espectro_directo(&espectro), anterior);
            }
        }
        assert_eq!(alcanzados, [true, true]);
    }

    #[test]
    fn lote_vacio_no_reserva_ni_toma_foto_y_el_siguiente_conserva_la_sonda() {
        let _guarda = ModelGuard::new();
        let mut motor = fresh_core();
        let arena = Arc::clone(&motor.arena);
        assert!(foto_de_admision(&arena, 0, true, 0).is_none());
        assert!(foto_de_admision(&arena, 0, false, 1).is_none());
        let salida = motor.process_event_multi(
            0,
            false,
            false,
            true,
            100.0,
            1.0,
            99.99,
            100.01,
            1.0,
            1.0,
            0.0,
            0.0,
            1_700_000_000_000,
            false,
            &[0.0; 54],
            false,
        );
        assert_eq!(salida.entries.capacity(), 0);
        assert!(salida.closed_order.is_none());
        arena.coins[0]
            .metrics
            .trade_count
            .store(0, Ordering::Relaxed);
        assert!(arena.coins[0].positions.slot_2.open_with_horizon(
            true,
            100.0,
            1.0,
            10.0,
            1_000,
            101.0,
            99.0,
            quantum_arena::position::PositionHorizon::Continuous
        ));
        let (foto, ocupada) = foto_de_admision(&arena, 0, true, 2).unwrap();
        assert_eq!(foto[2].unwrap().entry_price, 100.0);
        assert_eq!(ocupada, risk_engine::sonda::hay_sonda_abierta(&arena));
        assert!(ocupada);
    }

    #[test]
    fn two_orthogonal_longs_reserve_twice_and_legacy_keeps_one() {
        let _model_guard = ModelGuard::new();
        let mut legacy = fresh_core();
        let mut multi = fresh_core();
        warm_without_entries(&mut legacy);
        warm_without_entries(&mut multi);
        let price = 106.4;
        let (legacy_emissions, _) = legacy.process_tick_dual_with_candidates(
            0,
            price,
            price + 0.02,
            5.0,
            5.0,
            1_700_000_000_000,
            &[0.0; 54],
            true,
            orthogonal_longs(),
            false,
        );
        let (emissions, _) = multi.process_tick_dual_with_candidates(
            0,
            price,
            price + 0.02,
            5.0,
            5.0,
            1_700_000_000_000,
            &[0.0; 54],
            true,
            orthogonal_longs(),
            true,
        );

        assert_eq!(legacy_emissions.entries.len(), 1);
        assert_eq!(legacy.diag_opened, 1);
        assert_eq!(emissions.entries.len(), 2);
        assert_eq!(multi.diag_opened, 2);
        let first = &emissions.entries[0];
        let second = &emissions.entries[1];
        assert!(first.order.0 && second.order.0);
        assert_ne!(first.reservation.slot, second.reservation.slot);
        for reserved in [first, second] {
            let position = multi.arena.coins[0]
                .positions
                .get_slot(reserved.reservation.slot);
            assert!(position.is_open());
            assert_eq!(
                position.generation.load(Ordering::Acquire),
                reserved.reservation.generation
            );
            assert!(!position.exchange_confirmed.load(Ordering::Acquire));
        }
    }

    #[test]
    fn cold_batch_admits_only_one_probe() {
        let _model_guard = ModelGuard::new();
        let mut core = fresh_core();
        core.arena.coins[0]
            .metrics
            .trade_count
            .store(0, Ordering::Relaxed);
        warm_without_entries(&mut core);
        let price = 106.4;
        let (emissions, _) = core.process_tick_dual_with_candidates(
            0,
            price,
            price + 0.02,
            5.0,
            5.0,
            1_700_000_000_000,
            &[0.0; 54],
            true,
            orthogonal_longs(),
            true,
        );

        assert_eq!(emissions.entries.len(), 1);
        assert_eq!(core.diag_opened, 1);
        assert_eq!(
            core.arena.coins[0]
                .positions
                .slots()
                .into_iter()
                .filter(|position| position.is_open())
                .count(),
            1
        );
    }

    #[test]
    fn prior_unsecured_long_exposure_still_vetoes_the_whole_batch() {
        let _model_guard = ModelGuard::new();
        let mut core = fresh_core();
        warm_without_entries(&mut core);
        let price = 106.4;
        let arena = Arc::clone(&core.arena);
        let prior = arena.coins[0].positions.get_slot(2);
        assert!(prior.open_with_tau_and_fee(
            true,
            price,
            1.0,
            10.0,
            1_699_999_999_000,
            price + 10.0,
            price - 10.0,
            quantum_arena::position::PositionHorizon::Continuous,
            0.8,
            0.9,
            0.01,
            60_000,
        ));
        prior.exchange_confirmed.store(true, Ordering::Release);
        core.arena.used_margin.store(10.0, Ordering::Relaxed);

        let (emissions, _) = core.process_tick_dual_with_candidates(
            0,
            price,
            price + 0.02,
            5.0,
            5.0,
            1_700_000_000_000,
            &[0.0; 54],
            true,
            orthogonal_longs(),
            true,
        );

        assert!(emissions.entries.is_empty());
        assert_eq!(core.diag_opened, 0);
        assert!(prior.is_open());
        assert_eq!(core.arena.used_margin.load(Ordering::Relaxed), 10.0);
    }

    #[test]
    fn prior_secured_long_exposure_does_not_veto_batch_siblings() {
        let _model_guard = ModelGuard::new();
        let mut core = fresh_core();
        warm_without_entries(&mut core);
        let price = 106.4;
        let arena = Arc::clone(&core.arena);
        let prior = arena.coins[0].positions.get_slot(2);
        assert!(prior.open_with_tau_and_fee(
            true,
            100.0,
            1.0,
            10.0,
            1_699_999_999_000,
            110.0,
            90.0,
            quantum_arena::position::PositionHorizon::Continuous,
            0.8,
            0.9,
            0.01,
            60_000,
        ));
        prior.exchange_confirmed.store(true, Ordering::Release);
        core.arena.used_margin.store(10.0, Ordering::Relaxed);

        let (emissions, _) = core.process_tick_dual_with_candidates(
            0,
            price,
            price + 0.02,
            5.0,
            5.0,
            1_700_000_000_000,
            &[0.0; 54],
            true,
            orthogonal_longs(),
            true,
        );

        assert_eq!(emissions.entries.len(), 2);
        assert_eq!(core.diag_opened, 2);
        assert!(prior.is_open());
        assert!(core.arena.used_margin.load(Ordering::Relaxed) > 10.0);
    }
}

#[cfg(test)]
mod ml1_recortes_bit_a_bit_tests {
    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit_f64(state: &mut u64) -> f64 {
        (next_u64(state) >> 11) as f64 / ((1u64 << 53) as f64)
    }

    fn compute_absorption_antiguo(
        trade_volume: f64,
        bid_depth: f64,
        ask_depth: f64,
        delta_price: f64,
        safe_atr: f64,
    ) -> dark_alpha_engine::hidden_liquidity::BlockAbsorptionState {
        let engine = dark_alpha_engine::hidden_liquidity::HiddenLiquidityEngine::default();
        engine.compute_absorption(trade_volume, bid_depth, ask_depth, delta_price, safe_atr)
    }

    fn construir_buffer_forest_48d_antiguo(
        swing_feats: &[f32; 34],
        fe: &StatefulEngine,
        omni_features: &[f64; 54],
    ) -> ([f32; 48], [f32; 48]) {
        const VD: usize = crate::ml_inference::NanoForest::ML_VECTOR_DIM;
        let mut vin = [0f32; VD];
        vin[..34].copy_from_slice(swing_feats);
        vin[34..44].copy_from_slice(&fe.get_spectral_ml_features());
        vin[44..].copy_from_slice(&crate::ml_inference::macro_ml_features(omni_features));
        for v in vin.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
            }
        }

        let mut forest_input = [0f32; VD];
        forest_input[..34].copy_from_slice(swing_feats);
        forest_input[34..44].copy_from_slice(&fe.get_spectral_ml_features());
        forest_input[44..].copy_from_slice(&crate::ml_inference::macro_ml_features(omni_features));
        for v in forest_input.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        (vin, forest_input)
    }

    fn proyectar_espectro_temporal_antiguo(
        spec: &quantum_arena::temporal_spectrum::TemporalSpectrum,
    ) -> Option<(f64, f64, f64)> {
        let sum_raw = spec.scales.iter().map(|s| s.fusion_weight()).sum::<f64>();
        let w = spec.pesos_espectrales();
        let mut sum_w = 0.0;
        let mut sum_w2 = 0.0;
        let mut proj = 0.0;
        for (i, escala) in spec.scales.iter().enumerate() {
            sum_w += w[i];
            sum_w2 += w[i] * w[i];
            proj += w[i] * escala.signal;
        }
        if sum_w.is_finite() && sum_w > 0.0 && sum_w2.is_finite() && sum_w2 > 0.0 {
            let senal = (proj / sum_w).clamp(-1.0, 1.0);
            let pr = (sum_w * sum_w) / (32.0 * sum_w2);
            let concentracion = (1.0 - pr).clamp(0.0, 1.0);
            let masa = if sum_raw.is_finite() && sum_raw > 0.0 {
                (sum_w / sum_raw).clamp(0.0, 1.0)
            } else {
                0.0
            };
            Some((senal, concentracion, masa))
        } else {
            None
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn build_54d_tensor_antiguo(
        core: &GodEngineCore,
        coin_id: usize,
        bid_qty: f64,
        ask_qty: f64,
        current_price: f64,
        omni_features: &[f64; 54],
    ) -> [f64; 54] {
        // C-02 (DEC-14) — MAPA DE FEATURES VIVAS vs MUERTAS del bloque
        // omni[34..54] y CONTRATO DE SERVIDO: toda feature SIN PRODUCTOR
        // en vivo se sirve como 0.0 (centinela "sin dato"), NUNCA como un
        // literal plausible (1.05, 1.00…). El NN fue entrenado con cierto
        // rango de valores: un literal que parece dato real contamina la
        // inferencia de forma silenciosa; el cero al menos señala ausencia.
        // Productores vivos confirmados: omni[11] funding (premiumIndex
        // poller) · omni[14] fear&greed (alternative.me) · omni[21-24]
        // VIX/SP500/DXY/NASDAQ (Yahoo B3.23) · omni[26] gold (PAXG
        // Binance). OJO: los defaults del constructor del multiplexer
        // (fed=5.5…; antes también us10y=4.2 y oil=80) son NO-cero, así que
        // el guard `> 0.0` los dejaba pasar por la rama "con datos" — por
        // eso las muertas se zeran aquí incondicionalmente. Para re-activar
        // un canal: cablear su productor y restaurar la lectura del slot.
        // omni[25] (us10Y) y omni[27] (WTI) ya tienen productor y arrancan
        // en 0.0: lectura restaurada en los slots 45 y 47; el 49 lee el
        // funding de OKX (omni[13]).
        let stateful_feats = core.feature_engines[coin_id].get_universal_features();
        let mut combined = [0.0; 54];
        for j in 0..34 {
            combined[j] = stateful_feats[j] as f64;
        }
        let cur_obi = if bid_qty + ask_qty > 0.0 {
            (bid_qty - ask_qty) / (bid_qty + ask_qty)
        } else {
            0.0
        };
        // CL-68: los rasgos del modelo leen el ATR legado congelado, no el de
        // las decisiones, hasta reentrenar (regla S-8).
        let cur_atr = core.feature_engines[coin_id].rasgo_atr_pct_ml();
        let cur_vol = bid_qty + ask_qty;
        let delta = core.feature_engines[coin_id].vt_rasgo_ml;

        combined[34] = (delta / current_price.max(1.0)).clamp(-0.1, 0.1);
        combined[35] = cur_atr;
        combined[36] = (cur_vol / 1000.0).tanh();
        combined[37] = cur_obi;
        combined[38] = (combined[34] * 10.0).tanh();
        combined[39] = (combined[35] * 100.0).min(5.0);
        // [40] DVOL de Deribit para BTC, desde omni[40].
        combined[40] = if omni_features[40].is_finite() {
            (omni_features[40] / 50.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        // F1-038 (Ola Ω201): Erradicadas constantes plausibles de fallback (1.04, 1.02, 1.00, 0.75, 1.0);
        // se sirve 0.0 estricto (ausencia de dato) cumpliendo C-02 en lugar de inventar neutralidad macro.
        combined[41] = if omni_features.len() > 21 && omni_features[21] > 0.0 {
            (omni_features[21] / 100.0).clamp(0.5, 2.0)
        } else {
            0.0
        };
        combined[42] = if omni_features.len() > 22 && omni_features[22] > 0.0 {
            (omni_features[22] / 5000.0).clamp(0.5, 2.0)
        } else {
            0.0
        };
        combined[43] = if omni_features.len() > 23 && omni_features[23] > 0.0 {
            (omni_features[23] / 18000.0).clamp(0.5, 2.0)
        } else {
            0.0
        };
        combined[44] = if omni_features.len() > 24 && omni_features[24] > 0.0 {
            (omni_features[24] / 20.0).clamp(0.1, 5.0)
        } else {
            0.0
        };
        // [45] us10Y: VIVA vía Yahoo ^TNX (omni[25], series lentas del poller
        // macro). Lectura original del slot; 0.0 si falta o no es finito.
        combined[45] =
            if omni_features.len() > 25 && omni_features[25].is_finite() && omni_features[25] > 0.0
            {
                (omni_features[25] / 4.0).clamp(0.1, 5.0)
            } else {
                0.0
            };
        // [46] gold: VIVA vía PAXG Binance (omni[26]). El fallback pasa a
        // 0.0: si PAXG aún no entregó, "sin dato" — no el 1.0 de antes.
        combined[46] = if omni_features.len() > 26 && omni_features[26] > 0.0 {
            (omni_features[26] / 2500.0).clamp(0.5, 2.0)
        } else {
            0.0
        };
        // [47] oil WTI: VIVA vía Yahoo CL=F (omni[27], series lentas del
        // poller macro). Lectura original del slot; 0.0 si falta o no es finito.
        combined[47] =
            if omni_features.len() > 27 && omni_features[27].is_finite() && omni_features[27] > 0.0
            {
                (omni_features[27] / 80.0).clamp(0.2, 3.0)
            } else {
                0.0
            };
        combined[48] = if omni_features.len() > 11 {
            (omni_features[11] * 1000.0).clamp(-5.0, 5.0)
        } else {
            0.0
        };
        // [49] funding de OKX: VIVA vía el poller del CSV externo (omni[13],
        // tasa por fracción, fila de 8 h). Escala x10.000 como el 48 usa
        // x1.000 sobre omni[11]; mismo recorte y 0.0 si no es finito (C-02).
        combined[49] = if omni_features.len() > 13 && omni_features[13].is_finite() {
            (omni_features[13] * 10_000.0).clamp(-5.0, 5.0)
        } else {
            0.0
        };
        combined[50] = if omni_features.len() > 14 && omni_features[14] > 0.0 {
            (omni_features[14] / 50.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        // [51]/[52]/[53] MUERTAS (CVD spot/futuros y basis premium: sin
        // productor). Los slots por defecto valen 0.0 en el multiplexer y
        // tanh(0)=0 / clamp(0)=0, así que HOY ya sirven exactamente 0.0 —
        // se conserva la lectura para que un productor futuro cablee solo,
        // pero cualquier default no-cero del multiplexer contaminaría el
        // tensor de nuevo (ver nota C-02 arriba).
        combined[51] = if omni_features.len() > 30 {
            (omni_features[30] / 100.0).tanh()
        } else {
            0.0
        };
        combined[52] = if omni_features.len() > 31 {
            (omni_features[31] / 100.0).tanh()
        } else {
            0.0
        };
        combined[53] = if omni_features.len() > 33 {
            (omni_features[33] * 100.0).clamp(-5.0, 5.0)
        } else {
            0.0
        };

        combined
    }

    #[test]
    fn recorte_1_hidden_liquidity_instancia_bit_a_bit() {
        let mut seed = 0x1111_2222_3333_4444u64;
        let persisted = dark_alpha_engine::hidden_liquidity::HiddenLiquidityEngine::default();
        let especiales = [
            0.0,
            -0.0,
            1e-9,
            0.01,
            1.5,
            500.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];

        for caso in 0..2500usize {
            let (vol, bid_d, ask_d, dp, atr) = if caso < 120 {
                (
                    especiales[caso % especiales.len()],
                    especiales[(caso / 3) % especiales.len()],
                    especiales[(caso / 5) % especiales.len()],
                    if caso % 2 == 0 {
                        especiales[caso % especiales.len()]
                    } else {
                        -especiales[caso % especiales.len()]
                    },
                    especiales[(caso / 7) % especiales.len()],
                )
            } else {
                (
                    next_unit_f64(&mut seed) * 200.0,
                    next_unit_f64(&mut seed) * 100.0,
                    next_unit_f64(&mut seed) * 100.0,
                    (next_unit_f64(&mut seed) - 0.5) * 10.0,
                    next_unit_f64(&mut seed) * 2.0,
                )
            };

            let antiguo = compute_absorption_antiguo(vol, bid_d, ask_d, dp, atr);
            let nuevo = persisted.compute_absorption(vol, bid_d, ask_d, dp, atr);

            assert_eq!(
                nuevo.ask_absorption_ratio.to_bits(),
                antiguo.ask_absorption_ratio.to_bits()
            );
            assert_eq!(
                nuevo.bid_absorption_ratio.to_bits(),
                antiguo.bid_absorption_ratio.to_bits()
            );
            assert_eq!(
                nuevo.net_iceberg_pressure.to_bits(),
                antiguo.net_iceberg_pressure.to_bits()
            );
            assert_eq!(nuevo.is_iceberg_active, antiguo.is_iceberg_active);
            assert_eq!(
                nuevo.conformal_band_scale.to_bits(),
                antiguo.conformal_band_scale.to_bits()
            );
        }
    }

    #[test]
    fn recorte_2_buffer_forest_48d_bit_a_bit() {
        let mut seed = 0x5555_6666_7777_8888u64;
        let forest_data = crate::ml_inference::NanoForestData {
            children_left: vec![1, -1, -1],
            children_right: vec![2, -1, -1],
            feature: vec![34, -1, -1],
            threshold: vec![0.0, 0.0, 0.0],
            value: vec![0.0, -0.4, 0.7],
            tree_offsets: vec![0, 3],
            init_score: 0.1,
        };
        let forest = crate::ml_inference::NanoForest::from_data(forest_data).unwrap();
        let mut fe = StatefulEngine::new();
        let especiales_f32 = [
            0.0f32,
            -0.0,
            1e-38,
            -1.5,
            2.75,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let especiales_f64 = [
            0.0f64,
            -0.0,
            -5.0,
            20.0,
            5000.0,
            100.0,
            18000.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];

        for caso in 0..2500usize {
            let price = 100.0 + next_unit_f64(&mut seed) * 20.0;
            let ts = 1_700_000_000_000u64 + caso as u64 * 250;
            fe.process_tick(price, next_unit_f64(&mut seed) * 10.0, ts);
            let bid_q = 1.0 + next_unit_f64(&mut seed) * 10.0;
            let ask_q = 1.0 + next_unit_f64(&mut seed) * 10.0;
            let obi = fe.update_ofi(price, price + 0.05, bid_q, ask_q);
            fe.update_macro_features(obi, 0.0, ts);

            let mut swing = fe.get_universal_features();
            if caso < 80 {
                swing[caso % 34] = especiales_f32[caso % especiales_f32.len()];
            }
            let mut omni = [0.0f64; 54];
            for slot in [21usize, 22, 23, 24] {
                omni[slot] = if caso < 80 {
                    especiales_f64[(caso + slot) % especiales_f64.len()]
                } else {
                    (next_unit_f64(&mut seed) - 0.1) * 20000.0
                };
            }

            let (vin_ant, mot_ant) = construir_buffer_forest_48d_antiguo(&swing, &fe, &omni);
            let spectral = fe.get_spectral_ml_features();
            let shared = GodEngineCore::construir_buffer_forest_48d(&swing, &spectral, &omni);

            for ((s, v), m) in shared.iter().zip(vin_ant.iter()).zip(mot_ant.iter()) {
                assert_eq!(s.to_bits(), v.to_bits());
                assert_eq!(s.to_bits(), m.to_bits());
            }
            let raw_ant = forest.predict_raw(&vin_ant);
            let raw_new = forest.predict_raw(&shared);
            assert_eq!(raw_new.0.to_bits(), raw_ant.0.to_bits());
            assert_eq!(raw_new.1.to_bits(), raw_ant.1.to_bits());

            let pred_ant = forest.predict(&mot_ant).map(f32::to_bits);
            let pred_new = forest.predict(&shared).map(f32::to_bits);
            assert_eq!(pred_new, pred_ant);
        }
    }

    #[test]
    fn recorte_3_proyeccion_espectral_bit_a_bit() {
        // El compilador puede elegir otro signo o carga para un NaN. Ni siquiera ±0 se relaja.
        let iguales = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        let otro_nan = f64::from_bits(0xfff8_0000_0000_0001);
        assert!(iguales(f64::NAN, otro_nan));
        assert!(!iguales(otro_nan, 1.0));
        assert!(!iguales(0.0, -0.0));
        assert!(!iguales(f64::INFINITY, f64::NEG_INFINITY));
        assert!(!iguales(1.0, f64::from_bits(1.0_f64.to_bits() + 1)));
        let mut seed = 0x9999_AAAA_BBBB_CCCCu64;
        let mut spec = quantum_arena::temporal_spectrum::TemporalSpectrum::new();
        let especiales = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.25,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];

        for caso in 0..2500usize {
            let price = 100.0 + ((caso % 97) as f64) * 0.15 + next_unit_f64(&mut seed);
            spec.update(price, 1_700_000_000_000u64 + caso as u64 * 500);
            if caso % 17 == 0 {
                for (k, scale) in spec.scales.iter_mut().enumerate() {
                    scale.signal = especiales[(caso + k) % especiales.len()];
                    scale.persistence = especiales[(caso + k * 3) % especiales.len()];
                    scale.epigenetic_gain = especiales[(caso + k * 5) % especiales.len()];
                }
            }

            let antiguo = proyectar_espectro_temporal_antiguo(&spec);
            let nuevo = GodEngineCore::proyectar_espectro_temporal(&spec);

            match (nuevo, antiguo) {
                (Some((s1, c1, m1)), Some((s0, c0, m0))) => {
                    for (campo, a, b) in [
                        ("señal", s1, s0),
                        ("concentración", c1, c0),
                        ("masa", m1, m0),
                    ] {
                        assert!(iguales(a, b), "caso {caso}, {campo}: {a:?} frente a {b:?}");
                    }
                }
                (None, None) => {}
                _ => panic!("divergencia Option en caso {caso}"),
            }
        }
    }

    #[test]
    fn recorte_4_build_54d_tensor_perezoso_bit_a_bit() {
        let _model_guard = crate::GlobalModelTestGuard::new();
        let mut seed = 0xDEAD_BEEF_CAFE_1234u64;
        let baseline = quantum_arena::genome::SuperGenotype::new_baseline(0.0002, 0.0005);
        let genome = quantum_arena::genome::SuperGenotype::from_vector(&baseline.to_vector());
        let arena = GlobalArena::from_genome_in_own_stack(1_000.0, &genome);
        let mut core = GodEngineCore::new_with_outcome_context(
            arena,
            outcome_context::OutcomeContext::IsolatedSimulation,
        );
        core.trazas_diagnosticas = false;

        let especiales = [
            0.0,
            -0.0,
            1e-6,
            100.0,
            5000.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];

        for caso in 0..2500usize {
            let price = 100.0 + next_unit_f64(&mut seed) * 50.0;
            let ts = 1_700_000_000_000u64 + caso as u64 * 300;
            let bid_q = if caso < 60 {
                especiales[caso % especiales.len()]
            } else {
                next_unit_f64(&mut seed) * 500.0
            };
            let ask_q = if caso < 60 {
                especiales[(caso + 3) % especiales.len()]
            } else {
                next_unit_f64(&mut seed) * 500.0
            };

            let fe = &mut core.feature_engines[0];
            fe.process_tick(price, next_unit_f64(&mut seed) * 5.0, ts);
            let obi = fe.update_ofi(price, price + 0.02, bid_q.max(0.0), ask_q.max(0.0));
            fe.update_macro_features(obi, 0.0, ts);

            let mut omni = [0.0f64; 54];
            for slot in [11usize, 14, 21, 22, 23, 24, 25, 26, 27, 30, 31, 33] {
                omni[slot] = if caso < 80 {
                    especiales[(caso + slot) % especiales.len()]
                } else {
                    (next_unit_f64(&mut seed) - 0.2) * 10000.0
                };
            }

            omni[40] = 60.0;

            let antiguo = build_54d_tensor_antiguo(&core, 0, bid_q, ask_q, price, &omni);
            let swing_feats = core.feature_engines[0].get_universal_features();
            let nuevo =
                core.build_54d_tensor_con_universales(0, &swing_feats, bid_q, ask_q, price, &omni);
            for (a, b) in nuevo.iter().zip(antiguo.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        crate::ml_inference::GLOBAL_FORESTS
            .store(std::sync::Arc::new(std::collections::HashMap::new()));
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("BTCUSDT"),
            quantum_arena::symbol_registry::get_official_binance_spec("ETHUSDT"),
        ]);
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into(), "ETHUSDT".into()]);
        quantum_arena::feed_health::clear();

        let omni_cero = [0.0f64; 54];
        for in_dim in [54usize, 34usize, 12usize] {
            let arena_l = GlobalArena::from_genome_in_own_stack(1_000.0, &genome);
            let mut core_l = GodEngineCore::new_with_outcome_context(
                arena_l,
                outcome_context::OutcomeContext::IsolatedSimulation,
            );
            core_l.trazas_diagnosticas = false;
            let mut nn_btc = dark_alpha_engine::DarkAlphaEngine::new(in_dim, 8, 4);
            nn_btc.init_buffers();
            core_l.swing_nn = Some(nn_btc.clone());

            core_l.process_event(
                0,
                true,
                false,
                false,
                60_000.0,
                1.0,
                60_000.0,
                60_001.0,
                10.0,
                10.0,
                0.0,
                0.0,
                1_700_000_010_000,
                false,
                &omni_cero,
                false,
            );
            core_l.process_event(
                1,
                true,
                false,
                false,
                3_000.0,
                1.0,
                3_000.0,
                3_001.0,
                10.0,
                10.0,
                0.0,
                0.0,
                1_700_000_011_000,
                false,
                &omni_cero,
                false,
            );
            let ml_eth = core_l
                .arena
                .registry
                .get_for_coin_strict(1, "ml_prob")
                .expect("ml_prob ETHUSDT");
            assert_eq!(ml_eth.to_bits(), 0.5f64.to_bits());
            let ml_btc = core_l
                .arena
                .registry
                .get_for_coin_strict(0, "ml_prob")
                .expect("ml_prob BTCUSDT");
            assert!(ml_btc.is_finite() && (0.0..=1.0).contains(&ml_btc));
            if in_dim == 54 {
                let mut nn_ref = nn_btc;
                let t_ref = build_54d_tensor_antiguo(&core_l, 0, 10.0, 10.0, 60_000.5, &omni_cero);
                let p_ref = nn_ref.predict_for_coin(0, &t_ref).expect("pred ref 54d");
                assert_eq!(ml_btc.to_bits(), p_ref.to_bits());
            }
        }
    }

    /// Slots 45 (us10Y) y 47 (WTI): el tensor lee omni[25] y omni[27] con la
    /// lectura original de cada slot y sirve 0.0 estricto si el dato falta, no
    /// es positivo o no es finito. El armado y su copia de paridad coinciden
    /// bit a bit; los vecinos y el slot 49 (fed_rate, sin productor) no cambian.
    #[test]
    fn macro_slots_45_y_47_llegan_al_tensor_presente_ausente_y_no_finito() {
        let _model_guard = crate::GlobalModelTestGuard::new();
        let baseline = quantum_arena::genome::SuperGenotype::new_baseline(0.0002, 0.0005);
        let genome = quantum_arena::genome::SuperGenotype::from_vector(&baseline.to_vector());
        let arena = GlobalArena::from_genome_in_own_stack(1_000.0, &genome);
        let core = GodEngineCore::new_with_outcome_context(
            arena,
            outcome_context::OutcomeContext::IsolatedSimulation,
        );

        // Tensor del armado, tras comprobar que la copia de paridad da los
        // mismos bits. Vecinos y slot 49 cargados para ver que no se mueven.
        let ambas = |us10y: f64, wti: f64| -> [f64; 54] {
            let mut omni = [0.0f64; 54];
            omni[25] = us10y;
            omni[27] = wti;
            omni[29] = 5.5;
            omni[24] = 20.0;
            omni[26] = 2500.0;
            let nuevo = core.build_54d_tensor(0, 10.0, 10.0, 100.0, &omni);
            let antiguo = build_54d_tensor_antiguo(&core, 0, 10.0, 10.0, 100.0, &omni);
            for (a, b) in nuevo.iter().zip(antiguo.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "omni[25]={us10y} omni[27]={wti}");
            }
            nuevo
        };

        // Dato presente: lectura original de cada serie (4.3 / 4.0 y 72 / 80).
        let t = ambas(4.3, 72.0);
        assert!((t[45] - 1.075).abs() < 1e-9, "tensor[45]={}", t[45]);
        assert!((t[47] - 0.9).abs() < 1e-9, "tensor[47]={}", t[47]);

        // Dato presente con recorte del slot: 40 / 4 = 10 recortado a 5 y
        // 4 / 80 = 0.05 recortado a 0.2.
        let t = ambas(40.0, 4.0);
        assert!((t[45] - 5.0).abs() < 1e-9, "tensor[45]={}", t[45]);
        assert!((t[47] - 0.2).abs() < 1e-9, "tensor[47]={}", t[47]);

        // Dato ausente, no positivo o no finito en una serie: ese slot vale
        // 0.0 estricto y el otro conserva el suyo.
        for valor in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let t = ambas(valor, 80.0);
            assert_eq!(t[45].to_bits(), 0.0f64.to_bits(), "omni[25]={valor}");
            assert!((t[47] - 1.0).abs() < 1e-9, "omni[25]={valor}");

            let t = ambas(4.0, valor);
            assert!((t[45] - 1.0).abs() < 1e-9, "omni[27]={valor}");
            assert_eq!(t[47].to_bits(), 0.0f64.to_bits(), "omni[27]={valor}");
        }

        // Vecinos y slot 49 sin cambio (20 / 20, 2500 / 2500 y fed_rate muerto).
        let t = ambas(4.3, 72.0);
        assert!((t[44] - 1.0).abs() < 1e-9, "tensor[44]={}", t[44]);
        assert!((t[46] - 1.0).abs() < 1e-9, "tensor[46]={}", t[46]);
        assert_eq!(
            t[49].to_bits(),
            0.0f64.to_bits(),
            "el slot 49 sigue sin productor"
        );
    }

    /// Slot 49: el funding de OKX (omni[13], tasa por fracción) llega al
    /// tensor con la escala x10.000 del slot 48 y 0.0 estricto si no es
    /// finito; el armado y su copia de paridad coinciden bit a bit.
    #[test]
    fn funding_okx_slot_49_escala_y_paridad_bit_a_bit() {
        let _model_guard = crate::GlobalModelTestGuard::new();
        let baseline = quantum_arena::genome::SuperGenotype::new_baseline(0.0002, 0.0005);
        let genome = quantum_arena::genome::SuperGenotype::from_vector(&baseline.to_vector());
        let arena = GlobalArena::from_genome_in_own_stack(1_000.0, &genome);
        let core = GodEngineCore::new_with_outcome_context(
            arena,
            outcome_context::OutcomeContext::IsolatedSimulation,
        );

        // Las dos vías con el mismo omni: bits iguales en los 54 slots.
        let ambas = |tasa: f64| -> [f64; 54] {
            let mut omni = [0.0f64; 54];
            omni[13] = tasa;
            let nuevo = core.build_54d_tensor(0, 10.0, 10.0, 100.0, &omni);
            let antiguo = build_54d_tensor_antiguo(&core, 0, 10.0, 10.0, 100.0, &omni);
            for (a, b) in nuevo.iter().zip(antiguo.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "omni[13]={tasa}");
            }
            nuevo
        };

        // -1,3e-5 x 10.000 = -0,13 exacto en el slot 49.
        let t = ambas(-1.3e-5);
        assert_eq!(
            t[49].to_bits(),
            (-0.13f64).to_bits(),
            "tensor[49]={}",
            t[49]
        );
        // Sin dato: 0.0 estricto.
        assert_eq!(ambas(0.0)[49].to_bits(), 0.0f64.to_bits());
        // No finito: 0.0 estricto, sin propagar NaN ni infinito.
        for valor in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                ambas(valor)[49].to_bits(),
                0.0f64.to_bits(),
                "omni[13]={valor}"
            );
        }
        // El vecino 48 (funding de Binance) no se mueve.
        assert_eq!(ambas(-1.3e-5)[48].to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn recorte_6_claves_muertas_ausentes_y_vivas_publicadas() {
        let _model_guard = crate::GlobalModelTestGuard::new();
        crate::ml_inference::GLOBAL_FORESTS
            .store(std::sync::Arc::new(std::collections::HashMap::new()));
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("BTCUSDT"),
            quantum_arena::symbol_registry::get_official_binance_spec("ETHUSDT"),
        ]);
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into(), "ETHUSDT".into()]);
        quantum_arena::feed_health::clear();

        let data = crate::ml_inference::NanoForestData {
            children_left: vec![1, -1, -1],
            children_right: vec![2, -1, -1],
            feature: vec![0, -1, -1],
            threshold: vec![0.0, 0.0, 0.0],
            value: vec![0.0, -0.2, 0.4],
            tree_offsets: vec![0, 3],
            init_score: 0.0,
        };
        crate::ml_inference::NanoForest::store_global(
            "BTCUSDT_MOTOR",
            crate::ml_inference::NanoForest::from_data(data.clone()).unwrap(),
        );
        crate::ml_inference::NanoForest::store_global(
            "BTCUSDT_VOL",
            crate::ml_inference::NanoForest::from_data(data).unwrap(),
        );

        let baseline = quantum_arena::genome::SuperGenotype::new_baseline(0.0002, 0.0005);
        let genome = quantum_arena::genome::SuperGenotype::from_vector(&baseline.to_vector());
        let arena = GlobalArena::from_genome_in_own_stack(1_000.0, &genome);
        let mut core = GodEngineCore::new_with_outcome_context(
            arena,
            outcome_context::OutcomeContext::IsolatedSimulation,
        );
        core.swing_nn = None;
        core.trazas_diagnosticas = false;

        for idx in 0..5u64 {
            let price = 60_000.0 + idx as f64 * 10.0;
            core.process_event(
                0,
                true,
                false,
                false,
                price,
                2.5,
                price,
                price + 1.0,
                12.0,
                8.0,
                0.2,
                0.0,
                1_700_000_000_000 + idx * 1_000,
                false,
                &[0.0; 54],
                false,
            );
        }

        core.process_event(
            1,
            true,
            false,
            false,
            3_000.0,
            1.5,
            3_000.0,
            3_001.0,
            10.0,
            10.0,
            0.0,
            0.0,
            1_700_000_005_000,
            false,
            &[0.0; 54],
            false,
        );

        let reg = &core.arena.registry;
        assert_eq!(reg.get_for_coin_strict(1, "vol_forecast_pct"), Some(0.0));
        for viva in [
            "mid_price",
            "order_book_imbalance",
            "orderbook_imbalance",
            "cvpin",
            "hurst_exponent",
            "atr_pct",
            "hawkes_intensity",
            "hidden_liquidity_pressure",
            "vol_forecast_pct",
            "ml_prob",
            "ml_prob_motor",
            "ml_model_base",
            "conformal_alpha_gauge",
            "conformal_accept_long",
            "conformal_accept_short",
        ] {
            assert!(
                reg.get_for_coin_strict(0, viva).is_some(),
                "clave viva faltante: {viva}"
            );
        }

        for muerta in [
            "shannon_entropy",
            "global_hurst",
            "relative_atr_pct",
            "vpin",
            "vpin_toxicity",
            "order_flow_vpin",
            "hawkes_branching",
            "conformal_alpha_gauge_short",
        ] {
            assert!(reg.get_value_fast(muerta).is_none(), "global {muerta}");
            assert!(
                reg.get_for_coin_strict(0, muerta).is_none(),
                "coin {muerta}"
            );
            assert!(
                reg.get_scoped_strict("BTCUSDT", muerta).is_none(),
                "scoped {muerta}"
            );
            assert!(
                reg.get_for_coin_strict(1, muerta).is_none(),
                "coin eth {muerta}"
            );
            assert!(
                reg.get_scoped_strict("ETHUSDT", muerta).is_none(),
                "scoped eth {muerta}"
            );
        }
    }
}

#[cfg(test)]
mod setreg1_recortes_bit_a_bit_tests {
    //! SETREG1: las escrituras retiradas del camino por tick no dejan rastro
    //! en el registro y las 3 cacheadas escriben bit a bit lo mismo que la
    //! via sin cache (antiguo).
    use super::*;

    /// Las 26 claves `reg3!` retiradas de `orden_registro_geom` (0 lectores
    /// verificados en todo el workspace).
    const QUITADAS_REG3: [&str; 26] = [
        "higher_trend",
        "cvd_z",
        "yang_mills_wilson_loop",
        "yang_mills_holonomy",
        "yang_mills_commutator_norm",
        "kahler_ricci_scalar",
        "kahler_hodge_1_1_energy",
        "kahler_potential",
        "kahler_calabi_yau_flatness",
        "kahler_calabi_yau_distance",
        "riemann_gue_gap_ratio",
        "riemann_gue_repulsion",
        "riemann_montgomery_corr",
        "riemann_dyson_rigidity",
        "riemann_critical_stability",
        "bsd_discriminant",
        "bsd_l_value_at_one",
        "bsd_frobenius_trace",
        "bsd_analytic_rank",
        "bsd_non_singularity",
        "navier_energy_dissipation",
        "koopman_modulo",
        "koopman_angulo",
        "koopman_bifurcacion",
        "quantum_delta_s",
        "quantum_entropy",
    ];

    /// Escrituras de ambito moneda retiradas (`regc!` y `set_for_coin`).
    const QUITADAS_COIN: [&str; 4] = [
        "multifractal_d0",
        "multifractal_ancho_falpha",
        "multifractal_d0_sd",
        "qo_613_gate_cerrado_capital",
    ];

    #[test]
    fn setreg1_claves_retiradas_ausentes_y_vivas_publicadas() {
        let _model_guard = crate::GlobalModelTestGuard::new();
        crate::ml_inference::GLOBAL_FORESTS
            .store(std::sync::Arc::new(std::collections::HashMap::new()));
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("BTCUSDT"),
            quantum_arena::symbol_registry::get_official_binance_spec("ETHUSDT"),
        ]);
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into(), "ETHUSDT".into()]);
        quantum_arena::feed_health::clear();

        let baseline = quantum_arena::genome::SuperGenotype::new_baseline(0.0002, 0.0005);
        let genome = quantum_arena::genome::SuperGenotype::from_vector(&baseline.to_vector());
        let arena = GlobalArena::from_genome_in_own_stack(1_000.0, &genome);
        let mut core = GodEngineCore::new_with_outcome_context(
            arena,
            outcome_context::OutcomeContext::IsolatedSimulation,
        );
        core.swing_nn = None;
        core.trazas_diagnosticas = false;

        for idx in 0..5u64 {
            let price = 60_000.0 + idx as f64 * 10.0;
            core.process_event(
                0,
                true,
                false,
                false,
                price,
                2.5,
                price,
                price + 1.0,
                12.0,
                8.0,
                0.2,
                0.0,
                1_700_000_000_000 + idx * 1_000,
                false,
                &[0.0; 54],
                false,
            );
        }
        core.process_event(
            1,
            true,
            false,
            false,
            3_000.0,
            1.5,
            3_000.0,
            3_001.0,
            10.0,
            10.0,
            0.0,
            0.0,
            1_700_000_005_000,
            false,
            &[0.0; 54],
            false,
        );

        let reg = &core.arena.registry;

        // Control positivo: escrituras que quedan siguen publicando y la
        // coherencia rho_tau cacheada escribe un valor finito.
        for viva in ["mid_price", "order_book_imbalance", "cvpin", "atr_pct"] {
            assert!(
                reg.get_for_coin_strict(0, viva).is_some(),
                "clave viva faltante: {viva}"
            );
        }
        assert!(
            reg.get_for_coin_or(0, "qo_613_rho_tau", f64::NAN)
                .is_finite(),
            "qo_613_rho_tau cacheada debe seguir publicando un valor finito"
        );

        for muerta in QUITADAS_REG3 {
            assert!(reg.get_value_fast(muerta).is_none(), "global {muerta}");
            assert!(
                reg.get_for_coin_strict(0, muerta).is_none(),
                "coin {muerta}"
            );
            assert!(
                reg.get_scoped_strict("BTCUSDT", muerta).is_none(),
                "scoped {muerta}"
            );
            assert!(
                reg.get_for_coin_strict(1, muerta).is_none(),
                "coin eth {muerta}"
            );
            assert!(
                reg.get_scoped_strict("ETHUSDT", muerta).is_none(),
                "scoped eth {muerta}"
            );
        }
        for muerta in QUITADAS_COIN {
            assert!(
                reg.get_for_coin_strict(0, muerta).is_none(),
                "coin {muerta}"
            );
            assert!(
                reg.get_for_coin_strict(1, muerta).is_none(),
                "coin eth {muerta}"
            );
        }
    }

    #[test]
    fn setreg1_cacheadas_bit_a_bit_contra_antiguo() {
        let arena = GlobalArena::build_in_own_stack(13.0);
        let reg = &arena.registry;
        let mut caches = RegCaches::new(2);

        // qo_613_rho_tau: `publicar_coherencia` (antiguo) vs `_cached`,
        // misma entrada y misma salida en bits para toda tau.
        let ma = quantum_arena::espectral_multiactivo::EspectralMultiactivo::new(3);
        for tau in [0.0_f64, -1.0, f64::NAN, 30_000.0, 86_400_000.0] {
            crate::evidence_publication::publicar_coherencia(reg, &ma, 0, tau);
            crate::evidence_publication::publicar_coherencia_cached(reg, &ma, 1, tau, &mut caches);
            assert_eq!(
                reg.get_for_coin_or(0, "qo_613_rho_tau", f64::NAN).to_bits(),
                reg.get_for_coin_or(1, "qo_613_rho_tau", f64::NAN).to_bits(),
                "tau={tau}"
            );
        }

        // hebbian_weight: `set("{sym}_hebbian_weight")` (antiguo) vs
        // `reg_set_s` (nuevo): misma clave global y mismos bits.
        let sym_gen = quantum_arena::symbol_registry::generacion();
        reg.set("SETREG1A_hebbian_weight", 1.2345);
        reg_set_s(
            reg,
            &mut caches,
            0,
            "SETREG1B",
            sym_gen,
            "hebbian_weight",
            1.2345,
        );
        assert_eq!(
            reg.get_value_fast("SETREG1A_hebbian_weight")
                .unwrap()
                .to_bits(),
            reg.get_value_fast("SETREG1B_hebbian_weight")
                .unwrap()
                .to_bits()
        );
        assert_eq!(
            reg.get_scoped_strict("SETREG1B", "hebbian_weight")
                .unwrap()
                .to_bits(),
            1.2345_f64.to_bits()
        );
    }
}

#[cfg(test)]
mod setreg2_ambitos_bit_a_bit_tests {
    use super::*;
    use omniscient_registry::OmniscientRegistry;

    struct MiniArenaTest {
        registry: OmniscientRegistry,
    }

    struct EscritorRegistroTest {
        arena: MiniArenaTest,
        reg_caches: RegCaches,
        reg_read_caches: RegReadCaches,
    }

    impl EscritorRegistroTest {
        fn new(n_coins: usize) -> Self {
            Self {
                arena: MiniArenaTest {
                    registry: OmniscientRegistry::new(),
                },
                reg_caches: RegCaches::new(n_coins),
                reg_read_caches: RegReadCaches::new(n_coins),
            }
        }
    }

    const REGC_KEYS: [&str; 6] = [
        "conformal_alpha_gauge",
        "conformal_gamma_aci",
        "conformal_ym_alignment_long",
        "conformal_ym_alignment_short",
        "conformal_gauge_veto_long",
        "conformal_gauge_veto_short",
    ];

    const REGG_KEYS: [&str; 4] = [
        "ema_trend",
        "yang_mills_action",
        "hodge_gradient_energy",
        "hodge_curl_energy",
    ];

    const REGS_KEYS: [&str; 1] = ["statarb_beta"];

    const REGGC_KEYS: [&str; 15] = [
        "price_acceleration",
        "ml_prob",
        "conformal_p_value",
        "conformal_p_value_short",
        "hodge_curl_share",
        "tda_betti_0",
        "tda_betti_1",
        "tda_persistent_entropy",
        "tda_void_risk",
        "red_team_compound_risk",
        "red_team_clearance_long",
        "red_team_clearance_short",
        "red_team_veto_long",
        "red_team_veto_short",
        "navier_reynolds_number",
    ];

    #[inline]
    fn opt_bits(v: Option<f64>) -> Option<u64> {
        v.map(f64::to_bits)
    }

    fn aplicar_paso_26_claves(
        old: &mut EscritorRegistroTest,
        new: &mut EscritorRegistroTest,
        cid: usize,
        sym: &str,
        sym_gen: u64,
        base_val: f64,
        escalar: bool,
    ) {
        let mut idx = 0usize;
        let mut next_val = || {
            idx += 1;
            if escalar {
                base_val + (idx as f64) * 0.0125
            } else {
                base_val
            }
        };

        for &key in &REGC_KEYS {
            let v = next_val();
            reg3!(old, cid, sym, sym_gen, key, v);
            regc!(new, cid, key, v);
        }
        for &key in &REGG_KEYS {
            let v = next_val();
            reg3!(old, cid, sym, sym_gen, key, v);
            regg!(new, key, v);
        }
        for &key in &REGS_KEYS {
            let v = next_val();
            reg3!(old, cid, sym, sym_gen, key, v);
            regs!(new, cid, sym, sym_gen, key, v);
        }
        for &key in &REGGC_KEYS {
            let v = next_val();
            reg3!(old, cid, sym, sym_gen, key, v);
            reggc!(new, cid, key, v);
        }
    }

    fn assert_paridad_lectores_paso(
        paso: &str,
        old: &mut EscritorRegistroTest,
        new: &mut EscritorRegistroTest,
    ) {
        let coins = [0usize, 1, 2];
        let syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", ""];

        for &cid in &coins {
            for &key in &REGC_KEYS {
                assert_eq!(
                    old.arena
                        .registry
                        .get_for_coin_strict_or(cid, key, f64::NAN)
                        .to_bits(),
                    new.arena
                        .registry
                        .get_for_coin_strict_or(cid, key, f64::NAN)
                        .to_bits(),
                    "paso={paso} key={key} cid={cid} get_for_coin_strict_or"
                );
                assert_eq!(
                    opt_bits(old.arena.registry.get_for_coin_strict(cid, key)),
                    opt_bits(new.arena.registry.get_for_coin_strict(cid, key)),
                    "paso={paso} key={key} cid={cid} get_for_coin_strict"
                );
                assert!(
                    new.arena.registry.get_value_fast(key).is_none(),
                    "paso={paso} regc! no debe escribir global para {key}"
                );
                for &sym in &syms {
                    assert!(
                        new.arena.registry.get_scoped_strict(sym, key).is_none(),
                        "paso={paso} regc! no debe escribir simbolo '{sym}' para {key}"
                    );
                }
            }

            for &key in &REGG_KEYS {
                for &def in &[0.0f64, -1.0f64] {
                    assert_eq!(
                        old.arena.registry.get_value_or(key, def).to_bits(),
                        new.arena.registry.get_value_or(key, def).to_bits(),
                        "paso={paso} key={key} def={def} get_value_or"
                    );
                }
                assert!(
                    new.arena.registry.get_for_coin_strict(cid, key).is_none(),
                    "paso={paso} regg! no debe escribir coin {cid} para {key}"
                );
                for &sym in &syms {
                    assert!(
                        new.arena.registry.get_scoped_strict(sym, key).is_none(),
                        "paso={paso} regg! no debe escribir simbolo '{sym}' para {key}"
                    );
                }
            }

            for &key in &REGS_KEYS {
                for &sym in &syms {
                    assert_eq!(
                        opt_bits(old.arena.registry.get_scoped_strict(sym, key)),
                        opt_bits(new.arena.registry.get_scoped_strict(sym, key)),
                        "paso={paso} key={key} sym='{sym}' get_scoped_strict"
                    );
                }
                assert!(
                    new.arena.registry.get_value_fast(key).is_none(),
                    "paso={paso} regs! no debe escribir global para {key}"
                );
                assert!(
                    new.arena.registry.get_for_coin_strict(cid, key).is_none(),
                    "paso={paso} regs! no debe escribir coin {cid} para {key}"
                );
            }

            for &key in &REGGC_KEYS {
                assert_eq!(
                    old.arena.registry.get_for_coin_or(cid, key, 0.0).to_bits(),
                    new.arena.registry.get_for_coin_or(cid, key, 0.0).to_bits(),
                    "paso={paso} key={key} cid={cid} get_for_coin_or(0.0)"
                );
                assert_eq!(
                    old.arena.registry.get_for_coin_or(cid, key, -1.0).to_bits(),
                    new.arena.registry.get_for_coin_or(cid, key, -1.0).to_bits(),
                    "paso={paso} key={key} cid={cid} get_for_coin_or(-1.0)"
                );
                assert_eq!(
                    old.arena
                        .registry
                        .get_for_coin_strict_or(cid, key, f64::NAN)
                        .to_bits(),
                    new.arena
                        .registry
                        .get_for_coin_strict_or(cid, key, f64::NAN)
                        .to_bits(),
                    "paso={paso} key={key} cid={cid} get_for_coin_strict_or"
                );
                assert_eq!(
                    opt_bits(old.arena.registry.get_for_coin_strict(cid, key)),
                    opt_bits(new.arena.registry.get_for_coin_strict(cid, key)),
                    "paso={paso} key={key} cid={cid} get_for_coin_strict"
                );
                assert_eq!(
                    old.arena.registry.get_value_or(key, 0.0).to_bits(),
                    new.arena.registry.get_value_or(key, 0.0).to_bits(),
                    "paso={paso} key={key} get_value_or(0.0)"
                );
                assert_eq!(
                    old.arena.registry.get_value_or(key, -1.0).to_bits(),
                    new.arena.registry.get_value_or(key, -1.0).to_bits(),
                    "paso={paso} key={key} get_value_or(-1.0)"
                );
                assert_eq!(
                    regr_co!(old, cid, key, 0.0).to_bits(),
                    regr_co!(new, cid, key, 0.0).to_bits(),
                    "paso={paso} key={key} cid={cid} regr_co!(0.0)"
                );
                for &sym in &syms {
                    assert!(
                        new.arena.registry.get_scoped_strict(sym, key).is_none(),
                        "paso={paso} reggc! no debe escribir simbolo '{sym}' para {key}"
                    );
                }
            }
        }
    }

    #[test]
    fn setreg2_paridad_bit_a_bit_26_claves_todas_secuencias() {
        let mut old = EscritorRegistroTest::new(4);
        let mut new = EscritorRegistroTest::new(4);
        let gen_inicial = quantum_arena::symbol_registry::generacion();

        // 1. Frio total y primer tick en moneda 0 (deja monedas 1 y 2 sin tocar)
        assert_paridad_lectores_paso("frio_inicial", &mut old, &mut new);
        aplicar_paso_26_claves(&mut old, &mut new, 0, "BTCUSDT", gen_inicial, 0.25, true);
        assert_paridad_lectores_paso("frio_post_coin0", &mut old, &mut new);

        // 2. Multi-moneda en moneda 1
        aplicar_paso_26_claves(&mut old, &mut new, 1, "ETHUSDT", gen_inicial, -0.45, true);
        assert_paridad_lectores_paso("multi_moneda_coin1", &mut old, &mut new);

        // 3. Cambio de simbolo en moneda 0 con guarda de sym_gen caducada y renovada
        let _guard = crate::GlobalModelTestGuard::new();
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("SOLUSDT"),
            quantum_arena::symbol_registry::get_official_binance_spec("ETHUSDT"),
        ]);
        quantum_arena::symbols::update_dynamic_universe(vec!["SOLUSDT".into(), "ETHUSDT".into()]);
        let gen_nueva = quantum_arena::symbol_registry::generacion();
        assert_ne!(gen_nueva, gen_inicial);

        aplicar_paso_26_claves(&mut old, &mut new, 0, "SOLUSDT", gen_inicial, 0.85, true);
        assert_paridad_lectores_paso("cambio_simbolo_sym_gen_caduca", &mut old, &mut new);

        aplicar_paso_26_claves(&mut old, &mut new, 0, "SOLUSDT", gen_nueva, 0.62, true);
        assert_paridad_lectores_paso("cambio_simbolo_sym_gen_nueva", &mut old, &mut new);

        // 4. Moneda sin simbolo (sym == "") en coin 1 y coin 2
        aplicar_paso_26_claves(&mut old, &mut new, 1, "", gen_nueva, -0.18, true);
        aplicar_paso_26_claves(&mut old, &mut new, 2, "", gen_nueva, 0.91, true);
        assert_paridad_lectores_paso("moneda_sin_simbolo", &mut old, &mut new);

        // 5. NaN / +Inf / -Inf (incluye fallback C->G cuando coin0=NaN y coin1=finito)
        aplicar_paso_26_claves(&mut old, &mut new, 0, "SOLUSDT", gen_nueva, f64::NAN, false);
        assert_paridad_lectores_paso("nan_coin0", &mut old, &mut new);

        aplicar_paso_26_claves(&mut old, &mut new, 1, "ETHUSDT", gen_nueva, 0.33, true);
        assert_paridad_lectores_paso("nan_coin0_finito_coin1_fallback", &mut old, &mut new);

        aplicar_paso_26_claves(
            &mut old,
            &mut new,
            1,
            "ETHUSDT",
            gen_nueva,
            f64::INFINITY,
            false,
        );
        assert_paridad_lectores_paso("inf_coin1", &mut old, &mut new);

        aplicar_paso_26_claves(
            &mut old,
            &mut new,
            0,
            "",
            gen_nueva,
            f64::NEG_INFINITY,
            false,
        );
        assert_paridad_lectores_paso("neg_inf_coin0_sin_simbolo", &mut old, &mut new);

        // 6. Recuperacion finita tras NaN/Inf
        aplicar_paso_26_claves(&mut old, &mut new, 0, "BTCUSDT", gen_nueva, 0.44, true);
        aplicar_paso_26_claves(&mut old, &mut new, 1, "ETHUSDT", gen_nueva, -0.11, true);
        assert_paridad_lectores_paso("recuperacion_finita", &mut old, &mut new);
    }

    #[test]
    fn setreg2_integracion_god_engine_core_ambitos_reales() {
        let _guard = crate::GlobalModelTestGuard::new();
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("BTCUSDT"),
            quantum_arena::symbol_registry::get_official_binance_spec("ETHUSDT"),
        ]);
        quantum_arena::symbols::update_dynamic_universe(vec!["BTCUSDT".into(), "ETHUSDT".into()]);
        quantum_arena::feed_health::clear();

        let baseline = quantum_arena::genome::SuperGenotype::new_baseline(0.0002, 0.0005);
        let genome = quantum_arena::genome::SuperGenotype::from_vector(&baseline.to_vector());
        let arena = GlobalArena::from_genome_in_own_stack(1_000.0, &genome);
        arena
            .config
            .observed_fees_required
            .store(false, Ordering::Relaxed);
        arena
            .config
            .live_maker_fee
            .store(1.0 / 8192.0, Ordering::Relaxed);
        arena
            .config
            .live_taker_fee
            .store(1.0 / 2048.0, Ordering::Relaxed);

        let mut core = GodEngineCore::new_auxiliar(Arc::clone(&arena));
        core.swing_nn = None;
        let omni = [0.0f64; 54];

        // Fase 1: frio en BTCUSDT (coin 0), coin 1 (ETHUSDT) aun no tickea
        core.process_tick_dual(
            0,
            60_000.0,
            60_001.0,
            12.0,
            10.0,
            1_700_000_001_000,
            &omni,
            false,
            true,
        );

        let reg = &core.arena.registry;
        for &k in &REGC_KEYS {
            assert!(
                reg.get_for_coin_strict(0, k).is_some(),
                "regc! debe escribir coin 0: {k}"
            );
            assert!(
                reg.get_value_fast(k).is_none(),
                "regc! no debe escribir global: {k}"
            );
            assert!(
                reg.get_scoped_strict("BTCUSDT", k).is_none(),
                "regc! no debe escribir BTCUSDT: {k}"
            );
        }
        for &k in &REGG_KEYS {
            assert!(
                reg.get_value_fast(k).is_some(),
                "regg! debe escribir global: {k}"
            );
            assert!(
                reg.get_for_coin_strict(0, k).is_none(),
                "regg! no debe escribir coin 0: {k}"
            );
            assert!(
                reg.get_scoped_strict("BTCUSDT", k).is_none(),
                "regg! no debe escribir BTCUSDT: {k}"
            );
        }
        for &k in &REGS_KEYS {
            assert!(
                reg.get_scoped_strict("BTCUSDT", k).is_some(),
                "regs! debe escribir BTCUSDT: {k}"
            );
            assert!(
                reg.get_value_fast(k).is_none(),
                "regs! no debe escribir global: {k}"
            );
            assert!(
                reg.get_for_coin_strict(0, k).is_none(),
                "regs! no debe escribir coin 0: {k}"
            );
        }
        for &k in &REGGC_KEYS {
            assert!(
                reg.get_value_fast(k).is_some(),
                "reggc! debe escribir global: {k}"
            );
            assert!(
                reg.get_for_coin_strict(0, k).is_some(),
                "reggc! debe escribir coin 0: {k}"
            );
            assert!(
                reg.get_scoped_strict("BTCUSDT", k).is_none(),
                "reggc! no debe escribir BTCUSDT: {k}"
            );
            // Moneda 1 fria cae al ambito global en lecturas C->G
            assert_eq!(
                reg.get_for_coin_or(1, k, f64::NAN).to_bits(),
                reg.get_value_or(k, f64::NAN).to_bits(),
                "reggc! coin 1 fria debe caer a global: {k}"
            );
        }
        for &k in &[
            "price_velocity",
            "conformal_alpha",
            "ema_trend_swing",
            "statarb_ou_zscore",
            "navier_laminar_share",
        ] {
            assert!(
                reg.get_value_fast(k).is_some(),
                "reg3! conserva global: {k}"
            );
            assert!(
                reg.get_for_coin_strict(0, k).is_some(),
                "reg3! conserva coin 0: {k}"
            );
            assert!(
                reg.get_scoped_strict("BTCUSDT", k).is_some(),
                "reg3! conserva BTCUSDT: {k}"
            );
        }

        // Fase 2: cambio de simbolo en slot 0 -> SOLUSDT
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::get_official_binance_spec("SOLUSDT"),
            quantum_arena::symbol_registry::get_official_binance_spec("ETHUSDT"),
        ]);
        quantum_arena::symbols::update_dynamic_universe(vec!["SOLUSDT".into(), "ETHUSDT".into()]);
        core.process_tick_dual(
            0,
            150.0,
            150.1,
            20.0,
            18.0,
            1_700_000_002_000,
            &omni,
            false,
            true,
        );

        let reg = &core.arena.registry;
        assert!(reg.get_scoped_strict("SOLUSDT", "statarb_beta").is_some());
        assert!(reg.get_value_fast("statarb_beta").is_none());
        assert!(reg.get_for_coin_strict(0, "statarb_beta").is_none());
        for &k in &REGC_KEYS {
            assert!(reg.get_scoped_strict("SOLUSDT", k).is_none());
        }
        for &k in &REGG_KEYS {
            assert!(reg.get_scoped_strict("SOLUSDT", k).is_none());
        }
        for &k in &REGGC_KEYS {
            assert!(reg.get_scoped_strict("SOLUSDT", k).is_none());
        }

        // Fase 3: moneda sin simbolo (slot 1 con "") sobre el mismo nucleo
        quantum_arena::symbols::update_dynamic_universe(vec!["SOLUSDT".into(), String::new()]);
        core.process_tick_dual(
            1,
            3_000.0,
            3_001.0,
            8.0,
            9.0,
            1_700_000_003_000,
            &omni,
            false,
            true,
        );

        let reg = &core.arena.registry;
        assert!(reg.get_scoped_strict("", "statarb_beta").is_none());
        for &k in &REGC_KEYS {
            assert!(reg.get_for_coin_strict(1, k).is_some());
            assert!(reg.get_value_fast(k).is_none());
        }
        for &k in &REGGC_KEYS {
            assert!(reg.get_for_coin_strict(1, k).is_some());
            assert!(reg.get_value_fast(k).is_some());
            assert!(reg.get_scoped_strict("", k).is_none());
        }
        for &k in &["price_velocity", "conformal_alpha", "statarb_ou_zscore"] {
            assert!(reg.get_for_coin_strict(1, k).is_some());
            assert!(reg.get_scoped_strict("", k).is_none());
        }
    }
}

#[cfg(test)]
mod reg3_dedup_tests {
    //! REG3 r2: paridad bit a bit de `reg_set_g` / `reg_set_c` / `reg_set_s` /
    //! `reg_set_gc` / `reg_set_sn` (macros `regg!` / `regc!` / `reg3!` /
    //! `reggc!` / `regs!`) con deduplicacion frente al camino antiguo sin
    //! deduplicacion, verificando todos los lectores (incluidos los cacheados de
    //! REG2), manejo de `generation`, `sym_gen`, moneda nueva, `-0.0`/`+0.0`,
    //! `NaN`, `Parameter::timestamp` y exclusiones `(1c)`.
    use super::*;

    struct RegCoinCacheAntiguo {
        moneda: [Option<omniscient_registry::ParameterHandle>; REG_KEY_COUNT],
        sym_gen: u64,
        simbolo: [Option<omniscient_registry::ParameterHandle>; REG_KEY_COUNT],
    }

    impl RegCoinCacheAntiguo {
        fn new() -> Self {
            Self {
                moneda: std::array::from_fn(|_| None),
                sym_gen: 0,
                simbolo: std::array::from_fn(|_| None),
            }
        }
    }

    struct RegCachesAntiguo {
        global: [Option<omniscient_registry::ParameterHandle>; REG_KEY_COUNT],
        coin: Vec<RegCoinCacheAntiguo>,
    }

    impl RegCachesAntiguo {
        fn new(n_coins: usize) -> Self {
            Self {
                global: std::array::from_fn(|_| None),
                coin: (0..n_coins).map(|_| RegCoinCacheAntiguo::new()).collect(),
            }
        }
    }

    /// Copia literal del camino anterior sin deduplicacion para ambito global.
    fn reg_set_g_antiguo(
        reg: &omniscient_registry::OmniscientRegistry,
        caches: &mut RegCachesAntiguo,
        key: &'static str,
        val: f64,
    ) {
        match reg_key_idx(key) {
            Some(i) => reg.set_cached(key, &mut caches.global[i], val),
            None => reg.set(key, val),
        }
    }

    /// Copia literal del camino anterior sin deduplicacion para ambito moneda.
    fn reg_set_c_antiguo(
        reg: &omniscient_registry::OmniscientRegistry,
        caches: &mut RegCachesAntiguo,
        coin_id: usize,
        key: &'static str,
        val: f64,
    ) {
        if caches.coin.len() <= coin_id {
            caches
                .coin
                .resize_with(coin_id + 1, RegCoinCacheAntiguo::new);
        }
        match reg_key_idx(key) {
            Some(i) => {
                reg.set_for_coin_cached(coin_id, key, &mut caches.coin[coin_id].moneda[i], val)
            }
            None => reg.set_for_coin(coin_id, key, val),
        }
    }

    /// Copia literal del camino anterior sin deduplicacion para ambito simbolo.
    fn reg_set_s_antiguo(
        reg: &omniscient_registry::OmniscientRegistry,
        caches: &mut RegCachesAntiguo,
        coin_id: usize,
        sym: &str,
        sym_gen: u64,
        key: &'static str,
        val: f64,
    ) {
        if caches.coin.len() <= coin_id {
            caches
                .coin
                .resize_with(coin_id + 1, RegCoinCacheAntiguo::new);
        }
        let cc = &mut caches.coin[coin_id];
        if cc.sym_gen != sym_gen {
            cc.simbolo = std::array::from_fn(|_| None);
            cc.sym_gen = sym_gen;
        }
        match reg_key_idx(key) {
            Some(i) => reg.set_scoped_cached(sym, key, &mut cc.simbolo[i], val),
            None => reg.set_scoped(sym, key, val),
        }
    }

    /// Copia literal de `reg_set3` sin deduplicacion.
    fn reg_set3_antiguo(
        reg: &omniscient_registry::OmniscientRegistry,
        caches: &mut RegCachesAntiguo,
        coin_id: usize,
        sym: &str,
        sym_gen: u64,
        key: &'static str,
        val: f64,
    ) {
        reg_set_g_antiguo(reg, caches, key, val);
        reg_set_c_antiguo(reg, caches, coin_id, key, val);
        if !sym.is_empty() {
            reg_set_s_antiguo(reg, caches, coin_id, sym, sym_gen, key, val);
        }
    }

    /// Copia literal de `reg_set_gc` (SETREG2) sin deduplicacion.
    fn reg_set_gc_antiguo(
        reg: &omniscient_registry::OmniscientRegistry,
        caches: &mut RegCachesAntiguo,
        coin_id: usize,
        key: &'static str,
        val: f64,
    ) {
        reg_set_g_antiguo(reg, caches, key, val);
        reg_set_c_antiguo(reg, caches, coin_id, key, val);
    }

    /// Copia literal de `reg_set_sn` (SETREG2) sin deduplicacion.
    fn reg_set_sn_antiguo(
        reg: &omniscient_registry::OmniscientRegistry,
        caches: &mut RegCachesAntiguo,
        coin_id: usize,
        sym: &str,
        sym_gen: u64,
        key: &'static str,
        val: f64,
    ) {
        if !sym.is_empty() {
            reg_set_s_antiguo(reg, caches, coin_id, sym, sym_gen, key, val);
        }
    }

    struct Lcg(u64);

    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }

        fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() >> 32) as usize % bound
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_paridad_lectores_to_bits(
        core_nuevo: &mut GodEngineCore,
        reg_antiguo: &omniscient_registry::OmniscientRegistry,
        read_caches_antiguo: &mut RegReadCaches,
        coin_id: usize,
        sym: &str,
        sym_gen: u64,
        key: &'static str,
        etiqueta: &str,
    ) {
        let def = -999.25_f64;
        let reg_n = &core_nuevo.arena.registry;
        assert_eq!(
            reg_n.get_value_fast(key).map(f64::to_bits),
            reg_antiguo.get_value_fast(key).map(f64::to_bits),
            "get_value_fast {etiqueta} {key}"
        );
        assert_eq!(
            reg_n.get_for_coin_or(coin_id, key, def).to_bits(),
            reg_antiguo.get_for_coin_or(coin_id, key, def).to_bits(),
            "get_for_coin_or {etiqueta} coin={coin_id} {key}"
        );
        assert_eq!(
            reg_n.get_scoped_value_or(sym, key, def).to_bits(),
            reg_antiguo.get_scoped_value_or(sym, key, def).to_bits(),
            "get_scoped_value_or {etiqueta} sym={sym} {key}"
        );
        if !sym.is_empty() {
            assert_eq!(
                reg_n.get_scoped_strict(sym, key).map(f64::to_bits),
                reg_antiguo.get_scoped_strict(sym, key).map(f64::to_bits),
                "get_scoped_strict {etiqueta} sym={sym} {key}"
            );
        }
        assert_eq!(
            reg_n.get_for_coin_strict(coin_id, key).map(f64::to_bits),
            reg_antiguo
                .get_for_coin_strict(coin_id, key)
                .map(f64::to_bits),
            "get_for_coin_strict {etiqueta} coin={coin_id} {key}"
        );

        // Lecturas cacheadas de REG2 (macros + helpers).
        let rf_n = regr_f!(core_nuevo, key).map(f64::to_bits);
        let rf_a = reg_read_f(reg_antiguo, read_caches_antiguo, key).map(f64::to_bits);
        assert_eq!(rf_n, rf_a, "regr_f! {etiqueta} {key}");

        let rgo_n = regr_go!(core_nuevo, key, def).to_bits();
        let rgo_a = reg_read_go(reg_antiguo, read_caches_antiguo, key, def).to_bits();
        assert_eq!(rgo_n, rgo_a, "regr_go! {etiqueta} {key}");

        let rco_n = regr_co!(core_nuevo, coin_id, key, def).to_bits();
        let rco_a = reg_read_co(reg_antiguo, read_caches_antiguo, coin_id, key, def).to_bits();
        assert_eq!(rco_n, rco_a, "regr_co! {etiqueta} coin={coin_id} {key}");

        let rcso_n = regr_cso!(core_nuevo, coin_id, key, def).to_bits();
        let rcso_a = reg_read_cso(reg_antiguo, read_caches_antiguo, coin_id, key, def).to_bits();
        assert_eq!(rcso_n, rcso_a, "regr_cso! {etiqueta} coin={coin_id} {key}");

        let rso_n = regr_so!(core_nuevo, coin_id, sym, sym_gen, key, def).to_bits();
        let rso_a = reg_read_so(
            reg_antiguo,
            read_caches_antiguo,
            coin_id,
            sym,
            sym_gen,
            key,
            def,
        )
        .to_bits();
        assert_eq!(rso_n, rso_a, "regr_so! {etiqueta} sym={sym} {key}");
    }

    #[test]
    fn reg3_dedup_bit_a_bit_lcg_y_bordes_contra_antiguo() {
        let mut core_nuevo = GodEngineCore::new_auxiliar(GlobalArena::build_in_own_stack(13.0));
        let arena_antiguo = GlobalArena::build_in_own_stack(13.0);
        let reg_antiguo = &arena_antiguo.registry;
        let mut caches_antiguo = RegCachesAntiguo::new(quantum_arena::state::MAX_COINS);
        let mut read_caches_antiguo = RegReadCaches::new(quantum_arena::state::MAX_COINS);

        let nan_payload = f64::from_bits(0x7ff8_0000_0000_0123);

        // Fase A: secuencia dirigida de bordes obligatorios.
        #[derive(Clone, Copy)]
        enum Op {
            G,
            C,
            T,
        }
        let bordes: [(Op, usize, &str, u64, &'static str, f64, bool); 24] = [
            (Op::T, 0, "BTCUSDT", 1, "mid_price", 0.0, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", 0.0, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", -0.0, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", -0.0, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", 0.0, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", f64::NAN, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", f64::NAN, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", nan_payload, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", nan_payload, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", f64::INFINITY, false),
            (Op::T, 0, "BTCUSDT", 1, "mid_price", f64::INFINITY, false),
            (Op::G, 0, "BTCUSDT", 1, "conformal_alpha", 0.10, false),
            (Op::G, 0, "BTCUSDT", 1, "conformal_alpha", 0.10, false),
            (Op::C, 0, "BTCUSDT", 1, "atr_pct", 0.0025, false),
            (Op::C, 0, "BTCUSDT", 1, "atr_pct", 0.0025, false),
            (Op::T, 0, "ETHUSDT", 2, "mid_price", f64::INFINITY, false),
            (Op::T, 0, "ETHUSDT", 2, "mid_price", f64::INFINITY, false),
            (Op::T, 1, "SOLUSDT", 1, "mid_price", f64::INFINITY, false),
            (Op::T, 70, "BNBUSDT", 1, "mid_price", 0.0, false),
            (Op::T, 70, "BNBUSDT", 1, "mid_price", 0.0, false),
            (Op::T, 0, "ETHUSDT", 2, "mid_price", f64::INFINITY, true),
            (Op::T, 0, "ETHUSDT", 2, "mid_price", f64::INFINITY, false),
            (Op::G, 0, "ETHUSDT", 2, "conformal_alpha", 0.10, true),
            (Op::C, 0, "ETHUSDT", 2, "reg3_clave_fuera_tabla", 3.5, false),
        ];

        for (step, &(op, coin_id, sym, sym_gen, key, val, bump_gen)) in bordes.iter().enumerate() {
            let ts = 1_700_000_000_000_i64 + (step as i64) * 100;
            core_nuevo.arena.registry.update_event_time(ts);
            reg_antiguo.update_event_time(ts);
            if bump_gen {
                let extra = if step == 20 {
                    "reg3_ext_set_borde"
                } else {
                    "reg3_ext_register_borde"
                };
                if step == 20 {
                    core_nuevo.arena.registry.set(extra, 1.0);
                    reg_antiguo.set(extra, 1.0);
                } else {
                    let p_n = omniscient_registry::Parameter::new(
                        extra,
                        omniscient_registry::ParameterKind::Adaptive,
                        2.0,
                        "test",
                    );
                    let p_a = omniscient_registry::Parameter::new(
                        extra,
                        omniscient_registry::ParameterKind::Adaptive,
                        2.0,
                        "test",
                    );
                    let _ = core_nuevo.arena.registry.register(p_n);
                    let _ = reg_antiguo.register(p_a);
                }
            }
            match op {
                Op::G => {
                    regg!(core_nuevo, key, val);
                    reg_set_g_antiguo(reg_antiguo, &mut caches_antiguo, key, val);
                }
                Op::C => {
                    regc!(core_nuevo, coin_id, key, val);
                    reg_set_c_antiguo(reg_antiguo, &mut caches_antiguo, coin_id, key, val);
                }
                Op::T => {
                    reg3!(core_nuevo, coin_id, sym, sym_gen, key, val);
                    reg_set3_antiguo(
                        reg_antiguo,
                        &mut caches_antiguo,
                        coin_id,
                        sym,
                        sym_gen,
                        key,
                        val,
                    );
                }
            }
            assert_paridad_lectores_to_bits(
                &mut core_nuevo,
                reg_antiguo,
                &mut read_caches_antiguo,
                coin_id,
                sym,
                sym_gen,
                key,
                &format!("borde#{step}"),
            );
        }

        // Segunda escritura identica de clave no indexada tampoco rompe paridad.
        regc!(core_nuevo, 0, "reg3_clave_fuera_tabla", 3.5);
        reg_set_c_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "reg3_clave_fuera_tabla",
            3.5,
        );
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "ETHUSDT",
            2,
            "reg3_clave_fuera_tabla",
            "fuera_tabla_rep",
        );

        // Fase B: 500 iteraciones LCG mezclando las 3 macros, cambio de simbolo,
        // moneda nueva, alta de clave entre medias, NaN repetido y -0.0/0.0.
        const KEYS: [&str; 8] = [
            "mid_price",
            "atr_pct",
            "cvpin",
            "conformal_alpha",
            "ml_model_base",
            "hawkes_intensity",
            "vecm_zscore",
            "qo_613_rho_tau",
        ];
        const COINS: [usize; 4] = [0, 1, 2, 70];
        const SYMS: [&str; 4] = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"];
        let especiales = [
            0.0_f64,
            -0.0_f64,
            1.5_f64,
            100.5_f64,
            100.5_f64 + f64::EPSILON,
            f64::NAN,
            nan_payload,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -42.125_f64,
        ];

        let mut rng = Lcg(0xA692_2026_1201_0900);
        let mut sym_idx_por_coin = [0usize, 1usize, 2usize, 3usize];
        let mut sym_gen_por_coin = [10u64, 10u64, 10u64, 10u64];
        let mut ultimo_val = [0.0_f64; 8];

        for step in 0..500usize {
            let ts = 1_700_000_010_000_i64 + (step as i64) * 50;
            core_nuevo.arena.registry.update_event_time(ts);
            reg_antiguo.update_event_time(ts);

            if step > 0 && step.is_multiple_of(83) {
                let ext = format!("reg3_lcg_ext_{step}");
                core_nuevo.arena.registry.set(&ext, step as f64);
                reg_antiguo.set(&ext, step as f64);
            }
            if step > 0 && step.is_multiple_of(47) {
                let c_slot = rng.next_usize(COINS.len());
                sym_idx_por_coin[c_slot] = (sym_idx_por_coin[c_slot] + 1) % SYMS.len();
                sym_gen_por_coin[c_slot] += 1;
            }

            let c_slot = rng.next_usize(COINS.len());
            let coin_id = COINS[c_slot];
            let sym = SYMS[sym_idx_por_coin[c_slot]];
            let sym_gen = sym_gen_por_coin[c_slot];
            let k_idx = rng.next_usize(KEYS.len());
            let key = KEYS[k_idx];

            let selector = rng.next_usize(100);
            let val = if selector < 62 {
                ultimo_val[k_idx]
            } else if selector < 88 {
                especiales[rng.next_usize(especiales.len())]
            } else {
                ((rng.next_u64() >> 11) as f64) * 1e-12 - 10.0
            };
            ultimo_val[k_idx] = val;

            match rng.next_usize(3) {
                0 => {
                    regg!(core_nuevo, key, val);
                    reg_set_g_antiguo(reg_antiguo, &mut caches_antiguo, key, val);
                }
                1 => {
                    regc!(core_nuevo, coin_id, key, val);
                    reg_set_c_antiguo(reg_antiguo, &mut caches_antiguo, coin_id, key, val);
                }
                _ => {
                    reg3!(core_nuevo, coin_id, sym, sym_gen, key, val);
                    reg_set3_antiguo(
                        reg_antiguo,
                        &mut caches_antiguo,
                        coin_id,
                        sym,
                        sym_gen,
                        key,
                        val,
                    );
                }
            }

            assert_paridad_lectores_to_bits(
                &mut core_nuevo,
                reg_antiguo,
                &mut read_caches_antiguo,
                coin_id,
                sym,
                sym_gen,
                key,
                &format!("lcg#{step}"),
            );
        }

        assert!(
            core_nuevo.reg_caches.dedup_skips > 0,
            "debe contar escrituras saltadas > 0"
        );
    }

    #[test]
    fn reg3_timestamp_no_avanza_en_salto_y_si_en_renovacion() {
        let mut core = GodEngineCore::new_auxiliar(GlobalArena::build_in_own_stack(13.0));
        let ts_de = |c: &GodEngineCore, nombre: &str| -> i64 {
            c.arena
                .registry
                .get(nombre, "test_reg3")
                .expect("clave debe existir")
                .get_timestamp()
        };

        // 1) Alta inicial de 0.0 en los tres ambitos: registra mid_price (gen=1),
        //    c0:mid_price (gen=2) y BTCUSDT_mid_price (gen=3), sin saltos.
        core.arena.registry.update_event_time(1_000);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", 0.0);
        assert_eq!(core.reg_caches.dedup_skips, 0);
        assert_eq!(ts_de(&core, "mid_price"), 1_000);
        assert_eq!(ts_de(&core, "c0:mid_price"), 1_000);
        assert_eq!(ts_de(&core, "BTCUSDT_mid_price"), 1_000);

        // 2a) Primera repeticion inmediata: las altas de moneda y simbolo subieron
        //     generation() a 3, asi que global (gen=1) y moneda (gen=2) refrescan
        //     su handle (sin saltar) y solo simbolo (gen=3) salta (+1).
        core.arena.registry.update_event_time(1_500);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", 0.0);
        assert_eq!(core.reg_caches.dedup_skips, 1);
        assert_eq!(ts_de(&core, "mid_price"), 1_500);
        assert_eq!(ts_de(&core, "c0:mid_price"), 1_500);
        assert_eq!(ts_de(&core, "BTCUSDT_mid_price"), 1_000);

        // 2b) Ya con los 3 handles en gen=3: repetir 0.0 salta los 3 y congela timestamps.
        core.arena.registry.update_event_time(2_000);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", 0.0);
        assert_eq!(core.reg_caches.dedup_skips, 4);
        assert_eq!(ts_de(&core, "mid_price"), 1_500);
        assert_eq!(ts_de(&core, "c0:mid_price"), 1_500);
        assert_eq!(ts_de(&core, "BTCUSDT_mid_price"), 1_000);

        // 3) -0.0 difiere de +0.0 en bits: escribe y actualiza timestamp.
        core.arena.registry.update_event_time(3_000);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", -0.0);
        assert_eq!(core.reg_caches.dedup_skips, 4);
        assert_eq!(
            core.arena
                .registry
                .get_value_fast("mid_price")
                .unwrap()
                .to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(ts_de(&core, "mid_price"), 3_000);

        // 4) Repeticion de -0.0 salta (+3); cambio a +0.0 vuelve a escribir.
        core.arena.registry.update_event_time(4_000);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", -0.0);
        assert_eq!(core.reg_caches.dedup_skips, 7);
        assert_eq!(ts_de(&core, "mid_price"), 3_000);

        core.arena.registry.update_event_time(5_000);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", 0.0);
        assert_eq!(core.reg_caches.dedup_skips, 7);
        assert_eq!(ts_de(&core, "mid_price"), 5_000);

        // 5) NaN repetido se salta (+3) tras la primera escritura.
        core.arena.registry.update_event_time(6_000);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", f64::NAN);
        assert_eq!(core.reg_caches.dedup_skips, 7);
        assert_eq!(ts_de(&core, "mid_price"), 6_000);

        core.arena.registry.update_event_time(7_000);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", f64::NAN);
        assert_eq!(core.reg_caches.dedup_skips, 10);
        assert_eq!(ts_de(&core, "mid_price"), 6_000);

        // 6) Alta de clave nueva sube generation(): con el MISMO valor (NaN),
        //    no se salta ninguna de las 3 escrituras y los handles se renuevan.
        core.arena.registry.set("reg3_clave_nueva_gen", 1.0);
        core.arena.registry.update_event_time(8_000);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", f64::NAN);
        assert_eq!(core.reg_caches.dedup_skips, 10);
        assert_eq!(ts_de(&core, "mid_price"), 8_000);
        assert_eq!(ts_de(&core, "c0:mid_price"), 8_000);
        assert_eq!(ts_de(&core, "BTCUSDT_mid_price"), 8_000);

        // Siguiente repeticion ya con handles renovados vuelve a saltar (+3).
        core.arena.registry.update_event_time(9_000);
        reg3!(core, 0, "BTCUSDT", 1, "mid_price", f64::NAN);
        assert_eq!(core.reg_caches.dedup_skips, 13);
        assert_eq!(ts_de(&core, "mid_price"), 8_000);

        // 7) Rotacion sym_gen en coin 0 ("ETHUSDT") con mismo valor: global y
        //    moneda saltan (+2), simbolo nuevo inserta ETHUSDT_mid_price (gen sube a 5).
        core.arena.registry.update_event_time(10_000);
        reg3!(core, 0, "ETHUSDT", 2, "mid_price", f64::NAN);
        assert_eq!(core.reg_caches.dedup_skips, 15);
        assert_eq!(ts_de(&core, "ETHUSDT_mid_price"), 10_000);

        // Primera repeticion: global/moneda refrescan a gen=5; simbolo salta (+1).
        core.arena.registry.update_event_time(10_500);
        reg3!(core, 0, "ETHUSDT", 2, "mid_price", f64::NAN);
        assert_eq!(core.reg_caches.dedup_skips, 16);
        assert_eq!(ts_de(&core, "ETHUSDT_mid_price"), 10_000);

        // Segunda repeticion con los 3 handles en gen=5: saltan los 3 (+3).
        core.arena.registry.update_event_time(11_000);
        reg3!(core, 0, "ETHUSDT", 2, "mid_price", f64::NAN);
        assert_eq!(core.reg_caches.dedup_skips, 19);
        assert_eq!(ts_de(&core, "ETHUSDT_mid_price"), 10_000);

        // 8) Moneda nueva (coin_id = 1) con mismo valor: global salta (+1),
        //    moneda 1 y simbolo "SOLUSDT" SI escriben (gen sube a 7).
        core.arena.registry.update_event_time(12_000);
        reg3!(core, 1, "SOLUSDT", 1, "mid_price", f64::NAN);
        assert_eq!(core.reg_caches.dedup_skips, 20);
        assert_eq!(ts_de(&core, "c1:mid_price"), 12_000);
        assert_eq!(ts_de(&core, "SOLUSDT_mid_price"), 12_000);

        // 9) regg! y regc! tambien saltan al repetir y respetan generation().
        //    Primero registran conformal_alpha (gen=8) y c0:atr_pct (gen=9);
        //    en 13_500 global refresca a gen=9 y moneda salta (+1); en 14_000 ambos saltan (+2).
        core.arena.registry.update_event_time(13_000);
        regg!(core, "conformal_alpha", 0.2);
        regc!(core, 0, "atr_pct", 0.01);
        assert_eq!(core.reg_caches.dedup_skips, 20);

        core.arena.registry.update_event_time(13_500);
        regg!(core, "conformal_alpha", 0.2);
        regc!(core, 0, "atr_pct", 0.01);
        assert_eq!(core.reg_caches.dedup_skips, 21);
        assert_eq!(ts_de(&core, "conformal_alpha"), 13_500);
        assert_eq!(ts_de(&core, "c0:atr_pct"), 13_000);

        core.arena.registry.update_event_time(14_000);
        regg!(core, "conformal_alpha", 0.2);
        regc!(core, 0, "atr_pct", 0.01);
        assert_eq!(core.reg_caches.dedup_skips, 23);
        assert_eq!(ts_de(&core, "conformal_alpha"), 13_500);
        assert_eq!(ts_de(&core, "c0:atr_pct"), 13_000);

        core.arena.registry.set("reg3_clave_nueva_gen_2", 1.0);
        core.arena.registry.update_event_time(15_000);
        regg!(core, "conformal_alpha", 0.2);
        regc!(core, 0, "atr_pct", 0.01);
        assert_eq!(core.reg_caches.dedup_skips, 23);
        assert_eq!(ts_de(&core, "conformal_alpha"), 15_000);
        assert_eq!(ts_de(&core, "c0:atr_pct"), 15_000);
    }

    #[test]
    fn reg3_claves_excluidas_por_otro_escritor_nunca_se_saltan() {
        assert_eq!(CLAVES_EXCLUIDAS_DEDUP.len(), 11);
        let mut core_nuevo = GodEngineCore::new_auxiliar(GlobalArena::build_in_own_stack(13.0));
        let arena_antiguo = GlobalArena::build_in_own_stack(13.0);
        let reg_antiguo = &arena_antiguo.registry;
        let mut caches_antiguo = RegCachesAntiguo::new(quantum_arena::state::MAX_COINS);
        let mut read_caches_antiguo = RegReadCaches::new(quantum_arena::state::MAX_COINS);

        for (i, &key) in CLAVES_EXCLUIDAS_DEDUP.iter().enumerate() {
            assert!(
                reg_key_idx(key).is_some(),
                "clave excluida fuera de reg_key_idx: {key}"
            );
            assert!(reg_clave_tiene_otro_escritor(key));

            let ts1 = 20_000_i64 + (i as i64) * 100;
            core_nuevo.arena.registry.update_event_time(ts1);
            reg_antiguo.update_event_time(ts1);
            reg3!(core_nuevo, 0, "BTCUSDT", 1, key, 1.25);
            reg_set3_antiguo(reg_antiguo, &mut caches_antiguo, 0, "BTCUSDT", 1, key, 1.25);

            // Otro escritor externo pisa global, moneda y simbolo.
            let ts2 = ts1 + 10;
            core_nuevo.arena.registry.update_event_time(ts2);
            reg_antiguo.update_event_time(ts2);
            core_nuevo.arena.registry.set(key, 9.75);
            reg_antiguo.set(key, 9.75);
            core_nuevo.arena.registry.set_for_coin(0, key, 9.75);
            reg_antiguo.set_for_coin(0, key, 9.75);
            core_nuevo.arena.registry.set_scoped("BTCUSDT", key, 9.75);
            reg_antiguo.set_scoped("BTCUSDT", key, 9.75);

            // Al repetir 1.25 por reg3!, NO se salta: restaura 1.25 igual que antiguo.
            let ts3 = ts1 + 20;
            core_nuevo.arena.registry.update_event_time(ts3);
            reg_antiguo.update_event_time(ts3);
            reg3!(core_nuevo, 0, "BTCUSDT", 1, key, 1.25);
            reg_set3_antiguo(reg_antiguo, &mut caches_antiguo, 0, "BTCUSDT", 1, key, 1.25);

            assert_eq!(core_nuevo.reg_caches.dedup_skips, 0, "no debe saltar {key}");
            assert_eq!(
                core_nuevo
                    .arena
                    .registry
                    .get(key, "test_excl")
                    .unwrap()
                    .get_timestamp(),
                ts3
            );
            assert_paridad_lectores_to_bits(
                &mut core_nuevo,
                reg_antiguo,
                &mut read_caches_antiguo,
                0,
                "BTCUSDT",
                1,
                key,
                &format!("excluida#{i}"),
            );
        }
    }

    #[test]
    fn reg3_reggc_y_regs_paridad_y_saltos_contra_antiguo() {
        let mut core_nuevo = GodEngineCore::new_auxiliar(GlobalArena::build_in_own_stack(13.0));
        let arena_antiguo = GlobalArena::build_in_own_stack(13.0);
        let reg_antiguo = &arena_antiguo.registry;
        let mut caches_antiguo = RegCachesAntiguo::new(quantum_arena::state::MAX_COINS);
        let mut read_caches_antiguo = RegReadCaches::new(quantum_arena::state::MAX_COINS);
        let ts_de = |c: &GodEngineCore, nombre: &str| -> i64 {
            c.arena
                .registry
                .get(nombre, "test_reg3_gc_sn")
                .expect("clave debe existir")
                .get_timestamp()
        };
        let nan_payload = f64::from_bits(0x7ff8_0000_0000_0123);

        // 0) Frio con reggc!: escribe global (gen=1) y moneda 0 (gen=2), nunca simbolo.
        core_nuevo.arena.registry.update_event_time(1_000);
        reg_antiguo.update_event_time(1_000);
        reggc!(core_nuevo, 0, "ml_prob", 0.25);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "ml_prob", 0.25);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 0);
        assert_eq!(ts_de(&core_nuevo, "ml_prob"), 1_000);
        assert_eq!(ts_de(&core_nuevo, "c0:ml_prob"), 1_000);
        assert!(
            core_nuevo
                .arena
                .registry
                .get_scoped_strict("BTCUSDT", "ml_prob")
                .is_none()
        );
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "ml_prob",
            "gc_frio",
        );

        // 1) Primera repeticion de reggc!: global (gen=1) refresca a gen=2, moneda salta (+1).
        core_nuevo.arena.registry.update_event_time(1_500);
        reg_antiguo.update_event_time(1_500);
        reggc!(core_nuevo, 0, "ml_prob", 0.25);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "ml_prob", 0.25);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 1);
        assert_eq!(ts_de(&core_nuevo, "ml_prob"), 1_500);
        assert_eq!(ts_de(&core_nuevo, "c0:ml_prob"), 1_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "ml_prob",
            "gc_rep1",
        );

        // 2) Segunda repeticion de reggc!: ambos saltan (+2 -> 3) y congelan timestamps.
        core_nuevo.arena.registry.update_event_time(2_000);
        reg_antiguo.update_event_time(2_000);
        reggc!(core_nuevo, 0, "ml_prob", 0.25);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "ml_prob", 0.25);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 3);
        assert_eq!(ts_de(&core_nuevo, "ml_prob"), 1_500);
        assert_eq!(ts_de(&core_nuevo, "c0:ml_prob"), 1_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "ml_prob",
            "gc_rep2",
        );

        // 3) Frio con regs!: escribe solo simbolo (gen=3), nunca global ni moneda.
        core_nuevo.arena.registry.update_event_time(3_000);
        reg_antiguo.update_event_time(3_000);
        regs!(core_nuevo, 0, "BTCUSDT", 1, "statarb_beta", 0.0);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            0.0,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 3);
        assert!(
            core_nuevo
                .arena
                .registry
                .get_value_fast("statarb_beta")
                .is_none()
        );
        assert!(
            core_nuevo
                .arena
                .registry
                .get_for_coin_strict(0, "statarb_beta")
                .is_none()
        );
        assert_eq!(ts_de(&core_nuevo, "BTCUSDT_statarb_beta"), 3_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            "sn_frio",
        );

        // 4) Repeticion de +0.0 en regs! salta (+1 -> 4).
        core_nuevo.arena.registry.update_event_time(3_500);
        reg_antiguo.update_event_time(3_500);
        regs!(core_nuevo, 0, "BTCUSDT", 1, "statarb_beta", 0.0);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            0.0,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 4);
        assert_eq!(ts_de(&core_nuevo, "BTCUSDT_statarb_beta"), 3_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            "sn_rep_pos0",
        );

        // 5) -0.0 en regs! difiere de +0.0 en bits: escribe y actualiza timestamp.
        core_nuevo.arena.registry.update_event_time(4_000);
        reg_antiguo.update_event_time(4_000);
        regs!(core_nuevo, 0, "BTCUSDT", 1, "statarb_beta", -0.0);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            -0.0,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 4);
        assert_eq!(ts_de(&core_nuevo, "BTCUSDT_statarb_beta"), 4_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            "sn_neg0",
        );

        // 6) Repeticion de -0.0 en regs! salta (+1 -> 5).
        core_nuevo.arena.registry.update_event_time(4_500);
        reg_antiguo.update_event_time(4_500);
        regs!(core_nuevo, 0, "BTCUSDT", 1, "statarb_beta", -0.0);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            -0.0,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 5);
        assert_eq!(ts_de(&core_nuevo, "BTCUSDT_statarb_beta"), 4_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            "sn_rep_neg0",
        );

        // 7) regs! con sym vacio no escribe ni cuenta saltos.
        core_nuevo.arena.registry.update_event_time(5_000);
        reg_antiguo.update_event_time(5_000);
        regs!(core_nuevo, 0, "", 1, "statarb_beta", 9.5);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "",
            1,
            "statarb_beta",
            9.5,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 5);
        assert!(
            core_nuevo
                .arena
                .registry
                .get_scoped_strict("", "statarb_beta")
                .is_none()
        );
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "",
            1,
            "statarb_beta",
            "sn_sym_vacio",
        );

        // 8-11) NaN canonico y NaN con payload en reggc! (mismos bits saltan, distintos escriben).
        core_nuevo.arena.registry.update_event_time(6_000);
        reg_antiguo.update_event_time(6_000);
        reggc!(core_nuevo, 0, "ml_prob", f64::NAN);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "ml_prob", f64::NAN);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 5);
        assert_eq!(ts_de(&core_nuevo, "ml_prob"), 6_000);
        assert_eq!(ts_de(&core_nuevo, "c0:ml_prob"), 6_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "ml_prob",
            "gc_nan",
        );

        core_nuevo.arena.registry.update_event_time(6_500);
        reg_antiguo.update_event_time(6_500);
        reggc!(core_nuevo, 0, "ml_prob", f64::NAN);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "ml_prob", f64::NAN);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 7);
        assert_eq!(ts_de(&core_nuevo, "ml_prob"), 6_000);
        assert_eq!(ts_de(&core_nuevo, "c0:ml_prob"), 6_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "ml_prob",
            "gc_nan_rep",
        );

        core_nuevo.arena.registry.update_event_time(7_000);
        reg_antiguo.update_event_time(7_000);
        reggc!(core_nuevo, 0, "ml_prob", nan_payload);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "ml_prob", nan_payload);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 7);
        assert_eq!(ts_de(&core_nuevo, "ml_prob"), 7_000);
        assert_eq!(ts_de(&core_nuevo, "c0:ml_prob"), 7_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "ml_prob",
            "gc_nan_payload",
        );

        core_nuevo.arena.registry.update_event_time(7_500);
        reg_antiguo.update_event_time(7_500);
        reggc!(core_nuevo, 0, "ml_prob", nan_payload);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "ml_prob", nan_payload);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 9);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "ml_prob",
            "gc_nan_payload_rep",
        );

        // 12-13) Alta de clave nueva sube generation() a 4: ni reggc! ni regs! saltan al repetir.
        core_nuevo.arena.registry.set("reg3_gc_sn_nueva_gen", 1.0);
        reg_antiguo.set("reg3_gc_sn_nueva_gen", 1.0);
        core_nuevo.arena.registry.update_event_time(8_000);
        reg_antiguo.update_event_time(8_000);
        reggc!(core_nuevo, 0, "ml_prob", nan_payload);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "ml_prob", nan_payload);
        regs!(core_nuevo, 0, "BTCUSDT", 1, "statarb_beta", -0.0);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            -0.0,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 9);
        assert_eq!(ts_de(&core_nuevo, "ml_prob"), 8_000);
        assert_eq!(ts_de(&core_nuevo, "c0:ml_prob"), 8_000);
        assert_eq!(ts_de(&core_nuevo, "BTCUSDT_statarb_beta"), 8_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "ml_prob",
            "gc_post_gen",
        );
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            "sn_post_gen",
        );

        core_nuevo.arena.registry.update_event_time(8_500);
        reg_antiguo.update_event_time(8_500);
        reggc!(core_nuevo, 0, "ml_prob", nan_payload);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "ml_prob", nan_payload);
        regs!(core_nuevo, 0, "BTCUSDT", 1, "statarb_beta", -0.0);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            -0.0,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 12);
        assert_eq!(ts_de(&core_nuevo, "ml_prob"), 8_000);
        assert_eq!(ts_de(&core_nuevo, "c0:ml_prob"), 8_000);
        assert_eq!(ts_de(&core_nuevo, "BTCUSDT_statarb_beta"), 8_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "ml_prob",
            "gc_post_gen_rep",
        );
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            1,
            "statarb_beta",
            "sn_post_gen_rep",
        );

        // 14-15) Rotacion sym_gen en regs! reinicia slots y escribe nuevo simbolo (gen=5).
        core_nuevo.arena.registry.update_event_time(9_000);
        reg_antiguo.update_event_time(9_000);
        regs!(core_nuevo, 0, "ETHUSDT", 2, "statarb_beta", -0.0);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "ETHUSDT",
            2,
            "statarb_beta",
            -0.0,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 12);
        assert_eq!(ts_de(&core_nuevo, "ETHUSDT_statarb_beta"), 9_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "ETHUSDT",
            2,
            "statarb_beta",
            "sn_sym_gen_rot",
        );

        core_nuevo.arena.registry.update_event_time(9_500);
        reg_antiguo.update_event_time(9_500);
        regs!(core_nuevo, 0, "ETHUSDT", 2, "statarb_beta", -0.0);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "ETHUSDT",
            2,
            "statarb_beta",
            -0.0,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 13);
        assert_eq!(ts_de(&core_nuevo, "ETHUSDT_statarb_beta"), 9_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "ETHUSDT",
            2,
            "statarb_beta",
            "sn_sym_gen_rep",
        );

        // 16) Moneda nueva (coin_id=70) con reggc!: global refresca de gen=4 a 5, c70 inserta (gen=6);
        //     en 10_500 global refresca a gen=6 y c70 salta (+1 -> 14); en 11_000 saltan ambos (+2 -> 16).
        core_nuevo.arena.registry.update_event_time(10_000);
        reg_antiguo.update_event_time(10_000);
        reggc!(core_nuevo, 70, "ml_prob", nan_payload);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 70, "ml_prob", nan_payload);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 13);

        core_nuevo.arena.registry.update_event_time(10_500);
        reg_antiguo.update_event_time(10_500);
        reggc!(core_nuevo, 70, "ml_prob", nan_payload);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 70, "ml_prob", nan_payload);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 14);

        core_nuevo.arena.registry.update_event_time(11_000);
        reg_antiguo.update_event_time(11_000);
        reggc!(core_nuevo, 70, "ml_prob", nan_payload);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 70, "ml_prob", nan_payload);
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 16);
        assert_eq!(ts_de(&core_nuevo, "ml_prob"), 10_500);
        assert_eq!(ts_de(&core_nuevo, "c70:ml_prob"), 10_000);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            70,
            "BNBUSDT",
            1,
            "ml_prob",
            "gc_coin70",
        );

        // 17) Clave excluida ("vecm_zscore") con reggc! y regs!: nunca salta tras pisado externo.
        core_nuevo.arena.registry.update_event_time(12_000);
        reg_antiguo.update_event_time(12_000);
        reggc!(core_nuevo, 0, "vecm_zscore", 1.25);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "vecm_zscore", 1.25);
        regs!(core_nuevo, 0, "BTCUSDT", 2, "vecm_zscore", 1.25);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "BTCUSDT",
            2,
            "vecm_zscore",
            1.25,
        );

        core_nuevo.arena.registry.update_event_time(12_010);
        reg_antiguo.update_event_time(12_010);
        core_nuevo.arena.registry.set("vecm_zscore", 9.75);
        reg_antiguo.set("vecm_zscore", 9.75);
        core_nuevo
            .arena
            .registry
            .set_for_coin(0, "vecm_zscore", 9.75);
        reg_antiguo.set_for_coin(0, "vecm_zscore", 9.75);
        core_nuevo
            .arena
            .registry
            .set_scoped("BTCUSDT", "vecm_zscore", 9.75);
        reg_antiguo.set_scoped("BTCUSDT", "vecm_zscore", 9.75);

        core_nuevo.arena.registry.update_event_time(12_020);
        reg_antiguo.update_event_time(12_020);
        reggc!(core_nuevo, 0, "vecm_zscore", 1.25);
        reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, 0, "vecm_zscore", 1.25);
        regs!(core_nuevo, 0, "BTCUSDT", 2, "vecm_zscore", 1.25);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "BTCUSDT",
            2,
            "vecm_zscore",
            1.25,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 16);
        assert_eq!(ts_de(&core_nuevo, "vecm_zscore"), 12_020);
        assert_eq!(ts_de(&core_nuevo, "c0:vecm_zscore"), 12_020);
        assert_eq!(ts_de(&core_nuevo, "BTCUSDT_vecm_zscore"), 12_020);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "BTCUSDT",
            2,
            "vecm_zscore",
            "gc_sn_excl",
        );

        // 18) Clave fuera de reg_key_idx con reggc! y regs! mantiene paridad exacta.
        core_nuevo.arena.registry.update_event_time(13_000);
        reg_antiguo.update_event_time(13_000);
        reggc!(core_nuevo, 0, "reg3_gc_sn_fuera_tabla", 4.25);
        reg_set_gc_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "reg3_gc_sn_fuera_tabla",
            4.25,
        );
        regs!(core_nuevo, 0, "ETHUSDT", 2, "reg3_gc_sn_fuera_tabla", 4.25);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "ETHUSDT",
            2,
            "reg3_gc_sn_fuera_tabla",
            4.25,
        );
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "ETHUSDT",
            2,
            "reg3_gc_sn_fuera_tabla",
            "gc_sn_fuera_tabla_1",
        );

        core_nuevo.arena.registry.update_event_time(13_010);
        reg_antiguo.update_event_time(13_010);
        reggc!(core_nuevo, 0, "reg3_gc_sn_fuera_tabla", 4.25);
        reg_set_gc_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "reg3_gc_sn_fuera_tabla",
            4.25,
        );
        regs!(core_nuevo, 0, "ETHUSDT", 2, "reg3_gc_sn_fuera_tabla", 4.25);
        reg_set_sn_antiguo(
            reg_antiguo,
            &mut caches_antiguo,
            0,
            "ETHUSDT",
            2,
            "reg3_gc_sn_fuera_tabla",
            4.25,
        );
        assert_eq!(core_nuevo.reg_caches.dedup_skips, 16);
        assert_paridad_lectores_to_bits(
            &mut core_nuevo,
            reg_antiguo,
            &mut read_caches_antiguo,
            0,
            "ETHUSDT",
            2,
            "reg3_gc_sn_fuera_tabla",
            "gc_sn_fuera_tabla_2",
        );

        // 19) Fase LCG (100 pasos) mezclando reggc! y regs! con NaN, -0.0, sym="", sym_gen y generation.
        let skips_tras_dirigido = core_nuevo.reg_caches.dedup_skips;
        const KEYS_GC_SN: [&str; 8] = [
            "price_acceleration",
            "ml_prob",
            "conformal_p_value",
            "hodge_curl_share",
            "tda_void_risk",
            "statarb_beta",
            "vecm_zscore",
            "qo_613_rho_tau",
        ];
        const COINS_GC_SN: [usize; 4] = [0, 1, 2, 70];
        const SYMS_GC_SN: [&str; 4] = ["BTCUSDT", "ETHUSDT", "SOLUSDT", ""];
        let especiales = [
            0.0_f64,
            -0.0_f64,
            1.5_f64,
            100.5_f64,
            f64::NAN,
            nan_payload,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut rng = Lcg(0xA692_2026_1201_1000);
        let mut sym_idx_por_coin = [0usize, 1usize, 2usize, 3usize];
        let mut sym_gen_por_coin = [10u64, 10u64, 10u64, 10u64];
        let mut ultimo_val = [0.0_f64; 8];

        for step in 0..100usize {
            let ts = 1_700_000_050_000_i64 + (step as i64) * 50;
            core_nuevo.arena.registry.update_event_time(ts);
            reg_antiguo.update_event_time(ts);

            if step > 0 && step.is_multiple_of(31) {
                let ext = format!("reg3_gc_sn_lcg_ext_{step}");
                core_nuevo.arena.registry.set(&ext, step as f64);
                reg_antiguo.set(&ext, step as f64);
            }
            if step > 0 && step.is_multiple_of(23) {
                let c_slot = rng.next_usize(COINS_GC_SN.len());
                sym_idx_por_coin[c_slot] = (sym_idx_por_coin[c_slot] + 1) % SYMS_GC_SN.len();
                sym_gen_por_coin[c_slot] += 1;
            }

            let c_slot = rng.next_usize(COINS_GC_SN.len());
            let coin_id = COINS_GC_SN[c_slot];
            let sym = SYMS_GC_SN[sym_idx_por_coin[c_slot]];
            let sym_gen = sym_gen_por_coin[c_slot];
            let k_idx = rng.next_usize(KEYS_GC_SN.len());
            let key = KEYS_GC_SN[k_idx];

            let selector = rng.next_usize(100);
            let val = if selector < 65 {
                ultimo_val[k_idx]
            } else if selector < 90 {
                especiales[rng.next_usize(especiales.len())]
            } else {
                ((rng.next_u64() >> 11) as f64) * 1e-12 - 5.0
            };
            ultimo_val[k_idx] = val;

            if rng.next_usize(2) == 0 {
                reggc!(core_nuevo, coin_id, key, val);
                reg_set_gc_antiguo(reg_antiguo, &mut caches_antiguo, coin_id, key, val);
            } else {
                regs!(core_nuevo, coin_id, sym, sym_gen, key, val);
                reg_set_sn_antiguo(
                    reg_antiguo,
                    &mut caches_antiguo,
                    coin_id,
                    sym,
                    sym_gen,
                    key,
                    val,
                );
            }

            assert_paridad_lectores_to_bits(
                &mut core_nuevo,
                reg_antiguo,
                &mut read_caches_antiguo,
                coin_id,
                sym,
                sym_gen,
                key,
                &format!("gc_sn_lcg#{step}"),
            );
        }

        assert!(
            core_nuevo.reg_caches.dedup_skips > skips_tras_dirigido,
            "reggc! y regs! deben producir saltos en Fase LCG"
        );
    }
}

#[cfg(test)]
mod pruebas_kill2_insolvencia {
    use super::*;

    #[test]
    fn kill2_kill_capacidad_cero_con_equity_positiva_veta_sin_enclavar() {
        let arena = GlobalArena::build_in_own_stack(100.0);
        arena
            .config
            .dimensionable_derivado
            .store(true, Ordering::Relaxed);
        arena.unified_capital.store(0.0, Ordering::Relaxed);
        for patrimonio in [100.0, f64::NAN] {
            arena.capital_exchange.store(patrimonio, Ordering::Release);
            marcar_insolvencia_si_acreditada(&arena);
            assert!(!arena.latch_capital_cero.load(Ordering::Acquire));
            assert!(!arena.kill_switch_active.load(Ordering::Acquire));
        }
        arena.capital_exchange.store(0.0, Ordering::Release);
        marcar_insolvencia_si_acreditada(&arena);
        assert!(arena.latch_capital_cero.load(Ordering::Acquire));
        assert!(arena.kill_switch_active.load(Ordering::Acquire));
    }
}
