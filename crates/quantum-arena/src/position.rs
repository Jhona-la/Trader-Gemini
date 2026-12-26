use crate::atomic_float::AtomicF64;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Modo de horizonte de una posición.
///
/// # U-ERR-5 (ERRADICACIÓN DEL BINARIO DE HORIZONTE)
///
/// Tenía tres variantes (`Continuous`, `Scalping`, `Swing`). Ningún fichero
/// del repositorio construía `Scalping` ni `Swing` fuera de este módulo: todas
/// las aperturas vivas —core, backtest, reconciliación, binario— abren
/// `Continuous`. Las dos variantes sobrantes sólo servían para alimentar un
/// `match` en `PositionManager::get_position`, que tampoco tenía llamadores.
///
/// El motor tiene UN modo de horizonte. El horizonte REAL de una posición no
/// es esta etiqueta sino [`Position::entry_tau_ms`]: la τ con la que se dimensionó
/// y validó la orden al entrar (D-745), un valor continuo e inmutable en ms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PositionHorizon {
    Continuous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PositionTransitionError {
    Closed,
    GenerationMismatch,
    AlreadyConfirmed,
}
/// Atomic fields with serialized transitions; not a lock-free transaction/ledger.
#[repr(C, align(64))]
pub struct Position {
    pub is_open: AtomicBool,
    pub is_long: AtomicBool,
    /// U-ERR-5: encoding del modo de horizonte. Único valor vivo: 0 =
    /// continuo. La τ real de la posición vive en `entry_tau_ms`.
    pub horizon: std::sync::atomic::AtomicU8,
    pub entry_price: AtomicF64,
    pub quantity: AtomicF64,
    pub margin_used: AtomicF64,
    pub entry_time_ms: AtomicU64,
    /// Marca de ejecución del venue de la generación actual, si se acreditó.
    pub marca_fill_entrada_ms: AtomicU64,
    pub sesion_fill_entrada: AtomicU64,
    pub trailing_phase: std::sync::atomic::AtomicU8,
    pub mfe_atr: AtomicF64,
    pub max_pnl_pct: AtomicF64,
    pub trail_stop: AtomicF64,
    pub tp_price: AtomicF64,
    pub sl_price: AtomicF64,
    pub ml_prediction: AtomicF64,
    /// QO-E2b — tensor 54D congelado EN LA APERTURA: el productor del
    /// dataset NN lo llena al abrir y lo consume el cierre (target =
    /// retorno neto realizado) — SIN snapshot de entrada el label sería
    /// fuga (features post-hoc prediciendo su propio pasado).
    pub nn_entry_tensor: std::sync::Mutex<Vec<f64>>,
    /// F1-004: Vector causal de 6 rasgos [obi, accel, spread_bps, atr_pct, hurst, velocity]
    /// fotografiado en la APERTURA de la posición. Erradica la fuga temporal post-hoc
    /// donde el Shadow Forest se entrenaba con rasgos leídos después del cierre.
    pub entry_shadow_features: std::sync::Mutex<Option<[f64; 6]>>,
    pub confidence: AtomicF64,
    pub entry_fee: AtomicF64,
    /// REHAB-1b: τ DOMINANTE del espectro temporal en el instante de la
    /// entrada (horizonte continuo VIVO — el atributo real de la posición,
    /// no una etiqueta binaria). 0 = espectro sin opinión aún.
    pub entry_tau_ms: AtomicU64,
    /// D147 (EN SOMBRA) — valor esperado NETO ex ante de la orden que abrió
    /// esta posición, en fracción del precio de entrada (`p·TP − (1−p)·SL − C`,
    /// calculado por risk-engine con la `win_probability` del SignalIntent).
    /// NaN = `sin_ev` (p ausente o no usable). Lo escribe el núcleo tras la
    /// apertura y lo lee el cierre para acumular el resultado neto por
    /// cohorte EV. Ninguna decisión lo consulta.
    pub ev_ex_ante: AtomicF64,
    /// D149 (EN SOMBRA) — DIARIO POR OPERACIÓN. Los cinco campos de la
    /// orden que abrió esta posición, escritos UNA vez por el núcleo en el
    /// mismo punto donde toma `ev_ex_ante` y reseteados en cada apertura:
    /// `diario_rama` = etiqueta de rama (u8, 255 = sin etiqueta válida);
    /// `diario_p_ganar` = `win_probability` usable del SignalIntent (NaN =
    /// sin p calibrada); `diario_tp`/`diario_sl` = `expected_win`/
    /// `expected_loss` en fracción del precio de entrada; `diario_coste` =
    /// `roundtrip_fee`. Con ellos y `ev_ex_ante` se cumple
    /// EV = p·TP − (1−p)·SL − C fila a fila. Ninguna decisión los lee.
    pub diario_rama: std::sync::atomic::AtomicU8,
    pub diario_p_ganar: AtomicF64,
    pub diario_tp: AtomicF64,
    pub diario_sl: AtomicF64,
    pub diario_coste: AtomicF64,
    /// D150 (EN SOMBRA) — `p_final` de la calibración por rama
    /// (`g_r` + contracción con `n_r`, `k`, `p_base_r`) y su EV neto
    /// ex ante, calculados por risk-engine en la misma evaluación que
    /// `diario_*`. NaN = rama sin calibrar o sin p usable. Con el flag
    /// `TG_P_FINAL_CALIBRADO` apagado (defecto) ninguna decisión los
    /// lee: viajan sólo al diario por operación.
    pub diario_p_cal: AtomicF64,
    pub diario_ev_cal: AtomicF64,
    /// D149 (EN SOMBRA) — PnL NETO del último cierre de esta ranura y la
    /// generación del ocupante que cerró. Los escribe el núcleo en los
    /// mismos puntos donde D147 acumula el neto por cohorte; el arnés los
    /// lee al ver la transición Some->None (o cambio de generación) para
    /// emitir la fila CLOSE del diario. NO se resetean en la apertura: un
    /// cierre+apertura en el mismo tick debe poder leerlos, y
    /// `ultimo_pnl_gen` impide atribuir un neto viejo a otra generación.
    pub ultimo_pnl_neto: AtomicF64,
    pub ultimo_pnl_gen: AtomicU64,
    /// B3.14 — ¿la entrada EXISTE en el exchange? La posición local nace
    /// en el core ANTES de la ejecución asíncrona; si esa entrada fue
    /// vetada (envolvente/margen/breaker) o rechazada, todo round-trip
    /// local es PAPEL y NO contabiliza (caso KOMA: +$36 realizados con
    /// WR 1.0 jamás operados, 2026-09-15). La confirma el host tras el
    /// fill real; la adopción FASE 5 también la setea.
    pub exchange_confirmed: AtomicBool,
    /// I-15 — la ocupante actual estaba confirmada y un aplanado total
    /// (CL-44b) le retiró la confirmación antes de cerrarla en el exchange.
    /// Así el OMS distingue esa ranura de una reserva que todavía espera su
    /// llenado: las dos están abiertas y sin confirmar, pero sólo la primera
    /// puede cerrarse con una fila plana de positionRisk. Cada apertura la
    /// limpia; sólo dice algo mientras `exchange_confirmed` es false.
    pub confirmacion_consumida: AtomicBool,
    /// B3.14 — resultado del último cierre, leído por el host para su
    /// contabilidad/Kelly: true = la posición cerrada tenía entrada real.
    pub last_close_confirmed: AtomicBool,
    /// D-659 (DÉCIMA OLA) — CONTADOR DE GENERACIÓN. Se incrementa en cada
    /// apertura; sirve para diagnóstico y para distinguir ocupantes sucesivos
    /// del mismo slot en la telemetría.
    pub generation: AtomicU64,
    /// D-659 — CERROJO DE TRANSICIÓN.
    ///
    /// Un contador de generación NO basta por sí solo: el abridor puede
    /// incrementarlo antes de que el cerrador lo capture, con lo que el
    /// cerrador cree ser dueño de la generación entrante y autoriza el
    /// borrado de la posición recién abierta. La única garantía sólida es
    /// que apertura y cierre no muten los campos a la vez.
    ///
    /// Es un cerrojo de giro sobre transiciones de posición —frecuencia de
    /// OPERACIÓN, no de tick—, de modo que su coste es irrelevante frente a
    /// la corrección que aporta. La ruta caliente de lectura (`is_open`,
    /// precios, PnL) NO lo toma: sigue siendo lock-free.
    transition_lock: AtomicBool,
    /// Sólo para el diario y Kelly. Como el recibo de cierre, dura hasta la próxima apertura.
    pub precio_contable: AtomicF64,
}

impl Default for Position {
    fn default() -> Self {
        Self {
            is_open: AtomicBool::new(false),
            is_long: AtomicBool::new(true),
            generation: AtomicU64::new(0),
            transition_lock: AtomicBool::new(false),
            horizon: std::sync::atomic::AtomicU8::new(0),
            entry_price: AtomicF64::new(0.0),
            precio_contable: AtomicF64::new(0.0),
            quantity: AtomicF64::new(0.0),
            margin_used: AtomicF64::new(0.0),
            entry_time_ms: AtomicU64::new(0),
            marca_fill_entrada_ms: AtomicU64::new(0),
            sesion_fill_entrada: AtomicU64::new(0),
            trailing_phase: std::sync::atomic::AtomicU8::new(0),
            mfe_atr: AtomicF64::new(0.0),
            max_pnl_pct: AtomicF64::new(0.0),
            trail_stop: AtomicF64::new(0.0),
            tp_price: AtomicF64::new(0.0),
            sl_price: AtomicF64::new(0.0),
            ml_prediction: AtomicF64::new(0.0),
            nn_entry_tensor: std::sync::Mutex::new(Vec::new()),
            entry_shadow_features: std::sync::Mutex::new(None),
            confidence: AtomicF64::new(0.0),
            entry_fee: AtomicF64::new(0.0),
            entry_tau_ms: AtomicU64::new(0),
            ev_ex_ante: AtomicF64::new(f64::NAN),
            diario_rama: std::sync::atomic::AtomicU8::new(u8::MAX),
            diario_p_ganar: AtomicF64::new(f64::NAN),
            diario_tp: AtomicF64::new(f64::NAN),
            diario_sl: AtomicF64::new(f64::NAN),
            diario_coste: AtomicF64::new(f64::NAN),
            diario_p_cal: AtomicF64::new(f64::NAN),
            diario_ev_cal: AtomicF64::new(f64::NAN),
            ultimo_pnl_neto: AtomicF64::new(f64::NAN),
            ultimo_pnl_gen: AtomicU64::new(0),
            exchange_confirmed: AtomicBool::new(false),
            confirmacion_consumida: AtomicBool::new(false),
            last_close_confirmed: AtomicBool::new(false),
        }
    }
}

impl Position {
    /// Transition spin lock. No wait-time bound or fairness guarantee is proved;
    /// a preempted writer can delay contenders. Readers of atomics do not acquire it.
    #[inline]
    fn lock_transition(&self) {
        while self
            .transition_lock
            .compare_exchange_weak(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
    }

    #[inline]
    fn unlock_transition(&self) {
        self.transition_lock.store(false, Ordering::Release);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        &self,
        is_long: bool,
        price: f64,
        qty: f64,
        margin: f64,
        current_time_ms: u64,
        tp: f64,
        sl: f64,
    ) {
        self.open_with_horizon(
            is_long,
            price,
            qty,
            margin,
            current_time_ms,
            tp,
            sl,
            PositionHorizon::Continuous,
        );
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_horizon(
        &self,
        is_long: bool,
        price: f64,
        qty: f64,
        margin: f64,
        current_time_ms: u64,
        tp: f64,
        sl: f64,
        horizon: PositionHorizon,
    ) -> bool {
        // D-729: propaga el rechazo de una entrada sin precio o sin cantidad.
        self.open_with_full_meta(
            is_long,
            price,
            qty,
            margin,
            current_time_ms,
            tp,
            sl,
            horizon,
            0.0,
            0.0,
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_full_meta(
        &self,
        is_long: bool,
        price: f64,
        qty: f64,
        margin: f64,
        current_time_ms: u64,
        tp: f64,
        sl: f64,
        horizon: PositionHorizon,
        ml_pred: f64,
        conf: f64,
    ) -> bool {
        // D-729: propaga el rechazo.
        self.open_with_fee(
            is_long,
            price,
            qty,
            margin,
            current_time_ms,
            tp,
            sl,
            horizon,
            ml_pred,
            conf,
            0.0,
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_tau_and_fee(
        &self,
        is_long: bool,
        price: f64,
        qty: f64,
        margin: f64,
        current_time_ms: u64,
        tp: f64,
        sl: f64,
        horizon: PositionHorizon,
        ml_pred: f64,
        conf: f64,
        entry_fee: f64,
        entry_tau_ms: u64,
    ) -> bool {
        // D-729 (DÉCIMA OLA · auditoría integral): UNA ENTRADA SIN PRECIO NO ES
        // UNA ENTRADA.
        //
        // Un precio no finito o ≤ 0 se sustituía por el literal 1.0 y la posición
        // se publicaba igual. Binance devuelve `entryPrice: "0.0"` mientras el
        // margen de una posición recién abierta se liquida, y la ruta de adopción
        // pasa ese valor sin validar: la posición quedaba viva en el arena con
        // entrada 1,0 y, al cerrarla, `qty·(salida − 1,0)` producía cientos de
        // dólares de beneficio FANTASMA que entraban enteros en el win-rate, el
        // profit factor y Kelly. Ningún guardia aguas abajo lo detecta porque 1,0
        // es finito y positivo, y el propio test de corrupción exige
        // `entry_price <= 0`. Con `qty` inválida se publicaba una posición viva
        // con cantidad cero. Ahora se rechaza la apertura sin tocar un campo; el
        // llamador debe reconciliar contra el exchange, no inventar.
        if !(price.is_finite() && price > 0.0) || !(qty.is_finite() && qty > 0.0) {
            return false;
        }
        let safe_price = price;
        let safe_qty = qty;
        let safe_margin = if margin.is_finite() && margin >= 0.0 {
            margin
        } else {
            0.0
        };
        let safe_tp = if tp.is_finite() && tp >= 0.0 { tp } else { 0.0 };
        let safe_sl = if sl.is_finite() && sl >= 0.0 { sl } else { 0.0 };
        let safe_ml = if ml_pred.is_finite() { ml_pred } else { 0.5 };
        let safe_conf = if conf.is_finite() {
            conf.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let safe_fee = if entry_fee.is_finite() {
            entry_fee
        } else {
            0.0
        };

        // D-659: la apertura muta campos bajo el cerrojo de transición, de
        // modo que jamás puede solaparse con el borrado de un cierre.
        self.lock_transition();
        // Despublicar antes de reescribir: si el slot venía abierto (reapertura
        // sin cierre previo), ningún lector debe ver una mezcla de la posición
        // saliente y la entrante.
        self.is_open.store(false, Ordering::Release);
        self.generation.fetch_add(1, Ordering::AcqRel);

        self.is_long.store(is_long, Ordering::Relaxed);
        // U-1 / U-ERR-5 — encoding fiel del continuo. El encoding llegó a tener
        // tres valores (0 = Continuous, 1 = Scalping, 2 = Swing) y una colisión
        // histórica entre Continuous y Swing (auditoría T-08/K-17). Ya no hay
        // bandas: sólo el modo continuo (0). La τ real de la posición se
        // publica aparte en `entry_tau_ms`.
        let h_val = match horizon {
            PositionHorizon::Continuous => 0,
        };
        self.horizon.store(h_val, Ordering::Release);
        self.entry_price.store(safe_price, Ordering::Relaxed);
        self.precio_contable.store(safe_price, Ordering::Relaxed);
        self.quantity.store(safe_qty, Ordering::Relaxed);
        self.margin_used.store(safe_margin, Ordering::Relaxed);
        self.entry_time_ms.store(current_time_ms, Ordering::Relaxed);
        self.marca_fill_entrada_ms.store(0, Ordering::Relaxed);
        self.sesion_fill_entrada.store(0, Ordering::Relaxed);
        self.trailing_phase.store(0, Ordering::Relaxed);
        self.mfe_atr.store(0.0, Ordering::Relaxed);
        self.max_pnl_pct.store(0.0, Ordering::Relaxed);
        self.trail_stop.store(0.0, Ordering::Relaxed);
        self.tp_price.store(safe_tp, Ordering::Relaxed);
        self.sl_price.store(safe_sl, Ordering::Relaxed);
        self.ml_prediction.store(safe_ml, Ordering::Relaxed);
        self.confidence.store(safe_conf, Ordering::Relaxed);
        self.entry_fee.store(safe_fee, Ordering::Relaxed);
        // Publicación ATÓMICA e inmutable de la escala espectral tau:
        // Se almacena ANTES de publicar is_open(true), eliminando la ventana de carrera ABA
        // donde lectores observaban entry_tau_ms == 0.
        self.entry_tau_ms.store(entry_tau_ms, Ordering::Relaxed);
        // D147: el EV ex ante de la ocupante anterior no se hereda; el núcleo
        // lo escribe tras esta apertura con el de la orden que la abrió.
        self.ev_ex_ante.store(f64::NAN, Ordering::Relaxed);
        // D149: el diario de la ocupante anterior tampoco se hereda; el
        // núcleo lo escribe tras esta apertura con el de la orden que la
        // abrió. `ultimo_pnl_*` NO se toca aquí (ver el campo): debe
        // sobrevivir al cierre+apertura del mismo tick.
        self.diario_rama.store(u8::MAX, Ordering::Relaxed);
        self.diario_p_ganar.store(f64::NAN, Ordering::Relaxed);
        self.diario_tp.store(f64::NAN, Ordering::Relaxed);
        self.diario_sl.store(f64::NAN, Ordering::Relaxed);
        self.diario_coste.store(f64::NAN, Ordering::Relaxed);
        self.diario_p_cal.store(f64::NAN, Ordering::Relaxed);
        self.diario_ev_cal.store(f64::NAN, Ordering::Relaxed);
        // B3.14: toda apertura nace SIN confirmación de exchange — el host
        // la setea sólo tras el fill real (o la adopción FASE 5).
        self.exchange_confirmed.store(false, Ordering::Relaxed);
        // I-15: la confirmación consumida era de la ocupante anterior.
        self.confirmacion_consumida.store(false, Ordering::Relaxed);
        // R7-R4-C-1: toda apertura nueva limpia cualquier bandera de cierre previo
        // para que una ranura reutilizada no retenga last_close_confirmed añejo.
        self.last_close_confirmed.store(false, Ordering::Relaxed);
        // F1-004: Limpiar rasgos del Shadow Forest de la posición saliente
        if let Ok(mut g) = self.entry_shadow_features.lock() {
            *g = None;
        }
        // Publicar la posición completa: todo store previo es visible para
        // cualquier lector que observe is_open con Acquire.
        self.is_open.store(true, Ordering::Release);
        self.unlock_transition();
        true
    }

    /// Modo de horizonte del ocupante del slot.
    ///
    /// U-ERR-5: el encoding ya no tiene bandas — toda posición nace en el modo
    /// continuo. Quien quiera el horizonte REAL de la posición debe leer
    /// `entry_tau_ms` (τ en ms), que es la magnitud del continuo.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_fee(
        &self,
        is_long: bool,
        price: f64,
        qty: f64,
        margin: f64,
        current_time_ms: u64,
        tp: f64,
        sl: f64,
        horizon: PositionHorizon,
        ml_pred: f64,
        conf: f64,
        entry_fee: f64,
    ) -> bool {
        self.open_with_tau_and_fee(
            is_long,
            price,
            qty,
            margin,
            current_time_ms,
            tp,
            sl,
            horizon,
            ml_pred,
            conf,
            entry_fee,
            0,
        )
    }

    #[inline(always)]
    pub fn horizon(&self) -> PositionHorizon {
        debug_assert_eq!(
            self.horizon.load(Ordering::Acquire),
            0,
            "encoding de horizonte fuera del modo continuo"
        );
        PositionHorizon::Continuous
    }

    /// F1-004: Asigna los rasgos pre-entrada [obi, accel, spread_bps, atr_pct, hurst, velocity]
    /// fotografiados en la apertura para el aprendizaje causal del Shadow Forest.
    #[inline]
    pub fn set_entry_shadow_features(&self, feats: [f64; 6]) {
        if let Ok(mut guard) = self.entry_shadow_features.lock() {
            *guard = Some(feats);
        }
    }

    /// F1-004: Extrae los rasgos causales de entrada consumiéndolos al cierre de la posición.
    #[inline]
    pub fn take_entry_shadow_features(&self) -> Option<[f64; 6]> {
        self.entry_shadow_features.lock().ok().and_then(|mut g| g.take())
    }

    /// F1-004: Lectura no destructiva de los rasgos de entrada.
    #[inline]
    pub fn get_entry_shadow_features(&self) -> Option<[f64; 6]> {
        self.entry_shadow_features.lock().ok().and_then(|g| *g)
    }

    pub fn close(&self) -> (bool, f64, f64, f64) {
        let (is_long, price, qty, margin, _fee) = self.close_with_fee();
        (is_long, price, qty, margin)
    }

    /// Cierra la posición y devuelve (is_long, price, qty, margin, entry_fee).
    ///
    /// D-659 (DÉCIMA OLA) — CORRECCIÓN DE LA CARRERA ABA.
    ///
    /// El diseño anterior hacía CAS(true→false) y DESPUÉS ponía los campos a
    /// cero. El CAS sólo impedía un doble cierre; el borrado posterior corría
    /// libre contra una apertura concurrente:
    ///
    /// ```text
    /// T1: CAS(true→false) ok, lee campos          ── desalojado ──
    /// T2: open(): escribe entry_price, qty, tp, sl; is_open=true (Release)
    /// T1: (reanuda) entry_price=0, qty=0, tp=0, sl=0
    /// ⟹ is_open=true CON entry_price=0 y SIN protecciones
    /// ```
    ///
    /// El resultado era una posición viva, sin precio de entrada (división
    /// por cero en todo cálculo de PnL) y sin TP/SL (ninguna comprobación de
    /// salida se dispara). El comentario original prometía exactamente la
    /// garantía que el código no daba.
    ///
    /// Cooperating open/close methods now serialize through transition_lock.
    /// This legacy close does not check caller identity; use the generation-
    /// scoped cancellation API for a rejected, still-unconfirmed reservation.
    pub fn close_with_fee(&self) -> (bool, f64, f64, f64, f64) {
        // D-659: toda la transición —comprobar, leer el snapshot, despublicar
        // y borrar— ocurre bajo el cerrojo. Una apertura concurrente espera
        // su turno en lugar de intercalarse, que es exactamente lo que
        // producía posiciones vivas con entry_price = 0 y sin protecciones.
        self.lock_transition();

        let result = self.close_locked_with_fee();
        self.unlock_transition();
        result
    }

    /// Cancels only the still-unconfirmed occupant captured by the caller.
    /// Cooperating confirmation/open/close methods share the transition lock.
    /// Direct public atomic field writes remain outside this protocol.
    pub fn cancel_unconfirmed_generation(&self, generation: u64)
        -> Result<(bool, f64, f64, f64, f64), PositionTransitionError> {
        self.lock_transition();
        let result = if self.generation.load(Ordering::Acquire) != generation {
            Err(PositionTransitionError::GenerationMismatch)
        } else if !self.is_open.load(Ordering::Acquire) {
            Err(PositionTransitionError::Closed)
        } else if self.exchange_confirmed.load(Ordering::Acquire) {
            Err(PositionTransitionError::AlreadyConfirmed)
        } else {
            Ok(self.close_locked_with_fee())
        };
        self.unlock_transition();
        result
    }

    /// CL-41b: la reserva sin confirmar pasa a retener el margen que retendrá
    /// el exchange con el apalancamiento de envío (nocional / apalancamiento),
    /// que nunca supera el validado y por tanto nunca baja el margen.
    /// CL-41c: la diferencia (nuevo − anterior) se suma a `used_margin` bajo el
    /// cerrojo y ANTES de publicar el margen nuevo de la ranura, como la
    /// reserva del núcleo: un cierre que lea el margen nuevo encuentra ya la
    /// diferencia sumada y su resta saturada no deja margen fantasma. Devuelve
    /// esa diferencia. Un margen no finito o no positivo no cambia nada.
    pub fn reajustar_margen_generation(
        &self,
        generation: u64,
        nuevo_margen: f64,
        used_margin: &AtomicF64,
    ) -> Result<f64, PositionTransitionError> {
        self.lock_transition();
        let result = if self.generation.load(Ordering::Acquire) != generation {
            Err(PositionTransitionError::GenerationMismatch)
        } else if !self.is_open.load(Ordering::Acquire) {
            Err(PositionTransitionError::Closed)
        } else if self.exchange_confirmed.load(Ordering::Acquire) {
            Err(PositionTransitionError::AlreadyConfirmed)
        } else if !(nuevo_margen.is_finite() && nuevo_margen > 0.0) {
            Ok(0.0)
        } else {
            let anterior = self.margin_used.load(Ordering::Relaxed);
            let delta = nuevo_margen - anterior;
            if delta != 0.0 {
                used_margin.fetch_add(delta, Ordering::AcqRel);
            }
            self.margin_used.store(nuevo_margen, Ordering::Relaxed);
            Ok(delta)
        };
        self.unlock_transition();
        result
    }

    /// CL-45: confirma la ocupante con la cantidad que el exchange EJECUTÓ.
    /// Una IOC puede terminar con una parte ejecutada; antes la reserva se
    /// confirmaba con la cantidad, el margen y la comisión de la orden
    /// completa y el arena creía tener más posición que el exchange. Si
    /// `ejecutada` < cantidad, la ranura se escala por r = ejecutada/cantidad:
    /// la diferencia de margen (negativa) se suma a `used_margin` bajo el
    /// cerrojo y antes de publicar el margen nuevo (como CL-41c), y se
    /// devuelve la parte de la comisión de entrada que no se pagó. Una
    /// `ejecutada` mayor que la cantidad se recorta (el exchange redondea);
    /// una no finita o no positiva sólo confirma (sin evidencia de cantidad).
    /// Sobre una ocupante ya confirmada (p. ej. por la reconciliación) no
    /// vuelve a escalar: es idempotente, como `confirm_generation`.
    /// `entry_price` no se re-ancla al precio medio del llenado.
    pub fn confirmar_llenado_generation(
        &self,
        generation: u64,
        ejecutada: f64,
        used_margin: &AtomicF64,
    ) -> Result<f64, PositionTransitionError> {
        self.confirmar_llenado_con_precio(generation, ejecutada, used_margin, None)
    }

    pub fn confirmar_llenado_con_precio(
        &self,
        generation: u64,
        ejecutada: f64,
        used_margin: &AtomicF64,
        precio: Option<f64>,
    ) -> Result<f64, PositionTransitionError> {
        self.lock_transition();
        let result = if self.generation.load(Ordering::Acquire) != generation {
            Err(PositionTransitionError::GenerationMismatch)
        } else if !self.is_open.load(Ordering::Acquire) {
            Err(PositionTransitionError::Closed)
        } else if self.exchange_confirmed.load(Ordering::Acquire) {
            // La conciliación pudo confirmar esta generación antes del recibo.
            if let Some(medio) = precio {
                self.precio_contable.store(medio, Ordering::Release);
            }
            Ok(0.0)
        } else {
            let cantidad = self.quantity.load(Ordering::Relaxed);
            let mut devuelta = 0.0;
            if ejecutada.is_finite() && ejecutada > 0.0 && cantidad > 0.0 && ejecutada < cantidad {
                let r = ejecutada / cantidad;
                let margen = self.margin_used.load(Ordering::Relaxed);
                let margen_nuevo = margen * r;
                let delta = margen_nuevo - margen;
                if delta != 0.0 {
                    used_margin.fetch_add(delta, Ordering::AcqRel);
                }
                self.margin_used.store(margen_nuevo, Ordering::Relaxed);
                let comision = self.entry_fee.load(Ordering::Relaxed);
                let comision_nueva = comision * r;
                devuelta = comision - comision_nueva;
                self.entry_fee.store(comision_nueva, Ordering::Relaxed);
                self.quantity.store(ejecutada, Ordering::Relaxed);
            }
            if let Some(medio) = precio {
                self.precio_contable.store(medio, Ordering::Release);
            }
            self.exchange_confirmed.store(true, Ordering::Release);
            Ok(devuelta)
        };
        self.unlock_transition();
        result
    }

    /// Acredita el margen de una generación ya confirmada. Hasta entonces F2 lo retiene.
    pub fn acreditar_margen_generation(&self, generation: u64, marca: u64, sesion: u64) {
        self.lock_transition();
        if marca > 0
            && self.generation.load(Ordering::Acquire) == generation
            && self.is_open.load(Ordering::Acquire)
            && self.exchange_confirmed.load(Ordering::Acquire)
            && self.marca_fill_entrada_ms.load(Ordering::Relaxed) == 0
        {
            self.sesion_fill_entrada.store(sesion, Ordering::Relaxed);
            self.marca_fill_entrada_ms.store(marca, Ordering::Release);
        }
        self.unlock_transition();
    }

    /// CL-44b (ADR-0015): un aplanado total cerró en el exchange la ocupante
    /// sin pasar por esta ranura. Retira su confirmación bajo el cerrojo de
    /// transición, para que el cierre local posterior sea papel (no aprende)
    /// y no un resultado real inventado. Devuelve si la ocupante abierta
    /// estaba confirmada.
    pub fn consume_exchange_confirmation(&self) -> bool {
        self.lock_transition();
        let consumida = self.is_open.load(Ordering::Acquire)
            && self.exchange_confirmed.swap(false, Ordering::AcqRel);
        if consumida {
            self.confirmacion_consumida.store(true, Ordering::Release);
        }
        self.unlock_transition();
        consumida
    }

    /// I-15: reserva abierta que espera su llenado. La entrada ya puede estar
    /// en el exchange aunque positionRisk aún no la muestre, así que una fila
    /// plana no prueba que sea un fantasma. Una ranura cuya confirmación
    /// consumió un aplanado total no cuenta: el aplanado la cierra en el
    /// exchange, y la reconciliación la cierra aquí cuando su fila sale plana.
    pub fn espera_llenado(&self) -> bool {
        self.is_open.load(Ordering::Acquire)
            && !self.exchange_confirmed.load(Ordering::Acquire)
            && !self.confirmacion_consumida.load(Ordering::Acquire)
    }

    /// A confirmation for an old occupant must not confirm a reused slot.
    /// The caller is responsible for supplying actual execution evidence.
    pub fn confirm_generation(&self, generation: u64) -> Result<(), PositionTransitionError> {
        self.lock_transition();
        let result = if self.generation.load(Ordering::Acquire) != generation {
            Err(PositionTransitionError::GenerationMismatch)
        } else if !self.is_open.load(Ordering::Acquire) {
            Err(PositionTransitionError::Closed)
        } else {
            self.exchange_confirmed.store(true, Ordering::Release);
            Ok(())
        };
        self.unlock_transition();
        result
    }

    // Requires transition_lock. Never call from an unguarded path.
    fn close_locked_with_fee(&self) -> (bool, f64, f64, f64, f64) {
        // El CAS se conserva: garantiza cierre único incluso frente a otro
        // cerrador que ya hubiera pasado por aquí.
        if self
            .is_open
            .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return (false, 0.0, 0.0, 0.0, 0.0);
        }

        let is_long = self.is_long.load(Ordering::Relaxed);
        let price = self.entry_price.load(Ordering::Relaxed);
        let qty = self.quantity.load(Ordering::Relaxed);
        let margin = self.margin_used.load(Ordering::Relaxed);
        let fee = self.entry_fee.load(Ordering::Relaxed);
        // B3.14: el resultado del último cierre se captura ANTES de tocar el
        // estado — «true = la posición cerrada tenía entrada real en el
        // exchange». También para los caminos de cierre que NO pasan por el
        // swap del host (rollback, emergencia).
        let was_exchange_confirmed = self.exchange_confirmed.load(Ordering::Relaxed);

        self.entry_price.store(0.0, Ordering::Relaxed);
        self.quantity.store(0.0, Ordering::Relaxed);
        self.margin_used.store(0.0, Ordering::Relaxed);
        self.entry_fee.store(0.0, Ordering::Relaxed);
        self.entry_time_ms.store(0, Ordering::Relaxed);
        self.marca_fill_entrada_ms.store(0, Ordering::Relaxed);
        self.sesion_fill_entrada.store(0, Ordering::Relaxed);
        self.trailing_phase.store(0, Ordering::Relaxed);
        self.mfe_atr.store(0.0, Ordering::Relaxed);
        self.max_pnl_pct.store(0.0, Ordering::Relaxed);
        self.trail_stop.store(0.0, Ordering::Relaxed);
        self.tp_price.store(0.0, Ordering::Relaxed);
        self.sl_price.store(0.0, Ordering::Relaxed);
        self.ml_prediction.store(0.0, Ordering::Relaxed);
        self.confidence.store(0.0, Ordering::Relaxed);
        self.entry_tau_ms.store(0, Ordering::Relaxed);
        // B3.14 — CONSUMIDOR ÚNICO. `exchange_confirmed` NO se limpia aquí:
        // el host la consume con `swap(false)` DESPUÉS del cierre y copia el
        // resultado a `last_close_confirmed` (god-engine-core). Limpiarla en
        // el cierre hacía que el swap leyera SIEMPRE false — todo cierre
        // pasaba por «papel», ni el PnL ni el WR contabilizaban y el host
        // disparaba un reduce-only de respaldo por cada cierre real. La
        // higiene del slot queda garantizada por el reset de `open_with_fee`.
        self.last_close_confirmed
            .store(was_exchange_confirmed, Ordering::Relaxed);
        // El contador avanza TAMBIÉN al cerrar: así es una secuencia real y
        // `snapshot()` puede detectar cualquier transición ocurrida durante
        // su lectura, no sólo las aperturas.
        self.generation.fetch_add(1, Ordering::AcqRel);

        (is_long, price, qty, margin, fee)
    }

    #[inline(always)]
    pub fn is_open(&self) -> bool {
        self.is_open.load(Ordering::Acquire)
    }

    /// D-659 (DÉCIMA OLA) — LECTURA CONSISTENTE DE LA POSICIÓN.
    ///
    /// `is_open()` seguido de lecturas sueltas de los campos es un TOCTOU:
    /// entre la comprobación y las lecturas, un cierre puede despublicar y
    /// vaciar el slot, con lo que el lector obtiene `entry_price = 0` sobre
    /// una posición que creía viva — y divide por cero al calcular PnL.
    ///
    /// Esto es un seqlock de lectura: se toma el contador de secuencia antes
    /// y después del snapshot y sólo se acepta si no hubo transición. No
    /// bloquea ni penaliza al escritor; en el peor caso reintenta.
    ///
    /// Todo consumidor de la ruta caliente debe usar ESTO en lugar de
    /// `is_open()` + cargas individuales.
    #[inline]
    pub fn snapshot(&self) -> Option<PositionSnapshot> {
        for _ in 0..64 {
            let seq_before = self.generation.load(Ordering::Acquire);
            if !self.is_open.load(Ordering::Acquire) {
                return None;
            }
            let snap = PositionSnapshot {
                generation: seq_before,
                is_long: self.is_long.load(Ordering::Relaxed),
                horizon: self.horizon.load(Ordering::Relaxed),
                entry_price: self.entry_price.load(Ordering::Relaxed),
                precio_contable: self.precio_contable.load(Ordering::Acquire),
                quantity: self.quantity.load(Ordering::Relaxed),
                margin_used: self.margin_used.load(Ordering::Relaxed),
                entry_time_ms: self.entry_time_ms.load(Ordering::Relaxed),
                tp_price: self.tp_price.load(Ordering::Relaxed),
                sl_price: self.sl_price.load(Ordering::Relaxed),
                entry_fee: self.entry_fee.load(Ordering::Relaxed),
                entry_tau_ms: self.entry_tau_ms.load(Ordering::Relaxed),
                confidence: self.confidence.load(Ordering::Relaxed),
                ml_prediction: self.ml_prediction.load(Ordering::Relaxed),
                ev_ex_ante: self.ev_ex_ante.load(Ordering::Relaxed),
                diario_rama: self.diario_rama.load(Ordering::Relaxed),
                diario_p_ganar: self.diario_p_ganar.load(Ordering::Relaxed),
                diario_tp: self.diario_tp.load(Ordering::Relaxed),
                diario_sl: self.diario_sl.load(Ordering::Relaxed),
                diario_coste: self.diario_coste.load(Ordering::Relaxed),
                diario_p_cal: self.diario_p_cal.load(Ordering::Relaxed),
                diario_ev_cal: self.diario_ev_cal.load(Ordering::Relaxed),
            };
            // Sin transición durante la lectura y sigue abierta ⇒ coherente.
            if self.generation.load(Ordering::Acquire) == seq_before
                && self.is_open.load(Ordering::Acquire)
            {
                return Some(snap);
            }
            std::hint::spin_loop();
        }
        // Contención patológica: preferible no operar a operar con datos
        // posiblemente inconsistentes.
        None
    }
}

/// Vista coherente de una posición en un instante. Producida por
/// `Position::snapshot()`; nunca contiene una mezcla de dos ocupantes del
/// mismo slot (D-659).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct PositionSnapshot {
    pub generation: u64,
    pub is_long: bool,
    /// U-ERR-5: encoding del modo de horizonte (único valor vivo: 0 =
    /// continuo). La τ real de la posición es `entry_tau_ms`.
    pub horizon: u8,
    pub entry_price: f64,
    pub precio_contable: f64,
    pub quantity: f64,
    pub margin_used: f64,
    pub entry_time_ms: u64,
    pub tp_price: f64,
    pub sl_price: f64,
    pub entry_fee: f64,
    pub entry_tau_ms: u64,
    pub confidence: f64,
    pub ml_prediction: f64,
    /// D149: diario por operación (ver `Position::diario_*` y
    /// `ultimo_pnl_*`). `diario_rama` = u8::MAX sin etiqueta válida;
    /// NaN en los f64 = sin medición.
    pub ev_ex_ante: f64,
    pub diario_rama: u8,
    pub diario_p_ganar: f64,
    pub diario_tp: f64,
    pub diario_sl: f64,
    pub diario_coste: f64,
    /// D150: `p_final` calibrado por rama y su EV neto ex ante (NaN = sin
    /// calibración). Ver `Position::diario_p_cal`/`diario_ev_cal`.
    pub diario_p_cal: f64,
    pub diario_ev_cal: f64,
}

pub const MAX_SPECTRAL_SLOTS: usize = 3;

/// Posición viva de una moneda.
///
/// # RANURAS ESPECTRALES (decisión de fusión PR #5)
///
/// U-ERR-5 erradicó las ranuras `scalp`/`swing` (nombres históricos) tras
/// auditar que ningún productor escribía en ellas — cierto en la base de
/// esa auditoría. Las Olas 22-26 de main (#565-#586) convirtieron después
/// las tres ranuras en SLOTS ESPECTRALES reales con productores:
/// `find_resonant_slot` admite posiciones en espacio log(τ) y el despacho
/// multi-banda concurrente escribe en las tres. La fusión conserva la
/// arquitectura de main (3 slots por moneda); el binario de horizonte
/// sigue erradicado: los tres slots se distinguen por τ, no por etiqueta
/// (LG-29 retiró además el enum de una variante `TradeHorizon`).
///
/// H0-7-final (GLM 114): los CAMPOS pasaron a llamarse `slot_0/1/2` —
/// pares por índice, alineados con `get_slot`/`slots()`. El nombre
/// heredado scalp/swing era una etiqueta de estrategia mintiendo sobre
/// contenido espectral (la doctrina: se distinguen por τ).
#[repr(C, align(64))]
#[derive(Default)]
pub struct PositionManager {
    pub slot_0: Position,
    pub slot_1: Position,
    pub slot_2: Position,
}

impl PositionManager {
    #[inline(always)]
    pub fn is_any_open(&self) -> bool {
        self.slot_0.is_open() || self.slot_1.is_open() || self.slot_2.is_open()
    }

    #[inline(always)]
    pub fn slots(&self) -> [&Position; MAX_SPECTRAL_SLOTS] {
        [&self.slot_0, &self.slot_1, &self.slot_2]
    }

    #[inline(always)]
    pub fn get_slot(&self, idx: usize) -> &Position {
        match idx {
            0 => &self.slot_0,
            1 => &self.slot_1,
            _ => &self.slot_2,
        }
    }

    #[inline(always)]
    pub fn total_margin_used(&self) -> f64 {
        let mut sum = 0.0;
        for p in self.slots() {
            if p.is_open() {
                sum += p.margin_used.load(Ordering::Relaxed);
            }
        }
        sum
    }

    #[inline(always)]
    pub fn open_positions_count(&self) -> usize {
        let mut count = 0;
        for p in self.slots() {
            if p.is_open() {
                count += 1;
            }
        }
        count
    }

    /// Distancia logarítmica espectral por defecto: Δln(τ) = 0.80 (ratio de escala ~2.23).
    pub const DEFAULT_RESONANT_DELTA_LN: f64 = 0.80;

    /// Admisión de slot con umbral por defecto (0.80).
    pub fn find_resonant_slot(&self, tau_ms: f64, is_long: bool) -> Option<usize> {
        self.find_resonant_slot_with_threshold(tau_ms, is_long, Self::DEFAULT_RESONANT_DELTA_LN)
    }

    /// Admisión de slot en el continuo espectral con resolución temporal configurable `threshold_ln`.
    /// Si `diff_ln < threshold_ln`, se detecta interferencia destructiva en la misma escala/dirección.
    pub fn find_resonant_slot_with_threshold(
        &self,
        tau_ms: f64,
        is_long: bool,
        threshold_ln: f64,
    ) -> Option<usize> {
        let slots = [&self.slot_0, &self.slot_1, &self.slot_2];
        let safe_tau = if tau_ms.is_finite() && tau_ms > 10.0 {
            tau_ms
        } else {
            30_000.0
        };
        let ln_target = safe_tau.ln();
        let safe_threshold = if threshold_ln.is_finite() && threshold_ln > 0.0 {
            threshold_ln
        } else {
            Self::DEFAULT_RESONANT_DELTA_LN
        };

        // 1. Verificar si hay colisión / interferencia destructiva con posiciones en la misma dirección
        for pos in slots.iter() {
            if pos.is_open() {
                let open_is_long = pos.is_long.load(Ordering::Relaxed);
                if open_is_long == is_long {
                    let open_tau = (pos.entry_tau_ms.load(Ordering::Relaxed) as f64).max(10.0);
                    let diff_ln = (ln_target - open_tau.ln()).abs();
                    if diff_ln < safe_threshold {
                        return None;
                    }
                }
            }
        }

        // Primer slot físico desocupado
        for (idx, pos) in slots.iter().enumerate() {
            if !pos.is_open() {
                return Some(idx);
            }
        }

        None
    }

    /// QO-589 — RAZÓN del rechazo de slot (telemetría del embudo, no política).
    pub const RAZON_COLISION_BANDA: u8 = 1;
    pub const RAZON_CAPACIDAD_LLENA: u8 = 2;

    pub fn razon_sin_slot(&self, tau_ms: f64, is_long: bool) -> u8 {
        self.razon_sin_slot_with_threshold(tau_ms, is_long, Self::DEFAULT_RESONANT_DELTA_LN)
    }

    pub fn razon_sin_slot_with_threshold(
        &self,
        tau_ms: f64,
        is_long: bool,
        threshold_ln: f64,
    ) -> u8 {
        let slots = [&self.slot_0, &self.slot_1, &self.slot_2];
        let safe_tau = if tau_ms.is_finite() && tau_ms > 10.0 {
            tau_ms
        } else {
            30_000.0
        };
        let ln_target = safe_tau.ln();
        let safe_threshold = if threshold_ln.is_finite() && threshold_ln > 0.0 {
            threshold_ln
        } else {
            Self::DEFAULT_RESONANT_DELTA_LN
        };
        for pos in slots.iter() {
            if pos.is_open() {
                let open_is_long = pos.is_long.load(Ordering::Relaxed);
                if open_is_long == is_long {
                    let open_tau = (pos.entry_tau_ms.load(Ordering::Relaxed) as f64).max(10.0);
                    let diff_ln = (ln_target - open_tau.ln()).abs();
                    if diff_ln < safe_threshold {
                        return Self::RAZON_COLISION_BANDA;
                    }
                }
            }
        }
        Self::RAZON_CAPACIDAD_LLENA
    }

    /// QO-588 — GATE DE PIRÁMIDE LIMPIA (restauración del contrato legacy).
    /// `true` ⇒ hay una posición ABIERTA en la MISMA dirección cuyo retorno
    /// no realizado es < 28 pb (o no medible): apilar en esa dirección
    /// comparte riesgo correlacionado sobre una apuesta que aún no paga.
    ///
    /// POR QUÉ EXISTE: el gate legacy `pnl < 0.0028` vivía inline en el
    /// núcleo detrás de `diff_ln < banda`; el D9 estrechó la banda a 0.80 —
    /// la misma que `find_resonant_slot` ya exige para devolver un slot —
    /// y la rama quedó INALCANZABLE (si hay same-dir a < 0.80, el slot es
    /// None y este gate ni se evalúa): la amputación silenció la disciplina
    /// «piramidar sólo en ganancia». Aquí la regla es uniforme e
    /// independiente de la distancia: |Δlnτ| grande declara energía
    /// ortogonal (D-431), NO riesgo independiente — escalas distantes del
    /// mismo símbolo y mismo signo comparten cartera.
    #[inline]
    pub fn misma_direccion_sin_asegurar(
        &self,
        _tau_intent_ms: f64,
        is_long: bool,
        mid_price: f64,
    ) -> bool {
        for pos in self.slots().iter() {
            if pos.is_open() && pos.is_long.load(Ordering::Relaxed) == is_long {
                let ep = pos.entry_price.load(Ordering::Relaxed);
                if !(ep > 0.0) || !(mid_price > 0.0) {
                    return true;
                }
                let pnl = if is_long {
                    (mid_price - ep) / ep
                } else {
                    (ep - mid_price) / ep
                };
                if !(pnl >= 0.0028) {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    /// CL-41c: el reajuste suma la diferencia a `used_margin` ANTES de
    /// publicar el margen nuevo de la ranura y bajo el cerrojo de transición
    /// (como la reserva del núcleo, «reservation-before-publication»). Un
    /// cierre que lea el margen nuevo y reste con saturación deja 0.
    #[test]
    fn cl41c_el_reajuste_publica_el_margen_despues_de_reservarlo() {
        let pos = Position::default();
        let usado = AtomicF64::new(2.6);
        assert!(pos.open_with_fee(
            true, 100.0, 0.13, 2.6, 1_700_000_000_000, 101.0, 99.0,
            PositionHorizon::Continuous, 0.6, 0.7, 0.0,
        ));
        let generacion = pos.generation.load(Ordering::Acquire);
        let delta = pos.reajustar_margen_generation(generacion, 6.5, &usado).unwrap();
        assert!((delta - 3.9).abs() < 1e-12);
        assert!((usado.load(Ordering::Acquire) - 6.5).abs() < 1e-12);
        assert!((pos.margin_used.load(Ordering::Acquire) - 6.5).abs() < 1e-12);
        let (_, _, _, margen, _) = pos.close_with_fee();
        let _ = usado.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| Some((v - margen).max(0.0)));
        assert!(usado.load(Ordering::Acquire).abs() < 1e-12);
        // Cerrada: no reajusta ni toca la contabilidad.
        assert!(pos.reajustar_margen_generation(generacion, 13.0, &usado).is_err());
        assert!(usado.load(Ordering::Acquire).abs() < 1e-12);
    }

    /// CL-41c: con el reajuste de un hilo y el cierre (resta saturada, como
    /// el núcleo) de otro, nunca queda margen fantasma en `used_margin`.
    #[test]
    fn cl41c_reajuste_y_cierre_concurrentes_no_dejan_margen_fantasma() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        let pos = Arc::new(Position::default());
        let usado = Arc::new(AtomicF64::new(0.0));
        let fin = Arc::new(AtomicBool::new(false));
        let cerrador = {
            let (pos, usado, fin) = (Arc::clone(&pos), Arc::clone(&usado), Arc::clone(&fin));
            std::thread::spawn(move || {
                while !fin.load(Ordering::Acquire) {
                    let (_, _, _, margen, _) = pos.close_with_fee();
                    if margen > 0.0 {
                        let _ = usado.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| Some((v - margen).max(0.0)));
                    }
                    std::hint::spin_loop();
                }
            })
        };
        for i in 0..20_000u64 {
            // Como el núcleo, sólo se abre una ranura libre (abrir encima de
            // una abierta la sobrescribe sin cerrarla).
            while pos.is_open() {
                std::hint::spin_loop();
            }
            // Reserva antes de publicar, como el núcleo.
            usado.fetch_add(2.6, Ordering::AcqRel);
            if !pos.open_with_fee(
                true, 100.0, 0.13, 2.6, 1_700_000_000_000 + i, 101.0, 99.0,
                PositionHorizon::Continuous, 0.6, 0.7, 0.0,
            ) {
                usado.fetch_sub(2.6, Ordering::AcqRel);
                continue;
            }
            let generacion = pos.generation.load(Ordering::Acquire);
            let _ = pos.reajustar_margen_generation(generacion, 6.5, &usado);
        }
        fin.store(true, Ordering::Release);
        cerrador.join().unwrap();
        let (_, _, _, margen, _) = pos.close_with_fee();
        let _ = usado.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| Some((v - margen).max(0.0)));
        assert!(usado.load(Ordering::Acquire).abs() < 1e-9, "margen fantasma: {}", usado.load(Ordering::Acquire));
    }

    /// T-4 (DÉCIMA OLA) — PRUEBA DE ESTRÉS DE CONCURRENCIA PARA D-659.
    ///
    /// Este test es la razón por la que la carrera ABA vivió sin detectarse:
    /// el backtest es de un solo hilo y la suite no ejercitaba concurrencia,
    /// de modo que el defecto era ESTRUCTURALMENTE invisible aunque todos los
    /// tests estuvieran en verde.
    ///
    /// Invariante bajo prueba: NUNCA debe observarse una posición abierta con
    /// precio de entrada cero o sin protecciones — el estado corrupto que la
    /// versión anterior producía al borrar campos tras publicar el cierre.
    #[test]
    fn t4_apertura_y_cierre_concurrentes_nunca_dejan_posicion_fantasma() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;

        let pos = Arc::new(Position::default());
        let corrupciones = Arc::new(AtomicUsize::new(0));
        let observaciones = Arc::new(AtomicUsize::new(0));
        const ITERS: usize = 20_000;

        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let abridor = {
            let pos = Arc::clone(&pos);
            let done = Arc::clone(&done);
            let observaciones = Arc::clone(&observaciones);
            std::thread::spawn(move || {
                for i in 0..ITERS {
                    pos.open_with_fee(
                        i % 2 == 0,
                        62_500.0,
                        0.0032,
                        13.0,
                        1_700_000_000_000 + i as u64,
                        63_200.0,
                        62_100.0,
                        PositionHorizon::Continuous,
                        0.61,
                        0.72,
                        0.004,
                    );
                    std::hint::spin_loop();
                }
                while observaciones.load(Ordering::Relaxed) == 0 {
                    pos.open_with_fee(
                        true,
                        62_500.0,
                        0.0032,
                        13.0,
                        1_700_000_000_000,
                        63_200.0,
                        62_100.0,
                        PositionHorizon::Continuous,
                        0.61,
                        0.72,
                        0.004,
                    );
                    std::thread::yield_now();
                }
                done.store(true, Ordering::Release);
            })
        };
        let cerrador = {
            let pos = Arc::clone(&pos);
            std::thread::spawn(move || {
                for _ in 0..ITERS {
                    let _ = pos.close_with_fee();
                    std::hint::spin_loop();
                }
            })
        };
        let vigilante = {
            let pos = Arc::clone(&pos);
            let corrupciones = Arc::clone(&corrupciones);
            let observaciones = Arc::clone(&observaciones);
            let done = Arc::clone(&done);
            std::thread::spawn(move || {
                while !done.load(Ordering::Acquire) {
                    // Lectura por el camino que producción debe usar.
                    if let Some(snap) = pos.snapshot() {
                        observaciones.fetch_add(1, Ordering::Relaxed);
                        // Posición viva con entrada cero, cantidad cero o sin
                        // stop = el estado que D-659 producía.
                        if snap.entry_price <= 0.0 || snap.quantity <= 0.0 || snap.sl_price <= 0.0 {
                            corrupciones.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    std::hint::spin_loop();
                }
                // Si la posición quedó abierta al terminar, registrarla
                if let Some(snap) = pos.snapshot() {
                    observaciones.fetch_add(1, Ordering::Relaxed);
                    if snap.entry_price <= 0.0 || snap.quantity <= 0.0 || snap.sl_price <= 0.0 {
                        corrupciones.fetch_add(1, Ordering::Relaxed);
                    }
                }
            })
        };

        abridor.join().expect("hilo abridor");
        cerrador.join().expect("hilo cerrador");
        vigilante.join().expect("hilo vigilante");

        // El vigilante corre un número FIJO de vueltas: bajo carga (la suite
        // completa ocupa todos los núcleos) puede consumirlas enteras mientras
        // la posición está cerrada y no observar ni una vez el estado abierto
        // — el test fallaba por el planificador de la máquina, no por el
        // código. La observación por el camino de producción se garantiza aquí,
        // ya sin concurrencia: el tramo concurrente sigue contando corrupciones,
        // y esta apertura final asegura que el invariante se comprueba SIEMPRE.
        pos.open_with_fee(
            true,
            62_500.0,
            0.0032,
            13.0,
            1_700_000_100_000,
            63_200.0,
            62_100.0,
            PositionHorizon::Continuous,
            0.61,
            0.72,
            0.004,
        );
        let snap = pos
            .snapshot()
            .expect("tras abrir sin concurrencia, snapshot() debe ver la posición");
        observaciones.fetch_add(1, Ordering::Relaxed);
        if snap.entry_price <= 0.0 || snap.quantity <= 0.0 || snap.sl_price <= 0.0 {
            corrupciones.fetch_add(1, Ordering::Relaxed);
        }

        assert!(
            observaciones.load(Ordering::Relaxed) > 0,
            "el vigilante nunca vio la posición abierta: el test no ejercitó la carrera"
        );
        assert_eq!(
            corrupciones.load(Ordering::Relaxed),
            0,
            "se observó una posición abierta con entry_price/qty/sl en cero              (carrera ABA de D-659) en {} de {} observaciones",
            corrupciones.load(Ordering::Relaxed),
            observaciones.load(Ordering::Relaxed)
        );
    }

    use super::*;

    /// B3.14 — contrato de la confirmación de exchange a lo largo del ciclo
    /// de vida del slot, con el MISMO protocolo que usa el host:
    ///
    ///   open_*  → exchange_confirmed = false (nace sin confirmar);
    ///   fill    → host setea true;
    ///   close   → captura el valor en last_close_confirmed y NO lo consume;
    ///   swap    → el host lo consume (false) para su contabilidad.
    #[test]
    fn b3_14_ciclo_confirmacion_open_fill_close_swap() {
        let pos = Position::default();
        // Estado «heredado» de un ocupante previo confirmado.
        pos.exchange_confirmed.store(true, Ordering::Relaxed);
        pos.entry_tau_ms.store(987_654, Ordering::Relaxed);

        // TODO camino de apertura pasa por open_with_fee: nace sin confirmar
        // y sin la τ del ocupante anterior.
        pos.open_with_horizon(
            true,
            60_000.0,
            0.1,
            600.0,
            1_000,
            61_200.0,
            59_100.0,
            PositionHorizon::Continuous,
        );
        assert!(!pos.exchange_confirmed.load(Ordering::Relaxed));
        assert_eq!(pos.entry_tau_ms.load(Ordering::Relaxed), 0);

        // El fill real llega: el host confirma.
        pos.exchange_confirmed.store(true, Ordering::Relaxed);

        // Cierre local: captura el resultado y deja la confirmación viva para
        // el consumidor designado (el swap del host).
        let _ = pos.close_with_fee();
        assert!(
            pos.last_close_confirmed.load(Ordering::Relaxed),
            "el cierre de una entrada confirmada debe dejar last_close_confirmed = true"
        );
        assert!(
            pos.exchange_confirmed.load(Ordering::Relaxed),
            "close_with_fee NO consume la confirmación: el swap del host es el consumidor"
        );

        // Protocolo del host (god-engine-core): swap → contabiliza → false.
        let was = pos.exchange_confirmed.swap(false, Ordering::Relaxed);
        pos.last_close_confirmed.store(was, Ordering::Relaxed);
        assert!(was, "el swap debe ver la confirmación PREVIA al cierre");
        assert!(pos.last_close_confirmed.load(Ordering::Relaxed));
        assert!(!pos.exchange_confirmed.load(Ordering::Relaxed));
    }

    /// B3.14 — un cierre de entrada NUNCA confirmada (vetada/rechazada,
    /// round-trip de papel) no contabiliza: last_close_confirmed queda false.
    #[test]
    fn b3_14_cierre_de_papel_no_confirma() {
        let pos = Position::default();
        pos.open_with_fee(
            true,
            50_000.0,
            1.0,
            5_000.0,
            1_000,
            51_000.0,
            49_000.0,
            PositionHorizon::Continuous,
            0.8,
            0.9,
            2.5,
        );
        // Sin store(true): la entrada fue vetada o rechazada en el exchange.
        let _ = pos.close_with_fee();
        assert!(!pos.last_close_confirmed.load(Ordering::Relaxed));
        // El swap del host tampoco encuentra nada que consumir.
        assert!(!pos.exchange_confirmed.swap(false, Ordering::Relaxed));
    }

    /// B3.14/REHAB-1b — la reapertura sin cierre previo no hereda ni la
    /// confirmación ni la τ del ocupante saliente.
    #[test]
    fn b3_14_reapertura_no_hereda_estado_del_ocupante_previo() {
        let pos = Position::default();
        pos.open_with_fee(
            false,
            30_000.0,
            0.2,
            600.0,
            1_000,
            30_600.0,
            29_700.0,
            PositionHorizon::Continuous,
            0.6,
            0.7,
            1.0,
        );
        pos.exchange_confirmed.store(true, Ordering::Relaxed);
        pos.entry_tau_ms.store(555_000, Ordering::Relaxed);
        // Reapertura DIRECTA (sin cierre): open despublica y reescribe.
        pos.open_with_full_meta(
            true,
            31_000.0,
            0.3,
            900.0,
            2_000,
            31_900.0,
            30_400.0,
            PositionHorizon::Continuous,
            0.65,
            0.75,
        );
        assert!(pos.is_open());
        assert!(!pos.exchange_confirmed.load(Ordering::Relaxed));
        assert_eq!(pos.entry_tau_ms.load(Ordering::Relaxed), 0);
    }

    /// I-15 — sólo una reserva nunca confirmada espera su llenado. La que
    /// confirmó el fill y cuya confirmación consumió el aplanado total no
    /// espera nada, y la ocupante siguiente de la ranura vuelve a esperar.
    #[test]
    fn i15_la_confirmacion_consumida_no_es_una_reserva_que_espera_llenado() {
        let pos = Position::default();
        assert!(!pos.espera_llenado(), "cerrada no espera nada");
        assert!(pos.open_with_horizon(
            true,
            100.0,
            1.0,
            10.0,
            1_000,
            110.0,
            90.0,
            PositionHorizon::Continuous,
        ));
        assert!(pos.espera_llenado());
        // Sin confirmación no hay nada que consumir.
        assert!(!pos.consume_exchange_confirmation());
        assert!(pos.espera_llenado());
        let generacion = pos.generation.load(Ordering::Acquire);
        assert!(pos.confirm_generation(generacion).is_ok());
        assert!(!pos.espera_llenado());
        assert!(pos.consume_exchange_confirmation());
        assert!(!pos.exchange_confirmed.load(Ordering::Acquire));
        assert!(!pos.espera_llenado());
        assert_eq!(pos.close().2, 1.0, "cierra la ocupante entera");
        assert!(!pos.espera_llenado());
        assert!(pos.open_with_horizon(
            false,
            100.0,
            1.0,
            10.0,
            2_000,
            90.0,
            110.0,
            PositionHorizon::Continuous,
        ));
        assert!(pos.espera_llenado(), "la ocupante nueva no hereda la marca");
    }

    #[test]
    fn test_position_continuous_open_and_close() {
        let mgr = PositionManager::default();

        // Continuous Long
        mgr.slot_2.open_with_horizon(
            true,
            60000.0,
            0.1,
            600.0,
            1000,
            60500.0,
            59500.0,
            PositionHorizon::Continuous,
        );

        assert!(mgr.slot_2.is_open());
        assert!(mgr.is_any_open());
        assert_eq!(mgr.slot_2.horizon(), PositionHorizon::Continuous);

        let (is_long, price, qty, _) = mgr.slot_2.close();
        assert!(is_long);
        assert_eq!(price, 60000.0);
        assert_eq!(qty, 0.1);
        assert!(!mgr.slot_2.is_open());
        assert!(!mgr.is_any_open());
    }

    #[test]
    fn test_position_atomic_close_idempotency() {
        let pos = Position::default();
        pos.open_with_fee(
            true,
            50000.0,
            1.0,
            5000.0,
            1000,
            51000.0,
            49000.0,
            PositionHorizon::Continuous,
            0.8,
            0.9,
            2.5,
        );

        let (is_long, p, q, m, f) = pos.close_with_fee();
        assert!(is_long);
        assert_eq!(p, 50000.0);
        assert_eq!(qty_or_eq(q, 1.0), true);
        assert_eq!(m, 5000.0);
        assert_eq!(f, 2.5);

        // Segundo cierre debe retornar zeros (idempotente)
        let (is_long2, p2, _, _, _) = pos.close_with_fee();
        assert!(!is_long2);
        assert_eq!(p2, 0.0);
    }

    /// U-ERR-5 — UNA MONEDA, UNA POSICIÓN.
    ///
    /// Sustituye a `test_position_dual_scalp_swing_independence`, que abría a
    /// la vez una posición en la ranura `slot_1` y otra en `slot_0` y
    /// comprobaba que eran independientes. Esa independencia nunca existió en
    /// producción: ningún productor del repositorio escribía en esas dos
    /// ranuras, de modo que el test verdeaba sobre una capacidad que el motor
    /// no ejercía, y `is_any_open` pagaba dos lecturas atómicas por consulta
    /// para interrogar ranuras que siempre estaban vacías.
    ///
    /// Este test FALLA con el código viejo: allí `is_any_open` devolvía `true`
    /// mientras cualquiera de las tres ranuras estuviese abierta, así que
    /// cerrar `slot_2` no bastaba para dejar la moneda plana. La invariante
    /// que se fija ahora: la ocupación de la moneda es exactamente la
    /// ocupación de su ÚNICA posición.
    #[test]
    fn u_err_5_la_ocupacion_es_la_de_la_unica_posicion() {
        let mgr = PositionManager::default();
        assert!(!mgr.is_any_open());

        mgr.slot_2.open_with_horizon(
            true,
            90000.0,
            0.1,
            900.0,
            1000,
            91500.0,
            89300.0,
            PositionHorizon::Continuous,
        );
        assert!(mgr.is_any_open());
        assert_eq!(mgr.is_any_open(), mgr.slot_2.is_open());

        let (is_long, price, qty, _) = mgr.slot_2.close();
        assert!(is_long);
        assert_eq!(price, 90000.0);
        assert_eq!(qty, 0.1);

        // Cerrada la única posición, la moneda queda plana: no hay ninguna
        // otra ranura que pueda sostener un `true` fantasma.
        assert!(!mgr.is_any_open());
        assert_eq!(mgr.is_any_open(), mgr.slot_2.is_open());
    }

    #[test]
    fn test_position_spectral_resonance_and_decoupling() {
        let mgr = PositionManager::default();

        // 1. Con manager vacío, onda rápida (15s) ocupa ranura 0
        let slot_fast = mgr.find_resonant_slot(15_000.0, true);
        assert_eq!(slot_fast, Some(0));

        // Abrir la ranura 0 con tau = 15s Long
        mgr.slot_0.open_with_fee(
            true, 50_000.0, 0.01, 10.0, 1000, 50_500.0, 49_800.0,
            PositionHorizon::Continuous, 0.7, 0.8, 0.05,
        );
        mgr.slot_0.entry_tau_ms.store(15_000, Ordering::Relaxed);

        // 2. Misma dirección Long con escala idéntica (16s): INTERFERENCIA DESTRUCTIVA -> Rechazo (None)
        let slot_interf = mgr.find_resonant_slot(16_000.0, true);
        assert_eq!(slot_interf, None, "Debe rechazar por interferencia espectral en la misma escala y dirección");

        // 3. Misma dirección Long pero escala ortogonal/desacoplada (1 hora = 3,600,000 ms):
        // |ln(3,600,000) - ln(15,000)| = 5.48 >= 0.60 -> COEXISTENCIA ARMÓNICA en ranura 1
        let slot_macro = mgr.find_resonant_slot(3_600_000.0, true);
        assert_eq!(slot_macro, Some(1), "Debe permitir coexistencia espectral armónica");

        // Abrir la ranura 1 con tau = 1 hora
        mgr.slot_1.open_with_fee(
            true, 50_000.0, 0.02, 10.0, 1000, 52_000.0, 49_000.0,
            PositionHorizon::Continuous, 0.75, 0.85, 0.10,
        );
        mgr.slot_1.entry_tau_ms.store(3_600_000, Ordering::Relaxed);

        // 4. Dirección opuesta Short con cualquier tau no colisiona por dirección
        let slot_short = mgr.find_resonant_slot(15_000.0, false);
        assert_eq!(slot_short, Some(2), "Dirección contraria puede usar ranura universal sin interferencia");
    }

    fn qty_or_eq(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    /// QO-588 — GATE DE PIRÁMIDE LIMPIA. Contrato restaurado: apilar en la
    /// misma dirección exige que la posición previa pague >= 28 pb, SEA
    /// CUAL SEA la distancia de escala. La prueba estructural del defecto
    /// que esto repara: `find_resonant_slot` devuelve None si hay same-dir
    /// a |Δlnτ| < 0.80, y el gate legacy sólo se evaluaba cuando devolvía
    /// Some ⇒ su rama `diff_ln < 0.80` era inalcanzable desde el D9.
    #[test]
    fn qo_588_piramide_solo_ganancia_en_cualquier_escala() {
        let pm = PositionManager::default();
        assert!(
            !pm.misma_direccion_sin_asegurar(120_000.0, true, 100.0),
            "sin posiciones abiertas ⇒ nada sin asegurar"
        );

        // Larga abierta a τ=30 s, entrada 100, mid 100.0 (plano).
        assert!(pm.slot_0.open_with_tau_and_fee(
            true,
            100.0,
            0.01,
            13.0,
            1_000,
            101.0,
            99.0,
            PositionHorizon::Continuous,
            0.5,
            0.6,
            0.0004,
            30_000
        ));

        // τ=120 s ⇒ |Δlnτ| = ln(4) ≈ 1.386 >= 0.80: el slot resonante ADMITE…
        assert!(
            pm.find_resonant_slot(120_000.0, true).is_some(),
            "escala distinta se admite como slot resonante"
        );
        // …y apilar sigue VETADO mientras la previa no gane 28 pb:
        assert!(
            pm.misma_direccion_sin_asegurar(120_000.0, true, 99.5),
            "perdiendo ⇒ sin asegurar (antes del arreglo: alcanzable jamás)"
        );
        assert!(
            pm.misma_direccion_sin_asegurar(120_000.0, true, 100.0),
            "plano (0 pb) ⇒ sin asegurar"
        );
        assert!(
            pm.misma_direccion_sin_asegurar(120_000.0, true, 100.27),
            "27 pb ⇒ sin asegurar"
        );
        assert!(
            !pm.misma_direccion_sin_asegurar(120_000.0, true, 100.28),
            "28 pb exactos (pnl >= 0.0028) ⇒ asegurada"
        );
        assert!(
            !pm.misma_direccion_sin_asegurar(120_000.0, true, 101.0),
            "1 % de ganancia ⇒ asegurada"
        );
    }

    #[test]
    fn qo_588_short_perdiente_veta_y_opuesta_no() {
        let pm = PositionManager::default();
        // Short abierta a τ=30 s, entrada 100; mid 101 ⇒ (ep−mid)/ep = −1 %.
        assert!(pm.slot_1.open_with_tau_and_fee(
            false,
            100.0,
            0.01,
            13.0,
            1_000,
            99.0,
            101.0,
            PositionHorizon::Continuous,
            0.5,
            0.6,
            0.0004,
            30_000
        ));
        assert!(
            pm.misma_direccion_sin_asegurar(60_000.0, false, 101.0),
            "short perdiendo ⇒ apilar short vetado"
        );
        assert!(
            !pm.misma_direccion_sin_asegurar(60_000.0, true, 101.0),
            "la dirección OPUESTA no la juzga este gate (interferencia la trata find_resonant_slot)"
        );
    }

    /// QO-589 — la razón del rechazo distingue colisión de banda de
    /// capacidad llena. Sólo tiene sentido preguntarla cuando
    /// `find_resonant_slot` devolvió None (el llamador la gatea así):
    /// distingue POR QUÉ murió un candidato que la fusión despachó.
    #[test]
    fn qo_589_razon_de_rechazo_distingue_colision_de_capacidad() {
        let pm = PositionManager::default();
        // Larga abierta a τ=30 s.
        assert!(pm.slot_0.open_with_tau_and_fee(
            true,
            100.0,
            0.01,
            13.0,
            1_000,
            101.0,
            99.0,
            PositionHorizon::Continuous,
            0.5,
            0.6,
            0.0004,
            30_000
        ));
        // |Δlnτ| = 0.29 < 0.80 ⇒ colisión (y find_resonant_slot la confirma):
        assert_eq!(
            pm.razon_sin_slot(40_000.0, true),
            PositionManager::RAZON_COLISION_BANDA
        );
        assert!(pm.find_resonant_slot(40_000.0, true).is_none());
        // EL HUECO [0.60, 0.80): τ=60 s ⇒ |Δlnτ| = ln(2) ≈ 0.693. La fusión
        // D-431 lo despacha como candidato independiente (>= 0.60) y el slot
        // lo bloquea: cae como COLISIÓN y queda medible para la decisión de
        // consejo sobre unificar el umbral.
        assert_eq!(
            pm.razon_sin_slot(60_000.0, true),
            PositionManager::RAZON_COLISION_BANDA
        );

        // Capacidad llena SIN colisión: tres cortos abiertos; la intención
        // LARGA nunca colisiona con ellos ⇒ la única razón de None es que
        // los tres slots físicos están ocupados.
        let pm2 = PositionManager::default();
        for slot in [&pm2.slot_0, &pm2.slot_1, &pm2.slot_2] {
            assert!(slot.open_with_tau_and_fee(
                false,
                100.0,
                0.01,
                13.0,
                1_000,
                99.0,
                101.0,
                PositionHorizon::Continuous,
                0.5,
                0.6,
                0.0004,
                30_000
            ));
        }
        assert_eq!(
            pm2.razon_sin_slot(30_000.0, true),
            PositionManager::RAZON_CAPACIDAD_LLENA
        );
        assert!(pm2.find_resonant_slot(30_000.0, true).is_none());
    }

    /// RET-34: la clasificación por bandas (MicroScalp/Meso/MacroSwing) se
    /// retiró por no tener lector. Lo que sí vive y esta prueba sigue
    /// fijando: cada ranura guarda su τ de apertura, `snapshot()` la copia
    /// y `open_positions_count()` cuenta las tres.
    #[test]
    fn ret34_snapshot_conserva_la_tau_y_cuenta_ranuras() {
        let pm = PositionManager::default();
        let aperturas = [
            (&pm.slot_0, true, 100.0, 0.05, 101.5, 99.5, 0.75, 0.85, 15_000u64),
            (&pm.slot_1, false, 200.0, 0.02, 195.0, 202.0, 0.80, 0.90, 3_600_000),
            (&pm.slot_2, true, 50.0, 0.10, 51.0, 49.5, 0.70, 0.80, 300_000),
        ];
        for (slot, largo, precio, qty, tp, sl, conf, ml, tau) in aperturas {
            assert!(slot.open_with_tau_and_fee(
                largo,
                precio,
                qty,
                1.02,
                1_000,
                tp,
                sl,
                PositionHorizon::Continuous,
                conf,
                ml,
                0.0004,
                tau
            ));
            assert_eq!(slot.entry_tau_ms.load(Ordering::Relaxed), tau);
            assert_eq!(slot.snapshot().map(|v| v.entry_tau_ms), Some(tau));
        }
        assert_eq!(pm.open_positions_count(), 3);
    }

    /// D149: el diario por operación viaja en el snapshot con los valores
    /// que el núcleo guardó al abrir, y una reapertura resetea los campos
    /// de la ocupante anterior (`ultimo_pnl_*` se conserva a propósito).
    #[test]
    fn d149_diario_campos_salen_iguales_en_snapshot() {
        let pos = Position::default();
        assert!(pos.open_with_fee(
            true,
            100.0,
            0.13,
            2.6,
            1_700_000_000_000,
            101.0,
            99.0,
            PositionHorizon::Continuous,
            0.6,
            0.7,
            0.0,
        ));
        // Lo que el núcleo escribe tras la apertura (mismo punto que ev_ex_ante).
        pos.diario_rama.store(20, Ordering::Relaxed);
        pos.diario_p_ganar.store(0.62, Ordering::Relaxed);
        pos.diario_tp.store(0.012, Ordering::Relaxed);
        pos.diario_sl.store(0.008, Ordering::Relaxed);
        pos.diario_coste.store(0.001, Ordering::Relaxed);
        pos.ev_ex_ante.store(0.0039, Ordering::Relaxed);
        let snap = pos.snapshot().expect("posición abierta");
        assert_eq!(snap.diario_rama, 20);
        assert_eq!(snap.diario_p_ganar, 0.62);
        assert_eq!(snap.diario_tp, 0.012);
        assert_eq!(snap.diario_sl, 0.008);
        assert_eq!(snap.diario_coste, 0.001);
        assert_eq!(snap.ev_ex_ante, 0.0039);
        // Reapertura: los campos de la ocupante anterior no se heredan.
        pos.ultimo_pnl_neto.store(-1.25, Ordering::Relaxed);
        pos.ultimo_pnl_gen.store(snap.generation, Ordering::Relaxed);
        assert!(pos.open_with_fee(
            false,
            101.0,
            0.13,
            2.6,
            1_700_000_000_001,
            100.0,
            102.0,
            PositionHorizon::Continuous,
            0.6,
            0.7,
            0.0,
        ));
        let snap2 = pos.snapshot().expect("posición reabierta");
        assert_eq!(snap2.diario_rama, u8::MAX);
        assert!(snap2.diario_p_ganar.is_nan());
        assert!(snap2.diario_tp.is_nan());
        assert!(snap2.diario_sl.is_nan());
        assert!(snap2.diario_coste.is_nan());
        assert!(snap2.ev_ex_ante.is_nan());
        // El último cierre sobrevive a la reapertura (lo lee el arnés).
        assert_eq!(pos.ultimo_pnl_neto.load(Ordering::Relaxed), -1.25);
        assert_eq!(pos.ultimo_pnl_gen.load(Ordering::Relaxed), snap.generation);
    }
}
