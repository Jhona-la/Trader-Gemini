//! I-10 (Línea I, fila N19 del censo C-F7b): el aplanado del sistema inmune
//! que no se completó.
//!
//! Cuando el sistema inmune del host se dispara (cerrojo del operador, cuenta
//! insolvente, freno duro por drawdown o tres strikes de latencia) arma el
//! kill-switch y aplana todo con `OrderExecutor::flatten_all_positions`. Antes
//! se marcaba hecho (`latched`) también si el aplanado devolvía Err, y no lo
//! volvía a intentar: las posiciones que no cerró quedaban abiertas, con sus
//! brackets (el vigilante, CL-44, las re-protege pero no las cierra), hasta
//! que tocaran TP o SL o alguien interviniera. Dos casos:
//!
//! - Con un 429/418 activo el aplanado no envía nada: devuelve el freno antes
//!   de firmar (N5/RV14). Ese freno caduca solo (M4-C02), y nadie reintentaba.
//! - Desde CL-178 un 429 a mitad del aplanado deja sin enviar los cierres
//!   restantes, y un rechazo del exchange deja su posición abierta: devuelve
//!   `FLATTEN_INCOMPLETE`.
//!
//! Aquí queda el aplanado pendiente mientras el inmune siga en su cerrojo, y
//! cuándo se reintenta. Un intento frenado no envía ningún cierre, así que se
//! repite cada ciclo del inmune y sale en cuanto acaba el freno. Tras
//! cualquier otro error (un rechazo del exchange, la lectura de posiciones
//! caída) la espera se dobla desde un ciclo hasta la cadencia nominal del
//! vigilante: cada intento lee el modo y las posiciones y vuelve a enviar los
//! cierres, y un rechazo que se repite no debe comerse la cuota de las
//! salidas. La espera cuenta desde el final del intento. Cada reintento
//! comprueba posiciones y ordenes observadas para resolver cualquier purga pendiente.
//!
//! Un cierre con llenado parcial tampoco cierra la posición: el aplanado lo
//! lleva a X-026 en vez de darlo por cerrado y purgar sus brackets.

use crate::freno_temporal::es_freno_temporal;
use std::collections::VecDeque;

/// Periodo del ciclo del sistema inmune del host: evalúa sus disparadores
/// cada 5 s.
pub const PERIODO_CICLO_INMUNE_MS: u64 = 5_000;

/// Techo de la espera entre reintentos tras un error que no es freno: la
/// cadencia nominal del vigilante de protección (B1.3, 12 ciclos de 5 s), que
/// es la que audita esas mismas posiciones mientras siguen abiertas.
pub const TECHO_ESPERA_MS: u64 = 12 * PERIODO_CICLO_INMUNE_MS;

/// KILL1-b: ciclos sanos seguidos exigidos antes de rearmar un disparo por LATENCIA.
/// Derivado del periodo del sincronizador NTP sobre el periodo inmune (15_000 / 5_000 = 3,
/// igual a los 3 strikes de `lat_breach`).
pub const CICLOS_SANOS_REARME_LATENCIA: u32 = {
    let n = (crate::ntp::PERIODO_SINCRONIZACION.as_millis() as u64) / PERIODO_CICLO_INMUNE_MS;
    if n == 0 {
        1
    } else {
        n as u32
    }
};

/// KILL1-b: frescura maxima aceptable de la correccion NTP durante la recuperacion
/// (`PERIODO_SINCRONIZACION + PERIODO_CICLO_INMUNE_MS`).
pub const VENTANA_FRESCURA_NTP_MS: u64 =
    (crate::ntp::PERIODO_SINCRONIZACION.as_millis() as u64) + PERIODO_CICLO_INMUNE_MS;

/// KILL1-b: maximo de disparos por latencia permitidos en [`VENTANA_LIMITE_LATENCIA_MS`]
/// antes de dejar el kill-switch enganchado hasta reiniciar (derivado de [`CICLOS_SANOS_REARME_LATENCIA`]).
pub const MAX_DISPAROS_LATENCIA_VENTANA: usize = CICLOS_SANOS_REARME_LATENCIA as usize;

/// KILL1-b: ventana movil del limite de rearmes (`MAX_DISPAROS_LATENCIA_VENTANA * VENTANA_CONEXIONES_BINANCE`).
pub const VENTANA_LIMITE_LATENCIA_MS: u64 = (MAX_DISPAROS_LATENCIA_VENTANA as u64)
    * (quantum_arena::reconexion_ws::VENTANA_CONEXIONES_BINANCE.as_millis() as u64);

/// Qué se sabe del aplanado del inmune tras su último intento.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrasAplanado {
    /// Devolvió Ok: el aplanado cerró entera cada posición que vio.
    Cumplido,
    /// Lo rechazó el freno temporal: no salió ningún cierre. Se reintenta en
    /// el siguiente ciclo del inmune.
    Frenado,
    /// Otro error: algún cierre no aterrizó o no se pudieron leer las
    /// posiciones. Se reintenta tras la espera, que se dobla.
    Fallido,
}

/// Clasifica el resultado de `flatten_all_positions` o
/// `flatten_open_positions`.
pub fn tras_aplanado<T>(resultado: &Result<T, String>) -> TrasAplanado {
    match resultado {
        Ok(_) => TrasAplanado::Cumplido,
        Err(e) if es_freno_temporal(e) => TrasAplanado::Frenado,
        Err(_) => TrasAplanado::Fallido,
    }
}

/// El aplanado pendiente del sistema inmune y su calendario de reintentos.
///
/// Los instantes son milisegundos de un reloj monótono del host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReintentoAplanado {
    pendiente: bool,
    /// No se reintenta antes de este instante.
    proximo_ms: u64,
    /// La espera tras el siguiente error que no sea freno.
    espera_ms: u64,
    /// Intentos desde que el inmune se disparó.
    intentos: u32,
}

impl Default for ReintentoAplanado {
    fn default() -> Self {
        Self::nuevo()
    }
}

impl ReintentoAplanado {
    /// Sin aplanado pendiente.
    pub const fn nuevo() -> Self {
        Self {
            pendiente: false,
            proximo_ms: 0,
            espera_ms: PERIODO_CICLO_INMUNE_MS,
            intentos: 0,
        }
    }

    /// Anota el resultado de un intento del aplanado (el del disparo o un
    /// reintento) que terminó en `ahora_ms`, y devuelve su clasificación. La
    /// espera hasta el siguiente cuenta desde ese final.
    pub fn registrar<T>(&mut self, resultado: &Result<T, String>, ahora_ms: u64) -> TrasAplanado {
        self.intentos = self.intentos.saturating_add(1);
        let tras = tras_aplanado(resultado);
        match tras {
            TrasAplanado::Cumplido => {
                self.pendiente = false;
                self.espera_ms = PERIODO_CICLO_INMUNE_MS;
            }
            TrasAplanado::Frenado => {
                self.pendiente = true;
                self.proximo_ms = ahora_ms.saturating_add(PERIODO_CICLO_INMUNE_MS);
            }
            TrasAplanado::Fallido => {
                self.pendiente = true;
                self.proximo_ms = ahora_ms.saturating_add(self.espera_ms);
                self.espera_ms = self.espera_ms.saturating_mul(2).min(TECHO_ESPERA_MS);
            }
        }
        tras
    }

    /// Si toca reintentar el aplanado en `ahora_ms`.
    pub fn toca(&self, ahora_ms: u64) -> bool {
        self.pendiente && ahora_ms >= self.proximo_ms
    }

    /// Si el último intento no se completó.
    pub fn pendiente(&self) -> bool {
        self.pendiente
    }

    /// Cuándo es el próximo reintento, si hay aplanado pendiente.
    pub fn proximo_ms(&self) -> Option<u64> {
        self.pendiente.then_some(self.proximo_ms)
    }

    /// Intentos desde que el inmune se disparó.
    pub fn intentos(&self) -> u32 {
        self.intentos
    }

    /// El operador rearma el inmune (`rearme_frenos.txt`): deja de haber
    /// aplanado pendiente. Si el disparador sigue, el inmune vuelve a
    /// dispararse y a aplanar en ese mismo ciclo.
    pub fn olvidar(&mut self) {
        *self = Self::nuevo();
    }
}

// ------------------------------------------------------------------------------------------
// CAPITAL-UNICO V4L (L-F6): autoria, latch, consumo, efecto y reintento con el ambito vigente.
// ------------------------------------------------------------------------------------------

/// La autoria de un disparo del inmune ya comprometido: su causa y, si es patrimonial
/// (insolvencia o drawdown), el ambito del plano del freno con cuya evidencia se formo. Una causa
/// global (operador, latencia) no tiene ambito: cruza relevos (N58).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoriaDelDisparo {
    /// `Some(ambito)`: causa patrimonial de ese ambito. `None`: causa global.
    pub ambito_patrimonial: Option<u64>,
}

impl AutoriaDelDisparo {
    /// El latch y el reintento de esta autoria siguen vigentes en el ambito actual del plano: una
    /// causa global siempre; una patrimonial, solo en su propio ambito. Un reintento fuera de su
    /// ambito no se ejecuta (no recarga al sucesor).
    pub fn vigente(&self, arena: &quantum_arena::GlobalArena) -> bool {
        match self.ambito_patrimonial {
            None => true,
            Some(a) => arena.ambito_del_plano.load(std::sync::atomic::Ordering::Acquire) == a,
        }
    }
}

/// KILL1-b: registra bajo el mutex del puente si el disparo actual del inmune
/// obedece exclusivamente a LATENCIA (antes de llamar a [`comprometer_disparo`]).
pub fn marcar_causa_del_disparo(
    arena: &quantum_arena::GlobalArena,
    operator_lock: bool,
    insolvent: bool,
    dd_breach: bool,
    lat_breach: bool,
) {
    let solo_latencia = lat_breach && !operator_lock && !insolvent && !dd_breach;
    arena
        .disparo_pendiente_solo_latencia
        .store(solo_latencia, std::sync::atomic::Ordering::Release);
}

/// Compromete los efectos LOCALES de un disparo del inmune en un solo paso. El host la llama bajo
/// el mutex del puente (el mismo del relevo, `PuenteCuenta::relevar_sesion`), asi que un relevo
/// queda antes (el disparo patrimonial del ambito anterior se descarta: `None`) o despues (el
/// relevo ve la autoria y no la exporta al sucesor). Arma el kill-switch de la arena y del
/// ejecutor vigente y registra su causa. No hace E/S. El aplanado (y su consumo de
/// confirmaciones) corre despues, sobre el ejecutor devuelto.
pub fn comprometer_disparo<E: std::ops::Deref<Target = crate::executor::OrderExecutor>>(
    arena: &quantum_arena::GlobalArena,
    ejecutor: impl FnOnce() -> E,
    ambito_patrimonial: Option<u64>,
) -> Option<(E, AutoriaDelDisparo)> {
    use crate::executor::ExecutionProvider;
    use std::sync::atomic::Ordering;
    let solo_latencia = arena
        .disparo_pendiente_solo_latencia
        .swap(false, Ordering::AcqRel);
    let autoria = AutoriaDelDisparo { ambito_patrimonial };
    if !autoria.vigente(arena) {
        return None;
    }
    let ejecutor = ejecutor();
    let usar_canal_latencia = ambito_patrimonial.is_none() && solo_latencia;
    match ambito_patrimonial {
        Some(a) => arena
            .latch_patrimonial
            .store(a.saturating_add(1), Ordering::Release),
        None => {
            if usar_canal_latencia {
                arena.latch_latencia.store(true, Ordering::Release);
            } else {
                arena.latch_global_fijo.store(true, Ordering::Release);
            }
            arena.latch_global.store(true, Ordering::Release);
            arena.latch_patrimonial.store(0, Ordering::Release);
        }
    }
    arena.kill_switch_active.store(true, Ordering::SeqCst);
    if usar_canal_latencia {
        ejecutor.trigger_kill_switch_por_latencia();
    } else {
        ejecutor.trigger_kill_switch();
    }
    Some((ejecutor, autoria))
}

/// CAPITAL-UNICO V4M (F6, dictamen V4L :48-63): el SUJETO de un reintento del aplanado. La
/// vigencia de la autoria y la toma del ejecutor se hacen en UN paso bajo el mutex del puente (el
/// del relevo, `PuenteCuenta::relevar_sesion`): o el relevo ya ocurrio (autoria patrimonial no
/// vigente: `None`, ningun efecto sobre el sucesor) o el ejecutor tomado es el del ambito de la
/// autoria; un relevo posterior ya no cambia el sujeto (el aplanado opera sobre ese ejecutor).
/// Sin autoria (causa global), el ejecutor vigente, como antes.
pub fn sujeto_del_reintento(
    puente: &crate::puente_cuenta::PuenteCuenta,
    arena: &quantum_arena::GlobalArena,
    vigente: &arc_swap::ArcSwap<crate::executor::OrderExecutor>,
    autoria: Option<AutoriaDelDisparo>,
) -> Option<std::sync::Arc<crate::executor::OrderExecutor>> {
    puente.con_equity_del_freno(|_| autoria.is_none_or(|a| a.vigente(arena)).then(|| vigente.load_full()))
}

/// El consumo de confirmaciones del aplanado inmune (CL-44b), ordenado con el relevo: bajo el
/// candado de escritor del plano (el que toma la preparacion del ambito de un relevo). Si el latch
/// es patrimonial de un ambito que ya no es el vigente, las ranuras son del sucesor: no consume
/// ninguna (el aplanado de la cuenta anterior opera solo sobre su sujeto).
///
/// Devuelve el permiso (el candado tomado) si las confirmaciones son del sujeto; el llamador
/// consume con el permiso vivo. `None`: no consume ninguna.
pub fn permiso_de_consumo(arena: &quantum_arena::GlobalArena) -> Option<std::sync::MutexGuard<'_, ()>> {
    use std::sync::atomic::Ordering;
    let escritor = arena.plano_freno_escritor.lock().unwrap_or_else(|e| e.into_inner());
    let p = arena.latch_patrimonial.load(Ordering::Acquire);
    if p != 0
        && !arena.latch_global.load(Ordering::Acquire)
        && p - 1 != arena.ambito_del_plano.load(Ordering::Acquire)
    {
        return None;
    }
    Some(escritor)
}

/// El relevo cambio de ambito (otra cuenta o venue). Si el kill-switch lo armo SOLO una causa
/// patrimonial de un ambito anterior, no se exporta al sucesor: se sueltan el latch de la arena y el
/// que el ejecutor sucesor heredo (N58). Una causa global, o una patrimonial del ambito vigente,
/// se conservan. Devuelve si solto algo. El host la llama dentro del relevo (mutex del puente).
pub fn relevar_causa_patrimonial(
    arena: &quantum_arena::GlobalArena,
    sucesor: &crate::executor::OrderExecutor,
    ambito_vigente: u64,
) -> bool {
    use std::sync::atomic::Ordering;
    let p = arena.latch_patrimonial.load(Ordering::Acquire);
    if p == 0 || arena.latch_global.load(Ordering::Acquire) || p - 1 == ambito_vigente {
        return false;
    }
    arena.kill_switch_active.store(false, Ordering::SeqCst);
    sucesor.soltar_latch_patrimonial_heredado();
    true
}

/// KILL1-b: el rearme automatico tras LATENCIA solo existe en entorno demo/testnet
/// y puede apagarse explicitamente con `TG_REARME_LATENCIA=0`. En produccion (`!is_demo_mode`)
/// devuelve `false` siempre.
pub fn rearme_latencia_habilitado(is_demo_mode: bool, env_val: Option<&str>) -> bool {
    if !is_demo_mode {
        return false;
    }
    !env_val.is_some_and(|v| {
        matches!(
            v.trim(),
            "0" | "false" | "FALSE" | "False" | "no" | "NO" | "No"
        )
    })
}

/// KILL1-b: `true` si la correccion NTP se actualizo despues del disparo y dentro
/// de [`VENTANA_FRESCURA_NTP_MS`].
pub fn es_ntp_actualizado_en_periodo(
    ahora_ms: u64,
    disparo_ms: u64,
    ultimo_ntp_ok_ms: Option<u64>,
) -> bool {
    ultimo_ntp_ok_ms
        .is_some_and(|t| t >= disparo_ms && ahora_ms.saturating_sub(t) <= VENTANA_FRESCURA_NTP_MS)
}

/// KILL1-b: `true` si existe cualquier causa distinta de latencia impidiendo el rearme.
pub fn hay_otra_causa_activa(
    arena: &quantum_arena::GlobalArena,
    ejecutor: &crate::executor::OrderExecutor,
) -> bool {
    use std::sync::atomic::Ordering;
    arena.latch_global_fijo.load(Ordering::Acquire)
        || arena.latch_degradacion.load(Ordering::Acquire)
        || arena.latch_patrimonial.load(Ordering::Acquire) != 0
        || arena.latch_capital_cero.load(Ordering::Acquire)
        || arena.pico_ilegible.load(Ordering::Acquire)
        || ejecutor.tiene_latch_fijo_propio()
}

/// LOCK1 / KILL1-b: escala un latch existente a causa fija de `STOP_TRADING.LOCK`.
pub fn marcar_lock_fijo(
    arena: &quantum_arena::GlobalArena,
    ejecutor: &crate::executor::OrderExecutor,
) {
    use crate::executor::ExecutionProvider;
    use std::sync::atomic::Ordering;
    let _escritor = arena
        .plano_freno_escritor
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    arena.latch_global_fijo.store(true, Ordering::SeqCst);
    arena.latch_global.store(true, Ordering::SeqCst);
    arena.kill_switch_active.store(true, Ordering::SeqCst);
    ejecutor.trigger_kill_switch();
}

/// KILL1-b: suelta el kill-switch de arena y ejecutor SOLO cuando fue armado
/// exclusivamente por LATENCIA y no existe ninguna otra causa activa.
pub fn rearmar_solo_latencia(
    arena: &quantum_arena::GlobalArena,
    ejecutor: &crate::executor::OrderExecutor,
) -> bool {
    use std::sync::atomic::Ordering;
    let _escritor = arena
        .plano_freno_escritor
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !arena.latch_latencia.load(Ordering::Acquire) || hay_otra_causa_activa(arena, ejecutor) {
        return false;
    }
    ejecutor.soltar_latch_latencia();
    arena.latch_latencia.store(false, Ordering::SeqCst);
    arena.latch_global.store(false, Ordering::SeqCst);
    arena.kill_switch_active.store(false, Ordering::SeqCst);
    if hay_otra_causa_activa(arena, ejecutor) {
        arena.kill_switch_active.store(true, Ordering::SeqCst);
        if arena.latch_global_fijo.load(Ordering::Acquire) || ejecutor.tiene_latch_fijo_propio() {
            arena.latch_global.store(true, Ordering::SeqCst);
        }
        return false;
    }
    true
}

/// Causa registrada en el lazo del inmune para el latch vigente.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CausaLatchInmune {
    Ninguna,
    SoloLatencia,
    Fija,
}

/// Maquina de estados pura del rearme verificado tras LATENCIA (KILL1-b).
#[derive(Debug, Clone)]
pub struct GestorRearmeLatencia {
    causa: CausaLatchInmune,
    disparos_latencia_ms: VecDeque<u64>,
    limite_alcanzado: bool,
    ciclos_sanos_seguidos: u32,
    ultimo_disparo_ms: u64,
}

impl Default for GestorRearmeLatencia {
    fn default() -> Self {
        Self::nuevo()
    }
}

impl GestorRearmeLatencia {
    pub fn nuevo() -> Self {
        Self {
            causa: CausaLatchInmune::Ninguna,
            disparos_latencia_ms: VecDeque::new(),
            limite_alcanzado: false,
            ciclos_sanos_seguidos: 0,
            ultimo_disparo_ms: 0,
        }
    }

    /// Registra un disparo del inmune en `ahora_ms`. Si fue exclusivamente por
    /// latencia y alcanza `MAX_DISPAROS_LATENCIA_VENTANA` dentro de
    /// `VENTANA_LIMITE_LATENCIA_MS`, bloquea el rearme hasta reiniciar y devuelve
    /// `Some((conteo_en_ventana, max_permitido))`.
    pub fn registrar_disparo(
        &mut self,
        solo_latencia: bool,
        ahora_ms: u64,
    ) -> Option<(usize, usize)> {
        self.ciclos_sanos_seguidos = 0;
        self.ultimo_disparo_ms = ahora_ms;
        if !solo_latencia {
            self.causa = CausaLatchInmune::Fija;
            return None;
        }
        let limite_inferior = ahora_ms.saturating_sub(VENTANA_LIMITE_LATENCIA_MS);
        while self
            .disparos_latencia_ms
            .front()
            .is_some_and(|&ts| ts < limite_inferior)
        {
            self.disparos_latencia_ms.pop_front();
        }
        self.disparos_latencia_ms.push_back(ahora_ms);
        if self.disparos_latencia_ms.len() >= MAX_DISPAROS_LATENCIA_VENTANA {
            self.limite_alcanzado = true;
            self.causa = CausaLatchInmune::Fija;
            return Some((
                self.disparos_latencia_ms.len(),
                MAX_DISPAROS_LATENCIA_VENTANA,
            ));
        }
        if !self.limite_alcanzado {
            self.causa = CausaLatchInmune::SoloLatencia;
        }
        None
    }

    /// Escala el estado actual a causa fija (no rearmable).
    pub fn escalar_a_causa_fija(&mut self) {
        self.causa = CausaLatchInmune::Fija;
        self.ciclos_sanos_seguidos = 0;
    }

    /// Reinicio manual (`rearme_frenos.txt`).
    pub fn reiniciar_manual(&mut self) {
        self.causa = CausaLatchInmune::Ninguna;
        self.ciclos_sanos_seguidos = 0;
    }

    pub fn activo_por_latencia(&self) -> bool {
        self.causa == CausaLatchInmune::SoloLatencia && !self.limite_alcanzado
    }

    pub fn bloqueado_por_limite(&self) -> bool {
        self.limite_alcanzado
    }

    pub fn ciclos_sanos_seguidos(&self) -> u32 {
        self.ciclos_sanos_seguidos
    }

    pub fn ultimo_disparo_ms(&self) -> u64 {
        self.ultimo_disparo_ms
    }

    /// Evalua un ciclo inmune mientras esta latched. Devuelve `Some(n_ciclos)`
    /// cuando todas las condiciones se cumplen de manera continuada por
    /// [`CICLOS_SANOS_REARME_LATENCIA`] ciclos.
    pub fn evaluar_ciclo(
        &mut self,
        habilitado: bool,
        ciclo_sano: bool,
        reconciliacion_lista: bool,
        ntp_actualizado: bool,
        sin_otra_causa: bool,
    ) -> Option<u32> {
        if !habilitado
            || self.limite_alcanzado
            || self.causa != CausaLatchInmune::SoloLatencia
            || !sin_otra_causa
        {
            self.ciclos_sanos_seguidos = 0;
            return None;
        }
        if ciclo_sano && reconciliacion_lista && ntp_actualizado {
            self.ciclos_sanos_seguidos = self.ciclos_sanos_seguidos.saturating_add(1);
            if self.ciclos_sanos_seguidos >= CICLOS_SANOS_REARME_LATENCIA {
                return Some(self.ciclos_sanos_seguidos);
            }
        } else {
            self.ciclos_sanos_seguidos = 0;
        }
        None
    }

    pub fn confirmar_rearme(&mut self) {
        self.causa = CausaLatchInmune::Ninguna;
        self.ciclos_sanos_seguidos = 0;
    }
}

/// El candado del operador solo tiene un flanco de alta por proceso.
/// Aunque desaparezca el archivo, el aplanado pendiente sigue a cargo del inmune.
#[derive(Default)]
pub struct CandadoOperador {
    enclavado: bool,
}

impl CandadoOperador {
    pub fn observar(&mut self, presente: bool) -> bool {
        let nuevo = presente && !self.enclavado;
        self.enclavado |= presente;
        nuevo
    }

    pub fn enclavado(&self) -> bool {
        self.enclavado
    }
}

#[cfg(test)]
mod pruebas_candado_operador {
    use super::*;

    #[test]
    fn stop_arma_un_disparo_global_y_conserva_el_reintento_si_retiraron_el_archivo() {
        use crate::executor::OrderExecutor;
        use std::sync::atomic::Ordering;

        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let ejecutivo = std::sync::Arc::new(OrderExecutor::new(String::new(), String::new(), true));
        let mut candado = CandadoOperador::default();
        let mut reintento = ReintentoAplanado::nuevo();
        assert!(!candado.observar(false));
        assert!(candado.observar(true));
        let (_, autoria) = comprometer_disparo(&arena, || ejecutivo.clone(), None).unwrap();
        assert!(autoria.vigente(&arena));
        assert!(arena.latch_global.load(Ordering::Acquire));
        assert!(arena.kill_switch_active.load(Ordering::Acquire));
        assert!(ejecutivo.is_kill_switch_active());
        assert!(arena.latch_global_fijo.load(Ordering::Acquire));
        assert!(!rearmar_solo_latencia(&arena, &ejecutivo));
        assert_eq!(
            reintento.registrar(&Err::<(), _>("RATE_BRAKE: freno temporal activo hasta 2 (ahora 1)".into()), 0),
            TrasAplanado::Frenado,
        );
        assert!(!candado.observar(false));
        assert!(candado.enclavado());
        assert!(!candado.observar(true));
        assert!(reintento.toca(PERIODO_CICLO_INMUNE_MS));
    }

    #[test]
    fn lock1_marca_candado_fijo_kill_arena_y_kill_ejecutor() {
        use crate::executor::OrderExecutor;
        use std::sync::atomic::Ordering;

        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let ejecutivo = std::sync::Arc::new(OrderExecutor::new(String::new(), String::new(), true));
        assert!(!arena.latch_global_fijo.load(Ordering::Acquire));
        assert!(!arena.latch_global.load(Ordering::Acquire));
        assert!(!arena.kill_switch_active.load(Ordering::Acquire));
        assert!(!ejecutivo.is_kill_switch_active());

        marcar_lock_fijo(&arena, &ejecutivo);

        assert!(arena.latch_global_fijo.load(Ordering::Acquire));
        assert!(arena.latch_global.load(Ordering::Acquire));
        assert!(arena.kill_switch_active.load(Ordering::Acquire));
        assert!(ejecutivo.is_kill_switch_active());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::OrderExecutor;

    const FRENO: &str = "RATE_LIMIT_COOLDOWN: activo hasta 2 (ahora 1)";
    const INCOMPLETO: &str = "FLATTEN_INCOMPLETE: 1 posiciones no pudieron cerrarse: [\"BTCUSDT\"]";

    fn err(e: &str) -> Result<(usize, usize), String> {
        Err(e.to_string())
    }

    #[test]
    fn i10_clasifica_el_resultado_del_aplanado() {
        assert_eq!(
            tras_aplanado::<(usize, usize)>(&Ok((2, 1))),
            TrasAplanado::Cumplido
        );
        assert_eq!(tras_aplanado(&err(FRENO)), TrasAplanado::Frenado);
        assert_eq!(
            tras_aplanado(&err("HTTP_418_IP_BANNED retry_after=300")),
            TrasAplanado::Frenado
        );
        assert_eq!(tras_aplanado(&err(INCOMPLETO)), TrasAplanado::Fallido);
        assert_eq!(
            tras_aplanado(&err("AMBIGUOUS: HTTP 503 unreadable response body")),
            TrasAplanado::Fallido
        );
    }

    #[test]
    fn i10_un_aplanado_cumplido_no_deja_nada_pendiente() {
        let mut r = ReintentoAplanado::nuevo();
        assert!(!r.pendiente() && !r.toca(0));
        assert_eq!(
            r.registrar::<(usize, usize)>(&Ok((0, 0)), 1_000),
            TrasAplanado::Cumplido
        );
        assert!(!r.pendiente());
        assert!(!r.toca(u64::MAX));
        assert_eq!(r.proximo_ms(), None);
        assert_eq!(r.intentos(), 1);
    }

    #[test]
    fn i10_un_aplanado_frenado_se_reintenta_cada_ciclo_sin_crecer_la_espera() {
        let mut r = ReintentoAplanado::nuevo();
        let mut t = 10_000;
        for _ in 0..20 {
            assert_eq!(r.registrar(&err(FRENO), t), TrasAplanado::Frenado);
            assert!(r.pendiente());
            assert!(!r.toca(t + PERIODO_CICLO_INMUNE_MS - 1));
            assert!(r.toca(t + PERIODO_CICLO_INMUNE_MS));
            t += PERIODO_CICLO_INMUNE_MS;
        }
        // Acabado el freno, el primer error real espera un solo ciclo.
        assert_eq!(r.registrar(&err(INCOMPLETO), t), TrasAplanado::Fallido);
        assert_eq!(r.proximo_ms(), Some(t + PERIODO_CICLO_INMUNE_MS));
    }

    #[test]
    fn i10_tras_un_error_real_la_espera_se_dobla_hasta_la_cadencia_del_vigilante() {
        let mut r = ReintentoAplanado::nuevo();
        let mut t = 0_u64;
        let mut esperas = Vec::new();
        for _ in 0..8 {
            r.registrar(&err(INCOMPLETO), t);
            let prox = r.proximo_ms().unwrap_or(0);
            esperas.push(prox - t);
            t = prox;
        }
        assert_eq!(
            esperas,
            [5_000, 10_000, 20_000, 40_000, 60_000, 60_000, 60_000, 60_000]
        );
        assert_eq!(TECHO_ESPERA_MS, 60_000);
        // Un freno entre medias no rebaja la espera acumulada ni la alarga.
        r.registrar(&err(FRENO), t);
        assert_eq!(r.proximo_ms(), Some(t + PERIODO_CICLO_INMUNE_MS));
        r.registrar(&err(INCOMPLETO), t + 5_000);
        assert_eq!(r.proximo_ms(), Some(t + 5_000 + TECHO_ESPERA_MS));
        // Un Ok cierra el pendiente y la espera vuelve a un ciclo.
        r.registrar::<(usize, usize)>(&Ok((1, 1)), t + 70_000);
        assert!(!r.pendiente());
        r.registrar(&err(INCOMPLETO), t + 80_000);
        assert_eq!(r.proximo_ms(), Some(t + 85_000));
    }

    #[test]
    fn i10_el_rearme_del_operador_olvida_el_pendiente() {
        let mut r = ReintentoAplanado::nuevo();
        r.registrar(&err(INCOMPLETO), 0);
        r.registrar(&err(INCOMPLETO), 5_000);
        assert!(r.pendiente());
        r.olvidar();
        assert_eq!(r, ReintentoAplanado::nuevo());
        assert!(!r.toca(u64::MAX));
    }

    #[test]
    fn i10_los_instantes_extremos_no_desbordan() {
        let mut r = ReintentoAplanado::nuevo();
        r.registrar(&err(INCOMPLETO), u64::MAX - 1);
        assert_eq!(r.proximo_ms(), Some(u64::MAX));
        r.registrar(&err(FRENO), u64::MAX);
        assert_eq!(r.proximo_ms(), Some(u64::MAX));
        assert!(r.toca(u64::MAX));
    }

    /// El aplanado del ejecutor REAL con el freno armado vuelve como freno
    /// temporal sin salir a la red: el inmune lo reintenta cada ciclo hasta
    /// que caduque, en vez de quedarse con las posiciones abiertas.
    #[tokio::test]
    async fn i10_el_aplanado_frenado_del_ejecutor_real_es_freno_temporal() {
        for armado in [
            "HTTP_429_RATE_LIMITED retry_after=30",
            "HTTP_418_IP_BANNED retry_after=300",
        ] {
            let ex = OrderExecutor::new("k".into(), "s".into(), true);
            ex.client().freno().registrar(armado);
            let r = ex.flatten_all_positions().await;
            assert!(
                matches!(&r, Err(e) if es_freno_temporal(e)),
                "{armado}: aplanado {r:?}"
            );
            let reintento_sin_barrido = ex.flatten_open_positions().await;
            assert!(
                matches!(&reintento_sin_barrido, Err(e) if es_freno_temporal(e)),
                "{armado}: aplanado sin barrido {reintento_sin_barrido:?}"
            );
            let mut reintento = ReintentoAplanado::nuevo();
            assert_eq!(reintento.registrar(&r, 0), TrasAplanado::Frenado);
            assert!(reintento.toca(PERIODO_CICLO_INMUNE_MS));
        }
    }

    /// Copia literal de `comprometer_disparo` previo a KILL1-b.
    fn comprometer_disparo_antiguo<E: std::ops::Deref<Target = crate::executor::OrderExecutor>>(
        arena: &quantum_arena::GlobalArena,
        ejecutor: impl FnOnce() -> E,
        ambito_patrimonial: Option<u64>,
    ) -> Option<(E, AutoriaDelDisparo)> {
        use crate::executor::ExecutionProvider;
        use std::sync::atomic::Ordering;
        let autoria = AutoriaDelDisparo { ambito_patrimonial };
        if !autoria.vigente(arena) {
            return None;
        }
        let ejecutor = ejecutor();
        match ambito_patrimonial {
            Some(a) => arena
                .latch_patrimonial
                .store(a.saturating_add(1), Ordering::Release),
            None => {
                arena.latch_global.store(true, Ordering::Release);
                arena.latch_patrimonial.store(0, Ordering::Release);
            }
        }
        arena.kill_switch_active.store(true, Ordering::SeqCst);
        ejecutor.trigger_kill_switch();
        Some((ejecutor, autoria))
    }

    #[test]
    fn kill1b_paridad_comprometer_disparo_antiguo_para_causas_fijas_y_patrimoniales() {
        use std::sync::atomic::Ordering;
        for ambito in [None, Some(4)] {
            let a_n = quantum_arena::GlobalArena::build_in_own_stack(100.0);
            let a_v = quantum_arena::GlobalArena::build_in_own_stack(100.0);
            let e_n = std::sync::Arc::new(OrderExecutor::new("k".into(), "s".into(), true));
            let e_v = std::sync::Arc::new(OrderExecutor::new("k".into(), "s".into(), true));
            let r_n = comprometer_disparo(&a_n, || std::sync::Arc::clone(&e_n), ambito).is_some();
            let r_v =
                comprometer_disparo_antiguo(&a_v, || std::sync::Arc::clone(&e_v), ambito).is_some();
            assert_eq!(r_n, r_v);
            assert_eq!(
                (a_n.latch_patrimonial.load(Ordering::Acquire) as f64).to_bits(),
                (a_v.latch_patrimonial.load(Ordering::Acquire) as f64).to_bits()
            );
            assert_eq!(
                a_n.latch_global.load(Ordering::Acquire),
                a_v.latch_global.load(Ordering::Acquire)
            );
            assert_eq!(
                a_n.kill_switch_active.load(Ordering::Acquire),
                a_v.kill_switch_active.load(Ordering::Acquire)
            );
            assert_eq!(e_n.is_kill_switch_active(), e_v.is_kill_switch_active());
        }
    }

    #[test]
    fn kill1b_rearme_tras_latencia_n_ciclos_sanos_rearma_arena_y_ejecutor() {
        use std::sync::atomic::Ordering;
        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let exec = std::sync::Arc::new(OrderExecutor::new("k".into(), "s".into(), true));
        let mut gestor = GestorRearmeLatencia::nuevo();

        marcar_causa_del_disparo(&arena, false, false, false, true);
        assert!(comprometer_disparo(&arena, || std::sync::Arc::clone(&exec), None).is_some());
        assert_eq!(gestor.registrar_disparo(true, 10_000), None);
        assert!(arena.kill_switch_active.load(Ordering::Acquire));
        assert!(exec.is_kill_switch_active());

        let hab = rearme_latencia_habilitado(true, None);
        assert!(hab);
        for _ in 0..(CICLOS_SANOS_REARME_LATENCIA - 1) {
            assert_eq!(
                gestor.evaluar_ciclo(hab, true, true, true, !hay_otra_causa_activa(&arena, &exec)),
                None
            );
        }
        let listo =
            gestor.evaluar_ciclo(hab, true, true, true, !hay_otra_causa_activa(&arena, &exec));
        assert_eq!(listo, Some(CICLOS_SANOS_REARME_LATENCIA));
        assert!(rearmar_solo_latencia(&arena, &exec));
        gestor.confirmar_rearme();

        assert!(!arena.kill_switch_active.load(Ordering::Acquire));
        assert!(!arena.latch_latencia.load(Ordering::Acquire));
        assert!(!arena.latch_global.load(Ordering::Acquire));
        assert!(!exec.is_kill_switch_active());
    }

    #[test]
    fn kill1b_un_ciclo_malo_en_medio_reinicia_la_cuenta_y_no_rearma() {
        let mut gestor = GestorRearmeLatencia::nuevo();
        assert_eq!(gestor.registrar_disparo(true, 1_000), None);
        for _ in 0..(CICLOS_SANOS_REARME_LATENCIA - 1) {
            assert_eq!(gestor.evaluar_ciclo(true, true, true, true, true), None);
        }
        // Ciclo malo en medio (latencia, reconciliacion no lista o NTP viejo).
        assert_eq!(gestor.evaluar_ciclo(true, false, true, true, true), None);
        assert_eq!(gestor.ciclos_sanos_seguidos(), 0);
        // Al siguiente ciclo sano aun no completa N seguidos.
        assert_eq!(gestor.evaluar_ciclo(true, true, true, true, true), None);
        // Otros ciclos con NTP vencido o reconciliacion pendiente tampoco avanzan.
        assert_eq!(gestor.evaluar_ciclo(true, true, false, true, true), None);
        assert_eq!(gestor.evaluar_ciclo(true, true, true, false, true), None);
    }

    #[test]
    fn kill1b_drawdown_operador_x009_y_prod_nunca_rearman() {
        use crate::executor::ExecutionProvider;
        // Drawdown (patrimonial) -> nunca rearma.
        let arena_dd = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let exec_dd = std::sync::Arc::new(OrderExecutor::new("k".into(), "s".into(), true));
        marcar_causa_del_disparo(&arena_dd, false, false, true, true);
        assert!(
            comprometer_disparo(&arena_dd, || std::sync::Arc::clone(&exec_dd), Some(0)).is_some()
        );
        assert!(!rearmar_solo_latencia(&arena_dd, &exec_dd));
        assert!(arena_dd
            .kill_switch_active
            .load(std::sync::atomic::Ordering::Acquire));
        assert!(exec_dd.is_kill_switch_active());

        // Operador (STOP_TRADING.LOCK) -> nunca rearma.
        let arena_op = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let exec_op = std::sync::Arc::new(OrderExecutor::new("k".into(), "s".into(), true));
        marcar_causa_del_disparo(&arena_op, true, false, false, false);
        assert!(comprometer_disparo(&arena_op, || std::sync::Arc::clone(&exec_op), None).is_some());
        assert!(!rearmar_solo_latencia(&arena_op, &exec_op));
        assert!(exec_op.is_kill_switch_active());

        // X-009 concurrente durante latch por latencia -> nunca suelta el kill-switch.
        let arena_mix = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let exec_mix = std::sync::Arc::new(OrderExecutor::new("k".into(), "s".into(), true));
        marcar_causa_del_disparo(&arena_mix, false, false, false, true);
        assert!(
            comprometer_disparo(&arena_mix, || std::sync::Arc::clone(&exec_mix), None).is_some()
        );
        exec_mix.trigger_kill_switch();
        arena_mix
            .latch_global_fijo
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(!rearmar_solo_latencia(&arena_mix, &exec_mix));
        assert!(exec_mix.is_kill_switch_active());

        // Entorno prod -> nunca habilitado (ni con TG_REARME_LATENCIA=1).
        assert!(!rearme_latencia_habilitado(false, None));
        assert!(!rearme_latencia_habilitado(false, Some("1")));
        // Demo con bandera explicita TG_REARME_LATENCIA=0 -> desactivado.
        assert!(!rearme_latencia_habilitado(true, Some("0")));
        let mut gestor = GestorRearmeLatencia::nuevo();
        assert_eq!(gestor.registrar_disparo(true, 1_000), None);
        for _ in 0..(CICLOS_SANOS_REARME_LATENCIA * 2) {
            assert_eq!(
                gestor.evaluar_ciclo(
                    rearme_latencia_habilitado(false, None),
                    true,
                    true,
                    true,
                    true
                ),
                None
            );
        }
    }

    #[test]
    fn kill1b_k_disparos_en_ventana_queda_enganchado_y_fuera_de_ventana_permite() {
        let mut gestor = GestorRearmeLatencia::nuevo();
        let mut t = 1_000_u64;
        for i in 0..(MAX_DISPAROS_LATENCIA_VENTANA - 1) {
            assert_eq!(gestor.registrar_disparo(true, t), None, "disparo {i}");
            assert!(gestor.activo_por_latencia());
            gestor.confirmar_rearme();
            t += CICLOS_SANOS_REARME_LATENCIA as u64 * PERIODO_CICLO_INMUNE_MS;
        }
        // El K-esimo disparo dentro de la ventana bloquea el rearme hasta reiniciar.
        let limite = gestor.registrar_disparo(true, t);
        assert_eq!(
            limite,
            Some((MAX_DISPAROS_LATENCIA_VENTANA, MAX_DISPAROS_LATENCIA_VENTANA))
        );
        assert!(gestor.bloqueado_por_limite());
        assert!(!gestor.activo_por_latencia());
        for _ in 0..(CICLOS_SANOS_REARME_LATENCIA * 2) {
            assert_eq!(gestor.evaluar_ciclo(true, true, true, true, true), None);
        }

        // Control: si los disparos previos salieron de VENTANA_LIMITE_LATENCIA_MS, no engancha.
        let mut g2 = GestorRearmeLatencia::nuevo();
        assert_eq!(g2.registrar_disparo(true, 1_000), None);
        g2.confirmar_rearme();
        assert_eq!(g2.registrar_disparo(true, 20_000), None);
        g2.confirmar_rearme();
        let t_fuera = 1_000 + VENTANA_LIMITE_LATENCIA_MS + 1;
        assert_eq!(g2.registrar_disparo(true, t_fuera), None);
        assert!(!g2.bloqueado_por_limite());
        assert!(g2.activo_por_latencia());
    }

    #[test]
    fn kill1b_ntp_actualizado_en_periodo() {
        assert!(!es_ntp_actualizado_en_periodo(20_000, 10_000, None));
        assert!(!es_ntp_actualizado_en_periodo(20_000, 10_000, Some(9_999)));
        assert!(es_ntp_actualizado_en_periodo(20_000, 10_000, Some(15_000)));
        assert!(!es_ntp_actualizado_en_periodo(
            10_000 + VENTANA_FRESCURA_NTP_MS + 1,
            10_000,
            Some(10_000)
        ));
    }

    #[test]
    fn kill1r2_la_marca_de_degradacion_impide_el_rearme_y_conserva_el_kill() {
        use std::sync::atomic::Ordering;
        // Disparo por latencia pura y despues degradacion del daemon de
        // evolucion: la marca latch_degradacion cuenta como causa activa.
        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let exec = std::sync::Arc::new(OrderExecutor::new("k".into(), "s".into(), true));
        marcar_causa_del_disparo(&arena, false, false, false, true);
        assert!(comprometer_disparo(&arena, || std::sync::Arc::clone(&exec), None).is_some());
        arena.latch_degradacion.store(true, Ordering::SeqCst);
        assert!(!rearmar_solo_latencia(&arena, &exec));
        assert!(arena.kill_switch_active.load(Ordering::Acquire));
        assert!(exec.is_kill_switch_active());
    }

    #[test]
    fn kill1r2_el_rearme_conserva_latch_capital_cero() {
        use std::sync::atomic::Ordering;
        let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
        let exec = std::sync::Arc::new(OrderExecutor::new("k".into(), "s".into(), true));
        marcar_causa_del_disparo(&arena, false, false, false, true);
        assert!(comprometer_disparo(&arena, || std::sync::Arc::clone(&exec), None).is_some());
        arena.latch_capital_cero.store(true, Ordering::SeqCst);
        assert!(!rearmar_solo_latencia(&arena, &exec));
        assert!(arena.kill_switch_active.load(Ordering::Acquire));
        assert!(arena.latch_capital_cero.load(Ordering::Acquire));
        assert!(exec.is_kill_switch_active());
    }
}
