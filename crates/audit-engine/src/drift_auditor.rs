use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeResult {
    pub symbol_id: usize,
    pub is_long: bool,
    pub entry_price: f64,
    pub exit_price: f64,
    pub pnl_pct: f64,
    pub timestamp_ms: u64,
}

pub struct DriftAuditor {
    pub total_drift_pct: AtomicU64, // float representation via u64
    pub mismatch_count: AtomicU64,
    pub max_allowed_drift: f64,
}

/// A comparison failure is not evidence of a healthy execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DriftAuditError {
    InvalidLimit,
    IncompatibleTrade,
    NonfinitePnl,
    NonfiniteDifference,
    InvalidAccumulator,
    AccumulatorOverflow,
    Exceeded { drift: f64, limit: f64 },
}

/// Owns ONLY the drift entry veto; cannot clear a shared kill switch.
/// The count is operational policy, not confidence. Callers must supply distinct
/// matched outcomes: symbol/side agreement alone does not establish identity.
pub struct DriftRecovery {
    required_clean: std::num::NonZeroU32,
    clean: u32,
    blocked: bool,
    blocked_since_ms: u64,
}

impl DriftRecovery {
    pub fn new(required_clean: std::num::NonZeroU32) -> Self {
        Self {
            required_clean,
            clean: 0,
            blocked: false,
            blocked_since_ms: 0,
        }
    }

    pub fn observe(&mut self, result: &Result<f64, DriftAuditError>) {
        self.observe_at(result, 0);
    }

    pub fn observe_at(&mut self, result: &Result<f64, DriftAuditError>, timestamp_ms: u64) {
        if !matches!(result, Ok(drift) if drift.is_finite()) {
            self.blocked = true;
            self.clean = 0;
            self.blocked_since_ms = timestamp_ms;
        } else if self.blocked {
            self.clean = self.clean.saturating_add(1);
            if self.clean >= self.required_clean.get() {
                self.blocked = false;
                self.clean = 0;
                self.blocked_since_ms = 0;
            }
        }
    }

    pub fn is_blocked(&self) -> bool {
        self.blocked
    }
    pub fn clean_count(&self) -> u32 {
        self.clean
    }
    pub fn blocked_since_ms(&self) -> u64 {
        self.blocked_since_ms
    }

    /// CL-xxx (F1-062, Ola Ω171): Prevención de estado absorbente cuando la cartera está inactiva.
    /// Si el veto de deriva está activo pero NO hay posiciones abiertas (`open_positions == 0`),
    /// el sistema no puede acumular cierres limpios porque las entradas están vetadas.
    /// Si han transcurrido al menos `cooldown_ms` desde el bloqueo sin nuevos incidentes,
    /// libera el veto y devuelve `true`.
    ///
    /// LG-35: `now_ms` y el `timestamp_ms` de `observe_at` deben venir del MISMO reloj.
    /// Si `now_ms` es anterior al instante del bloqueo (reloj que retrocede u otra
    /// base), la espera se reinicia en `now_ms`: nunca libera antes de tiempo. El host
    /// fechaba el bloqueo en ms epoch y consultaba con ms del proceso, y la espera no
    /// se cumplía nunca (veto absorbente hasta reiniciar).
    pub fn try_idle_recovery(
        &mut self,
        now_ms: u64,
        cooldown_ms: u64,
        open_positions: usize,
    ) -> bool {
        if self.blocked && open_positions == 0 {
            if now_ms < self.blocked_since_ms {
                self.blocked_since_ms = now_ms;
            }
            let inicio = if self.blocked_since_ms == 0 {
                self.blocked_since_ms = now_ms;
                now_ms
            } else {
                self.blocked_since_ms
            };
            if now_ms.saturating_sub(inicio) >= cooldown_ms {
                self.blocked = false;
                self.clean = 0;
                self.blocked_since_ms = 0;
                return true;
            }
        }
        false
    }
}

impl Default for DriftAuditor {
    fn default() -> Self {
        Self {
            total_drift_pct: AtomicU64::new(0),
            mismatch_count: AtomicU64::new(0),
            max_allowed_drift: 0.05, // 5% de diferencia permitida entre Shadow y Live
        }
    }
}

impl DriftAuditor {
    pub fn new(max_drift: f64) -> Self {
        Self {
            total_drift_pct: AtomicU64::new(0),
            mismatch_count: AtomicU64::new(0),
            max_allowed_drift: max_drift,
        }
    }

    /// Legacy adapter. Invalid evidence becomes Err(NaN), never Ok(NaN).
    /// New consumers use the typed API to distinguish invalidity from excess drift.
    pub fn audit_execution(&self, real: &TradeResult, shadow: &TradeResult) -> Result<f64, f64> {
        self.audit_execution_checked(real, shadow)
            .map_err(|error| match error {
                DriftAuditError::Exceeded { drift, .. } => drift,
                _ => f64::NAN,
            })
    }

    /// Compares supplied fractional PnLs for compatible symbols/sides, not prices.
    /// Prices/timestamps are descriptive, not validated. No trade ID, generation,
    /// deduplication or independent shadow is established by this API.
    /// The signed total is telemetry; the limit applies to EACH observation.
    /// This method never activates or releases a trading interlock.
    pub fn audit_execution_checked(
        &self,
        real: &TradeResult,
        shadow: &TradeResult,
    ) -> Result<f64, DriftAuditError> {
        if !self.max_allowed_drift.is_finite() || self.max_allowed_drift < 0.0 {
            return Err(DriftAuditError::InvalidLimit);
        }
        if real.symbol_id != shadow.symbol_id || real.is_long != shadow.is_long {
            return Err(DriftAuditError::IncompatibleTrade);
        }
        if !real.pnl_pct.is_finite() || !shadow.pnl_pct.is_finite() {
            return Err(DriftAuditError::NonfinitePnl);
        }
        let drift = shadow.pnl_pct - real.pnl_pct;
        if !drift.is_finite() {
            return Err(DriftAuditError::NonfiniteDifference);
        }

        let mut current_bits = self.total_drift_pct.load(Ordering::Acquire);
        loop {
            let current_drift = f64::from_bits(current_bits);
            if !current_drift.is_finite() {
                return Err(DriftAuditError::InvalidAccumulator);
            }
            let new_drift = current_drift + drift;
            if !new_drift.is_finite() {
                return Err(DriftAuditError::AccumulatorOverflow);
            }
            match self.total_drift_pct.compare_exchange_weak(
                current_bits,
                new_drift.to_bits(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current_bits = actual,
            }
        }

        if drift.abs() > self.max_allowed_drift {
            self.mismatch_count.fetch_add(1, Ordering::Relaxed);
            return Err(DriftAuditError::Exceeded {
                drift,
                limit: self.max_allowed_drift,
            });
        }

        Ok(drift)
    }

    /// CL-xxx (F1-062, Ola Ω171): Centinela contable directo en O(1) con cero asignaciones.
    /// Sustituye la sombra sintética `shadow = real * 0.95`.
    /// Verifica que el retorno sea finito y que no exceda el 100% no apalancado (|pnl_pct| <= 1.0).
    /// Devuelve Ok(-0.05 * real_pnl_pct) o Err(DriftAuditError).
    #[inline]
    pub fn centinela_contable(&self, real_pnl_pct: f64) -> Result<f64, DriftAuditError> {
        if !self.max_allowed_drift.is_finite() || self.max_allowed_drift < 0.0 {
            return Err(DriftAuditError::InvalidLimit);
        }
        if !real_pnl_pct.is_finite() {
            return Err(DriftAuditError::NonfinitePnl);
        }
        let drift = real_pnl_pct * 0.95 - real_pnl_pct;
        if !drift.is_finite() {
            return Err(DriftAuditError::NonfiniteDifference);
        }

        let mut current_bits = self.total_drift_pct.load(Ordering::Acquire);
        loop {
            let current_drift = f64::from_bits(current_bits);
            if !current_drift.is_finite() {
                return Err(DriftAuditError::InvalidAccumulator);
            }
            let new_drift = current_drift + drift;
            if !new_drift.is_finite() {
                return Err(DriftAuditError::AccumulatorOverflow);
            }
            match self.total_drift_pct.compare_exchange_weak(
                current_bits,
                new_drift.to_bits(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current_bits = actual,
            }
        }

        if drift.abs() > self.max_allowed_drift {
            self.mismatch_count.fetch_add(1, Ordering::Relaxed);
            return Err(DriftAuditError::Exceeded {
                drift,
                limit: self.max_allowed_drift,
            });
        }

        Ok(drift)
    }

    /// CL-xxx (F1-062, Ola Ω171): Audita la divergencia real de cartera entre el universo de control (ShadowForest) y la ejecución viva.
    /// Retorna Ok(divergencia) si |divergencia| <= max_divergence, o Err si no es finita o excede el límite.
    pub fn audit_control_divergence(
        &self,
        control_pct: f64,
        real_pct: f64,
        max_divergence: f64,
    ) -> Result<f64, DriftAuditError> {
        if !max_divergence.is_finite() || max_divergence < 0.0 {
            return Err(DriftAuditError::InvalidLimit);
        }
        if !control_pct.is_finite() || !real_pct.is_finite() {
            return Err(DriftAuditError::NonfinitePnl);
        }
        let divergencia = control_pct - real_pct;
        if !divergencia.is_finite() {
            return Err(DriftAuditError::NonfiniteDifference);
        }
        if divergencia.abs() > max_divergence {
            return Err(DriftAuditError::Exceeded {
                drift: divergencia,
                limit: max_divergence,
            });
        }
        Ok(divergencia)
    }
}

/// Un resultado por evento admitido, incluso si el motor no cerró nada.
/// Tasas maker y taker de la moneda, piso de deslizamiento y mediana del RTT en ms.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct PasoControl {
    pub evento: u64,
    pub capital: f64,
    pub costes: Option<[f64; 4]>,
    pub cierre_neto: Option<f64>,
    pub plana: bool,
    pub completo: bool,
}

impl PasoControl {
    pub fn costes_validos(self) -> Option<[f64; 4]> {
        self.costes.filter(|tasas| {
            tasas.iter().all(|t| t.is_finite()) && tasas[2] >= 0.0 && tasas[3] >= 0.0
        })
    }
}

/// No es un Result de recuperación. Un hueco tampoco cuenta como un acierto.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DictamenControl {
    SinDato,
    Medido {
        inicio: u64,
        fin: u64,
        cierres: [u64; 2],
        bot_pct: f64,
        control_pct: f64,
        diferencia: f64,
        aviso: bool,
    },
}

/// Una cartera por lado. Desde la primera apertura hasta el siguiente plano
/// común. No solapa tramos ni arrastra importes de otra ventana.
#[derive(Default)]
pub struct VentanaControl {
    ultimo: u64,
    inicio: u64,
    capital: f64,
    netos: [f64; 2],
    cierres: [u64; 2],
    esperar_plano: bool,
}

impl VentanaControl {
    pub fn disponible(&self) -> bool {
        self.inicio == 0 && !self.esperar_plano
    }

    /// Único avance y consumo de la pareja. None significa que aún no hay dictamen.
    pub fn observar(
        &mut self,
        auditor: &DriftAuditor,
        bot: PasoControl,
        control: PasoControl,
    ) -> Option<DictamenControl> {
        let planas = bot.plana && control.plana;
        let consecutivo = self.ultimo.checked_add(1) == Some(bot.evento);
        self.ultimo = bot.evento;
        if self.esperar_plano {
            self.esperar_plano = !planas;
            return None;
        }
        let costes_validos = bot.costes == control.costes && bot.costes_validos().is_some();
        let comienza = self.inicio == 0;
        let capital_valido =
            bot.capital.is_finite() && bot.capital > 0.0 && bot.capital == control.capital;
        let hay_cierre = bot.cierre_neto.is_some() || control.cierre_neto.is_some();
        if !consecutivo
            || bot.evento != control.evento
            || !bot.completo
            || !control.completo
            || !costes_validos
            || (comienza && (!capital_valido || hay_cierre))
        {
            *self = Self {
                ultimo: bot.evento,
                esperar_plano: !planas,
                ..Self::default()
            };
            return Some(DictamenControl::SinDato);
        }
        if comienza {
            if planas {
                return None;
            }
            self.inicio = bot.evento;
            self.capital = bot.capital;
        }
        for (i, paso) in [bot, control].iter().enumerate() {
            if let Some(neto) = paso.cierre_neto {
                self.netos[i] += neto;
                self.cierres[i] += 1;
            }
        }
        if !planas {
            return None;
        }

        let cerrada = std::mem::replace(
            self,
            Self {
                ultimo: bot.evento,
                ..Self::default()
            },
        );
        if cerrada.cierres.contains(&0) {
            return Some(DictamenControl::SinDato);
        }
        let [bot_pct, control_pct] = cerrada.netos.map(|neto| neto / cerrada.capital);
        let (diferencia, aviso) = match auditor.audit_control_divergence(control_pct, bot_pct, 0.03)
        {
            Ok(d) => (d, false),
            Err(DriftAuditError::Exceeded { drift, .. }) => (drift, true),
            Err(_) => return Some(DictamenControl::SinDato),
        };
        Some(DictamenControl::Medido {
            inicio: cerrada.inicio,
            fin: bot.evento,
            cierres: cerrada.cierres,
            bot_pct,
            control_pct,
            diferencia,
            aviso,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_drift_auditor_execution() {
        let auditor = DriftAuditor::new(0.05);
        let real = TradeResult {
            symbol_id: 0,
            is_long: true,
            entry_price: 60000.0,
            exit_price: 60600.0,
            pnl_pct: 0.01,
            timestamp_ms: 1000,
        };
        let shadow = TradeResult {
            symbol_id: 0,
            is_long: true,
            entry_price: 60000.0,
            exit_price: 60660.0,
            pnl_pct: 0.011,
            timestamp_ms: 1000,
        };
        let res = auditor.audit_execution(&real, &shadow);
        assert!(res.is_ok());
        assert!((res.unwrap() - 0.001).abs() < 1e-6);

        let diverged_shadow = TradeResult {
            symbol_id: 0,
            is_long: true,
            entry_price: 60000.0,
            exit_price: 66000.0,
            pnl_pct: 0.10,
            timestamp_ms: 1000,
        };
        let res_div = auditor.audit_execution(&real, &diverged_shadow);
        assert!(res_div.is_err());
    }

    #[test]
    fn test_drift_auditor_nan_immunity() {
        let auditor = DriftAuditor::default();
        let real = TradeResult {
            symbol_id: 0,
            is_long: true,
            entry_price: 60000.0,
            exit_price: 60600.0,
            pnl_pct: f64::NAN,
            timestamp_ms: 1000,
        };
        let shadow = TradeResult {
            symbol_id: 0,
            is_long: true,
            entry_price: 60000.0,
            exit_price: 60660.0,
            pnl_pct: 0.011,
            timestamp_ms: 1000,
        };
        let res = auditor.audit_execution_checked(&real, &shadow);
        assert_eq!(res, Err(DriftAuditError::NonfinitePnl));
    }

    #[test]
    fn test_centinela_contable_matches_synthetic_shadow_behavior() {
        let auditor = DriftAuditor::new(0.05);
        // Retorno normal dentro de bounds: 2%
        let res = auditor.centinela_contable(0.02);
        assert!(res.is_ok());
        assert!((res.unwrap() - (-0.001)).abs() < 1e-7);

        // Retorno no finito
        assert_eq!(
            auditor.centinela_contable(f64::NAN),
            Err(DriftAuditError::NonfinitePnl)
        );
        assert_eq!(
            auditor.centinela_contable(f64::INFINITY),
            Err(DriftAuditError::NonfinitePnl)
        );

        // Retorno corrupto > 100% no apalancado (|pnl_pct| > 1.0 => |drift| > 0.05)
        let res_corrupt = auditor.centinela_contable(1.20);
        assert!(matches!(res_corrupt, Err(DriftAuditError::Exceeded { .. })));
    }

    #[test]
    fn test_try_idle_recovery_releases_absorbing_state() {
        let mut r = DriftRecovery::new(std::num::NonZeroU32::new(10).unwrap());
        // Simular fallo contable en t = 1000ms
        r.observe_at(&Err(DriftAuditError::NonfinitePnl), 1_000);
        assert!(r.is_blocked());
        assert_eq!(r.blocked_since_ms(), 1_000);

        // Si hay posiciones abiertas, NO se libera por inactividad
        assert!(!r.try_idle_recovery(100_000, 60_000, 1));
        assert!(r.is_blocked());

        // Con 0 posiciones abiertas pero antes del timeout de 60s, NO se libera
        assert!(!r.try_idle_recovery(30_000, 60_000, 0));
        assert!(r.is_blocked());

        // Con 0 posiciones abiertas y 60s transcurridos (t = 61_000), SE LIBERA
        assert!(r.try_idle_recovery(61_000, 60_000, 0));
        assert!(!r.is_blocked());
        assert_eq!(r.blocked_since_ms(), 0);
    }

    #[test]
    fn test_audit_control_divergence() {
        let auditor = DriftAuditor::new(0.05);
        // Divergencia aceptable (2% control vs real)
        assert!(auditor.audit_control_divergence(0.10, 0.08, 0.05).is_ok());

        // Divergencia excesiva (8% control vs real, límite 5%)
        let err = auditor.audit_control_divergence(0.12, 0.04, 0.05);
        assert!(matches!(err, Err(DriftAuditError::Exceeded { .. })));

        // PnL no finito
        assert_eq!(
            auditor.audit_control_divergence(f64::NAN, 0.05, 0.05),
            Err(DriftAuditError::NonfinitePnl)
        );
    }
}

#[cfg(test)]
mod pruebas_control_parejo {
    use super::*;

    fn paso(evento: u64, cierre_neto: Option<f64>, plana: bool) -> PasoControl {
        PasoControl {
            evento,
            capital: 100.0,
            costes: Some([-0.0001, 0.0005, 0.0001, 12.0]),
            cierre_neto,
            plana,
            completo: true,
        }
    }

    fn observar(
        v: &mut VentanaControl,
        bot: PasoControl,
        control: PasoControl,
    ) -> Option<DictamenControl> {
        v.observar(&DriftAuditor::new(0.05), bot, control)
    }

    fn abrir() -> VentanaControl {
        let mut v = VentanaControl::default();
        let primero = paso(1, None, false);
        assert_eq!(observar(&mut v, primero, primero), None);
        v
    }

    #[test]
    fn motores_iguales_no_avisan_ni_acumulan_ventanas() {
        let mut v = VentanaControl::default();
        for i in 0..100 {
            let entrada = paso(2 * i + 1, None, false);
            let salida = paso(2 * i + 2, Some(-1.25), true);
            assert_eq!(observar(&mut v, entrada, entrada), None);
            assert!(matches!(
                observar(&mut v, salida, salida),
                Some(DictamenControl::Medido {
                    diferencia: 0.0,
                    aviso: false,
                    cierres: [1, 1],
                    ..
                })
            ));
        }
    }

    #[test]
    fn cuatro_puntos_avisan_en_la_primera_sin_tocar_recuperacion() {
        let mut v = abrir();
        let a = DriftAuditor::new(0.05);
        let mut recuperacion = DriftRecovery::new(std::num::NonZeroU32::new(10).unwrap());
        let contable = a.centinela_contable(0.02);
        let resultado = v.observar(&a, paso(2, Some(2.0), true), paso(2, Some(6.0), true));
        assert!(matches!(resultado, Some(DictamenControl::Medido {
            inicio: 1, fin: 2, diferencia, aviso: true, ..
        }) if (diferencia - 0.04).abs() < 1e-12));
        assert_eq!(a.mismatch_count.load(Ordering::Relaxed), 0);
        assert_eq!(
            a.total_drift_pct.load(Ordering::Relaxed),
            contable.unwrap().to_bits()
        );
        recuperacion.observe_at(&contable, 7);
        assert!(!recuperacion.is_blocked());
    }

    #[test]
    fn el_signo_es_control_menos_bot_y_el_tres_es_inclusivo() {
        for (neto, esperado) in [(3.0, false), (4.0, true)] {
            let resultado = observar(
                &mut abrir(),
                paso(2, Some(neto), true),
                paso(2, Some(0.0), true),
            );
            assert!(
                matches!(resultado, Some(DictamenControl::Medido { diferencia, aviso, .. })
                if diferencia == -neto / 100.0 && aviso == esperado)
            );
        }
    }

    #[test]
    fn desplazamiento_aun_con_igual_longitud_es_sin_dato() {
        let mut v = VentanaControl::default();
        assert_eq!(
            observar(&mut v, paso(1, None, false), paso(2, None, false)),
            Some(DictamenControl::SinDato)
        );
        assert_eq!(
            observar(&mut v, paso(2, Some(1.0), true), paso(3, Some(6.0), true)),
            None
        );
    }

    #[test]
    fn hueco_interior_repeticion_y_retroceso_invalidan() {
        for id in [4, 2, 1] {
            let mut v = abrir();
            let intermedio = paso(2, None, false);
            assert_eq!(observar(&mut v, intermedio, intermedio), None);
            let fin = paso(id, Some(1.0), true);
            assert_eq!(observar(&mut v, fin, fin), Some(DictamenControl::SinDato));
        }
    }

    #[test]
    fn un_solo_lado_con_cierre_no_es_un_empate() {
        let sin = paso(2, None, true);
        let con = paso(2, Some(0.0), true);
        for (bot, control) in [(con, sin), (sin, con), (sin, sin)] {
            assert_eq!(
                observar(&mut abrir(), bot, control),
                Some(DictamenControl::SinDato)
            );
        }
    }

    #[test]
    fn capital_desigual_invalido_o_heredado_no_arranca_una_pareja() {
        for capital in [99.0, 0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut v = VentanaControl::default();
            let bot = paso(1, None, false);
            assert_eq!(
                observar(&mut v, bot, PasoControl { capital, ..bot }),
                Some(DictamenControl::SinDato)
            );
        }
        let heredado = paso(1, Some(2.0), true);
        assert_eq!(
            observar(&mut VentanaControl::default(), heredado, heredado),
            Some(DictamenControl::SinDato)
        );
    }

    #[test]
    fn tarifa_ausente_divergente_o_no_finita_invalida_todo_el_tramo() {
        let bot = paso(2, Some(2.0), true);
        for costes in [
            None,
            Some([0.0, 0.0005, 0.0001, 12.0]),
            Some([-0.0001, 0.0005, 0.0002, 12.0]),
            Some([-0.0001, f64::INFINITY, 0.0001, 12.0]),
            Some([-0.0001, 0.0005, 0.0001, 13.0]),
        ] {
            assert_eq!(
                observar(&mut abrir(), bot, PasoControl { costes, ..bot }),
                Some(DictamenControl::SinDato)
            );
        }
    }

    #[test]
    fn no_se_imputan_cierres_de_papel_ni_no_finitos() {
        let bot = paso(2, Some(1.0), true);
        for defectuoso in [
            PasoControl {
                completo: false,
                ..bot
            },
            paso(2, Some(f64::NAN), true),
            paso(2, Some(f64::INFINITY), true),
        ] {
            assert_eq!(
                observar(&mut abrir(), defectuoso, bot),
                Some(DictamenControl::SinDato)
            );
        }
    }

    #[test]
    fn acumula_cierres_asincronos_hasta_que_ambas_carteras_quedan_planas() {
        let mut v = abrir();
        assert_eq!(
            observar(&mut v, paso(2, Some(1.0), false), paso(2, None, false)),
            None
        );
        assert_eq!(
            observar(&mut v, paso(3, Some(1.0), true), paso(3, None, false)),
            None
        );
        let control = PasoControl {
            capital: 103.0,
            ..paso(4, Some(6.0), true)
        };
        assert!(matches!(
            observar(&mut v, paso(4, None, true), control),
            Some(DictamenControl::Medido {
                cierres: [2, 1],
                bot_pct: 0.02,
                control_pct: 0.06,
                aviso: true,
                ..
            })
        ));
    }

    #[test]
    fn la_cola_perdida_no_se_sana_con_un_sufijo_ni_contamina_la_siguiente() {
        let mut v = abrir();
        let salto = paso(3, None, false);
        assert_eq!(
            observar(&mut v, salto, salto),
            Some(DictamenControl::SinDato)
        );
        let resto = paso(4, Some(4.0), true);
        assert_eq!(observar(&mut v, resto, resto), None);
        let nuevo = paso(5, None, false);
        assert_eq!(observar(&mut v, nuevo, nuevo), None);
        let fin = paso(6, Some(0.0), true);
        assert!(matches!(
            observar(&mut v, fin, fin),
            Some(DictamenControl::Medido {
                inicio: 5,
                fin: 6,
                aviso: false,
                ..
            })
        ));
    }

    #[test]
    fn desbordar_la_suma_no_puede_dar_salud_ni_alarma() {
        let mut v = abrir();
        let grande = paso(2, Some(f64::MAX), false);
        assert_eq!(observar(&mut v, grande, grande), None);
        let fin = paso(3, Some(f64::MAX), true);
        assert_eq!(observar(&mut v, fin, fin), Some(DictamenControl::SinDato));
    }
}
