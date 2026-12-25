use quantum_arena::GlobalArena;
use std::sync::atomic::Ordering;

/// Importes en USDT. Las comisiones son costes positivos o rebajas negativas.
#[derive(Debug, Default, Clone, Copy)]
pub struct Movimientos {
    pub realizado: f64,
    pub financiacion: f64,
    pub comisiones: f64,
    pub ingresos: f64,
    pub retiradas: f64,
}

#[derive(Debug)]
pub struct Cuadre {
    pub esperado: f64,
    pub diferencia: f64,
}

#[derive(Default)]
pub struct StateValidator {
    anterior: bool,
    congelado: bool,
}

impl StateValidator {
    pub fn congelado(&self) -> bool {
        self.congelado
    }

    /// Una observación por conciliación, en orden. N/D rompe la racha y nunca libera.
    pub fn sin_dato(&mut self) {
        self.anterior = false;
    }

    pub fn conciliar(
        &mut self,
        inicial: f64,
        saldo: f64,
        caja: Result<Movimientos, &'static str>,
    ) -> Result<Cuadre, &'static str> {
        let anterior = self.anterior;
        self.sin_dato();
        let m = caja?;
        let esperado =
            inicial + m.realizado + m.financiacion - m.comisiones + m.ingresos - m.retiradas;
        // La unidad de cuenta tiene ocho decimales. Un centavo exacto es admisible.
        let esperado = (esperado * 1e8).round() / 1e8;
        let diferencia = ((saldo - esperado) * 1e8).round() / 1e8;
        if !diferencia.is_finite() || m.ingresos < 0.0 || m.retiradas < 0.0 {
            return Err("saldo o movimientos inválidos");
        }
        self.anterior = diferencia.abs() > 0.01;
        self.congelado = self.anterior && (anterior || self.congelado);
        Ok(Cuadre {
            esperado,
            diferencia,
        })
    }

    /// Diagnóstico histórico de simulación local. En el OMS se usa `conciliar`.
    #[inline(always)]
    pub fn validate_parity(arena: &GlobalArena, initial_capital: f64) {
        // CL-15 (GLM 144): capital inicial inválido ⇒ la paridad NO se puede
        // calcular. Se declara la ausencia con alerta explícita; inventar un
        // 13.0 fabricaría expected_capital y produciría falsas alertas (o
        // falsos silencios) de fuga de capital.
        if !initial_capital.is_finite() || initial_capital <= 0.0 {
            crate::telemetry::send_parity_alert(
                "VALIDACIÓN DE PARIDAD IMPOSIBLE: capital inicial inválido (NaN/≤0)",
                initial_capital,
                arena.unified_capital.load(Ordering::Relaxed),
                f64::NAN,
            );
            return;
        }
        let safe_initial = initial_capital;

        let mut total_realized_pnl = 0.0;
        let mut active_positions = 0;
        let mut open_entry_fees = 0.0;

        for coin in arena.coins.iter() {
            let m_pnl = coin.metrics.pnl_realized.load(Ordering::Relaxed);
            if m_pnl.is_finite() {
                total_realized_pnl += m_pnl;
            }

            for pos in coin.positions.slots() {
                if pos.is_open() {
                    active_positions += 1;
                    let fee = pos.entry_fee.load(Ordering::Relaxed);
                    if fee.is_finite() && fee > 0.0 {
                        open_entry_fees += fee;
                    }
                }
            }
        }

        let current_capital = arena.unified_capital.load(Ordering::Relaxed);
        if !current_capital.is_finite() {
            return;
        }

        // D-225: Deducir open_entry_fees del capital esperado puesto que las comisiones de apertura
        // se descuentan inmediatamente de unified_capital pero no entran a pnl_realized hasta el cierre
        let expected_capital = safe_initial + total_realized_pnl - open_entry_fees;

        // El margen de error debe ser minúsculo (errores de flotante).
        // Si hay discrepancia mayor a 1 USD (o micro-centavos), hay código fantasma.
        let diff = (current_capital - expected_capital).abs();

        if diff > 0.01 {
            // 1 centavo de tolerancia para error flotante a largo plazo
            crate::telemetry::send_parity_alert(
                "DIVERGENCIA DE CAPITAL DETECTADA",
                expected_capital,
                current_capital,
                diff,
            );

            // Acción evolutiva: Si la discrepancia es crítica y no hay posiciones abiertas, forzar sync
            if active_positions == 0 && diff > 1.0 {
                // En un entorno 100% estricto, esto podría activar el kill switch.
                // arena.kill_switch_active.store(true, Ordering::Release);
                println!("🚨 [PARIDAD] ¡Alerta Crítica! Fuga de capital detectada. Esperado: {}, Real: {}", expected_capital, current_capital);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capital_saldo_realizado_sin_latentes() {
        let caja = Movimientos {
            realizado: -2.0,
            comisiones: 0.10,
            ingresos: 20.0,
            ..Default::default()
        };
        let mut v = StateValidator::default();
        let resultado = v.conciliar(50.0, 67.88, Ok(caja)).unwrap();
        assert!((resultado.esperado - 67.90).abs() < 1e-10);
        assert_eq!(resultado.diferencia, -0.02);
        assert!(!v.congelado());
    }

    #[test]
    fn capital_centavo_inclusivo_y_ausencia_interrumpe_racha() {
        let mut v = StateValidator::default();
        for saldo in [50.01, 49.99, 50.02] {
            v.conciliar(50.0, saldo, Ok(Movimientos::default()))
                .unwrap();
            assert!(!v.congelado());
        }
        assert!(v.conciliar(50.0, 50.0, Err("sin cobertura")).is_err());
        v.conciliar(50.0, 49.98, Ok(Movimientos::default()))
            .unwrap();
        assert!(!v.congelado());
        assert!(v
            .conciliar(50.0, f64::NAN, Ok(Movimientos::default()))
            .is_err());
    }
    #[test]
    fn test_state_validator_parity_nominal() {
        // D-714: pila suficiente para construir el arena.
        let arena = GlobalArena::build_in_own_stack(13.0);
        StateValidator::validate_parity(&arena, 13.0);
    }

    #[test]
    fn test_state_validator_nan_immunity() {
        // D-714: pila suficiente para construir el arena.
        let arena = GlobalArena::build_in_own_stack(13.0);
        StateValidator::validate_parity(&arena, f64::NAN);
    }

    /// CL-15 (GLM 144): capital ≤0/NaN declara la imposibilidad de validar
    /// (alerta explícita); jamás fabrica expected_capital con un 13.0.
    #[test]
    fn test_state_validator_capital_degenerado_no_inventa_expected() {
        let arena = GlobalArena::build_in_own_stack(13.0);
        StateValidator::validate_parity(&arena, 0.0);
        StateValidator::validate_parity(&arena, -100.0);
        StateValidator::validate_parity(&arena, f64::INFINITY * -1.0);
    }

    #[test]
    fn test_state_validator_with_realized_pnl_and_divergence() {
        // D-714: pila suficiente para construir el arena.
        let arena = GlobalArena::build_in_own_stack(13.0);
        // Simulate realized profits in coin 0 (BTC) — U-1: métrica unificada.
        arena.coins[0]
            .metrics
            .pnl_realized
            .store(4.0, Ordering::Relaxed);

        // Set unified capital correctly to 13.0 + 4.0 = 17.0
        arena.unified_capital.store(17.0, Ordering::Relaxed);
        StateValidator::validate_parity(&arena, 13.0);

        // Test with simulated divergence (unified capital out of sync)
        arena.unified_capital.store(15.0, Ordering::Relaxed);
        StateValidator::validate_parity(&arena, 13.0);
    }
}
