//! D148 — CONTRATO DE IGUALDAD BIT A BIT DEL CAMINO CALIENTE (risk-engine)
//!
//! El parche D148 (caché caliente del `OmniscientRegistry`, pre-escaneo de
//! `dependency_exposure`, `allow_trade_with_headroom`, salida temprana de
//! `en_fase_de_sonda` y cuantil D3 memoizado) promete no cambiar NI UN
//! RESULTADO. Estas pruebas fijan:
//!
//! 1. Determinismo bit a bit de `evaluate_quantum_order` sobre una matriz de
//!    entradas (largos/cortos, con y sin objetivos, duraciones, capitales y
//!    monedas con y sin spec): dos evaluaciones consecutivas deben dar los
//!    mismos bits en todos los campos f64.
//! 2. Coherencia de la caché caliente del registro: ausencia confirmada ->
//!    inserción visible, escritura sobre entrada cacheada visible, y
//!    aislamiento por moneda.
//! 3. Frontera de la salida temprana de sonda: `trade_count >= 50` sale sin
//!    consultar el registro y sigue devolviendo `false`.
//!
//! Modo volcado (comparación base vs candidato): con `D148_DUMP=1` el test
//! imprime una línea `CASO|huella` por evaluación; la misma prueba corrida
//! sobre la base 76ba812 y sobre el candidato debe producir salidas
//! idénticas salvo los contadores internos del registro (no se imprimen).

use quantum_arena::GlobalArena;
use risk_engine::{sonda::en_fase_de_sonda, RiskEngine, ValidatedOrder};
use signal_engine::{SignalIntent, SignalType};
use std::sync::atomic::Ordering::Relaxed;

fn fixture(capital: f64) -> (std::sync::Arc<GlobalArena>, SignalIntent) {
    static REGISTRY: std::sync::Once = std::sync::Once::new();
    REGISTRY.call_once(|| {
        std::env::set_var("TG_GENOME_ENV", "backtest");
        quantum_arena::symbol_registry::update_registry(vec![
            quantum_arena::symbol_registry::SymbolSpec {
                symbol: "BTCUSDT".into(),
                step_size: 0.001,
                tick_size: 0.01,
                min_qty: 0.001,
                min_notional: 5.0,
                max_leverage: 20,
                maker_fee: 0.0002,
                taker_fee: 0.0004,
                is_shadow: false,
            },
        ]);
    });
    let arena = GlobalArena::build_in_own_stack(capital);
    arena.coins[0].current_price.store(100.0, Relaxed);
    arena.coins[0].current_atr.store(1.0, Relaxed);
    arena.coins[0].hurst_exponent.store(0.5, Relaxed);
    arena.coins[0].metrics.trade_count.store(100, Relaxed);
    arena.coins[0].metrics.profit_factor.store(2.5, Relaxed);
    arena.coins[0].metrics.win_rate.store(0.70, Relaxed);
    arena.coins[0].metrics.gross_wins.store(250.0, Relaxed);
    arena.coins[0].metrics.gross_losses.store(100.0, Relaxed);
    arena.coins[0].metrics.kelly_fraction.store(0.15, Relaxed);
    arena.config.latency_penalty_ms.store(0.0, Relaxed);
    arena.config.live_taker_fee.store(0.0004, Relaxed);
    arena.config.base_slippage_floor.store(0.00001, Relaxed);
    arena
        .config
        .global_max_drawdown
        .store(0.6315968501359614, Relaxed);
    arena.config.kelly_clamp_min.store(0.01, Relaxed);
    arena.config.kelly_clamp_max.store(0.25, Relaxed);
    let intent = SignalIntent {
        signal: SignalType::Long,
        confidence: 0.85,
        expected_duration_ms: 60_000,
        tp_price_target: 103.0,
        sl_price_target: 98.5,
        ..SignalIntent::default()
    };
    (arena, intent)
}

/// Huella bit a bit de la decisión: señal + todos los f64 por `to_bits()`.
fn huella(o: &ValidatedOrder) -> String {
    format!(
        "{:?}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}|{}",
        o.signal,
        o.volume_usd.to_bits(),
        o.leverage.to_bits(),
        o.tp_target.to_bits(),
        o.sl_target.to_bits(),
        o.fee_buffer_multiplier.to_bits(),
        o.tau_ms.to_bits(),
        o.maker_only as u8,
    )
}

fn matriz() -> Vec<(usize, SignalIntent)> {
    let base = SignalIntent {
        signal: SignalType::Long,
        confidence: 0.85,
        expected_duration_ms: 60_000,
        tp_price_target: 103.0,
        sl_price_target: 98.5,
        ..SignalIntent::default()
    };
    let mut casos = vec![
        (0usize, base),
        (
            0,
            SignalIntent {
                signal: SignalType::Short,
                confidence: 0.90,
                expected_duration_ms: 30_000,
                tp_price_target: 95.0,
                sl_price_target: 105.0,
                ..SignalIntent::default()
            },
        ),
        (
            0,
            SignalIntent {
                confidence: 0.40,
                expected_duration_ms: 0,
                tp_price_target: 0.0,
                sl_price_target: 0.0,
                ..base
            },
        ),
        (
            0,
            SignalIntent {
                confidence: 0.05,
                ..base
            },
        ),
        (0, SignalIntent::flat()),
        // Moneda sin spec en el symbol_registry: camino de rechazo.
        (7, base),
    ];
    // Duraciones extremas y horizontes largos sobre la misma base.
    for dur in [1u64, 3_600_000, u64::MAX / 4] {
        casos.push((
            0,
            SignalIntent {
                expected_duration_ms: dur,
                ..base
            },
        ));
    }
    casos
}

#[test]
fn d148_hotpath_salida_bit_identica_y_determinista() {
    let dump = std::env::var_os("D148_DUMP").is_some();
    for capital in [13.0f64, 100.0] {
        let (arena, _intent_base) = fixture(capital);
        let mut engine = RiskEngine::new(capital);
        for (idx, (coin_id, intent)) in matriz().into_iter().enumerate() {
            // Calentamiento: la caché caliente y las ramas se asientan.
            for _ in 0..8 {
                let _ = engine.evaluate_quantum_order(coin_id, &intent, &arena);
            }
            let a = engine.evaluate_quantum_order(coin_id, &intent, &arena);
            let b = engine.evaluate_quantum_order(coin_id, &intent, &arena);
            assert_eq!(
                huella(&a),
                huella(&b),
                "capital={capital} caso={idx} coin={coin_id}: dos evaluaciones consecutivas difieren"
            );
            if dump {
                println!("CASO|{capital}|{idx}|{}|{}", coin_id, huella(&a));
            }
        }
    }
    // Oráculo estructural del caso canónico (idéntico al de fase3):
    // Long admitido con volumen positivo en capital 13.
    let (arena, intent) = fixture(13.0);
    let mut engine = RiskEngine::new(13.0);
    let out = engine.evaluate_quantum_order(0, &intent, &arena);
    assert_eq!(out.signal, SignalType::Long);
    assert!(out.volume_usd > 0.0);
}

#[test]
fn d148_registry_cachere_coherente_lectura_escritura() {
    let (arena, _intent) = fixture(13.0);
    let reg = &arena.registry;
    // Lectura de ausencia -> escritura -> lectura debe ver el valor nuevo.
    assert_eq!(reg.get_value_fast("d148_inexistente"), None);
    reg.set("d148_inexistente", 42.5);
    assert_eq!(reg.get_value_fast("d148_inexistente"), Some(42.5));
    assert_eq!(reg.get_value_or("d148_inexistente", -1.0), 42.5);
    // Reescritura sobre la misma clave: el Arc cacheado es el mismo objeto.
    reg.set("d148_inexistente", 43.5);
    assert_eq!(reg.get_value_fast("d148_inexistente"), Some(43.5));
    // Ámbito por moneda: coin-scoped no contamina el global ni otras monedas.
    assert_eq!(reg.get_for_coin_or(0, "d148_scoped", -1.0), -1.0);
    assert_eq!(reg.get_for_coin_or(1, "d148_scoped", -1.0), -1.0);
    reg.set_for_coin(0, "d148_scoped", 9.75);
    assert_eq!(reg.get_for_coin_or(0, "d148_scoped", -1.0), 9.75);
    assert_eq!(reg.get_for_coin_or(1, "d148_scoped", -1.0), -1.0);
    assert_eq!(reg.get_value_fast("d148_scoped"), None);
    // El camino estricto por moneda también pasa por la caché.
    assert_eq!(reg.get_for_coin_strict(0, "d148_scoped"), Some(9.75));
    assert_eq!(reg.get_for_coin_strict(1, "d148_scoped"), None);
}

#[test]
fn d148_sonda_salida_temprana_conteo_alto() {
    let (arena, _intent) = fixture(13.0);
    // Con 50+ cierres el techo (clamp [1,50]) ya está superado: la respuesta
    // es `false` y no depende del registro.
    for n in [50usize, 100, usize::MAX] {
        arena.coins[0].metrics.trade_count.store(n, Relaxed);
        assert!(!en_fase_de_sonda(&arena, 0), "trade_count={n}");
    }
    // Determinismo en la frontera baja (la SPRT decide; lo que importa es
    // que dos llamadas den lo mismo).
    arena.coins[0].metrics.trade_count.store(4, Relaxed);
    let a = en_fase_de_sonda(&arena, 0);
    let b = en_fase_de_sonda(&arena, 0);
    assert_eq!(a, b);
}
