//! REG1 r2 / CL-89 (guarda 3): al rotar el universo (`update_dynamic_universe`)
//! sin subir `OmniscientRegistry::generation()`, `GodEngineCore::process_tick_dual`
//! invalida `RegCoinCache.simbolo` mediante `symbol_registry::generacion()` y
//! escribe el simbolo nuevo sin contaminar el anterior.
//! Binario propio: universo y registro son globales.
use god_engine_core::GodEngineCore;
use quantum_arena::{GlobalArena, symbol_registry, symbols};

#[test]
fn reg1_god_engine_core_invalida_cache_simbolo_al_rotar_universo() {
    symbols::update_dynamic_universe(vec!["BTCUSDT".into(), "ETHUSDT".into()]);
    symbol_registry::update_registry(vec![
        symbol_registry::get_official_binance_spec("BTCUSDT"),
        symbol_registry::get_official_binance_spec("ETHUSDT"),
    ]);

    let arena = GlobalArena::build_in_own_stack(100.0);
    let mut core = GodEngineCore::new(arena.clone());
    core.swing_nn = None;

    // Materializar ambos ambitos "{sym}_*" antes de rotar: dos ticks en slot 0
    // (BTCUSDT) y dos en slot 1 (ETHUSDT).
    let _ = core.process_tick_dual(0, 100.0, 100.02, 5.0, 5.0, 10_000, &[0.0; 54], true, false);
    let _ = core.process_tick_dual(0, 101.0, 101.02, 5.0, 5.0, 11_000, &[0.0; 54], true, false);
    let _ = core.process_tick_dual(1, 200.0, 200.02, 5.0, 5.0, 12_000, &[0.0; 54], true, false);
    let _ = core.process_tick_dual(1, 201.0, 201.02, 5.0, 5.0, 13_000, &[0.0; 54], true, false);
    assert_eq!(
        arena.registry.get_scoped_strict("BTCUSDT", "mid_price"),
        Some((101.0_f64 + 101.02) / 2.0)
    );
    assert_eq!(
        arena.registry.get_scoped_strict("ETHUSDT", "mid_price"),
        Some((201.0_f64 + 201.02) / 2.0)
    );

    // Las claves del simbolo entrante ya existen: generation() del registro no cambia.
    let reg_gen_antes = arena.registry.generation();
    let sym_gen_antes = symbol_registry::generacion();
    symbols::update_dynamic_universe(vec!["ETHUSDT".into(), "BTCUSDT".into()]);
    symbol_registry::update_registry(vec![
        symbol_registry::get_official_binance_spec("ETHUSDT"),
        symbol_registry::get_official_binance_spec("BTCUSDT"),
    ]);
    assert!(symbol_registry::generacion() > sym_gen_antes);

    // Dos ticks nuevos en slot 0 (ahora ETHUSDT): la generacion del registro no
    // sube por "ETHUSDT_mid_price", pero sym_gen invalida el handle viejo.
    let _ = core.process_tick_dual(0, 300.0, 300.02, 5.0, 5.0, 14_000, &[0.0; 54], true, false);
    let _ = core.process_tick_dual(0, 302.0, 302.02, 5.0, 5.0, 15_000, &[0.0; 54], true, false);
    assert_eq!(arena.registry.generation(), reg_gen_antes);
    assert_eq!(
        arena.registry.get_scoped_strict("ETHUSDT", "mid_price"),
        Some((302.0_f64 + 302.02) / 2.0)
    );
    assert_eq!(
        arena.registry.get_scoped_strict("BTCUSDT", "mid_price"),
        Some((101.0_f64 + 101.02) / 2.0)
    );
    assert_eq!(
        arena.registry.get_for_coin_strict(0, "mid_price"),
        Some((302.0_f64 + 302.02) / 2.0)
    );
    assert_eq!(
        arena.registry.get_value_fast("mid_price"),
        Some((302.0_f64 + 302.02) / 2.0)
    );
}
