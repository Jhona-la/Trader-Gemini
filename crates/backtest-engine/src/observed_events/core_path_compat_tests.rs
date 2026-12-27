use super::{CorePath, EnginePath, TraceCall, config, instruments, macros, micro, quote};
use quantum_arena::{feed_health, symbol_registry};
use std::sync::{Arc, atomic::Ordering};

#[test]
fn core_path_check_reads_all_positions_at_each_checkpoint() {
    let _entorno = crate::entorno_replay::observado();
    let mut contract = config();
    let second_symbol = "ETHUSDT";
    contract.universe.push(second_symbol.into());
    let mut specs = instruments();
    let mut second_spec = specs[0].clone();
    second_spec.symbol = second_symbol.into();
    specs.push(second_spec);

    let mut path = CorePath::new(&contract, specs.clone(), micro).unwrap();
    assert_eq!(path.check().unwrap_err().to_string(), "core sin epoca");
    let epoch = 0;
    path.reset_epoch(epoch).unwrap();
    path.check().unwrap();

    let target_coin = symbol_registry::try_index(&contract.target).unwrap();
    let other_coin = symbol_registry::try_index(second_symbol).unwrap();
    assert_ne!(target_coin, other_coin);
    let arena = Arc::clone(&path.core().unwrap().arena);
    let target_slots = arena.coins[target_coin].positions.slots();
    let other_slots = arena.coins[other_coin].positions.slots();
    let target_position = target_slots[0];
    let other_position = other_slots.last().unwrap();

    let quote = quote();
    let call = TraceCall {
        symbol: contract.target.clone(),
        epoch,
        available_ms: contract.parameters.stride_ms,
        ingest_seq: 1,
        current_price: quote.mid(),
        quote,
        trade_qty: 0.0,
        is_trade: false,
        maker: false,
    };
    let omni = super::macro_asof(&macros(), 0).unwrap();
    let open = |position: &quantum_arena::position::Position| {
        position.open(
            true,
            call.current_price,
            specs[0].min_qty,
            specs[0].min_notional,
            call.available_ms,
            call.quote.ask,
            call.quote.bid,
        );
        assert!(position.is_open());
    };
    let guard_error = "capital/posiciones/bloqueo de replay alterados";

    open(other_position);
    assert_eq!(path.check().unwrap_err().to_string(), guard_error);
    let before = path.core().unwrap().feature_engines[target_coin].tick_count;
    assert_eq!(
        path.call(&call, &omni).unwrap_err().to_string(),
        guard_error
    );
    assert_eq!(
        path.core().unwrap().feature_engines[target_coin].tick_count,
        before
    );
    assert_eq!(
        path.reset_epoch(epoch + 1).unwrap_err().to_string(),
        guard_error
    );
    assert!(Arc::ptr_eq(&arena, &path.core().unwrap().arena));

    open(target_position);
    other_position.close();
    assert_eq!(path.check().unwrap_err().to_string(), guard_error);
    target_position.close();
    path.check().unwrap();
    path.call(&call, &omni).unwrap();
    assert_eq!(
        path.core().unwrap().feature_engines[target_coin].tick_count,
        before + 1
    );

    arena.unified_capital.store(
        contract.parameters.capital + specs[0].min_notional,
        Ordering::Relaxed,
    );
    assert_eq!(path.check().unwrap_err().to_string(), guard_error);
    arena
        .unified_capital
        .store(contract.parameters.capital, Ordering::Relaxed);
    arena.kill_switch_active.store(true, Ordering::Relaxed);
    assert_eq!(path.check().unwrap_err().to_string(), guard_error);
    arena.kill_switch_active.store(false, Ordering::Relaxed);
    feed_health::clear();
    let observed = path.check().unwrap_err();
    feed_health::stall();
    assert_eq!(observed.to_string(), guard_error);
    path.check().unwrap();

    CorePath::new(&contract, specs, micro).unwrap();
    assert_eq!(path.check().unwrap_err().to_string(), "universo cambio");
}
