use god_engine_core::ChromodynamicGaugeSu3Reader;
use strategy_core::QuantumStrategy;

#[test]
fn chromodynamic_gauge_su3_registry_mutation_stays_off() {
    let reader = ChromodynamicGaugeSu3Reader::default();
    assert_eq!(reader.evaluate_for_coin(0, "BTCUSDT"), 0.0);
    assert!(!reader.is_operable_for_coin(0, "BTCUSDT"));

    let source = include_str!("../src/lib.rs");
    assert!(source.contains("const CHROMODYNAMIC_GAUGE_SU3_OPERABLE: bool = false"));
    assert!(source.contains("crate::ChromodynamicGaugeSu3Reader::default()"));
}
