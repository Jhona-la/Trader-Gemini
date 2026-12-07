use god_engine_core::KitaevQuantumDoubleReader;
use strategy_core::QuantumStrategy;

#[test]
fn kitaev_quantum_double_registry_mutation_stays_off() {
    let reader = KitaevQuantumDoubleReader::default();
    assert_eq!(reader.evaluate_for_coin(0, "BTCUSDT"), 0.0);
    assert!(!reader.is_operable_for_coin(0, "BTCUSDT"));

    let source = include_str!("../src/lib.rs");
    assert!(source.contains("const KITAEV_QUANTUM_DOUBLE_OPERABLE: bool = false"));
    assert!(source.contains("crate::KitaevQuantumDoubleReader::default()"));
}
