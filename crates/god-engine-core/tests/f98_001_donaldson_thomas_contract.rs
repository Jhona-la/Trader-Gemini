use god_engine_core::DonaldsonThomasQuantumReader;
use strategy_core::QuantumStrategy;

#[test]
fn donaldson_thomas_registry_mutation_stays_off() {
    let reader = DonaldsonThomasQuantumReader::default();
    assert_eq!(reader.evaluate_for_coin(0, "BTCUSDT"), 0.0);
    assert!(!reader.is_operable_for_coin(0, "BTCUSDT"));

    let source = include_str!("../src/lib.rs");
    assert!(source.contains("const DONALDSON_THOMAS_QUANTUM_OPERABLE: bool = false"));
    assert!(source.contains("crate::DonaldsonThomasQuantumReader::default()"));
}
