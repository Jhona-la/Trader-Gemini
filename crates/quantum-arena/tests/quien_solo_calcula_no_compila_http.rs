//! A5.4: riesgo, señales y estrategias no abren conexiones, así que no compilan el cliente HTTP ni su cifrado. Si
//! alguien se lo vuelve a poner, probar una línea de riesgo vuelve a costar el doble.
#[test]
fn el_cliente_http_solo_lo_compila_quien_lo_pide() {
    let lee = |c: &str| {
        let ruta = format!("{}/../{c}/Cargo.toml", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&ruta).unwrap_or_else(|e| panic!("{ruta}: {e}"))
    };
    for c in [
        "risk-engine",
        "signal-engine",
        "strategy-core",
        "feature-engine",
        "omniscient-registry",
        "telemetry-engine",
    ] {
        let m = lee(c);
        assert!(!m.contains("reqwest") && !m.contains("\"http\""), "{c}");
    }
    let m = lee("quantum-arena");
    let cliente = m.lines().find(|l| l.starts_with("reqwest")).unwrap();
    assert!(cliente.contains("optional = true"), "{cliente}");
    assert!(!m.contains("default ="), "http no se enciende solo");
}
