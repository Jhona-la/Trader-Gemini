//! El proyecto pregunta los nombres al sistema. `hickory` (antes `trust-dns`) abre un puerto a toda la red en cada consulta, y
//! con cada programa nuevo Windows saca la ventana del cortafuegos.

#[test]
fn nadie_lleva_su_propio_dns() {
    let lock = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock");
    let lock = std::fs::read_to_string(lock).unwrap();
    for caja in ["hickory-resolver", "trust-dns-resolver"] {
        assert!(
            !lock.contains(&format!("name = \"{caja}\"")),
            "vuelve {caja}"
        );
    }
}
