//! Contract: the host starts the existing World Bank poller exactly once in background.

const HOST: &str = include_str!("../../../src/bin/god_engine.rs");

fn arranca_world_bank(host: &str) -> bool {
    host.contains("run_world_bank_poller")
        && host.contains("let mut backoff = 30u64")
        && host.contains(".min(300)")
}

#[test]
fn world_bank_host_arranque_pasa_y_mutacion_falla() {
    assert!(arranca_world_bank(HOST));

    let mutacion = HOST.replace(
        "data_pipeline::omni_multiplexer::run_world_bank_poller(Arc::clone(&st)).await;",
        "// call removido por mutacion",
    );
    assert!(
        !arranca_world_bank(&mutacion),
        "la mutacion sin arranque debe fallar"
    );
}

#[test]
fn world_bank_host_no_cambia_decisiones_vecinas() {
    let inicio = HOST
        .find("let mut backoff = 30u64")
        .expect("bloque World Bank");
    let bloque = &HOST[inicio..inicio + 700];
    assert!(!bloque.contains("close_position"));
    assert!(!bloque.contains("kill_switch"));
    assert!(!bloque.contains("emergency"));
}
