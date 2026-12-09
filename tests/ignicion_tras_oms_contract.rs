//! IGN-01: la ignición Darwin se reevalúa tras el primer
//! `oms_session.refresh(&arena_real)` del arranque. Antes el veredicto se
//! construía con `oms_reconciled=false` (el snapshot conjunto aún no había
//! corrido) y en cuenta viva siempre rechazaba con `oms_no_reconciliado`.
//!
//! Prueba por anclas de texto sobre `src/bin/god_engine.rs` (mismo patrón
//! que `tests/demo_day_loss_contract.rs`): la reevaluación existe, está
//! después del primer refresh y antes del bucle principal, usa la MISMA
//! política (`construir_evidencia_ignicion` + `aprueba_darwin`, mínimo 500)
//! y NO usa el bypass `TG_IGNICION_SIN_DARWIN` (sólo la evaluación inicial
//! lo conserva, auditable).

const GOD_ENGINE: &str = include_str!("../src/bin/god_engine.rs");

fn fuente() -> String {
    GOD_ENGINE.replace("\r\n", "\n")
}

#[test]
fn ignicion_01_reevaluacion_tras_el_primer_refresh_oms() {
    let h = fuente();
    let refresh = h
        .find("oms_session.refresh(&arena_real)")
        .expect("falta el primer oms_session.refresh(&arena_real) del arranque");
    let bucle = h
        .find("while let Ok(mensaje_ws) = rx_events.recv()")
        .expect("falta el bucle principal de eventos");
    assert!(refresh < bucle, "el refresh OMS precede al bucle principal");

    // La reevaluación: después del refresh y antes del bucle principal.
    let ventana = &h[refresh..bucle];
    let reevaluacion = ventana
        .find("darwin_approved_ignicion.load(Ordering::Relaxed)")
        .expect("falta la guarda de reevaluación tras el refresh OMS");
    let llamada = ventana
        .find("construir_evidencia_ignicion(")
        .expect("la reevaluación debe reutilizar la evidencia de ignición");
    let veredicto = ventana
        .find("aprueba_darwin()")
        .expect("la reevaluación debe llamar aprueba_darwin");
    let log = ventana
        .find("[IGNICIÓN] reevaluación tras el OMS")
        .expect("falta el log [IGNICIÓN] de reevaluación tras el OMS");
    assert!(reevaluacion < llamada && llamada < veredicto && veredicto < log);
    assert!(
        ventana.contains("oms_reconciled_ignicion.load(Ordering::Relaxed)"),
        "la reevaluación debe leer el oms_reconciled ya reconciliado"
    );

    // Sin bypass en la reevaluación: TG_IGNICION_SIN_DARWIN sólo puede
    // aparecer en la evaluación inicial (antes del refresh).
    assert!(
        !ventana.contains("TG_IGNICION_SIN_DARWIN"),
        "la reevaluación no debe usar el bypass TG_IGNICION_SIN_DARWIN"
    );
    let bypass_inicial = h.find("TG_IGNICION_SIN_DARWIN").expect("bypass inicial");
    assert!(bypass_inicial < refresh, "el bypass queda en la evaluación inicial");
}

#[test]
fn ignicion_01_politica_y_minimo_intactos() {
    let h = fuente();
    // La construcción de la evidencia es una sola función reutilizable.
    assert_eq!(
        h.matches("fn construir_evidencia_ignicion(").count(),
        1,
        "una sola función construye la evidencia de ignición"
    );
    // Dos llamadas: la evaluación inicial y la reevaluación tras el OMS.
    assert_eq!(
        h.matches("construir_evidencia_ignicion(").count(),
        3,
        "definición + evaluación inicial + reevaluación tras el OMS"
    );
    // Mismo mínimo 500 y misma política aprueba_darwin en la función única.
    let ini = h.find("fn construir_evidencia_ignicion(").expect("función");
    let fin = h[ini..].find("\n    }\n").map(|i| ini + i).expect("cierre");
    let cuerpo = &h[ini..fin];
    assert!(cuerpo.contains("minimo_klines_por_simbolo: 500"));
    assert!(h.contains("evidencia.aprueba_darwin()"), "evaluación inicial");
    assert!(h.contains("evidencia_oms.aprueba_darwin()"), "reevaluación");
}
