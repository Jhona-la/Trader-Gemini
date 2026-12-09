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
        .find("if !darwin_approved_ignicion.load(Ordering::Relaxed) {")
        .expect("falta la guarda de reevaluación tras el refresh OMS");
    let llamada = ventana
        .find("construir_evidencia_ignicion(")
        .expect("la reevaluación debe reutilizar la evidencia de ignición");
    let veredicto = ventana
        .find("aprueba_darwin()")
        .expect("la reevaluación debe llamar aprueba_darwin");
    let aprobado = ventana
        .find("VeredictoDarwin::Aprobado =>")
        .expect("falta rama Aprobado en reevaluación");
    let log = ventana
        .find("[IGNICIÓN] reevaluación tras el OMS")
        .expect("falta el log [IGNICIÓN] de reevaluación tras el OMS");
    let escritura = ventana
        .find("darwin_approved_ignicion.store(true,")
        .expect("la reevaluación debe escribir darwin_approved_ignicion");
    let rechazado = ventana
        .find("VeredictoDarwin::Rechazado(razon) =>")
        .expect("falta rama Rechazado en reevaluación");
    assert!(
        reevaluacion < llamada
            && llamada < veredicto
            && veredicto < aprobado
            && aprobado < log
            && log < escritura
            && escritura < rechazado
    );
    assert_eq!(
        ventana
            .matches("darwin_approved_ignicion.store(true,")
            .count(),
        1,
        "sólo la rama Aprobado puede aprobar en la reevaluación"
    );
    assert!(
        ventana.contains("oms_reconciled_ignicion.load(Ordering::Relaxed)"),
        "la reevaluación debe leer el oms_reconciled ya reconciliado"
    );

    // Sin bypass en la reevaluación ni escritores extra en el host.
    assert!(
        !ventana.contains("TG_IGNICION_SIN_DARWIN"),
        "la reevaluación no debe usar el bypass TG_IGNICION_SIN_DARWIN"
    );
    assert_eq!(
        h.matches(r#"std::env::var("TG_IGNICION_SIN_DARWIN")"#)
            .count(),
        1,
        "sólo una lectura del bypass TG_IGNICION_SIN_DARWIN"
    );
    let bypass_inicial = h
        .find(r#"std::env::var("TG_IGNICION_SIN_DARWIN")"#)
        .expect("bypass inicial");
    assert!(
        bypass_inicial < refresh,
        "el bypass queda en la evaluación inicial"
    );
    assert_eq!(h.matches("Arc::clone(&darwin_approved)").count(), 2);
    assert_eq!(h.matches("darwin_approved.store(true,").count(), 2);
    assert_eq!(h.matches("darwin_approved_ignicion.store(true,").count(), 1);
    assert!(!h[bucle..].contains("darwin_approved"));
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
    assert!(cuerpo.contains("klines_warmup_por_simbolo: klines"));
    assert!(cuerpo.contains("epochs_entrenamiento_efectivas: entrenamiento"));
    assert!(cuerpo.contains("metrica_entrenamiento: entrenamiento.map(|r| r.metrica)"));
    assert!(cuerpo.contains("oms_reconciled: oms_ok"));
    assert!(
        h.contains("evidencia.aprueba_darwin()"),
        "evaluación inicial"
    );
    assert!(h.contains("evidencia_oms.aprueba_darwin()"), "reevaluación");
}
