//! T-3 (pedido 20261111-1540, integrador) — decisión del lazo de latencia del
//! host como función pura, SIN cambiar su conducta.
//!
//! El lazo vivía en línea en `src/bin/god_engine.rs` (FASE 23) y ninguna
//! prueba lo ejecutaba (Qoder K-6). `edad_feed::decidir_freno_latencia` lo
//! reproduce; `regla_de_main` es la copia literal del código de `main`
//! `e090a6fd6` (god_engine.rs:4643-4663) para comparar en barrido.

use data_ingest::edad_feed::{decidir_freno_latencia, DecisionFrenoLatencia, RACHA_KILL_SWITCH};

const HOST: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../src/bin/god_engine.rs"
));

/// Copia del lazo en línea de main (`consecutive_slow_ticks` como i64).
/// Devuelve (latency_panic, racha, aviso KILL_SWITCH, aviso LATENCY_PANIC).
fn regla_de_main(
    event_time: i64,
    latency_ms: i64,
    panic_threshold: i64,
    racha: i64,
) -> (bool, i64, bool, bool) {
    let mut consecutive_slow_ticks = racha;
    let mut latency_panic = false;
    let mut aviso_ks = false;
    let mut aviso_lp = false;
    if event_time > 0 && latency_ms > panic_threshold {
        consecutive_slow_ticks += 1;
    } else if event_time > 0 {
        consecutive_slow_ticks = 0;
    }
    if consecutive_slow_ticks >= 10 {
        latency_panic = true;
        if consecutive_slow_ticks == 10 {
            aviso_ks = true;
        }
    }
    if event_time > 0 && latency_ms > panic_threshold {
        latency_panic = true;
        aviso_lp = true;
    }
    (latency_panic, consecutive_slow_ticks, aviso_ks, aviso_lp)
}

/// Umbral vivo del genoma activo de la Demo (6945,58 truncado como en el host).
const UMBRAL: i64 = 6_945;

#[test]
fn t3_con_latencia_real_alta_veta() {
    let d = decidir_freno_latencia(true, Some(12_000), UMBRAL, 0);
    assert!(d.vetar_entradas, "un dato de 12 s no abre posiciones");
    assert!(d.evento_lento);
    assert_eq!(d.racha, 1);
    assert!(
        !d.armar_kill_switch,
        "un solo evento no arma el kill-switch"
    );
    // Un ms por encima del umbral ya veta; el umbral exacto no (estricto).
    assert!(decidir_freno_latencia(true, Some(UMBRAL + 1), UMBRAL, 0).vetar_entradas);
    assert!(!decidir_freno_latencia(true, Some(UMBRAL), UMBRAL, 0).vetar_entradas);
}

#[test]
fn t3_con_latencia_sana_no_veta() {
    for edad in [-500_i64, 0, 150, 240, 1_000, UMBRAL] {
        let d = decidir_freno_latencia(true, Some(edad), UMBRAL, 0);
        assert_eq!(
            d,
            DecisionFrenoLatencia {
                vetar_entradas: false,
                racha: 0,
                armar_kill_switch: false,
                evento_lento: false
            },
            "edad {edad} ms"
        );
    }
}

#[test]
fn t3_la_racha_de_diez_arma_el_kill_switch_una_vez() {
    let mut racha = 0;
    for i in 1..=12_u32 {
        let d = decidir_freno_latencia(true, Some(9_000), UMBRAL, racha);
        racha = d.racha;
        assert_eq!(racha, i);
        assert!(d.vetar_entradas);
        assert_eq!(d.armar_kill_switch, i == RACHA_KILL_SWITCH, "evento {i}");
    }
}

#[test]
fn t3_el_rearme_queda_como_hoy() {
    // Racha armada (12 eventos lentos).
    let racha = 12;
    // Un evento SIN sello (event_time = 0) no rearma: la racha sigue y,
    // como está por encima de 10, ese evento también veta (igual que main).
    let sin_sello = decidir_freno_latencia(false, Some(0), UMBRAL, racha);
    assert_eq!(sin_sello.racha, 12);
    assert!(sin_sello.vetar_entradas);
    assert!(!sin_sello.evento_lento);
    // Sin sello con la racha exactamente en 10: main repetía el aviso
    // KILL_SWITCH (con su tope por tiempo). Se conserva.
    assert!(decidir_freno_latencia(false, Some(0), UMBRAL, 10).armar_kill_switch);
    // El primer evento con sello y edad sana rearma de golpe: racha 0, sin veto.
    let sano = decidir_freno_latencia(true, Some(200), UMBRAL, racha);
    assert_eq!(sano.racha, 0);
    assert!(!sano.vetar_entradas);
    // Y vuelve a contar desde 1.
    assert_eq!(
        decidir_freno_latencia(true, Some(8_000), UMBRAL, sano.racha).racha,
        1
    );
}

#[test]
fn t3_la_cola_local_veta_por_edad_total() {
    use data_ingest::edad_feed::EdadEvento;
    use std::time::Duration;
    let edad = EdadEvento::medir(1_000, 8_100, Duration::from_millis(7_000));
    assert_eq!(edad.red_reloj_ms, 100);
    assert!(decidir_freno_latencia(true, Some(edad.total_ms), UMBRAL, 0).vetar_entradas);
}

#[test]
fn t3_barrido_identico_a_la_regla_de_main() {
    let umbrales = [0_i64, 50, 3_141, UMBRAL, 10_000];
    let edades = [
        i64::MIN,
        -10_000,
        -1,
        0,
        1,
        49,
        50,
        51,
        3_141,
        3_142,
        6_945,
        6_946,
        9_999,
        10_001,
        i64::MAX,
    ];
    let rachas = [0_u32, 1, 8, 9, 10, 11, 1_000];
    for &u in &umbrales {
        for &e in &edades {
            for &r in &rachas {
                for &con_sello in &[false, true] {
                    let event_time = if con_sello { 1_794_000_000_000 } else { 0 };
                    let (panic, racha, ks, lp) = regla_de_main(event_time, e, u, i64::from(r));
                    let d = decidir_freno_latencia(con_sello, Some(e), u, r);
                    let caso = format!("umbral {u}, edad {e}, racha {r}, sello {con_sello}");
                    assert_eq!(d.vetar_entradas, panic, "veto: {caso}");
                    assert_eq!(i64::from(d.racha), racha, "racha: {caso}");
                    assert_eq!(d.armar_kill_switch, ks, "kill-switch: {caso}");
                    assert_eq!(d.evento_lento, lp, "aviso: {caso}");
                }
            }
        }
    }
}

#[test]
fn t3_la_racha_satura_en_vez_de_desbordar() {
    let d = decidir_freno_latencia(true, Some(9_000), UMBRAL, u32::MAX);
    assert_eq!(d.racha, u32::MAX);
    assert!(d.vetar_entradas);
    assert!(!d.armar_kill_switch);
}

#[test]
fn t3_el_host_usa_la_funcion_pura() {
    let h: String = HOST
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<String>()
        .split_whitespace()
        .collect();
    assert!(
        h.contains("letfreno=data_ingest::edad_feed::decidir_freno_latencia(event_time>0,edad_para_freno,panic_threshold,consecutive_slow_ticks,);consecutive_slow_ticks=freno.racha;latency_panic|=freno.vetar_entradas;"),
        "el lazo del host debe decidir con decidir_freno_latencia"
    );
    assert!(h.contains("iffreno.armar_kill_switch{"));
    assert!(h.contains("iffreno.evento_lento{"));
    assert!(
        !h.contains("consecutive_slow_ticks+=1"),
        "la regla en línea vieja no debe quedar duplicada"
    );
}
