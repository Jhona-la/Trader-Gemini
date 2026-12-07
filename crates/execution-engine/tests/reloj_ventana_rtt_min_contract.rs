//! Pedido 20261111-1540 (integrador) — la MEDIDA del freno de latencia.
//!
//! El host calcula `red+reloj = ahora_srv − E` con `ahora_srv = ancla +
//! monótono + corrección` (god_engine.rs, FASE 23). La corrección la publica
//! el sincronizador (`ntp::EstadoReloj`, una muestra cada 15 s). Con el Kalman
//! de main, un ancla errada se absorbe en la primera muestra (RB-N1), pero:
//!
//! - un salto en caliente del reloj del servidor se absorbe a ~0,7 % por
//!   muestra (K ≈ √(Q·R)/R con Q = 0,5 y R = (RTT/2)²): 7 s tardan horas;
//! - con la wifi por encima de 350 ms de RTT de forma sostenida, la puerta de
//!   outliers descarta TODAS las muestras y el reloj queda congelado.
//!
//! Las dos cosas aparecen en el freno como «red lenta» sostenida. Evidencia
//! RED (fuentes de main, misma lógica que `r2`/`r3` con el estado por
//! defecto): 6668 ms 2 min después del salto y 7200 ms tras 1 h de RTT 400.
//!
//! El arreglo, APAGADO por defecto (`TG_RELOJ_VENTANA_RTT_MIN=1`): la
//! corrección es la cruda de la muestra de menor RTT de las últimas 8 (2 min).

use execution_engine::ntp::{
    merece_linea_por_minuto, ventana_rtt_min_pedida, EstadoReloj, MuestraNtp, NtpKalmanFilter,
    ENV_RELOJ_VENTANA_RTT_MIN, MUESTRAS_POR_MINUTO, VENTANA_RTT_MIN_POR_DEFECTO,
};
use std::time::{Duration, Instant};

const PERIODO: u64 = 15_000;
const S0: i64 = 1_794_000_000_000;
const HOST: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../src/bin/god_engine.rs"
));

/// Mundo sintético: el monótono avanza igual que el servidor; desde la
/// muestra `salto_desde` el reloj del servidor salta `salto_ms`.
struct Mundo {
    base: Instant,
    salto_desde: u64,
    salto_ms: i64,
}

impl Mundo {
    fn nuevo(salto_desde: u64, salto_ms: i64) -> Self {
        Self {
            base: Instant::now() + Duration::from_secs(1),
            salto_desde,
            salto_ms,
        }
    }

    fn servidor_en(&self, t_ms: u64, k: u64) -> i64 {
        S0 + t_ms as i64
            + if k >= self.salto_desde {
                self.salto_ms
            } else {
                0
            }
    }

    /// Muestra `k` del sincronizador con ida y vuelta `rtt`.
    fn medir(&self, e: &mut EstadoReloj, k: u64, rtt: u64) -> MuestraNtp {
        self.medir_con_sesgo(e, k, rtt, 0)
    }

    fn medir_con_sesgo(&self, e: &mut EstadoReloj, k: u64, rtt: u64, sesgo_ms: i64) -> MuestraNtp {
        self.medir_en(e, k, PERIODO * k, rtt, sesgo_ms)
    }

    fn medir_en(&self, e: &mut EstadoReloj, k: u64, t: u64, rtt: u64, sesgo_ms: i64) -> MuestraNtp {
        let srv = self.servidor_en(t, k) + sesgo_ms;
        let medio = self.base + Duration::from_millis(t);
        let mitad = Duration::from_millis(rtt / 2);
        let pared = (srv - 270) as u64;
        match e.procesar(
            pared - rtt / 2,
            pared + rtt / 2,
            srv as u64,
            medio - mitad,
            medio + mitad,
        ) {
            Some(m) => m,
            None => panic!("muestra representable (k = {k})"),
        }
    }

    /// red+reloj que el host reporta para un evento que tardó `rtt_evento/2`
    /// en llegar y se procesó sin cola, 1 ms después de la muestra `k`.
    fn red_reloj(&self, ancla_srv: i64, k: u64, correccion: i64, rtt_evento: u64) -> i64 {
        let t = PERIODO * k + 1;
        let ahora_srv = ancla_srv + t as i64 + correccion;
        let e_emision = self.servidor_en(t, k) - (rtt_evento / 2) as i64;
        ahora_srv - e_emision
    }
}

fn con_ventana() -> EstadoReloj {
    let mut e = EstadoReloj::new();
    e.activar_ventana_rtt_min(VENTANA_RTT_MIN_POR_DEFECTO);
    e
}

#[test]
fn r1_offset_inicial_errado_7s_red_sana_reporta_la_red_no_el_reloj() {
    // El host ancla con +7 s de error; la red real es de 200 ms de RTT.
    for estado in [EstadoReloj::new(), con_ventana()] {
        let mut e = estado;
        let activa = e.ventana_rtt_min_activa();
        let m = Mundo::nuevo(u64::MAX, 0);
        let ancla = S0 + 7_000;
        e.fijar_ancla(ancla, m.base);
        // Sin sincronizador vivo (a3d/a3f/a3g: HOST-016) la corrección quedaba en 0.
        assert_eq!(m.red_reloj(ancla, 0, 0, 200), 7_100, "contrafactual de a3g");
        let mut c = 0;
        for k in 1..=240 {
            c = m.medir(&mut e, k, 200).correccion_ms.unwrap_or(c);
            let rr = m.red_reloj(ancla, k, c, 200);
            assert!(
                (0..=200).contains(&rr),
                "ventana {activa}, muestra {k}: red+reloj {rr} ms, debía ser del orden de la red (100 ms)"
            );
        }
    }
}

#[test]
fn r2_salto_en_caliente_de_7s_con_red_sana_se_corrige_en_2_min() {
    let m = Mundo::nuevo(480, -7_000); // 2 h sanas y el servidor salta
    let ancla = S0;
    let mut e = con_ventana();
    e.fijar_ancla(ancla, m.base);
    let mut c = 0;
    for k in 0..480 {
        c = m.medir(&mut e, k, 200).correccion_ms.unwrap_or(c);
    }
    // Dentro de la ventana manda la mejor muestra; a igual RTT, la última: 1 muestra basta.
    c = m.medir(&mut e, 480, 200).correccion_ms.unwrap_or(c);
    let rr = m.red_reloj(ancla, 480, c, 200);
    assert!(
        (0..=200).contains(&rr),
        "15 s después del salto: red+reloj {rr} ms"
    );
    for k in 481..=488 {
        c = m.medir(&mut e, k, 200).correccion_ms.unwrap_or(c);
    }
    let rr = m.red_reloj(ancla, 488, c, 200);
    assert!(
        (0..=200).contains(&rr),
        "2 min después del salto: red+reloj {rr} ms"
    );
}

#[test]
fn r3_wifi_con_rtt_400_sostenido_no_congela_el_reloj() {
    let m = Mundo::nuevo(40, -7_000);
    let ancla = S0;
    let mut e = con_ventana();
    e.fijar_ancla(ancla, m.base);
    let mut c = 0;
    for k in 0..40 {
        c = m.medir(&mut e, k, 200).correccion_ms.unwrap_or(c);
    }
    for k in 40..=48 {
        c = m.medir(&mut e, k, 400).correccion_ms.unwrap_or(c);
    }
    // Ventana renovada (8 muestras de 400 ms): la corrección sigue al servidor.
    let rr = m.red_reloj(ancla, 48, c, 400);
    assert!(
        (0..=400).contains(&rr),
        "2 min con RTT 400 tras el salto: red+reloj {rr} ms"
    );
}

#[test]
fn r4_un_pico_de_rtt_no_mueve_la_correccion_si_hay_una_muestra_mejor() {
    let m = Mundo::nuevo(u64::MAX, 0);
    let mut reloj = con_ventana();
    reloj.fijar_ancla(S0, m.base);
    assert!(reloj.evidencia_proyeccion().is_none());
    assert_eq!(
        m.medir_con_sesgo(&mut reloj, 1, 200, -10).correccion_ms,
        Some(-10)
    );
    // El intervalo del pico aún es compatible con la medición de mejor RTT.
    assert_eq!(
        m.medir_con_sesgo(&mut reloj, 2, 9_000, 4_400).correccion_ms,
        Some(-10)
    );
    assert_eq!(
        m.medir_con_sesgo(&mut reloj, 3, 200, -12).correccion_ms,
        Some(-12)
    );

    reloj.activar_ventana_rtt_min(2);
    m.medir_con_sesgo(&mut reloj, 4, 100, 1);
    assert_eq!(
        m.medir_en(&mut reloj, 5, PERIODO * 4 + 1_000, 300, 2)
            .correccion_ms,
        Some(1)
    );
    assert_eq!(
        m.medir_en(&mut reloj, 6, PERIODO * 4 + 2_000, 300, 3)
            .correccion_ms,
        Some(3)
    );

    reloj.activar_ventana_rtt_min(0);
    m.medir_con_sesgo(&mut reloj, 7, 6, 5);
    assert_eq!(
        m.medir_con_sesgo(&mut reloj, 8, 50, 6).correccion_ms,
        Some(6)
    );
}

#[test]
fn r5_apagada_es_identica_al_kalman_de_main() {
    // Referencia: el algoritmo de main reescrito con sus piezas públicas
    // (filtro de pared con `update`, corrección con `update_contra_proyeccion`).
    let m = Mundo::nuevo(300, -7_000);
    let mut e = EstadoReloj::new();
    assert!(!e.ventana_rtt_min_activa());
    assert!(e.evidencia_proyeccion().is_none());
    let mut pared = NtpKalmanFilter::new();
    let mut proy = NtpKalmanFilter::new();
    let mut ancla = S0 + 7_000;
    e.fijar_ancla(ancla, m.base);
    let mut ancla_mono = m.base;
    for k in 0..600_u64 {
        if k == 450 {
            // Reanclaje (relevo de generación): el filtro de la corrección renace.
            ancla = S0 + PERIODO as i64 * k as i64 + 500;
            ancla_mono = m.base + Duration::from_millis(PERIODO * k);
            e.fijar_ancla(ancla, ancla_mono);
            proy = NtpKalmanFilter::new();
        }
        let rtt = match k % 13 {
            0 => 600, // outlier: la puerta lo descarta
            5 => 340,
            _ => 180 + (k % 7) * 10,
        };
        let real = m.medir(&mut e, k, rtt);
        // Referencia.
        let t = PERIODO * k;
        let srv = m.servidor_en(t, k);
        let pared_ms = (srv - 270) as u64;
        let antes = pared.sample_count;
        let off = pared.update(pared_ms - rtt / 2, pared_ms + rtt / 2, srv as u64);
        let medio = m.base + Duration::from_millis(t);
        let proyeccion = execution_engine::ntp::proyeccion_srv(
            ancla,
            medio.saturating_duration_since(ancla_mono),
        );
        let cruda = execution_engine::ntp::correccion_vs_proyeccion(srv, proyeccion) as f64;
        let corr = proy.update_contra_proyeccion(rtt, cruda);
        assert_eq!(
            real.offset_pared_ms,
            off.unwrap_or(i64::MIN),
            "pared, k = {k}"
        );
        assert_eq!(
            real.aceptada,
            pared.sample_count > antes,
            "aceptada, k = {k}"
        );
        assert_eq!(real.correccion_ms, corr, "corrección, k = {k}");
    }
}

#[test]
fn r6_apagada_el_salto_en_caliente_sigue_como_en_main() {
    // Documenta la conducta de main que el arreglo corrige (y que con la
    // variable apagada no cambia): 2 min después del salto, casi todo el
    // salto sigue en red+reloj.
    let m = Mundo::nuevo(480, -7_000);
    let mut e = EstadoReloj::new();
    e.fijar_ancla(S0, m.base);
    let mut c = 0;
    for k in 0..=488 {
        c = m.medir(&mut e, k, 200).correccion_ms.unwrap_or(c);
    }
    let rr = m.red_reloj(S0, 488, c, 200);
    assert!(
        rr > 6_000,
        "con el Kalman de main el salto sigue en la edad: {rr} ms"
    );
}

#[test]
fn r7_la_variable_solo_se_enciende_con_1_o_true() {
    assert_eq!(ENV_RELOJ_VENTANA_RTT_MIN, "TG_RELOJ_VENTANA_RTT_MIN");
    for apagado in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("si"),
        Some("yes"),
        Some("2"),
    ] {
        assert!(!ventana_rtt_min_pedida(apagado), "{apagado:?}");
    }
    for encendido in [Some("1"), Some("true"), Some(" TRUE "), Some("True")] {
        assert!(ventana_rtt_min_pedida(encendido), "{encendido:?}");
    }
}

#[test]
fn r8_una_linea_por_minuto() {
    assert_eq!(MUESTRAS_POR_MINUTO, 4);
    assert!(!merece_linea_por_minuto(0));
    for n in [1, 2, 3, 5, 6, 7] {
        assert!(!merece_linea_por_minuto(n), "{n}");
    }
    for n in [4, 8, 240] {
        assert!(merece_linea_por_minuto(n), "{n}");
    }
}

#[test]
fn r9_fijar_ancla_vacia_la_ventana() {
    let m = Mundo::nuevo(u64::MAX, 0);
    let mut e = con_ventana();
    e.fijar_ancla(S0, m.base);
    for k in 0..4 {
        m.medir(&mut e, k, 100);
    }
    assert_eq!(
        e.evidencia_proyeccion().map(|m| m.rtt_elegida()),
        Some(Duration::from_millis(100)),
    );
    // Ancla nueva 500 ms adelantada: las crudas viejas eran contra otra ancla.
    e.fijar_ancla(
        S0 + PERIODO as i64 * 4 + 500,
        m.base + Duration::from_millis(PERIODO * 4),
    );
    assert!(e.evidencia_proyeccion().is_none());
    let c = m.medir(&mut e, 5, 300).correccion_ms;
    assert_eq!(c, Some(-500), "la primera muestra tras el reanclaje manda");
}

#[test]
fn r10_el_host_solo_la_enciende_con_la_variable() {
    let h: String = HOST
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<String>()
        .split_whitespace()
        .collect();
    assert!(h.contains(
        "letventana_rtt_min=execution_engine::ntp::ventana_rtt_min_pedida(std::env::var(execution_engine::ntp::ENV_RELOJ_VENTANA_RTT_MIN).ok().as_deref(),);"
    ));
    assert!(h.contains("ifventana_rtt_min{SINCRONIZADOR_NTP.activar_ventana_rtt_min("));
    assert_eq!(
        h.matches("activar_ventana_rtt_min(").count(),
        1,
        "un solo sitio la enciende, dentro del if"
    );
    assert!(h.contains(
        "ifventana_rtt_min&&execution_engine::ntp::merece_linea_por_minuto(muestras_vistas)"
    ));
    assert!(HOST.contains("[RELOJ-VIVO] generación {}: corrección de la proyección {} ms"));
}
