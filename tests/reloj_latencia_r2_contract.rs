use data_ingest::edad_feed::{
    ciclo_strikes, ciclo_strikes_acotado, decidir_freno_latencia, EdadAcotada, EdadEvento,
    RACHA_KILL_SWITCH,
};
use execution_engine::aplanado_inmune::PERIODO_CICLO_INMUNE_MS;
use execution_engine::ntp::{
    proyeccion_srv, EstadoReloj, EvidenciaProyeccion, PERIODO_SINCRONIZACION,
    VENTANA_RTT_MIN_POR_DEFECTO,
};
use std::time::{Duration, Instant};

// Escenarios del N1. El sello NTP se genera al llegar al servidor, y el
// sello WS se genera con la edad de red del oráculo, sin usar ese RTT.
const EPOCH: i64 = 1_794_000_000_000;
const UMBRAL: i64 = 3_141;
const STRIKES_PARA_LATCH: u32 = 3;
const RED_SANA: i64 = 110;
const SALTO_PROYECCION_MS: i64 = 3_361;

fn ventana() -> (EstadoReloj, Instant) {
    let base = Instant::now();
    let mut reloj = EstadoReloj::new();
    reloj.fijar_ancla(EPOCH, base);
    reloj.activar_ventana_rtt_min(VENTANA_RTT_MIN_POR_DEFECTO);
    (reloj, base)
}

fn medir(
    reloj: &mut EstadoReloj,
    base: Instant,
    turno: u32,
    ida: u64,
    vuelta: u64,
    correccion_real: i64,
) -> Instant {
    let transcurrido = PERIODO_SINCRONIZACION * turno;
    let enviado = base + transcurrido;
    let recibido = enviado + Duration::from_millis(ida + vuelta);
    let servidor =
        proyeccion_srv(EPOCH, transcurrido + Duration::from_millis(ida)) + correccion_real;
    // RTT de pared nulo para que una cota tomada de ese reloj falle.
    reloj
        .procesar(
            EPOCH as u64,
            EPOCH as u64,
            servidor as u64,
            enviado,
            recibido,
        )
        .unwrap();
    recibido
}

fn edad_ws(
    reloj: EvidenciaProyeccion,
    base: Instant,
    ahora: Instant,
    correccion_real: i64,
    red_real: i64,
) -> EdadAcotada {
    let proyectada = proyeccion_srv(EPOCH, ahora.duration_since(base));
    let sello_ws = proyectada + correccion_real - red_real;
    let correcciones = reloj.correcciones_vigentes(ahora).unwrap();
    EdadAcotada::medir(sello_ws, proyectada, correcciones, Duration::ZERO).unwrap()
}

fn comprobar_asimetria(ida: u64, vuelta: u64, exceso_real: i64) {
    let (mut reloj, base) = ventana();
    let capacidad = VENTANA_RTT_MIN_POR_DEFECTO as u32;
    for turno in 0..capacidad {
        medir(&mut reloj, base, turno, 115, 115, 0);
    }
    let muestras_sesgadas = if ida + vuelta > 230 { capacidad } else { 1 };
    let mut recibido = base;
    for turno in capacidad..capacidad + muestras_sesgadas {
        recibido = medir(&mut reloj, base, turno, ida, vuelta, 0);
    }
    let evidencia = reloj.evidencia_proyeccion().unwrap();
    assert_eq!(evidencia.rtt_ultima(), Duration::from_millis(ida + vuelta));
    assert_eq!(evidencia.antiguedad_ultima(recibido), Some(Duration::ZERO));
    let red_real = UMBRAL + exceso_real;
    let puntual_r1 = red_real + evidencia.correccion_ms();
    assert!(
        puntual_r1 <= UMBRAL,
        "el punto sin cota del r1 clasifica el dato atrasado como sano"
    );
    assert_eq!(
        ciclo_strikes(puntual_r1, 0, UMBRAL as u64, false, false).aplicar(0),
        0
    );

    let mut strikes = 0;
    let mut racha = 0;
    for ciclo in 0..STRIKES_PARA_LATCH {
        let ahora = recibido + Duration::from_millis(PERIODO_CICLO_INMUNE_MS * u64::from(ciclo));
        let edad = edad_ws(evidencia, base, ahora, 0, red_real);
        assert!(
            edad.maxima.red_reloj_ms >= red_real,
            "el RTT de pared no acota la asimetría"
        );
        assert!(edad.red_minima_ms <= red_real);
        assert!(evidencia.compatible_en(reloj.evidencia_proyeccion().unwrap(), ahora));
        for _ in 0..RACHA_KILL_SWITCH {
            let freno = decidir_freno_latencia(true, Some(edad.maxima.total_ms), UMBRAL, racha);
            assert!(freno.vetar_entradas);
            racha = freno.racha;
        }
        strikes = ciclo_strikes_acotado(Some(edad), UMBRAL as u64, false, false).aplicar(strikes);
        assert_eq!(strikes, ciclo + 1);
    }
    assert_eq!(racha, RACHA_KILL_SWITCH * STRIKES_PARA_LATCH);
    assert_eq!(strikes, STRIKES_PARA_LATCH);
}

#[test]
fn asimetria_rtt_tn3_conserva_veto_y_strikes_por_edad_real() {
    comprobar_asimetria(20, 200, 50);
}

#[test]
fn asimetria_rtt_alto_sostenido_no_oculta_el_feed_atrasado() {
    comprobar_asimetria(25, 375, 100);
}

#[test]
fn salto_con_muestra_vieja_preferida_no_dispara_latch_con_feed_sano() {
    let (mut reloj, base) = ventana();
    let capacidad = VENTANA_RTT_MIN_POR_DEFECTO as u32;
    for turno in 0..capacidad {
        medir(&mut reloj, base, turno, 110, 110, 0);
    }
    let anterior = reloj.evidencia_proyeccion().unwrap();
    let salto = -SALTO_PROYECCION_MS;
    let recibido = medir(&mut reloj, base, capacidad, 115, 115, salto);
    let nueva = reloj.evidencia_proyeccion().unwrap();
    assert_eq!(nueva.correccion_ms(), salto, "el RTT histórico era menor");
    assert!(!anterior.compatible_en(nueva, recibido));
    let puntual_r1 = RED_SANA + anterior.correccion_ms() - salto;
    let mut strikes_r1 = 0;
    let mut strikes = 0;
    for ciclo in 0..STRIKES_PARA_LATCH {
        let ahora = recibido + Duration::from_millis(PERIODO_CICLO_INMUNE_MS * u64::from(ciclo));
        let edad = edad_ws(nueva, base, ahora, salto, RED_SANA);
        assert!(edad.maxima.red_reloj_ms >= RED_SANA);
        assert!(
            !decidir_freno_latencia(true, Some(edad.maxima.total_ms), UMBRAL, 0).vetar_entradas
        );
        strikes = ciclo_strikes_acotado(Some(edad), UMBRAL as u64, false, false).aplicar(strikes);
        strikes_r1 = ciclo_strikes(puntual_r1, 0, UMBRAL as u64, false, false).aplicar(strikes_r1);
    }
    assert_eq!(
        strikes, 0,
        "la muestra nueva acota el feed sano durante la recuperación"
    );
    assert_eq!(
        strikes_r1, STRIKES_PARA_LATCH,
        "la menor RTT histórica disparaba el latch"
    );
}

#[test]
fn reloj_ausente_o_vencido_veta_y_conserva_strikes_hasta_evidencia_sana() {
    let (mut reloj, base) = ventana();
    assert!(reloj.evidencia_proyeccion().is_none());
    let recibido = medir(&mut reloj, base, 0, 110, 110, 0);
    let vieja = reloj.evidencia_proyeccion().unwrap();
    let vencimiento = recibido + PERIODO_SINCRONIZACION;
    assert!(vieja
        .correcciones_vigentes(vencimiento - Duration::from_millis(1))
        .is_some());
    assert_eq!(vieja.correcciones_vigentes(vencimiento), None);
    assert!(!vieja.compatible_en(vieja, vencimiento));
    for con_sello in [false, true] {
        let freno = decidir_freno_latencia(con_sello, None, UMBRAL, RACHA_KILL_SWITCH);
        assert!(freno.vetar_entradas);
        assert_eq!(freno.racha, RACHA_KILL_SWITCH);
        assert!(!freno.armar_kill_switch);
    }
    let previos = STRIKES_PARA_LATCH - 1;
    assert_eq!(
        ciclo_strikes_acotado(None, UMBRAL as u64, true, false).aplicar(previos),
        previos
    );
    let recibido = medir(&mut reloj, base, 1, 110, 110, 0);
    let nueva = reloj.evidencia_proyeccion().unwrap();
    assert!(
        !vieja.compatible_en(nueva, recibido),
        "la respuesta actual no renueva el evento"
    );
    let edad = edad_ws(nueva, base, recibido, 0, RED_SANA);
    assert!(
        !decidir_freno_latencia(true, Some(edad.maxima.total_ms), UMBRAL, RACHA_KILL_SWITCH)
            .vetar_entradas
    );
    assert_eq!(
        ciclo_strikes_acotado(Some(edad), UMBRAL as u64, false, false).aplicar(previos),
        0
    );
}

#[test]
fn un_intervalo_que_admite_red_lenta_arma_el_latch_con_feed_sano() {
    // Los sellos WS se construyen con la edad real, independiente del RTT NTP.
    // El Consejo acepta el aplanado al cruzar el umbral en estos tres casos.
    let escenarios = [
        ("INTERVALO_CRUZA_UMBRAL_FEED_SANO", 450, UMBRAL - 400, 0),
        (
            "SALTO_YA_OBSERVADO_FEED_SANO_CERCA_UMBRAL",
            115,
            UMBRAL - 50,
            SALTO_PROYECCION_MS,
        ),
        ("AMPLIO_AUTOR", 4_500, RED_SANA, 0),
    ];
    for (caso, tramo_rtt, red_real, correccion_real) in escenarios {
        let (mut reloj, base) = ventana();
        medir(&mut reloj, base, 0, 110, 110, 0);
        let anterior = reloj.evidencia_proyeccion().unwrap();
        let recibido = medir(&mut reloj, base, 1, tramo_rtt, tramo_rtt, correccion_real);
        let evidencia = reloj.evidencia_proyeccion().unwrap();
        if correccion_real != 0 {
            assert!(!anterior.compatible_en(evidencia, recibido));
            assert_eq!(evidencia.correccion_ms(), correccion_real);
        }
        assert!(red_real < UMBRAL, "{caso}: el oraculo confirma feed sano");

        let mut strikes = 0;
        for ciclo in 0..STRIKES_PARA_LATCH {
            let ahora =
                recibido + Duration::from_millis(PERIODO_CICLO_INMUNE_MS * u64::from(ciclo));
            let edad = edad_ws(evidencia, base, ahora, correccion_real, red_real);
            assert!(
                edad.red_minima_ms <= red_real && edad.maxima.red_reloj_ms > UMBRAL,
                "{caso}"
            );
            assert!(
                decidir_freno_latencia(true, Some(edad.maxima.total_ms), UMBRAL, 0).vetar_entradas
            );
            strikes =
                ciclo_strikes_acotado(Some(edad), UMBRAL as u64, false, false).aplicar(strikes);
            assert_eq!(strikes, ciclo + 1, "{caso}: costo aceptado por el Consejo");
        }
        assert_eq!(strikes, STRIKES_PARA_LATCH, "{caso}: latch armado");
    }
}

#[test]
fn salto_antes_de_la_respuesta_conserva_el_latch_de_m() {
    let (mut ventana, base) = ventana();
    let mut kalman = EstadoReloj::new();
    kalman.fijar_ancla(EPOCH, base);
    let recibido = medir(&mut ventana, base, 0, 110, 110, 0);
    let punto_m = kalman
        .procesar(
            EPOCH as u64,
            EPOCH as u64,
            (EPOCH + 110) as u64,
            base,
            recibido,
        )
        .unwrap()
        .correccion_ms
        .unwrap();

    // Salta la proyeccion. La ultima respuesta de ambos relojes es previa.
    let anterior = ventana.evidencia_proyeccion().unwrap();
    let salto = -SALTO_PROYECCION_MS;
    let mut strikes_m = 0;
    let mut strikes = 0;
    for ciclo in 0..STRIKES_PARA_LATCH {
        let ahora =
            recibido + Duration::from_millis(1 + PERIODO_CICLO_INMUNE_MS * u64::from(ciclo));
        let proyectada = proyeccion_srv(EPOCH, ahora.duration_since(base));
        let sello = proyectada + salto - RED_SANA;
        let edad_m = EdadEvento::medir(sello, proyectada + punto_m, Duration::ZERO);
        let edad = EdadAcotada::medir(
            sello,
            proyectada,
            anterior.correcciones_vigentes(ahora).unwrap(),
            Duration::ZERO,
        )
        .unwrap();
        assert!(anterior.compatible_en(ventana.evidencia_proyeccion().unwrap(), ahora));
        assert!(decidir_freno_latencia(true, Some(edad_m.total_ms), UMBRAL, 0).vetar_entradas);
        assert!(decidir_freno_latencia(true, Some(edad.maxima.total_ms), UMBRAL, 0).vetar_entradas);
        strikes_m =
            ciclo_strikes(edad_m.red_reloj_ms, 0, UMBRAL as u64, false, false).aplicar(strikes_m);
        strikes = ciclo_strikes_acotado(Some(edad), UMBRAL as u64, false, false).aplicar(strikes);
        assert_eq!((strikes_m, strikes), (ciclo + 1, ciclo + 1));
    }
    assert_eq!(
        (strikes_m, strikes),
        (STRIKES_PARA_LATCH, STRIKES_PARA_LATCH)
    );

    let detectado = medir(&mut ventana, base, 1, 110, 110, salto);
    let nueva = ventana.evidencia_proyeccion().unwrap();
    assert_eq!(nueva.correccion_ms(), salto);
    assert!(!anterior.compatible_en(nueva, detectado));
    let edad = edad_ws(nueva, base, detectado, salto, RED_SANA);
    assert!(!decidir_freno_latencia(true, Some(edad.maxima.total_ms), UMBRAL, 0).vetar_entradas);
}

/// El punto (5) fija la paridad con M para el salto nominal previo a la
/// primera respuesta NTP posterior al salto. Si M mide justo el umbral y la
/// cota superior lo supera, rigen (1) a (3). El Consejo acepta el veto y el
/// armado del latch para conservar las protecciones contra la ruina.
#[test]
fn salto_antes_de_la_respuesta_en_el_umbral_de_m_veta_y_arma_el_latch() {
    let (mut ventana, base) = ventana();
    let mut kalman = EstadoReloj::new();
    kalman.fijar_ancla(EPOCH, base);
    let recibido = medir(&mut ventana, base, 0, 110, 110, 0);
    let punto_m = kalman
        .procesar(
            EPOCH as u64,
            EPOCH as u64,
            (EPOCH + 110) as u64,
            base,
            recibido,
        )
        .unwrap()
        .correccion_ms
        .unwrap();

    let anterior = ventana.evidencia_proyeccion().unwrap();
    let salto = -(UMBRAL - RED_SANA);
    let mut strikes_m = 0;
    let mut strikes = 0;
    let mut racha = 0;
    for ciclo in 0..STRIKES_PARA_LATCH {
        let ahora =
            recibido + Duration::from_millis(1 + PERIODO_CICLO_INMUNE_MS * u64::from(ciclo));
        let proyectada = proyeccion_srv(EPOCH, ahora.duration_since(base));
        let sello = proyectada + salto - RED_SANA;
        let edad_m = EdadEvento::medir(sello, proyectada + punto_m, Duration::ZERO);
        let edad = edad_ws(anterior, base, ahora, salto, RED_SANA);

        assert!(ahora < base + PERIODO_SINCRONIZACION);
        assert!(anterior.compatible_en(ventana.evidencia_proyeccion().unwrap(), ahora));
        assert_eq!(edad_m.total_ms, UMBRAL);
        assert!(edad.red_minima_ms <= UMBRAL && edad.maxima.total_ms > UMBRAL);
        for _ in 0..RACHA_KILL_SWITCH {
            assert!(!decidir_freno_latencia(true, Some(edad_m.total_ms), UMBRAL, 0).vetar_entradas);
            let freno = decidir_freno_latencia(true, Some(edad.maxima.total_ms), UMBRAL, racha);
            assert!(freno.vetar_entradas);
            racha = freno.racha;
        }
        strikes_m =
            ciclo_strikes(edad_m.red_reloj_ms, 0, UMBRAL as u64, false, false).aplicar(strikes_m);
        strikes = ciclo_strikes_acotado(Some(edad), UMBRAL as u64, false, false).aplicar(strikes);
        assert_eq!((strikes_m, strikes), (0, ciclo + 1));
    }
    assert_eq!(racha, RACHA_KILL_SWITCH * STRIKES_PARA_LATCH);
    assert_eq!(strikes, STRIKES_PARA_LATCH, "latch armado");
}
