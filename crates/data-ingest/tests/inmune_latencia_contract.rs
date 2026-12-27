//! I-3a / I-3b (Línea I) — contrato de fuente del sistema inmune.
//!
//! El inmune aplana todas las posiciones a mercado tras tres muestras de
//! latencia por encima del umbral. Contaba con la edad total del dato, que
//! incluye la espera en la cola local: un atraso del consumidor se tomaba por
//! red degradada. Ahora cuenta con la componente red+reloj (I-2b) mediante
//! `data_ingest::edad_feed::ciclo_strikes`: conserva los strikes cuando el
//! exceso de edad viene de la cola local o el feed no trae eventos públicos
//! nuevos, nunca suma uno que el inmune anterior no sumara, y el rearme los
//! reinicia. Los avisos de «conservados» sólo salen cuando de verdad se
//! conservan.
//!
//! La premisa de seguridad de I-3a es que el núcleo sigue bloqueando ENTRADAS
//! con la edad total: este contrato la fija también en el núcleo.

const HOST: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../src/bin/god_engine.rs"
));
const NUCLEO: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../god-engine-core/src/lib.rs"
));

fn compacto(src: &str) -> String {
    src.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<String>()
        .split_whitespace()
        .collect()
}

fn tramo<'a>(h: &'a str, desde: &str, hasta: &str) -> &'a str {
    let i = h
        .find(desde)
        .unwrap_or_else(|| panic!("ancla «{desde}» ausente"));
    let f = i + h[i..]
        .find(hasta)
        .unwrap_or_else(|| panic!("ancla «{hasta}» ausente tras «{desde}»"));
    &h[i..f]
}

#[test]
fn i3a_el_inmune_cuenta_strikes_con_red_y_reloj() {
    let h = compacto(HOST);
    let t = tramo(
        &h,
        "letstalled=quantum_arena::feed_health::is_stalled();",
        "letlat_breach=latency_strikes>=3;",
    );
    assert!(
        t.contains("data_ingest::edad_feed::ciclo_strikes_con_edad_actual(red,espera_local,lat_thresh,stalled,!feed_avanza,edad_actual_ms,)"),
        "los strikes deben salir de ciclo_strikes_con_edad_actual con red+reloj, la espera local, el stall, la frescura del feed y la edad actual"
    );
    assert!(t.contains("data_ingest::edad_feed::ciclo_strikes_acotado(edad_acotada,lat_thresh,stalled,!feed_avanza,)"));
    assert!(t.contains("muestra.edad_vigente(actual,Instant::now())"));
    assert!(t.contains(
        "letstrikes_previos=latency_strikes;latency_strikes=ciclo.aplicar(strikes_previos);"
    ));
    assert!(t.contains("letred=arena_imm.last_ws_red_reloj_ms.load(Ordering::Relaxed);"));
    assert!(
        t.contains("letespera_local=arena_imm.last_ws_espera_local_ms.load(Ordering::Relaxed);")
    );
    assert!(
        t.contains("leteventos_publicos=arena_imm.ws_eventos_publicos.load(Ordering::Relaxed);")
    );
    assert!(
        t.contains("letfeed_avanza=eventos_publicos!=eventos_publicos_previos;eventos_publicos_previos=eventos_publicos;"),
        "sin actualizar el contador previo, el feed parecería avanzar siempre"
    );
    assert!(
        !t.contains("iflat>lat_thresh"),
        "la edad total ya no cuenta strikes"
    );
    assert!(
        !t.contains("latency_strikes+=1"),
        "la regla vive en una sola función"
    );
    let asignaciones = t
        .match_indices("latency_strikes=")
        .filter(|(i, _)| !t[i + 16..].starts_with('='))
        .count();
    assert_eq!(
        asignaciones, 1,
        "latency_strikes sólo cambia por ciclo.aplicar en el tramo"
    );
    // Los avisos de «conservados» sólo salen cuando el ciclo conserva.
    assert!(t.contains("letconserva=ciclo==data_ingest::edad_feed::CicloStrikes::Conserva;"));
    assert!(
        t.contains("ifconserva&&!feed_avanza&&!stalled&&eventos_publicos>0&&!reloj_sin_evidencia{")
    );
    assert!(
        t.contains("ifconserva&&feed_avanza&&!stalled&&!reloj_sin_evidencia&&!posible_red_media{")
    );
    assert!(
        h.contains(".last_ws_event_time_ms.store(0,Ordering::Release);"),
        "al reconectar el WS debe invalidarse la muestra previa"
    );
}

#[test]
fn i3a_los_eventos_publicos_alimentan_la_frescura() {
    let h = compacto(HOST);
    let t = tramo(
        &h,
        "letmuestra_publica=ifevent_time>0&&es_publico{",
        "quantum_arena::feed_health::clear();",
    );
    let muestra = t
        .find(".last_ws_event_time_ms.store(event_time,Ordering::Relaxed);")
        .expect("publica la muestra");
    let publica = t
        .find(".ws_eventos_publicos.fetch_add(1,Ordering::Release).wrapping_add(1);")
        .expect("publica el avance");
    assert!(muestra < publica);
    let rearme = tramo(
        &h,
        "fnciclo_latencia_sano_para_rearme(",
        "fnotra_causa_sobrevenida_en_latch(",
    );
    let avance = rearme
        .find(".ws_eventos_publicos.load(Ordering::Acquire);")
        .expect("lee avance");
    let evento = rearme
        .find(".last_ws_event_time_ms.load(Ordering::Acquire);")
        .expect("lee muestra");
    assert!(avance < evento);
}

#[test]
fn i3a_premisa_el_nucleo_bloquea_entradas_con_la_edad_total() {
    // Host: la cifra de decisión es la edad total y es la que llega al arena.
    let h = compacto(HOST);
    assert!(h.contains("letlatency_ms=edad.total_ms;"));
    assert!(h.contains("letedad_para_freno=ifventana_rtt_min{edad_acotada.map(|(edad,_)|edad.maxima.total_ms)}else{Some(latency_ms)};"));
    assert!(h.contains(".last_ws_latency_ms.store(edad_para_freno.map_or(u64::MAX,|ms|ms.max(0)asu64),Ordering::Relaxed);"));
    // Núcleo: el interlock lee ese campo y bloquea entradas con él.
    let n = compacto(NUCLEO);
    let t = tramo(
        &n,
        "letlatency_ms=self.arena.last_ws_latency_ms.load(Ordering::Relaxed);",
        "ifis_latency_panic{",
    );
    assert!(t.contains("letis_latency_panic=latency_ms>latency_threshold_msasu64;"));
    let bloqueo = tramo(t, "letentries_blocked=", ";");
    // RB-E2: la disyuncion se escribe como `registrar([...])`, que devuelve true si alguna causa
    // esta activa (embudo_vivo::BloqueosEntrada::registrar); la latencia es una de sus causas.
    assert!(
        bloqueo.contains("||is_latency_panic")
            || (bloqueo.starts_with(
                "letentries_blocked=intermedio||self.diag_embudo.bloqueos.registrar(["
            ) && bloqueo.contains(",is_latency_panic,")),
        "la edad total debe seguir bloqueando entradas"
    );
    let embudo = compacto(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../god-engine-core/src/embudo_vivo.rs"
    )));
    let registrar = tramo(
        &embudo,
        "pubfnregistrar(&mutself,causas:[bool;CAUSAS_BLOQUEO])->bool{",
        "pubfnbloqueados",
    );
    assert!(
        registrar.contains(
            "letSome(primera)=causas.iter().position(|&activa|activa)else{returnfalse;};"
        ),
        "registrar bloquea si alguna causa esta activa"
    );
}

#[test]
fn i3a_el_ciclo_de_strikes_distingue_edad_y_recuperacion() {
    use data_ingest::edad_feed::{ciclo_strikes_con_edad_actual, CicloStrikes};

    assert_eq!(
        ciclo_strikes_con_edad_actual(100, 0, 200, true, true, None),
        CicloStrikes::Conserva
    );
    assert_eq!(
        ciclo_strikes_con_edad_actual(100, 0, 200, true, true, Some(201)),
        CicloStrikes::SumaFeedCiego
    );
    assert_eq!(
        ciclo_strikes_con_edad_actual(25, 0, 200, false, false, None),
        CicloStrikes::Reinicia
    );
}

#[test]
fn i3b_el_rearme_reinicia_los_strikes_de_latencia() {
    let h = compacto(HOST);
    let t = tramo(&h, "ifruta_rearme.exists(){", "iflatched{");
    assert!(t.contains("latched=false;"));
    assert!(
        t.contains("latency_strikes=0;"),
        "el rearme debe reiniciar los strikes"
    );
    assert!(t.contains("letks_armado=arena_imm.kill_switch_active.load(Ordering::Relaxed);"));
    assert!(
        t.contains("ifks_armado{\"Elkill-switch"),
        "el aviso sólo afirma un kill-switch armado si lo está"
    );
}
