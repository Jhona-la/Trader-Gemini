//! I-1b (Línea I) — contrato de las rutas del feed de mercado.
//!
//! En producción, la URL heredada del host (`wss://{host}/stream?streams=…`)
//! sólo recibe la categoría pública: velas y liquidaciones callan sin error
//! (sondas del 2026-10-24, `docs/audit/linea_i/SONDAS_WS_2026-10-24.md`).
//! Este contrato fija que el host arma sus URLs con `rutas_feed` y abre un
//! lector por categoría, y que cada stream del host cae en una sola URL de su
//! categoría.

use data_ingest::rutas_feed::{categoria, streams_del_host, urls_feed, Categoria};

const HOST: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../src/bin/god_engine.rs"
));
const CINTA: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../src/cinta_bot.rs"
));

fn streams_de(url: &str) -> Vec<&str> {
    url.split_once("?streams=")
        .map(|(_, s)| s.split('/').collect())
        .unwrap_or_default()
}

#[test]
fn i1b_el_host_arma_sus_urls_con_rutas_feed() {
    assert!(
        HOST.contains("data_ingest::rutas_feed::urls_feed("),
        "el host debe armar las URLs del feed con data_ingest::rutas_feed::urls_feed"
    );
    assert!(
        !HOST.contains("\"wss://{}/stream?streams={}\""),
        "queda la URL heredada sin categoría: en producción no recibe velas ni liquidaciones"
    );
    assert!(
        !HOST.contains("streams.push_str(\"@kline_1m\")"),
        "el host vuelve a armar a mano la lista de streams en vez de usar rutas_feed"
    );
}

#[test]
fn i1b_el_host_abre_un_lector_por_categoria_y_solo_el_publico_reinicia_el_libro() {
    // Sólo el código de producción: las pruebas del host (I-11) arman su
    // propio lector contra un servidor local.
    let produccion = HOST.split("#[cfg(test)]").next().unwrap_or("");
    assert_eq!(
        produccion.matches("bucle_lector_ws(").count(),
        3,
        "una definición y dos llamadas (lector público y lector de mercado)"
    );
    assert_eq!(produccion.matches("anuncia_reconexion: true").count(), 1);
    assert_eq!(produccion.matches("anuncia_reconexion: false").count(), 1);
    assert_eq!(produccion.matches("marca_stall: true").count(), 1);
    assert_eq!(produccion.matches("marca_stall: false").count(), 1);
    assert!(
        produccion.contains("\"ws-reader-mercado\""),
        "falta el hilo del lector de mercado"
    );
}

#[test]
fn i1b_solo_los_eventos_publicos_escriben_la_salud_del_feed() {
    // Con dos lectores, una vela del lector de mercado no puede borrar la
    // marca de stall del público ni refrescar su latencia.
    let produccion = HOST.split("#[cfg(test)]").next().unwrap_or("");
    let compacto: String = produccion
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<String>()
        .split_whitespace()
        .collect();
    assert!(compacto.contains("letes_publico=is_trade||is_depth;"));
    let veto = compacto
        .split_once("ifes_publico&&(event_time>0||ventana_rtt_min){")
        .unwrap()
        .1
        .split_once("letmuestra_publica=")
        .unwrap()
        .0;
    let edad_total = ".last_ws_latency_ms.store(";
    assert!(veto.contains(edad_total));
    let reconexion = compacto
        .split_once("ifes_centinela||centinela_perdido{")
        .unwrap()
        .1
        .split_once("engine_real.reset_engines();")
        .unwrap()
        .0;
    assert!(reconexion.contains(
        ".last_ws_latency_ms.store(ifventana_rtt_min{u64::MAX}else{0},Ordering::Relaxed);"
    ));
    // El control y la cinta reproducen la latencia en su propia arena, con la
    // misma función. Las dos escrituras del host siguen siendo las de arriba.
    let (host, control) = compacto.split_once("fnmedir_control(").unwrap();
    assert_eq!(host.matches(edad_total).count(), 2);
    assert_eq!(control.matches(edad_total).count(), 0);
    assert!(control.contains("e.preparar(&motor.arena,tasas);"));
    let cinta: String = CINTA.split_whitespace().collect();
    let preparar = cinta
        .split_once("pubfnpreparar(&self,a:&GlobalArena,")
        .unwrap()
        .1
        .split_once("pubfnprocesar(")
        .unwrap()
        .0;
    assert!(preparar.contains("a.last_ws_latency_ms.store(self.latencia_ws_ms,Relaxed);"));
    assert_eq!(cinta.matches(edad_total).count(), 1);

    let cuerpo = compacto
        .split_once("letmuestra_publica=ifevent_time>0&&es_publico{")
        .unwrap()
        .1
        .split_once("quantum_arena::feed_health::clear();}")
        .unwrap()
        .0;
    for publicacion in [
        ".last_ws_red_reloj_ms.store(edad.red_reloj_ms,Ordering::Relaxed);",
        ".last_ws_espera_local_ms.store(edad.espera_local_ms.max(0)asu64,Ordering::Relaxed);",
        ".last_ws_event_time_ms.store(event_time,Ordering::Relaxed);",
        ".last_ws_reconexion_srv_ms.store(0,Ordering::Relaxed);",
        ".ws_eventos_publicos.fetch_add(",
        "Some(MuestraPublicaLatencia{secuencia,acotada:edad_acotada})",
        "MuestraPublicaLatencia::publicar(publica,es_publico,muestra_publica);",
        "ifmuestra_publica.is_some(){",
    ] {
        assert!(
            cuerpo.contains(publicacion),
            "{publicacion} requiere un evento público"
        );
        assert_eq!(
            compacto.matches(publicacion).count(),
            1,
            "publicación duplicada: {publicacion}"
        );
    }
    let sello = cuerpo
        .find(".last_ws_event_time_ms.store(event_time,Ordering::Relaxed);")
        .expect("publica la muestra");
    let avance = cuerpo
        .find(".ws_eventos_publicos.fetch_add(1,Ordering::Release).wrapping_add(1);")
        .expect("publica el avance");
    assert!(sello < avance);
}

#[test]
fn i1b_cada_stream_del_host_cae_en_una_sola_url_de_su_categoria() {
    let universos: [&[&str]; 4] = [
        &["BTCUSDT"],
        &["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        &["1000SHIBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT"],
        &["A1", "B2", "C3", "D4", "E5", "F6", "G7", "H8", "I9", "J10"],
    ];
    for host in [
        "fstream.binance.com",
        "stream.binancefuture.com",
        "fstream.binance.com:443",
    ] {
        for u in universos {
            let simbolos: Vec<String> = u.iter().map(|s| s.to_string()).collect();
            let streams = streams_del_host(&simbolos).unwrap();
            let urls = urls_feed(host, &simbolos).unwrap();
            assert!(urls
                .publica
                .starts_with(&format!("wss://{host}/public/stream?streams=")));
            assert!(urls
                .mercado
                .starts_with(&format!("wss://{host}/market/stream?streams=")));
            let pub_ = streams_de(&urls.publica);
            let mer = streams_de(&urls.mercado);
            assert_eq!(pub_.len() + mer.len(), streams.len(), "{host} {u:?}");
            for s in &streams {
                let en_pub = pub_.contains(&s.as_str());
                let en_mer = mer.contains(&s.as_str());
                assert!(en_pub ^ en_mer, "{s} debe estar en exactamente una URL");
                match categoria(s) {
                    Some(Categoria::Publica) => assert!(en_pub, "{s} es pública"),
                    Some(Categoria::Mercado) => assert!(en_mer, "{s} es de mercado"),
                    None => panic!("{s} sin categoría"),
                }
            }
            // Las velas de cada símbolo y las liquidaciones viajan por /market.
            for s in &simbolos {
                assert!(mer.contains(&format!("{}@kline_1m", s.to_ascii_lowercase()).as_str()));
            }
            assert!(mer.contains(&"!forceOrder@arr"));
        }
    }
}
