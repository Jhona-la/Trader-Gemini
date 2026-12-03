//! CORR-A1 (N1 CODEX2 sobre DEMO-R `9397f4d74`, hallazgo A1; contrato del espia
//! `relevo_ab_20261120/contrato_espia_a1.md`): en `demo-testnet` NINGUN transporte que inicia el
//! host sale a un host de produccion.
//!
//! - `corr_a1_1`: el plan de transportes del perfil (`quantum_engine::transportes_perfil::plan`,
//!   cada fila sale de la misma funcion que usa su transporte) tiene una fila por familia; cada
//!   destino activo es un host Testnet o un tercero sin cuenta; Spot REST y WS quedan desactivados
//!   con su motivo. Control: `mainnet-live` SI tiene destinos de produccion (la regla muerde).
//! - `corr_a1_2`: el `start_spot_feed_sync` REAL con la decision del perfil: desactivado, cero
//!   tareas vivas. Control: con una decision activa hacia dos servidores locales (127.0.0.1), las
//!   dos tareas conectan EXACTAMENTE a esos destinos (los destinos efectivos son los de la decision).
//! - `corr_a1_3`: anclas del cableado del host (texto, CRLF normalizado): el host pasa la decision
//!   del perfil al feed Spot y el venue sellado a los pollers omni.
//!
//! Sin red externa: solo 127.0.0.1. Los hosts esperados se fijan aqui, por partes (escaner P5),
//! independientemente del codigo que elige el destino.

use quantum_engine::arranque_entorno::{self as ae, ContextoSellado, Instantanea, Marcadores};
use quantum_engine::transportes_perfil::{plan, Decision, Familia, Transporte};
use std::collections::HashMap;

const HOST: &str = include_str!("../src/bin/god_engine.rs");
const SPOT: &str = include_str!("../crates/data-pipeline/src/spot_feed.rs");

fn produccion(texto: &str) -> String {
    texto
        .replace("\r\n", "\n")
        .split("#[cfg(test)]")
        .next()
        .unwrap_or("")
        .to_string()
}

fn contexto(perfil: &str) -> ContextoSellado {
    let mut e: HashMap<String, String> = HashMap::new();
    let mut a = vec!["--execution-profile".to_string(), perfil.to_string()];
    match perfil {
        "demo-testnet" => {
            e.insert("USE_TESTNET".into(), "true".into());
            e.insert("TESTNET_API_KEY".into(), "CANARIO-LLAVE-a1".into());
            e.insert("TESTNET_SECRET_KEY".into(), "CANARIO-SECRETO-a1".into());
        }
        "paper-testnet" => {
            e.insert("USE_TESTNET".into(), "true".into());
        }
        "mainnet-live" => {
            e.insert("USE_TESTNET".into(), "false".into());
            e.insert("MAINNET_API_KEY".into(), "CANARIO-LLAVE-a1".into());
            e.insert("MAINNET_SECRET_KEY".into(), "CANARIO-SECRETO-a1".into());
            a.push("--force-live".into());
        }
        otro => panic!("perfil sin entorno de prueba: {otro}"),
    }
    let m = if perfil == "mainnet-live" {
        Marcadores {
            armado_canonico: true,
            armado_cwd: false,
            parada: false,
        }
    } else {
        Marcadores::default()
    };
    // ENTORNO v2: el mapa de la prueba hace de entorno del PROCESO; el `.env` queda vacio.
    let lector = |k: &str| e.get(k).cloned();
    let sin_archivo = |_: &str| None;
    let sin_nombres = || Vec::new();
    ae::validar(&Instantanea {
        args: &a,
        proceso: &lector,
        archivo: &sin_archivo,
        nombres_archivo: &sin_nombres,
        marcadores: m,
    })
    .expect(perfil)
}

/// Hosts Testnet de Binance USD-M admitidos (REST y WS), armados por partes.
fn hosts_testnet() -> [String; 2] {
    [
        ["testnet", "binancefuture", "com"].join("."),
        ["stream", "binancefuture", "com"].join("."),
    ]
}

/// Un host de produccion de Binance: cualquier `*.binance.com` (fapi, fstream, api, stream, dapi...).
fn es_produccion(host: &str) -> bool {
    let dominio = ["binance", "com"].join(".");
    host == dominio || host.ends_with(&format!(".{dominio}"))
}

fn host_de(url: &str) -> String {
    url::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_string))
        .unwrap_or_else(|| format!("<ilegible:{url}>"))
}

fn simbolos() -> Vec<String> {
    vec!["BTCUSDT".to_string(), "1000SHIBUSDT".to_string()]
}

/// Las filas fuera de regla de un plan Testnet (vacio = conforme).
fn violaciones(filas: &[Transporte]) -> Vec<String> {
    let mut v = Vec::new();
    for f in filas {
        match &f.decision {
            Decision::Iniciar { url } => {
                let h = host_de(url);
                if f.familia.es_tercero() {
                    if h.contains("binance") {
                        v.push(format!("{:?} tercero con host de venue: {h}", f.familia));
                    }
                } else if es_produccion(&h) || !hosts_testnet().contains(&h) {
                    v.push(format!("{:?} -> {h} (no Testnet)", f.familia));
                }
            }
            Decision::Desactivado { motivo } => {
                if !matches!(f.familia, Familia::SpotRest | Familia::SpotWs) {
                    v.push(format!(
                        "{:?} desactivada sin estar prevista: {motivo}",
                        f.familia
                    ));
                }
            }
        }
    }
    v
}

#[test]
fn corr_a1_1_ningun_destino_de_produccion_en_los_perfiles_testnet() {
    for perfil in ["demo-testnet", "paper-testnet"] {
        let ctx = contexto(perfil);
        let filas = plan(&ctx, &simbolos());
        // Una fila por familia, ninguna familia nueva sin cubrir ni repetida.
        let mut familias: Vec<Familia> = filas.iter().map(|f| f.familia).collect();
        familias.sort();
        let mut todas = Familia::TODAS.to_vec();
        todas.sort();
        assert_eq!(familias, todas, "{perfil}: una fila por familia");
        let v = violaciones(&filas);
        assert!(
            v.is_empty(),
            "{perfil}: destinos fuera del perfil {v:?}\nplan: {filas:#?}"
        );
        // Spot: desactivacion explicita en REST y WS, con su motivo.
        for fam in [Familia::SpotRest, Familia::SpotWs] {
            let fila = filas.iter().find(|f| f.familia == fam).expect("fila spot");
            assert_eq!(
                fila.decision,
                Decision::Desactivado {
                    motivo: data_pipeline::spot_feed::SPOT_DESACTIVADO_TESTNET
                },
                "{perfil} {fam:?}"
            );
        }
    }
    // Control: en mainnet-live el mismo plan SI tiene destinos de produccion (incluido Spot): la
    // regla muerde y la enumeracion no es vacia por construccion.
    let filas = plan(&contexto("mainnet-live"), &simbolos());
    let v = violaciones(&filas);
    assert!(
        v.iter().any(|l| l.starts_with("SpotRest")) && v.iter().any(|l| l.starts_with("SpotWs")),
        "{v:?}"
    );
    assert!(v.iter().any(|l| l.starts_with("RestPrivado")), "{v:?}");
}

#[test]
fn corr_a1_2_el_feed_spot_real_no_arranca_en_testnet_y_usa_los_destinos_de_su_decision() {
    use data_pipeline::spot_feed::{start_spot_feed_sync, ArranqueSpot, DecisionSpot};
    use std::io::Read;
    use std::sync::Arc;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
    let omni = Arc::new(data_pipeline::omni_multiplexer::OmniState::new());
    let ctx = contexto("demo-testnet");
    let decision = quantum_engine::transportes_perfil::decision_spot_del_perfil(&ctx);
    // Guarda de la prueba: con una decision activa NO se arranca nada (seria red real).
    if let DecisionSpot::Activo { rest, ws } = &decision {
        panic!(
            "demo-testnet decide Spot ACTIVO hacia {} y {}: no se arranca",
            host_de(rest),
            host_de(ws)
        );
    }
    let r = start_spot_feed_sync(
        rt.handle(),
        Arc::clone(&arena),
        Arc::clone(&omni),
        simbolos(),
        decision,
    );
    assert_eq!(
        r,
        ArranqueSpot::Desactivado {
            motivo: data_pipeline::spot_feed::SPOT_DESACTIVADO_TESTNET
        }
    );
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(
        rt.metrics().num_alive_tasks(),
        0,
        "desactivado: ninguna tarea Spot viva"
    );

    // Control: decision activa hacia dos servidores locales. Las tareas conectan ahi.
    let rest = std::net::TcpListener::bind("127.0.0.1:0").expect("rest");
    let ws = std::net::TcpListener::bind("127.0.0.1:0").expect("ws");
    let base_rest = format!("http://{}", rest.local_addr().expect("addr"));
    let base_ws = format!("ws://{}", ws.local_addr().expect("addr"));
    let activo = DecisionSpot::Activo {
        rest: base_rest.clone(),
        ws: base_ws.clone(),
    };
    let r = start_spot_feed_sync(rt.handle(), arena, omni, simbolos(), activo);
    match &r {
        ArranqueSpot::Iniciado {
            rest: u_rest,
            ws: u_ws,
        } => {
            assert!(
                u_rest.starts_with(&format!("{base_rest}/api/v3/ticker/bookTicker?symbols=")),
                "{u_rest}"
            );
            assert!(
                u_ws.starts_with(&format!("{base_ws}/stream?streams=")),
                "{u_ws}"
            );
        }
        otro => panic!("con decision activa debe iniciar: {otro:?}"),
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let tx_ws = tx.clone();
    std::thread::spawn(move || {
        if let Ok((mut s, _)) = rest.accept() {
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap_or(0);
            let _ = tx.send(format!(
                "REST {}",
                String::from_utf8_lossy(&buf[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
            ));
        }
    });
    std::thread::spawn(move || {
        if let Ok((mut s, _)) = ws.accept() {
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap_or(0);
            let _ = tx_ws.send(format!(
                "WS {}",
                String::from_utf8_lossy(&buf[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
            ));
        }
    });
    let mut vistos = Vec::new();
    for _ in 0..2 {
        vistos.push(
            rx.recv_timeout(std::time::Duration::from_secs(10))
                .expect("cada tarea conecta a su destino local"),
        );
    }
    vistos.sort();
    assert!(
        vistos[0].starts_with("REST GET /api/v3/ticker/bookTicker?symbols="),
        "{vistos:?}"
    );
    assert!(
        vistos[1].starts_with("WS GET /stream?streams=btcusdt@bookTicker/shibusdt@bookTicker"),
        "{vistos:?}"
    );
    rt.shutdown_background();
}

#[test]
fn corr_a1_3_el_host_consume_la_decision_del_perfil() {
    let h = produccion(HOST);
    let llamada = h
        .find("data_pipeline::start_spot_feed_sync(")
        .expect("feed spot");
    let tramo = &h[llamada..llamada + 400];
    assert!(
        tramo.contains(
            "quantum_engine::transportes_perfil::decision_spot_del_perfil(&contexto_arranque),"
        ),
        "el host pasa la decision del perfil sellado: {tramo}"
    );
    assert_eq!(
        h.matches("start_spot_feed_sync(").count(),
        1,
        "un solo arranque del feed Spot"
    );
    assert!(h.contains("let venue_omni = contexto_arranque.testnet();"));
    assert!(h.contains("run_macro_rest_poller_en(st, venue_omni)"));
    assert!(h.contains("run_sentiment_onchain_poller_en(st, venue_omni)"));
    assert!(
        !h.contains("run_macro_rest_poller(st)") && !h.contains("run_sentiment_onchain_poller(st)")
    );
    // Las tareas Spot no fijan su host: solo `decision_spot` lee las constantes de produccion.
    let s = produccion(SPOT);
    let decision = s.find("pub fn decision_spot(").expect("decision_spot");
    let fin = s[decision..]
        .find("\n}\n")
        .map(|i| decision + i)
        .expect("fin");
    let fuera = format!("{}{}", &s[..decision], &s[fin..]);
    for c in [
        "BINANCE_SPOT_REST_BASE,",
        "BINANCE_SPOT_WS_BASE,",
        "BINANCE_SPOT_REST_BASE)",
        "BINANCE_SPOT_WS_BASE)",
    ] {
        assert!(!fuera.contains(c), "uso de {c} fuera de decision_spot");
    }
}
