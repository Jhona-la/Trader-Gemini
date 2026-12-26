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
        "paper-testnet" | "paper-mainnet" => {
            e.insert(
                "USE_TESTNET".into(),
                (perfil == "paper-testnet").to_string(),
            );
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
fn violaciones(filas: &[Transporte], papel: bool) -> Vec<String> {
    let mut v = Vec::new();
    for f in filas {
        if papel && matches!(f.familia, Familia::RestPrivado | Familia::WsPrivado) {
            if !matches!(f.decision, Decision::Desactivado { .. }) {
                v.push(format!("{:?} activa en papel", f.familia));
            }
            continue;
        }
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
        let v = violaciones(&filas, perfil == "paper-testnet");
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
    let v = violaciones(&filas, false);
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

#[cfg(test)]
mod papel_sin_claves {
    use super::*;
    use execution_engine::executor::OrderExecutor;
    use quantum_engine::host_oms::{OmsSession, SnapshotStatus};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    fn cuenta(perfil: &str, valor: Option<&str>) -> Result<Option<ae::CuentaPapel>, &'static str> {
        contexto(perfil).cuenta_papel(|nombre| {
            assert_eq!(nombre, "TG_SALDO_PAPEL");
            valor.map(str::to_owned)
        })
    }

    #[test]
    fn falta_saldo_sin_sustituto() {
        for perfil in ["paper-testnet", "paper-mainnet"] {
            let error = cuenta(perfil, None).unwrap_err();
            assert_eq!(error.lines().count(), 1);
            assert!(error.contains("TG_SALDO_PAPEL"));
        }
    }

    #[test]
    fn rechaza_vacio_texto_y_no_finitos_sin_repetir_el_valor() {
        for valor in ["", " ", "12 USD", "1\n2", "NaN", "inf", "-inf", "1e999"] {
            assert!(cuenta("paper-mainnet", Some(valor)).is_err(), "{valor:?}");
        }
        let error = cuenta("paper-testnet", Some("dato\nprivado")).unwrap_err();
        assert_eq!(error.lines().count(), 1);
        assert!(!error.contains("dato"));
    }

    #[test]
    fn rechaza_cero_negativos_y_exceso() {
        for valor in ["0", "-0.0", "-0.01", "1000000.01", "1000001"] {
            assert!(cuenta("paper-testnet", Some(valor)).is_err(), "{valor}");
        }
    }

    #[test]
    fn admite_fraccion_positiva_y_limite_inclusivo() {
        for perfil in ["paper-testnet", "paper-mainnet"] {
            for (texto, saldo) in [("0.01", 0.01), ("1234.56", 1234.56), ("1000000", 1e6)] {
                assert_eq!(cuenta(perfil, Some(texto)).unwrap().unwrap().saldo, saldo);
            }
        }
    }

    #[test]
    fn tarifas_vip_cero_en_fraccion_por_lado() {
        for perfil in ["paper-testnet", "paper-mainnet"] {
            let c = cuenta(perfil, Some("250")).unwrap().unwrap();
            assert_eq!(c.tarifas, (0.0002, 0.0005));
        }
    }

    fn exige_cuenta_privada(perfil: &str) {
        let ctx = contexto(perfil);
        assert!(ctx.credenciales().is_some());
        assert!(cuenta(perfil, Some("1000")).unwrap().is_none());
        assert!(cuenta(perfil, Some("invalido")).unwrap().is_none());
        for familia in [Familia::RestPrivado, Familia::WsPrivado] {
            assert!(plan(&ctx, &simbolos()).iter().any(|f| {
                f.familia == familia && matches!(f.decision, Decision::Iniciar { .. })
            }));
        }
    }

    #[test]
    fn mainnet_live_con_saldo_de_papel_sigue_exigiendo_cuenta_privada() {
        exige_cuenta_privada("mainnet-live");
    }

    #[test]
    fn demo_testnet_con_claves_y_saldo_de_papel_sigue_en_cuenta_privada() {
        exige_cuenta_privada("demo-testnet");
    }

    #[test]
    fn sin_rest_privado_ni_listen_key_con_mercado_y_reloj_activos() {
        for perfil in ["paper-testnet", "paper-mainnet"] {
            let ctx = contexto(perfil);
            assert!(ctx.credenciales().is_none());
            let filas = plan(&ctx, &simbolos());
            for familia in [Familia::RestPrivado, Familia::WsPrivado] {
                assert!(filas
                    .iter()
                    .any(|f| f.familia == familia
                        && matches!(f.decision, Decision::Desactivado { .. })));
            }
            for familia in [
                Familia::FeedPublico,
                Familia::FeedMercado,
                Familia::RelojNtp,
            ] {
                assert!(filas.iter().any(
                    |f| f.familia == familia && matches!(f.decision, Decision::Iniciar { .. })
                ));
            }
        }
    }

    fn sesion(perfil: &str) -> (OmsSession, Arc<quantum_arena::GlobalArena>) {
        let ctx = contexto(perfil);
        let c = cuenta(perfil, Some("100")).unwrap().unwrap();
        // Un intento de usar HTTP falla sin DNS ni conexión, incluso si se pierde una guarda.
        let mut ex = OrderExecutor::try_new(String::new(), String::new(), ctx.testnet())
            .unwrap()
            .con_base_de_prueba("sin-red://privado");
        ex.set_paper_trading(ctx.papel());
        let oms = OmsSession::new(
            Arc::new(arc_swap::ArcSwap::from_pointee(ex)),
            Arc::new(AtomicBool::new(false)),
        );
        let genoma = quantum_arena::SuperGenotype::new_baseline(c.tarifas.0, c.tarifas.1);
        let arena = quantum_arena::GlobalArena::from_genome_in_own_stack(c.saldo, &genoma);
        oms.initialize_arena(&arena);
        (oms, arena)
    }

    #[tokio::test]
    async fn oms_refresca_sin_agenda_privada_ni_espera_de_saldo() {
        for perfil in ["paper-testnet", "paper-mainnet"] {
            let (oms, arena) = sesion(perfil);
            for _ in 0..2 {
                let foto = oms.refresh(&arena).await;
                assert_eq!(foto.status, SnapshotStatus::Ready);
                assert_eq!((foto.adopted, foto.pending_regular_orders), (0, 0));
                assert!(arena.config.live_fee_schedule.load().is_none());
                assert_eq!(arena.config.fee_rates_for(0), Some((0.0002, 0.0005)));
                oms.check_entry(&oms.snapshot_token(), &arena).unwrap();
            }
        }
    }

    #[tokio::test]
    async fn posiciones_ordenes_y_apagado_se_resuelven_localmente() {
        for perfil in ["paper-testnet", "paper-mainnet"] {
            let (oms, arena) = sesion(perfil);
            let token = oms.snapshot_token();
            let ex = token.executor();
            assert!(ex.is_paper_trading());
            assert!(ex.fetch_position_risk().await.unwrap().is_empty());
            assert!(ex.posiciones_vigilante().await.unwrap().is_empty());
            assert!(ex.fetch_all_open_orders().await.unwrap().is_empty());
            assert!(ex.fetch_all_open_algo_orders().await.unwrap().is_empty());
            assert_eq!(
                oms.aplanar_y_confirmar_apagado(&arena).await.unwrap(),
                (0, 0)
            );
        }
    }

    #[tokio::test]
    async fn despacha_y_reconoce_la_cantidad_sin_orden_remota() {
        use execution_engine::entry_dispatch::{EntryRequest, EntryRoute};
        use quantum_engine::host_oms::entry_execution_for_host;
        for perfil in ["paper-testnet", "paper-mainnet"] {
            let (oms, arena) = sesion(perfil);
            let token = oms.snapshot_token();
            let ex = token.executor();
            let orden = EntryRequest {
                symbol: "BTCUSDT",
                is_long: true,
                quantity: 0.125,
                step_size: 0.001,
                tick_size: 0.1,
                leverage: 2,
                client_order_id: "prueba_papel",
                route: EntryRoute::Ioc { price: 100.0 },
            };
            oms.dispatch_entry(&token, ex.as_ref(), &orden, &arena)
                .await
                .unwrap();
            let remota = ex.registry().get(orden.client_order_id);
            assert!(remota.is_none());
            assert_eq!(
                entry_execution_for_host(remota.as_ref(), ex.is_paper_trading(), orden.quantity),
                Some(0.125)
            );
        }
    }

    #[test]
    fn llenado_local_y_cierre_cambian_saldo_sin_cobrar_dos_veces() {
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                use god_engine_core::{outcome_context::OutcomeContext, GodEngineCore};
                use quantum_arena::{dimensionable::ClaveReserva, position::PositionHorizon};
                let (oms, arena) = sesion("paper-mainnet");
                let mut motor = GodEngineCore::new_with_outcome_context(
                    Arc::clone(&arena),
                    OutcomeContext::ExchangeLocalEstimate,
                );
                let p = &arena.coins[0].positions.slot_2;
                assert!(p.open_with_fee(
                    true,
                    100.0,
                    1.0,
                    10.0,
                    1_000,
                    101.0,
                    99.0,
                    PositionHorizon::Continuous,
                    0.5,
                    1.0,
                    0.05
                ));
                arena.used_margin.store(10.0, Ordering::Relaxed);
                let generation = p.snapshot().unwrap().generation;
                let clave = ClaveReserva {
                    coin_id: 0,
                    slot: 2,
                    generation,
                };
                let mut libro = arena.config.entry_publication_gate.lock().unwrap();
                libro.reservar(&arena, clave, 0.05);
                assert_eq!(arena.unified_capital.load(Ordering::Acquire), 99.95);
                let papel = oms.snapshot_token().executor().is_paper_trading();
                let qty =
                    quantum_engine::host_oms::entry_execution_for_host(None, papel, 1.0).unwrap();
                assert_eq!(qty, 1.0);
                let devuelta = p
                    .confirmar_llenado_generation(generation, qty, &arena.used_margin)
                    .unwrap();
                libro.ejecutar(&arena, clave, devuelta, None);
                drop(libro);
                assert!(p.exchange_confirmed.load(Ordering::Acquire));
                let (_, cierre, _) = motor
                    .process_tick_dual(0, 98.5, 98.51, 5.0, 5.0, 2_000, &[0.0; 54], true, false);
                let (_, neto, _) = cierre.expect("el precio cruzó el stop");
                assert!(neto < -0.05);
                assert!(
                    (arena.unified_capital.load(Ordering::Acquire) - (100.0 + neto)).abs() < 1e-9
                );
            })
            .unwrap()
            .join()
            .unwrap();
    }

    // El plan de transportes por sí solo no controla las llamadas directas de main.
    #[test]
    fn el_host_resuelve_la_cuenta_antes_del_rest_y_omite_las_tareas_privadas() {
        let fuente = produccion(HOST);
        let host = fuente
            .lines()
            .filter(|s| !s.trim_start().starts_with("//"))
            .flat_map(str::split_whitespace)
            .collect::<Vec<_>>()
            .join(" ");
        let antes = |local: &str, remoto: &str| {
            assert!(
                host.find(local).expect(local) < host.find(remoto).expect(remoto),
                "{remoto} precede a {local}"
            );
        };
        antes("contexto_arranque.cuenta_papel(", "OrderExecutor::try_new(");
        for lectura in [
            ".fetch_account_uso_cartera()",
            ".fetch_account_cartera_completa()",
        ] {
            antes("break (cuenta.saldo, cuenta.saldo);", lectura);
        }
        antes(
            "cuenta.tarifas } else if let Some(first_sym)",
            ".fetch_commission_rate(first_sym)",
        );
        for condicion in [
            "let privada = cuenta_papel.is_none();",
            "order_executor.set_paper_trading(contexto_arranque.papel());",
            "if privada { let streamer = execution_engine::user_data_stream::UserDataStreamer::new(",
            "if privada { let puente_rs =",
            "if privada { let puente_brk =",
            "if privada { let omni_wd =",
            "if privada { let rx_rest =",
            "let newly_transitioned = privada && is_trading_allowed && !has_transitioned;",
        ] {
            assert!(host.contains(condicion), "falta la condición del host {condicion}");
        }
    }
}
