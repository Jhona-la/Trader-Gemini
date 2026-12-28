//! Contrato sin red exterior. Mismo montaje OMS/HTTP que capital_v4l_host_contract.
//! El lazo privado del binario se comprueba con anclas. Las peticiones, el OMS,
//! el ejecutor, la geometría, los votos y los cálculos del vigilante son reales.
use arc_swap::ArcSwap;
use execution_engine::entry_dispatch::{EntryRequest, EntryRoute, ENTRY_RECOVERY_DEADLINE};
use execution_engine::executor::{ExecutionProvider, OrderExecutor, SymbolFilter};
use execution_engine::freno_temporal::{tras_bracket_fallido, TrasBracketFallido};
use execution_engine::reconciliation::{cantidad_abierta_del_lado, PositionRiskEntry};
use execution_engine::vigilante::{cobertura_verificada, proponer_stop, stop_tardio};
use god_engine_core::{entry_reservation::EntryReservation, GodEngineCore};
use omniscient_registry::OmniscientRegistry;
use quantum_arena::{position::PositionHorizon, FeeSchedule, GlobalArena, SymbolFees};
use quantum_engine::host_oms::{
    resolver_resultado_de_entrada, DesenlaceDeEntrada, EntrySettlement, OmsSession,
};
use risk_engine::tp_sl::{compute_tp_sl_with_target_rr, TpSlInputs};
use serde_json::{json, Value};
use signal_engine::orchestrator::TensorVoteOrchestrator;
use std::collections::HashMap;
use std::process::Command;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;
use strategy_core::{QuantumStrategy, SignalType};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

const SIMBOLO: &str = "BTCUSDT";
const PEDIDA: f64 = 0.010;
const MITAD: f64 = 0.005;
const PRECIO: f64 = 1000.0;
const PASO: f64 = 0.001;
const TICK: f64 = 0.1;
const INICIO: u64 = 1_700_000_000_000;
const TAU: u64 = 17_592_186;

#[test]
fn f2_cinco_juntos() {
    const HIJO: &str = "PRUEBA_F2_CINCO_HIJO";
    const ACTIVAS: [(&str, &str); 5] = [
        ("TG_COBERTURA_VERIFICADA", "1"),
        ("TG_STOP_ANTES_DE_LIQUIDAR", "1"),
        ("TG_FILTRO_IOC", "1"),
        ("TG_SIGMA_PREVISTA", "1"),
        ("TG_CONSENSO", "voces"),
    ];
    const APAGADAS: [&str; 3] = [
        "TG_OBJETIVO_PACIENTE",
        "TG_DIRECCION_SEIS",
        "TG_CONGELAR_DESCUADRE",
    ];
    if std::env::var_os(HIJO).is_none() {
        let mut hijo = Command::new(std::env::current_exe().unwrap());
        hijo.args(["--exact", "f2_cinco_juntos", "--nocapture"])
            .env(HIJO, "1")
            .envs(ACTIVAS)
            .env("RUST_MIN_STACK", "33554432")
            .env("NO_PROXY", "127.0.0.1")
            .env("no_proxy", "127.0.0.1");
        for nombre in APAGADAS {
            hijo.env_remove(nombre);
        }
        let salida = hijo.output().unwrap();
        let texto = String::from_utf8_lossy(&salida.stdout);
        assert!(
            salida.status.success() && texto.contains("F2_FIN_AMBOS_CASOS"),
            "hijo {:?}\n{texto}\n{}",
            salida.status,
            String::from_utf8_lossy(&salida.stderr)
        );
        return;
    }
    for (nombre, valor) in ACTIVAS {
        assert_eq!(std::env::var(nombre).unwrap(), valor);
    }
    for nombre in APAGADAS {
        assert!(std::env::var_os(nombre).is_none());
    }
    verificar_cableado();
    quantum_arena::symbols::update_dynamic_universe(vec![SIMBOLO.into(), "ETHUSDT".into()]);
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            for rechazo in [false, true] {
                tokio::time::timeout(Duration::from_secs(30), caso(rechazo))
                    .await
                    .expect("caso bloqueado");
            }
        });
    println!("F2_FIN_AMBOS_CASOS");
}

// El ejecutor recibe una cantidad, desconoce la reserva. Una mutación sólo en
// god_engine también debe fallar, aunque el ejecutor y el doble sigan intactos.
fn verificar_cableado() {
    let fuente: String = include_str!("../src/bin/god_engine.rs")
        .lines()
        .map(|l| l.split("//").next().unwrap())
        .flat_map(str::split_whitespace)
        .collect();
    for ancla in [
        r#"std::env::var("TG_COBERTURA_VERIFICADA").as_deref()==Ok("1")"#,
        "vigilante::cobertura_verificada(algos,symbol,is_long,dual)?",
        r#"reponer:matches!(std::env::var("TG_STOP_ANTES_DE_LIQUIDAR").as_deref(),Ok("1"))"#,
        r#"std::env::var("TG_SIGMA_PREVISTA").ok().as_deref()"#,
        r#"letcomprobar=std::env::var("TG_FILTRO_IOC").as_deref()==Ok("1");"#,
        "ruta_ioc_de_entrada(comprobar,sym_filter,final_qty,raw_ioc_price,ioc_price,final_is_long,)",
        "letdesenlace=quantum_engine::host_oms::resolver_resultado_de_entrada(",
        "DesenlaceDeEntrada::Confirmada{ejecutada,envio_ambiguo:false}=>ejecutada,",
        "letcantidad_llenada=ejecutada.min(final_qty.abs());",
        "forretryin1..=3{",
        "letqty_intent=cantidad_llenada;",
        "Some(real)ifreal>0.0=>real.min(qty_intent),",
        "entry_executor.execute_oco_order(&parsed_sym_str,final_is_long,qty_bracket,",
        "tras_bracket_fallido(&errores_bracket)",
        "letclose_qty=matchentry_executor.fetch_position_risk().await",
        "execute_reduce_only_market_with_reconciliation(&parsed_sym_str,is_long_close,close_qty,",
        "ifclose_res.is_ok(){ifletErr(ce)=entry_executor.cancel_position_oco_orders(",
        // El stop que caería detrás de la liquidación: se revisa antes de mandarlo y, con otro precio, va suelto
        "letpaciente=entry_executor.usa_objetivo_paciente();",
        "letrevisar_alta=control_alta.reponer&&!paciente;",
        "matchalta.stop_inicial(dual,order_sl_price,dyn_tick_size){Ok(precio)=>marca=precio,",
        "ifletSome(precio)=marca{",
    ] {
        assert!(fuente.contains(ancla), "revisar contrato privado del host: {ancla}");
    }
}

// Dos voces de compra y una escala de venta, como en consenso_voces_contract.
struct Voz(&'static str);
impl QuantumStrategy for Voz {
    fn name(&self) -> &str {
        self.0
    }
    fn init(&mut self, _: Arc<OmniscientRegistry>) -> Result<(), String> {
        Ok(())
    }
    fn evaluate(&self) -> f64 {
        0.9
    }
}

fn preparar_entrada(arena: &Arc<GlobalArena>) -> (EntryRequest<'static>, f64, f64) {
    let mut nucleo = GodEngineCore::new(Arc::clone(arena));
    assert!(quantum_engine::sigma_prevista::encendida(
        std::env::var("TG_SIGMA_PREVISTA").ok().as_deref()
    ));
    let moneda = &arena.coins[0];
    moneda.publicar_sigma_prevista([0.008, 0.016, 0.032], INICIO);
    for t in [INICIO, INICIO + 1000] {
        nucleo.process_event(
            0, true, false, false, PRECIO, 1.0, 999.9, 1000.1, 5.0, 5.0, 0.0, 0.0, t, false,
            &[0.0; 54], false,
        );
    }
    let sigma = moneda
        .sigma_forecast_at(TAU as f64)
        .expect("previsión de 4,9 h");
    assert!((sigma - 0.016).abs() < 0.00002);
    arena
        .registry
        .set_for_coin(0, "consenso_espectral_dominante", -0.9);
    arena
        .registry
        .set_for_coin(0, "consenso_espectral_tau", 60_000.0);
    let mut voces = TensorVoteOrchestrator::new(Arc::clone(arena));
    assert!(voces.solo_voces() && nucleo.escala_que_hablo(0).is_none());
    for nombre in ["A", "B"] {
        voces
            .try_add_strategy(Box::new(Voz(nombre)))
            .expect("registrar voz");
    }
    let voto = voces.evaluate_continuous_consensus_for_coin(0, SIMBOLO);
    assert_eq!(voto.signal, SignalType::Long);
    let largo = voto.signal == SignalType::Long;
    let bandas = compute_tp_sl_with_target_rr(
        TpSlInputs {
            tau_ms: TAU as f64,
            atr_ratio: 0.001,
            hurst: 0.5,
            roundtrip_fee: 0.001,
            sl_atr_multiplier: 2.0,
            sigma_forecast: Some(sigma),
        },
        2.0,
    );
    let filtro = SymbolFilter {
        tick_size: TICK,
        step_size: PASO,
        min_qty: PASO,
        min_notional: 5.0,
        ..Default::default()
    };
    let crudo = PRECIO + 1.25;
    let limite = OrderExecutor::round_price_to_tick(crudo, TICK, !largo);
    let valido =
        |cantidad| OrderExecutor::ioc_coincide_con_filtro(filtro, cantidad, crudo, limite, largo);
    assert!(valido(PEDIDA) && !valido(PASO));
    let pedido = EntryRequest {
        symbol: SIMBOLO,
        is_long: largo,
        quantity: PEDIDA,
        step_size: PASO,
        tick_size: TICK,
        leverage: 1,
        client_order_id: "cL_cinco",
        route: EntryRoute::Ioc { price: limite },
    };
    (
        pedido,
        PRECIO * (1.0 + bandas.tp_pct),
        PRECIO * (1.0 - bandas.sl_pct),
    )
}

// La respuesta HTTP se decide por ruta y por tipo. El orden de los dos POST
// concurrentes no decide cuál falla. Los GET sólo devuelven órdenes aceptadas.
#[derive(Default)]
struct BinanceLocal {
    rechazar_stop: bool,
    posicion: f64,
    vivas: Vec<Value>,
    entradas: usize,
    cierres: usize,
    rechazos: usize,
    objetivos_retirados: usize,
    purgas: usize,
}

impl BinanceLocal {
    fn responder(
        &mut self,
        metodo: &str,
        ruta: &str,
        datos: &HashMap<String, String>,
    ) -> (u16, Value) {
        let cuerpo = match (metodo, ruta) {
            ("POST", "/fapi/v1/leverage") => {
                json!({"symbol":SIMBOLO,"leverage":1,"maxNotionalValue":"1000000"})
            }
            ("POST", "/fapi/v1/order") => {
                let solicitada: f64 = datos["quantity"].parse().unwrap();
                let cierre = datos.get("reduceOnly").is_some_and(|v| v == "true");
                let (estado, ejecutada, numero) = if cierre {
                    assert_eq!(datos["side"], "SELL");
                    assert_eq!(datos["type"], "MARKET");
                    assert_eq!(solicitada, self.posicion, "cerrar el lado real");
                    self.cierres += 1;
                    self.posicion = 0.0;
                    ("FILLED", solicitada, 42)
                } else {
                    assert_eq!(datos["side"], "BUY");
                    assert_eq!(datos["timeInForce"], "IOC");
                    assert_eq!(datos["newOrderRespType"], "RESULT");
                    assert_eq!(solicitada, PEDIDA);
                    self.entradas += 1;
                    let ejecutada = if self.rechazar_stop { PEDIDA } else { MITAD };
                    self.posicion += ejecutada;
                    (
                        if ejecutada < solicitada {
                            "EXPIRED"
                        } else {
                            "FILLED"
                        },
                        ejecutada,
                        41,
                    )
                };
                json!({"symbol":SIMBOLO,"orderId":numero,"clientOrderId":datos["newClientOrderId"],
                    "type":datos["type"],"side":datos["side"],"status":estado,"positionSide":"BOTH",
                    "origQty":solicitada,"executedQty":ejecutada,"avgPrice":PRECIO,"price":PRECIO,
                    "cumQuote":ejecutada * PRECIO,"reduceOnly":cierre,"updateTime":INICIO+2000})
            }
            ("GET", "/fapi/v2/positionRisk" | "/fapi/v3/positionRisk") => {
                // Tras la primera protección se acerca el límite real de liquidación.
                let limite = if self
                    .vivas
                    .iter()
                    .any(|o| o["clientAlgoId"] == "entrada_1_SL")
                {
                    990.0
                } else {
                    900.0
                };
                json!([{"symbol":SIMBOLO,"positionSide":"BOTH","positionAmt":self.posicion,
                    "entryPrice":PRECIO,"leverage":1,"markPrice":PRECIO,"liquidationPrice":limite,
                    "unRealizedProfit":"0","marginType":"cross","updateTime":INICIO+2000,"adl":1}])
            }
            ("POST", "/fapi/v1/algoOrder") => {
                let tipo = &datos["type"];
                let id = &datos["clientAlgoId"];
                let cantidad: f64 = datos["quantity"].parse().unwrap();
                assert_eq!(datos["side"], "SELL");
                assert_eq!(datos["reduceOnly"], "true");
                assert!(self.posicion > 0.0, "protección sobre un lado plano");
                if id.starts_with("entrada_") {
                    // Oráculo independiente de min(posición, pedido). Ambos valen 0,010.
                    assert_eq!(
                        cantidad,
                        if self.rechazar_stop { PEDIDA } else { MITAD },
                        "{id}: se protegió el pedido en vez del llenado"
                    );
                }
                if self.rechazar_stop && tipo == "STOP_MARKET" {
                    self.rechazos += 1;
                    return (
                        400,
                        json!({"code":-2022,"msg":"ReduceOnly Order is rejected."}),
                    );
                }
                assert!(!self
                    .vivas
                    .iter()
                    .any(|o| o["clientAlgoId"].as_str() == Some(id.as_str())));
                let orden = json!({"symbol":SIMBOLO,"algoId":7001+self.vivas.len(),"clientAlgoId":id,
                    "orderType":tipo,"algoStatus":"NEW","positionSide":"BOTH","side":"SELL",
                    "reduceOnly":true,"quantity":cantidad,"triggerPrice":datos["triggerPrice"],
                    "workingType":datos.get("workingType").map(String::as_str).unwrap_or("CONTRACT_PRICE")});
                self.vivas.push(orden.clone());
                orden
            }
            ("GET", "/fapi/v1/openAlgoOrders") => json!(self.vivas),
            ("DELETE", "/fapi/v1/algoOrder") => {
                let id = &datos["clientAlgoId"];
                let i = self
                    .vivas
                    .iter()
                    .position(|o| o["clientAlgoId"].as_str() == Some(id.as_str()))
                    .unwrap();
                let retirada = self.vivas.remove(i);
                assert_eq!(
                    retirada["orderType"], "TAKE_PROFIT_MARKET",
                    "se retiró el stop"
                );
                self.objetivos_retirados += 1;
                json!({"code":200})
            }
            ("GET", "/fapi/v1/positionSide/dual") => json!({"dualSidePosition":false}),
            ("GET", "/fapi/v1/openOrders") => json!([]),
            ("DELETE", "/fapi/v1/allOpenOrders") => {
                assert_eq!(self.posicion, 0.0);
                self.purgas += 1;
                json!({"code":200})
            }
            ("DELETE", "/fapi/v1/algoOpenOrders") => {
                assert_eq!(self.posicion, 0.0, "purga con saldo vivo");
                assert_eq!(self.purgas, 1, "primero las regulares");
                self.purgas += 1;
                self.vivas.clear();
                json!({"code":200})
            }
            _ => panic!("petición inesperada {metodo} {ruta}"),
        };
        (200, cuerpo)
    }

    async fn servir(&mut self, puerto: TcpListener) {
        loop {
            let (conexion, _) = puerto.accept().await.unwrap();
            let mut lector = BufReader::new(conexion);
            let mut cabecera = String::new();
            while !cabecera.ends_with("\r\n\r\n") {
                assert_ne!(lector.read_line(&mut cabecera).await.unwrap(), 0);
            }
            let mut campos = cabecera.split_whitespace();
            let metodo = campos.next().unwrap();
            let (ruta, consulta) = campos.next().unwrap().split_once('?').unwrap();
            let datos = url::form_urlencoded::parse(consulta.as_bytes())
                .into_owned()
                .collect();
            let (codigo, cuerpo) = self.responder(metodo, ruta, &datos);
            let estado = if codigo == 200 {
                "200 OK"
            } else {
                "400 Bad Request"
            };
            let cuerpo = cuerpo.to_string();
            let r = format!("HTTP/1.1 {estado}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{cuerpo}", cuerpo.len());
            lector.get_mut().write_all(r.as_bytes()).await.unwrap();
        }
    }
}

async fn caso(rechazo: bool) {
    let puerto = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", puerto.local_addr().unwrap());
    let anterior = if rechazo { 0.0 } else { MITAD };
    let mut bolsa = BinanceLocal {
        rechazar_stop: rechazo,
        posicion: anterior,
        ..Default::default()
    };
    // Al terminar el caso se sueltan el listener y la última conexión, incluso si falla.
    tokio::select! {
        _ = bolsa.servir(puerto) => panic!("se detuvo el servidor local"),
        _ = operar_en_doble(&base, anterior, rechazo) => {}
    }
    assert_eq!((bolsa.entradas, bolsa.cierres, bolsa.posicion), (1, 1, 0.0));
    assert!(bolsa.vivas.is_empty());
    assert_eq!(
        (bolsa.rechazos, bolsa.objetivos_retirados, bolsa.purgas),
        if rechazo { (6, 3, 0) } else { (0, 0, 2) }
    );
}

async fn operar_en_doble(base: &str, anterior: f64, rechazo: bool) {
    let arena = GlobalArena::build_in_own_stack(100.0);
    let (pedido, tp, sl) = preparar_entrada(&arena);
    let ejecutor =
        Arc::new(OrderExecutor::new(String::new(), String::new(), true).con_base_de_prueba(base));
    ejecutor.is_hedge_mode.store(false, Ordering::SeqCst);
    assert!(!ejecutor.usa_objetivo_paciente() && !ejecutor.is_paper_trading());
    let sesion = Arc::new(OmsSession::new(
        Arc::new(ArcSwap::from(Arc::clone(&ejecutor))),
        Arc::new(AtomicBool::new(false)),
    ));
    let token = sesion.snapshot_token();
    let universo = quantum_arena::symbols::get_active_universe_ref();
    let mut filas = ejecutor.fetch_position_risk().await.unwrap();
    filas.extend(
        universo
            .iter()
            .filter(|s| !s.eq_ignore_ascii_case(SIMBOLO))
            .map(|s| PositionRiskEntry {
                symbol: s.to_uppercase(),
                position_side: "BOTH".into(),
                ..Default::default()
            }),
    );
    for t in [INICIO, INICIO + 1000] {
        let tarifas = universo
            .iter()
            .map(|s| SymbolFees {
                symbol: s.to_string(),
                maker: 0.0,
                taker: 0.0003,
            })
            .collect();
        let tarifas = FeeSchedule::new(token.generation(), tarifas).map_err(|e| format!("{e:?}"));
        let foto = sesion.apply_snapshot(
            &token,
            Ok(filas.clone()),
            Ok(Vec::new()),
            tarifas,
            &arena,
            t,
        );
        if t != INICIO {
            assert_eq!(foto.unresolved, 0, "{foto:?}");
        }
    }
    if anterior > 0.0 {
        ejecutor
            .execute_oco_order(SIMBOLO, true, anterior, 1200.0, 995.0, PASO, TICK, "previa")
            .await
            .unwrap();
    }
    let posiciones = &arena.coins[0].positions;
    let slot = posiciones
        .slots()
        .iter()
        .position(|p| !p.is_open())
        .unwrap();
    let ranura = posiciones.get_slot(slot);
    let margen_antes = arena.used_margin.load(Ordering::Relaxed);
    assert!(ranura.open_with_tau_and_fee(
        true,
        PRECIO,
        PEDIDA,
        10.0,
        INICIO + 1500,
        tp,
        sl,
        PositionHorizon::Continuous,
        0.7,
        0.8,
        0.003,
        TAU
    ));
    arena.used_margin.fetch_add(10.0, Ordering::Relaxed);
    let reserva = EntryReservation {
        coin_id: 0,
        slot,
        generation: ranura.generation.load(Ordering::Acquire),
        symbol: SIMBOLO.into(),
    };
    {
        let mut libro = arena.config.entry_publication_gate.lock().unwrap();
        libro.activar(&arena);
        libro.saldo_aceptado(&arena, 100.0, Some(INICIO));
        arena.capital_incompleto.store(false, Ordering::Release);
        let capital = Some(arena.unified_capital.load(Ordering::Relaxed));
        assert!(libro.admite(&arena, capital));
        libro.reservar_con_base(&arena, reserva.clave(), 0.003, capital);
    }
    let permiso = sesion.begin_entry_task(&token, &arena).unwrap();
    let _turno = EntrySettlement::acquire(reserva.clone(), true).await;
    let envio = sesion
        .dispatch_entry_reservada(
            &token,
            ejecutor.as_ref(),
            &pedido,
            &arena,
            Some(reserva.clave()),
        )
        .await;
    assert!(envio.is_ok(), "{envio:?}");
    let resultado = resolver_resultado_de_entrada(
        envio,
        &sesion,
        &token,
        &arena,
        &ejecutor,
        &reserva,
        pedido.client_order_id,
        pedido.quantity,
        ENTRY_RECOVERY_DEADLINE,
    )
    .await;
    let DesenlaceDeEntrada::Confirmada {
        ejecutada,
        envio_ambiguo: false,
    } = resultado
    else {
        panic!("entrada sin confirmar: {resultado:?}");
    };
    let esperada = if rechazo { PEDIDA } else { MITAD };
    assert_eq!(ejecutada, esperada);
    assert!(ranura.exchange_confirmed.load(Ordering::Acquire));
    assert_eq!(ranura.quantity.load(Ordering::Relaxed), esperada);
    assert!(
        (arena.used_margin.load(Ordering::Relaxed) - margen_antes - esperada * PRECIO).abs() < 1e-9
    );

    let mut errores = Vec::new();
    for intento in 1..=3 {
        let foto = ejecutor.fetch_position_risk().await.unwrap();
        assert!(cantidad_abierta_del_lado(&foto, SIMBOLO, true).is_some());
        let foto = ejecutor.fetch_position_risk().await.unwrap();
        let real = cantidad_abierta_del_lado(&foto, SIMBOLO, true).unwrap();
        assert_eq!(real, anterior + ejecutada);
        let cantidad = real.min(ejecutada.min(pedido.quantity.abs()));
        let id = format!("entrada_{intento}");
        let par = ejecutor
            .execute_oco_order(SIMBOLO, true, cantidad, tp, sl, PASO, TICK, &id)
            .await;
        if !rechazo {
            par.unwrap();
            break;
        }
        let error = par.unwrap_err();
        assert!(error.contains("-2022"), "{error}");
        errores.push(error);
        let vivas = ejecutor.fetch_open_algo_orders(SIMBOLO).await.unwrap();
        assert!(vivas.is_empty(), "el TP solo no protege: {vivas:?}");
    }
    if rechazo {
        assert_eq!(errores.len(), 3);
        assert_eq!(
            tras_bracket_fallido(&errores),
            TrasBracketFallido::CierreDeEmergencia
        );
        let foto = ejecutor.fetch_position_risk().await.unwrap();
        let saldo = cantidad_abierta_del_lado(&foto, SIMBOLO, true).unwrap();
        ejecutor
            .execute_reduce_only_market_with_reconciliation(SIMBOLO, true, saldo, PASO)
            .await
            .unwrap();
        ejecutor
            .cancel_position_oco_orders(SIMBOLO, true)
            .await
            .unwrap();
    } else {
        comprobar_refuerzo(&ejecutor).await;
    }
    assert!(EntrySettlement::release_for(&reserva));
    assert!(!EntrySettlement::release_for(&reserva));
    drop(permiso);

    execution_engine::aplanado_inmune::marcar_lock_fijo(&arena, &ejecutor);
    let _apagado = quantum_arena::protection_health::begin_flatten();
    assert!(quantum_arena::protection_health::try_begin_audit().is_none());
    let conteos = sesion.aplanar_y_confirmar_apagado(&arena).await.unwrap();
    assert_eq!(conteos, if rechazo { (0, 0) } else { (2, 1) });
    assert!(sesion.check_entry(&token, &arena).is_err());
    assert!(ejecutor
        .fetch_open_algo_orders(SIMBOLO)
        .await
        .unwrap()
        .is_empty());
    assert!(ejecutor
        .fetch_position_risk()
        .await
        .unwrap()
        .iter()
        .all(|p| !p.is_open()));
}

async fn comprobar_refuerzo(ejecutor: &OrderExecutor) {
    let foto = ejecutor.posiciones_vigilante().await.unwrap();
    let p = foto.iter().find(|p| p.symbol == SIMBOLO).unwrap();
    let vivas = ejecutor.fetch_open_algo_orders(SIMBOLO).await.unwrap();
    let cobertura = |filas| cobertura_verificada(Ok(filas), SIMBOLO, true, false);
    assert_eq!(
        cobertura(vivas.clone()).unwrap(),
        (p.position_amt, p.position_amt)
    );
    let nuevas: Vec<_> = vivas
        .iter()
        .filter(|a| a.client_algo_id.starts_with("entrada_"))
        .cloned()
        .collect();
    assert_eq!(nuevas.len(), 2);
    assert_eq!(cobertura(nuevas.clone()).unwrap(), (MITAD, MITAD));
    let (tardia, resto) =
        stop_tardio(p, &vivas).expect("al subir la liquidación sólo llega tarde la última");
    assert_eq!(tardia.client_algo_id, "entrada_1_SL");
    assert_eq!(resto, MITAD);
    let mut duplicadas = nuevas;
    duplicadas.push(tardia.clone());
    assert!(
        cobertura(duplicadas).is_err(),
        "un SL repetido no acredita dos cierres"
    );
    let precio = proponer_stop(true, p.liquidation_price, p.precio_marca, TICK).unwrap();
    assert!((precio - 990.2).abs() < 1e-9);
    ejecutor
        .place_algo_leg(
            SIMBOLO,
            true,
            "STOP_MARKET",
            resto,
            precio,
            PASO,
            TICK,
            &format!("wdSL_liq_{}", tardia.algo_id),
            true,
            true,
        )
        .await
        .unwrap();
    let despues = ejecutor.fetch_open_algo_orders(SIMBOLO).await.unwrap();
    assert_eq!(despues.len(), vivas.len() + 1);
    assert!(despues.iter().any(|a| a.algo_id == tardia.algo_id));
    assert!(despues
        .iter()
        .any(|a| a.referencia == "MARK_PRICE" && a.quantity == MITAD && a.trigger_price == precio));
    assert!(
        stop_tardio(p, &despues).is_none(),
        "la relectura no debe duplicar el refuerzo"
    );
}
