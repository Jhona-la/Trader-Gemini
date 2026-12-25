use execution_engine::{
    colateral_index::{CatalogoColateral, OrigenPrecio, PrecioColateral},
    execution_evidence::{
        parse_account_cartera_uso, parse_account_lectura, CuentaUsoCartera, RECHAZO_3A_CARTERA,
    },
    executor::OrderExecutor,
    puente_cuenta::{
        CapitalCartera, EventoCartera, FilaPosicionCartera, FilaSaldoActivo, PuenteCuenta,
    },
};
use quantum_arena::{
    dimensionable::ClaveReserva, position::PositionHorizon, state::MargenCarteraPublicado,
    GlobalArena,
};
use quantum_engine::host_oms::{
    cartera::FrenoCartera, comprobar_margen_cartera, GuardaDiariaHost, OmsSession, PasoDelFreno,
    PicoDelInmune,
};
use risk_engine::{drawdown::freno_duro, orchestrator::PortfolioOrchestrator};
use serde_json::json;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

const MARCA: u64 = 1_000;
const SALDO_USDT: f64 = 100.0;
const PRECIO_BTC_BID: f64 = 90.0;

fn leer(
    usdt: f64,
    btc: f64,
    elegible: bool,
    multi: bool,
    disponible: Option<f64>,
    upnl: f64,
) -> String {
    let posiciones = if upnl == 0.0 {
        json!([])
    } else {
        json!([{"symbol":"BTCUSDT","positionSide":"LONG","positionAmt":"1",
                "unrealizedProfit":upnl, "marginAsset":"USDT","updateTime":MARCA}])
    };
    json!({
        "multiAssetsMargin": multi,
        "updateTime": MARCA,
        "totalWalletBalance": usdt + btc * 100.0,
        "totalMarginBalance": usdt + btc * PRECIO_BTC_BID + upnl,
        "availableBalance": disponible,
        "assets": [
            {"asset":"USDT","walletBalance":usdt,"marginAvailable":true,"updateTime":MARCA},
            {"asset":"BTC","walletBalance":btc,"marginAvailable":elegible,"updateTime":MARCA}
        ],
        "positions": posiciones
    })
    .to_string()
}

fn catalogo(btc: bool) -> CatalogoColateral {
    catalogo_con_bid_btc(btc.then_some(PRECIO_BTC_BID))
}

fn catalogo_con_bid_btc(bid_btc: Option<f64>) -> CatalogoColateral {
    let ventana = CatalogoColateral::ventana_frescura_rest();
    let mut c = CatalogoColateral::con_ventanas(ventana, ventana);
    let fila = |activo: &str, index: f64, bid_rate: f64| PrecioColateral {
        activo: activo.into(),
        simbolo: format!("{activo}USD"),
        index,
        bid_buffer: 1.0 - bid_rate / index,
        ask_buffer: 0.0,
        bid_rate,
        ask_rate: index,
        marca_exchange_ms: MARCA,
        recibido_mono: Instant::now(),
        origen: OrigenPrecio::Rest,
    };
    assert!(c.insertar(fila("USDT", 1.0, 1.0)));
    if let Some(bid) = bid_btc {
        assert!(c.insertar(fila("BTC", 100.0, bid)));
    }
    c
}

fn arrancar(
    cuenta: &CuentaUsoCartera,
    catalogo: &CatalogoColateral,
) -> Result<CapitalCartera, String> {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    let ticket = puente.ticket_uso_cartera(|| MARCA);
    puente.aceptar_semilla_uso_cartera(ticket, 0, cuenta, MARCA, catalogo)
}

fn arena() -> Arc<GlobalArena> {
    let arena = GlobalArena::build_in_own_stack(SALDO_USDT);
    arena
        .config
        .margin_cushion_pct
        .store(0.80, Ordering::Release);
    arena
        .config
        .entry_publication_gate
        .lock()
        .expect("libro")
        .activar(&arena);
    arena
}

/// Registra el spec del slot 0. Idempotente: update_registry reemplaza el mismo símbolo.
fn registrar_spec_del_slot_cero() {
    quantum_arena::symbol_registry::update_registry(vec![
        quantum_arena::symbol_registry::get_official_binance_spec("BTCUSDT"),
    ]);
}

#[test]
fn cartera5_f1_conserva_3a_saldo_y_margen_legacy() {
    registrar_spec_del_slot_cero();
    let texto = leer(SALDO_USDT, 10.0, true, true, Some(1.0), 0.0);
    let (_, l) = parse_account_lectura(&texto).expect("lectura F1");
    assert_eq!(l.saldo, SALDO_USDT);
    assert!(l.rechazo_arranque.is_none());
    let (_, cero) =
        parse_account_lectura(&leer(0.0, 10.0, true, true, Some(1.0), 0.0)).expect("3a legacy");
    assert!(cero
        .rechazo_arranque
        .expect("rechaza 3a USDT")
        .contains("saldo de USDT 0"));
    let arena = arena();
    arena
        .config
        .entry_publication_gate
        .lock()
        .expect("libro F1")
        .saldo_aceptado(&arena, l.saldo, l.tiempo_saldo_ms);
    assert_eq!(arena.unified_capital.load(Ordering::Acquire), SALDO_USDT);

    let orq = PortfolioOrchestrator::new(&arena);
    let spec = quantum_arena::symbol_registry::try_spec(0).expect("spec");
    let legado = orq.available_margin_headroom(true, spec.min_notional);
    assert!(legado > 0.0);
    arena.publicar_margen_cartera(Some(MargenCarteraPublicado {
        disponible: 1.0,
        corte_ms: MARCA,
        sesion: 0,
    }));
    assert_eq!(
        orq.available_margin_headroom(true, spec.min_notional)
            .to_bits(),
        legado.to_bits()
    );
}

#[test]
fn cartera5_f2_colateral_siembra_core_y_descuenta_reservas() {
    let texto = leer(SALDO_USDT, 10.0, true, true, Some(500.0), -10.0);
    let cuenta = parse_account_cartera_uso(&texto).expect("cuenta F2");
    let c = catalogo(true);
    let valor = arrancar(&cuenta, &c).expect("semilla F2");
    assert_eq!(valor.equity, SALDO_USDT + 10.0 * PRECIO_BTC_BID - 10.0);
    assert_eq!(valor.saldo_bruto, valor.equity);

    let ganancia =
        parse_account_cartera_uso(&leer(SALDO_USDT, 10.0, true, true, Some(500.0), 10.0))
            .expect("cuenta");
    let base = arrancar(&ganancia, &c).expect("semilla");
    assert_eq!(base.saldo_bruto, SALDO_USDT + 10.0 * PRECIO_BTC_BID);
    assert!(base.saldo_bruto < base.equity);

    let executor = OrderExecutor::new(String::new(), "offline-contract".into(), true);
    let oms = OmsSession::new(
        Arc::new(arc_swap::ArcSwap::from_pointee(executor)),
        Arc::new(AtomicBool::new(false)),
    );
    let token = oms.snapshot_token();
    let puente = Arc::new(PuenteCuenta::con_sesion(token.generation()));
    let arena = arena();
    arena.cartera_uso.store(true, Ordering::Release);
    puente.activar_uso_cartera();
    puente.abrir_socket(puente.era()).expect("handshake");
    puente.activar_cartera_v5();
    recibir_en(
        &puente,
        token.generation(),
        &cuenta,
        MARCA,
        MARCA,
        Some(MARCA),
    )
    .expect("REST");
    let motor = FrenoCartera::nuevo(&puente, Arc::new(Mutex::new(c)));
    let espejo = AtomicU64::new(0);
    assert!(motor.publicar_uso_cartera(&oms, &arena, &espejo));
    assert_eq!(
        f64::from_bits(espejo.load(Ordering::Acquire)),
        valor.saldo_bruto
    );
    let mut libro = arena.config.entry_publication_gate.lock().expect("libro");
    libro.reservar(
        &arena,
        ClaveReserva {
            coin_id: 0,
            slot: 0,
            generation: 1,
        },
        2.0,
    );
    assert_eq!(
        arena.unified_capital.load(Ordering::Acquire),
        valor.saldo_bruto - 2.0
    );
}

#[test]
fn cartera5_f2_incompleta_veta_y_rechaza_una_rest_obsoleta() {
    let cuenta = parse_account_cartera_uso(&leer(SALDO_USDT, 10.0, true, true, Some(500.0), 0.0))
        .expect("cuenta");
    assert!(arrancar(&cuenta, &catalogo(false))
        .expect_err("sin BTCUSD")
        .contains(RECHAZO_3A_CARTERA));

    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    puente.abrir_socket(puente.era()).expect("handshake");
    recibir_en(&puente, 0, &cuenta, MARCA, MARCA, Some(MARCA)).expect("REST autorizada");
    assert!(puente.con_capital_cartera(&catalogo(true), |_, _, c| c.is_some()));
    let mut siguiente = cuenta.clone();
    siguiente.corte_cuenta_ms = Some(MARCA + 1);
    let anterior = puente
        .registrar_respuesta_uso_cartera(
            puente.ticket_uso_cartera(|| MARCA + 1),
            0,
            &siguiente,
            MARCA + 1,
            Some(MARCA + 1),
        )
        .expect("registrada antes del corte");
    puente.perdida_socket(puente.era()).expect("corte");
    assert!(puente.con_capital_cartera(&catalogo(true), |_, _, c| c.is_none()));
    puente.abrir_socket(puente.era()).expect("reconexion");
    assert_eq!(
        puente.aceptar_uso_cartera(anterior),
        Err("CARTERA_REST_OBSOLETA".into())
    );
    assert!(puente.con_capital_cartera(&catalogo(true), |_, _, c| c.is_none()));
}

#[test]
fn cartera_rechazo_3a_multi_activo_contract() {
    let c = catalogo(true);
    let datos = |usdt, btc, elegible, multi| {
        parse_account_cartera_uso(&leer(usdt, btc, elegible, multi, Some(100.0), 0.0))
            .expect("cuenta")
    };
    let solo_btc = arrancar(&datos(0.0, 10.0, true, true), &c).expect("colateral elegible");
    assert_eq!(solo_btc.saldo_bruto, 10.0 * PRECIO_BTC_BID);
    for cuenta in [
        datos(0.0, 10.0, false, true),
        datos(0.0, 10.0, true, false),
        datos(-1.0, 10.0, true, true),
    ] {
        assert!(arrancar(&cuenta, &c)
            .expect_err("3a de cartera")
            .contains(RECHAZO_3A_CARTERA));
    }
    let sin_permiso = leer(0.0, 10.0, true, true, Some(100.0), 0.0)
        .replace("\"marginAvailable\":true", "\"marginAvailable\":null");
    let sin_permiso =
        parse_account_cartera_uso(&sin_permiso).expect("cuenta sin permisos acreditados");
    assert!(arrancar(&sin_permiso, &c)
        .expect_err("permiso desconocido")
        .contains(RECHAZO_3A_CARTERA));
    assert_eq!(
        arrancar(&datos(0.0, 0.0, true, false), &c)
            .expect("cuenta vacia")
            .saldo_bruto,
        0.0
    );
    let no_elegible = arrancar(&datos(SALDO_USDT, 10.0, false, true), &c).expect("solo USDT");
    assert_eq!(no_elegible.saldo_bruto, SALDO_USDT);
}

#[test]
fn cartera5_margen_libre_insuficiente_veta_la_reserva_real() {
    registrar_spec_del_slot_cero();
    let arena = arena();
    arena.cartera_uso.store(true, Ordering::Release);
    let margen = 10.0;
    let p = arena.coins[0].positions.slots()[0];
    assert!(p.open_with_tau_and_fee(
        true,
        100.0,
        1.0,
        margen,
        MARCA,
        101.0,
        99.0,
        PositionHorizon::Continuous,
        0.6,
        0.7,
        1.0,
        30_000,
    ));
    let clave = ClaveReserva {
        coin_id: 0,
        slot: 0,
        generation: p.generation.load(Ordering::Acquire),
    };
    let saldo = CapitalCartera {
        saldo_bruto: SALDO_USDT,
        equity: SALDO_USDT,
        disponible: Some(margen / 2.0),
        marca_saldo: Some(MARCA),
        corte_margen_ms: MARCA,
        sesion: 0,
    };
    assert_eq!(
        comprobar_margen_cartera(&arena, clave, saldo),
        Err("CARTERA_MARGEN_INSUFICIENTE".into())
    );
    assert!(comprobar_margen_cartera(
        &arena,
        clave,
        CapitalCartera {
            disponible: Some(margen * 2.0),
            ..saldo
        }
    )
    .is_ok());
    assert_eq!(
        comprobar_margen_cartera(
            &arena,
            clave,
            CapitalCartera {
                disponible: None,
                ..saldo
            }
        ),
        Err("CARTERA_MARGEN_NO_ACREDITADO".into())
    );
    arena.capital_incompleto.store(true, Ordering::Release);
    let margen_tras_veto = PortfolioOrchestrator::new(&arena).margen_cartera_para_orden(
        true,
        5.0,
        Some(clave),
        margen * 2.0,
        MARCA,
        0,
    );
    assert_eq!(margen_tras_veto, 0.0);
}

fn cuenta_en_corte(texto: &str, corte: u64) -> serde_json::Value {
    let mut cuerpo: serde_json::Value = serde_json::from_str(texto).expect("JSON local");
    cuerpo["updateTime"] = json!(corte);
    cuerpo
}

fn recibir(
    puente: &PuenteCuenta,
    sesion: u64,
    cuerpo: &serde_json::Value,
    recepcion: u64,
) -> Result<(), String> {
    let cuenta = parse_account_cartera_uso(&cuerpo.to_string())?;
    // Los cuerpos de este helper son fixtures; sólo aquí se simula Caso C.
    let corte = cuenta.corte_cuenta_ms;
    let solicitud = corte.unwrap_or(recepcion).min(recepcion);
    recibir_en(puente, sesion, &cuenta, solicitud, recepcion, corte)
}

fn recibir_en(
    puente: &PuenteCuenta,
    sesion: u64,
    cuenta: &CuentaUsoCartera,
    solicitud: u64,
    recepcion: u64,
    corte_simulado: Option<u64>,
) -> Result<(), String> {
    let ticket = puente.ticket_uso_cartera(|| solicitud);
    let respuesta = puente.registrar_respuesta_uso_cartera(
        ticket,
        sesion,
        cuenta,
        recepcion,
        corte_simulado,
    )?;
    puente.aceptar_uso_cartera(respuesta)
}

#[test]
fn cartera5_r2_h2_retiene_fill_posterior_al_get_hasta_su_imagen_y_sesion() {
    registrar_spec_del_slot_cero();
    let arena = arena();
    let margen = 20.0;
    let corte = MARCA + 2;
    let fill = corte + 1;
    let nueva_imagen = fill + 1;
    let sesion = 1;
    let a = arena.coins[0].positions.slots()[0];
    assert!(a.open_with_tau_and_fee(
        true,
        100.0,
        1.0,
        margen,
        MARCA,
        101.0,
        99.0,
        PositionHorizon::Continuous,
        0.6,
        0.7,
        1.0,
        30_000,
    ));
    let generation = a.generation.load(Ordering::Acquire);
    let spec = quantum_arena::symbol_registry::try_spec(0).expect("spec");
    let orq = PortfolioOrchestrator::new(&arena);
    let libre = |corte, sesion| {
        orq.margen_cartera_para_orden(true, spec.min_notional, None, margen, corte, sesion)
    };
    assert_eq!(libre(corte, sesion), 0.0);
    a.confirmar_llenado_generation(generation, 1.0, &arena.used_margin)
        .expect("fill de A");
    // El resultado de la entrada puede llegar antes que el testigo del fill.
    assert_eq!(libre(nueva_imagen, sesion), 0.0);
    a.acreditar_margen_generation(generation, fill, sesion);
    assert_eq!(libre(corte, sesion), 0.0);
    assert_eq!(libre(fill, sesion), 0.0, "igual marca no acredita el cargo");
    assert_eq!(libre(nueva_imagen, sesion + 1), 0.0, "otra sesión");
    assert_eq!(
        libre(nueva_imagen, sesion),
        margen,
        "imagen siguiente en la misma sesión"
    );
}

#[test]
fn cartera5_r2_h3_el_cuerpo_viejo_preserva_la_perdida_incluso_con_ticket_del_socket_nuevo() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let era = puente.era();
    let socket = puente.abrir_socket(era).expect("socket");
    let viejo = cuenta_en_corte(&leer(1_000.0, 0.0, false, true, Some(900.0), 0.0), MARCA);
    recibir(&puente, 0, &viejo, MARCA + 1).expect("foto inicial");
    let marca_ws = MARCA + 2;
    puente
        .observar_cartera_stream(
            era,
            socket,
            &EventoCartera {
                tiempo_ms: Some(marca_ws),
                activos: vec![],
                posiciones: vec![FilaPosicionCartera {
                    clave: ("BTCUSDT".into(), "LONG".into()),
                    margin_asset: Some("USDT".into()),
                    cantidad: Some(1.0),
                    upnl: Some(-10.0),
                    marca_ms: Some(marca_ws),
                }],
            },
        )
        .expect("pérdida de WS");
    let c = catalogo(false);
    assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(990.0));
    assert_eq!(
        recibir(&puente, 0, &viejo, marca_ws + 1),
        Err("CARTERA_REST_CORTE_NO_ACREDITADO".into())
    );
    assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(990.0));
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    puente.perdida_socket(era).expect("corte");
    puente.abrir_socket(era).expect("socket nuevo");
    assert!(recibir(&puente, 0, &viejo, marca_ws + 2).is_err());
    let mut correcta = cuenta_en_corte(
        &leer(1_000.0, 0.0, false, true, Some(890.0), -10.0),
        marca_ws + 1,
    );
    correcta["positions"][0]["updateTime"] = json!(marca_ws);
    let mut sin_corte = correcta.clone();
    sin_corte.as_object_mut().unwrap().remove("updateTime");
    assert!(recibir(&puente, 0, &sin_corte, marca_ws + 2).is_err());
    let mut futura = correcta.clone();
    futura["updateTime"] = json!(marca_ws + 3);
    assert!(recibir(&puente, 0, &futura, marca_ws + 2).is_err());
    recibir(&puente, 0, &correcta, marca_ws + 2).expect("imagen reconciliada");
    assert_eq!(
        puente.con_capital_cartera(&c, |_, _, cap| cap.unwrap().equity),
        990.0
    );
    let vigente = puente.socket();
    puente
        .observar_cartera_stream(
            era,
            vigente,
            &EventoCartera {
                tiempo_ms: Some(marca_ws + 1),
                activos: vec![],
                posiciones: vec![FilaPosicionCartera {
                    clave: ("BTCUSDT".into(), "LONG".into()),
                    margin_asset: Some("USDT".into()),
                    cantidad: Some(1.0),
                    upnl: Some(-20.0),
                    marca_ms: Some(marca_ws + 1),
                }],
            },
        )
        .expect("evento a la misma marca del cuerpo");
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
}

#[test]
fn cartera5_r2_h4_wallet_sigue_al_bid_si_la_equity_nativa_cruza_a_negativa() {
    let c = catalogo(true);
    let base = leer(100.0, 10.0, true, true, Some(500.0), 2_000.0);
    let control = parse_account_cartera_uso(&base).unwrap();
    let mut perdida = cuenta_en_corte(&base, MARCA);
    perdida["positions"].as_array_mut().unwrap().push(json!({
        "symbol": "BTCUSD", "positionSide": "LONG", "positionAmt": "1",
        "unrealizedProfit": "-11", "marginAsset": "BTC", "updateTime": MARCA
    }));
    let cruza = parse_account_cartera_uso(&perdida.to_string()).unwrap();
    let inicial = arrancar(&control, &c).unwrap();
    let despues = arrancar(&cruza, &c).unwrap();
    assert_eq!(inicial.saldo_bruto, 1_000.0);
    assert_eq!(despues.saldo_bruto, inicial.saldo_bruto);
    perdida["positions"][0]["unrealizedProfit"] = json!("20");
    let recortada = arrancar(
        &parse_account_cartera_uso(&perdida.to_string()).unwrap(),
        &c,
    )
    .unwrap();
    assert_eq!(recortada.saldo_bruto, recortada.equity);
    assert_eq!(recortada.equity, 20.0);
}

#[test]
fn cartera5_r2_h5_activo_inelegible_conserva_el_pasivo_y_su_desglose() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    puente.abrir_socket(puente.era()).unwrap();
    let mut cuerpo = cuenta_en_corte(&leer(300.0, 1.0, false, true, Some(100.0), 0.0), MARCA);
    cuerpo["positions"] = json!([
        {"symbol":"BTCUSD","positionSide":"LONG","positionAmt":"1","unrealizedProfit":"-2",
         "marginAsset":"BTC","updateTime":MARCA},
        {"symbol":"BTCUSD","positionSide":"SHORT","positionAmt":"-1","unrealizedProfit":"3",
         "marginAsset":"BTC","updateTime":MARCA}
    ]);
    recibir(&puente, 0, &cuerpo, MARCA + 1).unwrap();
    let c = catalogo(true);
    let obs = puente.observacion_cartera(&c).unwrap();
    assert!(obs.completa);
    assert_eq!(obs.equity, Some(100.0));
    assert_eq!(obs.saldo_cartera, Some(300.0));
    let btc = obs.activos.iter().find(|a| a.activo == "BTC").unwrap();
    assert_eq!(btc.upnl, 1.0);
    assert_eq!(btc.valor_usdt, Some(-200.0));
    assert!(puente.con_capital_cartera(&catalogo(false), |_, _, cap| cap.is_none()));
}

#[test]
fn cartera5_r2_h6_cargo_nativo_requiere_marca_del_activo_y_deduplica() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let era = puente.era();
    let socket = puente.abrir_socket(era).unwrap();
    let mut cuerpo = cuenta_en_corte(&leer(100.0, 1.0, true, true, Some(100.0), 0.0), MARCA);
    recibir(&puente, 0, &cuerpo, MARCA + 1).unwrap();
    let c = catalogo(true);
    let operable = || puente.con_capital_cartera(&c, |_, _, cap| cap.is_some());
    let fill = MARCA + 2;
    let trade = ("BTCUSDT", 1, 1);
    puente.observar_comision_nativa_uso(era, socket, "BTC", trade, Some(0.25), Some(fill));
    puente.observar_comision_nativa_uso(era, socket, "btc", trade, Some(0.25), Some(fill));
    assert!(!operable());
    cuerpo["updateTime"] = json!(fill + 1);
    cuerpo["assets"][0]["updateTime"] = json!(fill + 1);
    recibir(&puente, 0, &cuerpo, fill + 2).unwrap();
    assert!(!operable(), "actualizar USDT no acredita el cargo BTC");
    cuerpo["updateTime"] = json!(fill + 2);
    cuerpo["assets"][1]["updateTime"] = json!(fill + 2);
    cuerpo["assets"][1]["walletBalance"] = json!(0.75);
    cuerpo["totalWalletBalance"] = json!(175.0);
    cuerpo["totalMarginBalance"] = json!(167.5);
    recibir(&puente, 0, &cuerpo, fill + 3).unwrap();
    assert!(operable());
    puente.observar_comision_nativa_uso(era, socket, "BTC", trade, Some(0.25), Some(fill));
    assert!(operable(), "repetición ya incluida");
    puente.observar_comision_nativa_uso(
        era,
        socket,
        "BTC",
        ("BTCUSDT", 2, 2),
        Some(0.25),
        Some(fill + 3),
    );
    assert!(
        !operable(),
        "cargo de cierre capturado por la misma ruta de TRADE"
    );
}

#[test]
fn cartera5_r2_h7_el_rechazo_vigente_impide_republicar_pero_el_obsoleto_no() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let era = puente.era();
    let socket_anterior = puente.abrir_socket(era).unwrap();
    let mut cuerpo = cuenta_en_corte(&leer(100.0, 0.0, false, true, Some(80.0), 0.0), MARCA);
    recibir(&puente, 0, &cuerpo, MARCA + 1).unwrap();
    let antiguo = puente.ticket_uso_cartera(|| MARCA + 2);
    assert_ne!(puente.abrir_socket(era).unwrap(), socket_anterior);
    cuerpo["updateTime"] = json!(MARCA + 2);
    recibir(&puente, 0, &cuerpo, MARCA + 3).unwrap();
    puente.rechazar_respuesta_uso_cartera(&antiguo, 0);
    let c = catalogo(false);
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_some()));
    let actual = puente.ticket_uso_cartera(|| MARCA + 4);
    cuerpo.as_object_mut().unwrap().remove("multiAssetsMargin");
    assert!(parse_account_cartera_uso(&cuerpo.to_string()).is_err());
    puente.rechazar_respuesta_uso_cartera(&actual, 0);
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    cuerpo["multiAssetsMargin"] = json!(true);
    cuerpo["updateTime"] = json!(MARCA + 4);
    recibir(&puente, 0, &cuerpo, MARCA + 5).unwrap();
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_some()));
}

#[test]
fn cartera5_r2_h6_cargo_inelegible_veta_solo_cuando_puede_reducir_la_base() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let era = puente.era();
    let socket = puente.abrir_socket(era).unwrap();
    let cuerpo = cuenta_en_corte(&leer(100.0, 1.0, false, true, Some(100.0), 0.0), MARCA);
    recibir(&puente, 0, &cuerpo, MARCA + 1).unwrap();
    let c = catalogo(false);
    let operable = || puente.con_capital_cartera(&c, |_, _, cap| cap.is_some());
    let fill = MARCA + 2;
    let id = ("BTCUSDT", 1, 1);
    puente.observar_comision_nativa_uso(era, socket, "BTC", id, Some(0.75), Some(fill));
    puente.observar_comision_nativa_uso(era, socket, "btc", id, Some(0.75), Some(fill));
    assert!(operable(), "crédito excluido y un solo cargo");
    puente.observar_comision_nativa_uso(
        era,
        socket,
        "BTC",
        ("BTCUSDT", 2, 2),
        Some(0.5),
        Some(fill),
    );
    assert!(!operable(), "los cargos distintos sí pueden crear deuda");
}

#[test]
fn cartera5_r3_m06_reconexion_exige_anterioridad_del_ticket_y_origen() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let era = puente.era();
    puente.abrir_socket(era).unwrap();
    let mut cuenta =
        parse_account_cartera_uso(&leer(1_000.0, 0.0, false, true, Some(900.0), 0.0)).unwrap();
    recibir_en(&puente, 0, &cuenta, MARCA, MARCA, Some(MARCA)).unwrap();
    puente.perdida_socket(era).unwrap();
    puente.abrir_socket(era).unwrap();
    let solicitud = MARCA + 15;
    let recepcion = solicitud + 1;
    let viejo = MARCA + 2;
    cuenta.corte_cuenta_ms = Some(viejo);
    let rechazo = Err("CARTERA_REST_CORTE_NO_ACREDITADO".into());
    assert_eq!(
        recibir_en(&puente, 0, &cuenta, solicitud, recepcion, Some(viejo)),
        rechazo
    );
    cuenta.corte_cuenta_ms = Some(solicitud);
    let c = catalogo(false);
    for origen in [None, Some(recepcion)] {
        assert_eq!(
            recibir_en(&puente, 0, &cuenta, solicitud, recepcion, origen),
            rechazo
        );
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    }
    recibir_en(&puente, 0, &cuenta, solicitud, recepcion, Some(solicitud)).unwrap();
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_some()));
}

#[test]
fn cartera5_r3_m08_veto_y_mutacion_en_empate() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    puente.abrir_socket(puente.era()).unwrap();
    let cuerpo = cuenta_en_corte(&leer(100.0, 0.0, false, true, Some(80.0), 0.0), MARCA);
    recibir(&puente, 0, &cuerpo, MARCA + 1).unwrap();
    let c = catalogo(false);
    let operable = || puente.con_capital_cartera(&c, |_, _, cap| cap.is_some());
    let mut mutado = cuerpo.clone();
    mutado["assets"][1]["marginAvailable"] = json!(true);
    let rechazo = Err("CARTERA_REST_CORTE_NO_ACREDITADO".into());
    assert_eq!(recibir(&puente, 0, &mutado, MARCA + 2), rechazo);
    assert!(!operable());

    let siguiente = cuenta_en_corte(&cuerpo.to_string(), MARCA + 3);
    recibir(&puente, 0, &siguiente, MARCA + 3).unwrap();
    assert!(operable());
    let rechazo_vigente = puente.ticket_uso_cartera(|| MARCA + 4);
    puente.rechazar_respuesta_uso_cartera(&rechazo_vigente, 0);
    assert_eq!(recibir(&puente, 0, &siguiente, MARCA + 5), rechazo);
    assert!(!operable());
    recibir(
        &puente,
        0,
        &cuenta_en_corte(&cuerpo.to_string(), MARCA + 6),
        MARCA + 6,
    )
    .unwrap();
    assert!(operable());
}

#[test]
fn cartera5_r3_m09_incompleta_aplica_pasivo_inelegible() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let era = puente.era();
    puente.abrir_socket(era).unwrap();
    let cuerpo = cuenta_en_corte(&leer(300.0, 1.0, false, true, Some(100.0), 0.0), MARCA);
    recibir(&puente, 0, &cuerpo, MARCA).unwrap();
    let c = catalogo(true);
    assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(300.0));
    puente.perdida_socket(era).unwrap();
    let socket = puente.abrir_socket(era).unwrap();
    let sin_posicion = puente.observacion_cartera(&c).unwrap();
    assert!(!sin_posicion.completa);
    assert_eq!(sin_posicion.equity, Some(300.0));
    puente
        .observar_cartera_stream(
            era,
            socket,
            &EventoCartera {
                tiempo_ms: Some(MARCA + 3),
                activos: vec![],
                posiciones: vec![FilaPosicionCartera {
                    clave: ("BTCUSD".into(), "LONG".into()),
                    margin_asset: Some("BTC".into()),
                    cantidad: Some(1.0),
                    upnl: Some(-2.0),
                    marca_ms: None,
                }],
            },
        )
        .unwrap();
    let parcial = puente.observacion_cartera(&c).unwrap();
    assert!(!parcial.completa);
    assert_eq!(parcial.equity, Some(100.0));
    assert_eq!(
        puente.observacion_cartera(&catalogo(false)).unwrap().equity,
        None
    );
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
}

#[test]
fn cartera5_r3_m12_ws_sin_reloj_conserva_perdida_y_t_cero_usa_e() {
    use execution_engine::{
        client::BinanceClient, order_registry::OrderRegistry, user_data_stream::UserDataStreamer,
    };

    for (marcas, equity, completa) in [
        (json!({}), 800.0, false),
        (json!({"T":0,"E":0}), 800.0, false),
        (json!({"T":0,"E":MARCA+5}), 1_200.0, true),
        (json!({"T":MARCA+5,"E":MARCA+6}), 1_200.0, true),
    ] {
        let puente = Arc::new(PuenteCuenta::new());
        puente.activar_uso_cartera();
        puente.activar_cartera_v5();
        puente.abrir_socket(puente.era()).unwrap();
        let semilla = cuenta_en_corte(&leer(1_000.0, 0.0, false, true, Some(500.0), -200.0), MARCA);
        recibir(&puente, 0, &semilla, MARCA).unwrap();
        let c = catalogo(false);
        assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(800.0));
        let streamer = UserDataStreamer::new(
            BinanceClient::new(String::new(), true),
            Arc::new(OrderRegistry::new()),
        )
        .with_puente(Arc::clone(&puente));
        let mut evento = marcas;
        evento["e"] = json!("ACCOUNT_UPDATE");
        evento["a"] = json!({
            "B":[{"a":"USDT","wb":"1200"}],
            "P":[{"s":"BTCUSDT","pa":"0","ps":"LONG","ep":"0","up":"0","iw":"0"}],
        });
        streamer.dispatch(evento.to_string().as_bytes());
        let obs = puente.observacion_cartera(&c).unwrap();
        assert_eq!((obs.equity, obs.completa), (Some(equity), completa));
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    }
}

#[test]
fn cartera5_r3_m03_lectura_coherente_con_publicacion_intercalada() {
    use std::sync::Barrier;

    registrar_spec_del_slot_cero();
    let arena = arena();
    arena.cartera_uso.store(true, Ordering::Release);
    let anterior = MargenCarteraPublicado {
        disponible: 20.0,
        corte_ms: MARCA + 2,
        sesion: 1,
    };
    let sucesora = MargenCarteraPublicado {
        disponible: 0.0,
        corte_ms: MARCA + 5,
        sesion: 1,
    };
    let pos = arena.coins[0].positions.slots()[0];
    assert!(pos.open_with_tau_and_fee(
        true,
        100.0,
        1.0,
        anterior.disponible,
        MARCA,
        101.0,
        99.0,
        PositionHorizon::Continuous,
        0.6,
        0.7,
        1.0,
        30_000,
    ));
    let generation = pos.generation.load(Ordering::Acquire);
    pos.confirmar_llenado_generation(generation, 1.0, &arena.used_margin)
        .unwrap();
    pos.acreditar_margen_generation(generation, MARCA + 3, anterior.sesion);
    let minimo = quantum_arena::symbol_registry::try_spec(0)
        .unwrap()
        .min_notional;
    arena.publicar_margen_cartera(Some(anterior));
    let leido = Barrier::new(2);
    let publicado = Barrier::new(2);
    std::thread::scope(|s| {
        s.spawn(|| {
            let muestra = arena.margen_cartera_publicado();
            leido.wait();
            publicado.wait();
            assert_eq!(muestra, Some(anterior));
            let muestra = muestra.unwrap();
            let orq = PortfolioOrchestrator::new(&arena);
            assert_eq!(
                orq.margen_cartera_para_orden(
                    true,
                    minimo,
                    None,
                    muestra.disponible,
                    muestra.corte_ms,
                    muestra.sesion,
                ),
                0.0
            );
            assert_eq!(orq.available_margin_headroom(true, minimo), 0.0);
        });
        leido.wait();
        arena.publicar_margen_cartera(Some(sucesora));
        publicado.wait();
    });
    let orq = PortfolioOrchestrator::new(&arena);
    arena.publicar_margen_cartera(Some(MargenCarteraPublicado {
        disponible: 20.0,
        ..sucesora
    }));
    assert_eq!(orq.available_margin_headroom(true, minimo), 20.0);
    arena.publicar_margen_cartera(None);
    assert_eq!(orq.available_margin_headroom(true, minimo), 0.0);
}

#[test]
fn cartera5_r3_m14_semilla_fija_barrera_sin_acreditar_margen() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let c = catalogo(false);
    let mut cuenta =
        parse_account_cartera_uso(&leer(100.0, 0.0, false, true, Some(80.0), 0.0)).unwrap();
    for fila in &mut cuenta.cuenta.activos {
        fila.update_time = Some(MARCA / 2);
    }
    let semilla = puente
        .aceptar_semilla_uso_cartera(puente.ticket_uso_cartera(|| MARCA), 0, &cuenta, MARCA, &c)
        .unwrap();
    assert_eq!((semilla.disponible, semilla.corte_margen_ms), (None, 0));
    puente.abrir_socket(puente.era()).unwrap();
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    let viejo = MARCA - 200;
    for corte in [viejo, MARCA] {
        cuenta.corte_cuenta_ms = Some(corte);
        assert!(recibir_en(&puente, 0, &cuenta, corte, MARCA + 10, Some(corte)).is_err());
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    }
    let posterior = MARCA + 1;
    cuenta.corte_cuenta_ms = Some(posterior);
    recibir_en(&puente, 0, &cuenta, posterior, MARCA + 10, Some(posterior)).unwrap();
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_some()));
}

#[test]
fn cartera5_r4_ef1_deuda_sin_elegibilidad_y_creditos_excluidos() {
    let posicion = |cantidad, upnl| FilaPosicionCartera {
        clave: ("BTCUSD".into(), "LONG".into()),
        margin_asset: Some("BTC".into()),
        cantidad: Some(cantidad),
        upnl: Some(upnl),
        marca_ms: None,
    };
    for (caso, elegible, wallet, p, equity, sin_fx, saldo) in [
        (
            "perdida",
            None,
            None,
            Some(posicion(1.0, -2.0)),
            Some(100.0),
            None,
            Some(300.0),
        ),
        (
            "deuda",
            None,
            Some(-2.0),
            None,
            Some(100.0),
            None,
            Some(100.0),
        ),
        (
            "wallet positivo",
            None,
            Some(1.0),
            Some(posicion(1.0, -2.0)),
            Some(100.0),
            None,
            Some(300.0),
        ),
        (
            "sin pasivo",
            None,
            Some(1.0),
            Some(posicion(1.0, 2.0)),
            Some(300.0),
            Some(300.0),
            Some(300.0),
        ),
        (
            "inelegible",
            Some(false),
            Some(-2.0),
            Some(posicion(1.0, 2.0)),
            Some(100.0),
            None,
            Some(100.0),
        ),
        (
            "credito inelegible demostrado",
            Some(false),
            Some(1.0),
            None,
            Some(300.0),
            Some(300.0),
            Some(300.0),
        ),
        (
            "cantidad no finita",
            None,
            None,
            Some(posicion(f64::NAN, -2.0)),
            None,
            None,
            Some(300.0),
        ),
        (
            "pnl no finito",
            None,
            None,
            Some(posicion(1.0, f64::NEG_INFINITY)),
            None,
            None,
            Some(300.0),
        ),
        (
            "cantidad no finita e inelegible",
            Some(false),
            None,
            Some(posicion(f64::NAN, -2.0)),
            None,
            None,
            Some(300.0),
        ),
        (
            "pnl no finito e inelegible",
            Some(false),
            None,
            Some(posicion(1.0, f64::NEG_INFINITY)),
            None,
            None,
            Some(300.0),
        ),
    ] {
        let puente = PuenteCuenta::new();
        puente.activar_uso_cartera();
        puente.activar_cartera_v5();
        let era = puente.era();
        puente.abrir_socket(era).unwrap();
        let mut cuerpo = cuenta_en_corte(&leer(300.0, 0.0, false, true, Some(100.0), 0.0), MARCA);
        if elegible.is_none() {
            cuerpo["assets"][1]
                .as_object_mut()
                .unwrap()
                .remove("marginAvailable");
        }
        recibir(&puente, 0, &cuerpo, MARCA).unwrap();
        let c = catalogo(true);
        let sana = puente.observacion_cartera(&c).unwrap();
        assert_eq!(
            (sana.completa, sana.equity, sana.techo),
            (true, Some(300.0), Some(300.0))
        );
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_some()));

        puente.perdida_socket(era).unwrap();
        let socket = puente.abrir_socket(era).unwrap();
        let activos = wallet
            .into_iter()
            .map(|wb| {
                (
                    "BTC".into(),
                    FilaSaldoActivo {
                        wallet_balance: Some(wb),
                        ..Default::default()
                    },
                )
            })
            .collect();
        puente
            .observar_cartera_stream(
                era,
                socket,
                &EventoCartera {
                    tiempo_ms: Some(MARCA + 1),
                    activos,
                    posiciones: p.into_iter().collect(),
                },
            )
            .unwrap();
        let obs = puente.observacion_cartera(&c).unwrap();
        assert_eq!(
            (obs.completa, obs.equity, obs.saldo_cartera),
            (false, equity, saldo),
            "{caso}"
        );
        assert_eq!(
            puente.observacion_cartera(&catalogo(false)).unwrap().equity,
            sin_fx,
            "{caso}"
        );
        assert!(
            puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()),
            "{caso}"
        );
    }
}

#[test]
fn cartera5_r4_ef1_pasivo_huerfano_rechaza_el_techo_aun_con_fx() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let era = puente.era();
    let socket = puente.abrir_socket(era).unwrap();
    let mut cuerpo = cuenta_en_corte(&leer(300.0, 0.0, false, true, Some(100.0), 0.0), MARCA);
    cuerpo["assets"].as_array_mut().unwrap().pop();
    recibir(&puente, 0, &cuerpo, MARCA).unwrap();
    let c = catalogo(true);
    assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(300.0));
    puente
        .observar_cartera_stream(
            era,
            socket,
            &EventoCartera {
                tiempo_ms: Some(MARCA + 1),
                activos: vec![],
                posiciones: vec![FilaPosicionCartera {
                    clave: ("BTCUSD".into(), "LONG".into()),
                    margin_asset: Some("BTC".into()),
                    cantidad: Some(1.0),
                    upnl: Some(-2.0),
                    marca_ms: None,
                }],
            },
        )
        .unwrap();
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.equity, obs.techo),
        (false, None, Some(300.0))
    );
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
}

#[test]
fn cartera5_r4_ef2_relevo_conserva_elegibilidad_solo_en_la_misma_cuenta() {
    let puente = Arc::new(PuenteCuenta::new());
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let cuenta = 7;
    puente.anunciar_cuenta(cuenta);
    puente.abrir_socket(puente.era()).unwrap();
    let cuerpo = cuenta_en_corte(&leer(300.0, 1.0, false, true, Some(100.0), 0.0), MARCA);
    recibir(&puente, 0, &cuerpo, MARCA).unwrap();
    let c = catalogo(false);
    assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(300.0));
    assert_eq!(
        puente.con_capital_cartera(&c, |_, _, cap| cap.unwrap().disponible),
        Some(100.0),
    );
    let (_, era) = puente.relevar_sesion(|| {
        puente.anunciar_cuenta(cuenta);
        ((), Some(1))
    });
    let era = era.unwrap();
    let socket = puente.abrir_socket(era).unwrap();
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    let mut perdida = EventoCartera {
        tiempo_ms: Some(MARCA + 1),
        activos: vec![(
            "USDT".into(),
            FilaSaldoActivo {
                wallet_balance: Some(50.0),
                ..Default::default()
            },
        )],
        posiciones: vec![],
    };
    puente
        .observar_cartera_stream(era, socket, &perdida)
        .unwrap();
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.equity, obs.techo, obs.saldo_cartera),
        (false, Some(50.0), Some(300.0), Some(50.0))
    );
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    let arena = arena();
    let paso = medir_defensa(&puente, &arena, catalogo(false), 300.0);
    assert_eq!((paso.cap, paso.pico), (50.0, 300.0));
    assert!(freno_duro(&arena, paso.pico, paso.cap).por_capital());

    let (_, era) = puente.relevar_sesion(|| {
        puente.anunciar_cuenta(cuenta + 1);
        ((), Some(2))
    });
    let era = era.unwrap();
    let socket = puente.abrir_socket(era).unwrap();
    assert!(puente.observacion_cartera(&c).is_none());
    perdida.tiempo_ms = Some(MARCA + 2);
    puente
        .observar_cartera_stream(era, socket, &perdida)
        .unwrap();
    let otra = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (otra.completa, otra.techo, otra.equity, otra.saldo_cartera),
        (false, None, None, None)
    );
    assert_eq!(otra.activos[0].valor_usdt, None);
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
}

fn medir_defensa(
    puente: &Arc<PuenteCuenta>,
    arena: &GlobalArena,
    catalogo: CatalogoColateral,
    pico: f64,
) -> PasoDelFreno {
    arena.pico_capital.store(pico, Ordering::Release);
    arena.pico_pendiente.store(false, Ordering::Release);
    let mut estado = PicoDelInmune {
        pico_ilegible: false,
        marca_pendiente: false,
        ruta_pico: Default::default(),
        ruta_marca: Default::default(),
        pico_guardado: pico,
    };
    FrenoCartera::nuevo(puente, Arc::new(Mutex::new(catalogo)))
        .paso(
            puente,
            arena,
            &Mutex::new(None),
            &Mutex::new(Default::default()),
            &mut estado,
            |_, _, _| unreachable!("el fixture no cambia rutas"),
        )
        .freno
}

#[test]
fn cartera5_r5_primera_foto_sin_elegibilidad_no_acredita_cero() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    puente.abrir_socket(puente.era()).unwrap();
    let mut cuerpo = cuenta_en_corte(&leer(300.0, 0.0, false, true, Some(100.0), 0.0), MARCA);
    cuerpo["assets"][0]
        .as_object_mut()
        .unwrap()
        .remove("marginAvailable");
    recibir(&puente, 0, &cuerpo, MARCA).unwrap();
    let c = catalogo(false);
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
        (false, None, None, None)
    );
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
}

#[test]
fn cartera5_r5_elegibilidad_ausente_en_activo_acreditado_no_mide_cero() {
    for (usdt, btc, fila) in [(300.0, 0.0, 0_usize), (200.0, 1.0, 1)] {
        let puente = Arc::new(PuenteCuenta::new());
        puente.activar_uso_cartera();
        puente.activar_cartera_v5();
        puente.abrir_socket(puente.era()).unwrap();
        let c = catalogo_con_bid_btc(Some(100.0));
        let mut cuerpo = cuenta_en_corte(&leer(usdt, btc, true, true, Some(100.0), 0.0), MARCA);
        recibir(&puente, 0, &cuerpo, MARCA).unwrap();
        let sana = puente.observacion_cartera(&c).unwrap();
        assert_eq!(
            (sana.completa, sana.techo, sana.equity, sana.saldo_cartera),
            (true, Some(300.0), Some(300.0), Some(300.0))
        );

        cuerpo["updateTime"] = json!(MARCA + 1);
        cuerpo["assets"][fila]
            .as_object_mut()
            .unwrap()
            .remove("marginAvailable");
        recibir(&puente, 0, &cuerpo, MARCA + 1).unwrap();
        let parcial = puente.observacion_cartera(&c).unwrap();
        assert_eq!(
            (
                parcial.completa,
                parcial.techo,
                parcial.equity,
                parcial.saldo_cartera
            ),
            (false, Some(300.0), None, None)
        );
        let activo = cuerpo["assets"][fila]["asset"].as_str().unwrap();
        assert_eq!(
            parcial
                .activos
                .iter()
                .find(|a| a.activo == activo)
                .unwrap()
                .valor_usdt,
            None
        );
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
        let arena = arena();
        let paso = medir_defensa(&puente, &arena, c, 300.0);
        assert_eq!(paso.pico, 300.0);
        assert!(paso.cap.is_nan());
        let insolvent = paso.cap <= 0.0;
        assert!(!insolvent);
        assert!(!freno_duro(&arena, paso.pico, paso.cap).echado());

        // Una foto acreditada con saldos cero sí produce una medición cero.
        let mut vacia = cuenta_en_corte(&leer(0.0, 0.0, true, true, Some(0.0), 0.0), MARCA + 2);
        for fila in vacia["assets"].as_array_mut().unwrap() {
            fila["updateTime"] = json!(MARCA + 2);
        }
        recibir(&puente, 0, &vacia, MARCA + 2).unwrap();
        let obs = puente.observacion_cartera(&catalogo(false)).unwrap();
        assert_eq!(
            (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
            (true, Some(0.0), Some(0.0), Some(0.0))
        );
    }
}

#[test]
fn cartera5_r5_elegible_con_deuda_o_perdida_exige_fx_actual() {
    for (usdt, btc) in [(300.0, 0.0), (200.0, 1.0)] {
        for deuda in [false, true] {
            let puente = PuenteCuenta::new();
            puente.activar_uso_cartera();
            puente.activar_cartera_v5();
            let era = puente.era();
            puente.abrir_socket(era).unwrap();
            let c = catalogo_con_bid_btc(Some(100.0));
            let cuerpo = cuenta_en_corte(&leer(usdt, btc, true, true, Some(100.0), 0.0), MARCA);
            recibir(&puente, 0, &cuerpo, MARCA).unwrap();
            assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(300.0));
            puente.perdida_socket(era).unwrap();
            let socket = puente.abrir_socket(era).unwrap();
            let sin_fx = catalogo(false);
            assert_eq!(
                puente.observacion_cartera(&sin_fx).unwrap().equity,
                Some(300.0)
            );

            let mut evento = EventoCartera {
                tiempo_ms: Some(MARCA + 1),
                activos: vec![],
                posiciones: vec![],
            };
            if deuda {
                evento.activos.push((
                    "BTC".into(),
                    FilaSaldoActivo {
                        wallet_balance: Some(-2.0),
                        ..Default::default()
                    },
                ));
            } else {
                evento.posiciones.push(FilaPosicionCartera {
                    clave: ("BTCUSD".into(), "LONG".into()),
                    margin_asset: Some("BTC".into()),
                    cantidad: Some(1.0),
                    upnl: Some(-2.0),
                    marca_ms: None,
                });
            }
            puente
                .observar_cartera_stream(era, socket, &evento)
                .unwrap();
            let obs = puente.observacion_cartera(&sin_fx).unwrap();
            assert_eq!(
                (obs.completa, obs.equity, obs.techo),
                (false, None, Some(300.0)),
                "BTC inicial={btc}, deuda={deuda}"
            );
            let esperada = usdt + (if deuda { -2.0 } else { btc - 2.0 }) * 100.0;
            assert_eq!(
                puente.observacion_cartera(&c).unwrap().equity,
                Some(esperada)
            );
            assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
        }
    }
}

#[test]
fn cartera5_r5_elegible_con_importe_invalido_no_usa_el_techo_aun_con_fx() {
    for (activo, simbolo) in [("USDT", "BTCUSDT"), ("BTC", "BTCUSD")] {
        for (cantidad, upnl) in [
            (Some(f64::NAN), Some(-2.0)),
            (Some(1.0), Some(f64::NEG_INFINITY)),
            (None, Some(-2.0)),
            (Some(1.0), None),
        ] {
            let puente = PuenteCuenta::new();
            puente.activar_uso_cartera();
            puente.activar_cartera_v5();
            let era = puente.era();
            let socket = puente.abrir_socket(era).unwrap();
            let cuerpo = cuenta_en_corte(&leer(200.0, 1.0, true, true, Some(100.0), 0.0), MARCA);
            recibir(&puente, 0, &cuerpo, MARCA).unwrap();
            let c = catalogo_con_bid_btc(Some(100.0));
            assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(300.0));
            puente
                .observar_cartera_stream(
                    era,
                    socket,
                    &EventoCartera {
                        tiempo_ms: Some(MARCA + 1),
                        activos: vec![],
                        posiciones: vec![FilaPosicionCartera {
                            clave: (simbolo.into(), "LONG".into()),
                            margin_asset: Some(activo.into()),
                            cantidad,
                            upnl,
                            marca_ms: None,
                        }],
                    },
                )
                .unwrap();
            let obs = puente.observacion_cartera(&c).unwrap();
            assert_eq!(
                (obs.completa, obs.equity, obs.techo, obs.saldo_cartera),
                (false, None, Some(300.0), Some(300.0)),
                "{activo}: cantidad={cantidad:?}, upnl={upnl:?}"
            );
            assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
        }
    }
}

#[test]
fn cartera5_r5_elegible_con_wallet_invalido_deja_saldo_y_equity_indeterminados() {
    for wallet in [None, Some(f64::NAN)] {
        let puente = PuenteCuenta::new();
        puente.activar_uso_cartera();
        puente.activar_cartera_v5();
        let era = puente.era();
        let socket = puente.abrir_socket(era).unwrap();
        let cuerpo = cuenta_en_corte(&leer(200.0, 1.0, true, true, Some(100.0), 0.0), MARCA);
        recibir(&puente, 0, &cuerpo, MARCA).unwrap();
        let c = catalogo_con_bid_btc(Some(100.0));
        assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(300.0));
        if let Some(wb) = wallet {
            puente
                .observar_cartera_stream(
                    era,
                    socket,
                    &EventoCartera {
                        tiempo_ms: Some(MARCA + 1),
                        activos: vec![(
                            "BTC".into(),
                            FilaSaldoActivo {
                                wallet_balance: Some(wb),
                                ..Default::default()
                            },
                        )],
                        posiciones: vec![],
                    },
                )
                .unwrap();
        } else {
            // Un WS parcial conserva el campo previo. La semilla sí sustituye la fila.
            let mut sin_wallet = cuerpo;
            sin_wallet["assets"][1]
                .as_object_mut()
                .unwrap()
                .remove("walletBalance");
            let cuenta = parse_account_cartera_uso(&sin_wallet.to_string()).unwrap();
            let ticket = puente.ticket_uso_cartera(|| MARCA + 1);
            assert!(puente
                .aceptar_semilla_uso_cartera(ticket, 0, &cuenta, MARCA + 1, &c)
                .is_err());
        }
        let obs = puente.observacion_cartera(&c).unwrap();
        assert_eq!(
            (obs.completa, obs.equity, obs.techo, obs.saldo_cartera),
            (false, None, Some(300.0), None),
            "wallet={wallet:?}"
        );
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    }
}

#[test]
fn cartera5_r4_ef3_prioriza_t_sobre_e_en_empate() {
    use execution_engine::{
        client::BinanceClient, order_registry::OrderRegistry, user_data_stream::UserDataStreamer,
    };

    let puente = Arc::new(PuenteCuenta::new());
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    puente.abrir_socket(puente.era()).unwrap();
    let cuerpo = cuenta_en_corte(&leer(300.0, 0.0, false, true, Some(100.0), 0.0), MARCA);
    recibir(&puente, 0, &cuerpo, MARCA).unwrap();
    let streamer = UserDataStreamer::new(
        BinanceClient::new(String::new(), true),
        Arc::new(OrderRegistry::new()),
    )
    .with_puente(Arc::clone(&puente));
    let c = catalogo(false);
    for (saldo, e) in [(250.0, Some(MARCA + 6)), (50.0, None)] {
        let mut evento = json!({
            "e":"ACCOUNT_UPDATE", "T":MARCA+5,
            "a":{"B":[{"a":"USDT","wb":saldo.to_string()}],"P":[]},
        });
        if let Some(e) = e {
            evento["E"] = json!(e);
        }
        streamer.dispatch(evento.to_string().as_bytes());
        assert_eq!(puente.observacion_cartera(&c).unwrap().equity, Some(saldo));
    }
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
}

#[test]
fn cartera5_r5_ef3_publicacion_guarda_libro_margen_y_veto_secuencial() {
    use risk_engine::perdida_diaria::{Transicion, MS_POR_DIA_UTC};

    registrar_spec_del_slot_cero();
    const EQUITY: f64 = 300.0;
    const DISPONIBLE: f64 = 100.0;
    const MARGEN: f64 = 10.0;
    const DRAWDOWN: f64 = 0.20;
    static RELOJ_DIARIO: AtomicU64 = AtomicU64::new(MS_POR_DIA_UTC - 1);
    fn reloj_diario() -> u64 {
        RELOJ_DIARIO.load(Ordering::SeqCst)
    }

    let mut executor = OrderExecutor::new(String::new(), "offline-contract".into(), true);
    executor.set_paper_trading(true);
    let oms = OmsSession::new(
        Arc::new(arc_swap::ArcSwap::from_pointee(executor)),
        Arc::new(AtomicBool::new(true)),
    );
    let token = oms.snapshot_token();
    let puente = Arc::new(PuenteCuenta::con_sesion(token.generation()));
    puente.activar_uso_cartera();
    let arena = arena();
    arena.cartera_uso.store(true, Ordering::Release);
    arena.pico_capital.store(EQUITY, Ordering::Release);
    arena.pico_pendiente.store(false, Ordering::Release);
    arena.pico_ilegible.store(false, Ordering::Release);
    arena
        .config
        .global_max_drawdown
        .store(DRAWDOWN, Ordering::Release);
    let freno = Arc::new(FrenoCartera::nuevo(
        &puente,
        Arc::new(Mutex::new(catalogo(false))),
    ));
    assert!(oms.vincular_freno_cartera(Arc::clone(&freno)));
    let arena_veto = Arc::clone(&arena);
    puente.vincular_uso_cartera(move || arena_veto.publicar_margen_cartera(None));
    let era = puente.era();
    puente.abrir_socket(era).unwrap();
    let cuerpo = cuenta_en_corte(
        &leer(EQUITY, 0.0, false, true, Some(DISPONIBLE), 0.0),
        MARCA,
    );
    recibir(&puente, token.generation(), &cuerpo, MARCA).unwrap();
    let espejo = AtomicU64::new(0);
    assert!(freno.publicar_uso_cartera(&oms, &arena, &espejo));
    assert_eq!(
        arena.margen_cartera_publicado().unwrap().disponible,
        DISPONIBLE
    );

    let pos = arena.coins[0].positions.slots()[0];
    assert!(pos.open_with_tau_and_fee(
        true,
        100.0,
        1.0,
        MARGEN,
        MARCA,
        101.0,
        99.0,
        PositionHorizon::Continuous,
        0.6,
        0.7,
        1.0,
        30_000,
    ));
    let generation = pos.generation.load(Ordering::Acquire);
    let clave = ClaveReserva {
        coin_id: 0,
        slot: 0,
        generation,
    };
    arena
        .config
        .entry_publication_gate
        .lock()
        .unwrap()
        .reservar(&arena, clave, 0.0);
    // Control del corte original, con capital vigente y sin la guarda vinculada.
    assert_eq!(
        oms.entrega_vigente(&token, &arena, Some(clave)),
        Err("CARTERA_GUARDA_NO_VINCULADA".into())
    );
    let sufijo = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("cartera5_ef3_{}_{sufijo}", std::process::id()));
    std::fs::create_dir(&dir).expect("directorio privado del fixture EF-3");
    let guarda = Arc::new(GuardaDiariaHost::recuperar_cartera(
        7,
        dir.join("diaria.txt"),
        reloj_diario,
    ));
    guarda.publicar_evidencia(vec![(0.0, 0.0)]);
    guarda.observar(EQUITY, EQUITY, DRAWDOWN).1.unwrap();
    RELOJ_DIARIO.store(MS_POR_DIA_UTC + 1, Ordering::SeqCst);
    let (apertura, persistencia) = guarda.observar(EQUITY, EQUITY, DRAWDOWN);
    assert!(matches!(apertura, Transicion::DiaAbierto(_)));
    persistencia.unwrap();
    assert!(oms.vincular_guarda_diaria(guarda));

    let clave_ajena = ClaveReserva {
        generation: generation + 1,
        ..clave
    };
    assert_eq!(
        oms.entrega_vigente(&token, &arena, Some(clave_ajena)),
        Err("capital revision changed since the decision".into())
    );
    assert_eq!(oms.entrega_vigente(&token, &arena, Some(clave)), Ok(()));
    // Conserva la reserva y encarece la orden por encima del margen publicado.
    pos.margin_used
        .store(DISPONIBLE + MARGEN, Ordering::Release);
    assert_eq!(
        oms.entrega_vigente(&token, &arena, Some(clave)),
        Err("CARTERA_MARGEN_INSUFICIENTE".into())
    );
    pos.margin_used.store(MARGEN, Ordering::Release);

    puente.perdida_socket(era).unwrap();
    assert_eq!(arena.margen_cartera_publicado(), None);
    assert!(!freno.publicar_uso_cartera(&oms, &arena, &espejo));
    assert_eq!(
        oms.entrega_vigente(&token, &arena, Some(clave)),
        Err("CARTERA_INCOMPLETA".into())
    );
    let minimo = quantum_arena::symbol_registry::try_spec(0)
        .unwrap()
        .min_notional;
    assert_eq!(
        PortfolioOrchestrator::new(&arena).available_margin_headroom(true, minimo),
        0.0
    );
}

#[test]
fn cartera5_r6_elegibilidad_ausente_con_credito_upnl_no_mide_cero() {
    for (usdt, activo, simbolo, pnl, con_previa) in [
        (0.0, "USDT", "BTCUSDT", 300.0, false),
        (0.0, "USDT", "BTCUSDT", 300.0, true),
        (200.0, "BTC", "BTCUSD", 1.0, true),
    ] {
        let puente = Arc::new(PuenteCuenta::new());
        puente.activar_uso_cartera();
        puente.activar_cartera_v5();
        puente.abrir_socket(puente.era()).unwrap();
        let mut cuerpo = cuenta_en_corte(&leer(usdt, 0.0, true, true, Some(100.0), 0.0), MARCA);
        cuerpo["positions"] = json!([{
            "symbol": simbolo, "positionSide": "LONG", "positionAmt": "1",
            "unrealizedProfit": pnl, "marginAsset": activo, "updateTime": MARCA
        }]);
        let c = catalogo_con_bid_btc(Some(100.0));
        let marca = if con_previa {
            recibir(&puente, 0, &cuerpo, MARCA).unwrap();
            let inicial = puente.observacion_cartera(&c).unwrap();
            assert_eq!(
                (inicial.completa, inicial.techo, inicial.equity),
                (true, Some(300.0), Some(300.0))
            );
            MARCA + 1
        } else {
            MARCA
        };
        let fila = if activo == "BTC" { 1 } else { 0 };
        cuerpo["assets"][fila]
            .as_object_mut()
            .unwrap()
            .remove("marginAvailable");
        cuerpo["updateTime"] = json!(marca);
        recibir(&puente, 0, &cuerpo, marca).unwrap();

        for catalogo in [c, catalogo(false)] {
            let obs = puente.observacion_cartera(&catalogo).unwrap();
            assert_eq!(
                (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
                (false, con_previa.then_some(300.0), None, Some(usdt)),
                "activo {activo}, previa {con_previa}"
            );
            assert_eq!(
                obs.activos
                    .iter()
                    .find(|a| a.activo == activo)
                    .unwrap()
                    .valor_usdt,
                None
            );
            assert!(puente.con_capital_cartera(&catalogo, |_, _, cap| cap.is_none()));
            if con_previa {
                let arena = arena();
                let paso = medir_defensa(&puente, &arena, catalogo, 300.0);
                assert!(paso.cap.is_nan());
                assert!(!freno_duro(&arena, paso.pico, paso.cap).echado());
            }
        }
    }
}

#[test]
fn cartera5_r6_credito_sin_permiso_en_activo_previo_cero_o_nuevo_no_mide_cero() {
    for (usdt, btc, pnl, permiso, equity, saldo) in [
        (0.0, 3.0, 0.0, None, None, None),
        (200.0, 1.0, 0.0, None, None, None),
        (200.0, 1.0, 100.0, None, Some(300.0), None),
        (300.0, 1.0, 0.0, None, Some(300.0), Some(300.0)),
        (0.0, 3.0, 0.0, Some(false), Some(0.0), Some(0.0)),
        (200.0, 1.0, 0.0, Some(false), Some(200.0), Some(200.0)),
        (200.0, 1.0, 0.0, Some(true), Some(300.0), Some(300.0)),
    ] {
        for bid in [None, Some(100.0)] {
            if permiso == Some(true) && bid.is_none() {
                continue;
            }
            let puente = Arc::new(PuenteCuenta::new());
            puente.activar_uso_cartera();
            puente.activar_cartera_v5();
            puente.abrir_socket(puente.era()).unwrap();
            let c = catalogo_con_bid_btc(bid);
            let inicial = cuenta_en_corte(&leer(300.0, 0.0, true, true, Some(100.0), 0.0), MARCA);
            recibir(&puente, 0, &inicial, MARCA).unwrap();
            assert_eq!(puente.observacion_cartera(&c).unwrap().techo, Some(300.0));

            let marca = MARCA + 1;
            let mut foto = cuenta_en_corte(
                &leer(usdt, btc, permiso.unwrap_or(true), true, Some(100.0), pnl),
                marca,
            );
            for fila in foto["assets"].as_array_mut().unwrap() {
                fila["updateTime"] = json!(marca);
            }
            if permiso.is_none() {
                foto["assets"][1]
                    .as_object_mut()
                    .unwrap()
                    .remove("marginAvailable");
            }
            recibir(&puente, 0, &foto, marca).unwrap();
            let obs = puente.observacion_cartera(&c).unwrap();
            assert_eq!(
                (obs.equity, obs.saldo_cartera),
                (equity, saldo),
                "USDT {usdt}, BTC {btc}, PnL {pnl}, permiso {permiso:?}, bid {bid:?}"
            );
            if permiso.is_none() {
                assert!(!obs.completa);
                assert_eq!(obs.techo, Some(300.0));
                assert_eq!(
                    obs.activos
                        .iter()
                        .find(|a| a.activo == "BTC")
                        .unwrap()
                        .valor_usdt,
                    None
                );
                assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
                if equity.is_none() {
                    let arena = arena();
                    let paso = medir_defensa(&puente, &arena, c, 300.0);
                    assert!(paso.cap.is_nan());
                    assert!(!freno_duro(&arena, paso.pico, paso.cap).echado());
                }
            }
        }
    }
}

#[test]
fn cartera5_r6_ws_activo_nuevo_distingue_wallet_y_upnl() {
    for (usdt, usdc, pnl, saldo) in [
        (0.0, 300.0, 0.0, None),
        (200.0, 100.0, 0.0, None),
        (200.0, 0.0, 100.0, Some(200.0)),
    ] {
        let puente = PuenteCuenta::new();
        puente.activar_uso_cartera();
        puente.activar_cartera_v5();
        let era = puente.era();
        let socket = puente.abrir_socket(era).unwrap();
        let c = catalogo(false);
        let inicial = cuenta_en_corte(&leer(300.0, 0.0, true, true, Some(100.0), 0.0), MARCA);
        recibir(&puente, 0, &inicial, MARCA).unwrap();
        assert_eq!(puente.observacion_cartera(&c).unwrap().techo, Some(300.0));
        let posiciones = if pnl == 0.0 {
            vec![]
        } else {
            vec![FilaPosicionCartera {
                clave: ("BTCUSDC".into(), "LONG".into()),
                margin_asset: Some("USDC".into()),
                cantidad: Some(1.0),
                upnl: Some(pnl),
                marca_ms: None,
            }]
        };
        let activos = [("USDT", usdt), ("USDC", usdc)]
            .into_iter()
            .map(|(activo, wallet)| {
                (
                    activo.into(),
                    FilaSaldoActivo {
                        wallet_balance: Some(wallet),
                        ..Default::default()
                    },
                )
            })
            .collect();
        puente
            .observar_cartera_stream(
                era,
                socket,
                &EventoCartera {
                    tiempo_ms: Some(MARCA + 1),
                    activos,
                    posiciones,
                },
            )
            .unwrap();
        let obs = puente.observacion_cartera(&c).unwrap();
        assert_eq!(
            (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
            (false, Some(300.0), None, saldo)
        );
        assert_eq!(
            obs.activos
                .iter()
                .find(|a| a.activo == "USDC")
                .unwrap()
                .valor_usdt,
            None
        );
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    }
}

fn cartera5_r7_foto(usdt: f64, btc: f64, pnl_usdt: f64, marca: u64) -> serde_json::Value {
    let mut foto = cuenta_en_corte(&leer(usdt, btc, true, true, Some(100.0), pnl_usdt), marca);
    for grupo in ["assets", "positions"] {
        for fila in foto[grupo].as_array_mut().unwrap() {
            fila["updateTime"] = json!(marca);
        }
    }
    foto
}

fn cartera5_r7_ws(puente: &PuenteCuenta, marca: u64, usdt: f64, usdc: f64) {
    let activos = [("USDT", usdt), ("USDC", usdc)]
        .into_iter()
        .map(|(activo, wallet_balance)| {
            (
                activo.into(),
                FilaSaldoActivo {
                    wallet_balance: Some(wallet_balance),
                    ..Default::default()
                },
            )
        })
        .collect();
    puente
        .observar_cartera_stream(
            puente.era(),
            puente.socket(),
            &EventoCartera {
                tiempo_ms: Some(marca),
                activos,
                posiciones: vec![],
            },
        )
        .unwrap();
}

#[test]
fn cartera5_r7_b1_semilla_ws_mide_wallet_con_su_propio_umbral() {
    use execution_engine::{
        client::BinanceClient, order_registry::OrderRegistry, user_data_stream::UserDataStreamer,
    };

    for (wallet_previo, pnl, permiso_falso, casos) in [
        (
            300.0,
            -100.0,
            false,
            &[
                (199.0_f64, 101.0_f64, None, None),
                (200.0, 100.0, None, None),
                (201.0, 99.0, None, None),
                (299.0, 1.0, None, None),
                (301.0, 1.0, Some(200.0), Some(301.0)),
                (300.0, 1.0, Some(200.0), Some(300.0)),
            ][..],
        ),
        (
            300.0,
            -100.0,
            true,
            &[(200.0, 100.0, Some(100.0), Some(200.0))][..],
        ),
        (
            200.0,
            100.0,
            false,
            &[
                (199.0, 1.0, None, None),
                (200.0, 1.0, Some(300.0), Some(200.0)),
                (201.0, 1.0, Some(300.0), Some(201.0)),
            ][..],
        ),
    ] {
        let puente = Arc::new(PuenteCuenta::new());
        puente.activar_uso_cartera();
        puente.activar_cartera_v5();
        let c = catalogo(false);
        let mut foto = cartera5_r7_foto(wallet_previo, 0.0, pnl, MARCA);
        if permiso_falso {
            foto["assets"].as_array_mut().unwrap().push(json!({
                "asset":"USDC", "walletBalance":0.0, "marginAvailable":false, "updateTime":MARCA
            }));
        }
        let cuenta = parse_account_cartera_uso(&foto.to_string()).unwrap();
        let semilla = puente
            .aceptar_semilla_uso_cartera(puente.ticket_uso_cartera(|| MARCA), 0, &cuenta, MARCA, &c)
            .unwrap();
        assert_eq!(semilla.disponible, None);
        puente.abrir_socket(puente.era()).unwrap();
        let streamer = UserDataStreamer::new(
            BinanceClient::new(String::new(), true),
            Arc::new(OrderRegistry::new()),
        )
        .with_puente(Arc::clone(&puente));
        for (paso, &(usdt, usdc, patrimonio, wallet)) in casos.iter().enumerate() {
            let marca = MARCA + 1 + paso as u64;
            let evento = json!({
                "e":"ACCOUNT_UPDATE", "T":marca, "a":{
                    "B":[{"a":"USDT","wb":usdt.to_string()},{"a":"USDC","wb":usdc.to_string()}],
                    "P":[]
                }
            });
            streamer.dispatch(evento.to_string().as_bytes());
            let obs = puente.observacion_cartera(&c).unwrap();
            assert_eq!(
                (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
                (false, Some(wallet_previo + pnl), patrimonio, wallet),
                "wallet previo {wallet_previo}, PnL {pnl}, USDT {usdt}, permiso falso {permiso_falso}"
            );
            assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
        }
    }
}

#[test]
fn cartera5_r7_techo_patrimonial_cero_no_acredita_wallet_cero() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    puente.abrir_socket(puente.era()).unwrap();
    let c = catalogo(false);
    let foto = cartera5_r7_foto(300.0, 0.0, -300.0, MARCA);
    recibir(&puente, 0, &foto, MARCA).unwrap();
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.techo, obs.saldo_cartera),
        (true, Some(0.0), Some(300.0))
    );
    cartera5_r7_ws(&puente, MARCA + 1, 0.0, 300.0);
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
        (false, Some(0.0), None, None)
    );
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
}

#[test]
fn cartera5_r7_wallet_positivo_por_activo_no_se_deduce_de_su_patrimonio() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    puente.abrir_socket(puente.era()).unwrap();
    let c = catalogo(true);
    let mut foto = cartera5_r7_foto(200.0, 1.0, 0.0, MARCA);
    foto["positions"] = json!([{
        "symbol":"BTCUSD", "positionSide":"LONG", "positionAmt":"1",
        "unrealizedProfit":-1.0, "marginAsset":"BTC", "updateTime":MARCA
    }]);
    recibir(&puente, 0, &foto, MARCA).unwrap();
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.techo, obs.saldo_cartera),
        (true, Some(200.0), Some(290.0))
    );
    assert_eq!(
        obs.activos
            .iter()
            .find(|a| a.activo == "BTC")
            .unwrap()
            .valor_usdt,
        Some(0.0)
    );

    // El pasivo acreditado se cierra y el permiso del mismo activo queda ausente.
    let marca = MARCA + 1;
    foto = cartera5_r7_foto(400.0, 1.0, 0.0, marca);
    foto["positions"] = json!([{
        "symbol":"BTCUSD", "positionSide":"LONG", "positionAmt":"0",
        "unrealizedProfit":0.0, "marginAsset":"BTC", "updateTime":marca
    }]);
    foto["assets"][1]
        .as_object_mut()
        .unwrap()
        .remove("marginAvailable");
    recibir(&puente, 0, &foto, marca).unwrap();
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
        (false, Some(200.0), Some(200.0), None)
    );
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
}

#[test]
fn cartera5_r7_wallet_ausente_o_no_finito_no_acredita_cobertura() {
    for desborde in [false, true] {
        let puente = PuenteCuenta::new();
        puente.activar_uso_cartera();
        puente.activar_cartera_v5();
        puente.abrir_socket(puente.era()).unwrap();
        let c = catalogo_con_bid_btc(Some(100.0));
        if desborde {
            let completa = cartera5_r7_foto(300.0, 0.0, 0.0, MARCA);
            recibir(&puente, 0, &completa, MARCA).unwrap();
            assert_eq!(
                puente.observacion_cartera(&c).unwrap().saldo_cartera,
                Some(300.0)
            );
            let marca = MARCA + 1;
            let gran_wallet = 1e307;
            let mut foto = cartera5_r7_foto(300.0, 0.0, 0.0, marca);
            foto["assets"][1]["walletBalance"] = json!(gran_wallet);
            foto["positions"] = json!([{
                "symbol":"BTCUSD", "positionSide":"LONG", "positionAmt":"1",
                "unrealizedProfit":-gran_wallet, "marginAsset":"BTC", "updateTime":marca
            }]);
            recibir(&puente, 0, &foto, marca).unwrap();
            let obs = puente.observacion_cartera(&c).unwrap();
            assert_eq!(
                (obs.completa, obs.techo, obs.saldo_cartera),
                (true, Some(300.0), None)
            );
            // La muestra siguiente sí tiene subtotal wallet finito. Así se
            // distingue una referencia inválida de un subtotal inválido.
            let marca = MARCA + 2;
            let mut foto = cartera5_r7_foto(400.0, 0.0, 0.0, marca);
            foto["assets"].as_array_mut().unwrap().push(json!({
                "asset":"USDC", "walletBalance":1.0, "updateTime":marca
            }));
            foto["positions"] = json!([{
                "symbol":"BTCUSD", "positionSide":"LONG", "positionAmt":"0",
                "unrealizedProfit":0.0, "marginAsset":"BTC", "updateTime":marca
            }]);
            recibir(&puente, 0, &foto, marca).unwrap();
        } else {
            let mut foto = cartera5_r7_foto(400.0, 1.0, 0.0, MARCA);
            foto["assets"][1]
                .as_object_mut()
                .unwrap()
                .remove("marginAvailable");
            recibir(&puente, 0, &foto, MARCA).unwrap();
        }
        let obs = puente.observacion_cartera(&c).unwrap();
        let patrimonio = desborde.then_some(300.0);
        assert_eq!(
            (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
            (false, patrimonio, patrimonio, None)
        );
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    }
}

#[test]
fn cartera5_r7_relevo_conserva_wallet_solo_con_la_misma_cuenta_acreditada() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    let cuenta = 7;
    puente.anunciar_cuenta(cuenta);
    puente.abrir_socket(puente.era()).unwrap();
    let c = catalogo(false);
    let foto = cartera5_r7_foto(300.0, 0.0, -100.0, MARCA);
    recibir(&puente, 0, &foto, MARCA).unwrap();
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.techo, obs.saldo_cartera),
        (true, Some(200.0), Some(300.0))
    );

    let (_, era) = puente.relevar_sesion(|| {
        puente.anunciar_cuenta(cuenta);
        ((), Some(1))
    });
    puente.abrir_socket(era.unwrap()).unwrap();
    for (marca, usdt, patrimonio, wallet) in [
        (MARCA + 1, 201.0, None, None),
        (MARCA + 2, 300.0, Some(200.0), Some(300.0)),
    ] {
        cartera5_r7_ws(&puente, marca, usdt, 100.0);
        let obs = puente.observacion_cartera(&c).unwrap();
        assert_eq!(
            (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
            (false, Some(200.0), patrimonio, wallet)
        );
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    }

    let (_, era) = puente.relevar_sesion(|| {
        puente.anunciar_cuenta(cuenta + 1);
        ((), Some(2))
    });
    puente.abrir_socket(era.unwrap()).unwrap();
    let marca = MARCA + 3;
    let mut foto = cartera5_r7_foto(300.0, 1.0, 0.0, marca);
    foto["assets"][1]
        .as_object_mut()
        .unwrap()
        .remove("marginAvailable");
    recibir(&puente, 2, &foto, marca).unwrap();
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
        (false, None, None, None)
    );
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));

    let marca = MARCA + 4;
    let mut foto = cartera5_r7_foto(120.0, 1.0, 100.0, marca);
    foto["assets"][1]["marginAvailable"] = json!(false);
    recibir(&puente, 2, &foto, marca).unwrap();
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.techo, obs.saldo_cartera),
        (true, Some(220.0), Some(120.0))
    );
    cartera5_r7_ws(&puente, MARCA + 5, 120.0, 1.0);
    let obs = puente.observacion_cartera(&c).unwrap();
    assert_eq!(
        (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
        (false, Some(220.0), Some(220.0), Some(120.0))
    );
    assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
}

#[test]
fn cartera5_r7_foto_completa_renueva_juntas_las_referencias() {
    let puente = PuenteCuenta::new();
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    puente.abrir_socket(puente.era()).unwrap();
    let c = catalogo(true);
    for (marca, usdt, btc, pnl, techo, wallet) in [
        (MARCA, 300.0, 1.0, -100.0, 200.0, 390.0),
        (MARCA + 1, 400.0, 0.0, 100.0, 500.0, 400.0),
    ] {
        let mut foto = cartera5_r7_foto(usdt, btc, pnl, marca);
        foto["positions"].as_array_mut().unwrap().push(json!({
            "symbol":"BTCUSD", "positionSide":"LONG", "positionAmt":btc,
            "unrealizedProfit":-btc, "marginAsset":"BTC", "updateTime":marca
        }));
        foto["totalMarginBalance"] = json!(techo);
        recibir(&puente, 0, &foto, marca).unwrap();
        let obs = puente.observacion_cartera(&c).unwrap();
        assert_eq!(
            (obs.completa, obs.techo, obs.saldo_cartera),
            (true, Some(techo), Some(wallet))
        );
    }
    for (marca, usdt, patrimonio, wallet) in [
        (MARCA + 2, 399.0, None, None),
        (MARCA + 3, 400.0, Some(500.0), Some(400.0)),
    ] {
        let mut foto = cartera5_r7_foto(usdt, 1.0, 100.0, marca);
        foto["assets"][1]
            .as_object_mut()
            .unwrap()
            .remove("marginAvailable");
        recibir(&puente, 0, &foto, marca).unwrap();
        let obs = puente.observacion_cartera(&c).unwrap();
        assert_eq!(
            (obs.completa, obs.techo, obs.equity, obs.saldo_cartera),
            (false, Some(500.0), patrimonio, wallet)
        );
        assert!(puente.con_capital_cartera(&c, |_, _, cap| cap.is_none()));
    }
}

/// Cifras de la cuenta de Testnet con una posición abierta (23 dic 2026, 20:52 Bogotá);
/// sólo cambian las marcas de tiempo.
fn cuenta_real() -> serde_json::Value {
    json!({
        "multiAssetsMargin": true, "updateTime": 0,
        "totalInitialMargin": "0.38387933", "totalWalletBalance": "7050.64010441",
        "totalMarginBalance": "7050.64010441", "availableBalance": "7050.25622508",
        "assets": [
            {"asset":"BTC","walletBalance":"0.01000000","marginAvailable":true,"updateTime":MARCA},
            {"asset":"USDT","walletBalance":"1655.84314355","marginAvailable":true,"updateTime":MARCA + 9},
            {"asset":"USDC","walletBalance":"5000.00000000","marginAvailable":true,"updateTime":MARCA}
        ],
        "positions": [
            {"symbol":"TRXUSDT","positionSide":"LONG","positionAmt":"27","unrealizedProfit":"0.00000000","updateTime":MARCA + 9},
            {"symbol":"TRXUSDT","positionSide":"SHORT","positionAmt":"0","unrealizedProfit":"0.00000000","updateTime":0}
        ]
    })
}

const INDICES: &str = r#"[
 {"symbol":"USDTUSD","time":1000,"index":"0.99893418","bidBuffer":"0.0001","askBuffer":"0.0001","bidRate":"0.99883428","askRate":"0.99903407"},
 {"symbol":"BTCUSD","time":1000,"index":"47065.75497456","bidBuffer":"0.05","askBuffer":"0.05","bidRate":"44712.46722583","askRate":"49419.04272329"},
 {"symbol":"USDCUSD","time":1000,"index":"0.99992011","bidBuffer":"0.01","askBuffer":"0.02","bidRate":"0.98992091","askRate":"1.01991851"}]"#;

/// El camino del host entero: petición HTTP, lectura, corte y capital publicable.
async fn refrescar_con(
    puente: &Arc<PuenteCuenta>,
    cuenta: &serde_json::Value,
) -> (Result<Option<f64>, String>, Option<Option<f64>>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let escucha = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", escucha.local_addr().unwrap());
    let cuenta = cuenta.to_string();
    let servidor = tokio::spawn(async move {
        loop {
            let (mut s, _) = escucha.accept().await.unwrap();
            let mut pedido = vec![0; 8192];
            let n = s.read(&mut pedido).await.unwrap();
            let indices = String::from_utf8_lossy(&pedido[..n]).contains("/fapi/v1/assetIndex");
            let cuerpo = if indices { INDICES } else { &cuenta };
            let r = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{cuerpo}",
                cuerpo.len()
            );
            s.write_all(r.as_bytes()).await.unwrap();
        }
    });
    let ejecutor = OrderExecutor::new(String::new(), "offline-contract".into(), false)
        .con_base_de_prueba(&base);
    let oms = OmsSession::new(
        Arc::new(arc_swap::ArcSwap::from_pointee(ejecutor)),
        Arc::new(AtomicBool::new(false)),
    );
    let catalogo = Arc::new(Mutex::new(CatalogoColateral::con_ventanas(
        CatalogoColateral::ventana_frescura_rest(),
        CatalogoColateral::ventana_frescura_rest(),
    )));
    let freno = FrenoCartera::nuevo(puente, Arc::clone(&catalogo));
    let r = freno
        .refrescar_uso_cartera(&oms, std::time::Duration::from_secs(5))
        .await;
    servidor.abort();
    let c = catalogo.lock().unwrap();
    let capital = puente.con_capital_cartera(&c, |_, _, cap| cap.map(|c| c.disponible));
    (r, capital)
}

fn puente_f2() -> Arc<PuenteCuenta> {
    // Misma sesión que un OmsSession recién creado.
    let oms = OmsSession::new(
        Arc::new(arc_swap::ArcSwap::from_pointee(OrderExecutor::new(
            String::new(),
            "offline-contract".into(),
            true,
        ))),
        Arc::new(AtomicBool::new(false)),
    );
    let puente = Arc::new(PuenteCuenta::con_sesion(oms.snapshot_token().generation()));
    puente.activar_uso_cartera();
    puente.activar_cartera_v5();
    puente.abrir_socket(puente.era()).unwrap();
    puente
}

fn evento(marca: u64, usdt: f64, trx: f64) -> EventoCartera {
    EventoCartera {
        tiempo_ms: Some(marca),
        activos: vec![(
            "USDT".into(),
            FilaSaldoActivo {
                wallet_balance: Some(usdt),
                margin_available: None,
                cross_wallet: None,
                balance_change: None,
                marca_ms: None,
            },
        )],
        posiciones: vec![FilaPosicionCartera {
            clave: ("TRXUSDT".into(), "LONG".into()),
            margin_asset: Some("USDT".into()),
            cantidad: Some(trx),
            upnl: Some(0.0),
            marca_ms: None,
        }],
    }
}

#[tokio::test]
async fn cartera_f2_la_lectura_real_se_acredita_y_da_capital() {
    let puente = puente_f2();
    let (r, capital) = refrescar_con(&puente, &cuenta_real()).await;
    assert_eq!(r, Ok(Some(7050.64010441)));
    assert_eq!(capital, Some(Some(7050.25622508)));
}

#[tokio::test]
async fn cartera_f2_solo_acredita_una_instantanea_que_cuadra_y_no_retrocede() {
    let futuro = json!(u64::MAX / 2);
    let casos: [(&str, &str, serde_json::Value); 6] = [
        (
            "disponible descuadrado",
            "/availableBalance",
            json!("7050.25622608"),
        ),
        ("sin margen inicial", "/totalInitialMargin", json!(null)),
        (
            "saldo cambiado tras la petición",
            "/assets/1/updateTime",
            futuro.clone(),
        ),
        (
            "posición cambiada tras la petición",
            "/positions/0/updateTime",
            futuro.clone(),
        ),
        ("raíz posterior al corte", "/updateTime", futuro),
        (
            "saldo anterior al del stream",
            "/assets/1/updateTime",
            json!(MARCA + 8),
        ),
    ];
    for (caso, campo, valor) in casos {
        let puente = puente_f2();
        puente
            .observar_cartera_stream(
                puente.era(),
                puente.socket(),
                &evento(MARCA + 9, 1655.84314355, 27.0),
            )
            .unwrap();
        let mut cuenta = cuenta_real();
        *cuenta.pointer_mut(campo).unwrap() = valor;
        let (r, capital) = refrescar_con(&puente, &cuenta).await;
        assert_eq!(r, Err("CARTERA_REST_CORTE_NO_ACREDITADO".into()), "{caso}");
        assert_eq!(capital, None, "{caso}");
        // La lectura buena que llega después sí se acredita.
        let (r, capital) = refrescar_con(&puente, &cuenta_real()).await;
        assert_eq!((r.is_ok(), capital.is_some()), (true, true), "{caso}");
    }
}

#[tokio::test]
async fn cartera_f2_un_evento_atrasado_que_la_lectura_no_traia_se_aplica_y_pide_otra() {
    let puente = puente_f2();
    refrescar_con(&puente, &cuenta_real()).await.0.unwrap();
    let mut c = catalogo(true);
    for fila in execution_engine::colateral_index::parsear_asset_index_rest(INDICES).unwrap() {
        c.insertar(fila);
    }
    let ver = |ev: &EventoCartera| {
        puente
            .observar_cartera_stream(puente.era(), puente.socket(), ev)
            .unwrap();
        (
            puente.observacion_cartera(&c).unwrap().saldo_cartera,
            puente.con_capital_cartera(&c, |_, _, cap| cap.is_some()),
        )
    };
    let (saldo, operable) = ver(&evento(MARCA + 9, 1655.84314355, 27.0));
    assert!(operable, "la lectura ya traía este evento");
    let (tras_viejo, operable) = ver(&evento(MARCA + 5, 1.0, 1.0));
    assert_eq!(
        (tras_viejo, operable),
        (saldo, true),
        "más viejo que la lectura"
    );
    let (tras_nuevo, operable) = ver(&evento(MARCA + 20, 1000.0, 27.0));
    assert!(!operable, "la lectura no lo traía: hay que pedir otra");
    assert!(tras_nuevo.unwrap() < saldo.unwrap() - 600.0);
}

/// Casos límite de la revisión del PR 253: ante la duda se retira el capital, y la lectura
/// siguiente que sí cuadra con el stream lo devuelve.
#[test]
fn cartera_f2_casos_limite_entre_la_lectura_y_el_stream() {
    const USDT: f64 = 1655.84314355;
    const CORTE: u64 = MARCA + 100;
    let mut c = catalogo(true);
    for fila in execution_engine::colateral_index::parsear_asset_index_rest(INDICES).unwrap() {
        c.insertar(fila);
    }
    let lectura = |cambios: &[(&str, serde_json::Value)]| {
        let mut cuenta = cuenta_real();
        for (campo, valor) in cambios {
            *cuenta.pointer_mut(campo).unwrap() = valor.clone();
        }
        parse_account_cartera_uso(&cuenta.to_string()).unwrap()
    };
    let llega = |puente: &PuenteCuenta, ev: &EventoCartera| {
        puente
            .observar_cartera_stream(puente.era(), puente.socket(), ev)
            .unwrap()
    };
    let sin_posiciones = |mut ev: EventoCartera| {
        ev.posiciones.clear();
        ev
    };
    let usdc = |marca, saldo| {
        let mut ev = sin_posiciones(evento(marca, saldo, 0.0));
        ev.activos[0].0 = "USDC".into();
        ev
    };
    let (saldo, marca_usdt) = ("/assets/1/walletBalance", "/assets/1/updateTime");
    let (cantidad, marca_trx) = ("/positions/0/positionAmt", "/positions/0/updateTime");
    let marca_usdc = "/assets/2/updateTime";

    // (caso, lectura, eventos que llegan después, ¿queda capital?, lectura siguiente)
    let casos = [
        (
            "dos llenados con la misma marca y la lectura sólo traía el primero",
            lectura(&[]),
            vec![
                evento(MARCA + 9, USDT, 27.0),
                evento(MARCA + 9, 1655.8, 37.0),
            ],
            false,
            lectura(&[(saldo, json!("1655.8")), (cantidad, json!("37"))]),
        ),
        (
            "dos cambios de saldo con la misma marca y la lectura sólo traía el primero",
            lectura(&[]),
            vec![sin_posiciones(evento(MARCA + 9, 1655.8, 0.0))],
            false,
            lectura(&[(saldo, json!("1655.8"))]),
        ),
        (
            "otra posición con la misma marca y el mismo saldo",
            lectura(&[]),
            vec![evento(MARCA + 9, USDT, 37.0)],
            false,
            lectura(&[(cantidad, json!("37"))]),
        ),
        (
            "dos llenados con la misma marca y la lectura ya traía los dos",
            lectura(&[]),
            vec![
                evento(MARCA + 9, 1655.84428207, 17.0),
                evento(MARCA + 9, USDT, 27.0),
            ],
            false,
            lectura(&[]),
        ),
        (
            "cierre que la lectura no traía",
            lectura(&[]),
            vec![evento(MARCA + 20, USDT, 0.0)],
            false,
            lectura(&[
                (marca_usdt, json!(MARCA + 20)),
                (cantidad, json!("0")),
                (marca_trx, json!(MARCA + 20)),
            ]),
        ),
        (
            "financiación que la lectura no traía",
            lectura(&[]),
            vec![sin_posiciones(evento(MARCA + 20, USDT - 0.01, 0.0))],
            false,
            lectura(&[
                (saldo, json!("1655.83314355")),
                (marca_usdt, json!(MARCA + 20)),
            ]),
        ),
        (
            "financiación que la lectura ya traía",
            lectura(&[(marca_usdt, json!(MARCA + 20))]),
            vec![sin_posiciones(evento(MARCA + 20, USDT, 0.0))],
            true,
            lectura(&[(marca_usdt, json!(MARCA + 20))]),
        ),
        (
            "activo sin marca en la lectura",
            lectura(&[(marca_usdc, json!(0))]),
            vec![usdc(MARCA + 5, 4999.0)],
            false,
            lectura(&[(marca_usdc, json!(MARCA + 6))]),
        ),
    ];
    for (caso, primera, eventos, queda, siguiente) in &casos {
        let puente = puente_f2();
        let sesion = puente.sesion();
        let operable = || puente.con_capital_cartera(&c, |_, _, cap| cap.is_some());
        recibir_en(&puente, sesion, primera, CORTE, CORTE + 5, Some(CORTE)).expect(caso);
        assert!(operable(), "{caso}: la primera lectura acredita");
        for ev in eventos {
            llega(&puente, ev);
        }
        assert_eq!(operable(), *queda, "{caso}");
        recibir_en(
            &puente,
            sesion,
            siguiente,
            CORTE + 50,
            CORTE + 55,
            Some(CORTE + 50),
        )
        .expect(caso);
        assert!(operable(), "{caso}: la lectura siguiente acredita");
    }

    // Un cierre ya visto no resucita con un evento anterior.
    let puente = puente_f2();
    let sesion = puente.sesion();
    let operable = || puente.con_capital_cartera(&c, |_, _, cap| cap.is_some());
    llega(&puente, &evento(MARCA + 30, USDT, 0.0));
    let cerrada = lectura(&[
        (marca_usdt, json!(MARCA + 30)),
        (cantidad, json!("0")),
        (marca_trx, json!(MARCA + 30)),
    ]);
    recibir_en(&puente, sesion, &cerrada, CORTE, CORTE + 5, Some(CORTE)).unwrap();
    llega(&puente, &evento(MARCA + 25, USDT, 27.0));
    assert!(operable(), "el evento anterior al cierre se descarta");

    // La lectura de otra sesión no se registra.
    let obsoleta = Err("CARTERA_REST_OBSOLETA".to_string());
    let puente = puente_f2();
    let sesion = puente.sesion();
    let operable = || puente.con_capital_cartera(&c, |_, _, cap| cap.is_some());
    let buena = lectura(&[]);
    assert_eq!(
        recibir_en(&puente, sesion + 1, &buena, CORTE, CORTE + 5, Some(CORTE)),
        obsoleta
    );
    assert!(!operable(), "otra sesión");

    // Un cambio entre registrar y aceptar anula la lectura.
    let ticket = puente.ticket_uso_cartera(|| CORTE);
    let en_vuelo = puente
        .registrar_respuesta_uso_cartera(ticket, sesion, &buena, CORTE + 5, Some(CORTE))
        .unwrap();
    llega(&puente, &evento(MARCA + 20, USDT, 28.0));
    assert_eq!(puente.aceptar_uso_cartera(en_vuelo), obsoleta);
    assert!(!operable(), "evento entre registrar y aceptar");

    // Con el margen por debajo del inicial, Binance recorta el disponible a cero: no cuadra.
    assert!(buena.disponible_cuadra());
    assert!(!lectura(&[
        ("/totalInitialMargin", json!("7060")),
        ("/availableBalance", json!("0")),
    ])
    .disponible_cuadra());
}

#[test]
fn margen_f2_restaura_capital_solo_tras_dos_cortes_admitidos() {
    let p = Arc::new(PuenteCuenta::new());
    p.activar_uso_cartera();
    p.activar_cartera_v5();
    let ex = OrderExecutor::new(String::new(), "offline-contract".into(), true);
    let flujo = execution_engine::user_data_stream::UserDataStreamer::new(
        ex.client().clone(),
        ex.registry(),
    )
    .with_puente(Arc::clone(&p));
    flujo.primer_socket_abierto();
    let cat = catalogo(false);
    let saldo = || p.con_capital_cartera(&cat, |_, _, capital| capital.is_some());
    let foto = |corte| {
        let mut cuerpo = cuenta_en_corte(&leer(50.0, 0.0, false, true, Some(50.0), 0.0), corte);
        cuerpo["totalMaintMargin"] = json!(0);
        recibir(&p, 0, &cuerpo, corte).unwrap();
    };
    foto(MARCA);
    assert!(saldo());
    flujo.dispatch(br#"{"e":"MARGIN_CALL","E":1001}"#);
    assert!(!saldo() && p.cartera_necesita_resincronizar());
    foto(MARCA + 2);
    assert!(!saldo() && p.cartera_necesita_resincronizar());
    foto(MARCA + 3);
    assert!(saldo() && !p.cartera_necesita_resincronizar());
}
