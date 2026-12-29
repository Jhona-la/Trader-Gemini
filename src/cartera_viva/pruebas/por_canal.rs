use super::*;
use tokio::time::advance;

#[tokio::test(start_paused = true)]
async fn red_muda_y_giro_hace_dos_segundos() {
    let b = plaza();
    b.origen_utc.store(T, std::sync::atomic::Ordering::Relaxed);
    let canal = b.canal().unwrap();
    responder(&b, CUENTA, red("0.25", "1000"));
    b.cuenta(false).await.unwrap();
    let viejo = Pedido::cierre(S, 0.25, 20, Some(reglas_prueba())).unwrap();
    assert!(oido::abre(&canal.privada).admite_salida(&viejo));
    responder(&b, CUENTA, Err(format!("{CUENTA} devolvió HTTP 408")));
    let error = b.cuenta(true).await.err().unwrap();
    assert!(falta_transporte(&error));
    assert!(falta_transporte(&format!("sin respuesta de {BREVE}")));
    assert!(!falta_transporte("cuenta y positionRisk discrepan"));
    b.actualizar(
        &json!({"e":"ACCOUNT_UPDATE","T":T+1,"E":T+2,"a":{"B":[],"P":[
        {"s":S,"ps":"LONG","pa":"0","ep":"0","up":"0"},
        {"s":S,"ps":"SHORT","pa":"-0.3","ep":"100","up":"0"}]}}),
    )
    .unwrap();
    advance(Duration::from_secs(2)).await;
    let mut m = motor();
    let mut pedidos = Vec::new();
    m.liquidar_por_canal(canal, T + 2000, &contratos(), &mut pedidos)
        .unwrap();
    assert!(pedidos.is_empty());
    m.registro.diario.liquidando = true;
    m.liquidar_por_canal(canal, T + 2000, &contratos(), &mut pedidos)
        .unwrap();
    let p = pedidos.iter().find(|p| p.simbolo == S).unwrap();
    assert_eq!(p.esperado, Some((Lado::Compra, 0.3)));
    assert!(p.consulta.contains("positionSide=SHORT"));
    assert!(pedidos.iter().all(Pedido::no_abre));
    let alta = primero(&mut motor());
    {
        let privada = oido::abre(&canal.privada);
        assert!(privada.admite_salida(p));
        let parcial = Pedido::cierre(S, -0.1, 21, Some(reglas_prueba())).unwrap();
        assert!(privada.admite_salida(&parcial));
        let exceso = Pedido::cierre(S, -0.4, 22, Some(reglas_prueba())).unwrap();
        assert!(!privada.admite_salida(&exceso));
        assert!(!privada.admite_salida(&viejo));
        assert!(!privada.admite_salida(&alta));
    }
    advance(Duration::from_secs(1)).await;
    assert!(!oido::abre(&canal.privada).admite_salida(p));
    oido::abre(&canal.privada).latido();
    assert!(oido::abre(&canal.privada).para_salir().is_none());
}

#[tokio::test(start_paused = true)]
async fn la_voz_no_alarga_los_dos_minutos() {
    let b = plaza();
    responder(&b, CUENTA, red("0.25", "1000"));
    b.cuenta(false).await.unwrap();
    for segundo in 1..=120 {
        advance(Duration::from_secs(1)).await;
        let mut privada = oido::abre(&b.canal().unwrap().privada);
        privada.latido();
        assert_eq!(privada.para_salir().is_some(), segundo < 120);
    }
}

/// Una compra se llena, se vuelve a preguntar por la cuenta, no contesta, y el aviso de la compra llega después de preguntar.
#[tokio::test(start_paused = true)]
async fn preguntar_sin_respuesta_no_borra_lo_que_se_sabia() {
    let b = plaza();
    b.origen_utc.store(T, std::sync::atomic::Ordering::Relaxed);
    let canal = b.canal().unwrap();
    responder(&b, CUENTA, red("0", "1000"));
    b.cuenta(false).await.unwrap();
    advance(Duration::from_millis(10)).await;
    responder(&b, CUENTA, Err(format!("{CUENTA} devolvió HTTP 408")));
    assert!(falta_transporte(&b.cuenta(true).await.err().unwrap()));
    let posicion = |t: u64, q: &str| json!({"T":t,"E":t+1,"a":{"B":[],"P":[{"s":S,"ps":"LONG","pa":q,"ep":"100","up":"0"}]}});
    b.actualizar(&posicion(T + 5, "0.5")).unwrap();
    let cierre = Pedido::cierre(S, 0.5, 20, Some(reglas_prueba())).unwrap();
    assert!(oido::abre(&canal.privada).admite_salida(&cierre));
    // Con la siguiente lectura en marcha, un aviso de antes de pedirla no la estropea; uno de después, sí
    for (cuando, vale) in [(T + 7, true), (T + 40, false)] {
        advance(Duration::from_millis(10)).await;
        let inicio = T + 30;
        oido::abre(&canal.privada).cuenta(true, inicio);
        b.actualizar(&posicion(cuando, "0.6")).unwrap();
        let nueva = Cuenta {
            patrimonio: 999.,
            ..Default::default()
        };
        let texto = red("0.6", "999").unwrap();
        let leida = oido::abre(&canal.privada).comparar(&nueva, &texto, false);
        assert_eq!(leida.is_ok(), vale, "{cuando}");
        if vale {
            // Uno de antes de preguntar que llega tarde ya venía en la respuesta
            b.actualizar(&posicion(T + 12, "0.9")).unwrap();
            let privada = oido::abre(&canal.privada);
            assert!(privada.para_salir().unwrap().posiciones.is_empty());
        }
    }
}

// Binance USD-M, User Data Streams. Las cantidades y los identificadores son los de la mesa de prueba.
fn orden(t: u64, estado: &str, total: &str) -> Value {
    json!({"e":"ORDER_TRADE_UPDATE","E":t+1,"T":t,"o":{
        "s":S,"c":"bolsa-v1-7","S":"BUY","o":"LIMIT","f":"GTX","q":"0.750",
        "p":"100","ap":"100","sp":"0","x":if estado=="CANCELED" {"CANCELED"} else {"TRADE"},
        "X":estado,"i":8886774,"l":"0.10","z":total,"L":"100","T":t,"t":t,
        "m":true,"R":false,"ps":"LONG","rp":"0","N":"USDT","n":"0.001"}})
}

fn movida(t: u64, estado: &str, lleno: &str) -> Value {
    let mut v = orden(T + t, estado, lleno);
    v["o"]["i"] = json!(12);
    v["o"]["q"] = json!("0.650");
    v["o"]["p"] = json!("100.25");
    v
}

#[test]
fn el_llenado_de_la_movida_se_adelanta_al_put() {
    let (mut m, p) = cambio_en_vuelo();
    let mut ajena = movida(6050, "PARTIALLY_FILLED", "0.35");
    ajena["o"]["q"] = json!("0.850");
    assert!(m.aviso(oido::PREFIJO_BOLSA, &ajena).is_none());
    let parcial = movida(6100, "PARTIALLY_FILLED", "0.35");
    assert!(m.aviso(oido::PREFIJO_BOLSA, &parcial).is_some());
    assert!(m.aviso(oido::PREFIJO_BOLSA, &parcial).is_none());
    assert!((m.ronda.as_ref().unwrap().mesa.posicion(0) - 0.35).abs() < 1e-9);
    assert!(m.seguimiento[&7].en_vuelo);
    assert!(m
        .aviso(oido::PREFIJO_BOLSA, &movida(6150, "FILLED", "0.65"))
        .is_some());
    m.respuesta(&p, acuse(&p, "PARTIALLY_FILLED", 100.25, 0.65, 0.15), 6200);
    assert!(m.seguimiento.is_empty() && m.registro.pendientes.is_empty());
    assert!((m.ronda.as_ref().unwrap().mesa.posicion(0) - 0.65).abs() < 1e-9);
    assert!(cotiza(&mut m, 12_000, 100.5).is_empty());
}

/// El caso que debe fallar: esperar en el libro deja de ser gratis y la cartera sigue abriendo.
#[test]
fn si_esperar_empieza_a_costar_ese_contrato_no_se_abre_mas() {
    for (espera, paga, veta) in [
        (true, "0.001", true),
        (true, "0", false),
        (false, "0.04", false),
    ] {
        let mut m = motor();
        m.indice = 1;
        primero(&mut m);
        let mut v = orden(T + 100, "PARTIALLY_FILLED", "0.10");
        (v["o"]["m"], v["o"]["n"]) = (espera.into(), paga.into());
        assert!(m.aviso(oido::PREFIJO_BOLSA, &v).is_some());
        assert_eq!(m.registro.diario.sin_abrir.contains(S), veta, "{paga}");
    }
}

#[tokio::test(start_paused = true)]
async fn corte_de_cuenta_con_put_en_vuelo_se_resuelve_por_id() {
    let b = plaza();
    let (mut m, p) = cambio_en_vuelo();
    responder(&b, CUENTA, red("0.15", "1000"));
    b.cuenta(false).await.unwrap();
    *oido::abre(&b.canal().unwrap().privada) = Default::default();
    responder(&b, BREVE, red("0.35", "1000"));
    let c = b.cuenta(false).await.unwrap();
    assert!(m.por_conciliar(&c).is_empty());
    assert!(m.seguimiento[&7].en_vuelo);
    m.respuesta(&p, Err("se perdió el acuse".into()), 6200);
    let q = unico(m.programar(T + 7000, vec![], true), Metodo::Get);
    assert!(q.consulta.contains("origClientOrderId=seis-v1-7"));
    m.respuesta(&q, acuse(&q, "PARTIALLY_FILLED", 100.25, 0.65, 0.35), 7150);
    assert!((m.ronda.as_ref().unwrap().mesa.posicion(0) - c.posiciones[S]).abs() < 1e-9);
    assert!(m
        .aviso(oido::PREFIJO_BOLSA, &movida(7200, "FILLED", "0.65"))
        .is_some());
    assert!(cotiza(&mut m, 13_000, 100.5).is_empty());
    assert!(m.registro.pendientes.is_empty());
}

#[test]
fn el_aviso_de_la_olvidada_no_toca_la_siguiente_del_mismo_contrato() {
    let mut m = motor();
    let p = primero(&mut m);
    m.respuesta(&p, acuse(&p, "CANCELED", 100.0, 0.75, 0.0), 100);
    let nueva = cotiza(&mut m, 6000, 100.0).remove(0);
    assert_eq!(nueva.id, 8);
    assert!(m
        .aviso(oido::PREFIJO_BOLSA, &orden(T + 6100, "FILLED", "0.75"))
        .is_none());
    assert_eq!(m.registro.pendientes, Abiertas::from([(8, S.into())]));
    assert!(m.seguimiento[&8].en_vuelo);
    assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.0);
}

#[test]
fn a_trozos_solo_cuenta_el_acumulado_de_esa_orden() {
    let mut m = motor();
    let p = primero(&mut m);
    let parcial = orden(T + 10, "PARTIALLY_FILLED", "0.20");
    assert!(m.aviso(oido::PREFIJO_BOLSA, &parcial).is_some());
    assert!(m.aviso(oido::PREFIJO_BOLSA, &parcial).is_none());
    let mut ajena = orden(T + 11, "FILLED", "0.75");
    ajena["o"]["i"] = 8886775.into();
    assert!(m.aviso(oido::PREFIJO_BOLSA, &ajena).is_none());
    assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.2);
    assert!(m.seguimiento[&p.id].en_vuelo, "aún falta el acuse del POST");
    for (campo, malo) in [
        ("s", "OTRAUSDT"),
        ("c", "seis-v1-7"),
        ("c", "bolsa-v1-8"),
        ("c", "bolsa-v1-07"),
        ("S", "SELL"),
        ("q", "1"),
        ("z", "NaN"),
    ] {
        let mut otra = orden(T + 20, "FILLED", "0.75");
        otra["o"][campo] = malo.into();
        assert!(m.aviso(oido::PREFIJO_BOLSA, &otra).is_none());
    }
    assert!(m
        .aviso(oido::PREFIJO_BOLSA, &orden(T + 9, "CANCELED", "0.20"))
        .is_none());
    assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.2);
    assert!(m.registro.pendientes.contains_key(&p.id));
    m.respuesta(
        &p,
        Ok(Respuesta::Parte {
            llenado: 0.0,
            sigue: true,
        }),
        15,
    );
    assert!(m
        .aviso(
            oido::PREFIJO_BOLSA,
            &orden(T + 30, "PARTIALLY_FILLED", "0.40")
        )
        .is_some());
    assert!(m
        .aviso(oido::PREFIJO_BOLSA, &orden(T + 31, "CANCELED", "0.10"))
        .is_none());
    assert!(m.registro.pendientes.contains_key(&p.id));
    assert!(m
        .aviso(oido::PREFIJO_BOLSA, &orden(T + 32, "CANCELED", "0.40"))
        .is_some());
    assert!(m
        .aviso(
            oido::PREFIJO_BOLSA,
            &orden(T + 30, "PARTIALLY_FILLED", "0.40")
        )
        .is_none());
    assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.4);
    assert!(m.seguimiento.is_empty());
    let resto = paso(&mut m, T + 5000, &cuenta(0.4, INICIO), Some(&objetivo()));
    assert_eq!(resto[0].esperado, Some((Lado::Compra, 0.35)));
}

#[test]
fn dos_ejecuciones_del_mismo_milisegundo_pueden_aumentar_el_acumulado() {
    let mut m = motor();
    primero(&mut m);
    let parcial = orden(T + 1, "PARTIALLY_FILLED", "0.25");
    assert!(m.aviso(oido::PREFIJO_BOLSA, &parcial).is_some());
    assert!(m.aviso(oido::PREFIJO_BOLSA, &parcial).is_none());
    assert!(m
        .aviso(oido::PREFIJO_BOLSA, &orden(T + 1, "FILLED", "0.75"))
        .is_some());
    assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.75);
    assert!(m.registro.pendientes.is_empty());
}

#[test]
fn una_salida_no_se_retira_por_nota() {
    let mut m = motor();
    m.por_nota = Some(Mapa::new());
    let mut o = objetivo();
    o.pesos.get_mut(S).unwrap().0 = 0.0;
    let salida = paso(&mut m, T, &cuenta(0.75, INICIO), Some(&o)).remove(0);
    assert!(salida.no_abre());
    assert!(!m.invalidar_entrada(salida.id, strategy_core::bolsa_abierta::Nota::Fuera));
    assert!(!m.seguimiento[&salida.id].quitar);
}

#[test]
fn tres_idas_y_vueltas_reservan_siempre_la_retirada() {
    let mut m = motor();
    m.por_nota = Some(Mapa::new());
    let mut p = primero(&mut m);
    let mut enviados = 1;
    for i in 0..10 {
        let t = T + i * 1000;
        m.respuesta(
            &p,
            Ok(Respuesta::Parte {
                llenado: 0.,
                sigue: true,
            }),
            i,
        );
        assert!(m.invalidar_entrada(p.id, strategy_core::bolsa_abierta::Nota::Fuera));
        let baja = m.programar(t, vec![], true).remove(0);
        assert_eq!(baja.metodo, Metodo::Delete);
        enviados += 1;
        m.respuesta(
            &baja,
            Ok(Respuesta::Parte {
                llenado: 0.,
                sigue: false,
            }),
            i,
        );
        let nueva = |id| {
            let mut q = primero(&mut motor());
            q.id = id;
            q
        };
        assert!(m
            .programar(t, vec![(0, nueva(20 + i), 100.)], true)
            .is_empty());
        m.nueva_nota(|s| s == S);
        let mut altas = m.programar(t, vec![(0, nueva(30 + i), 100.)], true);
        if altas.is_empty() {
            break;
        }
        p = altas.remove(0);
        enviados += 1;
    }
    assert_eq!(enviados, 6);
}

#[test]
fn la_retirada_en_vuelo_se_cruza_con_un_llenado() {
    let mut m = motor();
    m.por_nota = Some(Mapa::new());
    let p = primero(&mut m);
    m.respuesta(
        &p,
        Ok(Respuesta::Parte {
            llenado: 0.0,
            sigue: true,
        }),
        0,
    );
    use strategy_core::bolsa_abierta::Nota;
    assert!(!m.invalidar_entrada(p.id, Nota::Puntos(7.)));
    assert!(m.invalidar_entrada(p.id, Nota::Puntos(5.)));
    let quitar = m.programar(T + 1, vec![], true).remove(0);
    assert_eq!(quitar.metodo, Metodo::Delete);
    assert!(m
        .aviso(
            oido::PREFIJO_BOLSA,
            &orden(T + 2, "PARTIALLY_FILLED", "0.25")
        )
        .is_some());
    assert!(m.programar(T + 3, vec![], true).is_empty());
    let lleno = orden(T + 4, "FILLED", "0.75");
    assert!(m.aviso(oido::PREFIJO_BOLSA, &lleno).is_some());
    m.respuesta(&quitar, Err("respuesta perdida".into()), 5);
    assert!(m.aviso(oido::PREFIJO_BOLSA, &lleno).is_none());
    assert!(m.registro.pendientes.is_empty() && m.seguimiento.is_empty());
    assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.75);
    assert!(paso(&mut m, T + 10_000, &cuenta(0.75, INICIO), Some(&objetivo())).is_empty());
}

#[test]
fn el_aviso_de_retirada_solo_libera_la_linea_una_vez() {
    let mut m = motor();
    let p = primero(&mut m);
    m.respuesta(&p, acuse(&p, "NEW", 100.0, 0.75, 0.0), 0);
    m.seguimiento.get_mut(&p.id).unwrap().quitar = true;
    let quitar = unico(m.programar(T + 6000, vec![], true), Metodo::Delete);
    let fin = orden(T + 6005, "CANCELED", "0.15");
    assert_eq!(m.aviso(oido::PREFIJO_BOLSA, &fin), Some(Some(0)));
    assert!(m.aviso(oido::PREFIJO_BOLSA, &fin).is_none());
    let t = T + 6005;
    let lote = m.gestionar(t, &libro(t), false, Some(0)).unwrap();
    assert_eq!(lote.len(), 1);
    assert_eq!(lote[0].esperado, Some((Lado::Compra, 0.6)));
    m.respuesta(&quitar, acuse(&quitar, "CANCELED", 100.0, 0.75, 0.15), 6010);
    assert_eq!(m.registro.pendientes, Abiertas::from([(8, S.into())]));
    assert!(m
        .gestionar(t, &libro(t), false, Some(0))
        .unwrap()
        .is_empty());
}

// Sin conservar la parada al quitar la normal, desaparece un contrato del recuento de N.
#[test]
fn una_parada_sola_sigue_ocupando_su_contrato() {
    let (mut m, _) = dos_motores(Some(1.0));
    let alta = decidir_en(&mut m, T, &cuenta(0., 50.), &[(S, 0.2)]).remove(0);
    m.protege = true;
    m.registro
        .diario
        .seguros
        .entry(S.into())
        .or_default()
        .vivas
        .insert("s".into(), (90., T));
    m.respuesta(&alta, acuse(&alta, "CANCELED", 100., 0.2, 0.), 1);
    assert!(oido::abre(&m.comun).cupo.vivas[0].contains(S));
    m.registro.diario.seguros.clear();
    m.gestionar(T + 1, &libro(T), true, None).unwrap();
    assert!(!oido::abre(&m.comun).cupo.vivas[0].contains(S));
}

// Sin el paso libre de la salida al cambiar el precio, con 60 contratos la venta queda atrás.
#[test]
fn el_cupo_comun_no_congela_el_precio_de_un_cierre() {
    let (mut a, _) = dos_motores(Some(1.0));
    let c = cuenta(0.5, 50.);
    let p = decidir_en(&mut a, T, &c, &[(S, 0.)]).remove(0);
    a.respuesta(
        &p,
        Ok(Respuesta::Parte {
            llenado: 0.,
            sigue: true,
        }),
        1,
    );
    let r = a.ronda.as_mut().unwrap();
    r.contratos = Some(60);
    r.mesa.habilitar_movimientos();
    r.mesa.quiero(0, 0.);
    let mut libros = libro(T + 6100);
    libros.get_mut(S).unwrap().venta = 100.5;
    let p = unico(
        a.gestionar(T + 6100, &libros, false, None).unwrap(),
        Metodo::Put,
    );
    assert!(p.no_abre());
}

fn plaza() -> Testnet {
    plaza_con_catalogo(json!({"symbols":[{"symbol":S},{"symbol":"FIJAUSDT"}]}))
}

fn plaza_con_catalogo(info: Value) -> Testnet {
    dos_plazas(info).1
}

/// Las monedas, que preguntan su cuenta, y la bolsa, que oye la suya: lo que hay con cada minuto.
fn dos_plazas(info: Value) -> (Testnet, Testnet) {
    let (mut monedas, mut bolsa) = Testnet::nueva("simulada", "simulado")
        .unwrap()
        .en_dos()
        .unwrap();
    for b in [&mut monedas, &mut bolsa] {
        b.de_bolsa
            .set(BTreeSet::from([S.into(), "FIJAUSDT".into()]))
            .unwrap();
        assert!(b
            .en_usdc
            .set(contrato::EnUsdc::del_catalogo(&info, false).unwrap())
            .is_ok());
        b.respuestas = Some(Mutex::default());
    }
    bolsa.canal = Some(oido::Canal::default());
    oido::abre(&bolsa.canal().unwrap().privada).latido();
    (monedas, bolsa)
}

fn responder(b: &Testnet, ruta: &'static str, cuerpo: Resultado<String>) {
    b.respuestas
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .push_back((Metodo::Get, ruta, cuerpo));
}

fn red(q: &str, saldo: &str) -> Resultado<String> {
    Ok(
        json!({"assets":[{"asset":"USDT","walletBalance":saldo,"unrealizedProfit":"0"}],
    "totalInitialMargin":"17","totalMaintMargin":"2",
    "positions":[{"symbol":S,"positionSide":"LONG","positionAmt":q,"unrealizedProfit":"0",
        "initialMargin":"1","leverage":"5","maxNotional":"1200","notional":"35"},
        {"symbol":"FIJAUSDT","positionSide":"SHORT","positionAmt":"-2",
        "unrealizedProfit":"0","initialMargin":"3","leverage":"5","notional":"-200"}]})
        .to_string(),
    )
}

#[tokio::test(start_paused = true)]
async fn cuatro_segundos_sin_cuenta_no_se_recompra_lo_que_ya_entro() {
    let b = plaza();
    let foto = |q, ruta| {
        let mut v: Value = serde_json::from_str(&red(q, "1000").unwrap()).unwrap();
        v["positions"].as_array_mut().unwrap().truncate(1);
        responder(&b, ruta, Ok(v.to_string()));
    };
    foto("0", CUENTA);
    let anterior = b.cuenta(false).await.unwrap();
    // La orden 7 se llenó al terminar la ronda. Su ACCOUNT_UPDATE no llegó.
    let mut m = motor();
    let p = primero(&mut m);
    m.respuesta(&p, acuse(&p, "FILLED", 100.0, 0.75, 0.75), 10);
    assert!(m.registro.pendientes.is_empty());
    advance(Duration::from_secs(4)).await;
    foto("0.75", BREVE);
    let actual = b.cuenta(false).await.unwrap();
    // Una ronda nueva sólo conoce la posición de la foto. La vieja sí produce la compra doble.
    let decide = |c: &Cuenta| {
        let mut siguiente = motor();
        siguiente.registro.siguiente = m.registro.siguiente;
        paso(&mut siguiente, T + 4000, c, Some(&objetivo()))
    };
    assert!(
        matches!(&decide(&anterior)[..], [p] if p.id == 8 && p.esperado == Some((Lado::Compra, 0.75)))
    );
    let salen = decide(&actual);
    assert!(
        salen.is_empty(),
        "recompra tras cuatro segundos de silencio: {salen:?}"
    );
    assert_eq!(actual.posiciones[S], 0.75);
}

#[test]
fn el_segundo_solo_se_habilita_entre_semana() {
    let mut c = Configuracion {
        activa: true,
        bolsa: true,
        cada_semana: Some(1),
        ..Default::default()
    };
    assert_eq!(c.comprobar(), Ok(true));
    assert_eq!(ajustes(&c).unwrap().cada_semana, 1000);
    c.cada_bolsa = Some(1);
    assert!(c.comprobar().is_err());
    c.cada_bolsa = None;
    c.cada_semana = Some(2);
    assert!(c.comprobar().is_err());
}

#[tokio::test(start_paused = true)]
async fn los_limites_son_de_la_cuenta_y_se_preguntan_una_vez_por_ciclo() {
    let b = plaza();
    let p = Peticion::privada(Metodo::Get, ESTADO_API, String::new()).unwrap();
    assert!(p.firmada && p.consulta.is_empty());
    assert_eq!((p.coste.peso, p.coste.ordenes), (10, 0));
    let t = T / cupo::CICLO_MS * cupo::CICLO_MS;
    b.revisar_cupo(t + 9999).await;
    let datos = json!({"indicators":{
        "BTCUSDT":[{"indicator":"UFR","value":0.51,"triggerValue":1.0,"isLocked":true,"plannedRecoverTime":t+900000},
                   {"indicator":"GCR","value":0.5,"triggerValue":1.0,"isLocked":true,"plannedRecoverTime":t+400000}],
        "ACCOUNT":[{"indicator":"TMV","value":10,"triggerValue":1,"isLocked":true,"plannedRecoverTime":t+15000}]
    }});
    responder(&b, ESTADO_API, Ok(datos.to_string()));
    b.revisar_cupo(t + 10_000).await;
    b.revisar_cupo(t + 10_250).await;
    assert!(oido::abre(b.respuestas.as_ref().unwrap()).is_empty());
    let bloqueada = |s, t| oido::abre(&b.estado_api).bloqueada(s, t);
    assert!(bloqueada("ETHUSDT", t + 14_999));
    assert!(!bloqueada("ETHUSDT", t + 15_000));
    assert!(bloqueada(S, t + 899_999));
    assert!(!bloqueada(S, t + 900_000));
    b.revisar_cupo(t + cupo::CICLO_MS + 9999).await;
    responder(&b, ESTADO_API, Err("HTTP 404".into()));
    b.revisar_cupo(t + cupo::CICLO_MS + 10_000).await;
    b.revisar_cupo(t + cupo::CICLO_MS + 11_000).await;
    assert!(bloqueada(S, t + cupo::CICLO_MS + 11_000));
    assert!(oido::abre(b.respuestas.as_ref().unwrap()).is_empty());
    assert!(!cupo::sobre_la_mitad(&datos["indicators"][S][1]));
    assert!(cupo::sobre_la_mitad(&datos["indicators"][S][0]));
}

#[tokio::test(start_paused = true)]
async fn un_bloqueo_para_post_y_put_pero_deja_cerrar_y_consultar() {
    let b = plaza();
    let v = json!({"indicators":{"BTCUSDT":[{"isLocked":true,"plannedRecoverTime":T}]}});
    responder(&b, ESTADO_API, Ok(v.to_string()));
    b.revisar_cupo(T + 10_000).await;
    let alta = primero(&mut motor());
    let (_, movimiento) = cambio_en_vuelo();
    for p in [&alta, &movimiento] {
        assert_eq!(b.orden(p).await.unwrap(), Respuesta::SinTurno);
    }
    let cierre = Pedido::cierre(S, 0.75, 8, Some(reglas_prueba())).unwrap();
    let cambia = Pedido::de_mesa(
        S,
        Mandato::Mover {
            moneda: 0,
            id: 7,
            lado: Lado::Venta,
            cantidad: 0.75,
            precio: 101.0,
            solo_reduce: true,
        },
        Some(reglas_prueba()),
    )
    .unwrap();
    for p in [
        cierre,
        cambia,
        Pedido::seguimiento(S, 7, false),
        Pedido::seguimiento(S, 7, true),
    ] {
        oido::abre(b.respuestas.as_ref().unwrap()).push_back((
            p.metodo,
            ORDEN,
            Err("salió".into()),
        ));
        assert_eq!(b.orden(&p).await, Err("salió".into()));
    }
}

#[test]
fn un_cambio_sin_turno_no_inicia_calma_y_un_put_confirmado_si() {
    let mut m = motor();
    let alta = primero(&mut m);
    m.respuesta(&alta, acuse(&alta, "NEW", 100.0, 0.75, 0.0), 10);
    let r = m.ronda.as_mut().unwrap();
    r.contratos = Some(20);
    r.mesa.habilitar_movimientos();
    assert!(cotiza(&mut m, 5249, 100.25).is_empty());
    for id in 20..20 + MAX_ENVIOS as u64 {
        m.seguimiento.insert(id, Seguimiento::nuevo(T, false, None));
    }
    assert!(cotiza(&mut m, 5250, 100.25).is_empty());
    m.seguimiento.remove(&20);
    let p = unico(cotiza(&mut m, 6250, 100.25), Metodo::Put);
    m.respuesta(&p, acuse(&p, "NEW", 100.25, 0.75, 0.0), 6260);
    m.ronda.as_mut().unwrap().mesa.quiero(0, 0.75);
    assert!(cotiza(&mut m, 11_499, 100.50).is_empty());
    unico(cotiza(&mut m, 11_500, 100.50), Metodo::Put);
}

#[tokio::test(start_paused = true)]
async fn intento_fallido_no_certifica_la_foto_anterior() {
    let b = plaza();
    b.origen_utc.store(T, std::sync::atomic::Ordering::Relaxed);
    responder(&b, CUENTA, red("0", "1000"));
    b.cuenta(false).await.unwrap();
    advance(Duration::from_millis(10)).await;
    responder(&b, CUENTA, Err("sin respuesta".into()));
    assert!(b.cuenta(true).await.is_err());
    b.actualizar(&json!({"T":T+5,"E":T+5,"a":{"B":[],"P":[
        {"s":S,"ps":"LONG","pa":"0.75","up":"0","ep":"100"}]}}))
        .unwrap();
    responder(&b, BREVE, red("0.75", "999"));
    assert_eq!(
        b.cuenta(false).await.unwrap().posiciones.get(S),
        Some(&0.75)
    );
}

#[tokio::test(start_paused = true)]
async fn un_saldo_posterior_no_cubre_un_llenado_atrasado() {
    let b = plaza();
    responder(&b, CUENTA, red("0", "1000"));
    b.cuenta(false).await.unwrap();
    b.actualizar(&json!({"T":T+2,"E":T+2,"a":{"B":[{"a":"USDT","wb":"999"}]}}))
        .unwrap();
    b.actualizar(&json!({"T":T+1,"E":T+1,"a":{"B":[],"P":[
        {"s":S,"ps":"LONG","pa":"0.75","up":"0","ep":"100"}]}}))
        .unwrap();
    responder(&b, BREVE, red("0.75", "999"));
    assert_eq!(
        b.cuenta(false).await.unwrap().posiciones.get(S),
        Some(&0.75)
    );
}

#[tokio::test(start_paused = true)]
async fn solo_cambian_las_filas_del_aviso_y_a_los_treinta_segundos_manda_la_red() {
    let mut b = plaza();
    b.origen_utc.store(T, std::sync::atomic::Ordering::Relaxed);
    responder(&b, CUENTA, red("0", "1000"));
    b.cuenta(false).await.unwrap();
    let mut v = json!({"e":"ACCOUNT_UPDATE","E":T+1,"T":T,"a":{"m":"ORDER",
        "B":[{"a":"USDT","wb":"998","cw":"998","bc":"0"}],
        "P":[{"s":S,"pa":"0.3","ep":"100","up":"1.5","mt":"cross","iw":"0","ps":"LONG"},
             {"s":"OTRAUSDT","pa":"1","ep":"22","up":"0","ps":"LONG"}]}});
    // Otro aviso, distinto y con la misma hora, no tapa al que viene detrás
    let mut antes = v.clone();
    antes["a"]["B"][0]["wb"] = "999".into();
    antes["a"]["P"][0]["pa"] = "0.1".into();
    b.actualizar(&antes).unwrap();
    b.actualizar(&v).unwrap();
    b.actualizar(&v).unwrap();
    v["T"] = (T - 1).into();
    v["E"] = T.into();
    v["a"]["P"][0]["pa"] = "0".into();
    b.actualizar(&v).unwrap();
    let c = b.cuenta(false).await.unwrap();
    assert_eq!(c.patrimonio, 999.5);
    assert_eq!(
        c.posiciones,
        Mapa::from([(S.into(), 0.3), ("FIJAUSDT".into(), -2.0)])
    );
    assert_eq!((c.mantenimiento, c.ajeno, c.techos[S]), (2.0, 13.0, 1200.0));
    b.actualizar(&json!({"e":"ACCOUNT_UPDATE","T":T+2,"E":T+3,
        "a":{"m":"FUNDING_FEE","B":[{"a":"USDT","wb":"997","bc":"-1"}]}}))
        .unwrap();
    for _ in 0..29 {
        advance(Duration::from_secs(1)).await;
        oido::abre(&b.canal().unwrap().privada).latido();
        assert_eq!(b.cuenta(false).await.unwrap().patrimonio, 998.5);
    }
    advance(Duration::from_secs(1)).await;
    responder(&b, BREVE, red("0.5", "990"));
    let nueva = b.cuenta(false).await.unwrap();
    assert_eq!((nueva.posiciones[S], nueva.patrimonio), (0.5, 990.0));
    let leida = b.cuenta(false).await.unwrap();
    assert_eq!((leida.posiciones[S], leida.patrimonio), (0.5, 990.0));
    // En un ensayo, lo que sobra no cuenta: ni por el canal ni preguntando
    b.sobra = 940.0;
    assert_eq!(b.cuenta(false).await.unwrap().patrimonio, 50.0);
    advance(Duration::from_secs(30)).await;
    responder(&b, BREVE, red("0.5", "985"));
    assert_eq!(b.cuenta(false).await.unwrap().patrimonio, 45.0);
}

#[tokio::test(start_paused = true)]
async fn el_saldo_es_absoluto_y_al_cerrar_se_descuenta_el_pnl_ya_contado() {
    let b = plaza_con_catalogo(json!({"symbols":[{"symbol":S},{"symbol":"FIJAUSDT"},
        {"symbol":"ETHUSDT"},{"symbol":"ETHUSDC"}]}));
    let mut foto: Value = serde_json::from_str(&red("0.3", "1000").unwrap()).unwrap();
    foto["assets"][0]["unrealizedProfit"] = "2".into();
    foto["positions"][0]["unrealizedProfit"] = "2".into();
    foto["assets"].as_array_mut().unwrap().push(json!({
        "asset":"USDC","walletBalance":"200","unrealizedProfit":"0"}));
    responder(&b, CUENTA, Ok(foto.to_string()));
    assert_eq!(b.cuenta(false).await.unwrap().patrimonio, 1202.0);
    let mut v = json!({"e":"ACCOUNT_UPDATE","E":T+1,"T":T,"a":{"m":"ORDER",
        "B":[{"a":"USDT","wb":"1001","bc":"0"},{"a":"USDC","wb":"199","bc":"0"}],
        "P":[{"s":S,"pa":"0","up":"0","ps":"LONG"},
            {"s":"ETHUSDC","pa":"0.5","up":"0.5","ps":"LONG"}]}});
    b.actualizar(&v).unwrap();
    v["T"] = (T + 2).into();
    v["E"] = (T + 3).into();
    b.actualizar(&v).unwrap();
    let c = b.cuenta(false).await.unwrap();
    assert_eq!(c.patrimonio, 1200.5);
    assert_eq!(c.posiciones, Mapa::from([("FIJAUSDT".into(), -2.0)]));
}

#[tokio::test(start_paused = true)]
async fn diez_segundos_muda_el_llenado_se_concilia_antes_de_decidir() {
    let b = plaza();
    let mut m = motor();
    let p = primero(&mut m);
    m.respuesta(
        &p,
        Ok(Respuesta::Parte {
            llenado: 0.0,
            sigue: true,
        }),
        0,
    );
    let quieta = |q, ruta| {
        let mut v: Value = serde_json::from_str(&red(q, "1000").unwrap()).unwrap();
        v["positions"].as_array_mut().unwrap().truncate(1);
        responder(&b, ruta, Ok(v.to_string()));
    };
    quieta("0", CUENTA);
    assert!(b.cuenta(false).await.unwrap().posiciones.is_empty());
    assert!(b.cuenta(false).await.unwrap().posiciones.is_empty());
    // Entra la compra, sin aviso ni desconexión. Aún faltan 20 s para el contraste periódico.
    advance(Duration::from_secs(10)).await;
    quieta("0.75", BREVE);
    responder(
        &b,
        ORDEN,
        Ok(
            r#"{"symbol":"BTCUSDT","clientOrderId":"bolsa-v1-7","orderId":8886774,
        "side":"BUY","origQty":"0.750","executedQty":"0.750","status":"FILLED"}"#
                .into(),
        ),
    );
    let al_dia = b.cuenta(false).await.unwrap();
    assert_eq!(
        al_dia.posiciones.get(S),
        Some(&0.75),
        "se creyó la cuenta muda"
    );
    let consulta = unico(m.por_conciliar(&al_dia), Metodo::Get);
    m.respuesta(&consulta, b.orden(&consulta).await, 10_000);
    assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.75);
    assert!(m.registro.pendientes.is_empty());
    assert!(paso(&mut m, T + 10_000, &al_dia, Some(&objetivo())).is_empty());
}

/// El canal deja de hablar sin cerrarse, la orden se llena y medio segundo después se decide con la cuenta de antes. El caso que
/// debe fallar: pedir otra vez lo que ya entró, o que al preguntar por la red no quede apuntado.
#[tokio::test(start_paused = true)]
async fn medio_segundo_de_silencio_no_compra_dos_veces() {
    let b = plaza();
    let mut m = motor();
    let p = primero(&mut m);
    let espera = Ok(Respuesta::Parte {
        llenado: 0.0,
        sigue: true,
    });
    m.respuesta(&p, espera, 0);
    let quieta = |q, ruta| {
        let mut v: Value = serde_json::from_str(&red(q, "1000").unwrap()).unwrap();
        v["positions"].as_array_mut().unwrap().truncate(1);
        responder(&b, ruta, Ok(v.to_string()));
    };
    quieta("0", CUENTA);
    assert!(b.cuenta(false).await.unwrap().posiciones.is_empty());
    advance(Duration::from_millis(500)).await;
    // Sin respuesta preparada: si preguntara, fallaría
    let de_antes = b.cuenta(false).await.unwrap();
    assert!(de_antes.posiciones.is_empty());
    let salen = paso(&mut m, T + 500, &de_antes, Some(&objetivo()));
    assert!(salen.iter().all(|p| p.metodo != Metodo::Post), "{salen:?}");
    advance(Duration::from_secs(3)).await;
    quieta("0.75", BREVE);
    responder(
        &b,
        ORDEN,
        Ok(
            r#"{"symbol":"BTCUSDT","clientOrderId":"bolsa-v1-7","orderId":8886774,
        "side":"BUY","origQty":"0.750","executedQty":"0.750","status":"FILLED"}"#
                .into(),
        ),
    );
    let al_dia = b.cuenta(false).await.unwrap();
    let consulta = unico(m.por_conciliar(&al_dia), Metodo::Get);
    m.respuesta(&consulta, b.orden(&consulta).await, 3_500);
    assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.75);
    assert!(m.registro.pendientes.is_empty());
    assert!(paso(&mut m, T + 3_500, &al_dia, Some(&objetivo())).is_empty());
}

#[tokio::test(start_paused = true)]
async fn sin_canal_se_consultan_ambas_cosas_en_cada_vuelta() {
    let mut b = plaza();
    b.canal = None;
    for (ruta, saldo) in [(CUENTA, "1000"), (BREVE, "999")] {
        responder(&b, ruta, red("0", saldo));
        responder(&b, LIBROS, Ok("[]".into()));
        assert_eq!(
            b.cuenta(false).await.unwrap().patrimonio,
            saldo.parse::<f64>().unwrap()
        );
        assert_eq!(b.datos(Dato::Libros).await.unwrap(), json!([]));
    }
    assert!(b.respuestas.unwrap().into_inner().unwrap().is_empty());
}

#[tokio::test(start_paused = true)]
async fn un_corte_o_un_contraste_obligatorio_no_admiten_cache() {
    let b = plaza();
    responder(&b, CUENTA, red("0", "1000"));
    b.cuenta(false).await.unwrap();
    responder(&b, CUENTA, Err("sin red".into()));
    assert!(b.cuenta(true).await.is_err());
    let privada = &b.canal().unwrap().privada;
    *oido::abre(privada) = Default::default();
    oido::abre(privada).latido();
    responder(&b, BREVE, red("0.75", "999"));
    let c = b.cuenta(false).await.unwrap();
    assert_eq!(c.posiciones[S], 0.75);
}

#[test]
fn la_sesion_solo_lleva_la_cabecera_sensible_a_la_bolsa_de_pruebas() {
    let b = plaza();
    for metodo in [Metodo::Post, Metodo::Put] {
        let p = Peticion::sesion(metodo);
        let r = b.preparar(&p).unwrap().build().unwrap();
        assert_eq!(r.url().as_str(), format!("{TESTNET}/fapi/v1/listenKey"));
        assert_eq!(r.method().as_str(), metodo.como_str());
        assert!(r.headers()["X-MBX-APIKEY"].is_sensitive());
        assert_eq!(p.coste.peso, 1);
    }
}

#[tokio::test]
async fn cancelar_la_lectura_no_deja_peso_eterno() {
    let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut b = plaza();
    b.local = Some(oyente.local_addr().unwrap());
    b.respuestas = None;
    {
        let envio = b.enviar(Peticion::publica(Dato::Indices));
        tokio::pin!(envio);
        tokio::select! {
            _ = oyente.accept() => {}
            _ = &mut envio => panic!("terminó sin respuesta"),
        }
    }
    let luego = b.transcurrido() + 120_000;
    assert_eq!(
        b.presupuesto(MERCADO).unwrap().puerta.uso_efectivo(luego)[0],
        0
    );
}

#[tokio::test(start_paused = true)]
async fn un_cambio_durante_la_lectura_impide_instalar_una_foto_anterior() {
    let b = plaza();
    responder(&b, CUENTA, red("0", "1000"));
    b.cuenta(false).await.unwrap();
    let privada = &b.canal().unwrap().privada;
    assert!(oido::abre(privada).cuenta(true, T).is_none());
    let cambio = json!({"e":"ACCOUNT_UPDATE","T":T+1,"E":T+2,
        "a":{"m":"ORDER","B":[],"P":[{"s":S,"ps":"LONG","pa":"0.75","up":"0"}]}});
    b.actualizar(&cambio).unwrap();
    let anterior = red("0", "1000").unwrap();
    let c = leer_cuenta(&anterior, &ReservaSeis::default(), false).unwrap();
    assert!(oido::abre(privada).comparar(&c, &anterior, true).is_err());
    responder(&b, BREVE, red("0.75", "999"));
    let c = b.cuenta(false).await.unwrap();
    assert_eq!((c.posiciones[S], c.patrimonio), (0.75, 999.0));
}

#[tokio::test(start_paused = true)]
async fn la_foto_que_vence_dentro_del_minuto_se_pide_antes_y_una_sola_vez() {
    let b = plaza();
    responder(&b, CUENTA, red("0", "1000"));
    b.cuenta(false).await.unwrap();
    let privada = &b.canal().unwrap().privada;
    for (pasan, pide) in [(27, false), (1, true)] {
        for _ in 0..pasan {
            tokio::time::advance(Duration::from_secs(1)).await;
            oido::abre(privada).latido();
        }
        let mut p = oido::abre(privada);
        p.preparar_minuto();
        assert_eq!(p.cuenta(false, T).is_none(), pide, "a los {pasan}");
        assert!(p.cuenta(false, T).is_some());
    }
}

#[tokio::test(start_paused = true)]
async fn no_se_pierde_un_lado_al_cerrar_el_otro_ni_se_inventa_cero() {
    let b = plaza();
    responder(&b, CUENTA, red("0.25", "1000"));
    b.cuenta(false).await.unwrap();
    let mut v = json!({"e":"ACCOUNT_UPDATE","T":T,"E":T+1,"a":{"m":"ORDER","B":[],
        "P":[{"s":S,"ps":"SHORT","pa":"0","up":"0"}]}});
    b.actualizar(&v).unwrap();
    assert_eq!(b.cuenta(false).await.unwrap().posiciones[S], 0.25);
    v["T"] = (T + 1).into();
    v["E"] = (T + 2).into();
    v["a"]["P"][0]["pa"] = "NaN".into();
    assert!(b.actualizar(&v).is_err());
    responder(&b, BREVE, Err("red caída".into()));
    assert!(b.cuenta(false).await.is_err());
}

#[test]
fn los_pendientes_del_turno_anterior_ocupan_su_sitio_hasta_que_acaben() {
    let mut m = motor();
    let c = cuenta(0.0, 50.0);
    let o = de_bolsa(
        (0..25)
            .map(|i| (format!("A{i:02}USDT"), (0.02, 100.0)))
            .collect(),
    );
    let reglas = o
        .pesos
        .keys()
        .map(|s| (s.clone(), reglas_prueba()))
        .collect();
    let mut r = Ronda::nueva(&o, &c, &reglas, 7, 14.0).unwrap();
    r.contratos = Some(cupo::contratos(1000));
    r.al_segundo = true;
    r.mueve(&o.pesos, 700.0, true);
    m.ronda = Some(r);
    let turno = |m: &mut Motor, t| {
        let libros = o.pesos.keys().map(|s| (s.clone(), libro(t)[S])).collect();
        let salen = m.gestionar(t, &libros, false, None).unwrap();
        for p in &salen {
            assert_eq!(p.metodo, Metodo::Post);
            m.respuesta(
                p,
                Ok(Respuesta::Parte {
                    llenado: 0.0,
                    sigue: true,
                }),
                t - T,
            );
        }
        salen
    };
    let primera = turno(&mut m, T);
    assert_eq!(primera.len(), 16);
    assert_eq!(turno(&mut m, T + 1000).len(), 4);
    assert!(turno(&mut m, T + 2000).is_empty());
    assert_eq!(m.registro.pendientes.len(), 20);
    m.respuesta(
        &primera[0],
        Ok(Respuesta::Parte {
            llenado: 0.0,
            sigue: false,
        }),
        2100,
    );
    assert_eq!(turno(&mut m, T + 3000).len(), 1);
    assert_eq!(m.registro.pendientes.len(), 20);
}

#[test]
fn las_dos_mesas_comparten_el_bloqueo_pero_no_los_avisos() {
    let (monedas, bolsa) = Testnet::nueva("simulada", "simulado")
        .unwrap()
        .en_dos()
        .unwrap();
    let mut v = orden(T, "FILLED", "0.75");
    let mut m = motor();
    primero(&mut m);
    assert!(m.aviso(monedas.prefijo(), &v).is_none());
    v["o"]["c"] = json!("seis-v1-7");
    assert!(m.aviso(bolsa.prefijo(), &v).is_none());
    assert!(m.aviso(monedas.prefijo(), &v).is_some());
    let bloqueo =
        json!({"indicators":{"ACCOUNT":[{"isLocked":true,"plannedRecoverTime":T + 1000}]}});
    oido::abre(&bolsa.estado_api).recibir(Ok(bloqueo.to_string()));
    assert!(oido::abre(&monedas.estado_api).bloqueada("ETHUSDC", T));
    assert!(!oido::abre(&monedas.estado_api).bloqueada(S, T + 1000));
}

#[tokio::test(start_paused = true)]
async fn en_las_monedas_se_aplica_el_contrato_de_cada_pata_al_aviso_de_cuenta() {
    let (mut b, _) = Testnet::nueva("simulada", "simulado")
        .unwrap()
        .en_dos()
        .unwrap();
    let info = json!({"symbols":[{"symbol":"BTCUSDT"},{"symbol":"BTCUSDC"}]});
    let nombres = contrato::EnUsdc::del_catalogo(&info, true).unwrap();
    assert_eq!(nombres.interno("BTCUSDC").as_deref(), Some("BTCUSDT"));
    assert_eq!(nombres.interno("BTCUSDT").as_deref(), Some("BTC~USDT"));
    assert!(b.en_usdc.set(nombres).is_ok());
    b.de_bolsa.set(BTreeSet::new()).unwrap();
    b.respuestas = Some(Mutex::default());
    b.canal = Some(oido::Canal::default());
    oido::abre(&b.canal().unwrap().privada).latido();
    let mut v: Value = serde_json::from_str(&red("0", "1000").unwrap()).unwrap();
    v["positions"].as_array_mut().unwrap().truncate(1);
    v["assets"]
        .as_array_mut()
        .unwrap()
        .push(json!({"asset":"USDC","walletBalance":"100","unrealizedProfit":"0"}));
    responder(&b, CUENTA, Ok(v.to_string()));
    b.cuenta(false).await.unwrap();
    b.actualizar(&json!({"e":"ACCOUNT_UPDATE","T":T,"E":T+1,"a":{"B":[],"P":[
        {"s":"BTCUSDC","ps":"LONG","pa":"0.25","up":"0"},
        {"s":"BTCUSDT","ps":"SHORT","pa":"-0.1","up":"0"}]}}))
        .unwrap();
    let c = b.cuenta(false).await.unwrap();
    assert_eq!(
        c.posiciones,
        Mapa::from([(S.into(), 0.25), ("BTC~USDT".into(), -0.1)])
    );
}

#[tokio::test(start_paused = true)]
async fn seis_sin_tope_mide_solo_su_contrato_en_las_dos_respuestas_rest() {
    let info = json!({"symbols":[{"symbol":"ETHUSDT"},{"symbol":"ETHUSDC"},{"symbol":S}]});
    let (b, _) = dos_plazas(info);
    let mut v = json!({
        "assets":[{"asset":"USDT","walletBalance":"290","unrealizedProfit":"0"},
                  {"asset":"USDC","walletBalance":"100","unrealizedProfit":"10"}],
        "positions":[
            {"symbol":"ETHUSDC","positionSide":"LONG","positionAmt":"2",
             "entryPrice":"95","unrealizedProfit":"10"},
            {"symbol":"ETHUSDT","positionSide":"LONG","positionAmt":"2",
             "entryPrice":"7","unrealizedProfit":"0"},
            {"symbol":S,"positionSide":"SHORT","positionAmt":"-3",
             "entryPrice":"20","unrealizedProfit":"0"}
        ]
    });
    responder(&b, CUENTA, Ok(v.to_string()));
    let c = b.cuenta(false).await.unwrap();
    assert_eq!(c.marcas, Mapa::from([("ETHUSDT".into(), 100.)]));
    assert_eq!(
        c.posiciones["ETHUSDT"].abs() * c.marcas["ETHUSDT"] / c.patrimonio,
        0.5
    );
    assert_eq!(c.riesgo_diario.len(), 3);
    assert!(oido::abre(&b.estado_api).marcas.is_empty());

    v["positions"][0] = json!({"symbol":"ETHUSDC","positionSide":"SHORT",
        "positionAmt":"-2","notional":"-204","unrealizedProfit":"-4"});
    v["assets"][1]["unrealizedProfit"] = json!("-4");
    responder(&b, BREVE, Ok(v.to_string()));
    let c = b.cuenta(false).await.unwrap();
    assert_eq!(c.marcas, Mapa::from([("ETHUSDT".into(), 102.)]));

    for n in [Value::Null, json!("NaN"), json!("0")] {
        v["positions"][0]["notional"] = n;
        responder(&b, BREVE, Ok(v.to_string()));
        let c = b.cuenta(false).await.unwrap();
        assert_eq!(c.posiciones["ETHUSDT"], -2.);
        assert!(c.marcas.is_empty());
    }
    assert!(oido::abre(b.respuestas.as_ref().unwrap()).is_empty());
}

#[tokio::test(start_paused = true)]
async fn seis_solo_no_presta_una_marca_a_otro_lado_o_a_otra_cantidad() {
    let (mut b, _) = dos_plazas(json!({"symbols":[{"symbol":S}]}));
    b.papel = Papel::Solo;
    let mut c = cuenta(2., 400.);
    let clave = (S.into(), "LONG".into());
    c.riesgo_diario.insert(clave, (2., 100.));
    assert_eq!(b.entregar_cuenta(c.clone()).marcas[S], 100.);
    c.marcas.insert(S.into(), 123.);
    for q in [-2., 1.] {
        c.posiciones.insert(S.into(), q);
        assert!(b.entregar_cuenta(c.clone()).marcas.is_empty());
    }
    c.posiciones.insert(S.into(), 2.);
    c.marcas.clear();
    oido::abre(&b.estado_api).tope = Some(2.);
    assert!(b.entregar_cuenta(c).marcas.is_empty());
}

// La misma cuenta para los dos. Lo de una moneda no entra en la de la bolsa aunque llegue por su canal, las monedas siguen
// preguntando en cada vuelta, y con el canal callado la bolsa pregunta también.
#[tokio::test(start_paused = true)]
async fn cada_minuto_la_bolsa_oye_su_cuenta_y_las_monedas_preguntan() {
    let info = json!({"symbols":[{"symbol":S},{"symbol":"FIJAUSDT"},{"symbol":"ETHUSDT"}]});
    let (monedas, bolsa) = dos_plazas(info);
    let foto = |de_bolsa: &str, de_moneda: &str, saldo: &str| {
        let mut v: Value = serde_json::from_str(&red(de_bolsa, saldo).unwrap()).unwrap();
        v["positions"]
            .as_array_mut()
            .unwrap()
            .push(json!({"symbol":"ETHUSDT",
            "positionSide":"LONG","positionAmt":de_moneda,"unrealizedProfit":"0",
            "initialMargin":"1","leverage":"5","notional":"100"}));
        Ok(v.to_string())
    };
    let quedan = |b: &Testnet| b.respuestas.as_ref().unwrap().lock().unwrap().len();
    let (la_bolsa, las_monedas) = (
        |q| Mapa::from([(S.to_owned(), q), ("FIJAUSDT".to_owned(), -2.0)]),
        |q| Mapa::from([("ETHUSDT".to_owned(), q)]),
    );
    for b in [&monedas, &bolsa] {
        responder(b, CUENTA, foto("0.1", "0.25", "1000"));
    }
    assert_eq!(bolsa.cuenta(false).await.unwrap().posiciones, la_bolsa(0.1));
    let c = monedas.cuenta(false).await.unwrap();
    assert_eq!(c.posiciones, las_monedas(0.25));

    let aviso = json!({"e":"ACCOUNT_UPDATE","E":T+1,"T":T,"a":{"m":"ORDER",
        "B":[{"a":"USDT","wb":"998","cw":"998","bc":"0"}],"P":[
        {"s":S,"pa":"0.75","ep":"100","up":"0","ps":"LONG"},
        {"s":"ETHUSDT","pa":"0.5","ep":"100","up":"0","ps":"LONG"}]}});
    bolsa.actualizar(&aviso).unwrap();
    let c = bolsa.cuenta(false).await.unwrap();
    assert_eq!((c.posiciones, c.patrimonio), (la_bolsa(0.75), 998.0));
    responder(&monedas, BREVE, foto("0.75", "0.5", "998"));
    let c = monedas.cuenta(false).await.unwrap();
    assert_eq!((c.posiciones, c.patrimonio), (las_monedas(0.5), 998.0));
    assert_eq!((quedan(&monedas), quedan(&bolsa)), (0, 0));

    advance(Duration::from_secs(4)).await;
    responder(&bolsa, BREVE, foto("0.9", "0.5", "997"));
    let c = bolsa.cuenta(false).await.unwrap();
    assert_eq!((c.posiciones, c.patrimonio), (la_bolsa(0.9), 997.0));
    assert_eq!(quedan(&bolsa), 0);
}

#[tokio::test(start_paused = true)]
async fn los_ritmos_anteriores_solo_escuchan_la_senal() {
    let mut b = plaza();
    b.canal.as_mut().unwrap().solo_senal = true;
    for (ruta, saldo) in [(CUENTA, "1000"), (BREVE, "990")] {
        responder(&b, ruta, red("0", saldo));
        assert_eq!(
            b.cuenta(false).await.unwrap().patrimonio,
            saldo.parse::<f64>().unwrap()
        );
    }
}

#[test]
fn peso_del_minuto_con_ambas_mesas_y_repasos() {
    let get = |ruta| {
        Peticion::privada(Metodo::Get, ruta, String::new())
            .unwrap()
            .coste
            .peso
    };
    let controles =
        Peticion::publica(Dato::Hora).coste.peso + Peticion::publica(Dato::Catalogo).coste.peso;
    let renovacion = Peticion::sesion(Metodo::Put).coste.peso;
    let ordenes = |metodo| {
        Peticion::privada(metodo, ORDEN, String::new())
            .unwrap()
            .coste
    };
    for metodo in [Metodo::Post, Metodo::Put] {
        assert_eq!((ordenes(metodo).peso, ordenes(metodo).ordenes), (0, 1));
    }
    let peso = 2 * (controles + renovacion + 2 * get(CUENTA))
        + get(ESTADO_API)
        + 2 * (25 + 80) * get(ORDEN);
    assert_eq!(peso, 246);
    assert!(peso + 25 * 10 * ordenes(Metodo::Delete).peso < 600);
}

// Al adoptar una orden de importe desconocido, la foto previa deja de servir en ese mismo instante.
#[test]
fn la_orden_heredada_inmoviliza_hasta_conciliar_y_releer() {
    let (mut a, mut b) = dos_motores(Some(1.0));
    let c = cuenta(0., 50.);
    let vivas = Abiertas::from([(7, S.into())]);
    a.confirmar(&vivas, T).unwrap();
    let pide = |b: &mut Motor, t| decidir_en(b, t, &c, &[("B", 0.5)]);
    assert!(pide(&mut b, T).is_empty());
    let bytes = serde_json::to_vec(&a.registro).unwrap();
    let mut nuevo = Motor::nuevo(serde_json::from_slice(&bytes).unwrap(), T + 1);
    nuevo.comun = a.comun.clone();
    nuevo.contrastar_cuenta = false;
    let lee = unico(nuevo.programar(T + 2, vec![], true), Metodo::Get);
    nuevo.respuesta(&lee, acuse(&lee, "PARTIALLY_FILLED", 100., 0.5, 0.15), 3);
    let cancelar = unico(nuevo.programar(T + 4, vec![], true), Metodo::Delete);
    nuevo.respuesta(&cancelar, acuse(&cancelar, "CANCELED", 100., 0.5, 0.15), 5);
    assert!(nuevo.contrastar_cuenta && pide(&mut b, T + 6).is_empty());
    nuevo.contrastar_cuenta = false;
    decidir_en(&mut nuevo, T + 7, &cuenta(0.15, 50.), &[(S, 0.15)]);
    assert_eq!(pide(&mut b, T + 8)[0].esperado, Some((Lado::Compra, 0.35)));
}

// Sin distinguir la adoptada, su cancelación libera la reserva de la primera en el mismo contrato.
#[test]
fn dos_ids_no_comparten_la_propiedad_de_una_reserva() {
    let (mut a, mut b) = dos_motores(Some(1.));
    let c = cuenta(0., 50.);
    let p = decidir_en(&mut a, T, &c, &[(S, 0.5)]).remove(0);
    a.respuesta(&p, acuse(&p, "NEW", 100., 0.5, 0.), 1);
    a.confirmar(&Abiertas::from([(7, S.into()), (8, S.into())]), T + 2)
        .unwrap();
    a.olvidar(8);
    assert_eq!(oido::abre(&a.comun).reservas[S], (0., 0.5));
    a.contrastar_cuenta = false;
    let cancelar = paso(&mut a, T + 3, &c, None);
    assert_eq!(cancelar.len(), 1);
    assert!(decidir_en(&mut b, T + 4, &c, &[("B", 0.5)]).is_empty());
    a.respuesta(
        &cancelar[0],
        acuse(&cancelar[0], "CANCELED", 100., 0.5, 0.),
        5,
    );
    assert!(oido::abre(&a.comun).reservas.is_empty());
}

// Si se resuelven dudas nacidas después de pedir openOrders, el 8 queda libre sin contrastarlo.
#[test]
fn la_lista_solo_resuelve_las_dudas_que_ya_existian() {
    let mut m = motor();
    m.confirmar(&Abiertas::from([(7, S.into()), (8, "B".into())]), T)
        .unwrap();
    m.seguimiento.get_mut(&7).unwrap().paso = Paso::Contrastar;
    let antes = m.por_contrastar();
    m.seguimiento.get_mut(&8).unwrap().paso = Paso::Contrastar;
    m.confirmar_lista(&Abiertas::new(), T + 1, &antes).unwrap();
    assert_eq!(m.registro.pendientes, Abiertas::from([(8, "B".into())]));
    assert!(m.revisar_abiertas());
}

// Sin dar por terminada la línea tras el doble contraste, la corrección de UTC deja una viva fantasma.
#[test]
fn perder_la_orden_y_corregir_el_reloj_no_inmoviliza_la_linea() {
    let (mut a, mut b) = dos_motores(Some(1.0));
    let c = cuenta(0., 50.);
    let p = decidir_en(&mut a, T, &c, &[(S, 0.5)]).remove(0);
    a.respuesta(&p, Err("perdida".into()), 10);
    let lee = unico(a.programar(T + 1, vec![], true), Metodo::Get);
    a.respuesta(&lee, Ok(Respuesta::Ausente), NO_LLEGA_MS + 10);
    a.confirmar(&Abiertas::new(), T - 1).unwrap();
    assert!(a.ronda.as_ref().unwrap().mesa.quieta());
    assert!(decidir_en(&mut b, T + 2, &c, &[("B", 0.5)]).is_empty());
    a.contrastar_cuenta = false;
    decidir_en(&mut a, T + 3, &c, &[(S, 0.)]);
    assert_eq!(decidir_en(&mut b, T + 4, &c, &[("B", 0.5)]).len(), 1);
}

// Un POST atrasado no contesta por el GET. El contraste privado sí lleva su número de envío.
#[test]
fn un_acuse_anterior_no_retira_el_cupo_del_envio_actual() {
    let mut m = motor();
    let p = primero(&mut m);
    m.preguntar_todo(10);
    let lee = unico(m.programar(T + 20, vec![], true), Metodo::Get);
    m.respuesta(&p, acuse(&p, "FILLED", 100., 0.75, 0.75), 30);
    assert!(m.seguimiento[&7].en_vuelo);
    m.respuesta(&lee, acuse(&lee, "NEW", 100., 0.75, 0.), 40);
    let otra = unico(m.por_conciliar(&cuenta(0.15, INICIO)), Metodo::Get);
    m.respuesta(
        &otra,
        acuse(&otra, "PARTIALLY_FILLED", 100., 0.75, 0.15),
        50,
    );
    assert_eq!(m.ronda.as_ref().unwrap().mesa.posicion(0), 0.15);
}

// Cada uno usa su propio diario. Los identificadores pueden coincidir.
#[test]
fn cien_repartidos_entre_motores_y_relectura() {
    let (mut a, mut b) = dos_motores(Some(14.));
    armar(&mut a, S);
    armar(&mut b, "X");
    oido::abre(&a.comun).oscuras = Some(2.);
    let c = cuenta(0., 50.);
    let primero = decidir_en(&mut a, T, &c, &[(S, 0.6)]).remove(0);
    let segundo = decidir_en(&mut b, T, &c, &[("X", 0.8)]).remove(0);
    assert_eq!(primero.esperado, Some((Lado::Compra, 0.6)));
    assert_eq!(segundo.esperado, Some((Lado::Compra, 0.4)));
    assert!(segundo.consulta.contains("quantity=0.400&"));
    let mut comun = oido::abre(&a.comun);
    assert!(comun.respalda(&segundo, T));
    comun.fotos[0].patrimonio = 49.;
    assert!(!comun.respalda(&segundo, T));
    let cierre = Pedido::cierre(S, 1., 99, Some(reglas_prueba())).unwrap();
    assert!(comun.respalda(&cierre, T));
}

fn dos_motores(tope: Option<f64>) -> (Motor, Motor) {
    let (mut a, mut b) = (motor(), motor());
    b.indice = 1;
    let (uno, dos) = Testnet::nueva("simulada", "simulado")
        .unwrap()
        .en_dos()
        .unwrap();
    a.comun = uno.comun();
    b.comun = dos.comun();
    let mut comun = oido::abre(&a.comun);
    comun.tope = tope;
    comun.fotos = vec![cuenta(0.0, 50.0); 2];
    drop(comun);
    (a, b)
}

/// El suelo es de la cuenta: lo ve el motor de las monedas y cierra también el de la bolsa, aunque éste lea ya más dinero.
#[test]
fn el_suelo_que_ve_un_motor_cierra_los_dos() {
    let (mut a, mut b) = dos_motores(Some(14.));
    for m in [&mut a, &mut b] {
        m.suelo = Some(48.);
        m.contrastar_cuenta = false;
    }
    let mercado = |p: &[Pedido]| p.iter().any(|p| p.consulta.contains("type=MARKET"));
    for t in [T, T + 1000] {
        paso(&mut a, t, &cuenta(0., 47.99), None);
        a.contrastar_cuenta = false;
    }
    assert!(a.registro.diario.agotada && !b.registro.diario.agotada);
    let p = paso(&mut b, T + 2000, &cuenta(0.02, 49.), None);
    assert!(b.registro.diario.agotada && mercado(&p));
}

#[test]
fn la_mejor_meta_gana_aunque_llegue_segunda() {
    let (mut a, _) = dos_motores(Some(14.));
    armar(&mut a, "A");
    armar(&mut a, "Z");
    oido::abre(&a.comun).oscuras = Some(2.);
    let pedidos = decidir_con_pesos(&mut a, T, &cuenta(0., 50.), &[("A", 1.), ("Z", 1.)], |s| {
        if s == "Z" {
            0.8
        } else {
            0.1
        }
    });
    assert_eq!(pedidos.len(), 1);
    assert_eq!(pedidos[0].simbolo, "Z");
}

pub(super) fn decidir_en(m: &mut Motor, t: u64, c: &Cuenta, metas: &[(&str, f64)]) -> Vec<Pedido> {
    decidir_con_pesos(m, t, c, metas, |_| 0.1)
}

fn decidir_con_pesos(
    m: &mut Motor,
    t: u64,
    c: &Cuenta,
    metas: &[(&str, f64)],
    peso: impl Fn(&str) -> f64,
) -> Vec<Pedido> {
    let nombres = || metas.iter().map(|&(s, _)| s.to_owned());
    let reglas = nombres().map(|s| (s, reglas_prueba())).collect();
    let libros = nombres().map(|s| (s, libro(t)[S])).collect();
    let mut o = objetivo();
    o.bolsa = m.indice == 1;
    o.ultima = corte_cada(periodo(o.bolsa), t);
    o.pesos = nombres().map(|s| (s.clone(), (peso(&s), 100.0))).collect();
    {
        let mut comun = oido::abre(&m.comun);
        comun.marcas.extend(nombres().map(|s| (s, (t, 100.0))));
    }
    if m.ronda.is_none() {
        m.ronda = Some(Ronda::nueva(&o, c, &reglas, m.registro.siguiente, 1.0).unwrap());
    }
    let r = m.ronda.as_mut().unwrap();
    for &(s, q) in metas {
        let i = r.nombres.iter().position(|n| n == s).unwrap();
        r.mesa.quiero(i, q);
    }
    m.decidir(Foto {
        ahora: t,
        cuenta: Some(c),
        objetivo: Some(&o),
        reglas: &reglas,
        libros: &libros,
        confiable: true,
        referencia: Some((dia_utc(t), c.patrimonio)),
    })
    .unwrap()
}

#[test]
fn solo_empresas_no_presta_un_turno_a_monedas_ni_a_otro_subyacente() {
    let (mut seis, mut bolsa) = dos_motores(Some(14.0));
    let c = cuenta(0.0, 50.0);
    let info = cerrada::pruebas::info();
    {
        let mut comun = oido::abre(&bolsa.comun);
        comun.empresas = Some(
            lista("C00USDT,C07USDT,C08USDT,AUSDT")
                .unwrap()
                .into_iter()
                .map(|s| (s, false))
                .collect(),
        );
        comun.revision.calendario =
            Some(json!({"C00USDT":{"unidad":unidad_empresa(&info["symbols"][0])}}));
        comun.confirmar_empresas(&info).unwrap();
        // Ya se sabe cuáles valen. Los festivos de cada plaza se miran en otra prueba
        comun.revision.calendario = None;
        assert!(!comun.permitida("AUSDT"));
    }
    let metas = [
        ("C00USDT", 0.1),
        ("C01USDT", 0.1),
        ("C07USDT", 0.1),
        ("C08USDT", 0.1),
    ];
    assert!(decidir_en(&mut seis, T, &c, &[(S, 0.1)]).is_empty());
    let p = decidir_en(&mut bolsa, T, &c, &metas);
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].simbolo, "C00USDT");
    let mut comun = oido::abre(&bolsa.comun);
    assert!(comun.respalda(&p[0], T));
    comun.confirmar_empresas(&json!({"symbols":[]})).unwrap();
    assert!(!comun.respalda(&p[0], T));
    let mut cierre = Pedido::cierre(S, 0.1, 17, None).unwrap();
    assert!(comun.admite(&mut cierre, T, None, 0, 0.).is_some());
    assert!(comun.respalda(&cierre, T));
}

#[test]
fn una_posicion_ajena_se_detecta_antes_de_separar_los_motores() {
    for (valor, abre) in [("0", true), ("0.01", false), ("ilegible", false)] {
        let b = plaza();
        oido::abre(&b.estado_api).empresas = Some(Mapa::from([(S.into(), true)]));
        let foto = json!({"positions":[{"symbol":"OTRAUSDC","positionAmt":valor}]});
        let suya = b.separa(CUENTA, &foto.to_string()).unwrap();
        assert_eq!(suya["positions"], json!([]));
        assert_eq!(oido::abre(&b.estado_api).permitida(S), abre);
    }
}

#[test]
fn una_posicion_manual_corta_las_altas_del_otro_motor_y_no_el_cierre() {
    for q in [0., 0.01, -0.01] {
        let (mut seis, mut bolsa) = dos_motores(Some(14.));
        let nombre = "C00USDT";
        oido::abre(&seis.comun).empresas = Some(Mapa::from([(nombre.into(), true)]));
        let alta = decidir_en(&mut bolsa, T, &cuenta(0., 50.), &[(nombre, 0.1)]).remove(0);
        decidir_en(&mut seis, T, &cuenta(q, 50.), &[(S, q)]);
        let c = oido::abre(&bolsa.comun);
        assert_eq!(c.respalda(&alta, T), q == 0.);
        assert!(c.respalda(&Pedido::cierre(S, 0.01, 92, None).unwrap(), T));
    }
}

#[test]
fn distingue_el_parcial_de_un_aumento_manual_en_el_mismo_contrato() {
    for (q, propio) in [(0.1, true), (0.3, false), (-0.1, false)] {
        let (_, mut m) = dos_motores(Some(14.));
        oido::abre(&m.comun).empresas = Some(Mapa::from([(S.into(), true)]));
        let p = decidir_en(&mut m, T, &cuenta(0., 50.), &[(S, 0.2)]).remove(0);
        m.respuesta(
            &p,
            Ok(Respuesta::Parte {
                llenado: 0.1,
                sigue: true,
            }),
            1,
        );
        decidir_en(&mut m, T + 1, &cuenta(q, 50.), &[(S, 0.2)]);
        assert_eq!(oido::abre(&m.comun).permitida(S), propio);
    }
}

/// La cuenta puede llegar de antes del último llenado. Rojo quitando `confirma` de `reconocer`.
#[test]
fn una_foto_atrasada_no_hace_ajeno_lo_recien_llenado() {
    let (_, mut m) = dos_motores(Some(14.));
    oido::abre(&m.comun).empresas = Some(Mapa::from([(S.into(), true)]));
    let p = decidir_en(&mut m, T, &cuenta(0., 50.), &[(S, 0.2)]).remove(0);
    m.respuesta(&p, acuse(&p, "FILLED", 100., 0.2, 0.2), 1);
    m.resueltas.clear();
    // Primero la de antes, luego la buena, y al final otra vez la buena con algo comprado a mano.
    for (t, q, propia) in [
        (1, 0., true),
        (2, 0.2, true),
        (3, 0.2, true),
        (4, 0.21, false),
    ] {
        decidir_en(&mut m, T + t, &cuenta(q, 50.), &[(S, 0.2)]);
        assert_eq!(oido::abre(&m.comun).permitida(S), propia, "foto {t}");
    }
}

/// Lo cerrado sin una foto que lo diga (con el proceso caído, o al cambiar de ronda) no deja permiso para que lo de otro
/// parezca nuestro. Rojo guardando el tope del que ya no está en la ronda.
#[test]
fn lo_que_ya_no_esta_en_la_ronda_no_deja_permiso() {
    for con_ronda in [true, false] {
        let (_, mut m) = dos_motores(Some(14.));
        oido::abre(&m.comun).empresas = Some(Mapa::from([(S.into(), true), ("X".into(), true)]));
        if con_ronda {
            decidir_en(&mut m, T, &cuenta(0., 50.), &[(S, 0.2)]);
        }
        let d = &mut m.registro.diario;
        d.autorizadas = Mapa::from([("X".into(), 0.2)]);
        let mut c = cuenta(0., 50.);
        for (q, propia) in [(0., true), (0.2, false)] {
            c.posiciones.insert("X".into(), q);
            c.posiciones.retain(|_, q| *q != 0.);
            let mut comun = oido::abre(&m.comun);
            m.registro.reconocer(&c, &mut comun, m.ronda.as_ref());
            assert_eq!(
                comun.permitida("X"),
                propia,
                "con ronda {con_ronda}, lleva {q}"
            );
        }
    }
}

// Quitar la inserción en reservas deja gastar los últimos 40 dos veces.
#[test]
fn los_ultimos_cuarenta_se_reservan_hasta_la_cancelacion() {
    for (tope, vale) in [
        (0.99, false),
        (1.0, true),
        (20.0, true),
        (20.1, false),
        (f64::NAN, false),
    ] {
        assert_eq!(
            Configuracion {
                tope: Some(tope),
                ..Default::default()
            }
            .comprobar()
            .is_ok(),
            vale
        );
    }
    for (primero_seis, pedido) in [(true, 0.6), (true, 0.4), (false, 0.4)] {
        let (mut seis, mut bolsa) = dos_motores(Some(14.0));
        let mut b = cuenta(0.0, 50.0);
        b.posiciones.insert("B".into(), -5.6);
        let c = cuenta(0.0, 50.0);
        let bolsa_pide =
            |m: &mut Motor, t, q| decidir_en(m, t, &b, &[("B", -5.6), ("X", 1.0), ("Y", q)]);
        let seis_pide = |m: &mut Motor, t| decidir_en(m, t, &c, &[(S, pedido)]);
        let antes = bolsa_pide(&mut bolsa, T, 0.0);
        assert_eq!(antes.len(), 1);
        assert_eq!(antes[0].esperado, Some((Lado::Compra, 1.0)));
        let t = T + 1000;
        let (a, b) = if primero_seis {
            (seis_pide(&mut seis, t), bolsa_pide(&mut bolsa, t, pedido))
        } else {
            (bolsa_pide(&mut bolsa, t, pedido), seis_pide(&mut seis, t))
        };
        assert_eq!((a.len(), b.len()), (1, 0));
        let p = &a[0];
        assert_eq!(p.esperado, Some((Lado::Compra, 0.4)));
        assert!(p.consulta.contains("quantity=0.400&"));
        let ganador = if primero_seis { &mut seis } else { &mut bolsa };
        ganador.respuesta(
            p,
            Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: true,
            }),
            1,
        );
        let baja = Pedido::seguimiento(&p.simbolo, p.id, true);
        ganador.respuesta(
            &baja,
            Ok(Respuesta::Parte {
                llenado: 0.0,
                sigue: false,
            }),
            2,
        );
        let siguiente = if primero_seis {
            bolsa_pide(&mut bolsa, t + 1, pedido)
        } else {
            seis_pide(&mut seis, t + 1)
        };
        assert_eq!(siguiente.len(), 1);
        assert_eq!(siguiente[0].esperado, Some((Lado::Compra, 0.4)));
    }
    // Al límite, un cierre nunca necesita espacio de apertura.
    let (mut seis, _) = dos_motores(Some(1.0));
    let salida = decidir_en(&mut seis, T, &cuenta(0.5, 50.0), &[(S, 0.0)]);
    assert_eq!(salida.len(), 1);
    assert!(salida[0].no_abre());
    // Un final con llenado exige volver a leer la posición antes de prestar el saldo.
    let (mut seis, mut bolsa) = dos_motores(Some(1.0));
    let vacia = cuenta(0.0, 50.0);
    let p = decidir_en(&mut seis, T, &vacia, &[(S, 0.5)]).remove(0);
    seis.respuesta(
        &p,
        Ok(Respuesta::Parte {
            llenado: 0.3,
            sigue: false,
        }),
        1,
    );
    assert!(decidir_en(&mut bolsa, T + 1, &vacia, &[("B", 0.5)]).is_empty());
    seis.contrastar_cuenta = false;
    assert!(decidir_en(&mut seis, T + 2, &cuenta(0.3, 50.0), &[(S, 0.3)]).is_empty());
    let v = decidir_en(&mut bolsa, T + 3, &vacia, &[("B", 0.5)]);
    assert_eq!(v[0].esperado, Some((Lado::Compra, 0.2)));
    let (mut seis, _) = dos_motores(None);
    assert_eq!(
        decidir_en(&mut seis, T, &cuenta(0.0, 50.0), &[(S, 0.6)])[0].esperado,
        Some((Lado::Compra, 0.6))
    );
}

// Sin restituir el total confirmado, el intento de pasar de 20 a 50 inmoviliza 30 del otro motor.
#[test]
fn el_put_que_no_entro_devuelve_solo_el_aumento() {
    for respuesta in [
        Ok(Respuesta::Corregida),
        Ok(Respuesta::SinTurno),
        Err("sin acuse".into()),
    ] {
        let (mut a, mut b) = dos_motores(Some(1.0));
        let c = cuenta(0.0, 50.0);
        let alta = decidir_en(&mut a, T, &c, &[(S, 0.2)]).remove(0);
        a.respuesta(&alta, acuse(&alta, "PARTIALLY_FILLED", 100., 0.2, 0.1), 1);
        a.ronda.as_mut().unwrap().mesa.habilitar_movimientos();
        let parcial = cuenta(0.1, 50.);
        let cambio = unico(
            decidir_en(&mut a, T + 6000, &parcial, &[(S, 0.5)]),
            Metodo::Put,
        );
        assert_eq!(cambio.esperado, Some((Lado::Compra, 0.5)));
        let duda = respuesta.is_err();
        a.respuesta(&cambio, respuesta, 6100);
        let pide = |b: &mut Motor, t| decidir_en(b, t, &c, &[("B", 0.5)]);
        if duda {
            assert!(pide(&mut b, T + 6200).is_empty());
            let consulta = unico(a.programar(T + 17_000, vec![], true), Metodo::Get);
            a.respuesta(
                &consulta,
                acuse(&consulta, "PARTIALLY_FILLED", 100., 0.2, 0.1),
                17_100,
            );
        }
        let lote = pide(&mut b, T + 18_000);
        assert_eq!(lote.len(), 1);
        assert_eq!(lote[0].esperado, Some((Lado::Compra, 0.3)));
    }
}

// Sin la comprobación final del 2 %, el recorte convierte ocho dólares en cinco justos.
#[test]
fn el_minimo_a_mercado_se_mide_despues_del_tope() {
    let (mut a, _) = dos_motores(Some(1.0));
    let c = cuenta(0., 5.);
    let mut r = Ronda::nueva(&objetivo(), &c, &contratos(), 7, 1.).unwrap();
    r.mesa = r.mesa.con_calma(0, 0);
    a.ronda = Some(r);
    assert!(decidir_en(&mut a, T, &c, &[(S, 0.08)]).is_empty());
    assert!(a.registro.pendientes.is_empty());
    assert!(oido::abre(&a.comun).reservas.is_empty());
}

// Rojo quitando «q.cerrar > 1» de Cupo::reservar: entra el 48 y ninguno guarda sitio para salir.
#[test]
fn treinta_y_tres_sin_esperar_el_primer_acuse() {
    let (_, mut bolsa) = dos_motores(None);
    let nombres: Vec<_> = (0..33).map(|i| format!("C{i:02}")).collect();
    let metas: Vec<_> = nombres.iter().map(|s| (s.as_str(), 0.1)).collect();
    let c = cuenta(0., 50.);
    let primera = decidir_en(&mut bolsa, T, &c, &metas);
    assert_eq!(primera.len(), 33);
    assert_eq!(
        primera
            .iter()
            .map(|p| &p.simbolo)
            .collect::<BTreeSet<_>>()
            .len(),
        33
    );
    assert!(decidir_en(&mut bolsa, T + 100, &c, &metas).is_empty());
}

#[test]
fn con_veintiocho_de_bolsa_seis_tiene_diecinueve_a_la_vez() {
    let (mut a, mut b) = dos_motores(None);
    let c = cuenta(0.0, 50.0);
    let nombres: Vec<_> = (0..48).map(|i| format!("C{i:02}")).collect();
    let metas: Vec<_> = nombres.iter().map(|s| (s.as_str(), 0.1)).collect();
    let sigue = |llenado, sigue| Ok(Respuesta::Parte { llenado, sigue });
    let turno = |m: &mut Motor, ms, grupo: &[(&str, f64)]| {
        let mut pedidos = decidir_en(m, T + ms, &c, grupo);
        pedidos.retain(|p| p.metodo == Metodo::Post);
        for p in &pedidos {
            m.respuesta(p, sigue(0.0, true), ms);
        }
        pedidos
    };
    let (bolsa, seis) = metas.split_at(28);
    let primeras = turno(&mut b, 0, bolsa);
    assert_eq!(primeras.len(), 28);
    assert!(turno(&mut b, 1_000, bolsa).is_empty());
    for (ms, salen) in [(2_000, 16), (3_000, 3), (4_000, 0)] {
        assert_eq!(turno(&mut a, ms, seis).len(), salen);
    }
    // La que se quita deja de contar, y entra el que faltaba
    let p = &primeras[0];
    let baja = Pedido::seguimiento(&p.simbolo, p.id, true);
    b.respuesta(&baja, sigue(0.0, false), 4_500);
    assert_eq!(turno(&mut a, 5_000, seis).len(), 1);

    let mut cupo = cupo::Cupo::default();
    cupo.mira(T, 0, nombres[..47].iter());
    cupo.reservar("C46", false).unwrap();
    assert!(cupo.reservar("C46", false).is_none());
    // Cerrar se puede siempre: Binance también lo deja
    for _ in 0..9 {
        cupo.reservar("C46", true).unwrap();
    }
    assert_eq!(cupo.quedan("C46", 1).cerrar, 0);
    let mut cupo = cupo::Cupo::default();
    cupo.mira(T, 0, nombres[..40].iter());
    for _ in 0..5 {
        cupo.reservar("C00", false).unwrap();
    }
    let otro = cupo.quedan("otro", 1).abrir;
    assert_eq!(otro, 0, "el 41 rebajaría a cuatro las cinco del primero");

    let fin = T + cupo::CICLO_MS;
    // En el primer pulso de Seis siguen contando las vivas de Bolsa del ciclo anterior.
    let (mut a, mut b) = dos_motores(None);
    let vivos = decidir_en(&mut b, fin - 1, &c, &bolsa[..16]);
    assert_eq!(vivos.len(), 16);
    assert_eq!(decidir_en(&mut a, fin, &c, &seis[..16]).len(), 16);
    let compartido = oido::abre(&a.comun);
    assert_eq!(compartido.cupo.quedan("C28", 1).abrir, 23);
}

// El GET ve 10 mientras el PUT de 40 aún puede entrar. Prestar esos 30 permite seis PUT de 15.
#[test]
fn seis_cambios_de_precio_no_gastan_el_aumento_en_viaje() {
    let (mut a, mut b) = dos_motores(Some(2.));
    let c = cuenta(0., 50.);
    let p = unico(decidir_en(&mut a, T, &c, &[(S, 0.1)]), Metodo::Post);
    a.respuesta(&p, acuse(&p, "NEW", 100., 0.1, 0.), 1);
    let seis = ["A", "B", "C", "D", "E", "F"];
    let altas = decidir_en(&mut b, T, &c, &seis.map(|s| (s, 0.1)));
    assert_eq!(altas.len(), 6);
    for p in altas {
        b.respuesta(
            &p,
            Ok(Respuesta::Parte {
                llenado: 0.,
                sigue: true,
            }),
            1,
        );
    }
    a.ronda.as_mut().unwrap().mesa.habilitar_movimientos();
    let cambio = unico(decidir_en(&mut a, T + 6000, &c, &[(S, 0.4)]), Metodo::Put);
    assert_eq!(cambio.esperado, Some((Lado::Compra, 0.4)));
    a.respuesta(&cambio, Err("sin acuse".into()), 6100);
    let lee = unico(a.programar(T + 6200, vec![], true), Metodo::Get);
    a.respuesta(&lee, acuse(&lee, "NEW", 100., 0.1, 0.), 6300);

    let mesa = &mut b.ronda.as_mut().unwrap().mesa;
    mesa.habilitar_movimientos();
    for i in 0..6 {
        mesa.quiero(i, 0.15);
    }
    let t = T + 6400;
    let mut libro = libro(t)[S];
    libro.compra = 100.25;
    let libros = seis.map(|s| (s.to_owned(), libro)).into();
    let lote = b.gestionar(t, &libros, false, None).unwrap();
    assert_eq!(lote.len(), 6);
    assert!(lote
        .iter()
        .all(|p| p.metodo == Metodo::Put && p.precio == Some(100.25)));
    let bruto = lote
        .iter()
        .map(|p| p.esperado.unwrap().1 * 100.)
        .sum::<f64>();
    assert_eq!(40. + bruto, 100.);
    assert_eq!(oido::abre(&b.comun).reservas[S].1, 0.4);
}

#[test]
fn al_agotarse_el_calendario_solo_pasa_la_salida() {
    let (_, mut bolsa) = dos_motores(Some(14.));
    let s = "C19USDT";
    let p = decidir_en(&mut bolsa, T, &cuenta(0., 50.), &[(s, 0.1)]).remove(0);
    let mut comun = oido::abre(&bolsa.comun);
    assert!(comun.respalda(&p, T + 1));
    let abre = T + 1 - 15 * MINUTO_MS;
    let datos = json!({"C19USDT":{"propio":0.2,"antes":35,
        "sesiones":[[abre-18*HORA_MS,abre]]}});
    comun.aperturas = Some(Arc::new(
        Aperturas::lee(datos.to_string().as_bytes()).unwrap(),
    ));
    assert!(comun.respalda(&p, T));
    assert!(!comun.respalda(&p, T + 1));
    let vencida = comun.aperturas.clone();
    drop(comun);
    let mut actuales = ajustes(&Configuracion::default()).unwrap();
    actuales.aperturas = vencida;
    let mut siguientes = actuales.clone();
    let datos = json!({"C19USDT":{"propio":0.2,"antes":35,
        "sesiones":[[T-18*HORA_MS,T]]}});
    siguientes.aperturas = Some(Arc::new(
        Aperturas::lee(datos.to_string().as_bytes()).unwrap(),
    ));
    let originales = actuales.clone();
    bolsa.cambiar_ajustes(&mut actuales, &siguientes);
    assert!(oido::abre(&bolsa.comun).respalda(&p, T + 1));
    bolsa.cambiar_ajustes(&mut actuales, &originales);
    let mut comun = oido::abre(&bolsa.comun);
    assert!(!comun.respalda(&p, T + 1));
    let cierre = Pedido::cierre(s, 0.1, 17, Some(reglas_prueba())).unwrap();
    assert!(comun.respalda(&cierre, T + 1));
    // El otro motor vio el suelo: lo que ya iba a salir no sale, y cerrar se puede
    comun.aperturas = None;
    assert!(comun.respalda(&p, T));
    comun.agotada = true;
    assert!(!comun.respalda(&p, T) && comun.respalda(&cierre, T));
}

// Sin revisar el saldo al salir, el otro motor ya pudo invalidar su foto mientras se guardaba.
#[test]
fn la_reserva_necesita_respaldo_hasta_salir() {
    let (mut a, _) = dos_motores(Some(1.0));
    let p = decidir_en(&mut a, T, &cuenta(0., 50.), &[(S, 0.5)]).remove(0);
    let mut comun = oido::abre(&a.comun);
    assert!(comun.respalda(&p, T));
    comun.fotos[1].patrimonio = 49.;
    assert!(!comun.respalda(&p, T));
    comun.fotos[1].patrimonio = 50.;
    comun.marcas.insert(S.into(), (T + 1, 100.));
    assert!(!comun.respalda(&p, T + 1));
}

#[test]
fn con_empresas_la_reserva_incluye_el_libro_y_la_palanca_de_cada_uno() {
    let (_, mut bolsa) = dos_motores(Some(14.));
    let mut c = cuenta(0., 50.);
    c.ajeno = 35.;
    c.palancas.insert(S.into(), 10);
    c.tramos = Arc::new(tramos_simulados([S.to_owned()], 20, 1000.).unwrap());
    oido::abre(&bolsa.comun).empresas = Some(Mapa::from([(S.into(), true)]));
    let p = decidir_en(&mut bolsa, T, &c, &[(S, 0.5)]).remove(0);
    let mut comun = oido::abre(&bolsa.comun);
    comun.fotos[1].posiciones.insert(S.into(), 0.25);
    comun.fotos[1].iniciales.insert(S.into(), 5.);
    assert!(comun.respalda(&p, T)); // 35 + máximo(5, 50/10)
    comun.fotos[1].ajeno = 35.01;
    assert!(!comun.respalda(&p, T));
    comun.fotos[1].ajeno = 35.;
    comun.fotos[1].palancas.insert(S.into(), 5);
    assert!(!comun.respalda(&p, T));
    assert!(comun.respalda(&Pedido::cierre(S, 0.25, 98, None).unwrap(), T));
}

// Sin esperar al PUT dudoso, el GET que se le adelanta presta 30 antes de tiempo.
#[test]
fn un_get_temprano_no_desarma_una_ampliacion_en_viaje() {
    let (mut a, mut b) = dos_motores(Some(1.0));
    let c = cuenta(0., 50.);
    let alta = decidir_en(&mut a, T, &c, &[(S, 0.2)]).remove(0);
    a.respuesta(&alta, acuse(&alta, "NEW", 100., 0.2, 0.), 1);
    a.ronda.as_mut().unwrap().mesa.habilitar_movimientos();
    let cambio = unico(decidir_en(&mut a, T + 6000, &c, &[(S, 0.5)]), Metodo::Put);
    a.respuesta(&cambio, Err("sin acuse".into()), 6100);
    let lee = unico(a.programar(T + 6200, vec![], true), Metodo::Get);
    a.respuesta(&lee, acuse(&lee, "NEW", 100., 0.2, 0.), 6300);
    assert!(decidir_en(&mut b, T + 6400, &c, &[("B", 0.5)]).is_empty());
    let otra = unico(a.programar(T + 17_000, vec![], true), Metodo::Get);
    a.respuesta(&otra, acuse(&otra, "NEW", 100., 0.5, 0.), 17_100);
    assert!(decidir_en(&mut b, T + 18_000, &c, &[("B", 0.5)]).is_empty());
}

// Sin reservar sólo para una apertura, el cambio de salida queda esperando un GET innecesario.
// La retirada puede llegar antes o después de que el GET confirme que queda una orden viva.
#[test]
fn el_get_temprano_deja_quitar_sin_prestar_el_aumento() {
    for (cierre, antes) in [(false, true), (false, false), (true, false)] {
        let (mut a, _) = dos_motores(Some(1.));
        let (posicion, meta, siguiente) = if cierre {
            (-0.5, -0.3, 0.)
        } else {
            (0., 0.2, 0.5)
        };
        let c = cuenta(posicion, 50.);
        let alta = decidir_en(&mut a, T, &c, &[(S, meta)]).remove(0);
        a.respuesta(
            &alta,
            Ok(Respuesta::Parte {
                llenado: 0.,
                sigue: true,
            }),
            1,
        );
        a.ronda.as_mut().unwrap().mesa.habilitar_movimientos();
        let cambio = unico(
            decidir_en(&mut a, T + 6000, &c, &[(S, siguiente)]),
            Metodo::Put,
        );
        assert_eq!(cambio.no_abre(), cierre);
        a.respuesta(&cambio, Err("sin acuse".into()), 6100);
        if antes {
            a.retirar();
        }
        let lee = unico(a.programar(T + 6200, vec![], true), Metodo::Get);
        a.respuesta(&lee, Ok(Respuesta::EnLibro(0.1, (100., 0.2))), 6300);
        assert_eq!(a.seguimiento[&7].llenado, 0.1);
        if cierre {
            assert!(a.seguimiento[&7].cambio.is_none());
            assert!(a.programar(T + 6400, vec![], true).is_empty());
        } else {
            if !antes {
                a.retirar();
            }
            let baja = unico(a.programar(T + 6400, vec![], true), Metodo::Delete);
            assert_eq!(oido::abre(&a.comun).reservas[S], (0., 0.5));
            a.respuesta(
                &baja,
                Ok(Respuesta::Parte {
                    llenado: 0.1,
                    sigue: false,
                }),
                6500,
            );
            assert!(a.contrastar_cuenta && oido::abre(&a.comun).reservas.is_empty());
        }
    }
}

#[tokio::test(start_paused = true)]
async fn la_empresa_necesita_tarifa_y_pago_vigentes_y_sitio_para_ambos() {
    for (q, espera, tasa, vence, vale) in [
        (0.49, "0", "0.0001", T + 1000, true),
        (0.50, "0", "0.0001", T + 1000, false),
        (0.49, "0.0001", "0.0001", T + 1000, false),
        (0.49, "0", "-0.03", T + 1000, false),
        (0.49, "0", "ilegible", T + 1000, false),
        (0.49, "0", "0", T, false),
    ] {
        let (_, mut m) = dos_motores(Some(1.));
        let mut b = plaza();
        b.estado_api = m.comun.clone();
        oido::abre(&m.comun).empresas = Some(Mapa::from([(S.into(), true)]));
        let p = decidir_en(&mut m, T, &cuenta(0., 50.), &[(S, q)]).remove(0);
        responder(
            &b,
            COMISION,
            Ok(json!({"symbol":S,"makerCommissionRate":espera,
            "takerCommissionRate":"0.0004"})
            .to_string()),
        );
        b.apunta_comisiones().await;
        b.papel = Papel::Monedas;
        responder(
            &b,
            INDICES,
            Ok(json!([{"symbol":S,"markPrice":"100","time":T,
            "lastFundingRate":tasa,"nextFundingTime":vence}])
            .to_string()),
        );
        responder(&b, ABIERTAS, Ok("[]".into()));
        responder(&b, CONDICIONALES, Ok("[]".into()));
        b.revisar_marcas().await;
        let c = oido::abre(&m.comun);
        assert_eq!(c.respalda(&p, T), vale);
        assert!(!c.respalda(&p, T + 1000));
        assert!(c.respalda(&Pedido::cierre(S, 0.1, 19, None).unwrap(), T + 1000));
    }
}

// Sin invalidar la foto discordante, se prestan los 50 antes de releer los 30 ya comprados.
#[test]
fn una_foto_anterior_al_final_no_presta_lo_llenado() {
    let (mut a, mut b) = dos_motores(Some(1.0));
    let c = cuenta(0., 50.);
    let alta = decidir_en(&mut a, T, &c, &[(S, 0.5)]).remove(0);
    a.respuesta(&alta, acuse(&alta, "CANCELED", 100., 0.5, 0.3), 1);
    a.contrastar_cuenta = false;
    a.resueltas.clear(); // la consulta empezó después del final y aún no trae los 30
    decidir_en(&mut a, T + 1, &c, &[(S, 0.5)]);
    assert!(decidir_en(&mut b, T + 2, &c, &[("B", 0.5)]).is_empty());
    a.contrastar_cuenta = false;
    decidir_en(&mut a, T + 3, &cuenta(0.3, 50.), &[(S, 0.3)]);
    let libre = decidir_en(&mut b, T + 4, &c, &[("B", 0.5)]);
    assert_eq!(libre[0].esperado, Some((Lado::Compra, 0.2)));
}

#[test]
fn al_pedir_una_entrada_vuelve_a_mirar_las_setenta_y_dos_horas() {
    for (fecha, abre) in [
        (Value::Null, false),
        (json!(T + RETIRADA_MS - 1), false),
        (json!(T + RETIRADA_MS), true),
    ] {
        let mut ficha = cerrada::pruebas::info()["symbols"][0].clone();
        ficha["deliveryDate"] = fecha;
        let regla = reglas(&ficha, true).unwrap();
        let s = "C00USDT";
        let reglas = Mapa::from([(s.into(), regla)]);
        let o = de_bolsa(Mapa::from([(s.into(), (0.2, 100.))]));
        for (lleva, meta, sale) in [(0., 0.1, abre), (0.1, 0., true), (0.1, 0.1, !abre)] {
            let (_, mut m) = dos_motores(Some(14.));
            let mut c = cuenta(0., 50.);
            c.posiciones.insert(s.into(), lleva);
            let mut r = Ronda::nueva(&o, &c, &reglas, 7, 1.).unwrap();
            r.mesa.quiero(0, meta);
            m.ronda = Some(r);
            oido::abre(&m.comun).marcas.insert(s.into(), (T, 100.));
            let v = m
                .gestionar(T, &Mapa::from([(s.into(), libro(T)[S])]), false, None)
                .unwrap();
            assert_eq!(v.len(), usize::from(sale));
            if sale && lleva > 0. {
                assert!(v[0].no_abre());
            }
        }
    }
}

fn con_marca(t: u64, marca: f64, meta: f64, mercado: bool) -> (Motor, Vec<Pedido>) {
    let (mut m, _) = dos_motores(None);
    let ficha = contrato(S, "0.001", "0.001", "0");
    let reglas = Mapa::from([(S.into(), reglas(&ficha, false).unwrap())]);
    let mut ronda = Ronda::nueva(&objetivo(), &cuenta(0.0, INICIO), &reglas, 7, 1.0).unwrap();
    ronda.mesa.quiero(0, meta);
    if mercado {
        ronda.mesa = ronda.mesa.con_calma(0, 0);
    }
    m.ronda = Some(ronda);
    oido::abre(&m.comun).marcas.insert(S.into(), (t, marca));
    let pedidos = m.gestionar(T, &libro(T), false, None).unwrap();
    (m, pedidos)
}

// Quitar la comparación de la compra con el techo deja salir 100 con marca 90.
#[test]
fn las_bandas_miran_el_lado_y_la_hora_de_la_marca() {
    for (t, marca, q, n) in [
        (T, 90.0, 1.0, 0),
        (T, 113.0, -1.0, 0),
        (T, 90.0, -1.0, 1),
        (T, 113.0, 1.0, 1),
        (T - 60_001, 100.0, 1.0, 0),
        (T - 60_000, 100.0, 1.0, 1),
        (T + 1, 100.0, 1.0, 0),
        (T, f64::NAN, 1.0, 0),
    ] {
        assert_eq!(con_marca(t, marca, q, false).1.len(), n, "{t} {marca} {q}");
    }
    let (_, limite) = con_marca(T - 60_000, 100.0, 1.0, false);
    assert!(!limite[0].puede_salir(T, T + 1, Some(libro(T)[S])));
    let (mut m, primera) = con_marca(T, 100.0, 1.0, false);
    m.respuesta(
        &primera[0],
        Ok(Respuesta::Parte {
            llenado: 0.0,
            sigue: true,
        }),
        0,
    );
    m.ronda.as_mut().unwrap().mesa.habilitar_movimientos();
    oido::abre(&m.comun)
        .marcas
        .insert(S.into(), (T + 6000, 90.0));
    assert!(cotiza(&mut m, 6000, 100.25)
        .iter()
        .all(|p| p.metodo != Metodo::Put));
}

// Rojo quitando «cabe * precio >= f.min_notional» o la comparación sin tope: con la marca a 96 son 4,99, aunque el libro diga 5,2.
#[test]
fn el_mercado_mide_el_lote_final_con_la_marca_de_la_decision() {
    assert!(con_marca(T, 96.0, 0.052, true).1.is_empty());
    let (_, p) = con_marca(T, 100.0, 0.052, true);
    assert_eq!(p.len(), 1);
    assert!(p[0].consulta.contains("type=MARKET"));
    assert_eq!(p[0].esperado, Some((Lado::Compra, 0.052)));
}

#[test]
fn con_tope_el_minimo_de_mercado_mira_la_marca_y_no_solo_el_libro() {
    for (marca, n) in [(96., 0), (100., 1)] {
        let (mut m, _) = dos_motores(Some(14.));
        let mut r = Ronda::nueva(&objetivo(), &cuenta(0., 50.), &contratos(), 7, 1.).unwrap();
        r.mesa.quiero(0, 0.052);
        r.mesa = r.mesa.con_calma(0, 0);
        m.ronda = Some(r);
        oido::abre(&m.comun).marcas.insert(S.into(), (T, marca));
        let p = m.gestionar(T, &libro(T), false, None).unwrap();
        assert_eq!(p.len(), n);
        assert_eq!(oido::abre(&m.comun).reservas.len(), n);
        if n == 1 {
            assert!(p[0].consulta.contains("type=MARKET"));
            assert_eq!(p[0].esperado, Some((Lado::Compra, 0.052)));
        }
    }
}
// Sin el paso de cierre anterior a las bandas, se deniegan las dos salidas.
#[test]
fn las_bandas_no_retienen_una_salida_ni_borran_el_contrato() {
    for (posicion, marca) in [(0.5, 113.), (-0.5, 90.)] {
        let (mut m, _) = dos_motores(Some(1.0));
        let mut ficha = contrato(S, "0.001", "0.001", "0");
        let f = reglas(&ficha, true).unwrap();
        let reglas_actuales = Mapa::from([(S.into(), f)]);
        let mut r =
            Ronda::nueva(&objetivo(), &cuenta(posicion, 50.), &reglas_actuales, 7, 1.).unwrap();
        r.mesa.quiero(0, 0.);
        m.ronda = Some(r);
        oido::abre(&m.comun).marcas.insert(S.into(), (T, marca));
        let serie = m.gestionar(T, &libro(T), false, None).unwrap();
        assert_eq!(serie.len(), 1);
        assert!(serie[0].no_abre());
        ficha["filters"]
            .as_array_mut()
            .unwrap()
            .retain(|f| f["filterType"] != "PERCENT_PRICE");
        assert!(reglas(&ficha, true).is_ok(), "aún se puede cerrar");
    }
}

// Sin banda no se abre por ninguno de los dos lados. Sin tope el catálogo sigue siendo estricto.
#[test]
fn el_catalogo_sin_banda_solo_sirve_para_reducir_con_tope() {
    let mut ficha = contrato(S, "0.001", "0.001", "0");
    ficha["filters"]
        .as_array_mut()
        .unwrap()
        .retain(|f| f["filterType"] != "PERCENT_PRICE");
    let info = json!({"symbols":[ficha]});
    assert!(catalogo_para(&info, |_| true).is_err());
    let reglas = contratos_de(&info, |_| true, es_moneda, true).unwrap();
    for (hay, meta, salen) in [(0., -0.5, 0), (0., 0.5, 0), (0.5, 0., 1)] {
        let (mut m, _) = dos_motores(Some(1.0));
        let mut r = Ronda::nueva(&objetivo(), &cuenta(hay, 50.), &reglas, 7, 1.).unwrap();
        r.mesa.quiero(0, meta);
        m.ronda = Some(r);
        oido::abre(&m.comun).marcas.insert(S.into(), (T, 100.));
        let lote = m.gestionar(T, &libro(T), false, None).unwrap();
        assert_eq!(lote.len(), salen);
        assert!(lote.iter().all(Pedido::no_abre));
    }
}

// Sin actualizar sólo la banda, la caída de PERCENT_PRICE retira también el cierre que sigue vivo.
#[test]
fn perder_la_banda_no_cancela_un_cierre_en_libro() {
    let (mut m, _) = dos_motores(Some(1.0));
    let c = cuenta(0.5, 50.);
    let p = decidir_en(&mut m, T, &c, &[(S, 0.)]).remove(0);
    m.respuesta(
        &p,
        Ok(Respuesta::Parte {
            llenado: 0.,
            sigue: true,
        }),
        1,
    );
    let mut reglas = contratos();
    reglas.get_mut(S).unwrap().banda = (0., 0.);
    let ordenes = m
        .decidir(Foto {
            ahora: T + 1,
            cuenta: Some(&c),
            objetivo: Some(&objetivo()),
            reglas: &reglas,
            libros: &libro(T + 1),
            referencia: Some((dia_utc(T), 50.)),
            confiable: true,
        })
        .unwrap();
    assert!(ordenes.is_empty() && m.ronda.is_some());
    assert_eq!(m.ronda.as_ref().unwrap().filtros[0].banda, (0., 0.));
}

#[tokio::test(start_paused = true)]
async fn otra_clave_con_ordenes_impide_abrir_aunque_imite_el_prefijo() {
    for (normales, condicionales, deja) in [
        (json!([]), json!([]), true),
        (
            json!([{"symbol": S, "clientOrderId":"manual"}]),
            json!([]),
            false,
        ),
        (
            json!([{"symbol": S, "clientOrderId":"bolsa-v1-77"}]),
            json!([]),
            false,
        ),
        (
            json!([]),
            json!([{"symbol":"OTRAUSDT","clientAlgoId":"ajena"}]),
            false,
        ),
        (json!([]), json!({}), false),
    ] {
        let mut b = plaza();
        b.papel = Papel::Monedas;
        let (_, mut bolsa) = dos_motores(Some(14.));
        b.estado_api = bolsa.comun.clone();
        oido::abre(&bolsa.comun).empresas = Some(Mapa::from([(S.into(), true)]));
        let c = cuenta(0., 50.);
        let previa = decidir_en(&mut bolsa, T, &c, &[(S, 0.1)]).remove(0);
        responder(
            &b,
            INDICES,
            Ok(json!([{"symbol":S,"markPrice":"100","time":T}]).to_string()),
        );
        responder(&b, ABIERTAS, Ok(normales.to_string()));
        responder(&b, CONDICIONALES, Ok(condicionales.to_string()));
        b.revisar_marcas().await;
        let cierre = Pedido::cierre(S, 0.1, 18, None).unwrap();
        {
            let comun = oido::abre(&bolsa.comun);
            assert_eq!(comun.respalda(&previa, T), deja);
            assert!(comun.respalda(&cierre, T));
        }
        if deja {
            // Una lectura buena no tapa la que falla treinta segundos después, y la siguiente buena vuelve a dejar.
            for (lista, deja) in [(json!({}), false), (json!([]), true)] {
                advance(Duration::from_secs(31)).await;
                let marca = json!([{"symbol":S,"markPrice":"100","time":T}]);
                responder(&b, INDICES, Ok(marca.to_string()));
                responder(&b, ABIERTAS, Ok(lista.to_string()));
                if deja {
                    responder(&b, CONDICIONALES, Ok("[]".into()));
                }
                b.revisar_marcas().await;
                assert_eq!(oido::abre(&bolsa.comun).respalda(&previa, T), deja);
            }
            advance(Duration::from_secs(60)).await;
            let comun = oido::abre(&bolsa.comun);
            assert!(!comun.respalda(&previa, T));
            assert!(comun.respalda(&cierre, T));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn la_nuestra_que_sigue_puesta_sin_cambiar_no_se_toma_por_ajena() {
    let mut b = plaza();
    b.papel = Papel::Monedas;
    let (_, mut bolsa) = dos_motores(Some(14.));
    b.estado_api = bolsa.comun.clone();
    oido::abre(&bolsa.comun).empresas = Some(Mapa::from([(S.into(), true)]));
    let p = decidir_en(&mut bolsa, T, &cuenta(0., 50.), &[(S, 0.1)]).remove(0);
    oido::abre(&bolsa.comun)
        .revision
        .recordar(&bolsa.registro, 1);
    let id = format!("{}{}", oido::PREFIJO_BOLSA, p.id);
    for _ in 0..10 {
        advance(Duration::from_secs(31)).await;
        let marca = json!([{"symbol":S,"markPrice":"100","time":T}]);
        responder(&b, INDICES, Ok(marca.to_string()));
        let puesta = json!([{"symbol": S, "clientOrderId": id, "orderId":12}]);
        responder(&b, ABIERTAS, Ok(puesta.to_string()));
        responder(&b, CONDICIONALES, Ok("[]".into()));
        b.revisar_marcas().await;
        assert!(oido::abre(&bolsa.comun).respalda(&p, T));
    }
}

/// El caso que debe fallar: que, al volver las listas tras un corte de dos minutos y medio, la que seguía puesta parezca de
/// otro y no se vuelva a abrir nada.
#[tokio::test(start_paused = true)]
async fn la_nuestra_sigue_siendo_nuestra_tras_un_corte_de_las_listas() {
    let mut b = plaza();
    b.papel = Papel::Monedas;
    let (_, mut bolsa) = dos_motores(Some(14.));
    b.estado_api = bolsa.comun.clone();
    oido::abre(&bolsa.comun).empresas = Some(Mapa::from([(S.into(), true)]));
    let p = decidir_en(&mut bolsa, T, &cuenta(0., 50.), &[(S, 0.1)]).remove(0);
    oido::abre(&bolsa.comun)
        .revision
        .recordar(&bolsa.registro, 1);
    let id = format!("{}{}", oido::PREFIJO_BOLSA, p.id);
    let puesta = json!([{"symbol": S, "clientOrderId": id, "orderId":12}]).to_string();
    let mira = async |ordenes: Resultado<String>| {
        advance(Duration::from_secs(31)).await;
        let marca = json!([{"symbol":S,"markPrice":"100","time":T}]);
        responder(&b, INDICES, Ok(marca.to_string()));
        let llega = ordenes.is_ok();
        responder(&b, ABIERTAS, ordenes);
        if llega {
            responder(&b, CONDICIONALES, Ok("[]".into()));
        }
        b.revisar_marcas().await;
        oido::abre(&bolsa.comun).respalda(&p, T)
    };
    assert!(mira(Ok(puesta.clone())).await);
    for _ in 0..5 {
        assert!(!mira(Err("red caída".into())).await);
    }
    assert!(mira(Ok(puesta.clone())).await);
    // Cuando ya no está en el diario le quedan dos minutos, y después ya no es nuestra.
    bolsa.registro.pendientes.clear();
    oido::abre(&bolsa.comun)
        .revision
        .recordar(&bolsa.registro, 1);
    for _ in 0..5 {
        assert!(!mira(Err("red caída".into())).await);
    }
    assert!(!mira(Ok(puesta)).await);
    assert!(oido::abre(&bolsa.comun).revision.ajena);
}

#[test]
fn lo_que_va_al_reves_del_mercado_inclina_al_venderlo() {
    // Veinte comprados de uno que va con todos y veinte vendidos de uno que va al revés caen a la vez.
    for (beta, cabe) in [(-1., false), (1., true)] {
        let (_, m) = dos_motores(Some(14.));
        let mut c = oido::abre(&m.comun);
        c.fotos = vec![cuenta(0., 50.); 2];
        c.lados = Some(LimiteLados {
            beta: Mapa::from([("AUSDT".into(), 1.), ("BUSDT".into(), beta)]),
            maximo: 8.,
            inclina: 0.6,
            parte: 1.,
        });
        for (s, dir) in [("AUSDT", 1.), ("BUSDT", -1.)] {
            c.marcas.insert(s.into(), (T, 100.));
            c.reservas.insert(s.into(), (0., 0.2));
            c.sentidos.insert(s.into(), dir);
        }
        for s in ["AUSDT", "BUSDT"] {
            assert_eq!(c.cabe_el_lado(s, T).is_some(), cabe);
        }
    }
}

#[test]
fn con_empresas_no_se_adopta_una_orden_de_otro_diario() {
    let (_, mut m) = dos_motores(Some(14.));
    oido::abre(&m.comun).empresas = Some(Mapa::from([(S.into(), true)]));
    m.confirmar(&Abiertas::from([(91, S.into())]), T).unwrap();
    assert!(!m.registro.pendientes.contains_key(&91));
    assert!(decidir_en(&mut m, T, &cuenta(0., 50.), &[(S, 0.1)]).is_empty());
}

#[tokio::test(start_paused = true)]
async fn el_saldo_tardio_rompe_el_contraste_reutilizado() {
    let b = plaza();
    let mut foto: Value = serde_json::from_str(&red("1", "100").unwrap()).unwrap();
    for fila in foto["positions"].as_array_mut().unwrap() {
        fila["entryPrice"] = json!("100");
    }
    responder(&b, CUENTA, Ok(foto.to_string()));
    let c = b.cuenta(false).await.unwrap();
    let estado = b.comun();
    let t = b.ahora();
    let mut previa = {
        let mut comun = oido::abre(&estado);
        comun.revision.precios_diarios.insert(S.into(), (t, 89.));
        comun
            .revision
            .precios_diarios
            .insert("FIJAUSDT".into(), (t, 106.));
        assert_eq!(comun.contraste_diario(&c, t, 80.), Some(t));
        Some((Instant::now(), EvidenciaDiaria::nueva(&c, &comun, 80.)))
    };
    let (igual, aviso) = cuenta_con_marcas(&b, &estado, false, Some(80.), &mut previa).await;
    assert!(igual.is_ok() && aviso.is_none());
    b.actualizar(&json!({"T":t+1,"E":t+1,"a":{"B":[{"a":"USDT","wb":"99"}]}}))
        .unwrap();
    responder(&b, CUENTA, Err("debe contrastar".into()));
    let (otra, aviso) = cuenta_con_marcas(&b, &estado, false, Some(80.), &mut previa).await;
    assert_eq!(aviso, Some(t));
    assert_eq!(otra.unwrap_err(), "debe contrastar");
    assert!(previa.is_none());
}

#[tokio::test(start_paused = true)]
async fn dos_caidas_desde_la_primera_foto() {
    for (tope, otro) in [
        (Some(2.), "FIJAUSDT"),
        (None, "FIJAUSDT"),
        (None, "ETHUSDT"),
    ] {
        let (monedas, bolsa) = dos_plazas(json!({"symbols":[{"symbol":S},{"symbol":otro}]}));
        oido::abre(&bolsa.estado_api).tope = tope;
        let mut foto: Value = serde_json::from_str(&red("1", "100").unwrap()).unwrap();
        foto["positions"][1]["symbol"] = json!(otro);
        for fila in foto["positions"].as_array_mut().unwrap() {
            fila["entryPrice"] = json!("100");
        }
        responder(&bolsa, CUENTA, Ok(foto.to_string()));
        let inicial = bolsa.cuenta(false).await.unwrap();
        assert_eq!(
            inicial.posiciones.len(),
            if otro == "ETHUSDT" { 1 } else { 2 }
        );
        advance(Duration::from_secs(1)).await;
        let t = bolsa.ahora();
        responder(
            &monedas,
            INDICES,
            Ok(json!([
                {"symbol":S,"markPrice":"89","time":t},{"symbol":otro,"markPrice":"106","time":t}
            ])
            .to_string()),
        );
        bolsa.revisar_marcas().await;
        monedas.revisar_marcas().await;
        // La respuesta centinela prueba la petición incluso si falla la red.
        responder(&bolsa, CUENTA, Err("contraste solicitado".into()));
        let (respuesta, aviso) =
            cuenta_con_marcas(&bolsa, &bolsa.comun(), false, Some(80.), &mut None).await;
        assert_eq!(aviso, Some(t), "faltó contraste con {otro} y TOPE {tope:?}");
        assert_eq!(respuesta.unwrap_err(), "contraste solicitado");
        assert!(oido::abre(bolsa.respuestas.as_ref().unwrap()).is_empty());
    }
}

// Rojo quitando el paso libre de lo que cierra sin precio de marca.
#[test]
fn sin_precio_de_marca_no_se_abre_pero_se_cierra() {
    for (lleva, meta, salen) in [(0.0, 1.0, 0), (1.0, 0.0, 1)] {
        let (mut m, _) = dos_motores(Some(14.0));
        let ficha = contrato(S, "0.001", "0.001", "0");
        let reglas = Mapa::from([(S.into(), reglas(&ficha, true).unwrap())]);
        let mut ronda = Ronda::nueva(&objetivo(), &cuenta(lleva, INICIO), &reglas, 7, 1.0).unwrap();
        ronda.mesa.quiero(0, meta);
        m.ronda = Some(ronda);
        let p = m.gestionar(T, &libro(T), false, None).unwrap();
        assert_eq!(p.len(), salen, "{lleva} {meta}");
        assert!(p.iter().all(Pedido::no_abre));
    }
}

#[tokio::test(start_paused = true)]
async fn en_plena_salida_el_reloj_no_espera_y_el_conflicto_concilia() {
    for codigo in [-1021, -2022] {
        let b = plaza();
        let mut m = motor();
        m.tamano = 14.0;
        m.registro.diario.dia = Some(dia_utc(T));
        m.registro.diario.inicio = Some(50.);
        let mut c = cuenta(0.25, 44.99);
        for i in 0..27 {
            c.posiciones.insert(format!("E{i:02}USDT"), 0.25);
        }
        let reglas: Mapa<_> = c
            .posiciones
            .keys()
            .map(|s| (s.clone(), reglas_prueba()))
            .collect();
        let decidir = |m: &mut Motor, t, c: &Cuenta| {
            m.resueltas.clear();
            m.decidir(Foto {
                ahora: t,
                cuenta: Some(c),
                objetivo: None,
                reglas: &reglas,
                libros: &Mapa::new(),
                referencia: Some((dia_utc(T), 50.)),
                confiable: true,
            })
            .unwrap()
        };
        let tanda = decidir(&mut m, T, &c);
        assert_eq!(tanda.len(), 16);
        let p = &tanda[0];
        assert!(p.no_abre() && p.simbolo == S);
        let cola = b.respuestas.as_ref().unwrap();
        let rechazo = format!("HTTP400 {}", json!({"code":codigo}));
        oido::abre(cola).push_back((Metodo::Post, ORDEN, Ok(rechazo)));
        if codigo == -1021 {
            responder(&b, "/fapi/v1/time", Ok(json!({"serverTime":T}).to_string()));
        }
        m.respuesta(p, b.orden(p).await, 100);
        assert!(oido::abre(cola).is_empty());
        assert_eq!(m.revisar_abiertas(), codigo == -2022);
        if codigo == -2022 {
            assert!(m.contrastar_cuenta);
            m.confirmar(&Abiertas::new(), T + 200).unwrap();
            assert!(m.contrastar_cuenta);
            m.contrastar_cuenta = false;
            c.posiciones.insert(S.into(), 0.10);
        } else {
            assert_eq!(b.ahora(), T);
        }
        let v = decidir(&mut m, T + 250, &c);
        assert_eq!(v.len(), 1);
        assert_ne!(v[0].id, p.id);
        assert!(v[0].no_abre() && v[0].simbolo == S);
        assert_eq!(v[0].esperado, Some((Lado::Venta, c.posiciones[S])));
    }
}

// Quitar la lectura inmediata de Hora deja el reloj en cero. Sin no_salio se pierde el siguiente pulso.
#[tokio::test(start_paused = true)]
async fn el_desfase_corrige_una_vez_y_solo_reintenta_con_precio_vigente() {
    for vigente in [true, false] {
        let b = plaza();
        let mut m = motor();
        let p = primero(&mut m);
        let error = || {
            (
                Metodo::Post,
                ORDEN,
                Ok(r#"HTTP400 {"code":-1021}"#.to_owned()),
            )
        };
        let cola = b.respuestas.as_ref().unwrap();
        oido::abre(cola).push_back(error());
        responder(&b, "/fapi/v1/time", Ok(json!({"serverTime":T}).to_string()));
        let r = b.orden(&p).await;
        assert_eq!(b.ahora(), T);
        m.respuesta(&p, r, 0);
        let t = T + 1000;
        let libro = libro(if vigente { t } else { t - 5001 });
        let v = m.gestionar(t, &libro, false, None).unwrap();
        assert_eq!(v.len(), usize::from(vigente));
        if vigente {
            assert_ne!(v[0].id, p.id);
            oido::abre(cola).push_back(error());
            let r = b.orden(&v[0]).await;
            m.respuesta(&v[0], r, 1000);
            assert!(paso(&mut m, t + 1000, &cuenta(0.0, INICIO), Some(&objetivo())).is_empty());
        }
        assert!(oido::abre(cola).is_empty());
    }
}

// Quitar take(3) suma también los dos dólares del cuarto contrato.
#[test]
fn salto_una_vez_por_hora_suma_los_dos_motores_y_descuenta_mantenimiento() {
    let (a, _) = dos_motores(None);
    let mut comun = oido::abre(&a.comun);
    comun.fotos[0].posiciones = [(S.into(), 1.0), ("B".into(), -2.0)].into();
    comun.fotos[1].posiciones = [("C".into(), 3.0), ("D".into(), -4.0)].into();
    let tramos = Arc::new(tramos_simulados([S, "B", "C", "D"].map(String::from), 10, 1e6).unwrap());
    for c in &mut comun.fotos {
        c.tramos = tramos.clone();
    }
    for (s, salto) in [(S, 0.2), ("B", 0.3), ("C", 0.4), ("D", 0.1)] {
        comun.saltos.insert(s.into(), salto);
        comun.marcas.insert(s.into(), (T, 10.0));
    }
    let linea = comun.salto(T).unwrap();
    // Bruto 100, patrimonio 50, mantenimiento 1. Pérdidas 10 y 12+6+4.
    for dato in [
        "SALTO",
        "10.00 USD (20.00%)",
        "22.00 USD (44.00%)",
        "49.00 USD",
    ] {
        assert!(linea.contains(dato), "{linea}");
    }
    assert!(comun.salto(T + 1).is_none());
    for (t, _) in comun.marcas.values_mut() {
        *t = T + HORA_MS;
    }
    comun.saltos.clear();
    comun.fotos[1].tramos = Arc::default();
    let siguiente = comun.salto(T + HORA_MS).unwrap();
    assert!(siguiente.contains("sin modelo") && siguiente.contains("sin tramos"));
}

#[test]
fn dos_marcas_piden_la_foto_sin_esperar_treinta_segundos() {
    let (_, bolsa) = dos_motores(Some(14.));
    let mut comun = oido::abre(&bolsa.comun);
    let mut c = cuenta(0., 50.);
    c.posiciones = [("A".into(), 1.), ("B".into(), -1.)].into();
    c.marcas = [("A".into(), 100.), ("B".into(), 100.)].into();
    comun.marcas.insert("A".into(), (T, 1.));
    comun.marcas.insert("B".into(), (T, 100.));
    assert!(!comun.alerta_diaria(&c, T, 40.));
    comun.marcas.insert("A".into(), (T, 95.));
    comun.marcas.insert("B".into(), (T, 105.));
    assert!(!comun.alerta_diaria(&c, T, 40.));
    comun.marcas.insert("B".into(), (T, 106.));
    assert!(comun.alerta_diaria(&c, T, 40.));
    drop(comun);
    // La consulta se adelanta, pero sólo el saldo confirmado mueve la mesa.
    for (saldo, cantidad) in [(50., 0), (39., 1)] {
        let mut m = motor();
        m.freno = Some(0.20);
        m.registro.diario.dia = Some(dia_utc(T));
        m.registro.diario.inicio = Some(50.);
        let pedidos = paso(&mut m, T, &cuenta(0.2, saldo), None);
        assert_eq!(m.registro.diario.frenada, saldo < 40.);
        if saldo < 40. {
            assert_eq!(pedidos.len(), cantidad);
            assert!(pedidos[0].no_abre() && pedidos[0].precio.is_none());
            assert!(m.registro.diario.frenada);
        }
    }
}

#[test]
fn flex_se_retira_antes_del_29_y_no_reabre_tras_division() {
    let baja = 1_798_556_400_000_u64; // 29 de diciembre de 2026, 15 UTC
    let mut info = cerrada::pruebas::info();
    let mut comun = Comun::default();
    comun.empresas = Some(Mapa::from([("FLEXUSDT".into(), true)]));
    info["symbols"][0]["symbol"] = json!("FLEXUSDT");
    info["symbols"][0]["deliveryDate"] = json!(baja);
    let aprobada = unidad_empresa(&info["symbols"][0]);
    comun.revision.calendario = Some(json!({"FLEXUSDT":{"unidad":aprobada}}));
    comun.confirmar_empresas(&info).unwrap();
    assert!(!comun.retirar_empresa("FLEXUSDT", baja - RETIRADA_MS));
    assert!(comun.retirar_empresa("FLEXUSDT", baja - RETIRADA_MS + 1));
    for evento in ["division_ms", "suspension_ms", "baja_ms"] {
        let mut a = json!({"FLEXUSDT":{"unidad":aprobada}});
        a["FLEXUSDT"][evento] = json!(baja - 2 * MS_POR_DIA_UTC);
        comun.revision.calendario = Some(a);
        comun.confirmar_empresas(&info).unwrap();
        assert!(comun.retirar_empresa("FLEXUSDT", baja - 4 * MS_POR_DIA_UTC));
    }
    comun.revision.calendario = Some(json!({"FLEXUSDT":{"unidad":aprobada}}));
    info["symbols"][0]["status"] = json!("HALT");
    comun.confirmar_empresas(&info).unwrap();
    assert!(comun.retirar_empresa("FLEXUSDT", baja - 4 * MS_POR_DIA_UTC));
    info["symbols"][0]["status"] = json!("TRADING");
    info["symbols"][0]["contractSize"] = json!("2");
    comun.confirmar_empresas(&info).unwrap();
    assert!(comun.retirar_empresa("FLEXUSDT", baja - 4 * MS_POR_DIA_UTC));
}

#[test]
fn una_ida_y_vuelta_entre_dos_listas_deja_aviso() {
    let mut c = Comun::default();
    c.empresas = Some(Mapa::new());
    c.revision
        .propias
        .insert("propia".into(), (S.into(), Instant::now()));
    c.revision.en_diario[1].insert("propia".into());
    c.observar_orden(&json!({"c":"propia","s":S,"i":12,"q":"1","X":"NEW","z":"0"}));
    assert!(!c.revision.bloquea());
    c.observar_orden(&json!({"c":"otra","s":S,"X":"FILLED"}));
    assert!(c.revision.bloquea());
    c.revision.ultima = Some(Instant::now());
    assert!(c.revision.bloquea());
    // La nuestra, pero en otro contrato, tampoco es nuestra.
    let mut c = Comun::default();
    c.empresas = Some(Mapa::new());
    c.revision
        .propias
        .insert("propia".into(), (S.into(), Instant::now()));
    c.observar_orden(&json!({"c":"propia","s":"OTRAUSDT"}));
    assert!(c.revision.bloquea());
    // Y con nuestro nombre y otro número de orden, tampoco.
    let mut c = Comun::default();
    c.empresas = Some(Mapa::new());
    c.revision
        .propias
        .insert("propia".into(), (S.into(), Instant::now()));
    c.revision.en_diario[1].insert("propia".into());
    for (numero, ajena) in [(12, false), (12, false), (13, true)] {
        c.observar_orden(&json!({"c":"propia","s":S,"i":numero,"q":"1","X":"NEW","z":"0"}));
        assert_eq!(c.revision.bloquea(), ajena, "{numero}");
    }
}

/// Los casos que deben fallar: que una orden nuestra que acaba en la respuesta, o cuyo primer aviso llega el último, se tome
/// por ajena y no se vuelva a abrir nada.
#[tokio::test(start_paused = true)]
async fn la_nuestra_que_acaba_antes_que_sus_avisos_no_se_toma_por_ajena() {
    for (numero, ajena) in [(12, false), (13, true)] {
        let mut b = plaza();
        b.papel = Papel::Bolsa;
        let (_, mut bolsa) = dos_motores(Some(14.));
        b.estado_api = bolsa.comun.clone();
        oido::abre(&bolsa.comun).empresas = Some(Mapa::from([(S.into(), true)]));
        let p = decidir_en(&mut bolsa, T, &cuenta(0., 50.), &[(S, 0.1)]).remove(0);
        let recuerda = |m: &Motor| oido::abre(&m.comun).revision.recordar(&m.registro, 1);
        recuerda(&bolsa);
        let id = format!("{}{}", oido::PREFIJO_BOLSA, p.id);
        let (lado, q) = p.esperado.unwrap();
        let fila = json!({"symbol":S,"clientOrderId":id,"orderId":12,"side":lado_api(lado),"origQty":q.to_string(),
            "executedQty":q.to_string(),"status":"FILLED"});
        let cola = b.respuestas.as_ref().unwrap();
        cola.lock()
            .unwrap()
            .push_back((Metodo::Post, ORDEN, Ok(fila.to_string())));
        let r = b.orden(&p).await;
        assert!(
            matches!(r, Ok(Respuesta::Parte { sigue: false, .. })),
            "{r:?}"
        );
        bolsa.registro.pendientes.clear();
        recuerda(&bolsa);
        for (estado, z) in [
            ("FILLED", q),
            ("NEW", 0.),
            ("PARTIALLY_FILLED", q / 2.),
            ("FILLED", q),
        ] {
            oido::abre(&bolsa.comun).observar_orden(
                &json!({"c":id,"s":S,"i":numero,"q":q.to_string(),"X":estado,
                "z":z.to_string()}),
            );
            assert_eq!(
                oido::abre(&bolsa.comun).revision.ajena,
                ajena,
                "{numero} {estado}"
            );
        }
        // Acabada, otro final distinto sí es de otro.
        oido::abre(&bolsa.comun)
            .observar_orden(&json!({"c":id,"s":S,"i":12,"q":q.to_string(),"X":"CANCELED","z":"0"}));
        assert!(oido::abre(&bolsa.comun).revision.ajena);
    }
}

pub(super) fn armar(m: &mut Motor, s: &str) {
    m.registro
        .diario
        .seguros
        .entry(s.into())
        .or_default()
        .vence_reloj = Some(Instant::now() + Duration::from_secs(60));
}

#[test]
pub(super) fn sin_reloj_solo_cierre() {
    let (mut m, _) = dos_motores(Some(14.));
    oido::abre(&m.comun).oscuras = Some(2.);
    let c = cuenta(0., 50.);
    assert!(decidir_en(&mut m, T, &c, &[(S, 0.6)]).is_empty());
    armar(&mut m, S);
    assert_eq!(decidir_en(&mut m, T + 1000, &c, &[(S, 0.6)]).len(), 1);
}

#[tokio::test(start_paused = true)]
pub(super) async fn alto_no_espera_la_consulta_ajena() {
    let mut m = motor();
    let p = primero(&mut m);
    m.respuesta(&p, acuse(&p, "NEW", 100., 0.75, 0.), 10);
    let mut c = cuenta(0.15, INICIO);
    c.posiciones.insert("B".into(), 1.);
    oido::abre(&m.comun).oscuras = Some(2.);
    assert_eq!(m.por_conciliar(&c).len(), 1);
    let inicio = Instant::now();
    for _ in m.consultas_previas(&c, true) {
        tokio::time::sleep(Duration::from_secs(25)).await;
    }
    let mut pedidos = Vec::new();
    m.liquidar(
        T,
        &c,
        &Mapa::from([("B".into(), reglas_prueba())]),
        &mut pedidos,
    )
    .unwrap();
    assert_eq!(pedidos[0].simbolo, "B");
    assert_eq!(inicio.elapsed(), Duration::ZERO);
}

#[tokio::test]
async fn unidad_tras_dos_procesos() {
    let mut info = cerrada::pruebas::info();
    info["rateLimits"] = json!([]);
    info["symbols"][0]["symbol"] = json!(S);
    info["symbols"][0]["baseAsset"] = json!("BTC");
    info["symbols"][0]["quantityPrecision"] = json!(2);
    info["symbols"][0]["contractSize"] = json!("1");
    if let Ok(tamano) = std::env::var("PRUEBA_TAMANO_103") {
        info["symbols"][0]["contractSize"] = json!(tamano);
        let b = plaza();
        {
            let mut c = oido::abre(&b.estado_api);
            c.empresas = Some(Mapa::from([(S.into(), false)]));
            c.revision.calendario = Some(comprobacion::calendario_firmado().unwrap_or(Value::Null));
        }
        responder(&b, INFO, Ok(info.to_string()));
        b.contratos().await.unwrap();
        let esperado = tamano == "1" && std::env::var_os("TG_CARTERA_CALENDARIO").is_some();
        assert_eq!(
            oido::abre(&b.estado_api).permitida(S),
            esperado,
            "unidad sin aprobar tras reinicio"
        );
        return;
    }
    let ruta = std::env::temp_dir().join(format!(
        "prueba-unidad-{}-{:?}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let datos = json!({(S):{"unidad":unidad_empresa(&info["symbols"][0])}}).to_string();
    std::io::Write::write_all(
        &mut std::fs::File::create_new(&ruta).unwrap(),
        datos.as_bytes(),
    )
    .unwrap();
    for (tamano, firmado) in [("1", false), ("1", true), ("2", true)] {
        let mut hijo = std::process::Command::new(std::env::current_exe().unwrap());
        hijo.args(["unidad_tras_dos_procesos", "--test-threads=1"])
            .env("PRUEBA_TAMANO_103", tamano)
            .env_remove("TG_CARTERA_CALENDARIO")
            .env_remove("TG_CARTERA_CALENDARIO_SHA256");
        if firmado {
            hijo.env("TG_CARTERA_CALENDARIO", &ruta).env(
                "TG_CARTERA_CALENDARIO_SHA256",
                crate::model_manifest::sha256_hex(datos.as_bytes()),
            );
        }
        assert!(
            hijo.status().unwrap().success(),
            "falló el proceso con tamaño {tamano}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn la_lista_real_contradice_una_confirmacion_previa() {
    let b = plaza();
    {
        let mut comun = oido::abre(&b.estado_api);
        comun.oscuras = Some(2.);
        comun
            .coberturas
            .insert(S.into(), Mapa::from([("id".into(), (95., 10))]));
        assert!(comun.cubierta(S, 1., 11));
    }
    responder(&b, CONDICIONALES, Ok("[]".into()));
    b.privada(CONDICIONALES).await.unwrap();
    assert!(!oido::abre(&b.estado_api).cubierta(S, 1., 12));
}

#[tokio::test(start_paused = true)]
async fn cero_usdt_por_canal_impide_abrir_con_usdc() {
    let b = plaza_con_catalogo(json!({"symbols":[{"symbol":"ETHUSDT"},{"symbol":"ETHUSDC"}]}));
    let mut foto: Value = serde_json::from_str(&red("0.3", "1").unwrap()).unwrap();
    foto["assets"].as_array_mut().unwrap().push(json!({
        "asset":"USDC","walletBalance":"50","unrealizedProfit":"0"}));
    responder(&b, CUENTA, Ok(foto.to_string()));
    assert!(!b.cuenta(false).await.unwrap().solo_cierre);
    b.actualizar(&json!({"E":T+1,"T":T,"a":{"B":[{"a":"USDT","wb":"0"}]}}))
        .unwrap();
    let c = b.cuenta(false).await.unwrap();
    assert_eq!(c.patrimonio, 50.);
    assert!(c.solo_cierre);
}
