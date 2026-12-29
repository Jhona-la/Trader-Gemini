//! Cada fila cambia un dato y exige su propio motivo MAL.
//! Rojo obligatorio al quitar la fila ("condicionales", "Condicionales abiertas", condicionales).
use super::*;
use serde_json::json;

const T: u64 = 1_798_387_200_000; // domingo 27 de diciembre de 2026, 16 UTC
const DIA: u64 = 86_400_000;
const ALTA: &str = "2026-11-27T16:00:00Z";

struct Doble(Value);

/// Además, a qué hora se pidió cada cosa.
struct Apunta(Doble, Vec<(&'static str, Instant)>);

impl Fuente for Apunta {
    fn calendario(&self) -> Option<Value> {
        self.0.calendario()
    }
    fn salto(&self) -> f64 {
        self.0.salto()
    }
    fn cesta(&self) -> Value {
        self.0.cesta()
    }
    async fn get(&mut self, ruta: &'static str, firma: Option<&str>) -> Lectura {
        self.1.push((ruta, Instant::now()));
        self.0.get(ruta, firma).await
    }

    fn hora_del_pc(&self) -> i64 {
        self.0.hora_del_pc()
    }
}

impl Fuente for Doble {
    fn calendario(&self) -> Option<Value> {
        Some(self.0["calendario"].clone())
    }
    fn salto(&self) -> f64 {
        self.0["salto"].as_f64().unwrap_or(0.03)
    }
    fn cesta(&self) -> Value {
        self.0["cesta"].clone()
    }
    async fn get(&mut self, ruta: &'static str, firma: Option<&str>) -> Lectura {
        let v = if ruta == COMISION {
            let s = firma.unwrap().strip_prefix("symbol=").unwrap();
            &self.0[ruta][s]
        } else {
            let publica = matches!(ruta, INFO | INDICES | LIBROS | HORA | HORARIO | ACTIVOS);
            assert_eq!(firma, if publica { None } else { Some("") }, "{ruta}");
            &self.0[ruta]
        };
        if v.is_null() {
            return Err("sin lectura");
        }
        Ok((BinanceRateLimits::default(), v.to_string()))
    }

    fn hora_del_pc(&self) -> i64 {
        self.0["reloj"].as_i64().unwrap_or(T as i64 + 300)
    }
}

#[test]
fn la_reserva_se_resta_del_patrimonio_operativo() {
    assert_eq!(capital_ensayo(68., 59., &Ok(Some(9.))), Some(50.));
    assert_eq!(capital_ensayo(57., 59., &Ok(Some(9.))), Some(48.));
}

#[test]
fn el_minimo_solo_rige_al_estrenar() {
    assert_eq!(capital_ensayo(50., 50., &Ok(None)), Some(50.));
    assert_eq!(capital_ensayo(59., 49.99, &Ok(None)), None);
    assert_eq!(capital_ensayo(49.99, 49.99, &Ok(Some(0.))), Some(49.99));
}

#[tokio::test]
async fn el_nominal_aportado_exige_su_propia_palanca() {
    let mut d = buena();
    d[TRAMOS][0]["brackets"][0]["notionalCap"] = json!(58);
    d[TRAMOS][0]["brackets"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "notionalFloor":58,"notionalCap":1000,"initialLeverage":5,
            "maintMarginRatio":0.02,"cum":0.58
        }));
    d["cesta"] = json!([["C00USDT", -56., 1.]]);
    assert!(hoja(d.clone()).await.lista);
    d["cesta"][0][1] = json!(-80.);
    let h = hoja(d).await;
    assert!(
        !h.lista
            && h.markdown()
                .contains("palanca incompatible con el tramo de la cesta")
    );
}

fn buena() -> Value {
    con(14)
}

fn con(contratos: usize) -> Value {
    let mut d = json!({});
    d[HORA] = json!({"serverTime":T});
    d[MODO] = json!({"dualSidePosition":true});
    d[ABIERTAS] = json!([]);
    d[CONDICIONALES] = json!([]);
    d[HORARIO] = json!({"marketSchedules":{"EQUITY":{"sessions":[
        {"startTime":T-DIA,"endTime":T+9*3_600_000,"type":"NO_TRADING"}]}}});
    d[ACTIVOS] = json!(["USDTUSD", "USDCUSD"].map(|s| json!({
        "symbol":s,"index":"1","bidBuffer":"0.1","askBuffer":"0.1",
        "bidRate":"0.9","askRate":"1.1","time":T-100
    })));
    let mut fichas = vec![];
    let mut piernas = vec![];
    let mut tramos = vec![];
    let mut marcas = vec![];
    let mut libros = vec![];
    for i in 0..contratos {
        let s = format!("C{i:02}USDT");
        d["calendario"][s.as_str()] = semana("XNYS", "America/New_York");
        fichas.push(json!({
            "symbol":s,"status":"TRADING","contractType":"TRADIFI_PERPETUAL",
            "quoteAsset":"USDT","marginAsset":"USDT","underlyingType":"EQUITY",
            "onboardDate":T-DIA,"deliveryDate":4_133_404_800_000_u64,
            "orderTypes":["LIMIT","MARKET"],"timeInForce":["GTC","GTX"],
            "filters":[
                {"filterType":"PRICE_FILTER","tickSize":"0.01","minPrice":"0.01","maxPrice":"10000"},
                {"filterType":"LOT_SIZE","stepSize":"0.01","minQty":"0.01","maxQty":"1000"},
                {"filterType":"MARKET_LOT_SIZE","stepSize":"0.01","minQty":"0.01","maxQty":"1000"},
                {"filterType":"PERCENT_PRICE","multiplierDown":"0.97","multiplierUp":"1.03"},
                {"filterType":"MIN_NOTIONAL","notional":"5"}
            ]
        }));
        for lado in ["LONG", "SHORT"] {
            piernas.push(json!({"symbol":s,"positionSide":lado,"positionAmt":"0",
                "entryPrice":"0","isolated":false,"marginType":"cross","leverage":"20",
                "initialMargin":"0","maxNotional":"20000","unrealizedProfit":"0"}));
        }
        tramos.push(
            json!({"symbol":s,"brackets":[{"notionalFloor":0,"notionalCap":20000,
            "initialLeverage":50,"maintMarginRatio":0.01,"cum":0}]}),
        );
        marcas.push(
            json!({"symbol":s,"time":T-200,"markPrice":"100","nextFundingTime":T+28_800_000,
            "lastFundingRate":"-0.0001"}),
        );
        libros.push(json!({"symbol":s,"bidPrice":"99.99","askPrice":"100.01"}));
        d[COMISION][s.as_str()] =
            json!({"symbol":s,"makerCommissionRate":"0","takerCommissionRate":"0.0004"});
    }
    d[INFO] = json!({"symbols":fichas});
    d[TRAMOS] = json!(tramos);
    d[INDICES] = json!(marcas);
    d[LIBROS] = json!(libros);
    d[POSICIONES] = json!(piernas);
    d[CUENTA] = json!({"canTrade":true,"multiAssetsMargin":true,
        "accountAlias":"PRIVADO","updateTime":T,"availableBalance":"59",
        "totalMarginBalance":"59","totalWalletBalance":"60",
        "totalInitialMargin":"0","totalMaintMargin":"0",
        "assets":[{"asset":"USDT","walletBalance":"50","marginBalance":"50","unrealizedProfit":"0","marginAvailable":true},
            {"asset":"USDC","walletBalance":"10","marginBalance":"10","unrealizedProfit":"0","marginAvailable":true},
            {"asset":"BNB","walletBalance":"3","marginBalance":"3","unrealizedProfit":"0","marginAvailable":false}],
        "positions":piernas});
    d
}

async fn hoja(d: Value) -> Hoja {
    comprobar(&mut Doble(d), "aabbcc", true, Some(ALTA), "").await
}

#[tokio::test]
async fn estreno_sin_reparto_y_con_descuento() {
    let h = hoja(buena()).await;
    let md = h.markdown();
    let json = serde_json::to_value(&h).unwrap();
    assert!(h.lista, "{md}");
    assert_eq!(json["veredicto"], "LISTA");
    assert_eq!(json["contratos"].as_array().unwrap().len(), 14);
    assert_eq!(json["monedas"][1]["garantia_usdt"], 9.0);
    assert_eq!(json["monedas"][2]["garantia_usdt"], 0.0);
    assert!((json["contratos"][0]["nocional"].as_f64().unwrap() - 56.0).abs() < 1e-10);
    assert_eq!(json["cuenta"]["condicionales"], 0);
    assert_eq!(json["cuenta"]["dias"], 30);
    // Suben ambos nocionales: 43 / (210 + 7). Si los largos caen: 43 / (700 + 2,1).
    for cifra in ["30 días", "19.82 %", "6.08 %", "6.12 %", "aabbcc"] {
        assert!(md.contains(cifra), "{cifra}: {md}");
    }
    for dato in ["PRIVADO", "accountAlias", "signature", "aabbccdd"] {
        assert!(!md.contains(dato) && !json.to_string().contains(dato));
    }
    assert!(md
        .trim_end()
        .lines()
        .last()
        .unwrap()
        .starts_with("BIEN LISTA"));
}

#[tokio::test]
async fn el_coste_usa_la_tarifa_de_cada_empresa_y_el_signo_de_su_pago() {
    let mut d = buena();
    d[COMISION]["C00USDT"]["takerCommissionRate"] = json!("0.0005");
    d[INDICES][0]["lastFundingRate"] = json!("0.0003");
    let h = hoja(d).await;
    assert!(h.lista);
    let cortos = h.escenarios.last().unwrap();
    // C00 lleva 56. Los otros 644 pagan por ir cortos. No se descuenta lo que podría cobrar C00.
    assert!((cortos["cruzar_usdt"].as_f64().unwrap() - 0.2856).abs() < 1e-9);
    assert!((cortos["pago_adverso_usdt"].as_f64().unwrap() - 0.0644).abs() < 1e-9);
}

#[tokio::test]
async fn condicional_de_hace_un_mes_fuera_de_la_lista() {
    let mut d = buena();
    d[CONDICIONALES] = json!([{"symbol":"OTROUSDT","createTime":T-31*DIA,
        "algoStatus":"NEW","clientAlgoId":"PRIVADO"}]);
    let h = hoja(d).await;
    let md = h.markdown();
    assert!(
        !h.lista
            && md.contains("MAL Condicionales abiertas")
            && md.contains("OTROUSDT")
            && md.contains("NO LISTA")
    );
    assert!(!serde_json::to_string(&h).unwrap().contains("PRIVADO"));
}

#[tokio::test]
async fn un_defecto_basta_aunque_lo_demas_este_bien() {
    let casos = [
        (CUENTA, "/canTrade", json!(false), "permiso"),
        (MODO, "/dualSidePosition", json!(false), "dos lados"),
        (
            CUENTA,
            "/multiAssetsMargin",
            json!(false),
            "garantía múltiple",
        ),
        (CUENTA, "/assets/0/marginAvailable", Value::Null, "garantía"),
        (CUENTA, "/assets/0/walletBalance", json!("-1"), "saldo"),
        (CUENTA, "/availableBalance", json!("48"), "disponible"),
        (CUENTA, "/totalInitialMargin", json!("2"), "margen inicial"),
        (ACTIVOS, "/1/time", json!(T - DIA), "índice"),
        (POSICIONES, "/0/positionAmt", json!("0.001"), "riesgo"),
        (
            CUENTA,
            "/positions/0/positionAmt",
            json!("0.00000001"),
            "posiciones abiertas según cuenta",
        ),
        (ABIERTAS, "", json!([{"symbol":"OTROUSDT"}]), "órdenes"),
        (CONDICIONALES, "", json!({}), "condicionales"),
        (CUENTA, "/positions/0/isolated", json!(true), "aislado"),
        (POSICIONES, "/1/marginType", json!("isolated"), "aislado"),
        (POSICIONES, "/1/leverage", json!("0"), "palanca"),
        (
            INFO,
            "/symbols/0/status",
            json!("SETTLING"),
            "no se negocia",
        ),
        (
            INFO,
            "/symbols/0/deliveryDate",
            json!(T + 14 * DIA - 1),
            "baja",
        ),
        (INFO, "/symbols/0/filters/0/tickSize", json!("0"), "reglas"),
        (INFO, "/symbols/0/filters/2/stepSize", json!("0.1"), "lote"),
        (INFO, "/symbols/0/filters/4/notional", json!("60"), "mínimo"),
        (
            INFO,
            "/symbols/0/filters/3/multiplierUp",
            json!("0.98"),
            "banda",
        ),
        (
            HORARIO,
            "/marketSchedules/EQUITY/sessions",
            json!([]),
            "horario",
        ),
        (TRAMOS, "/0/brackets/0/cum", json!(1), "tramos"),
        (
            TRAMOS,
            "/0/brackets/0/initialLeverage",
            json!(10),
            "palanca",
        ),
        (TRAMOS, "/0/brackets/0/notionalCap", json!(40), "tramo"),
        (COMISION, "/C00USDT/symbol", json!("OTROUSDT"), "comisión"),
        (
            COMISION,
            "/C00USDT/makerCommissionRate",
            json!("0.0002"),
            "no es gratis",
        ),
        (
            COMISION,
            "/C00USDT/takerCommissionRate",
            json!("NaN"),
            "comisión",
        ),
        (INDICES, "/0/markPrice", json!("0"), "marca"),
        (INDICES, "/0/time", json!(T - 60_001), "marca"),
        (INDICES, "/0/nextFundingTime", json!(T), "financiación"),
        (INDICES, "/0/lastFundingRate", Value::Null, "financiación"),
        (LIBROS, "/0/askPrice", json!("102"), "hueco"),
        (LIBROS, "/0/bidPrice", json!("0"), "libro"),
        (INFO, "/symbols/0/timeInForce", json!([]), "gtx"),
        (
            INFO,
            "/symbols/0/deliveryDate",
            Value::Null,
            "fecha de baja",
        ),
        (CUENTA, "/positions/0/maxNotional", json!("30"), "techo"),
        (CUENTA, "/assets/0/walletBalance", json!("0"), "cierres"),
        (CUENTA, "/totalMaintMargin", json!("1"), "mantenimiento"),
        (POSICIONES, "/0/positionAmt", Value::Null, "riesgo"),
        (TRAMOS, "/0/brackets/0/maintMarginRatio", json!(0), "tramos"),
        (
            COMISION,
            "/C00USDT/makerCommissionRate",
            Value::Null,
            "comisión",
        ),
    ];
    for (ruta, campo, valor, guarda) in casos {
        let mut d = buena();
        if campo.ends_with("/positionAmt") {
            let entrada = campo.replace("positionAmt", "entryPrice");
            *d[ruta].pointer_mut(&entrada).unwrap() = json!("100");
        }
        *d[ruta].pointer_mut(campo).unwrap() = valor;
        let h = hoja(d).await;
        let md = h.markdown();
        let explica = md
            .lines()
            .any(|s| s.starts_with("MAL ") && s.to_lowercase().contains(guarda));
        assert!(
            !h.lista && md.contains("MAL NO LISTA") && explica,
            "{ruta}{campo}: {guarda}"
        );
    }
}

#[tokio::test]
async fn la_fecha_de_actualizacion_no_es_la_de_apertura() {
    let sin = comprobar(&mut Doble(buena()), "aabbcc", true, None, "").await;
    assert!(sin.lista && sin.markdown().contains("CUIDADO Antigüedad desconocida"));
    let mut d = buena();
    for f in d[CUENTA]["positions"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .take(2)
    {
        f["leverage"] = json!("25");
    }
    for f in d[POSICIONES].as_array_mut().unwrap().iter_mut().take(2) {
        f["leverage"] = json!("25");
    }
    d[INFO]["symbols"][0]["deliveryDate"] = json!(T + 14 * DIA);
    assert!(hoja(d.clone()).await.lista);
    for fecha in [None, Some("2026-11-27T16:00:01Z"), Some("mal")] {
        assert!(
            !comprobar(&mut Doble(d.clone()), "aabbcc", true, fecha, "")
                .await
                .lista
        );
    }
    assert!(
        !comprobar(&mut Doble(buena()), "aabbcc", false, Some(ALTA), "")
            .await
            .lista
    );
}

#[tokio::test]
async fn no_convierte_fallo_de_transporte_en_cero() {
    for ruta in [
        CUENTA,
        POSICIONES,
        ABIERTAS,
        CONDICIONALES,
        COMISION,
        TRAMOS,
        INDICES,
        LIBROS,
        ACTIVOS,
        INFO,
        MODO,
        HORARIO,
        HORA,
    ] {
        let mut d = buena();
        d[ruta] = Value::Null;
        let h = hoja(d).await;
        assert!(!h.lista && h.markdown().contains("NO LISTA"), "{ruta}");
    }
}

#[tokio::test]
async fn con_cincuenta_el_salto_del_diez_impide_lista() {
    let mut d = buena();
    let c = &mut d[CUENTA];
    for campo in [
        "totalWalletBalance",
        "totalMarginBalance",
        "availableBalance",
    ] {
        c[campo] = json!("50");
    }
    for a in c["assets"].as_array_mut().unwrap().iter_mut().skip(1) {
        a["walletBalance"] = json!("0");
        a["marginBalance"] = json!("0");
    }
    d["salto"] = json!(0.10);
    let h = hoja(d).await;
    assert!(!h.lista, "{}", h.markdown());
    assert_eq!(h.cuenta["resiste_salto"], false);
    assert!(h.markdown().contains("salto del 10.00 %"));
    let x = h.escenarios.last().unwrap()["variacion"].as_f64().unwrap();
    assert!((x - 43.0 / 707.0).abs() < 1e-10);
}

#[tokio::test]
async fn al_subir_cambia_de_tramo_sin_extrapolar() {
    let mut d = buena();
    for t in d[TRAMOS].as_array_mut().unwrap() {
        t["brackets"][0]["notionalCap"] = json!(58);
    }
    assert!(!hoja(d.clone()).await.lista);
    for t in d[TRAMOS].as_array_mut().unwrap() {
        t["brackets"].as_array_mut().unwrap().push(json!({
            "notionalFloor":58,"notionalCap":1000,"initialLeverage":25,
            "maintMarginRatio":0.02,"cum":0.58
        }));
    }
    // Doce de 56 superan 58, el último de 28 no. M = 6,76 + 13,72 x.
    let h = hoja(d).await;
    assert!(h.lista);
    let x = h.escenarios.last().unwrap()["variacion"].as_f64().unwrap();
    assert!((x - 43.24 / 713.72).abs() < 1e-10);
}

#[tokio::test]
async fn no_caben_las_catorce_veces() {
    for mantenimiento in [true, false] {
        let mut d = buena();
        if mantenimiento {
            for t in d[TRAMOS].as_array_mut().unwrap() {
                t["brackets"][0]["maintMarginRatio"] = json!(0.04);
            }
        } else {
            for f in d[POSICIONES].as_array_mut().unwrap() {
                f["leverage"] = json!("10");
            }
            d[CUENTA]["positions"] = d[POSICIONES].clone();
        }
        let h = hoja(d).await;
        assert!(!h.lista && h.markdown().contains("MAL No cabe en el 80 %"));
    }
}

/// El estreno se niega con cualquier fila sin margen cruzado, sea de Bolsa o no: la hoja tiene que decirlo antes.
#[tokio::test]
async fn un_contrato_de_monedas_sin_margen_cruzado_tampoco_vale() {
    let mut d = buena();
    for (ruta, campo, valor) in [
        (CUENTA, "isolated", json!(true)),
        (POSICIONES, "marginType", json!("isolated")),
    ] {
        let filas = match ruta {
            CUENTA => &mut d[CUENTA]["positions"],
            _ => &mut d[POSICIONES],
        };
        let mut fila = filas[0].clone();
        fila["symbol"] = json!("BTCUSDT");
        fila[campo] = valor;
        filas.as_array_mut().unwrap().push(fila);
    }
    let h = hoja(d).await;
    let md = h.markdown();
    assert!(
        !h.lista
            && md.contains("MAL 1 contratos de fuera de la lista sin margen cruzado · BTCUSDT"),
        "{md}"
    );
}

/// Un céntimo en USDT y lo demás en otra moneda: la garantía da para 54, pero la cartera reparte el céntimo.
#[tokio::test]
async fn reparte_lo_que_lee_en_usdt() {
    let mut d = buena();
    d[CUENTA]["assets"][0]["walletBalance"] = json!("0.01");
    d[CUENTA]["assets"][0]["marginBalance"] = json!("0.01");
    d[CUENTA]["assets"][1]["walletBalance"] = json!("60");
    d[CUENTA]["assets"][1]["marginBalance"] = json!("60");
    let h = hoja(d).await;
    let md = h.markdown();
    assert!((h.cuenta["respaldo_usdt"].as_f64().unwrap() - 54.01).abs() < 1e-9);
    assert_eq!(h.cuenta["reparte_usdt"], 0.01);
    assert!(
        !h.lista && md.contains("mínimo o lote incompatible"),
        "{md}"
    );
}

#[tokio::test]
async fn el_reloj_del_pc_se_compara_con_el_de_binance() {
    for (reloj, bien) in [(0, true), (2_000, true), (-2_001, false), (180_000, false)] {
        let mut d = buena();
        d["reloj"] = json!(T as i64 + reloj);
        let h = hoja(d).await;
        assert_eq!(h.lista, bien, "{reloj}: {}", h.markdown());
        assert_eq!(h.markdown().contains("MAL Reloj del PC"), !bien);
    }
}

/// Con cuarenta contratos, las tarifas llenan el minuto. Sin esperar, la foto se partía en dos.
#[tokio::test(start_paused = true)]
async fn con_muchos_contratos_la_foto_no_se_parte() {
    let mut f = Apunta(Doble(con(40)), vec![]);
    let h = comprobar(&mut f, "aabbcc", true, Some(ALTA), "").await;
    assert!(h.lista, "{}", h.markdown());
    let cuando = |ruta| f.1.iter().find(|x| x.0 == ruta).unwrap().1;
    assert!(cuando(HORA) - cuando(MODO) < Duration::from_secs(1));
}

/// Lo que se aparta por orden no se lleva: que se vaya de la Bolsa en cinco días da igual.
#[tokio::test]
async fn lo_apartado_por_orden_no_cuenta() {
    let mut d = con(15);
    d[INFO]["symbols"][0]["deliveryDate"] = json!(T + 5 * DIA);
    // Ni se pregunta su comisión: que Binance no la diga tampoco importa
    d[COMISION]["C00USDT"] = Value::Null;
    assert!(!hoja(d.clone()).await.lista);
    let mira = |quita: &'static str| {
        let mut f = Doble(d.clone());
        async move { comprobar(&mut f, "aabbcc", true, Some(ALTA), quita).await }
    };
    let h = mira("C00USDT").await;
    assert!(h.lista && h.contratos.len() == 14, "{}", h.markdown());
    assert!(h
        .markdown()
        .contains("BIEN 1 contratos apartados por orden"));
    assert!(!mira("C00").await.lista, "mal escrito");
    // Apartarlo no quita su fila de la cuenta: con margen aislado, la cartera no empieza
    d[CUENTA]["positions"][0]["isolated"] = json!(true);
    let mut f = Doble(d);
    let h = comprobar(&mut f, "aabbcc", true, Some(ALTA), "C00USDT").await;
    assert!(!h.lista && h.markdown().contains("margen cruzado · C00USDT"));
}

#[tokio::test]
async fn un_salto_que_solo_falla_por_costes_impide_lista() {
    let mut d = buena();
    // Con 700 cortos el mantenimiento aumenta al subir la marca.
    // Al 6,05 % sobran 0,2265 antes de costes y la salida ya cuesta más.
    d["salto"] = json!(0.0605);
    d["cesta"] = json!((0..14)
        .map(|i| (format!("C{i:02}USDT"), -50., 1.))
        .collect::<Vec<_>>());
    let h = hoja(d).await;
    assert_eq!(h.cuenta["resiste_salto"], false);
    assert!(!h.lista);
}

/// Lo justo para quedarse sin nada no es aguantar.
#[tokio::test]
async fn quedarse_a_cero_tras_el_salto_no_es_aguantar() {
    let con_saldo = |saldo: String, invertir: bool| async move {
        let mut d = buena();
        let c = &mut d[CUENTA];
        for campo in [
            "totalWalletBalance",
            "totalMarginBalance",
            "availableBalance",
        ] {
            c[campo] = json!(saldo);
        }
        for (i, a) in c["assets"].as_array_mut().unwrap().iter_mut().enumerate() {
            let suyo = if i == 0 { saldo.as_str() } else { "0" };
            a["walletBalance"] = json!(suyo);
            a["marginBalance"] = json!(suyo);
        }
        d["salto"] = json!(0.05);
        d["cesta"] = json!((0..14)
            .map(|i| (format!("C{i:02}USDT"), -49. - (i % 3) as f64, 1.))
            .collect::<Vec<_>>());
        if invertir {
            d["cesta"].as_array_mut().unwrap().reverse();
        }
        hoja(d).await
    };
    let h = con_saldo("100".into(), false).await;
    let texto = h.markdown();
    let sobra = texto.split("un pago adverso · ").nth(1).unwrap();
    let sobra: f64 = sobra.split(" USDT").next().unwrap().parse().unwrap();
    assert!(sobra > 1. && h.cuenta["resiste_salto"] == true, "{texto}");
    for (queda, aguanta) in [(0., false), (0.005, false), (0.02, true)] {
        for invertir in [false, true] {
            let h = con_saldo(format!("{:.4}", 100. - sobra + queda), invertir).await;
            assert_eq!(h.cuenta["resiste_salto"], aguanta, "{queda} {invertir}");
        }
    }
}

#[tokio::test]
async fn nueve_empresas_se_evaluan_por_nominal_y_por_sensibilidad() {
    let mut d = con(9);
    d["salto"] = json!(0.10);
    for t in d[TRAMOS].as_array_mut().unwrap() {
        t["brackets"][0]["notionalCap"] = json!(58);
        t["brackets"].as_array_mut().unwrap().push(json!({
            "notionalFloor":58,"notionalCap":1000,"initialLeverage":25,
            "maintMarginRatio":0.02,"cum":0.58
        }));
    }
    d["cesta"] = json!((0..9)
        .map(|i| {
            let (n, beta) = if i == 8 {
                (8., 1.)
            } else if i % 2 == 0 {
                (86.5, 196. / 173.)
            } else {
                (-86.5, 200. / 173.)
            };
            (format!("C{i:02}USDT"), n, beta)
        })
        .collect::<Vec<_>>());
    let ponderada = hoja(d.clone()).await;
    assert_eq!(ponderada.cuenta["resiste_salto_10"], false);
    for fila in d["cesta"].as_array_mut().unwrap() {
        fila[2] = json!(1.);
    }
    let h = hoja(d.clone()).await;
    assert!(h.lista, "{}", h.markdown());
    assert_eq!(h.cuenta["resiste_salto_10"], true);
    // Con siete de los nueve del mismo lado ya no: ni comprados ni vendidos.
    for signo in [1., -1.] {
        let mut x = d.clone();
        for (i, f) in x["cesta"].as_array_mut().unwrap().iter_mut().enumerate() {
            f[1] = json!(if i < 7 { 70. * signo } else { -70. * signo });
            f[2] = json!(1.);
        }
        let h = hoja(x).await;
        assert!(!h.lista && h.cuenta["resiste_salto_10"] == false);
        let lado = h.cuenta["lado_prudente"].as_f64().unwrap();
        assert!(lado > 6. && lado < 9.5, "{lado}");
    }
    d[TRAMOS] = json!([]);
    assert!(!hoja(d).await.lista);
}

fn semana(plaza: &str, huso: &str) -> Value {
    let mut dias = json!({});
    for i in 0..=13 {
        let dia = fecha(T - DIA + i * DIA).unwrap();
        let fecha_local = &dia[..10];
        let cerrado = matches!(
            fecha_local,
            "2026-12-26" | "2026-12-27" | "2027-01-02" | "2027-01-03"
        );
        let fiesta = fecha_local == "2027-01-01"
            || fecha_local == "2026-12-31" && matches!(plaza, "XKRX" | "XTKS");
        dias[fecha_local] = json!(if cerrado {
            "fin"
        } else if fiesta {
            "festivo"
        } else {
            "sesion"
        });
    }
    json!({"plaza":plaza,"huso":huso,"hasta":T+12*DIA,"dias":dias})
}

#[test]
fn cuatro_plazas_del_28_al_4() {
    for (plaza, huso) in [
        ("XNYS", "America/New_York"),
        ("XHKG", "Asia/Hong_Kong"),
        ("XKRX", "Asia/Seoul"),
        ("XTKS", "Asia/Tokyo"),
    ] {
        let mut a = semana(plaza, huso);
        a["hasta"] = json!(T + 11 * DIA);
        assert!(validar_plaza(&a, T + DIA + 1).is_err());
        assert!(validar_plaza(&a, T + DIA).is_ok());
        assert!(validar_plaza(&a, T + 2 * DIA + 1).is_err());
        a["dias"]["2027-01-01"] = json!("sesion");
        assert!(validar_plaza(&a, T + DIA).is_err());
        a = semana(plaza, huso);
        a["huso"] = json!("UTC");
        assert!(validar_plaza(&a, T + DIA).is_err());
        // Si se retira, se divide o se suspende en menos de tres días, no vale.
        for campo in ["division_ms", "suspension_ms", "baja_ms"] {
            let mut a = semana(plaza, huso);
            a[campo] = json!(T + 4 * DIA);
            assert!(validar_plaza(&a, T + DIA).is_ok());
            a[campo] = json!(T + 4 * DIA - 1);
            assert!(validar_plaza(&a, T + DIA).is_err());
        }
    }
}

#[tokio::test]
async fn calendario_sin_empresa_la_excluye() {
    let mut d = buena();
    d["calendario"]["C00USDT"] = Value::Null;
    let h = hoja(d).await;
    assert!(!h.lista && h.markdown().contains("C00USDT · falta plaza"));
    let mut comun = Comun::default();
    comun.revision.calendario = Some(json!({}));
    assert!(!comun.plaza_vigente("C00USDT", T));
    assert!(comun.respalda(&Pedido::cierre("C00USDT", 0.1, 7, None).unwrap(), T));
}

#[tokio::test]
async fn el_corto_inverso_cae_con_el_largo() {
    let mut d = con(14);
    d["salto"] = json!(0.10);
    d["cesta"] = json!((0..14)
        .map(|i| {
            let signo = if i < 7 { 1. } else { -1. };
            (format!("C{i:02}USDT"), 50. * signo, signo)
        })
        .collect::<Vec<_>>());
    let h = hoja(d).await;
    assert_eq!(h.cuenta["resiste_salto"], false);
    assert!(!h.lista);
}

#[tokio::test(start_paused = true)]
async fn muestra_del_perfil_entero() {
    use std::fs::{create_dir, write};
    let dir = std::env::temp_dir().join(format!(
        "muestra_perfil_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    create_dir(&dir).unwrap();
    create_dir(dir.join("libro")).unwrap();
    let mut foto = buena();
    for i in 0..14 {
        let unidad = unidad_empresa(&foto[INFO]["symbols"][i]);
        foto["calendario"][format!("C{i:02}USDT")]["unidad"] = unidad;
    }
    foto["alta"] = json!(ALTA);
    foto["salto"] = json!(0.03);
    let nombres = (0..14).map(|i| format!("C{i:02}USDT")).collect::<Vec<_>>();
    write(dir.join("monedas.txt"), nombres.join(" ")).unwrap();
    write(dir.join("reglas.json"), foto[INFO].to_string()).unwrap();
    write(dir.join("hoja.json"), foto.to_string()).unwrap();
    let hora = T / HORA_MS;
    let previas = strategy_core::bolsa_cerrada::HORAS;
    let horas = previas + 2;
    write(
        dir.join("eje.json"),
        json!({"ini":hora-previas as u64,"horas":horas,"columnas":3}).to_string(),
    )
    .unwrap();
    let vela = [100_f64, 101., 99., 1e6, 1000., 5e5, 0., 0.]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect::<Vec<_>>();
    write(dir.join("velas.bin"), vela.repeat(horas * nombres.len())).unwrap();
    let libro = [99.99_f32, 100.01, 100.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    write(
        dir.join(format!("libro/{hora}.bin")),
        libro.repeat(nombres.len() * 3600),
    )
    .unwrap();
    let correr = || {
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "cartera_viva::simula::la_cartera_entera_contra_el_libro_grabado",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("TG_SIMULA", &dir)
            .env("TG_SIMULA_BOLSA", "1")
            .env("TG_SIMULA_ENTERO", "1")
            .env("TG_SIMULA_DESDE", T.to_string())
            .env("TG_SIMULA_HASTA", (T + 180_000).to_string())
            .env("TG_SIMULA_DINERO", "59")
            .env("TG_CARTERA_EMPRESAS", nombres.join(","))
            .env("TG_CARTERA_BOLSA_PARADA", "1")
            .env("TG_CARTERA_A_OSCURAS", "2")
            .env("TG_CARTERA_TOPE", "14")
            .env("TG_SIMULA_COMPARA", "1")
            .output()
            .unwrap()
    };
    let salida = correr();
    assert!(
        salida.status.success() && String::from_utf8_lossy(&salida.stdout).contains("BALANCE "),
        "{salida:?}"
    );
    foto[TRAMOS] = Value::Null;
    write(dir.join("hoja.json"), foto.to_string()).unwrap();
    let fallo = correr();
    assert!(!fallo.status.success() && String::from_utf8_lossy(&fallo.stderr).contains(TRAMOS));
}
