//! Cada fila cambia un dato y exige su propio motivo MAL.
//! Rojo obligatorio al quitar la fila ("condicionales", "Condicionales abiertas", condicionales).
use super::*;
use serde_json::json;

const T: u64 = 1_798_387_200_000; // domingo 27 de diciembre de 2026, 16 UTC
const DIA: u64 = 86_400_000;
const ALTA: &str = "2026-11-27T16:00:00Z";

struct Doble(Value);

impl Fuente for Doble {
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
}

fn buena() -> Value {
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
    for i in 0..14 {
        let s = format!("C{i:02}USDT");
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
        "accountAlias":"PRIVADO","updateTime":T,"availableBalance":"50",
        "totalMarginBalance":"50","totalWalletBalance":"51",
        "totalInitialMargin":"0","totalMaintMargin":"0",
        "assets":[{"asset":"USDT","walletBalance":"41","marginBalance":"41","unrealizedProfit":"0","marginAvailable":true},
            {"asset":"USDC","walletBalance":"10","marginBalance":"10","unrealizedProfit":"0","marginAvailable":true},
            {"asset":"BNB","walletBalance":"3","marginBalance":"3","unrealizedProfit":"0","marginAvailable":false}],
        "positions":piernas});
    d
}

async fn hoja(d: Value) -> Hoja {
    comprobar(&mut Doble(d), "aabbcc", true, Some(ALTA)).await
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
    let sin = comprobar(&mut Doble(buena()), "aabbcc", true, None).await;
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
            !comprobar(&mut Doble(d.clone()), "aabbcc", true, fecha)
                .await
                .lista
        );
    }
    assert!(
        !comprobar(&mut Doble(buena()), "aabbcc", false, Some(ALTA))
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
