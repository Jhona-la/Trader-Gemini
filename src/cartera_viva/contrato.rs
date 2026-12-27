//! En qué contrato se opera cada moneda. Dentro del programa una moneda se llama siempre por su contrato en
//! USDT, que es donde se mira el mercado. Su orden va al contrato en USDC si está en la lista: allí quien
//! espera en el libro no paga comisión, y la misma orden cuesta 0,8 puntos básicos en vez de 2,1. Regla,
//! examen y monedas: PREREGISTRO_CONTRATOS_USDC.md (25 dic 2026).
//!
//! Se traduce sólo al hablar con Binance: ni el cálculo, ni la mesa, ni el diario saben que hay dos.
//!
//! Con las parejas encendidas ([`super::gemelos`]) se usan los dos contratos de cada moneda. El segundo, sea cual sea,
//! se llama aquí como la moneda con una marca, `BTC~USDT`, y para todo lo demás es una moneda más.
use super::*;

const MARCA: &str = "~USDT";

/// La moneda de este segundo contrato, si lo es.
pub(super) fn moneda_de(gemelo: &str) -> Option<String> {
    Some(format!("{}USDT", gemelo.strip_suffix(MARCA)?))
}

/// Los nombres de las dos patas de una pareja, dada cualquiera de ellas.
pub(super) fn las_dos(pata: &str) -> [String; 2] {
    let base = (pata.strip_suffix(MARCA).or(pata.strip_suffix("USDT"))).unwrap_or(pata);
    [format!("{base}USDT"), format!("{base}{MARCA}")]
}

/// Las que en el segundo semestre de 2026 salieron más baratas en USDC, 31 de las 36 del modelo que tienen los
/// dos contratos. Se rehace con cada reentreno, siempre con los dos trimestres anteriores.
#[rustfmt::skip]
const EN_USDC: [&str; 31] = [
    "1000BONK", "1000PEPE", "1000SHIB", "AAVE", "ARB", "AVAX", "BCH", "BIO", "BNB", "BTC", "DOGE", "ENA", "ETH",
    "FIL", "HBAR", "HYPE", "LINK", "LTC", "NEAR", "ORDI", "PENGU", "SOL", "SUI", "TIA", "TRUMP", "TRX", "UNI",
    "WLD", "WLFI", "XRP", "ZEC",
];

/// Las monedas que se operan en USDC, por su nombre de siempre.
pub(super) struct EnUsdc {
    monedas: BTreeSet<String>,
    /// El segundo contrato de cada moneda que tiene los dos: su nombre aquí y en Binance. Vacío sin parejas.
    gemelos: Mapa<String>,
}

impl EnUsdc {
    /// Las de la lista que tienen los dos contratos en el catálogo, coticen o no. Se fija al arrancar: si
    /// después el de USDC deja de cotizar, la moneda se queda sin reglas y se cierra, pero no cambia de
    /// contrato con algo dentro.
    pub(super) fn del_catalogo(info: &Value, parejas: bool) -> Resultado<Self> {
        let hay: BTreeSet<_> = (filas(&info["symbols"])?.iter())
            .filter_map(|v| v["symbol"].as_str())
            .collect();
        let los_dos = |b: &str| {
            ["USDT", "USDC"]
                .iter()
                .all(|x| hay.contains(&*format!("{b}{x}")))
        };
        let monedas: BTreeSet<_> = (EN_USDC.iter())
            .filter(|b| los_dos(b))
            .map(|b| format!("{b}USDT"))
            .collect();
        let gemelos = (hay.iter())
            .filter_map(|s| s.strip_suffix("USDC").filter(|b| parejas && los_dos(b)))
            .map(|b| {
                let suyo = monedas.contains(&*format!("{b}USDT"));
                let otro = if suyo { "USDT" } else { "USDC" };
                (format!("{b}{MARCA}"), format!("{b}{otro}"))
            })
            .collect();
        Ok(Self { monedas, gemelos })
    }

    /// Las parejas posibles: la moneda, su segundo contrato y si ése es el de USDC.
    pub(super) fn parejas(&self) -> impl Iterator<Item = (String, &str, bool)> {
        (self.gemelos.iter()).filter_map(|(gemelo, real)| {
            Some((moneda_de(gemelo)?, gemelo.as_str(), real.ends_with("USDC")))
        })
    }

    /// El contrato al que va la orden de esta moneda.
    pub(super) fn contrato(&self, moneda: &str) -> String {
        if let Some(real) = self.gemelos.get(moneda) {
            return real.clone();
        }
        match moneda.strip_suffix("USDT") {
            Some(base) if self.monedas.contains(moneda) => format!("{base}USDC"),
            _ => moneda.into(),
        }
    }

    /// Lo que se manda por este pedido, ya con el contrato. El símbolo es siempre lo primero de la consulta.
    pub(super) fn enviar(&self, p: &Pedido) -> String {
        let (moneda, contrato) = (codificar(&p.simbolo), codificar(&self.contrato(&p.simbolo)));
        p.consulta.replacen(&moneda, &contrato, 1)
    }

    /// Los avisos del canal usan los mismos nombres que las respuestas HTTP.
    pub(super) fn interno(&self, s: &str) -> Option<String> {
        let mut v = serde_json::json!([{"symbol":s}]);
        self.traducir(&mut v, |_| Ok(false)).ok()?;
        Some(v[0]["symbol"].as_str()?.to_owned())
    }

    /// La respuesta a un pedido, con el nombre de la moneda. Si es del contrato que no se usa, no vale.
    pub(super) fn recibir(&self, cuerpo: String) -> Resultado<String> {
        let Ok(v) = serde_json::from_str::<Value>(&cuerpo) else {
            return Ok(cuerpo);
        };
        let mut v = Value::Array(vec![v]);
        self.traducir(&mut v, |_| Err("respuesta de otro contrato".into()))?;
        Ok(v[0].to_string())
    }

    /// Pone a cada fila de Binance el nombre de la moneda. De una moneda que se opera en USDC llega también
    /// la fila de su contrato en USDT: `otra` dice si se queda.
    pub(super) fn traducir(
        &self,
        datos: &mut Value,
        otra: impl Fn(&Value) -> Resultado<bool>,
    ) -> Resultado<()> {
        let mut error = None;
        (datos.as_array_mut().ok_or("se esperaba una lista")?).retain_mut(|v| {
            let Some(s) = v["symbol"].as_str() else {
                return true;
            };
            let gemelo = (s.strip_suffix("USDT").or(s.strip_suffix("USDC")))
                .and_then(|b| self.gemelos.get_key_value(&*format!("{b}{MARCA}")));
            if let Some((g, _)) = gemelo.filter(|(_, real)| *real == s) {
                v["symbol"] = g.as_str().into();
                return true;
            }
            if self.monedas.contains(s) {
                return otra(v).unwrap_or_else(|e| {
                    error = Some(format!("{s}: {e}"));
                    true
                });
            }
            let moneda = s.strip_suffix("USDC").map(|b| format!("{b}USDT"));
            if let Some(m) = moneda.filter(|m| self.monedas.contains(m)) {
                v["symbol"] = m.into();
            }
            true
        });
        error.map_or(Ok(()), Err)
    }

    /// Las reglas de la moneda son las de su contrato en USDC. La fecha de alta es la del de USDT, que es de
    /// donde sale su historia.
    pub(super) fn catalogo(&self, info: &mut Value) -> Resultado<()> {
        let altas: Mapa<Value> = (filas(&info["symbols"])?.iter())
            .filter_map(|v| Some((v["symbol"].as_str()?.into(), v["onboardDate"].clone())))
            .collect();
        self.traducir(&mut info["symbols"], |_| Ok(false))?;
        // Sin su contrato en USDT no hay de dónde sacar la señal: la moneda se queda sin reglas, no se abre más en
        // ella y lo que haya se cierra al acabar.
        (info["symbols"].as_array_mut().ok_or("catálogo sin lista")?).retain_mut(|v| {
            let Some(s) = v["symbol"].as_str().filter(|s| self.monedas.contains(*s)) else {
                return true;
            };
            let Some(alta) = altas.get(s) else {
                return false;
            };
            v["onboardDate"] = alta.clone();
            true
        });
        Ok(())
    }

    pub(super) fn solo_usdt(&self) -> bool {
        self.monedas.is_empty() && self.gemelos.is_empty()
    }

    /// Lo que hay en USDC, que se suma a lo que hay en USDT. Si se opera en USDC y la cuenta no lo trae, no
    /// se sabe cuánto dinero hay.
    pub(super) fn dinero(&self, cuenta: &Value) -> Resultado<f64> {
        if self.solo_usdt() {
            return Ok(0.0);
        }
        let fila = (filas(&cuenta["assets"])?.iter())
            .find(|a| a["asset"] == "USDC")
            .ok_or("la cuenta no trae USDC")?;
        Ok(numero(&fila["walletBalance"])? + numero(&fila["unrealizedProfit"])?)
    }

    /// Con un solo activo de garantía, cada contrato gasta sólo su dinero: con lo que hay en USDT no se podría
    /// abrir en USDC ni al revés. Y si queda algo en un contrato que no se usa, nadie lo vería ni lo cerraría:
    /// ni el de USDT de una que se opera en USDC, ni el de USDC de una que no.
    pub(super) fn comprobar(&self, mut cuenta: Value) -> Resultado<()> {
        if !self.solo_usdt() && cuenta["multiAssetsMargin"] != true {
            return Err("la cuenta no admite USDT y USDC como garantía a la vez".into());
        }
        let filas_de_la_cuenta = cuenta
            .get_mut("positions")
            .ok_or("la cuenta no trae posiciones")?;
        self.traducir(filas_de_la_cuenta, |v| match numero(&v["positionAmt"])? {
            0.0 => Ok(false),
            q => Err(format!("hay {q} en su contrato en USDT y se opera en USDC")),
        })?;
        for v in filas(&cuenta["positions"])? {
            let s = v["symbol"].as_str().unwrap_or_default();
            if s.ends_with("USDC") && numero(&v["positionAmt"])? != 0.0 {
                return Err(format!("hay {} en {s} y no se opera", v["positionAmt"]));
            }
        }
        Ok(())
    }
}

/// Una orden en el contrato que no se usa. La de otro se queda: se cuenta con las ajenas.
pub(super) fn de_otro(v: &Value) -> Resultado<bool> {
    match v["clientOrderId"].as_str() {
        Some(id) if id.starts_with(PREFIJO) => {
            Err("hay una orden suya en USDT y se opera en USDC".into())
        }
        _ => Ok(true),
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;

    fn contrato(s: &str, estado: &str, paso: &str, alta: u64) -> Value {
        let activo = &s[s.len() - 4..];
        json!({"symbol": s, "status": estado, "contractType": "PERPETUAL", "underlyingType": "COIN",
            "quoteAsset": activo, "marginAsset": activo, "onboardDate": alta, "deliveryDate": 9_000_000_000_000_u64,
            "filters": [
                {"filterType": "PRICE_FILTER", "tickSize": "0.01", "minPrice": "0.01", "maxPrice": "1000000"},
                {"filterType": "LOT_SIZE", "stepSize": paso, "minQty": paso, "maxQty": "1000"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": paso, "minQty": paso, "maxQty": "100"},
                {"filterType": "PERCENT_PRICE", "multiplierUp":"1.10","multiplierDown":"0.90"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}]})
    }

    fn info(estado: &str) -> Value {
        json!({"symbols": [
            contrato("BTCUSDT", "TRADING", "0.1", 100),
            contrato("BTCUSDC", estado, "0.001", 900),
            contrato("ETHUSDT", "TRADING", "0.1", 200),
            contrato("NOESTAUSDT", "TRADING", "0.1", 300),
            contrato("NOESTAUSDC", "TRADING", "0.001", 900),
        ]})
    }

    fn btc() -> EnUsdc {
        EnUsdc::del_catalogo(&info("TRADING"), false).unwrap()
    }

    #[test]
    fn las_reglas_son_las_del_contrato_que_se_opera() {
        let e = btc();
        let mut v = info("TRADING");
        e.catalogo(&mut v).unwrap();
        let r = super::super::catalogo(&v).unwrap();
        // ETH no tiene contrato en USDC en este catálogo, y NOESTA no está en la lista
        assert_eq!(
            r.keys().collect::<Vec<_>>(),
            ["BTCUSDT", "ETHUSDT", "NOESTAUSDT"]
        );
        let ve = |s: &str| (r[s].limite.step_size, r[s].alta, r[s].en_usdc);
        assert_eq!(ve("BTCUSDT"), (0.001, 100, true));
        assert_eq!(ve("ETHUSDT"), (0.1, 200, false));
        assert_eq!(
            ["BTCUSDT", "ETHUSDT", "NOESTAUSDT"].map(|m| e.contrato(m)),
            ["BTCUSDC", "ETHUSDT", "NOESTAUSDT"]
        );
        // si el contrato en USDC se para, la moneda se queda sin reglas: no salta al otro con algo dentro
        let mut v = info("SETTLING");
        e.catalogo(&mut v).unwrap();
        assert!(!super::super::catalogo(&v).unwrap().contains_key("BTCUSDT"));
        // y si el que se retira es el de USDT, tampoco hay reglas, y nada se para
        let mut v = info("TRADING");
        v["symbols"].as_array_mut().unwrap().remove(0);
        e.catalogo(&mut v).unwrap();
        let r = super::super::catalogo(&v).unwrap();
        assert_eq!(r.keys().collect::<Vec<_>>(), ["ETHUSDT", "NOESTAUSDT"]);
        // al volver a arrancar, la moneda ya no está en la lista: si queda algo en su contrato, no se arranca
        let otra = EnUsdc::del_catalogo(&v, false).unwrap();
        assert_eq!(otra.contrato("BTCUSDT"), "BTCUSDT");
        let cuenta = |q: &str| json!({"multiAssetsMargin": true, "positions": [{"symbol": "BTCUSDC", "positionAmt": q}]});
        assert!(otra
            .comprobar(cuenta("0.5"))
            .unwrap_err()
            .contains("BTCUSDC"));
        assert!(otra.comprobar(cuenta("0.000")).is_ok());
        assert!(e.comprobar(cuenta("0.5")).is_ok());
    }

    #[test]
    fn la_orden_va_a_un_contrato_y_vuelve_con_la_moneda() {
        let e = btc();
        let p = Pedido::seguimiento("BTCUSDT", 7, false);
        assert_eq!(e.enviar(&p), "symbol=BTCUSDC&origClientOrderId=seis-v1-7");
        let q = Pedido::seguimiento("ETHUSDT", 7, false);
        assert_eq!(e.enviar(&q), q.consulta);
        let fila = |s: &str| {
            json!({"symbol": s, "clientOrderId": "seis-v1-7", "side": "BUY", "status": "FILLED",
            "origQty": "0.002", "executedQty": "0.002", "orderId": 1, "price": "0", "avgPrice": "1", "type": "MARKET",
            "reduceOnly": false, "positionSide": "LONG", "timeInForce": "GTC", "updateTime": 1}).to_string()
        };
        let lee = |s: &str| interpretar(&p, 200, &e.recibir(fila(s))?);
        assert_eq!(
            lee("BTCUSDC"),
            Ok(Respuesta::Parte {
                llenado: 0.002,
                sigue: false
            })
        );
        // la respuesta del contrato que no se usa no vale, y un error de Binance llega como estaba
        assert!(lee("BTCUSDT").is_err());
        assert_eq!(
            e.recibir(r#"{"code":-2013}"#.into()).unwrap(),
            r#"{"code":-2013}"#
        );
        assert_eq!(e.recibir("<html>".into()).unwrap(), "<html>");
    }

    #[test]
    fn el_libro_y_las_posiciones_son_los_suyos() {
        let e = btc();
        let mut v = json!([{"symbol": "BTCUSDT", "bidPrice": "10", "askPrice": "11"},
            {"symbol": "BTCUSDC", "bidPrice": "20", "askPrice": "21"}, {"symbol": "ETHUSDT", "bidPrice": "1", "askPrice": "2"}]);
        e.traducir(&mut v, |_| Ok(false)).unwrap();
        let l = leer_libros(&v, 5).unwrap();
        assert_eq!(
            (l.len(), l["BTCUSDT"].compra, l["ETHUSDT"].compra),
            (2, 20.0, 1.0)
        );
        let cuenta = |usdt: &str, varias: bool| {
            json!({"multiAssetsMargin": varias,
            "assets": [{"asset": "USDT", "walletBalance": "1000", "unrealizedProfit": "0"},
                {"asset": "USDC", "walletBalance": "5000", "unrealizedProfit": "-10"}],
            "positions": [{"symbol": "BTCUSDT", "positionSide": "LONG", "positionAmt": usdt, "unrealizedProfit": "0"},
                {"symbol": "BTCUSDC", "positionSide": "LONG", "positionAmt": "0.5", "unrealizedProfit": "-10"}]})
        };
        let mut v = cuenta("0", true);
        assert_eq!(e.dinero(&v), Ok(4990.0));
        e.traducir(&mut v["positions"], |_| Ok(false)).unwrap();
        let c = leer_cuenta(&v.to_string(), &ReservaSeis::default(), false).unwrap();
        assert_eq!(c.posiciones, Mapa::from([("BTCUSDT".into(), 0.5)]));
        assert!(e.comprobar(cuenta("0", true)).is_ok());
        assert!(e
            .comprobar(cuenta("0.1", true))
            .unwrap_err()
            .contains("0.1"));
        assert!(e.comprobar(cuenta("0", false)).is_err());
        assert!(e.dinero(&json!({"assets": [{"asset": "USDT", "walletBalance": "1", "unrealizedProfit": "0"}]})).is_err());
        // sin ninguna en USDC todo queda como estaba
        let nada = EnUsdc {
            monedas: BTreeSet::new(),
            gemelos: Mapa::new(),
        };
        assert_eq!(nada.dinero(&json!({})), Ok(0.0));
        let mut v = cuenta("0.1", false);
        assert!(nada.comprobar(v.clone()).is_err());
        v["positions"][1]["positionAmt"] = "0".into();
        assert!(nada.comprobar(v).is_ok());
    }

    /// Con parejas, los dos contratos van y vuelven cada uno con su nombre, y nada se queda sin dueño.
    #[test]
    fn con_parejas_se_ven_los_dos_contratos() {
        let e = EnUsdc::del_catalogo(&info("TRADING"), true).unwrap();
        let p: Vec<_> = e.parejas().collect();
        // BTC se opera en USDC, así que su segundo es el de USDT. NOESTA, al revés. ETH sólo tiene uno
        assert_eq!(
            p,
            [
                ("BTCUSDT".into(), "BTC~USDT", false),
                ("NOESTAUSDT".into(), "NOESTA~USDT", true)
            ]
        );
        let nombres = [
            "BTCUSDT",
            "BTC~USDT",
            "ETHUSDT",
            "NOESTAUSDT",
            "NOESTA~USDT",
        ];
        let reales = ["BTCUSDC", "BTCUSDT", "ETHUSDT", "NOESTAUSDT", "NOESTAUSDC"];
        assert_eq!(nombres.map(|m| e.contrato(m)), reales);
        let mut v = info("TRADING");
        e.catalogo(&mut v).unwrap();
        let r = super::super::catalogo(&v).unwrap();
        assert_eq!(r.len(), 5);
        let ve = |s: &str| (r[s].limite.step_size, r[s].alta, r[s].en_usdc);
        assert_eq!(ve("BTCUSDT"), (0.001, 100, true));
        assert_eq!(ve("BTC~USDT"), (0.1, 100, false));
        assert_eq!(ve("NOESTAUSDT"), (0.1, 300, false));
        assert_eq!(ve("NOESTA~USDT"), (0.001, 900, true));
        for pata in ["BTCUSDT", "BTC~USDT"] {
            assert_eq!(las_dos(pata), ["BTCUSDT", "BTC~USDT"]);
        }
        // la posición en el contrato en USDT ya no es de nadie más: es la del gemelo
        let mut cuenta = json!({"multiAssetsMargin": true, "positions": [
            {"symbol": "BTCUSDT", "positionAmt": "0.5"}, {"symbol": "BTCUSDC", "positionAmt": "-0.5"}]});
        assert!(e.comprobar(cuenta.clone()).is_ok());
        assert!(btc().comprobar(cuenta.clone()).is_err());
        e.traducir(&mut cuenta["positions"], |_| Ok(false)).unwrap();
        let v: Vec<_> = (0..2)
            .map(|i| cuenta["positions"][i]["symbol"].clone())
            .collect();
        assert_eq!(v, ["BTC~USDT", "BTCUSDT"]);
        // y su orden vuelve con su nombre
        let p = Pedido::seguimiento("BTC~USDT", 7, false);
        assert_eq!(e.enviar(&p), "symbol=BTCUSDT&origClientOrderId=seis-v1-7");
        assert!(e
            .recibir(r#"{"symbol":"BTCUSDT"}"#.into())
            .unwrap()
            .contains("BTC~USDT"));
    }

    #[test]
    fn una_orden_suya_en_el_otro_contrato_no_deja_arrancar() {
        let e = btc();
        let orden = |s: &str, id: &str| json!([{"symbol": s, "clientOrderId": id}]);
        let mira = |mut v: Value| e.traducir(&mut v, de_otro).map(|()| v);
        assert!(mira(orden("BTCUSDT", "seis-v1-8")).is_err());
        assert_eq!(
            mira(orden("BTCUSDT", "manual")).unwrap()[0]["symbol"],
            "BTCUSDT"
        );
        assert_eq!(
            propias(&mira(orden("BTCUSDC", "seis-v1-8")).unwrap()).unwrap(),
            Abiertas::from([(8, "BTCUSDT".into())])
        );
    }
}
