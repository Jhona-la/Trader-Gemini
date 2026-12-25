//! De dónde salen los pesos de los contratos de bolsa: las velas de todos ellos en la bolsa real y la regla de
//! [`strategy_core::bolsa_cerrada`]. En Testnet sólo cotiza uno de cada diez, pero los demás ayudan a saber qué se
//! mueve junto.
use super::*;
use strategy_core::bolsa_cerrada::{self as regla, HORAS};

/// Cierre y dinero de las últimas [`HORAS`] horas de un contrato. `NaN` antes de que cotizara.
pub(super) struct Velas {
    ultima: u64,
    cierre: Vec<f64>,
    dinero: Vec<f64>,
}

fn es_suyo(v: &Value) -> bool {
    v["contractType"] == "TRADIFI_PERPETUAL" && v["quoteAsset"] == "USDT"
}

/// Todos los que no son de criptomonedas, coticen o no y sea cual sea su moneda.
pub(super) fn contratos(info: &Value) -> Resultado<BTreeSet<String>> {
    (filas(&info["symbols"])?.iter())
        .filter(|v| v["contractType"] == "TRADIFI_PERPETUAL")
        .map(|v| simbolo(v).map(String::from))
        .collect()
}

pub(super) fn catalogo(info: &Value) -> Resultado<Mapa<Reglas>> {
    contratos_de(info, |_| true, es_suyo)
}

/// Pone al día las velas de un contrato. Si no llegan, se queda como estaba y a la hora siguiente se piden todas las
/// que falten.
async fn completar(
    b: &impl Bolsa,
    s: &str,
    ultima: u64,
    memoria: &mut Mapa<Velas>,
) -> Resultado<()> {
    let n = memoria.get(s).map_or(HORAS, |v| {
        ((ultima.saturating_sub(v.ultima) / HORA_MS) as usize).min(HORAS)
    });
    if n == 0 {
        return Ok(());
    }
    let desde = ultima + HORA_MS - n as u64 * HORA_MS;
    let datos = b
        .datos(Dato::Velas {
            simbolo: s,
            desde,
            n,
            prima: false,
        })
        .await?;
    let mut nuevas = vec![[f64::NAN; 2]; n];
    for fila in filas(&datos)? {
        let t = fila[0].as_u64().ok_or("vela sin hora")?;
        let i = t.checked_sub(desde).filter(|d| d % HORA_MS == 0);
        let hueco = i.and_then(|d| nuevas.get_mut((d / HORA_MS) as usize));
        *hueco.ok_or("vela fuera de página")? = [numero(&fila[4])?, numero(&fila[7])?];
    }
    let v = memoria.entry(s.into()).or_insert_with(|| Velas {
        ultima,
        cierre: vec![f64::NAN; HORAS],
        dinero: vec![f64::NAN; HORAS],
    });
    for (columna, cual) in [(&mut v.cierre, 0), (&mut v.dinero, 1)] {
        columna.drain(..n);
        columna.extend(nuevas.iter().map(|x| x[cual]));
    }
    v.ultima = ultima;
    Ok(())
}

/// Lo que tiene que haber de cada contrato durante la hora que empieza. Con la bolsa abierta, nada: lo que quede se
/// cierra.
pub(super) async fn calcular(
    b: &impl Bolsa,
    reglas: &Mapa<Reglas>,
    ultima: u64,
    memoria: &mut Mapa<Velas>,
) -> Resultado<Objetivo> {
    let mut o = Objetivo {
        ultima,
        bolsa: true,
        ..Default::default()
    };
    if !regla::cerrada(ultima) {
        memoria.clear();
        return Ok(o);
    }
    let info = b.datos(Dato::CatalogoReal).await?;
    let nombres: Vec<&str> = (filas(&info["symbols"])?.iter())
        .filter(|v| v["status"] == "TRADING" && es_suyo(v))
        .map(simbolo)
        .collect::<Resultado<_>>()?;
    memoria.retain(|s, _| nombres.contains(&s.as_str()));
    let mut faltan = 0;
    for s in &nombres {
        if corte_cada(HORA_MS, b.ahora()) != ultima {
            return Err("corte vencido".into());
        }
        if let Err(e) = completar(b, s, ultima, memoria).await {
            println!("BOLSA {s} sin velas: {e}");
            faltan += 1;
            // Uno raro se queda fuera. Si son muchos, lo raro es la red
            if faltan * 10 > nombres.len() {
                return Err(e);
            }
        }
    }
    let libros = leer_libros(&b.datos(Dato::Libros).await?, b.ahora())?;
    let fin = ultima + HORA_MS;
    let velas: Vec<_> = (memoria.iter())
        .filter(|(_, v)| v.ultima == ultima)
        .collect();
    let series: Vec<_> = (velas.iter())
        .map(|(s, v)| {
            let cotiza = reglas
                .get(*s)
                .is_some_and(|r| r.entrega >= fin + RETIRADA_MS);
            let real = v.cierre[HORAS - 1];
            regla::Serie {
                cierre: &v.cierre,
                dinero: &v.dinero,
                se_opera: cotiza && libros.get(*s).is_some_and(|l| l.creible(real)),
            }
        })
        .collect();
    let pesos = regla::pesos(&series, ultima).ok_or("contratos insuficientes")?;
    for ((s, v), p) in velas.into_iter().zip(pesos).filter(|(_, p)| *p != 0.0) {
        o.pesos.insert(s.clone(), (p, v.cierre[HORAS - 1]));
        // Sin banda: la regla ya anda sólo una parte del camino
        o.costes.insert(s.clone(), 0.0);
    }
    Ok(o)
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Sábado 19 de diciembre de 2026, 12:00 UTC.
    const T: u64 = 1_797_681_600_000;
    const TODOS: usize = 20;

    fn contrato(i: usize) -> Value {
        json!({"symbol": format!("C{i:02}USDT"), "status": "TRADING", "contractType": "TRADIFI_PERPETUAL",
            "underlyingType": "EQUITY", "quoteAsset": "USDT", "marginAsset": "USDT", "onboardDate": 0,
            "deliveryDate": 9_000_000_000_000_u64,
            "filters": [
                {"filterType": "PRICE_FILTER", "tickSize": "0.01", "minPrice": "0.01", "maxPrice": "1000000"},
                {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01", "maxQty": "1000"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.01", "minQty": "0.01", "maxQty": "100"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}]})
    }

    fn info() -> Value {
        let mut s: Vec<_> = (0..TODOS).map(contrato).collect();
        let cambia = |i: usize, k: &str, x: Value| {
            let mut v = contrato(i);
            v[k] = x;
            v
        };
        s.push(cambia(90, "contractType", "PERPETUAL".into())); // una moneda
        s.push(cambia(91, "status", "SETTLING".into()));
        let mut en_usdc = cambia(92, "quoteAsset", "USDC".into());
        en_usdc["marginAsset"] = "USDC".into();
        s.push(en_usdc);
        json!({"symbols": s})
    }

    /// Una bolsa real de mentira: cada contrato con su precio, que se mueve a su aire.
    struct Feria {
        ahora: AtomicU64,
        /// De cuántas horas fue cada petición de velas.
        pedidas: Mutex<Vec<usize>>,
        roto: Option<usize>,
    }

    fn precio(i: usize, t: u64) -> f64 {
        let h = (t / HORA_MS) as f64;
        let x = 0.01 * (h * 0.9).sin() + 0.004 * ((h * (1.1 + 0.37 * i as f64)).sin());
        100.0 * (1.0 + i as f64) * x.exp()
    }

    impl Bolsa for Feria {
        fn ahora(&self) -> u64 {
            self.ahora.load(Ordering::Relaxed)
        }
        async fn datos(&self, dato: Dato<'_>) -> Resultado<Value> {
            Ok(match dato {
                Dato::CatalogoReal => info(),
                Dato::Libros => (0..TODOS)
                    .map(|i| {
                        let p = precio(i, corte_cada(HORA_MS, self.ahora()));
                        // El tres vale otra cosa en Testnet
                        let p = if i == 3 { p * 1.2 } else { p };
                        json!({"symbol": format!("C{i:02}USDT"), "bidPrice": p * 0.9999, "askPrice": p * 1.0001})
                    })
                    .collect(),
                Dato::Velas {
                    simbolo, desde, n, ..
                } => {
                    self.pedidas.lock().unwrap().push(n);
                    let i: usize = simbolo[1..3].parse().unwrap();
                    let desvia = if self.roto == Some(i) { 1 } else { 0 };
                    (0..n as u64)
                        .map(|k| {
                            let t = desde + k * HORA_MS;
                            json!([t + desvia, 0, 0, 0, precio(i, t), 0, 0, 1e6])
                        })
                        .collect()
                }
                _ => return Err("no se pide".into()),
            })
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            Err("sin cuenta".into())
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Err("sin cuenta".into())
        }
        async fn reservada(&self) -> Resultado<()> {
            Err("sin cuenta".into())
        }
        async fn orden(&self, _: &Pedido) -> Resultado<Respuesta> {
            Err("sin cuenta".into())
        }
    }

    fn feria(roto: Option<usize>) -> Feria {
        Feria {
            ahora: AtomicU64::new(T + 20_000),
            pedidas: Mutex::default(),
            roto,
        }
    }

    #[test]
    fn cada_catalogo_con_sus_contratos() {
        let suyos = catalogo(&info()).unwrap();
        assert_eq!(suyos.len(), TODOS);
        assert!(suyos.keys().all(|s| s < &"C20USDT".to_string()));
        // La cartera de monedas no los ve, y al separar la cuenta cuentan también los que ya no cotizan
        assert_eq!(
            super::super::catalogo(&info()).unwrap_err(),
            "catálogo vacío"
        );
        assert_eq!(contratos(&info()).unwrap().len(), TODOS + 2);
    }

    #[tokio::test]
    async fn con_la_bolsa_cerrada_pesa_y_solo_pide_lo_nuevo() {
        let b = feria(None);
        // En Testnet cotiza la mitad
        let mut reglas = catalogo(&info()).unwrap();
        reglas.retain(|s, _| s[1..3].parse::<usize>().unwrap() < 10);
        let mut memoria = Mapa::new();
        let hora = |b: &Feria| corte_cada(HORA_MS, b.ahora());
        let o = calcular(&b, &reglas, hora(&b), &mut memoria).await.unwrap();
        assert_eq!(*b.pedidas.lock().unwrap(), [HORAS; TODOS]);
        // Los diez, menos el que en Testnet vale otra cosa
        assert_eq!(o.pesos.len(), 9);
        assert!(o.pesos.keys().all(|s| reglas.contains_key(s)) && !o.pesos.contains_key("C03USDT"));
        assert!(o.pesos.values().any(|p| p.0 > 0.0) && o.pesos.values().any(|p| p.0 < 0.0));
        assert_eq!(o.costes.len(), 9);

        b.ahora.fetch_add(HORA_MS, Ordering::Relaxed);
        b.pedidas.lock().unwrap().clear();
        let sigue = calcular(&b, &reglas, hora(&b), &mut memoria).await.unwrap();
        assert_eq!(*b.pedidas.lock().unwrap(), [1; TODOS]);
        // Lo mismo que si lo pidiera todo de nuevo
        let nueva = calcular(&b, &reglas, hora(&b), &mut Mapa::new())
            .await
            .unwrap();
        assert_eq!(sigue.pesos, nueva.pesos);

        // Abierta la bolsa no se quiere ninguno ni se pide nada
        b.ahora.store(T + 48 * HORA_MS, Ordering::Relaxed);
        b.pedidas.lock().unwrap().clear();
        let o = calcular(&b, &reglas, hora(&b), &mut memoria).await.unwrap();
        assert!(o.bolsa && o.pesos.is_empty() && memoria.is_empty());
        assert!(b.pedidas.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn uno_roto_se_queda_fuera() {
        let b = feria(Some(4));
        let reglas = catalogo(&info()).unwrap();
        let mut memoria = Mapa::new();
        let ultima = corte_cada(HORA_MS, b.ahora());
        let o = calcular(&b, &reglas, ultima, &mut memoria).await.unwrap();
        assert!(!o.pesos.contains_key("C04USDT") && o.pesos.len() == TODOS - 2);
    }
}
