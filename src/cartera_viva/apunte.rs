//! Lo que costó cada reparto. Con una línea de `detalle.jsonl` por cada cuatro horas, `vigia_cartera` separa lo que
//! prometía el objetivo de lo que ganó la cuenta: comisiones, peor precio y lo que no se llegó a poner. No decide nada:
//! si algo no llega, ese reparto se queda sin línea.
use super::{contrato, corte, filas, numero, Bolsa, Dato, Mapa, Objetivo, Resultado, HORA_MS};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

/// Lo que cabe en una respuesta de `userTrades`.
const TRATOS: usize = 1000;
/// Lo que se espera entre dos monedas mientras se opera. Cada una pesa cinco: con cien seguidas, el libro se quedaría sin
/// turno justo cuando se abre el reparto.
pub(super) const PAUSA: Duration = Duration::from_secs(2);

/// En qué moneda está el precio de un trato: la del contrato en el que se hizo.
fn activo(t: &Value) -> &'static str {
    match t["symbol"].as_str() {
        Some(s) if s.ends_with("USDC") => "USDC",
        _ => "USDT",
    }
}

/// De la primera lectura de la cuenta de un reparto a la primera del siguiente.
#[derive(Clone, Default)]
pub(super) struct Tramo {
    /// La vela con la que se decidió, por su apertura.
    vela: u64,
    inicio: u64,
    /// Las que hacen falta para valorarlo, y las que pudieron comprarse o venderse.
    monedas: BTreeSet<String>,
    pedidas: BTreeSet<String>,
}

impl Tramo {
    pub(super) fn nuevo(ahora: u64, en_camino: impl Iterator<Item = String>) -> Self {
        Self {
            vela: corte(ahora),
            inicio: ahora,
            monedas: BTreeSet::new(),
            pedidas: en_camino.collect(),
        }
    }

    pub(super) fn vencido(&self, ahora: u64) -> bool {
        self.vela != corte(ahora)
    }

    pub(super) fn mira(&mut self, o: &Objetivo) {
        self.monedas.extend(o.pesos.keys().cloned());
    }

    pub(super) fn pide(&mut self, s: &str) {
        self.pedidas.insert(s.to_owned());
    }

    /// Pregunta los precios y lo que se ejecutó, y lo añade al archivo.
    pub(super) async fn apuntar<B: Bolsa>(
        self,
        b: Arc<B>,
        fin: u64,
        posiciones: Mapa<f64>,
        ruta: PathBuf,
        pausa: Duration,
    ) -> Resultado<()> {
        if self.pedidas.is_empty() && posiciones.is_empty() {
            return Ok(());
        }
        let linea = self.linea(b.as_ref(), fin, &posiciones, pausa);
        let linea = (tokio::time::timeout(Duration::from_secs(1800), linea).await)
            .map_err(|_| "tarda más de media hora")??;
        let escribe = move || {
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(ruta)?;
            f.write_all(linea.as_bytes())
        };
        (tokio::task::spawn_blocking(escribe).await)
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())
    }

    async fn linea<B: Bolsa>(
        &self,
        b: &B,
        fin: u64,
        posiciones: &Mapa<f64>,
        pausa: Duration,
    ) -> Resultado<String> {
        let mut todos = Vec::new();
        for s in &self.pedidas {
            let tratos = b.tratos(s, self.inicio, fin - 1).await?;
            if filas(&tratos)?.len() >= TRATOS {
                return Err(format!("{s}: más tratos de los que caben en una respuesta"));
            }
            todos.push((s, tratos));
            tokio::time::sleep(pausa).await;
        }
        // El precio o la comisión pueden venir en otra moneda, y entonces hace falta su cambio
        let cobra = (todos.iter())
            .flat_map(|(_, t)| filas(t).unwrap_or_default())
            .flat_map(|t| [t["commissionAsset"].as_str(), Some(activo(t))])
            .filter_map(|a| a.filter(|a| *a != "USDT").map(|a| format!("{a}USDT")));
        let monedas: BTreeSet<_> = (self.monedas.iter())
            .chain(&self.pedidas)
            .chain(posiciones.keys())
            .cloned()
            .chain(cobra)
            .collect();
        let desde = self.vela;
        // La que decidió y las que han cerrado desde entonces
        let n = (fin / HORA_MS).saturating_sub(desde / HORA_MS).max(1) as usize;
        let mut precios = Mapa::new();
        for s in monedas {
            // El gemelo sigue el precio de su moneda, y con su nombre no hay velas
            let de = contrato::moneda_de(&s);
            let velas = b
                .datos(Dato::Velas {
                    simbolo: de.as_ref().unwrap_or(&s),
                    desde,
                    n,
                    prima: false,
                })
                .await?;
            // Una moneda retirada a mitad no tiene la última: se queda sin precio
            if let Some((a, z)) = filas(&velas)?.first().zip(filas(&velas)?.get(n - 1)) {
                let par = [numero(&a[4])?, numero(&z[4])?];
                precios.insert(s, par);
            }
        }
        let mut ejecuciones = Vec::new();
        for (s, tratos) in &todos {
            // Por lado, y por si esperaba o cruzó: cantidad, importe y comisión
            let mut sumas = BTreeMap::<(bool, bool), [f64; 3]>::new();
            for t in filas(tratos)? {
                let (compra, espera) = match (t["side"].as_str(), t["maker"].as_bool()) {
                    (Some("BUY"), Some(m)) => (true, m),
                    (Some("SELL"), Some(m)) => (false, m),
                    _ => return Err(format!("{s}: trato ilegible")),
                };
                let cambio = |a: Option<&str>| match a {
                    Some("USDT") => 1.0,
                    Some(a) => precios.get(&format!("{a}USDT")).map_or(f64::NAN, |p| p[0]),
                    None => f64::NAN,
                };
                let (q, precio) = (
                    numero(&t["qty"])?,
                    numero(&t["price"])? * cambio(Some(activo(t))),
                );
                let suma = sumas.entry((compra, espera)).or_default();
                suma[0] += q;
                suma[1] += q * precio;
                // La documentación la enseña negativa y la bolsa la manda positiva: aquí siempre es un gasto
                suma[2] += numero(&t["commission"])?.abs() * cambio(t["commissionAsset"].as_str());
            }
            for ((compra, espera), [q, importe, comision]) in sumas {
                if !(q > 0.0 && (importe + comision).is_finite()) {
                    return Err(format!(
                        "{s}: trato sin cantidad, o en una moneda sin cambio"
                    ));
                }
                ejecuciones.push(json!({
                    "moneda": s, "cantidad": if compra { q } else { -q }, "precio": importe / q,
                    "comision": comision, "espera": espera,
                }));
            }
        }
        let linea = json!({
            "corte_ms": desde + HORA_MS, "precios": precios,
            "hechos": {
                "inicio_ms": self.inicio, "fin_ms": fin,
                "posiciones_fin": posiciones, "ejecuciones": ejecuciones,
            }
        });
        Ok(format!("{linea}\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Abiertas, Cuenta, Pedido, Respuesta, PERIODO};
    use super::*;
    use serde_json::Value;

    const T: u64 = 1_704_067_200_000; // 2024-01-01 00:00 UTC

    /// A sube de 100 a 110 y B baja de 50 a 45, un paso por hora. X se retira antes de acabar.
    struct Feria;

    impl Bolsa for Feria {
        fn ahora(&self) -> u64 {
            T
        }
        async fn datos(&self, d: Dato<'_>) -> Resultado<Value> {
            let Dato::Velas {
                simbolo, desde, n, ..
            } = d
            else {
                return Err("sólo velas".into());
            };
            assert_eq!(
                (desde, n),
                (T - HORA_MS, 5),
                "de la vela que decide a la última"
            );
            if simbolo.contains('~') {
                return Err("HTTP 400".into());
            }
            let (cierre, paso, hay) = match simbolo {
                "A" => (100.0, 2.5, n),
                "B" => (50.0, -1.25, n),
                "BNBUSDT" => (600.0, 0.0, n),
                "USDCUSDT" => (1.002, 0.0, n),
                _ => (1.0, 0.0, 2),
            };
            let vela =
                |k: usize| json!([0, "0", "0", "0", format!("{}", cierre + paso * k as f64)]);
            Ok((0..hay).map(vela).collect())
        }
        async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
            Err("no se pregunta".into())
        }
        async fn abiertas(&self) -> Resultado<Abiertas> {
            Err("no se pregunta".into())
        }
        async fn reservada(&self) -> Resultado<()> {
            Err("no se pregunta".into())
        }
        async fn orden(&self, _: &Pedido) -> Resultado<Respuesta> {
            Err("no se pide nada".into())
        }
        async fn tratos(&self, s: &str, desde: u64, hasta: u64) -> Resultado<Value> {
            assert_eq!((desde, hasta), (T, T + PERIODO - 1));
            let trato = |lado: &str, espera: bool, q: &str, p: &str, c: &str| json!({"side": lado, "maker": espera, "qty": q, "price": p, "commission": c, "commissionAsset": "USDT"});
            Ok(match s {
                "A" => json!([
                    trato("BUY", true, "1", "101.5", "0.05"),
                    trato("BUY", true, "2", "100.75", "0.25")
                ]),
                "B" => json!([trato("SELL", false, "4", "49.5", "-0.2")]),
                _ => json!([]),
            })
        }
    }

    fn tramo() -> Tramo {
        let mut t = Tramo::nuevo(T, ["X".to_owned()].into_iter());
        t.pide("A");
        t.pide("B");
        t
    }

    /// La misma línea que lee la prueba de `vigia_cartera`: si una de las dos cambia, la otra lo dice.
    #[tokio::test]
    async fn la_linea_es_la_que_entiende_el_vigia() {
        let q = Mapa::from([("A".to_owned(), 3.0), ("B".to_owned(), -4.0)]);
        let linea = tramo()
            .linea(&Feria, T + PERIODO, &q, Duration::ZERO)
            .await
            .unwrap();
        let lee = |x: &str| serde_json::from_str::<Value>(x).unwrap();
        assert_eq!(lee(&linea), lee(include_str!("detalle_ejemplo.jsonl")));
    }

    /// El caso que debe fallar: con una pareja en la cuenta no hay velas con el nombre del gemelo, y se pierde la línea.
    #[tokio::test]
    async fn el_gemelo_se_valora_con_el_precio_de_su_moneda() {
        let mut t = tramo();
        t.pide("BNB~USDT");
        let q = Mapa::from([("BNB~USDT".to_owned(), -1.0)]);
        let linea = t.linea(&Feria, T + PERIODO, &q, Duration::ZERO).await;
        let v: Value = serde_json::from_str(&linea.unwrap()).unwrap();
        assert_eq!(v["precios"]["BNB~USDT"], json!([600.0, 600.0]));
    }

    #[test]
    fn un_reparto_dura_hasta_la_siguiente_decision() {
        let t = tramo();
        assert!(!t.vencido(T + PERIODO - 1) && t.vencido(T + PERIODO));
        assert!(
            t.vencido(T - 1),
            "un reloj que retrocede no alarga el reparto"
        );
    }

    /// El caso que debe fallar: una comisión cobrada en una moneda sin precio no se cuenta como dólares. Y un trato
    /// en el contrato en USDC se pasa a USDT, aunque la comisión salga de otra moneda.
    #[tokio::test]
    async fn una_comision_en_otra_moneda_no_se_toma_por_dolares() {
        struct Otra(&'static str, &'static str);
        impl Bolsa for Otra {
            fn ahora(&self) -> u64 {
                T
            }
            async fn datos(&self, d: Dato<'_>) -> Resultado<Value> {
                Feria.datos(d).await
            }
            async fn cuenta(&self, _: bool) -> Resultado<Cuenta> {
                Feria.cuenta(true).await
            }
            async fn abiertas(&self) -> Resultado<Abiertas> {
                Feria.abiertas().await
            }
            async fn reservada(&self) -> Resultado<()> {
                Feria.reservada().await
            }
            async fn orden(&self, p: &Pedido) -> Resultado<Respuesta> {
                Feria.orden(p).await
            }
            async fn tratos(&self, _: &str, _: u64, _: u64) -> Resultado<Value> {
                Ok(
                    json!([{"side": "BUY", "maker": true, "qty": "1", "price": "10", "commission": "0.01", "symbol": self.0, "commissionAsset": self.1}]),
                )
            }
        }
        let t = Tramo::nuevo(T, ["A".to_owned()].into_iter());
        for (contrato, cobra, sale) in [
            ("AUSDT", "USDT", Some((10.0, 0.01))),
            ("AUSDT", "BNB", Some((10.0, 6.0))),
            ("AUSDT", "ETH", None),
            ("AUSDC", "USDC", Some((10.0 * 1.002, 0.01 * 1.002))),
            ("AUSDC", "BNB", Some((10.0 * 1.002, 6.0))),
        ] {
            let linea = t
                .linea(
                    &Otra(contrato, cobra),
                    T + PERIODO,
                    &Mapa::new(),
                    Duration::ZERO,
                )
                .await;
            let visto = linea.ok().and_then(|l| {
                let v: Value = serde_json::from_str(&l).unwrap();
                let e = &v["hechos"]["ejecuciones"][0];
                e["precio"].as_f64().zip(e["comision"].as_f64())
            });
            assert_eq!(visto, sale, "{contrato} {cobra}");
        }
    }
}
