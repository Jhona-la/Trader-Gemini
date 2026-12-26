//! Las velas de cuatro horas de Upbit y Coinbase que miran los modelos: datos públicos, sin clave ni cuenta. Si una
//! plaza no contesta, esa medida vale cero, como en la moneda que no cotiza allí. La cartera no se para por esto.
use super::*;
use strategy_core::cartera_seis::VELAS;
use strategy_core::plazas::{coinbase, se_mira, upbit};

/// Una petición a la vez en cada plaza, y por debajo de las diez por segundo que admiten.
const TURNO: Duration = Duration::from_millis(150);
/// Lo que se la deja en paz cuando dice basta, o más si ella pide más, hasta un día.
const CASTIGO: Duration = Duration::from_secs(600);
const UN_DIA: Duration = Duration::from_secs(86_400);
/// Se las pregunta mientras contesta Binance. Cuando Binance acaba, sólo se las espera esto: lo que no llegue se pide
/// en el siguiente reparto.
pub(super) const PACIENCIA: Duration = Duration::from_secs(30);
/// Velas por petición, las que admite cada una: de cuatro horas en Upbit y de una hora en Coinbase.
const PAGINA_UPBIT: u64 = 200;
const PAGINA_COINBASE: u64 = 296 * HORA_MS;
pub(super) const NOMBRES: [&str; PLAZAS] = ["Upbit", "Coinbase"];
const DIRECCION: [&str; PLAZAS] = [
    "https://api.upbit.com/v1",
    "https://api.exchange.coinbase.com",
];

fn castigo(pide: Option<&str>) -> Duration {
    let pide = pide.and_then(|s| s.trim().parse().ok());
    pide.map_or(CASTIGO, Duration::from_secs)
        .clamp(CASTIGO, UN_DIA)
}

struct Cola {
    proxima: Instant,
    /// Lo que cotiza allí, y cuándo se preguntó.
    mercados: Option<(Instant, BTreeSet<String>)>,
}

/// Cada plaza con su cola.
pub(super) struct Plazas {
    cliente: Arc<reqwest::Client>,
    colas: [tokio::sync::Mutex<Cola>; PLAZAS],
}

impl Plazas {
    pub(super) fn nuevas(cliente: Arc<reqwest::Client>) -> Self {
        let cola = || Cola {
            proxima: Instant::now(),
            mercados: None,
        };
        Self {
            cliente,
            colas: std::array::from_fn(|_| tokio::sync::Mutex::new(cola())),
        }
    }

    async fn pide(&self, cola: &mut Cola, plaza: usize, ruta: &str) -> Resultado<Value> {
        let falta = cola.proxima.saturating_duration_since(Instant::now());
        if falta > TURNO {
            return Err("en descanso".into());
        }
        tokio::time::sleep(falta).await;
        cola.proxima = Instant::now() + TURNO;
        let r = (self.cliente.get(format!("{}{ruta}", DIRECCION[plaza])))
            .header("User-Agent", "trader-gemini")
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(|e| e.without_url().to_string())?;
        let estado = r.status().as_u16();
        if matches!(estado, 403 | 418 | 429) {
            let pide = r.headers().get("Retry-After");
            cola.proxima = Instant::now() + castigo(pide.and_then(|h| h.to_str().ok()));
        }
        if estado != 200 {
            return Err(format!("HTTP {estado}"));
        }
        r.json().await.map_err(|e| e.without_url().to_string())
    }

    /// Las velas de `simbolo` que cierran después de `desde` y no más tarde de `hasta`. Vacío si no cotiza allí.
    pub(super) async fn velas(
        &self,
        plaza: usize,
        simbolo: &str,
        desde: u64,
        hasta: u64,
    ) -> Resultado<Velas> {
        let Some((mercado, veces)) = [upbit, coinbase][plaza](simbolo) else {
            return Ok(Velas::new());
        };
        let mut cola = self.colas[plaza].lock().await;
        let vieja = |(t, _): &(Instant, _)| t.elapsed() > UN_DIA;
        if cola.mercados.as_ref().is_none_or(vieja) {
            let lista = self
                .pide(&mut cola, plaza, ["/market/all", "/products"][plaza])
                .await?;
            cola.mercados = Some((Instant::now(), mercados(plaza, &lista)?));
        }
        if !cola
            .mercados
            .as_ref()
            .is_some_and(|(_, m)| m.contains(&mercado))
        {
            return Ok(Velas::new());
        }
        let mut velas = Velas::new();
        for ruta in rutas(plaza, &mercado, desde, hasta) {
            let datos = self.pide(&mut cola, plaza, &ruta).await?;
            velas.extend(lee(plaza, &datos)?);
        }
        Ok(ordena(plaza, velas, veces, desde, hasta))
    }
}

/// Hora de cierre, en milisegundos, y su vela.
pub(super) type Velas = Vec<(u64, Vela)>;

fn mercados(plaza: usize, lista: &Value) -> Resultado<BTreeSet<String>> {
    let clave = ["market", "id"][plaza];
    // Coinbase deja en la lista las que retiró
    let m: BTreeSet<_> = (filas(lista)?.iter())
        .filter(|x| x["status"].as_str().is_none_or(|s| s == "online"))
        .filter_map(|x| x[clave].as_str().map(String::from))
        .collect();
    if m.len() < 100 {
        return Err("lista de mercados incompleta".into());
    }
    Ok(m)
}

fn fecha(ms: u64) -> String {
    chrono::DateTime::from_timestamp_millis(ms as i64)
        .unwrap_or_default()
        .format("%Y-%m-%dT%H:%M:%SZ")
        .to_string()
}

fn rutas(plaza: usize, mercado: &str, desde: u64, hasta: u64) -> Vec<String> {
    if plaza == 0 {
        // «to» no se incluye
        let n = hasta.saturating_sub(desde) / PERIODO;
        return (0..n)
            .step_by(PAGINA_UPBIT as usize)
            .map(|i| {
                let (hasta, n) = (fecha(hasta - i * PERIODO), (n - i).min(PAGINA_UPBIT));
                format!("/candles/minutes/240?market={mercado}&to={hasta}&count={n}")
            })
            .collect();
    }
    (desde..hasta)
        .step_by(PAGINA_COINBASE as usize)
        .map(|a| (a, (a + PAGINA_COINBASE).min(hasta)))
        .map(|(a, b)| {
            let (a, b) = (fecha(a), fecha(b - 1000));
            format!("/products/{mercado}/candles?granularity=3600&start={a}&end={b}")
        })
        .collect()
}

/// Apertura, cierre y volumen en la moneda de la plaza, tal como vienen.
fn lee(plaza: usize, datos: &Value) -> Resultado<Velas> {
    (filas(datos)?.iter())
        .map(|x| {
            let (t, precio, volumen) = if plaza == 0 {
                let t = x["candle_date_time_utc"].as_str().ok_or("vela sin hora")?;
                let t = chrono::NaiveDateTime::parse_from_str(t, "%Y-%m-%dT%H:%M:%S")
                    .map_err(|e| e.to_string())?;
                let t = u64::try_from(t.and_utc().timestamp_millis()).map_err(|e| e.to_string())?;
                (
                    t,
                    x["trade_price"].as_f64(),
                    x["candle_acc_trade_price"].as_f64(),
                )
            } else {
                let t = x[0].as_u64().ok_or("vela sin hora")? * 1000;
                let precio = x[4].as_f64();
                (t, precio, x[5].as_f64().zip(precio).map(|(v, p)| v * p))
            };
            match (precio, volumen) {
                (Some(p), Some(v)) if p > 0.0 && p.is_finite() && v >= 0.0 && v.is_finite() => {
                    Ok((t, [p, v]))
                }
                _ => Err("vela sin precio o sin volumen".into()),
            }
        })
        .collect()
}

/// Junta las de una hora de cuatro en cuatro y deja las que ya cerraron y se pueden mirar, cada una con su hora de
/// cierre.
fn ordena(plaza: usize, mut velas: Velas, veces: f64, desde: u64, hasta: u64) -> Velas {
    velas.sort_by_key(|v| v.0);
    velas.dedup_by_key(|v| v.0);
    let dura = [PERIODO, HORA_MS][plaza];
    let mut juntas = BTreeMap::<u64, Vela>::new();
    for (t, [p, v]) in velas {
        let cierra = t / PERIODO * PERIODO + PERIODO;
        // Una que no empieza a su hora caería en el bloque de antes, que aún no la había visto
        let cerrada = t.is_multiple_of(dura) && t >= desde && t + dura <= hasta && cierra <= hasta;
        if cerrada && se_mira(plaza, cierra / 1000) {
            let j = juntas.entry(cierra).or_insert([0.0; 2]);
            *j = [p * veces, j[1] + v];
        }
    }
    juntas.into_iter().collect()
}

/// Lo que se guarda de una moneda en una plaza: lo que ha llegado y, en fila, lo que miran los modelos.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct DeFuera {
    /// Cuándo falló, si la última vez no contestó bien. Van al final, y delante la que lleva más sin preguntarse: cinco
    /// fallos seguidos callan a la plaza, y siempre las mismas cinco no dejarían pasar a las demás.
    #[serde(skip)]
    pub(super) fallo: Option<Instant>,
    llegadas: BTreeMap<u64, Vela>,
    #[serde(skip)]
    pub(super) fila: Vec<Vela>,
}

impl DeFuera {
    /// Desde dónde hay que pedir para decidir en `corte`. La última se vuelve a pedir: pudo llegar a medias.
    pub(super) fn desde(&self, corte: u64) -> u64 {
        let todo = corte - VELAS as u64 * PERIODO;
        (self.llegadas.keys().next_back()).map_or(todo, |t| (t - PERIODO).max(todo))
    }

    pub(super) fn pon(&mut self, velas: Velas) {
        self.llegadas.extend(velas);
    }

    /// La fila acaba siempre en `corte`: donde no ha llegado nada hay un hueco.
    pub(super) fn al_dia(&mut self, corte: u64) {
        let primera = corte - (VELAS as u64 - 1) * PERIODO;
        self.llegadas.retain(|t, _| *t >= primera);
        self.fila = if self.llegadas.is_empty() {
            Vec::new()
        } else {
            (0..VELAS as u64)
                .map(|k| {
                    self.llegadas
                        .get(&(primera + k * PERIODO))
                        .copied()
                        .unwrap_or([f64::NAN; 2])
                })
                .collect()
        };
    }
}

/// Lo que hay que pedir a una plaza y desde cuándo. Si la vez anterior no dio tiempo a todas, primero las atrasadas, y al
/// final las que fallaron.
pub(super) fn faltan(
    nombres: &[String],
    plaza: usize,
    corte: u64,
    cache: &Mapa<Historia>,
) -> Vec<(String, u64)> {
    let nada = DeFuera::default();
    let de = |s: &String| cache.get(s).map_or(&nada, |h| &h.fuera[plaza]);
    let mut v: Vec<_> = nombres.iter().map(|s| (s, de(s))).collect();
    v.sort_by_key(|(_, d)| (d.fallo, d.desde(corte)));
    v.into_iter()
        .map(|(s, d)| (s.clone(), d.desde(corte)))
        .collect()
}

/// Lo que cabe en cada petición. En Upbit, lo último primero: con esa página ya se puede decidir.
fn trozos(plaza: usize, desde: u64, hasta: u64) -> Vec<(u64, u64)> {
    let cabe = [PAGINA_UPBIT * PERIODO, PAGINA_COINBASE][plaza];
    let (mut v, mut a, mut z) = (Vec::new(), desde, hasta);
    while a < z {
        if plaza == 0 {
            let corta = z.saturating_sub(cabe).max(a);
            v.push((corta, z));
            z = corta;
        } else {
            let corta = (a + cabe).min(z);
            v.push((a, corta));
            a = corta;
        }
    }
    v
}

/// Una moneda, lo que ha llegado de ella y cuándo falló, si falló.
pub(super) type Llegada = (String, Velas, Option<Instant>);

/// Pide las velas de una plaza para estas monedas y las va dejando en `hay` página a página, por si se la corta a medias.
pub(super) async fn trae(
    b: &impl Bolsa,
    plaza: usize,
    faltan: Vec<(String, u64)>,
    corte: u64,
    hay: &mut Vec<Llegada>,
) {
    let mut fallos = 0;
    for (s, desde) in faltan {
        if fallos >= 5 {
            break;
        }
        hay.push((s, Velas::new(), None));
        let (s, velas, fallo) = hay.last_mut().expect("recién puesta");
        for (a, z) in trozos(plaza, desde, corte) {
            match b.fuera(plaza, s, a, z).await {
                Ok(v) => velas.extend(v),
                Err(e) => {
                    *fallo = Some(Instant::now());
                    eprintln!("{} {s}: {e}", NOMBRES[plaza]);
                    break;
                }
            }
        }
        fallos = if fallo.is_some() { fallos + 1 } else { 0 };
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;

    /// 20 de diciembre de 2026 a las 00:00 UTC, hora de decidir.
    const T: u64 = 1_797_724_800_000;

    #[test]
    fn se_espera_lo_que_pida_la_plaza_entre_diez_minutos_y_un_dia() {
        let mucho = u64::MAX.to_string();
        for (pide, s) in [
            (None, 600),
            (Some("5"), 600),
            (Some(" 3600 "), 3600),
            (Some(mucho.as_str()), 86_400),
            (Some("Sun, 20 Dec 2026 01:00:00 GMT"), 600),
        ] {
            assert_eq!(castigo(pide).as_secs(), s, "{pide:?}");
        }
    }

    #[test]
    fn los_trozos_cubren_lo_pedido_sin_repetir_ni_saltar() {
        let desde = T - VELAS as u64 * PERIODO;
        for plaza in 0..PLAZAS {
            let mut v = trozos(plaza, desde, T);
            // Uno por petición, y en Upbit primero el que acaba ahora
            assert!(v.iter().all(|&(a, z)| rutas(plaza, "X", a, z).len() == 1));
            assert_eq!(v[0].1 == T, plaza == 0);
            v.sort();
            assert_eq!((v[0].0, v[v.len() - 1].1), (desde, T));
            assert!(v.windows(2).all(|p| p[0].1 == p[1].0));
        }
        assert!(trozos(0, T, T).is_empty() && trozos(1, T, T).is_empty());
    }

    #[test]
    fn upbit_da_la_que_cerro_y_no_la_que_esta_abierta() {
        let vela = |hora: &str, p: f64, v: f64| {
            json!({"market": "KRW-PEPE", "candle_date_time_utc": hora, "candle_date_time_kst": "x",
                "opening_price": 1, "trade_price": p, "candle_acc_trade_price": v})
        };
        // la más nueva, primero
        let datos = json!([
            vela("2026-12-20T00:00:00", 9.0, 9.0),
            vela("2026-12-19T20:00:00", 0.006, 5e9),
            vela("2026-12-19T16:00:00", 0.005, 4e9),
            vela("2026-12-19T12:00:00", 0.004, 3e9),
        ]);
        let v = ordena(0, lee(0, &datos).unwrap(), 1000.0, T - 2 * PERIODO, T);
        assert_eq!(v, [(T - PERIODO, [5.0, 4e9]), (T, [6.0, 5e9])]);
        assert!(lee(0, &json!([{"candle_date_time_utc": "2026-12-19T12:00:00"}])).is_err());
        assert!(lee(0, &json!({"error": "x"})).is_err());
    }

    #[test]
    fn coinbase_junta_las_horas_de_cuatro_en_cuatro() {
        let h = |atras: u64, c: f64, v: f64| json!([(T - atras * HORA_MS) / 1000, 0, 0, 0, c, v]);
        // falta la hora de en medio; la de ahora mismo está abierta
        let datos = json!([
            h(0, 99.0, 9.0),
            h(1, 12.0, 1.0),
            h(2, 11.0, 2.0),
            h(4, 10.0, 3.0),
            h(5, 8.0, 1.0)
        ]);
        let v = ordena(1, lee(1, &datos).unwrap(), 1.0, T - 2 * PERIODO, T);
        assert_eq!(
            v,
            [(T - PERIODO, [8.0, 8.0]), (T, [12.0, 12.0 + 22.0 + 30.0])]
        );
    }

    #[test]
    fn una_vela_que_no_empieza_a_su_hora_no_se_mira() {
        let tarde = |p: usize, x| ordena(p, vec![(T + x, [7.0, 1.0])], 1.0, T, T + 2 * PERIODO);
        assert!(tarde(0, HORA_MS).is_empty() && tarde(1, 1).is_empty());
        assert_eq!(tarde(0, 0).len(), 1);
    }

    #[test]
    fn las_retiradas_de_coinbase_no_se_piden() {
        let mut m: Vec<_> = (0..100)
            .map(|i| json!({"id": format!("X{i}-USD"), "status": "online"}))
            .collect();
        m.push(json!({"id": "VIEJA-USD", "status": "delisted"}));
        assert!(!mercados(1, &json!(m)).unwrap().contains("VIEJA-USD"));
        assert!(mercados(1, &json!(m[1..])).is_err(), "le falta una");
    }

    /// El caso que debe fallar: el lunes a las 00:00 Coinbase puede traer lo de toda la semana.
    #[test]
    fn el_primer_bloque_del_lunes_no_se_mira_en_coinbase() {
        let lunes = T + 24 * HORA_MS;
        let velas = vec![(lunes, [7.0, 1e9]), (lunes + PERIODO, [5.0, 10.0])];
        let hasta = lunes + 2 * PERIODO;
        let queda = ordena(1, velas.clone(), 1.0, T, hasta);
        assert_eq!(queda, [(hasta, [5.0, 10.0])]);
        assert_eq!(ordena(0, velas, 1.0, T, hasta).len(), 2);
    }

    /// Todas las horas se piden una vez, y ninguna que no haya cerrado.
    #[test]
    fn las_paginas_cubren_todo_y_no_pasan_de_lo_que_admite_cada_una() {
        let primera = DeFuera::default().desde(T);
        assert_eq!(primera, T - VELAS as u64 * PERIODO);
        assert_eq!(
            rutas(0, "KRW-BTC", primera, T),
            [
                "/candles/minutes/240?market=KRW-BTC&to=2026-12-20T00:00:00Z&count=200",
                "/candles/minutes/240?market=KRW-BTC&to=2026-11-16T16:00:00Z&count=2"
            ]
        );
        let r = rutas(1, "BTC-USD", primera, T);
        assert_eq!(r.len(), 3);
        assert!(r[0].contains(&format!("start={}", fecha(primera))));
        assert!(r[2].ends_with("&end=2026-12-19T23:59:59Z"));
        for (a, b) in r.iter().zip(&r[1..]) {
            let corta = |s: &str, c: &str| s.split(c).nth(1).unwrap()[..13].to_owned();
            // la que sigue empieza en la hora siguiente a la última de la anterior
            assert!(corta(a, "end=") < corta(b, "start="));
        }
        // después sólo se piden la nueva y la anterior, que pudo llegar a medias
        let mut d = DeFuera::default();
        d.pon(vec![(T - PERIODO, [1.0, 1.0])]);
        assert_eq!(d.desde(T), T - 2 * PERIODO);
        assert!(rutas(0, "KRW-BTC", d.desde(T), T)[0].ends_with("count=2"));
        assert_eq!(rutas(1, "BTC-USD", d.desde(T), T).len(), 1);
    }

    #[test]
    fn la_fila_acaba_siempre_ahora_y_lo_que_falta_es_un_hueco() {
        let mut d = DeFuera::default();
        d.al_dia(T);
        assert!(d.fila.is_empty(), "no cotiza allí");
        d.pon(vec![
            (T - 3 * PERIODO, [1.0, 5.0]),
            (T - PERIODO, [2.0, 6.0]),
            (T - 900 * PERIODO, [7.0; 2]),
        ]);
        d.al_dia(T);
        assert_eq!(d.fila.len(), VELAS);
        assert_eq!(d.fila[VELAS - 4], [1.0, 5.0]);
        assert_eq!(d.fila[VELAS - 2], [2.0, 6.0]);
        assert!(d.fila[VELAS - 1][0].is_nan() && d.fila[VELAS - 3][0].is_nan());
        assert_eq!(d.llegadas.len(), 2, "la vieja se tira");
        // la que llegó a medias se corrige
        d.pon(vec![(T - PERIODO, [2.5, 9.0]), (T, [3.0, 1.0])]);
        d.al_dia(T);
        assert_eq!(d.fila[VELAS - 2..], [[2.5, 9.0], [3.0, 1.0]]);
    }

    /// Contra las plazas de verdad. cargo test --lib cartera_viva::fuera -- --ignored --nocapture
    #[ignore = "necesita internet"]
    #[tokio::test]
    async fn de_verdad() {
        let ahora = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        let corte = ahora.as_millis() as u64 / PERIODO * PERIODO;
        let plazas = Plazas::nuevas(data_pipeline::http_cliente::cliente_compartido().unwrap());
        for (p, nombre) in NOMBRES.iter().enumerate() {
            let t = Instant::now();
            for s in ["BTCUSDT", "1000PEPEUSDT", "CELOUSDT", "NOEXISTEUSDT"] {
                let desde = DeFuera::default().desde(corte);
                let v = plazas.velas(p, s, desde, corte).await.unwrap();
                let bien = |v: &Velas| {
                    v.windows(2).all(|w| w[0].0 < w[1].0) && v.iter().all(|x| x.0 % PERIODO == 0)
                };
                let ultima = |x: &(u64, Vela)| x.0 == corte || !se_mira(p, corte / 1000);
                assert!(
                    bien(&v) && v.last().is_none_or(ultima),
                    "{s} {:?}",
                    v.last()
                );
                println!("{nombre} {s}: {} velas, la última {:?}", v.len(), v.last());
            }
            println!("{:.1} s", t.elapsed().as_secs_f64());
        }
    }
}
