//! Lo que Binance cuenta sin que se le pregunte: cada segundo, lo que vale la acción de cada contrato de bolsa; cada trato, en
//! cuanto se hace, y cada cinco segundos, su libro. Decidir con esto no gasta cupo, y así se puede decidir cada segundo.
//!
//! Un contrato que no cambia no manda nada: lo último que dijo sigue valiendo mientras su conexión hable. Al abrirse una se
//! pregunta una vez por todo, y si alguna se calla o se corta, se vuelve a preguntar como siempre hasta que hablen las dos.
use super::abierta::Mirada;
use super::*;
use execution_engine::reconexion_ws::{espera_pedida_por_error, EsperaReconexion};
use execution_engine::user_data_stream::HOST_FEED_MAINNET_USDM as SERVIDOR;
use futures_util::{SinkExt, StreamExt};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use tokio::time::timeout;
use tokio_tungstenite::{connect_async, tungstenite::Message, WebSocketStream};

/// Las dos rutas, y el rato que puede estar callada cada una sin que se deje de creer lo que dijo.
const RUTAS: [(&str, u64); 2] = [("market", 3_000), ("public", 15_000)];
/// Mientras no hablen las dos, se pregunta como mucho así de seguido.
const PREGUNTA: Duration = Duration::from_secs(15);
/// Canales que se piden en cada mensaje, y lo que se espera entre uno y otro: Binance admite diez mensajes por segundo.
const DE_UNA: usize = 100;
const ENTRE_UNO_Y_OTRO: Duration = Duration::from_millis(250);

/// El precio de un contrato, el de su acción, los dos de su libro y el número del último trato. Cero, si no se sabe.
#[derive(Default)]
struct Ficha([AtomicU64; 5]);
const PRECIO: usize = 0;
const INDICE: usize = 1;
const COMPRA: usize = 2;
const VENTA: usize = 3;
const TRATO: usize = 4;
/// Lo que llega por cada ruta.
const TRAE: [[usize; 2]; 2] = [[PRECIO, INDICE], [COMPRA, VENTA]];

impl Ficha {
    fn lee(&self, cual: usize) -> Option<f64> {
        Some(f64::from_bits(self.0[cual].load(Relaxed))).filter(|x| *x > 0.0)
    }
    fn pon(&self, cual: usize, x: f64) {
        if x.is_finite() && x > 0.0 {
            self.0[cual].store(x.to_bits(), Relaxed);
        }
    }
}

struct Oido {
    fichas: Mapa<Ficha>,
    origen: Instant,
    /// Cuándo habló cada ruta por última vez, en milisegundos desde `origen`. Cero, si está cortada.
    hablan: [AtomicU64; 2],
    /// Desde que se abrieron las dos ya se ha preguntado por lo que no cambia.
    completo: AtomicBool,
    /// Mensajes y letras que han llegado por cada ruta, y la hora que puso Binance en el último índice.
    llegan: [[AtomicU64; 2]; 2],
    del_indice: AtomicU64,
}

impl Oido {
    fn nuevo(nombres: &[&str]) -> Self {
        Self {
            fichas: (nombres.iter())
                .map(|s| ((*s).to_owned(), Ficha::default()))
                .collect(),
            origen: Instant::now(),
            hablan: Default::default(),
            completo: AtomicBool::new(false),
            llegan: Default::default(),
            del_indice: AtomicU64::new(0),
        }
    }

    fn hora(&self) -> u64 {
        self.origen.elapsed().as_millis() as u64 + 1
    }

    fn hablan_las_dos(&self) -> bool {
        let ahora = self.hora();
        (self.hablan.iter().zip(RUTAS)).all(|(h, (_, callada))| {
            let h = h.load(Relaxed);
            h > 0 && ahora.saturating_sub(h) < callada
        })
    }

    /// Se acaba de abrir una ruta: mientras estaba cortada pudo cambiar todo lo que trae.
    fn abre(&self, ruta: usize) {
        self.completo.store(false, Relaxed);
        for f in self.fichas.values() {
            TRAE[ruta].iter().for_each(|c| f.0[*c].store(0, Relaxed));
        }
        self.hablan[ruta].store(self.hora(), Relaxed);
    }

    /// Un mensaje. `false` si no se entiende.
    fn recibe(&self, ruta: usize, texto: &str) -> bool {
        let Ok(v) = serde_json::from_str::<Value>(texto) else {
            return false;
        };
        if let Some(e) = v.get("error") {
            eprintln!("CANAL {}: {e}", RUTAS[ruta].0);
            return false;
        }
        self.hablan[ruta].store(self.hora(), Relaxed);
        self.llegan[ruta][0].fetch_add(1, Relaxed);
        self.llegan[ruta][1].fetch_add(texto.len() as u64, Relaxed);
        let v = v.get("data").unwrap_or(&v);
        let Some(ficha) = v["s"].as_str().and_then(|s| self.fichas.get(s)) else {
            return true;
        };
        let pon = |cual, clave: &str| {
            if let Ok(x) = numero(&v[clave]) {
                ficha.pon(cual, x);
            }
        };
        match v["e"].as_str() {
            // Uno que llega tarde no se lleva por delante al de después
            Some("aggTrade") => {
                let numero = v["a"].as_u64();
                if numero.is_none_or(|n| ficha.0[TRATO].fetch_max(n, Relaxed) <= n) {
                    pon(PRECIO, "p");
                }
            }
            Some("markPriceUpdate") => {
                pon(INDICE, "i");
                self.del_indice.store(v["E"].as_u64().unwrap_or(0), Relaxed);
            }
            Some("bookTicker") => {
                pon(COMPRA, "b");
                pon(VENTA, "a");
            }
            _ => {}
        }
        true
    }

    /// Lo que se acaba de preguntar, donde todavía no ha llegado nada.
    fn rellena(&self, m: &Mirada) {
        for (s, f) in &self.fichas {
            let libro = m.libros.get(s);
            let trae = [
                m.precios.get(s).copied(),
                m.indices.get(s).copied(),
                libro.map(|l| l.0),
                libro.map(|l| l.1),
            ];
            for (cual, x) in trae.into_iter().enumerate() {
                if let (None, Some(x)) = (f.lee(cual), x) {
                    f.pon(cual, x);
                }
            }
        }
        if self.hablan_las_dos() {
            self.completo.store(true, Relaxed);
        }
    }

    fn vale(&self) -> bool {
        self.completo.load(Relaxed) && self.hablan_las_dos()
    }

    fn mirada(&self) -> Option<Mirada> {
        if !self.vale() {
            return None;
        }
        let mut m = Mirada::default();
        for (s, f) in &self.fichas {
            if let Some(p) = f.lee(PRECIO) {
                m.precios.insert(s.clone(), p);
            }
            if let Some(i) = f.lee(INDICE) {
                m.indices.insert(s.clone(), i);
            }
            if let (Some(c), Some(v)) = (f.lee(COMPRA), f.lee(VENTA)) {
                m.libros.insert(s.clone(), (c, v));
            }
        }
        Some(m)
    }
}

/// Los canales de cada ruta. El índice, uno a uno: el de todos a la vez trae cinco veces más de lo que hace falta.
fn canales(ruta: usize, nombres: &[&str]) -> Vec<String> {
    match ruta {
        0 => (nombres.iter())
            .flat_map(|s| {
                let s = s.to_ascii_lowercase();
                [format!("{s}@markPrice@1s"), format!("{s}@aggTrade")]
            })
            .collect(),
        _ => vec!["!bookTicker".into()],
    }
}

async fn escucha<S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin>(
    mut canal: WebSocketStream<S>,
    oido: &Oido,
    ruta: usize,
    canales: &[String],
    espera: &mut EsperaReconexion,
) -> Resultado<()> {
    let roto = |e: tokio_tungstenite::tungstenite::Error| e.to_string();
    for (id, juntos) in canales.chunks(DE_UNA).enumerate() {
        let pide = serde_json::json!({"method": "SUBSCRIBE", "params": juntos, "id": id + 1});
        canal
            .send(Message::Text(pide.to_string()))
            .await
            .map_err(roto)?;
        tokio::time::sleep(ENTRE_UNO_Y_OTRO).await;
    }
    oido.abre(ruta);
    let callada = Duration::from_millis(RUTAS[ruta].1);
    loop {
        let mensaje = timeout(callada, canal.next()).await;
        match mensaje.map_err(|_| "se ha callado")? {
            Some(Ok(Message::Text(texto))) => {
                if oido.recibe(ruta, &texto) {
                    espera.datos_recibidos();
                }
            }
            // La respuesta ya está en la cola: sólo falta mandarla
            Some(Ok(Message::Ping(_))) => canal.flush().await.map_err(roto)?,
            Some(Ok(Message::Close(_))) | None => return Err("lo ha cerrado Binance".into()),
            Some(Ok(_)) => {}
            Some(Err(e)) => return Err(roto(e)),
        }
    }
}

/// Mantiene abierta una ruta. Cada vez que falla espera el doble, hasta un minuto.
async fn sigue(oido: Arc<Oido>, ruta: usize, canales: Vec<String>) {
    let nombre = RUTAS[ruta].0;
    let url = format!("wss://{SERVIDOR}/{nombre}/stream");
    let mut espera =
        EsperaReconexion::con_escalera(Duration::from_secs(1), Duration::from_secs(60));
    loop {
        quantum_arena::freno_binance::esperar(SERVIDOR).await;
        let mut rechazo = None;
        let fin = match timeout(Duration::from_secs(15), connect_async(&url)).await {
            Ok(Ok((canal, _))) => escucha(canal, &oido, ruta, &canales, &mut espera).await,
            Ok(Err(e)) => {
                rechazo = espera_pedida_por_error(SERVIDOR, &e);
                Err(e.to_string())
            }
            Err(_) => Err("no contesta".into()),
        };
        oido.hablan[ruta].store(0, Relaxed);
        eprintln!("CANAL {nombre}: {}", fin.err().unwrap_or_default());
        tokio::time::sleep(espera.fallo(rechazo)).await;
    }
}

/// El que escucha, si hay a quién, y cuándo se preguntó por última vez.
#[derive(Default)]
pub(super) struct Canal {
    oido: Mutex<Option<(Arc<Oido>, JoinSet<()>)>>,
    preguntado: Mutex<Option<Instant>>,
}

fn abre<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Canal {
    /// Escucha a estos contratos, y a nadie si no hay ninguno. Con los mismos de antes no se corta nada.
    pub(super) fn escucha_a(&self, nombres: &[&str]) {
        let mut oido = abre(&self.oido);
        // El catálogo de Binance no viene por orden alfabético
        let piden: BTreeSet<_> = nombres.iter().copied().collect();
        let hay = oido.as_ref().map(|(o, _)| o.fichas.keys());
        if hay.map_or(piden.is_empty(), |hay| hay.eq(piden.iter())) {
            return;
        }
        *oido = (!nombres.is_empty()).then(|| {
            println!("CANAL {} contratos", nombres.len());
            let nuevo = Arc::new(Oido::nuevo(nombres));
            let mut tareas = JoinSet::new();
            for ruta in 0..RUTAS.len() {
                tareas.spawn(sigue(nuevo.clone(), ruta, canales(ruta, nombres)));
            }
            (nuevo, tareas)
        });
    }

    fn oido(&self) -> Option<Arc<Oido>> {
        abre(&self.oido).as_ref().map(|(o, _)| o.clone())
    }

    /// Lo último de todos, si se puede creer.
    pub(super) fn mirada(&self) -> Option<Mirada> {
        self.oido()?.mirada()
    }

    /// ¿Se puede decidir ya? Con el canal hablando, siempre. Si no, cada [`PREGUNTA`] como mucho.
    pub(super) fn se_puede(&self) -> bool {
        self.oido().is_some_and(|o| o.vale())
            || abre(&self.preguntado).is_none_or(|t| t.elapsed() >= PREGUNTA)
    }

    /// Se va a preguntar por la red.
    pub(super) fn pregunta(&self) {
        *abre(&self.preguntado) = Some(Instant::now());
    }

    pub(super) fn rellena(&self, m: &Mirada) {
        if let Some(o) = self.oido() {
            o.rellena(m);
        }
    }

    /// Lo que ha llegado desde la última vez que se preguntó, para saber si desde aquí se puede decidir cada segundo.
    pub(super) fn cuenta(&self, ahora: u64, segundos: u64) -> String {
        let Some(o) = self.oido() else {
            return "nadie a quien escuchar".into();
        };
        let saben = |cual| o.fichas.values().filter(|f| f.lee(cual).is_some()).count();
        let mut texto = format!(
            "{} contratos: precio {}, índice {}, libro {}",
            o.fichas.len(),
            saben(PRECIO),
            saben(INDICE),
            saben(COMPRA)
        );
        for ((nombre, _), llegan) in RUTAS.iter().zip(&o.llegan) {
            let [mensajes, letras] = llegan
                .each_ref()
                .map(|x| x.swap(0, Relaxed) / segundos.max(1));
            texto += &format!("; {nombre} {mensajes} mensajes y {} kB/s", letras / 1_000);
        }
        let tarde = ahora as i64 - o.del_indice.load(Relaxed) as i64;
        texto + &format!("; el último índice, de hace {tarde} ms; vale {}", o.vale())
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;
    use tokio_tungstenite::tungstenite::protocol::Role;

    // De la documentación de Binance USD-M (Market y Public), con otro contrato
    const INDICE_DE: &str = r#"{"stream":"tslausdt@markPrice@1s","data":{"e":"markPriceUpdate","E":1562305380000,"s":"TSLAUSDT","p":"401.5","i":"400.25","P":"400.1","r":"0.0001","T":1562306400000}}"#;
    const TRATO: &str = r#"{"stream":"tslausdt@aggTrade","data":{"e":"aggTrade","E":123456789,"s":"TSLAUSDT","a":5933014,"p":"401.10","q":"1","f":100,"l":105,"T":123456785,"m":true}}"#;
    const LIBRO: &str = r#"{"stream":"!bookTicker","data":{"e":"bookTicker","u":400900217,"E":1568014460893,"T":1568014460891,"s":"TSLAUSDT","b":"401.00","B":"31.21","a":"401.20","A":"40.66"}}"#;
    const T: &str = "TSLAUSDT";

    fn mirada(precio: f64, indice: f64, libro: (f64, f64)) -> Mirada {
        let de = |x: f64| [(T, x), ("QUIETOUSDT", x)].map(|(s, x)| (s.to_owned(), x));
        Mirada {
            precios: de(precio).into(),
            indices: de(indice).into(),
            libros: Mapa::from([(T.to_owned(), libro)]),
        }
    }

    fn abierto() -> Oido {
        let o = Oido::nuevo(&["QUIETOUSDT", T]);
        o.abre(0);
        o.abre(1);
        o
    }

    #[tokio::test(start_paused = true)]
    async fn lo_que_cambia_se_escucha_y_lo_que_no_se_pregunta_una_vez() {
        let o = abierto();
        for (ruta, m) in [(0, INDICE_DE), (0, TRATO), (1, LIBRO)] {
            assert!(o.recibe(ruta, m));
        }
        assert!(o.mirada().is_none(), "del que está quieto no se sabe nada");
        o.rellena(&mirada(7.0, 8.0, (9.0, 10.0)));
        let m = o.mirada().unwrap();
        assert_eq!((m.precios[T], m.indices[T]), (401.10, 400.25));
        assert_eq!(m.libros[T], (401.00, 401.20));
        assert_eq!(
            (m.precios["QUIETOUSDT"], m.indices["QUIETOUSDT"]),
            (7.0, 8.0)
        );
        assert!(!m.libros.contains_key("QUIETOUSDT"));
        // Ni un cero, ni algo roto, ni uno que no se sigue cambian nada
        for malo in ["0", "", "NaN", "inf", "-1"] {
            assert!(o.recibe(0, &INDICE_DE.replace("400.25", malo)));
        }
        assert!(o.recibe(0, &TRATO.replace("TSLA", "OTRA")));
        assert!(!o.recibe(0, "{\"stream\":\"!mark"));
        assert!(!o.recibe(0, r#"{"id":1,"error":{"code":2,"msg":"Invalid request"}}"#));
        assert_eq!(o.mirada().unwrap().indices[T], 400.25);
    }

    #[tokio::test(start_paused = true)]
    async fn un_trato_atrasado_no_hace_retroceder_el_precio_tras_preguntar() {
        let o = abierto();
        o.rellena(&mirada(402.10, 402.00, (402.00, 402.20)));
        let nuevo = r#"{"e":"aggTrade","s":"TSLAUSDT","a":5933015,"T":123456786,"p":"402.10"}"#;
        assert!(o.recibe(0, nuevo));
        assert!(o.recibe(0, TRATO)); // a=5933014, T=123456785, precio 401,10
        assert_eq!(o.mirada().unwrap().precios[T], 402.10);
    }

    #[tokio::test(start_paused = true)]
    async fn un_trato_sin_numero_no_tapa_los_que_llegan_despues() {
        let o = abierto();
        o.rellena(&mirada(400.0, 400.0, (399.99, 400.01)));
        let sin_numero = r#"{"e":"aggTrade","s":"TSLAUSDT","p":"399.10","T":123456784}"#;
        assert!(o.recibe(0, sin_numero) && o.recibe(0, TRATO));
        assert_eq!(o.mirada().unwrap().precios[T], 401.10);
    }

    /// El caso que debe fallar: seguir decidiendo con lo último que se oyó cuando la conexión se ha quedado muda sin cortarse.
    #[tokio::test(start_paused = true)]
    async fn si_una_se_calla_no_se_cree_nada_y_al_volver_se_pregunta_otra_vez() {
        let o = abierto();
        o.rellena(&mirada(7.0, 8.0, (9.0, 10.0)));
        for _ in 0..10 {
            tokio::time::sleep(Duration::from_secs(1)).await;
            assert!(o.recibe(0, INDICE_DE));
            assert!(
                o.mirada().is_some(),
                "la de los libros habla cada cinco segundos"
            );
        }
        tokio::time::sleep(Duration::from_millis(3_100)).await;
        assert!(o.mirada().is_none(), "sin índice, nada");
        assert!(o.recibe(0, INDICE_DE));
        assert!(o.mirada().is_some());
        // Se corta y vuelve: lo que traía ya no vale, hasta que se pregunte
        o.abre(0);
        assert!(o.recibe(0, INDICE_DE) && o.mirada().is_none());
        o.rellena(&mirada(5.0, 6.0, (1.0, 2.0)));
        let m = o.mirada().unwrap();
        assert_eq!((m.precios[T], m.indices[T]), (5.0, 400.25));
        assert_eq!(m.libros[T], (9.0, 10.0), "la otra ruta no se cortó");
    }

    #[tokio::test(start_paused = true)]
    async fn sin_canal_se_pregunta_como_mucho_cada_quince_segundos() {
        let c = Canal::default();
        c.escucha_a(&[]);
        assert!(c.mirada().is_none() && c.se_puede());
        c.pregunta();
        tokio::time::sleep(Duration::from_secs(14)).await;
        assert!(!c.se_puede());
        // Y hablando las dos, siempre
        let o = Arc::new(abierto());
        *abre(&c.oido) = Some((o.clone(), JoinSet::new()));
        assert!(!c.se_puede(), "falta preguntar por los quietos");
        c.rellena(&mirada(7.0, 8.0, (9.0, 10.0)));
        assert!(c.se_puede() && c.mirada().is_some());
        // Con los mismos no se corta nada; con ninguno se deja de escuchar
        c.escucha_a(&["QUIETOUSDT", T]);
        // Ni cuando vienen en otro orden, que es como los da el catálogo
        c.escucha_a(&[T, "QUIETOUSDT"]);
        assert!(Arc::ptr_eq(&c.oido().unwrap(), &o));
        c.escucha_a(&[T, "OTROUSDT"]);
        assert!(!Arc::ptr_eq(&c.oido().unwrap(), &o));
        c.escucha_a(&[]);
        assert!(c.oido().is_none() && !c.se_puede());
    }

    #[tokio::test(start_paused = true)]
    async fn se_apunta_a_sus_canales_contesta_al_ping_y_se_va_si_se_quedan_callados() {
        let (aqui, alli) = tokio::io::duplex(1 << 16);
        let canal = WebSocketStream::from_raw_socket(aqui, Role::Client, None).await;
        let mut binance = WebSocketStream::from_raw_socket(alli, Role::Server, None).await;
        let nombres: Vec<_> = (0..70)
            .map(|i| format!("C{i:02}USDT"))
            .chain([T.into()])
            .collect();
        let nombres: Vec<_> = nombres.iter().map(String::as_str).collect();
        let oido = Arc::new(Oido::nuevo(&nombres));
        let (o, piden) = (oido.clone(), canales(0, &nombres));
        assert_eq!(
            (piden.len(), canales(1, &nombres)),
            (142, vec!["!bookTicker".to_owned()])
        );
        let lector = tokio::spawn(async move {
            let mut espera = EsperaReconexion::lector();
            escucha(canal, &o, 0, &piden, &mut espera).await
        });
        let mut pedidos = Vec::new();
        for id in 1..=2 {
            let Some(Ok(Message::Text(t))) = binance.next().await else {
                panic!()
            };
            let v: Value = serde_json::from_str(&t).unwrap();
            assert_eq!(
                (v["method"].as_str(), v["id"].as_u64()),
                (Some("SUBSCRIBE"), Some(id))
            );
            pedidos.extend(v["params"].as_array().unwrap().iter().cloned());
        }
        assert_eq!(pedidos.len(), 142);
        assert!(pedidos.contains(&json!("tslausdt@aggTrade")));
        // Hasta que no ha acabado de pedir no cuenta nada de lo que llegue
        tokio::time::sleep(Duration::from_secs(1)).await;
        binance.send(Message::Text(TRATO.into())).await.unwrap();
        binance.send(Message::Ping(vec![1, 2, 3])).await.unwrap();
        let pong = binance.next().await;
        assert!(
            matches!(&pong, Some(Ok(Message::Pong(p))) if *p == [1, 2, 3]),
            "{pong:?}"
        );
        assert_eq!(oido.fichas[T].lee(PRECIO), Some(401.10));
        let fin = lector.await.unwrap();
        assert_eq!(fin, Err("se ha callado".into()));
    }
}
