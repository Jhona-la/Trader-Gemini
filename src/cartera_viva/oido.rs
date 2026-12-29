//! Lo que Binance cuenta sin que se le pregunte: cada segundo, lo que vale la acción de cada contrato de bolsa; cada trato, en
//! cuanto se hace, y cada cinco segundos, su libro. Decidir con esto no gasta cupo, y así se puede decidir cada segundo.
//!
//! La señal conserva lo que no cambia mientras hable su conexión. Para ejecutar, cada contrato
//! conserva la hora de su propio libro. Al caducar se vuelve a pedir la foto por red.
use super::abierta::Mirada;
use super::*;
use execution_engine::reconexion_ws::{espera_pedida_por_error, EsperaReconexion};
use execution_engine::user_data_stream::HOST_FEED_MAINNET_USDM as SERVIDOR;
pub(super) use execution_engine::user_data_stream::HOST_FEED_TESTNET_USDM as PLAZA;
use futures_util::{SinkExt, StreamExt};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use tokio::sync::mpsc;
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
struct Ficha([AtomicU64; 6], [AtomicU64; 4], Mutex<()>);
const PRECIO: usize = 0;
const INDICE: usize = 1;
const COMPRA: usize = 2;
const VENTA: usize = 3;
const TRATO: usize = 4;
const SECUENCIA_LIBRO: usize = 5;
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

pub(super) type Cambios = mpsc::Receiver<Cambio>;
type Cambio = (Instant, String, f64, f64, (f64, f64));

struct Oido {
    cambios: Mutex<Option<mpsc::Sender<Cambio>>>,
    fichas: Mapa<Ficha>,
    locales: Option<Mutex<Mapa<(u64, Instant, Value)>>>,
    origen: Instant,
    /// Cuándo habló cada ruta por última vez, en milisegundos desde `origen`. Cero, si está cortada.
    hablan: [AtomicU64; 2],
    /// Desde que se abrieron las dos ya se ha preguntado por lo que no cambia.
    completo: AtomicBool,
    /// Mensajes y letras que han llegado por cada ruta, y la hora que puso Binance en el último índice.
    llegan: [[AtomicU64; 2]; 2],
    con_datos: [AtomicBool; 2],
    eventos_indice: Mapa<AtomicU64>,
    del_indice: AtomicU64,
}

impl Oido {
    fn nuevo(nombres: &[&str]) -> Self {
        Self {
            cambios: Mutex::default(),
            locales: None,
            fichas: (nombres.iter())
                .map(|s| ((*s).to_owned(), Ficha::default()))
                .collect(),
            origen: Instant::now(),
            hablan: Default::default(),
            completo: AtomicBool::new(false),
            llegan: Default::default(),
            con_datos: Default::default(),
            eventos_indice: nombres
                .iter()
                .map(|s| ((*s).to_owned(), AtomicU64::new(0)))
                .collect(),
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
        self.con_datos[ruta].store(false, Relaxed);
        *abre(&self.cambios) = None;
        if let Some(m) = &self.locales {
            abre(m).clear();
            self.hablan[ruta].store(0, Relaxed);
            return;
        }
        for f in self.fichas.values() {
            let _turno = abre(&f.2);
            TRAE[ruta].iter().for_each(|c| f.1[*c].store(0, Relaxed));
            TRAE[ruta].iter().for_each(|c| f.0[*c].store(0, Relaxed));
            if ruta == 0 {
                f.0[TRATO].store(0, Relaxed);
            }
            if ruta == 1 {
                f.0[SECUENCIA_LIBRO].store(0, Relaxed);
            }
        }
        // Lo que venga ahora vale aunque Binance haya vuelto a empezar la cuenta
        if ruta == 0 {
            let e = self.eventos_indice.values();
            e.for_each(|x| x.store(0, Relaxed));
        }
        self.hablan[ruta].store(self.hora(), Relaxed);
    }

    /// Un mensaje. `false` si no se entiende.
    fn recibe(&self, ruta: usize, texto: &str) -> bool {
        let llego = Instant::now();
        let Ok(v) = serde_json::from_str::<Value>(texto) else {
            return false;
        };
        if let Some(e) = v.get("error") {
            eprintln!("CANAL {}: {e}", RUTAS[ruta].0);
            return false;
        }
        let v = v.get("data").unwrap_or(&v);
        if let Some(m) = &self.locales {
            let (Some(s), Some(u)) = (v["s"].as_str(), v["u"].as_u64()) else {
                return false;
            };
            if v["e"] != "bookTicker" || !self.fichas.contains_key(s) {
                return false;
            }
            let mut m = abre(m);
            if m.get(s).is_none_or(|(previo, ..)| u > *previo) {
                let fila = serde_json::json!({"symbol":s,"bidPrice":v["b"],"askPrice":v["a"]});
                m.insert(s.into(), (u, llego, fila));
                self.hablan[ruta].store(self.hora(), Relaxed);
            }
            return true;
        }
        if v.get("e").is_some() {
            self.hablan[ruta].store(self.hora(), Relaxed);
            self.con_datos[ruta].store(true, Relaxed);
            self.llegan[ruta][0].fetch_add(1, Relaxed);
            self.llegan[ruta][1].fetch_add(texto.len() as u64, Relaxed);
        }
        let Some((s, ficha)) = v["s"].as_str().and_then(|s| self.fichas.get_key_value(s)) else {
            return true;
        };
        let turno = abre(&ficha.2);
        let mut cambia = false;
        let mut pon = |cual: usize, clave: &str| {
            if let Ok(x) = numero(&v[clave]) {
                if x.is_finite() && (x > 0.0 || x == 0.0 && TRAE[1].contains(&cual)) {
                    ficha.1[cual].store(self.hora(), Relaxed);
                }
                ficha.pon(cual, x);
                cambia |= x > 0.0;
                // Un lado del libro que llega vacío ya no vale lo de antes: hasta que vuelva, de ese contrato no se sabe el hueco
                if x == 0.0 && TRAE[1].contains(&cual) {
                    cambia |= ficha.0[cual].swap(0, Relaxed) != 0;
                }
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
                // Un índice inválido no puede consumir la hora del válido.
                if !numero(&v["i"]).is_ok_and(|x| x.is_finite() && x > 0.) {
                    return true;
                }
                if let Some(t) = v["E"].as_u64() {
                    if self.eventos_indice[s].fetch_max(t, Relaxed) >= t {
                        return true;
                    }
                }
                pon(INDICE, "i");
                self.del_indice.store(v["E"].as_u64().unwrap_or(0), Relaxed);
            }
            Some("bookTicker") => {
                if let Some(u) = v["u"].as_u64() {
                    if ficha.0[SECUENCIA_LIBRO].fetch_max(u, Relaxed) > u {
                        return true;
                    }
                }
                pon(COMPRA, "b");
                pon(VENTA, "a");
            }
            _ => {}
        }
        drop(turno);
        if cambia && self.vale() {
            let mut cambios = abre(&self.cambios);
            if let Some(tx) = cambios.as_ref() {
                let [p, i, c, v] = [PRECIO, INDICE, COMPRA, VENTA].map(|k| {
                    let x = ficha.lee(k).filter(|_| k != INDICE || self.al_dia(ficha));
                    x.unwrap_or(f64::NAN)
                });
                // Si no da tiempo a mirarlos no se deja de escuchar: se corta la serie, y se rehace con la foto entera.
                if tx.try_send((llego, s.clone(), p, i, (c, v))).is_err() {
                    *cambios = None;
                }
            }
        }
        true
    }

    /// Lo que se acaba de preguntar, donde todavía no ha llegado nada.
    fn rellena(&self, m: &Mirada) {
        for (s, f) in &self.fichas {
            let _turno = abre(&f.2);
            let libro = m.libros.get(s);
            let trae = [
                m.precios.get(s).copied(),
                m.indices.get(s).copied(),
                libro.map(|l| l.0),
                libro.map(|l| l.1),
            ];
            for (cual, x) in trae.into_iter().enumerate() {
                // Un cero explícito también es información recibida.
                if TRAE[1].contains(&cual) && f.1[cual].load(Relaxed) != 0 {
                    continue;
                }
                if let (None, Some(x)) = (f.lee(cual), x) {
                    f.1[cual].store(self.hora(), Relaxed);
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

    /// ¿Es de hace dos segundos como mucho el índice de ese contrato?
    fn al_dia(&self, f: &Ficha) -> bool {
        let t = f.1[INDICE].load(Relaxed);
        t != 0 && self.hora().saturating_sub(t) <= 2_000
    }

    /// Sin los índices viejos: llega uno cada segundo, y con más de dos no vale.
    fn fresca(&self) -> Option<Mirada> {
        let mut m = self.mirada()?;
        m.indices
            .retain(|s, _| self.fichas.get(s).is_some_and(|f| self.al_dia(f)));
        Some(m)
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
pub(super) fn canales(ruta: usize, nombres: &[&str]) -> Vec<String> {
    match ruta {
        0 => (nombres.iter())
            .flat_map(|s| {
                let s = s.to_ascii_lowercase();
                [format!("{s}@markPrice@1s"), format!("{s}@aggTrade")]
            })
            .collect(),
        1 => vec!["!bookTicker".into()],
        _ => (nombres.iter())
            .map(|s| format!("{}@bookTicker", s.to_ascii_lowercase()))
            .collect(),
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
    let servidor = oido.locales.as_ref().map_or(SERVIDOR, |_| PLAZA);
    let url = format!("wss://{servidor}/{nombre}/stream");
    let mut espera =
        EsperaReconexion::con_escalera(Duration::from_secs(1), Duration::from_secs(60));
    loop {
        quantum_arena::freno_binance::esperar(servidor).await;
        let mut rechazo = None;
        let fin = match timeout(Duration::from_secs(15), connect_async(&url)).await {
            Ok(Ok((canal, _))) => escucha(canal, &oido, ruta, &canales, &mut espera).await,
            Ok(Err(e)) => {
                rechazo = espera_pedida_por_error(servidor, &e);
                Err(e.to_string())
            }
            Err(_) => Err("no contesta".into()),
        };
        oido.hablan[ruta].store(0, Relaxed);
        *abre(&oido.cambios) = None;
        eprintln!("CANAL {nombre}: {}", fin.err().unwrap_or_default());
        tokio::time::sleep(espera.fallo(rechazo)).await;
    }
}

/// El que escucha, si hay a quién, y cuándo se preguntó por última vez.
#[derive(Default)]
pub(super) struct Canal {
    oido: Mutex<Option<(Arc<Oido>, JoinSet<()>)>>,
    locales: Mutex<Option<(Arc<Oido>, JoinSet<()>)>>,
    pub(super) privada: Mutex<Privada>,
    pub(super) solo_senal: bool,
    #[cfg(any(test, feature = "repaso-noche"))]
    pub(super) grabado: bool,
    preguntado: Mutex<Option<Instant>>,
}

pub(super) fn abre<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Canal {
    pub(super) fn cada(&self) -> u64 {
        let cuenta = abre(&self.privada).vigente();
        let habla = |o: Arc<Oido>| o.vale() && o.con_datos.iter().all(|m| m.load(Relaxed));
        if cuenta && self.oido().is_some_and(habla) && self.libros(None).is_some() {
            1_000
        } else {
            5_000
        }
    }

    pub(super) fn libros(&self, red: Option<(&Value, Instant)>) -> Option<Value> {
        self.filas_locales(red, false).map(|(v, _)| v)
    }

    pub(super) fn actualiza_respuesta(&self, datos: &mut Value, pedido: Instant) {
        let _ = self.libros(Some((datos, pedido)));
        let locales = abre(&self.locales);
        let Some((o, _)) = locales.as_ref() else {
            return;
        };
        let Some(m) = &o.locales else { return };
        let m = abre(m);
        for fila in datos.as_array_mut().into_iter().flatten() {
            let Some(s) = fila["symbol"].as_str() else {
                continue;
            };
            if let Some((_, t, aviso)) = m.get(s) {
                if *t > pedido {
                    *fila = aviso.clone();
                }
            }
        }
    }

    pub(super) fn filas_locales(
        &self,
        red: Option<(&Value, Instant)>,
        parcial: bool,
    ) -> Option<(Value, bool)> {
        let locales = abre(&self.locales);
        let o = &locales.as_ref()?.0;
        let mut m = abre(o.locales.as_ref()?);
        let hora = o.hablan[1].load(Relaxed);
        if hora == 0 || o.hora().saturating_sub(hora) >= COTIZACION_VIEJA_MS {
            // Caduca el precio, pero la secuencia sólo se reinicia al reconectar.
            return None;
        }
        if let Some((datos, inicio)) = red {
            for f in datos.as_array()? {
                let s = f["symbol"].as_str()?;
                if o.fichas.contains_key(s) {
                    let fila = m.entry(s.into()).or_insert_with(|| (0, inicio, f.clone()));
                    // Un aviso posterior a la petición prevalece sobre su respuesta.
                    if fila.1 < inicio {
                        (fila.1, fila.2) = (inicio, f.clone());
                    }
                }
            }
        }
        if !parcial && m.len() != o.fichas.len() {
            return None;
        }
        let ahora = Instant::now();
        let mut filas = Vec::with_capacity(m.len());
        for (_, cuando, dato) in m.values() {
            let edad = ahora
                .saturating_duration_since(*cuando)
                .as_nanos()
                .div_ceil(1_000_000) as u64;
            if parcial && (edad > 2000 || edad >= COTIZACION_VIEJA_MS) {
                continue;
            }
            if edad >= COTIZACION_VIEJA_MS {
                return None;
            }
            let mut fila = dato.clone();
            fila["edad_local_ms"] = edad.into();
            filas.push(fila);
        }
        let incompleta = filas.len() != o.fichas.len();
        Some((Value::Array(filas), incompleta))
    }

    pub(super) fn sigue_precios(&self, anterior: Option<Cambios>) -> Option<(Mirada, Cambios)> {
        let o = self.oido()?;
        let mut salida = abre(&o.cambios);
        let m = o.fresca()?;
        if let Some(rx) = anterior.filter(|rx| !rx.is_closed()) {
            return Some((m, rx));
        }
        let (tx, rx) = mpsc::channel(4096);
        *salida = Some(tx);
        Some((m, rx))
    }

    /// Escucha a estos contratos, y a nadie si no hay ninguno. Con los mismos de antes no se corta nada.
    pub(super) fn escucha_a(&self, nombres: &[&str]) {
        self.escuchar(nombres, false);
    }

    pub(super) fn escuchar(&self, nombres: &[&str], local: bool) {
        #[cfg(any(test, feature = "repaso-noche"))]
        if self.grabado {
            return;
        }
        let mut oido = abre(if local { &self.locales } else { &self.oido });
        // El catálogo de Binance no viene por orden alfabético
        let piden: BTreeSet<_> = nombres.iter().copied().collect();
        let hay = oido.as_ref().map(|(o, _)| o.fichas.keys());
        if hay.map_or(piden.is_empty(), |hay| hay.eq(piden.iter())) {
            return;
        }
        *oido = (!nombres.is_empty()).then(|| {
            println!("CANAL {} contratos", nombres.len());
            let mut nuevo = Oido::nuevo(nombres);
            nuevo.locales = local.then(Mutex::default);
            let nuevo = Arc::new(nuevo);
            let mut tareas = JoinSet::new();
            if local {
                tareas.spawn(sigue(nuevo.clone(), 1, canales(2, nombres)));
                return (nuevo, tareas);
            }
            for ruta in 0..RUTAS.len() {
                tareas.spawn(sigue(nuevo.clone(), ruta, canales(ruta, nombres)));
            }
            (nuevo, tareas)
        });
    }

    fn oido(&self) -> Option<Arc<Oido>> {
        abre(&self.oido).as_ref().map(|(o, _)| o.clone())
    }

    /// Lo último de cada empresa, y qué lista falta por preguntar. El índice llega cada segundo, así que con más de dos no vale.
    /// Un trato o un libro sólo llegan cuando cambian: mientras hable el canal, el último sigue siendo el bueno.
    pub(super) fn reciente(&self) -> Option<(Mirada, [bool; 3])> {
        let o = self.oido()?;
        if !o.vale() {
            return None;
        }
        let mut m = Mirada::default();
        let mut falta = [false; 3];
        for (s, f) in &o.fichas {
            let _turno = abre(&f.2);
            let ahora = o.hora();
            let lee = |k: usize| {
                let t = f.1[k].load(Relaxed);
                let vale = k != INDICE || ahora.saturating_sub(t) <= 2000;
                f.lee(k).filter(|_| t != 0 && vale)
            };
            if let Some(x) = lee(PRECIO) {
                m.precios.insert(s.clone(), x);
            } else {
                falta[0] = true;
            }
            if let Some(x) = lee(INDICE) {
                m.indices.insert(s.clone(), x);
            } else {
                falta[1] = true;
            }
            if let (Some(c), Some(v)) = (lee(COMPRA), lee(VENTA)) {
                m.libros.insert(s.clone(), (c, v));
            } else {
                falta[2] = true;
            }
        }
        o.vale().then_some((m, falta))
    }

    pub(super) async fn completar(&self, b: &impl Bolsa, falta: [bool; 3]) -> Resultado<()> {
        let Some(o) = self.oido() else { return Ok(()) };
        let inicio = o.hora();
        let m = Mirada::por_red(b, falta).await?;
        if !o.vale() {
            return Ok(());
        }
        for (s, f) in &o.fichas {
            let _turno = abre(&f.2);
            let libro = m.libros.get(s);
            let datos = [
                m.precios.get(s),
                m.indices.get(s),
                libro.map(|l| &l.0),
                libro.map(|l| &l.1),
            ];
            let falta_lado = TRAE[1].iter().any(|&k| f.lee(k).is_none());
            let reponer = falta_lado && TRAE[1].iter().all(|&k| f.1[k].load(Relaxed) < inicio);
            for (k, x) in datos.into_iter().enumerate() {
                let t = f.1[k].load(Relaxed);
                let viejo = k == INDICE && inicio.saturating_sub(t) > 2000;
                let admite = if TRAE[1].contains(&k) {
                    reponer
                } else {
                    t == 0 || viejo
                };
                if let Some(&x) = x.filter(|_| admite) {
                    f.pon(k, x);
                    f.1[k].store(inicio, Relaxed);
                }
            }
        }
        Ok(())
    }

    /// Lo último de todos, si se puede creer.
    pub(super) fn mirada(&self) -> Option<Mirada> {
        self.oido()?.fresca()
    }

    /// Lo último que se oyó, por viejo que sea: la plaza de mentira contesta con lo que tiene grabado.
    #[cfg(any(test, feature = "repaso-noche"))]
    pub(super) fn grabada(&self) -> Option<Mirada> {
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

pub(super) const PREFIJO_BOLSA: &str = "bolsa-v1-";
pub(super) const SESION: &str = "/fapi/v1/listenKey";
pub(super) type Emisor = tokio::sync::mpsc::Sender<Value>;
const SILENCIO: Duration = Duration::from_secs(3);

#[derive(Default)]
pub(super) struct Privada {
    voz: Option<Instant>,
    foto: Option<(Instant, Cuenta)>,
    importes: Mapa<f64>,
    inicio_rest: u64,
    /// Cuándo se pidió la foto que se tiene. La siguiente puede estar pedida y no llegar nunca.
    desde: u64,
    marca: (u64, u64),
    leyendo: bool,
    adelantar: bool,
}

impl Privada {
    pub(super) fn latido(&mut self) {
        if self.voz.is_none_or(|t| t.elapsed() >= SILENCIO) {
            self.foto = None;
        }
        self.voz = Some(Instant::now());
    }
    pub(super) fn vigente(&self) -> bool {
        self.voz.is_some_and(|t| t.elapsed() < SILENCIO)
            && self.foto.as_ref().is_some_and(|(_, c)| !c.dobles)
    }
    pub(super) fn invalidar_salida(&mut self) {
        self.foto = None;
    }

    pub(super) fn para_salir(&self) -> Option<&Cuenta> {
        let (hora, c) = self.foto.as_ref()?;
        // Mismo horizonte que el relevo sin lista. Un aviso no rejuvenece la base.
        (self.vigente() && hora.elapsed() < Duration::from_secs(120)).then_some(c)
    }

    pub(super) fn admite_salida(&self, p: &Pedido) -> bool {
        if p.metodo != Metodo::Post || p.precio.is_some() || !cierra(&p.consulta) {
            return false;
        }
        let Some((lado, cantidad)) = p.esperado else {
            return false;
        };
        let Some(q) = self.para_salir().and_then(|c| c.posiciones.get(&p.simbolo)) else {
            return false;
        };
        cantidad > 0.0
            && cantidad <= q.abs()
            && matches!(
                (lado, *q > 0.0),
                (Lado::Venta, true) | (Lado::Compra, false)
            )
    }

    pub(super) fn preparar_minuto(&mut self) {
        // Si el contraste periódico vence durante el corte se adelanta, nunca se aplaza.
        self.adelantar = self
            .foto
            .as_ref()
            .is_some_and(|(t, _)| t.elapsed().as_secs() >= 28);
    }

    pub(super) fn cuenta(&mut self, forzar: bool, inicio: u64) -> Option<Cuenta> {
        let forzar = std::mem::take(&mut self.adelantar) || forzar;
        if let Some((t, c)) = &self.foto {
            if !forzar && self.vigente() && t.elapsed().as_secs() < 30 {
                return Some(c.clone());
            }
        }
        // Preguntar no es saber: si no contesta, lo que ya se tenía vale igual y un aviso de antes de preguntar aún le toca
        (self.leyendo, self.inicio_rest) = (true, inicio);
        None
    }
    pub(super) fn comparar(&mut self, c: &Cuenta, texto: &str, solo: bool) -> Resultado<()> {
        if !self.leyendo {
            self.foto = None;
            return Err("la cuenta cambió durante la lectura".into());
        }
        if let Some((_, a)) = &self.foto {
            let difiere = a.dobles != c.dobles || a.posiciones != c.posiciones;
            if difiere || (a.patrimonio - c.patrimonio).abs() > 1e-8 {
                eprintln!("BOLSA cuenta distinta del canal, manda la red");
            }
        }
        let v: Value = serde_json::from_str(texto).map_err(|_| "cuenta ilegible")?;
        let mut bases = Mapa::new();
        for f in filas(&v["assets"])? {
            let a = f["asset"].as_str().unwrap_or_default();
            if a == "USDT" || (!solo && a == "USDC") {
                bases.insert(a.into(), numero(&f["walletBalance"])?);
            }
        }
        for f in filas(&v["positions"])? {
            if let Some(x) = numero(&f["unrealizedProfit"]).ok().filter(|x| *x != 0.0) {
                bases.insert(format!("{}{}", f["symbol"], f["positionSide"]), x);
            }
        }
        (self.importes, self.foto) = (bases, Some((Instant::now(), c.clone())));
        self.desde = self.inicio_rest;
        self.marca = self.marca.max((self.desde, 0));
        Ok(())
    }
}

fn marca(v: &Value) -> Option<(u64, u64)> {
    Some((v["T"].as_u64()?, v["E"].as_u64()?))
}

impl Testnet {
    // El error de conexión, la URL y el cierre pueden contener la clave.
    pub(super) async fn sesion(&self, tx: &Emisor, espera: &mut EsperaReconexion) -> Option<()> {
        let texto = self.leer(Peticion::sesion(Metodo::Post)).await.ok()?;
        let v: Value = serde_json::from_str(&texto).ok()?;
        let clave = v["listenKey"].as_str().filter(|k| !k.is_empty())?;
        let url = format!("wss://{PLAZA}/private/ws/{clave}");
        let conexion = timeout(SILENCIO, connect_async(&url)).await.ok()?;
        let rechazo = |e| espera_pedida_por_error(PLAZA, &e);
        let (canal, _) = conexion.map_err(rechazo).ok()?;
        self.recibir(canal, tx, espera).await
    }
    async fn recibir<S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin>(
        &self,
        mut canal: WebSocketStream<S>,
        tx: &Emisor,
        espera: &mut EsperaReconexion,
    ) -> Option<()> {
        let mut pulso = tokio::time::interval(SILENCIO / 3);
        let mut ultimo = Instant::now();
        let media_hora = Duration::from_secs(30 * 60);
        let mut renovar = tokio::time::interval_at(ultimo + media_hora, media_hora);
        loop {
            tokio::select! {
                _ = renovar.tick() => { self.leer(Peticion::sesion(Metodo::Put)).await.ok()?; continue; }
                _ = pulso.tick() => {
                    if ultimo.elapsed() >= SILENCIO { return None; }
                    canal.send(Message::Ping(vec![])).await.ok()?;
                    continue;
                }
                m = canal.next() => match m?.ok()? {
                    Message::Text(texto) => {
                        let mut v: Value = serde_json::from_str(&texto).ok()?;
                        if self.papel == Papel::Bolsa && matches!(v["e"].as_str(),Some("ORDER_TRADE_UPDATE"|"ACCOUNT_UPDATE")) {
                            abre(&self.estado_api).acta.aviso(&v);
                        }
                        match v["e"].as_str()? {
                            "ORDER_TRADE_UPDATE" => {
                                // Antes de filtrar por motor, incluso si ya se ejecutó entera.
                                abre(&self.estado_api).observar_orden(&v["o"]);
                                if self.papel == Papel::Monedas {
                                    let s = self.en_usdc().ok()?.interno(v["o"]["s"].as_str()?)?;
                                    v["o"]["s"] = s.into();
                                }
                                tx.send(v).await.ok()?;
                            }
                            "ALGO_UPDATE" => { abre(&self.estado_api).aviso_parada(&v["o"]); continue; },
                            "ACCOUNT_UPDATE" => self.actualizar(&v).ok()?,
                            "listenKeyExpired" => return None,
                            _ => continue,
                        }
                    }
                    Message::Ping(_) => canal.flush().await.ok()?,
                    Message::Pong(_) => {}
                    _ => return None,
                }
            }
            ultimo = Instant::now();
            abre(&self.canal().unwrap().privada).latido();
            espera.datos_recibidos();
        }
    }
    pub(super) fn actualizar(&self, v: &Value) -> Resultado<()> {
        let mut e = abre(&self.canal().unwrap().privada);
        let t = marca(v).ok_or("sin hora")?;
        // Dos avisos distintos pueden traer la misma hora: van en orden, y lo que dicen es lo que hay, no lo que cambia
        if t < e.marca {
            // Un aviso parcial de otro contrato no cubre el cambio atrasado.
            if t.0 >= e.desde {
                e.foto = None;
            }
            if t.0 >= e.inicio_rest {
                e.leyendo = false;
            }
            return Ok(());
        }
        // Lo de antes de preguntar ya viene en lo que se está leyendo
        (e.marca, e.leyendo) = (t, e.leyendo && t.0 < e.inicio_rest);
        let Some((hora, mut c)) = e.foto.take() else {
            return Ok(());
        };
        let a = &v["a"];
        for f in filas(&a["B"])? {
            if let Some(x) = e.importes.get_mut(f["a"].as_str().ok_or("sin activo")?) {
                let saldo = numero(&f["wb"])?;
                if saldo < 0.0 {
                    return Err("saldo negativo".into());
                }
                c.solo_cierre |= f["a"] == "USDT" && saldo == 0.0;
                c.patrimonio += saldo - std::mem::replace(x, saldo);
            }
        }
        for f in a.get("P").map(filas).transpose()?.unwrap_or_default() {
            let s = f["s"].as_str().ok_or("sin símbolo")?;
            if s.ends_with("USDT") || (s.ends_with("USDC") && e.importes.contains_key("USDC")) {
                let clave = format!("{}{}", f["s"], f["ps"]);
                c.actualizar_riesgo(s, &f["ps"], &f["pa"], &f["ep"], &f["up"], &Value::Null);
                let up = numero(&f["up"])?;
                let cambio = up - e.importes.insert(clave, up).unwrap_or_default();
                c.patrimonio += cambio;
                c.flotante += cambio;
            }
            if !self.es_suyo(s)? {
                continue;
            }
            let interno = self.en_usdc()?.interno(s).ok_or("contrato ajeno")?;
            if !self.reserva()?.contiene(&interno) {
                continue;
            }
            let q = numero(&f["pa"])?;
            let previo = c.posiciones.get(&interno).copied().unwrap_or_default();
            match f["ps"].as_str() {
                Some("LONG") if q >= 0.0 && previo >= 0.0 => {}
                Some("SHORT") if q <= 0.0 && previo <= 0.0 => {}
                Some("LONG" | "SHORT") if q == 0.0 => continue,
                _ => return Err("revisar lados".into()),
            }
            c.marca(&interno, q, &f["ep"], &f["up"]);
            c.posiciones.insert(interno, q);
        }
        c.posiciones.retain(|_, q| *q != 0.0);
        e.foto = Some((hora, c));
        Ok(())
    }
}

impl Motor {
    pub(super) fn aviso(&mut self, prefijo: &str, v: &Value) -> Option<Option<usize>> {
        let o = &v["o"];
        let id = o["c"].as_str()?.strip_prefix(prefijo)?.parse().ok()?;
        let t = marca(v)?;
        let s = self.registro.pendientes.get(&id)?;
        // Por cada dólar llenado se gana muy poco: si esperar en el libro deja de ser gratis, se pierde. Lo que haya sale igual
        let paga = self.indice == 1 && o["m"] == true && numero(&o["n"]).is_ok_and(|x| x > 0.0);
        if paga && self.registro.diario.sin_abrir.insert(s.clone()) {
            println!("COMISION {s} {} {}: no se abre más", o["n"], o["N"]);
        }
        let p = self.seguimiento.get_mut(&id)?;
        let datos = serde_json::json!({"symbol":o["s"],"clientOrderId":o["c"],"orderId":o["i"],
            "side":o["S"],"origQty":o["q"],"executedQty":o["z"],"status":o["X"]});
        let nombre = format!("{prefijo}{id}");
        let a = parse_query_order_response(&datos.to_string(), s, &nombre).ok()?;
        let otra = |(l, q)| a.side != lado_api(l) || q != a.orig_qty;
        // Hasta que conteste el PUT o su GET son posibles ambos totales, nunca un tercero.
        let ajena = p.nativo != 0 && p.nativo != a.order_id
            || p.esperado.is_some_and(otra) && p.propuesto.is_none_or(otra);
        let repetida = t == p.marca && a.executed_qty == p.llenado && a.is_active();
        if ajena || repetida || t < p.marca || a.executed_qty < p.llenado {
            return None;
        }
        (p.marca, p.llenado, p.nativo) = (t, a.executed_qty, a.order_id);
        self.seguidas.remove(s);
        let mut reponer = None;
        self.contrastar_cuenta |= self.ronda.is_none() && p.llenado > 0.0;
        if let Some(r) = &mut self.ronda {
            if let Ok(i) = r.nombres.binary_search(s) {
                r.mesa.parte(i, id, p.llenado, a.is_active());
                reponer = (p.quitar && p.en_vuelo && !a.is_active()).then_some(i);
            }
        }
        if !a.is_active() {
            self.olvidar(id);
        }
        Some(reponer)
    }
    pub(super) fn por_conciliar(&self, c: &Cuenta) -> Vec<Pedido> {
        let faltan = self.registro.pendientes.iter().filter_map(|(&id, s)| {
            let r = self.ronda.as_ref()?;
            let i = r.nombres.binary_search(s).ok()?;
            let v = &self.seguimiento[&id];
            let q = c.posiciones.get(s).copied().unwrap_or_default();
            let duda = (q - r.mesa.posicion(i)).abs() >= r.filtros[i].limite.step_size * 1e-3;
            (duda && !v.en_vuelo && v.cambio.is_none() && v.paso == Paso::Esperar).then(|| {
                let mut p = Pedido::seguimiento(s, id, false);
                p.envio = v.envio;
                p
            })
        });
        faltan.take(MAX_ENVIOS).collect()
    }
}

#[cfg(test)]
mod pruebas_privadas {
    use super::*;
    use tokio_tungstenite::tungstenite::protocol::Role;

    #[tokio::test(start_paused = true)]
    async fn repetida_por_el_canal_privado() {
        let (a, b) = tokio::io::duplex(8192);
        let cliente = WebSocketStream::from_raw_socket(a, Role::Client, None).await;
        let mut servidor = WebSocketStream::from_raw_socket(b, Role::Server, None).await;
        let mut bolsa = Testnet::nueva("simulada", "simulado").unwrap();
        bolsa.canal = Some(Canal::default());
        let mut registro = Registro {
            cuenta: "simulada".into(),
            diario: Diario::default(),
            siguiente: 8,
            pendientes: Abiertas::from([(7, "BTCUSDT".into())]),
        };
        {
            let mut c = abre(&bolsa.estado_api);
            c.empresas = Some(Mapa::new());
            c.revision.recordar(&registro, 1);
        }
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let prueba = async {
            let mut aviso = serde_json::json!({"e":"ORDER_TRADE_UPDATE","E":102,"T":101,
                "o":{"s":"BTCUSDT","c":"bolsa-v1-7","i":12,"X":"FILLED","S":"BUY","z":"0.1","q":"0.1"}});
            for paso in 0..3 {
                if paso == 1 {
                    registro.pendientes.clear();
                    abre(&bolsa.estado_api).revision.recordar(&registro, 1);
                    for _ in 0..10 {
                        tokio::time::advance(Duration::from_secs(1)).await;
                        assert!(matches!(servidor.next().await, Some(Ok(Message::Ping(_)))));
                        servidor.flush().await.unwrap();
                    }
                }
                if paso == 2 {
                    aviso["o"]["i"] = 13.into();
                    aviso["o"]["q"] = "2".into();
                    aviso["o"]["z"] = "2".into();
                    aviso["T"] = 10101.into();
                    aviso["E"] = 10102.into();
                }
                servidor
                    .send(Message::Text(aviso.to_string()))
                    .await
                    .unwrap();
                rx.recv().await.unwrap();
                assert_eq!(
                    abre(&bolsa.estado_api).revision.bloquea(),
                    paso == 2,
                    "identidad incorrecta en aviso {paso}"
                );
            }
            servidor
                .send(Message::Text(r#"{"e":"listenKeyExpired"}"#.into()))
                .await
                .unwrap();
        };
        let mut espera = EsperaReconexion::usuario();
        tokio::join!(bolsa.recibir(cliente, &tx, &mut espera), prueba);
    }

    #[tokio::test(start_paused = true)]
    async fn la_conexion_quieta_se_sondea_y_la_caducada_se_cierra() {
        let (a, b) = tokio::io::duplex(8192);
        let cliente = WebSocketStream::from_raw_socket(a, Role::Client, None).await;
        let mut servidor = WebSocketStream::from_raw_socket(b, Role::Server, None).await;
        let mut bolsa = Testnet::nueva("simulada", "simulado").unwrap();
        bolsa.canal = Some(oido::Canal::default());
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let prueba = async {
            assert!(matches!(servidor.next().await, Some(Ok(Message::Ping(_)))));
            servidor.flush().await.unwrap();
            let orden = r#"{"e":"ORDER_TRADE_UPDATE","E":102,"T":101,"o":{"s":"BTCUSDT","c":"bolsa-v1-7","i":12,"X":"FILLED","S":"BUY","z":"0.75","q":"0.75"}}"#;
            servidor.send(Message::Text(orden.into())).await.unwrap();
            let v: Value = rx.recv().await.unwrap();
            assert_eq!(v["o"]["z"], "0.75");
            servidor
                .send(Message::Text(r#"{"e":"listenKeyExpired","E":103}"#.into()))
                .await
                .unwrap();
        };
        let mut espera = EsperaReconexion::usuario();
        let inicio = Instant::now();
        tokio::join!(bolsa.recibir(cliente, &tx, &mut espera), prueba);
        assert!(inicio.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test(start_paused = true)]
    async fn la_renovacion_no_depende_de_que_haya_movimientos() {
        let (a, b) = tokio::io::duplex(8192);
        let cliente = WebSocketStream::from_raw_socket(a, Role::Client, None).await;
        let mut servidor = WebSocketStream::from_raw_socket(b, Role::Server, None).await;
        let mut bolsa = Testnet::nueva("simulada", "simulado").unwrap();
        bolsa.canal = Some(oido::Canal::default());
        // Si intenta antes, después o más de una vez, el reloj o la cola lo delatan.
        let respuestas = [(Metodo::Put, SESION, Err("sin turno".into()))];
        bolsa.respuestas = Some(Mutex::new(respuestas.into()));
        let (tx, _rx) = tokio::sync::mpsc::channel(8);
        let contesta = async {
            while let Some(Ok(Message::Ping(_))) = servidor.next().await {
                servidor.flush().await.unwrap();
            }
            panic!("el lector debe terminar al fallar la renovación");
        };
        let inicio = Instant::now();
        let mut espera = EsperaReconexion::usuario();
        tokio::select! {
            _ = bolsa.recibir(cliente,&tx,&mut espera) => {},
            _ = contesta => unreachable!(),
            _ = tokio::time::sleep(Duration::from_secs(1801)) => panic!("sin renovación"),
        }
        assert_eq!(inicio.elapsed(), Duration::from_secs(1800));
        assert!(bolsa.respuestas.unwrap().into_inner().unwrap().is_empty());
    }
}

#[cfg(any(test, feature = "repaso-noche"))]
impl Canal {
    pub(super) fn conectado(&self) -> bool {
        self.oido().is_some_and(|o| o.vale())
    }
    pub(super) fn foto(&self, m: Option<&Mirada>) {
        *abre(&self.oido) = m.and_then(|m| Self::falso(m).oido.into_inner().unwrap());
    }
    pub(super) fn falso(m: &Mirada) -> Self {
        let c = Self::default();
        let nombres: Vec<_> = m.precios.keys().map(String::as_str).collect();
        let o = Arc::new(Oido::nuevo(&nombres));
        o.abre(0);
        o.abre(1);
        *abre(&c.oido) = Some((o, JoinSet::new()));
        c.rellena(m);
        c
    }

    pub(super) fn inyecta(&self, mensaje: Value) {
        let ruta = usize::from(mensaje["e"] == "bookTicker");
        assert!(self.oido().unwrap().recibe(ruta, &mensaje.to_string()));
    }

    #[cfg(test)]
    pub(super) fn corta(&self) {
        self.oido().unwrap().abre(0);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use serde_json::json;
    use tokio_tungstenite::tungstenite::protocol::Role;

    #[tokio::test(start_paused = true)]
    async fn la_misma_secuencia_local_conserva_la_primera_venta() {
        let (c, o) = mesa_de_prueba();
        assert!(o.recibe(1, LIBRO));
        assert!(o.recibe(1, &LIBRO.replace("401.20", "405.20")));
        assert_eq!(c.libros(None).unwrap()[0]["askPrice"], "401.20");
    }

    #[tokio::test(start_paused = true)]
    async fn el_mismo_sello_no_corrige_un_indice_valido() {
        let o = abierto();
        o.rellena(&mirada(7., 8., (9., 10.)));
        assert!(o.recibe(0, INDICE_DE));
        assert!(o.recibe(0, &INDICE_DE.replace("400.25", "405.25")));
        assert_eq!(o.mirada().unwrap().indices[T], 400.25);
    }

    // De la documentación de Binance USD-M (Market y Public), con otro contrato
    const INDICE_DE: &str = r#"{"stream":"tslausdt@markPrice@1s","data":{"e":"markPriceUpdate","E":1562305380000,"s":"TSLAUSDT","p":"401.5","i":"400.25","P":"400.1","r":"0.0001","T":1562306400000}}"#;
    const TRATO: &str = r#"{"stream":"tslausdt@aggTrade","data":{"e":"aggTrade","E":123456789,"s":"TSLAUSDT","a":5933014,"p":"401.10","q":"1","f":100,"l":105,"T":123456785,"m":true}}"#;
    const LIBRO: &str = r#"{"stream":"!bookTicker","data":{"e":"bookTicker","u":400900217,"E":1568014460893,"T":1568014460891,"s":"TSLAUSDT","b":"401.00","B":"31.21","a":"401.20","A":"40.66"}}"#;
    const T: &str = "TSLAUSDT";

    #[tokio::test(start_paused = true)]
    async fn los_libros_de_la_mesa_son_de_su_ronda_y_caducan() {
        let nombres = ["QUIETOUSDT", T];
        assert_eq!(
            canales(2, &nombres),
            ["quietousdt@bookTicker", "tslausdt@bookTicker"]
        );
        let mut bolsa = Testnet::nueva("simulada", "simulado").unwrap();
        bolsa.canal = Some(Canal::default());
        bolsa.respuestas = Some(Mutex::default());
        let catalogo = json!({"symbols":[{"symbol":T},{"symbol":"QUIETOUSDT"}]});
        assert!(bolsa
            .en_usdc
            .set(contrato::EnUsdc::del_catalogo(&catalogo, false).unwrap())
            .is_ok());
        let canal = bolsa.canal().unwrap();
        let mut o = Oido::nuevo(&nombres);
        o.locales = Some(Mutex::default());
        let o = Arc::new(o);
        *abre(&canal.locales) = Some((o.clone(), JoinSet::new()));
        o.abre(1);
        assert!(canal.libros(None).is_none());
        let v = LIBRO.replace("!bookTicker", "tslausdt@bookTicker");
        assert!(o.recibe(1, &v));
        assert!(canal.libros(None).is_none(), "falta el que no ha cambiado");
        let de_red = json!([
            {"symbol":T, "bidPrice":"390","askPrice":"391"},
            {"symbol":"QUIETOUSDT","bidPrice":"7","askPrice":"8"},
            {"symbol":"AJENOUSDT","bidPrice":"1","askPrice":"2"}]);
        let responder = || {
            abre(bolsa.respuestas.as_ref().unwrap()).push_back((
                Metodo::Get,
                LIBROS,
                Ok(de_red.to_string()),
            ))
        };
        responder();
        assert_eq!(bolsa.datos(Dato::Libros).await.unwrap(), de_red);
        o.recibe(
            1,
            &v.replace("400900217", "400900216")
                .replace("401.00", "390.00"),
        );
        o.recibe(1, &v.replace("TSLAUSDT", "AJENOUSDT"));
        let libros = leer_libros(&bolsa.datos(Dato::Libros).await.unwrap(), 42).unwrap();
        assert!(abre(bolsa.respuestas.as_ref().unwrap()).is_empty());
        assert_eq!(libros.len(), 2);
        assert_eq!((libros[T].compra, libros[T].venta), (401.0, 401.2));
        assert_eq!(libros["QUIETOUSDT"].compra, 7.0);
        assert!(canal.mirada().is_none(), "no es el libro de la señal real");
        // Sin la hora por contrato, TSLA renovaría también el libro quieto.
        tokio::time::advance(Duration::from_millis(4_900)).await;
        assert!(o.recibe(1, &v.replace("400900217", "400900218")));
        let foto = leer_libros(&canal.libros(None).unwrap(), 10_000).unwrap();
        let (rapida, falta) = canal.filas_locales(None, true).unwrap();
        assert!(falta);
        assert_eq!(rapida.as_array().unwrap().len(), 1);
        assert_eq!(rapida[0]["symbol"], T);
        assert_eq!(foto["QUIETOUSDT"].hora_ms, 5_100);
        assert_eq!(foto[T].hora_ms, 10_000);
        tokio::time::advance(Duration::from_millis(101)).await;
        assert!(
            canal.libros(None).is_none(),
            "el otro contrato no rejuvenece"
        );
        tokio::time::advance(Duration::from_secs(10)).await;
        responder();
        assert_eq!(bolsa.datos(Dato::Libros).await.unwrap(), de_red);
        assert!(abre(bolsa.respuestas.as_ref().unwrap()).is_empty());
        assert!(canal.libros(None).is_none());
        o.abre(1);
        assert!(o.recibe(1, &v));
        assert!(
            canal.libros(None).is_none(),
            "después del corte falta la foto nueva"
        );
        canal.escuchar(&[], true);
        assert!(abre(&canal.locales).is_none());
    }

    fn mirada(precio: f64, indice: f64, libro: (f64, f64)) -> Mirada {
        let de = |x: f64| [(T, x), ("QUIETOUSDT", x)].map(|(s, x)| (s.to_owned(), x));
        Mirada {
            precios: de(precio).into(),
            indices: de(indice).into(),
            libros: Mapa::from([(T.to_owned(), libro)]),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn quien_sigue_los_precios_tampoco_usa_un_indice_viejo() {
        let c = Canal::falso(&mirada(7., 8., (9., 10.)));
        tokio::time::advance(Duration::from_millis(2_000)).await;
        let (m, mut cola) = c.sigue_precios(None).unwrap();
        assert_eq!(m.indices[T], 8.);
        tokio::time::advance(Duration::from_millis(1)).await;
        c.inyecta(json!({"e":"aggTrade","s":T,"a":10,"p":"9"}));
        assert!(cola.try_recv().unwrap().3.is_nan());
        let (m, _) = c.sigue_precios(None).unwrap();
        assert!(m.indices.is_empty() && m.precios[T] == 9.);
        assert!(c.mirada().unwrap().indices.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn un_cero_no_renueva_un_indice_caducado() {
        let mut m = mirada(7., 8., (9., 10.));
        m.precios.remove("QUIETOUSDT");
        let c = Canal::falso(&m);
        tokio::time::advance(Duration::from_millis(2001)).await;
        c.inyecta(json!({"e":"markPriceUpdate","s":T,"i":"0"}));
        assert!(!c.reciente().unwrap().0.indices.contains_key(T));
    }

    #[tokio::test(start_paused = true)]
    async fn el_indice_caduca_a_los_dos_segundos_y_lo_que_solo_llega_al_cambiar_no() {
        let mut inicial = mirada(7., 8., (9., 10.));
        inicial.precios.remove("QUIETOUSDT");
        let c = Canal::falso(&inicial);
        tokio::time::advance(Duration::from_millis(2000)).await;
        assert_eq!(c.reciente().unwrap().1, [false; 3]);
        tokio::time::advance(Duration::from_millis(1)).await;
        let (foto, falta) = c.reciente().unwrap();
        assert_eq!(falta, [false, true, false]);
        assert!(foto.indices.is_empty());
        assert_eq!((foto.precios[T], foto.libros[T]), (7., (9., 10.)));
        c.inyecta(json!({"e":"markPriceUpdate","s":T,"i":12.}));
        let (foto, falta) = c.reciente().unwrap();
        assert_eq!((falta, foto.indices[T]), ([false; 3], 12.));
        c.corta();
        assert!(c.reciente().is_none());
    }

    fn mesa_de_prueba() -> (Canal, Arc<Oido>) {
        let c = Canal::default();
        let mut o = Oido::nuevo(&[T]);
        o.locales = Some(Mutex::default());
        let o = Arc::new(o);
        *abre(&c.locales) = Some((o.clone(), JoinSet::new()));
        o.abre(1);
        (c, o)
    }

    #[tokio::test(start_paused = true)]
    async fn caducar_no_autoriza_un_libro_anterior() {
        let (c, o) = mesa_de_prueba();
        assert!(o.recibe(1, LIBRO));
        tokio::time::advance(Duration::from_millis(COTIZACION_VIEJA_MS)).await;
        assert!(c.libros(None).is_none());
        assert!(o.recibe(1, &LIBRO.replace("400900217", "400900216")));
        assert!(c.libros(None).is_none());
        o.abre(1);
        assert!(o.recibe(1, &LIBRO.replace("400900217", "400900216")));
        assert!(c.libros(None).is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn el_aviso_prevalece_en_la_respuesta_en_curso() {
        let (c, o) = mesa_de_prueba();
        let pedido = Instant::now();
        tokio::time::advance(Duration::from_millis(10)).await;
        assert!(o.recibe(1, &LIBRO.replace("401.00", "0.00")));
        let mut datos = json!([{"symbol":T,"bidPrice":"401","askPrice":"401.20"},
                               {"symbol":"OTRAUSDT","bidPrice":"1","askPrice":"2"}]);
        c.actualiza_respuesta(&mut datos, pedido);
        let libros = leer_libros(&datos, 100).unwrap();
        assert!(!libros.contains_key(T));
        assert_eq!(libros["OTRAUSDT"].compra, 1.);
    }

    #[tokio::test(start_paused = true)]
    async fn la_foto_inicial_no_resucita_la_compra() {
        let o = abierto();
        assert!(o.recibe(1, &LIBRO.replace("401.00", "0.00")));
        o.rellena(&mirada(401.1, 401., (401., 401.2)));
        assert!(!o.mirada().unwrap().libros.contains_key(T));
    }

    fn abierto() -> Oido {
        let o = Oido::nuevo(&["QUIETOUSDT", T]);
        o.abre(0);
        o.abre(1);
        o
    }

    #[tokio::test(start_paused = true)]
    async fn el_segundo_exige_las_tres_voces_y_vuelve_sin_esperar_quince() {
        let c = Canal::default();
        let real = Arc::new(abierto());
        *abre(&c.oido) = Some((real.clone(), JoinSet::new()));
        let mut local = Oido::nuevo(&[T]);
        local.locales = Some(Mutex::default());
        let local = Arc::new(local);
        *abre(&c.locales) = Some((local.clone(), JoinSet::new()));
        let senal = || {
            assert!(real.recibe(0, INDICE_DE) && real.recibe(1, LIBRO));
            c.rellena(&mirada(7.0, 8.0, (9.0, 10.0)));
        };
        let cuenta = || {
            let mut p = abre(&c.privada);
            p.latido();
            p.foto = Some((Instant::now(), Cuenta::default()));
        };
        senal();
        cuenta();
        assert_eq!(c.cada(), 5000);
        assert!(local.recibe(1, LIBRO));
        assert_eq!(c.cada(), 1000);
        let _ = c.cuenta(0, 1);
        assert_eq!(c.cada(), 1000, "medir el tráfico no apaga el canal");
        real.abre(0);
        real.recibe(0, r#"{"result":null,"id":1}"#);
        c.rellena(&mirada(7.0, 8.0, (9.0, 10.0)));
        assert_eq!(
            c.cada(),
            5000,
            "confirmar la suscripción no es recibir precios"
        );
        senal();
        assert_eq!(c.cada(), 1000);
        tokio::time::advance(Duration::from_secs(4)).await;
        senal();
        assert_eq!(c.cada(), 5000, "cuenta muda");
        cuenta();
        assert_eq!(c.cada(), 1000);
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(c.cada(), 5000, "libro viejo");
        assert!(local.recibe(1, &LIBRO.replace("400900217", "400900218")));
        assert_eq!(c.cada(), 1000);
        real.hablan[0].store(0, Relaxed);
        c.pregunta();
        assert_eq!(c.cada(), 5000, "señal cortada");
        senal();
        assert_eq!(c.cada(), 1000);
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
    async fn el_trato_reinicia_solo_con_su_ruta() {
        let o = abierto();
        o.rellena(&mirada(7., 8., (9., 10.)));
        assert!(o.recibe(0, TRATO));
        let otro = TRATO
            .replace("5933014", "5")
            .replace("401.10", "405.10")
            .replace("123456785", "123456795")
            .replace("123456789", "123456799");
        o.abre(1);
        o.rellena(&mirada(7., 8., (9., 10.)));
        assert!(o.recibe(0, &otro));
        assert_eq!(o.mirada().unwrap().precios[T], 401.10);
        o.abre(0);
        o.rellena(&mirada(7., 8., (9., 10.)));
        assert!(o.recibe(0, &otro));
        assert_eq!(o.mirada().unwrap().precios[T], 405.10);
    }

    #[tokio::test(start_paused = true)]
    async fn cero_no_consume_el_sello_del_indice_valido() {
        let o = abierto();
        o.rellena(&mirada(7., 8., (9., 10.)));
        assert!(o.recibe(0, &INDICE_DE.replace("400.25", "0")));
        assert!(o.recibe(0, INDICE_DE));
        assert_eq!(o.mirada().unwrap().indices[T], 400.25);
    }

    #[tokio::test(start_paused = true)]
    async fn un_libro_atrasado_no_estrecha_el_hueco() {
        let o = abierto();
        o.rellena(&mirada(7., 8., (9., 10.)));
        let nuevo = LIBRO
            .replace("400900217", "400900218")
            .replace("401.20", "405.20");
        assert!(o.recibe(1, &nuevo) && o.recibe(1, LIBRO));
        assert_eq!(o.mirada().unwrap().libros[T], (401., 405.20));
    }

    #[tokio::test(start_paused = true)]
    async fn tras_un_corte_el_libro_puede_volver_a_empezar_su_cuenta() {
        let o = abierto();
        o.rellena(&mirada(7., 8., (9., 10.)));
        assert!(o.recibe(1, LIBRO));
        o.abre(1);
        o.rellena(&mirada(7., 8., (9., 10.)));
        let otro = LIBRO.replace("400900217", "5").replace("401.20", "405.20");
        assert!(o.recibe(1, &otro));
        assert_eq!(o.mirada().unwrap().libros[T], (401., 405.20));
    }

    /// El caso que debe fallar: que un lado que llega vacío deje el precio de antes. Lo vio el revisor de GitHub.
    #[tokio::test(start_paused = true)]
    async fn un_lado_del_libro_que_llega_vacio_se_olvida() {
        let o = abierto();
        o.rellena(&mirada(402.10, 402.00, (402.00, 402.20)));
        let (tx, mut rx) = mpsc::channel(8);
        *abre(&o.cambios) = Some(tx);
        let vacio = LIBRO.replace(r#""b":"401.00""#, r#""b":"0.00""#);
        assert!(o.recibe(1, &vacio));
        assert!(!o.mirada().unwrap().libros.contains_key(T));
        let (compra, venta) = rx.try_recv().unwrap().4;
        assert!(compra.is_nan() && venta == 401.20, "{compra} {venta}");
        assert!(o.recibe(1, LIBRO));
        assert_eq!(o.mirada().unwrap().libros[T], (401.00, 401.20));
    }

    #[tokio::test(start_paused = true)]
    async fn el_indice_atrasado_no_reemplaza_al_nuevo() {
        let o = abierto();
        o.rellena(&mirada(7., 8., (9., 10.)));
        let nuevo = INDICE_DE
            .replace("5380000", "5381000")
            .replace("400.25", "405.25");
        assert!(o.recibe(0, &nuevo) && o.recibe(0, INDICE_DE));
        assert_eq!(o.mirada().unwrap().indices[T], 405.25);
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
