//! Avisos al celular por ntfy y Telegram. Sólo se envían textos predeterminados.
//! Cada entrega tiene un máximo de tres intentos por medio.
//!
//! El latido es para cuando el portátil se apaga de golpe y ya no puede avisar:
//! se deja en ntfy un mensaje para dentro de un rato, y mientras el portátil
//! viva lo va retrasando. Si deja de hacerlo, el mensaje sale solo.

use super::casa::pide;
use super::libro::Mensaje;
use super::senales::{Prisa, SE_NOTO};
use super::{HORA, MINUTO};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::{io, thread};

const ESPERA: i32 = 15_000;
/// Cada cuánto se retrasa el latido; salta a los `SE_NOTO`. ntfy deja mandar
/// 250 mensajes al día: esto gasta 180 y deja cinco minutos para reintentar.
const LATE: u64 = 8 * MINUTO;
/// Con tantos en un día, el latido se calla: el resto es para los avisos.
const TOPE: u32 = 230;
const DIA: u64 = 24 * HORA;
/// Un aviso más viejo que esto ya no sirve.
const CADUCA: u64 = 6 * HORA;
const INTENTOS: u8 = 3;

/// Adónde se manda. Las direcciones sólo cambian en las pruebas.
#[derive(Clone, PartialEq)]
pub struct Destinos {
    pub ntfy: String,
    /// El nombre del canal: quien lo sepa puede leerlo.
    pub canal: String,
    pub telegram: String,
    /// La clave del bot del proyecto y a quién escribe. Aquí sólo se manda: si
    /// dos programas leen los mensajes de un bot, se los quitan el uno al otro.
    pub clave: String,
    pub chat: String,
    /// El tema del chat donde va lo del portátil, para no mezclarlo.
    pub tema: String,
}

/// Sin la clave ni el nombre del canal: que no puedan acabar en un registro.
impl std::fmt::Debug for Destinos {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Destinos")
            .field("ntfy", &self.ntfy)
            .field("telegram", &self.telegram)
            .finish_non_exhaustive()
    }
}

impl Default for Destinos {
    fn default() -> Self {
        Destinos {
            ntfy: "https://ntfy.sh/".into(),
            canal: String::new(),
            telegram: "https://api.telegram.org/".into(),
            clave: String::new(),
            chat: String::new(),
            tema: String::new(),
        }
    }
}

enum Pide {
    Di(Mensaje),
    Cambia(Destinos),
    Late,
    /// Al pasar a silencio se descarta la cola sin hacer envíos de despedida.
    Calla,
    /// Se cierra a propósito: que no salte el latido.
    Adios,
}

/// Cómo va cada camino.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Camino {
    /// La última vez que salió bien, y lo que falló después.
    pub bien: Option<u64>,
    pub fallo: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Estado {
    pub ntfy: Camino,
    pub telegram: Camino,
    /// El tema de ese chat; sin número si no se pudo crear, y cuándo se intentó.
    pub tema: Option<(String, Option<i64>, u64)>,
    pub esperan: usize,
    /// El último latido mandado y aún sin quitar.
    pub latido: Option<u64>,
    /// El día y cuántos van por ntfy: su cuenta empieza a medianoche UTC.
    pub hoy: (u64, u32),
}

impl Estado {
    pub fn json(&self) -> Value {
        json!({"tema": self.tema, "latido": self.latido, "hoy": self.hoy})
    }

    pub fn de(v: &Value) -> Self {
        let (hoy, tema) = (&v["hoy"], &v["tema"]);
        Estado {
            tema: tema[0]
                .as_str()
                .map(|chat| (chat.into(), tema[1].as_i64(), tema[2].as_u64().unwrap_or(0))),
            latido: v["latido"].as_u64(),
            hoy: (
                hoy[0].as_u64().unwrap_or(0),
                hoy[1].as_u64().unwrap_or(0) as u32,
            ),
            ..Estado::default()
        }
    }
}

pub struct Canal {
    pide: Sender<Pide>,
    estado: Arc<Mutex<Estado>>,
    hilo: Option<thread::JoinHandle<()>>,
}

impl Canal {
    /// `estado`: lo que quedó de la última vez.
    pub fn enciende(destinos: Destinos, estado: Estado) -> io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let estado = Arc::new(Mutex::new(estado));
        let suyo = Arc::clone(&estado);
        let hilo = thread::Builder::new()
            .name("canal".into())
            .spawn(move || Cartero::nuevo(destinos, suyo).trabaja(&rx))?;
        Ok(Canal {
            pide: tx,
            estado,
            hilo: Some(hilo),
        })
    }

    pub fn di(&self, m: Mensaje) {
        let _ = self.pide.send(Pide::Di(m));
    }

    pub fn cambia(&self, d: Destinos) {
        let _ = self.pide.send(Pide::Cambia(d));
    }

    pub fn late(&self) {
        let _ = self.pide.send(Pide::Late);
    }

    pub fn estado(&self) -> Estado {
        mira(&self.estado).clone()
    }

    pub fn calla(self) {
        self.termina(Pide::Calla);
    }

    pub fn adios(self) {
        self.termina(Pide::Adios);
    }

    fn termina(mut self, orden: Pide) {
        let _ = self.pide.send(orden);
        if let Some(hilo) = self.hilo.take() {
            let _ = hilo.join();
        }
    }
}

fn mira(estado: &Mutex<Estado>) -> MutexGuard<'_, Estado> {
    estado.lock().unwrap_or_else(|e| e.into_inner())
}

struct Carta {
    mensaje: Mensaje,
    por_ntfy: bool,
    por_telegram: bool,
    intentos: u8,
}

struct Cartero {
    destinos: Destinos,
    estado: Arc<Mutex<Estado>>,
    cola: VecDeque<Carta>,
    fallos_latido: u8,
    /// No se insiste antes de esto, y cuánto se esperó la última vez.
    calla: Instant,
    espera: Duration,
}

fn ya() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Le pide algo a Telegram. El fallo nunca lleva la dirección: tiene la clave
/// dentro.
fn telegram(d: &Destinos, metodo: &str, v: &Value) -> Result<Value, String> {
    let url = format!("{}bot{}/{metodo}", d.telegram, d.clave);
    let (codigo, dice) = pide(&url, Some(&v.to_string()), ESPERA).map_err(|e| e.to_string())?;
    let mut r: Value = serde_json::from_str(&dice).unwrap_or_default();
    if codigo == 200 {
        return Ok(r["result"].take());
    }
    let porque = r["description"].as_str().unwrap_or_default();
    Err(format!("contestó {codigo}. {porque}").replace(&d.clave, "…"))
}

/// Un destino es un identificador, nunca una ruta ni un enlace.
fn identificador(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn telegram_configurado(d: &Destinos) -> bool {
    let chat = d.chat.parse::<i64>().is_ok() || d.chat.strip_prefix('@').is_some_and(identificador);
    chat && !d.clave.is_empty() && d.clave.split(':').all(identificador)
}

/// Lo que se le manda a ntfy.
fn para_ntfy(d: &Destinos, m: &Mensaje, ahora: u64) -> Value {
    let (prioridad, dibujo) = match m.prisa {
        Prisa::Ya => (5, "rotating_light"),
        Prisa::Pronto => (4, "warning"),
        Prisa::Ojo => (3, "eyes"),
        Prisa::Nada => (2, "white_check_mark"),
    };
    let (titulo, texto) = partes(m, ahora);
    json!({
        "topic": d.canal, "title": titulo, "message": texto,
        "priority": prioridad, "tags": [dibujo],
    })
}

/// Ni el título ni el detalle local pasan directamente al transporte.
/// Los avisos de proyectos y las señales nuevas usan el texto genérico.
fn partes(m: &Mensaje, ahora: u64) -> (&'static str, String) {
    let (titulo, cuerpo) = if m.prisa == Prisa::Nada && m.texto.is_empty() {
        ("Arreglado", "Se resolvió una incidencia del portátil.")
    } else {
        match m.titulo.as_str() {
            "Prueba de aviso" => ("Prueba de aviso", "Este es un aviso de prueba."),
            "La batería se acaba" => ("La batería se acaba", "Conecta el cargador ahora."),
            "Queda poca batería" => ("Queda poca batería", "Conecta el cargador pronto."),
            "El portátil está sin corriente" => (
                "El portátil está sin corriente",
                "Comprueba la conexión eléctrica.",
            ),
            "El cargador no alcanza" => {
                ("El cargador no alcanza", "Revisa el cargador y el cable.")
            }
            "El portátil está muy caliente" => (
                "El portátil está muy caliente",
                "Despeja las rejillas de ventilación.",
            ),
            "La memoria se está llenando" => (
                "La memoria se está llenando",
                "Revisa el uso de memoria en el portátil.",
            ),
            "El procesador no da abasto" => (
                "El procesador no da abasto",
                "Revisa el uso del procesador en el portátil.",
            ),
            "Algo está llenando el disco" => (
                "Algo está llenando el disco",
                "Revisa qué está ocupando espacio.",
            ),
            "Queda poco disco" => (
                "Queda poco disco",
                "Comprueba el espacio libre en el portátil.",
            ),
            "El disco puede romperse" => ("El disco puede romperse", "Haz una copia de seguridad."),
            "La grabación del mercado se paró" => (
                "La grabación del mercado se paró",
                "Comprueba la grabación en el portátil.",
            ),
            "El portátil se apagó de golpe" => (
                "El portátil se apagó de golpe",
                "Comprueba que los programas hayan vuelto a funcionar.",
            ),
            "El portátil se reinició" => (
                "El portátil se reinició",
                "Comprueba que los programas hayan vuelto a funcionar.",
            ),
            "El portátil se durmió" => {
                ("El portátil se durmió", "Revisa los programas al reanudar.")
            }
            "Volvió internet" => (
                "Volvió internet",
                "Comprueba que los programas hayan recuperado la conexión.",
            ),
            "Vuelvo a vigilar el portátil" => (
                "Vuelvo a vigilar el portátil",
                "La vigilancia se ha reanudado.",
            ),
            "Windows quiere reiniciar" => (
                "Windows quiere reiniciar",
                "Revisa las actualizaciones pendientes.",
            ),
            _ => (
                "Revisa el portátil",
                "Una tarea requiere atención. Consulta el panel local.",
            ),
        }
    };
    let mut texto = cuerpo.to_owned();
    if ahora.saturating_sub(m.hora) > 5 * MINUTO {
        texto.push_str(" Aviso demorado.");
    }
    (titulo, texto)
}

fn el_latido(d: &Destinos) -> Value {
    let minutos = SE_NOTO / MINUTO;
    json!({
        "topic": d.canal, "sequence_id": "latido", "delay": format!("{minutos}m"),
        "title": "El portátil no contesta",
        "message": format!("Lleva {minutos} minutos sin dar señales. Puede estar apagado o sin internet."),
        "priority": 5, "tags": ["rotating_light"],
    })
}

fn sirvio(r: io::Result<(u16, String)>) -> Result<(), String> {
    match r {
        Ok((200..=299, _)) => Ok(()),
        Ok((429, _)) => Err("demasiados mensajes por hoy".into()),
        Ok((codigo, _)) => Err(format!("contestó {codigo}")),
        Err(e) => Err(e.to_string()),
    }
}

impl Cartero {
    fn nuevo(destinos: Destinos, estado: Arc<Mutex<Estado>>) -> Self {
        Cartero {
            destinos,
            estado,
            cola: VecDeque::new(),
            fallos_latido: 0,
            calla: Instant::now(),
            espera: Duration::from_secs(15),
        }
    }

    fn trabaja(mut self, rx: &Receiver<Pide>) {
        loop {
            match rx.recv_timeout(Duration::from_secs(5)) {
                Ok(Pide::Di(mensaje)) => self.cola.push_back(Carta {
                    intentos: 0,
                    por_ntfy: identificador(&self.destinos.canal),
                    por_telegram: telegram_configurado(&self.destinos),
                    mensaje,
                }),
                Ok(Pide::Cambia(d)) => {
                    if d != self.destinos {
                        if d.canal != self.destinos.canal {
                            self.quita_el_latido();
                            self.fallos_latido = 0;
                        }
                        // Un pendiente del destino anterior nunca pasa al nuevo.
                        self.cola.clear();
                        mira(&self.estado).esperan = 0;
                        self.destinos = d;
                    }
                }
                Ok(Pide::Late) => {}
                Ok(Pide::Calla) => return,
                Ok(Pide::Adios) | Err(RecvTimeoutError::Disconnected) => break self.despide(),
                Err(RecvTimeoutError::Timeout) => {}
            }
            if Instant::now() >= self.calla {
                let entregas = self.reparte();
                let bien = self.late() && entregas;
                self.espera = if bien {
                    Duration::from_secs(15)
                } else {
                    self.calla = Instant::now() + self.espera;
                    (self.espera * 2).min(Duration::from_secs(600))
                };
            }
        }
    }

    fn apunta(&self, de: fn(&mut Estado) -> &mut Camino, r: Result<(), String>) -> bool {
        let mut e = mira(&self.estado);
        e.esperan = self.cola.len();
        let c = de(&mut e);
        let bien = r.is_ok();
        c.fallo = r.err();
        if bien {
            c.bien = Some(ya());
        }
        bien
    }

    fn por_ntfy(&self, v: &Value) -> bool {
        let r = sirvio(pide(&self.destinos.ntfy, Some(&v.to_string()), ESPERA));
        if r.is_ok() {
            let mut e = mira(&self.estado);
            let dia = ya() / DIA;
            e.hoy = (dia, if e.hoy.0 == dia { e.hoy.1 + 1 } else { 1 });
        }
        self.apunta(|e| &mut e.ntfy, r)
    }

    /// El tema donde va lo del portátil. Si no lo hay, lo crea; si no lo dejan
    /// crear, va al chat y se prueba otra vez al día siguiente.
    fn tema(&self) -> Option<i64> {
        let d = &self.destinos;
        if d.tema.is_empty() {
            return None;
        }
        if let Some((chat, id, cuando)) = &mira(&self.estado).tema
            && *chat == d.chat
            && (id.is_some() || ya().saturating_sub(*cuando) < DIA)
        {
            return *id;
        }
        let pide = json!({"chat_id": d.chat, "name": "Portátil"});
        let id = telegram(d, "createForumTopic", &pide)
            .ok()
            .and_then(|r| r["message_thread_id"].as_i64());
        mira(&self.estado).tema = Some((d.chat.clone(), id, ya()));
        id
    }

    fn por_telegram(&self, m: &Mensaje, calla: bool) -> bool {
        let d = &self.destinos;
        let dibujo = match m.prisa {
            Prisa::Ya => "🚨",
            Prisa::Pronto => "⚠️",
            Prisa::Ojo => "👀",
            Prisa::Nada => "✅",
        };
        let (titulo, texto) = partes(m, ya());
        let mut v = json!({
            "chat_id": d.chat, "text": format!("{dibujo} {titulo}\n{texto}"),
            "disable_notification": calla,
        });
        let tema = self.tema();
        if let Some(id) = tema {
            v["message_thread_id"] = json!(id);
        }
        let r = telegram(d, "sendMessage", &v);
        if tema.is_some() && r.as_ref().is_err_and(|e| e.contains("thread")) {
            // El siguiente intento ya cuenta para el límite de esta carta.
            mira(&self.estado).tema = Some((d.chat.clone(), None, ya()));
        }
        self.apunta(|e| &mut e.telegram, r.map(drop))
    }

    /// Manda lo que espera, en orden. `false` si algo no salió.
    fn reparte(&mut self) -> bool {
        while let Some(mut c) = self.cola.pop_front() {
            let ahora = ya();
            if ahora.saturating_sub(c.mensaje.hora) > CADUCA {
                continue;
            }
            c.intentos += 1;
            if c.por_ntfy {
                c.por_ntfy = !self.por_ntfy(&para_ntfy(&self.destinos, &c.mensaje, ahora));
                if !c.por_ntfy {
                    self.fallos_latido = 0;
                }
            }
            if c.por_telegram {
                // Si ya sonó por ntfy, que no suene dos veces.
                let calla = c.mensaje.prisa <= Prisa::Ojo
                    || (identificador(&self.destinos.canal) && !c.por_ntfy);
                c.por_telegram = !self.por_telegram(&c.mensaje, calla);
            }
            if c.por_ntfy || c.por_telegram {
                if c.intentos < INTENTOS {
                    self.cola.push_front(c);
                }
                mira(&self.estado).esperan = self.cola.len();
                return false;
            }
        }
        mira(&self.estado).esperan = 0;
        true
    }

    fn late(&mut self) -> bool {
        let Estado { latido, hoy, .. } = mira(&self.estado).clone();
        // Tras tres fallos se espera un aviso ntfy exitoso o un cambio de destino.
        if !identificador(&self.destinos.canal) || self.fallos_latido >= INTENTOS {
            return true;
        }
        if hoy.0 == ya() / DIA && hoy.1 >= TOPE {
            self.quita_el_latido();
            return true;
        }
        if latido.is_some_and(|l| ya().saturating_sub(l) < LATE) {
            return true;
        }
        let bien = self.por_ntfy(&el_latido(&self.destinos));
        if bien {
            self.fallos_latido = 0;
            mira(&self.estado).latido = Some(ya());
        } else {
            self.fallos_latido += 1;
        }
        bien
    }

    fn quita_el_latido(&self) {
        let d = &self.destinos;
        if mira(&self.estado).latido.take().is_none() || !identificador(&d.canal) {
            return;
        }
        let url = format!("{}{}/latido/delete", d.ntfy, d.canal);
        let _ = sirvio(pide(&url, None, ESPERA));
    }

    fn despide(self) {
        self.quita_el_latido();
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// Contesta a todo lo que le pidan y lo apunta: (primera línea, cuerpo).
    type Pedidos = Arc<Mutex<Vec<(String, Value)>>>;

    fn servidor(
        responde: impl Fn(&str, usize) -> (u16, String) + Send + 'static,
    ) -> (String, Pedidos) {
        let oido = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", oido.local_addr().unwrap());
        let pedidos = Pedidos::default();
        let suyos = Arc::clone(&pedidos);
        thread::spawn(move || {
            for c in oido.incoming() {
                let mut c = c.unwrap();
                let (mut todo, mut v) = (Vec::new(), [0; 4096]);
                let (primera, cuerpo) = loop {
                    let n = c.read(&mut v).unwrap();
                    todo.extend(&v[..n]);
                    let t = String::from_utf8_lossy(&todo).to_string();
                    let largo = t
                        .lines()
                        .find_map(|l| l.strip_prefix("Content-Length: ")?.trim().parse().ok())
                        .unwrap_or(0);
                    if let Some((cabeza, cuerpo)) = t.split_once("\r\n\r\n")
                        && cuerpo.len() >= largo
                    {
                        break (cabeza.lines().next().unwrap().to_owned(), cuerpo.to_owned());
                    }
                };
                let mut p = suyos.lock().unwrap();
                let (codigo, texto) = responde(&primera, p.len());
                p.push((primera, serde_json::from_str(&cuerpo).unwrap_or_default()));
                drop(p);
                let _ = write!(
                    c,
                    "HTTP/1.1 {codigo} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{texto}",
                    texto.len()
                );
            }
        });
        (url, pedidos)
    }

    fn mensaje(prisa: Prisa) -> Mensaje {
        Mensaje {
            hora: ya(),
            prisa,
            titulo: "Queda poca batería".into(),
            texto: "Queda el 24 %.".into(),
        }
    }

    fn enciende(d: Destinos) -> Canal {
        Canal::enciende(d, Estado::default()).unwrap()
    }

    fn espera(que: impl Fn() -> bool) {
        let empieza = Instant::now();
        while !que() {
            assert!(empieza.elapsed() < Duration::from_secs(40), "no llegó");
            thread::sleep(Duration::from_millis(50));
        }
    }

    #[test]
    fn lo_que_se_imprime_no_lleva_la_clave_ni_el_canal() {
        let d = Destinos {
            canal: "CANAL".into(),
            clave: "CLAVE".into(),
            chat: "CHAT".into(),
            tema: "TEMA".into(),
            ..Destinos::default()
        };
        let sale = format!("{d:?}");
        let secretos = ["CANAL", "CLAVE", "CHAT", "TEMA"];
        assert!(secretos.iter().all(|x| !sale.contains(x)), "{sale}");
    }

    #[test]
    fn llega_por_los_dos_y_solo_suena_uno() {
        let (url, pedidos) = servidor(|que, _| {
            let r = if que.contains("createForumTopic") {
                r#"{"ok":true,"result":{"message_thread_id":55,"name":"Portátil"}}"#
            } else {
                r#"{"ok":true,"result":{}}"#
            };
            (200, r.into())
        });
        let canal = enciende(Destinos {
            ntfy: url.clone(),
            canal: "mio".into(),
            telegram: url,
            clave: "CLAVE".into(),
            chat: "77".into(),
            tema: r"D:\carpeta_privada".into(),
        });
        canal.late();
        espera(|| pedidos.lock().unwrap().len() == 1);
        canal.di(mensaje(Prisa::Ya));
        espera(|| pedidos.lock().unwrap().len() == 4);
        let mut privado = mensaje(Prisa::Ojo);
        privado.titulo = "carpeta_privada: se paró una tarea".into();
        privado.texto = r"D:\carpeta_privada y 17 posiciones abiertas".into();
        canal.di(privado);
        espera(|| pedidos.lock().unwrap().len() == 6 && canal.estado().telegram.bien.is_some());
        let quedo = canal.estado();
        assert!(quedo.ntfy.bien.is_some() && quedo.telegram.bien.is_some());
        let otra_vez = Estado::de(&quedo.json());
        assert!(matches!(&otra_vez.tema, Some((chat, Some(55), _)) if chat == "77"));
        canal.adios();
        let p = pedidos.lock().unwrap();
        let rutas: Vec<&str> = p.iter().map(|x| x.0.split(' ').nth(1).unwrap()).collect();
        assert_eq!(
            rutas,
            [
                "/",
                "/",
                "/botCLAVE/createForumTopic",
                "/botCLAVE/sendMessage",
                "/",
                "/botCLAVE/sendMessage",
                "/mio/latido/delete"
            ]
        );
        let latido = &p[0].1;
        assert_eq!(
            (&latido["sequence_id"], &latido["delay"]),
            (&json!("latido"), &json!("13m"))
        );
        assert_eq!(
            latido["message"],
            "Lleva 13 minutos sin dar señales. Puede estar apagado o sin internet."
        );
        let aviso = &p[1].1;
        assert_eq!(aviso["priority"], 5);
        assert_eq!(aviso["topic"], "mio");
        assert!(aviso.get("click").is_none());
        assert_eq!(aviso["message"], "Conecta el cargador pronto.");
        assert_eq!(p[2].1["name"], "Portátil");
        let enviados = format!("{p:?}");
        assert!(!enviados.contains("carpeta_privada") && !enviados.contains("17 posiciones"));
        let telegram = &p[3].1;
        assert_eq!(
            (&telegram["chat_id"], &telegram["message_thread_id"]),
            (&json!("77"), &json!(55))
        );
        assert_eq!(telegram["disable_notification"], true);
        assert_eq!(
            telegram["text"],
            "🚨 Queda poca batería\nConecta el cargador pronto."
        );
    }

    #[test]
    fn sin_temas_escribe_en_el_chat_de_siempre() {
        let mal = |porque: &str| (400, json!({"ok": false, "description": porque}).to_string());
        // Primero no le dejan crear el tema; después lo tenía y lo borraron.
        for tema in [None, Some(("77".to_owned(), Some(55), ya()))] {
            let borrado = tema.is_some();
            let (url, pedidos) = servidor(move |que, van| {
                if que.contains("createForumTopic") {
                    mal("Bad Request: the chat is not a forum")
                } else if borrado && van == 0 {
                    mal("Bad Request: message thread not found")
                } else {
                    (200, "{}".into())
                }
            });
            let d = Destinos {
                telegram: url,
                clave: "C".into(),
                chat: "77".into(),
                tema: "Portátil".into(),
                ..Destinos::default()
            };
            let estado = Estado {
                tema,
                ..Estado::default()
            };
            let canal = Canal::enciende(d, estado).unwrap();
            canal.di(mensaje(Prisa::Ya));
            espera(|| canal.estado().telegram.bien.is_some());
            // El siguiente ya no lo intenta: hasta mañana no.
            canal.di(mensaje(Prisa::Pronto));
            espera(|| pedidos.lock().unwrap().len() == 3);
            canal.adios();
            let p = pedidos.lock().unwrap();
            assert_eq!(p.len(), 3, "{p:?}");
            assert!(p[1].1["message_thread_id"].is_null() && p[2].1["message_thread_id"].is_null());
            assert_eq!(p[1].1["disable_notification"], false);
        }
    }

    #[test]
    fn si_ntfy_falla_suena_telegram_y_despues_se_insiste() {
        let (roto, a_ntfy) = servidor(|_, van| {
            if van < 1 {
                (500, String::new())
            } else {
                (200, "{}".into())
            }
        });
        let (url, a_telegram) = servidor(|_, _| (200, "{}".into()));
        let canal = enciende(Destinos {
            ntfy: roto,
            canal: "mio".into(),
            telegram: url,
            clave: "C".into(),
            chat: "9".into(),
            ..Destinos::default()
        });
        canal.di(mensaje(Prisa::Ya));
        espera(|| a_telegram.lock().unwrap().len() == 1);
        assert_eq!(
            a_telegram.lock().unwrap()[0].1["disable_notification"],
            false
        );
        espera(|| {
            let e = canal.estado();
            e.ntfy.bien.is_some() && e.esperan == 0
        });
        assert_eq!(canal.estado().esperan, 0);
        // A Telegram no se le repite aunque a ntfy sí.
        assert_eq!(a_telegram.lock().unwrap().len(), 1);
        canal.adios();
        let n = a_ntfy.lock().unwrap();
        assert_eq!(
            n.iter()
                .filter(|(_, v)| v["title"] == "Queda poca batería")
                .count(),
            2
        );
    }

    #[test]
    fn el_latido_no_se_come_los_avisos() {
        let (url, pedidos) = servidor(|_, _| (200, "{}".into()));
        let dia = ya() / DIA;
        let con = |latido, van| {
            let d = Destinos {
                ntfy: url.clone(),
                canal: "mio".into(),
                ..Destinos::default()
            };
            let estado = Estado {
                latido,
                hoy: (dia, van),
                ..Estado::default()
            };
            let antes = pedidos.lock().unwrap().len();
            let canal = Canal::enciende(d, Estado::de(&estado.json())).unwrap();
            canal.di(mensaje(Prisa::Ya));
            espera(|| canal.estado().ntfy.bien.is_some());
            canal.late();
            // Una vuelta más, para ver si además late.
            canal.di(mensaje(Prisa::Ojo));
            let avisos = || {
                let p = pedidos.lock().unwrap();
                p[antes..].iter().filter(|x| x.1["priority"] == 3).count()
            };
            espera(|| avisos() == 1);
            let quedo = canal.estado();
            let p = pedidos.lock().unwrap()[antes..].to_vec();
            canal.adios();
            let rutas: Vec<_> = p
                .iter()
                .map(|x| match x.1["sequence_id"].as_str() {
                    Some(_) => "late",
                    None if x.0.contains("delete") => "calla",
                    None => "avisa",
                })
                .collect();
            (rutas, quedo.latido.is_some())
        };
        // Abrirlo otra vez no gasta un latido si el último es reciente.
        let (rutas, late) = con(Some(ya() - MINUTO), 3);
        assert_eq!((rutas, late), (vec!["avisa", "avisa"], true));
        // Cerca del tope lo quita y los avisos siguen saliendo.
        let (rutas, late) = con(Some(ya() - 9 * MINUTO), TOPE);
        assert_eq!((rutas, late), (vec!["avisa", "calla", "avisa"], false));
        // Si ya tocaba y hay sitio, late.
        let (rutas, late) = con(Some(ya() - 9 * MINUTO), 3);
        assert_eq!((rutas, late), (vec!["avisa", "late", "avisa"], true));
    }

    #[test]
    fn sin_destinos_no_manda_nada_ni_se_queja() {
        let canal = enciende(Destinos::default());
        canal.di(mensaje(Prisa::Ya));
        canal.adios();
    }

    #[test]
    fn ni_las_rutas_ni_la_cuenta_salen_en_los_avisos() {
        let mut m = mensaje(Prisa::Pronto);
        m.texto = r"D:\carpeta_privada y 17 posiciones abiertas".into();
        m.titulo = "Queda poco disco".into();
        let d = Destinos {
            canal: "prueba".into(),
            ..Destinos::default()
        };
        let v = para_ntfy(&d, &m, m.hora);
        assert_eq!(
            v["message"], "Comprueba el espacio libre en el portátil.",
            "salieron datos locales en el aviso"
        );
        assert!(v.get("click").is_none());
        m.titulo = "carpeta_privada: se paró el programa".into();
        assert_eq!(
            partes(&m, m.hora),
            (
                "Revisa el portátil",
                "Una tarea requiere atención. Consulta el panel local.".into()
            )
        );
        assert_eq!(
            partes(&m, m.hora + 40 * MINUTO).1,
            "Una tarea requiere atención. Consulta el panel local. Aviso demorado."
        );
        m.texto.clear();
        assert_eq!(partes(&m, m.hora).0, "Revisa el portátil");
        m.prisa = Prisa::Nada;
        assert_eq!(
            partes(&m, m.hora),
            (
                "Arreglado",
                "Se resolvió una incidencia del portátil.".into()
            )
        );
        assert!(!identificador(r"D:\privado"));
        assert!(!identificador("carpeta/subcarpeta"));
        assert!(!identificador("tema?dato=17"));
    }

    #[test]
    fn tras_tres_fallos_se_deja_de_insistir() {
        let (url, pedidos) = servidor(|_, _| (503, "{}".into()));
        let destinos = Destinos {
            ntfy: url.clone(),
            canal: "prueba".into(),
            telegram: url,
            clave: "FICTICIA".into(),
            chat: "77".into(),
            ..Destinos::default()
        };
        let mut cartero = Cartero::nuevo(destinos, Arc::default());
        cartero.cola.push_back(Carta {
            mensaje: mensaje(Prisa::Ya),
            por_ntfy: true,
            por_telegram: true,
            intentos: 0,
        });
        for _ in 0..5 {
            cartero.reparte();
            cartero.late();
        }
        assert!(cartero.cola.is_empty(), "sigue en cola tras tres fallos");
        assert_eq!(mira(&cartero.estado).esperan, 0);
        cartero.despide();
        let p = pedidos.lock().unwrap();
        assert_eq!(p.iter().filter(|(_, v)| v["text"].is_string()).count(), 3);
        assert_eq!(
            p.iter()
                .filter(|(_, v)| v["sequence_id"] == "latido")
                .count(),
            3
        );
        assert_eq!(p.len(), 9, "se repitió un envío más de tres veces");
    }

    #[test]
    fn el_fallo_nunca_ensena_la_clave() {
        let (url, _) = servidor(|_, _| (401, r#"{"description":"Unauthorized CLAVE"}"#.into()));
        let d = Destinos {
            telegram: url,
            clave: "CLAVE".into(),
            chat: "9".into(),
            ..Destinos::default()
        };
        let canal = enciende(d);
        canal.di(mensaje(Prisa::Ya));
        espera(|| canal.estado().telegram.fallo.is_some());
        let fallo = canal.estado().telegram.fallo.unwrap();
        assert_eq!(fallo, "contestó 401. Unauthorized …");
    }
}
