//! La ronda: cada diez segundos mira el portátil y los proyectos, decide si hay
//! algo que decir y deja escrito cómo está todo para el tablero.

use super::canal::{Camino, Canal, Destinos, Estado};
use super::casa::{self, Termometro};
use super::libro::{Libro, Mensaje};
use super::ritmo::Ritmo;
use super::senales::{
    self, Bateria, CALIENTE, Como, Disco, Foto, Hueco, Memoria, Pieza, Prisa, SE_NOTO, Termometros,
    Vive,
};
use super::{HORA, MINUTO, tiempo};
use crate::informe::coma;
use crate::lista::Fila;
use crate::memoria::Nivel;
use crate::telemetry::{csv, fecha, replace_json};
use crate::windows::{self, Lister, Target};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::{fs, io, thread};

/// Mientras esté en su carpeta, no corre; salvo que dentro diga «sigue», que es
/// como se vuelve a abrir desde lejos, donde se puede escribir pero no borrar.
const PARAR: &str = "PARAR_AVISA.txt";
const VUELTA: Duration = Duration::from_secs(10);
/// Si entre dos vueltas pasó este rato, el portátil estuvo dormido.
const DORMIDO: u64 = 5 * MINUTO;
/// Menos rato sin internet no se cuenta: pasa y no se pierde casi nada.
const CIEGO: u64 = 3 * MINUTO;
/// Sitios que están siempre, para saber si hay internet. No son de Binance: a
/// ella no se le pide nada de más.
const FUERA: [&str; 2] = ["1.1.1.1:443", "8.8.8.8:443"];

pub struct Opciones {
    pub carpeta: PathBuf,
    /// Un ensayo dura esto, no manda nada y lo escribe todo en su carpeta.
    pub ensayo: Option<Duration>,
}

fn ya() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn lee(ruta: &Path) -> Value {
    fs::read(ruta)
        .ok()
        .and_then(|b| serde_json::from_slice(b.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&b)).ok())
        .unwrap_or_default()
}

fn texto(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_owned()
}

fn en_ms(t: SystemTime) -> Option<u64> {
    let d = t.duration_since(UNIX_EPOCH).ok()?;
    Some(d.as_millis() as u64)
}

/// Lo que vale una variable en un archivo `.env`.
fn variable(env: &str, nombre: &str) -> Option<String> {
    env.lines().rev().find_map(|l| {
        let l = l.trim_start();
        let l = l.strip_prefix("export ").unwrap_or(l).trim_start();
        let v = l.strip_prefix(nombre)?.trim_start().strip_prefix('=')?;
        let v = v.split_once(" #").map_or(v, |x| x.0).trim();
        let v = v.trim_matches(['"', '\'']);
        (!v.is_empty()).then(|| v.to_owned())
    })
}

/// La última vez que cambió un archivo o una carpeta, en milisegundos UTC.
fn cambio(ruta: &Path) -> Option<u64> {
    en_ms(fs::metadata(ruta).ok()?.modified().ok()?)
}

/// Lo que dejó escrito otro cuidador sólo vale si es de ahora.
fn fresco(v: &Value, ahora: u64, dura: u64) -> bool {
    v["utc_ms"].as_u64().is_some_and(|t| t + dura > ahora)
}

/// Lo que dice el guardián en `memoria.json`.
fn del_guardian(m: &Value) -> Memoria {
    let quien = |v: &Value, cuanto: &str| {
        let guion = v["guion"].as_str().unwrap_or_default();
        let nombre = format!("{} {guion}", v["nombre"].as_str()?);
        Some((nombre.trim_end().to_owned(), v[cuanto].as_f64()?))
    };
    Memoria {
        nivel: texto(&m["nivel"]),
        frase: texto(&m["frase"]),
        horas: m["memoria"]["horas"].as_f64(),
        crece: quien(&m["crecen"][0], "gb_hora"),
        espera_ms: m["espera_us"]["casi_todos"]
            .as_f64()
            .map_or(0.0, |us| us / 1000.0),
        gasta: quien(&m["gastan"][0], "cpu"),
    }
}

/// Si el guardián no está, la memoria se mide aquí: sin saber para cuántas
/// horas alcanza, pero sin quedarse a ciegas.
fn a_mano() -> Option<Memoria> {
    let m = windows::machine().ok()?.memory;
    let gb = |b: u64| coma(crate::informe::gb(b), 0);
    Some(Memoria {
        nivel: Nivel::de(m.hueco(), None, m.ram_libre).texto().into(),
        frase: format!(
            "Caben {} GB más y quedan {} GB de RAM.",
            gb(m.hueco()),
            gb(m.ram_libre)
        ),
        ..Memoria::default()
    })
}

/// Cómo se sabe si una pieza está viva.
#[derive(Debug, Clone, PartialEq)]
enum Senas {
    /// Un programa abierto, y qué guion corre si es un intérprete. Con
    /// `contesta`, además tiene que responder en su puerto.
    Programa {
        nombre: String,
        guion: String,
        contesta: bool,
    },
    Escribe(Escrito),
}

/// Algo que se escribe a menudo: un archivo, una carpeta o, con un `*` en el
/// nombre, el más nuevo de los que encajan.
#[derive(Debug, Clone, Default, PartialEq)]
struct Escrito {
    ruta: PathBuf,
    /// Cada cuánto como mucho. Si no se dice, lo aprende.
    cada: Option<u64>,
    /// Si su última línea dice esto, terminó bien y no se le echa de menos.
    fin: String,
    /// Detrás de esto dice cuántas posiciones tiene abiertas.
    abiertas: String,
}

#[derive(Debug, Clone, PartialEq)]
struct Vigilada {
    proyecto: String,
    que: String,
    prisa: Prisa,
    aguanta: u64,
    senas: Senas,
}

/// `avisa.json`: por dónde avisar, la grabación y qué hay que vigilar.
#[derive(Debug, Clone, Default, PartialEq)]
struct Encargo {
    /// Mira y escribe, pero no manda nada al celular.
    callado: bool,
    /// Cada vez que cambia el número, manda un aviso de prueba.
    prueba: u64,
    canal: String,
    /// El `.env` donde ya está la clave del bot de Telegram, y el tema.
    claves: PathBuf,
    tema: String,
    grabacion: Option<PathBuf>,
    piezas: Vec<Vigilada>,
}

impl Encargo {
    fn de(v: &Value) -> Self {
        let una = |proyecto: &str, p: &Value| {
            let minutos = |k: &str| p[k].as_u64().map(|m| m * MINUTO);
            let senas = match (p["programa"].as_str(), p["escribe"].as_str()) {
                (Some(nombre), _) => Senas::Programa {
                    nombre: nombre.to_lowercase(),
                    guion: texto(&p["guion"]).to_lowercase(),
                    contesta: p["contesta"] == true,
                },
                (_, Some(ruta)) => Senas::Escribe(Escrito {
                    ruta: ruta.into(),
                    cada: minutos("cada_min"),
                    fin: texto(&p["fin"]),
                    abiertas: texto(&p["abiertas"]),
                }),
                _ => return None,
            };
            Some(Vigilada {
                proyecto: proyecto.into(),
                que: texto(&p["que"]),
                prisa: Prisa::de(p["prisa"].as_u64().unwrap_or(1)),
                aguanta: minutos("aguanta_min").unwrap_or(10 * MINUTO),
                senas,
            })
        };
        let proyectos = v["proyectos"].as_object().into_iter().flatten();
        Encargo {
            callado: v["callado"] == true,
            prueba: v["prueba"].as_u64().unwrap_or(0),
            canal: texto(&v["ntfy"]),
            claves: texto(&v["telegram"]["claves"]).into(),
            tema: texto(&v["telegram"]["tema"]),
            grabacion: v["grabacion"].as_str().map(Into::into),
            piezas: proyectos
                .flat_map(|(n, ps)| {
                    let ps = ps.as_array().into_iter().flatten();
                    ps.filter_map(move |p| una(n, p))
                })
                .collect(),
        }
    }
}

/// Lo que se recuerda de una pieza.
#[derive(Debug, Clone, Default)]
struct Vista {
    /// La última vez que se la vio bien. Mientras no se la haya visto nunca, no
    /// se echa de menos.
    bien: Option<u64>,
    /// Lo que medía lo que escribe: mientras un programa tiene abierto un
    /// archivo, Windows no le pone la hora.
    largo: Option<u64>,
    ritmo: Ritmo,
    /// Cómo se la encontró, para el registro.
    nota: String,
}

/// La grabación crece en un archivo distinto cada hora y en una carpeta
/// distinta cada vez que se abre el programa.
#[derive(Debug, Default)]
struct Grabacion {
    archivo: PathBuf,
    largo: u64,
    crecio: Option<u64>,
}

impl Grabacion {
    /// Desde cuándo no crece, o `None` si crece. No verla crecer nunca también es
    /// que está parada: no hay motivo para que no esté grabando.
    fn mira(&mut self, raiz: &Path, ahora: u64) -> Option<u64> {
        let largo = |a: &Path| {
            fs::File::open(a)
                .and_then(|f| f.metadata())
                .map(|m| m.len())
        };
        let mut l = largo(&self.archivo).unwrap_or(0);
        if l <= self.largo {
            // No creció: quizá ya está en otro archivo.
            if let Some(nuevo) = mas_nuevo(raiz) {
                l = largo(&nuevo).unwrap_or(0);
                if nuevo != self.archivo {
                    self.largo = 0;
                    self.archivo = nuevo;
                }
            }
        }
        if l > self.largo {
            self.largo = l;
            self.crecio = Some(ahora);
        }
        let crecio = *self.crecio.get_or_insert(ahora);
        (ahora - crecio > MINUTO).then_some(crecio)
    }
}

/// El más nuevo de los que empiezan y acaban así.
fn ultimo(carpeta: &Path, empieza: &str, acaba: &str) -> Option<PathBuf> {
    let encaja = |n: &str| {
        n.len() >= empieza.len() + acaba.len() && n.starts_with(empieza) && n.ends_with(acaba)
    };
    fs::read_dir(carpeta)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(encaja))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .max()
        .map(|x| x.1)
}

/// El `.partial` de la última corrida. Cuál es la última lo dice el nombre, que
/// lleva la hora en que empezó: la de la carpeta no sirve, porque el compresor
/// toca las viejas.
fn mas_nuevo(raiz: &Path) -> Option<PathBuf> {
    let corridas = fs::read_dir(raiz).ok()?.flatten();
    let mut corridas: Vec<_> = corridas
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| {
            // run-<red>-<inicio en ms>[-<pid>]
            let nombre = e.file_name();
            let (_, inicio) = nombre.to_str()?.strip_prefix("run-")?.split_once('-')?;
            let hora = inicio.split('-').next()?.parse::<u64>().ok()?;
            Some((hora, e.path()))
        })
        .collect();
    corridas.sort_unstable();
    let mut ultimas = corridas.iter().rev().take(3);
    ultimas.find_map(|(_, c)| ultimo(c, "", ".partial"))
}

/// Qué pasó desde la última `huella`. `arranco`: cuándo se encendió el portátil.
fn hueco(huella: u64, arranco: u64, se_despidio: Option<u64>, ahora: u64) -> Option<Hueco> {
    let (hasta, como) = if arranco > huella {
        let bien = se_despidio.is_some_and(|d| d + 2 * MINUTO > huella);
        let como = if bien { Como::Reinicio } else { Como::DeGolpe };
        (arranco, como)
    } else if ahora.saturating_sub(huella) >= SE_NOTO {
        (ahora, Como::SinVigilar)
    } else {
        return None;
    };
    Some(Hueco {
        desde: huella,
        hasta,
        como,
    })
}

struct Ronda {
    opciones: Opciones,
    vista: PathBuf,
    encargo: Encargo,
    encargo_de: Option<u64>,
    claves_de: Option<u64>,
    destinos: Destinos,
    canal: Option<Canal>,
    /// Lo que quedó del canal la última vez que estuvo encendido.
    quedo: Estado,
    prueba: u64,
    libro: Libro,
    dichos: VecDeque<Mensaje>,
    lister: Lister,
    guiones: HashMap<Target, String>,
    piezas: BTreeMap<String, Vista>,
    grabacion: Grabacion,
    bateria: Bateria,
    termometro: Termometro,
    termometros: Termometros,
    caliente: Option<u64>,
    /// Lo más caliente desde el último apunte.
    pico: f64,
    sin_red: Option<u64>,
    fuera: Vec<SocketAddr>,
    libres: VecDeque<(u64, u64)>,
    foto: Foto,
    minuto: u64,
}

fn manda_parar(carpeta: &Path) -> bool {
    fs::read_to_string(carpeta.join(PARAR)).is_ok_and(|t| !t.contains("sigue"))
}

pub fn corre(opciones: Opciones) -> io::Result<()> {
    fs::create_dir_all(&opciones.carpeta)?;
    let hasta = opciones.ensayo.map(|d| Instant::now() + d);
    let vista = if hasta.is_some() {
        opciones.carpeta.clone()
    } else {
        crate::config::Rutas::leer()?.vista
    };
    let mut ronda = Ronda::nueva(opciones, vista)?;
    loop {
        let empieza = Instant::now();
        if manda_parar(&ronda.opciones.carpeta) || hasta.is_some_and(|h| empieza >= h) {
            break;
        }
        // Los fallos de escritura se registran y la vigilancia continúa.
        if let Err(e) = ronda.vuelta(ya()) {
            ronda.apunta(&format!("vuelta fallida: {e}"));
        }
        thread::sleep(VUELTA.saturating_sub(empieza.elapsed()));
    }
    ronda.apunta("fin");
    if let Some(canal) = ronda.canal.take() {
        canal.adios();
    }
    Ok(())
}

impl Ronda {
    fn nueva(opciones: Opciones, vista: PathBuf) -> io::Result<Self> {
        let e = lee(&opciones.carpeta.join("estado.json"));
        let ahora = ya();
        let arranco = ahora.saturating_sub(casa::encendido());
        let hueco = e["huella"]
            .as_u64()
            .and_then(|h| hueco(h, arranco, casa::se_despidio(), ahora));
        let vistas = e["piezas"].as_object().into_iter().flatten();
        let mut ronda = Ronda {
            vista,
            encargo: Encargo::default(),
            encargo_de: None,
            claves_de: None,
            destinos: Destinos::default(),
            canal: None,
            quedo: Estado::de(&e["canal"]),
            prueba: e["prueba"].as_u64().unwrap_or(0),
            libro: Libro::de(&e["libro"]),
            dichos: VecDeque::new(),
            lister: Lister::default(),
            guiones: HashMap::new(),
            piezas: vistas
                .map(|(k, v)| {
                    let vista = Vista {
                        bien: v["bien"].as_u64(),
                        largo: v["largo"].as_u64(),
                        ritmo: Ritmo::de(&v["ritmo"]),
                        nota: String::new(),
                    };
                    (k.clone(), vista)
                })
                .collect(),
            grabacion: Grabacion::default(),
            bateria: Bateria::default(),
            termometro: Termometro::enciende(),
            termometros: Termometros::default(),
            caliente: None,
            pico: 0.0,
            sin_red: None,
            fuera: FUERA.iter().filter_map(|s| s.parse().ok()).collect(),
            libres: VecDeque::new(),
            foto: Foto {
                huecos: hueco.into_iter().collect(),
                ..Foto::default()
            },
            minuto: 0,
            opciones,
        };
        ronda.dichos = e["dichos"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|m| Mensaje {
                hora: m["hora"].as_u64().unwrap_or(0),
                prisa: Prisa::de(m["prisa"].as_u64().unwrap_or(0)),
                titulo: texto(&m["titulo"]),
                texto: texto(&m["texto"]),
            })
            .collect();
        ronda.apunta(&format!(
            "inicio pid={} ensayo={:?} huecos={:?}",
            std::process::id(),
            ronda.opciones.ensayo,
            ronda.foto.huecos
        ));
        ronda.lee_el_encargo()?;
        Ok(ronda)
    }

    fn apunta(&self, que: &str) {
        let (hora, dia) = fecha();
        let ruta = self.opciones.carpeta.join(format!("avisa_{dia}.log"));
        // Si el disco está lleno no se puede apuntar, pero sí avisar.
        let _ = csv(&ruta, "hora que", format_args!("{hora} {que}"));
    }

    fn di(&mut self, m: Mensaje) {
        self.apunta(&format!("{:?}: {} {}", m.prisa, m.titulo, m.texto));
        if let Some(canal) = &self.canal {
            canal.di(m.clone());
        }
        self.dichos.push_front(m);
        self.dichos.truncate(30);
    }

    /// Vuelve a leer lo que se le pide y las claves de Telegram si cambiaron.
    fn lee_el_encargo(&mut self) -> io::Result<()> {
        let ruta = self.opciones.carpeta.join("avisa.json");
        let de = cambio(&ruta);
        let ensayo = self.opciones.ensayo.is_some();
        let fecha_claves = |e: &Encargo| if ensayo { None } else { cambio(&e.claves) };
        if (de, fecha_claves(&self.encargo)) == (self.encargo_de, self.claves_de) {
            return Ok(());
        }
        let v = lee(&ruta);
        // Un archivo a medio escribir no borra lo que ya se vigilaba.
        if v.is_object() {
            self.encargo = Encargo::de(&v);
        }
        (self.encargo_de, self.claves_de) = (de, fecha_claves(&self.encargo));
        let e = &self.encargo;
        let claves = if ensayo {
            String::new()
        } else {
            fs::read_to_string(&e.claves).unwrap_or_default()
        };
        let una = |nombre| variable(&claves, nombre).unwrap_or_default();
        self.destinos = Destinos {
            canal: e.canal.clone(),
            clave: una("TELEGRAM_BOT_TOKEN"),
            chat: una("TELEGRAM_CHAT_ID"),
            tema: e.tema.clone(),
            ..Destinos::default()
        };
        let calla = self.encargo.callado || ensayo;
        self.apunta(&format!(
            "encargo: {} piezas, callado={calla}",
            self.encargo.piezas.len()
        ));
        match self.canal.take() {
            Some(canal) if calla => {
                self.quedo = canal.estado();
                canal.calla();
            }
            Some(canal) => {
                canal.cambia(self.destinos.clone());
                self.canal = Some(canal);
            }
            None if calla => {}
            None => self.canal = Some(Canal::enciende(self.destinos.clone(), self.quedo.clone())?),
        }
        if self.encargo.prueba != self.prueba {
            self.prueba = self.encargo.prueba;
            self.di(Mensaje {
                hora: ya(),
                prisa: Prisa::Ya,
                titulo: "Prueba de aviso".into(),
                texto: "Así suena lo urgente. No pasa nada: el portátil está bien.".into(),
            });
        }
        Ok(())
    }

    fn vuelta(&mut self, ahora: u64) -> io::Result<()> {
        let minuto = ahora / MINUTO;
        let toca = minuto != self.minuto;
        let antes = self.foto.ahora;
        if antes > 0 && ahora.saturating_sub(antes) > DORMIDO {
            self.foto.huecos.push(Hueco {
                desde: antes,
                hasta: ahora,
                como: Como::Dormido,
            });
        }
        self.minuto = minuto;
        self.lo_que_cambia_rapido(ahora);
        if toca {
            self.lee_el_encargo()?;
            self.lo_de_cada_minuto(ahora, minuto)?;
        }
        let senales = senales::mira(&self.foto);
        let hora = fecha().0[11..13].parse().unwrap_or(12);
        let duerme = !(7..23).contains(&hora);
        for m in self.libro.anota(ahora, duerme, senales) {
            self.di(m);
        }
        // Se cuentan una vez; si es de noche y pueden esperar, por la mañana.
        self.foto.huecos.retain(|h| !self.libro.dicha(&h.id()));
        if let (Some(canal), true) = (&self.canal, toca) {
            canal.late();
        }
        if toca {
            self.escribe(ahora)?;
        }
        Ok(())
    }

    fn lo_que_cambia_rapido(&mut self, ahora: u64) {
        self.foto.ahora = ahora;
        self.foto.luz = casa::luz().map(|l| self.bateria.anota(ahora, l));
        if let Some(raiz) = &self.encargo.grabacion {
            self.foto.grabacion = self.grabacion.mira(raiz, ahora);
        }
        let m = lee(&self.guardian("memoria.json"));
        self.foto.memoria = if fresco(&m, ahora, 3 * MINUTO) {
            Some(del_guardian(&m))
        } else {
            a_mano()
        };
    }

    /// En ensayo sólo se leen las muestras de la carpeta de prueba.
    fn guardian(&self, archivo: &str) -> PathBuf {
        self.vista.join(archivo)
    }

    fn hay_internet(&self) -> Option<bool> {
        if self.opciones.ensayo.is_some() || self.encargo.callado {
            return None;
        }
        Some(self.fuera.iter().any(|a| {
            #[cfg(test)]
            assert!(
                a.ip().is_loopback(),
                "una prueba intentó consultar internet"
            );
            TcpStream::connect_timeout(a, Duration::from_secs(4)).is_ok()
        }))
    }

    fn lo_de_cada_minuto(&mut self, ahora: u64, minuto: u64) -> io::Result<()> {
        let caliente = self.termometros.anota(ahora, self.termometro.grados());
        self.foto.calor = caliente.map(|g| {
            self.pico = self.pico.max(g);
            self.caliente = (g >= CALIENTE).then(|| self.caliente.unwrap_or(ahora));
            (g, self.caliente)
        });
        if minuto.is_multiple_of(60) {
            self.apunta(&format!("termómetros: {}", self.termometros.cuales()));
        }
        self.foto.reinicio = casa::quiere_reiniciar();
        self.foto.horas_activas = casa::horas_activas();
        match (self.sin_red, self.hay_internet()) {
            (_, None) => self.sin_red = None,
            (Some(desde), Some(true)) => {
                self.sin_red = None;
                if ahora.saturating_sub(desde) >= CIEGO {
                    self.foto.huecos.push(Hueco {
                        desde,
                        hasta: ahora,
                        como: Como::SinRed,
                    });
                }
            }
            (None, Some(false)) => self.sin_red = Some(ahora),
            _ => {}
        }
        self.foto.ssd = casa::ssd();

        if let Some(libre) = casa::libre() {
            self.foto.libre = libre;
            self.libres.push_back((ahora, libre));
        }
        while self.libres.front().is_some_and(|x| x.0 + HORA < ahora) {
            self.libres.pop_front();
        }
        // Lo que se llenó en una hora entera; con menos no se adivina.
        self.foto.llena_hora = match self.libres.front() {
            Some(&(t, antes)) if ahora - t >= HORA * 9 / 10 => {
                antes.saturating_sub(self.foto.libre)
            }
            _ => 0,
        };
        let d = lee(&self.guardian("disco.json"));
        self.foto.disco = fresco(&d, ahora, HORA).then(|| Disco {
            frase: texto(&d["frase"]),
            dias: d["dias"].as_f64(),
        });
        self.foto.piezas = self.las_piezas(ahora)?;
        Ok(())
    }

    fn las_piezas(&mut self, ahora: u64) -> io::Result<Vec<Pieza>> {
        let filas = self.lister.list()?;
        let mut piezas = Vec::new();
        for v in self.encargo.piezas.clone() {
            let clave = format!("{}:{}", v.proyecto, v.que);
            let mut vista = self.piezas.remove(&clave).unwrap_or_default();
            let vive = match &v.senas {
                Senas::Programa {
                    nombre,
                    guion,
                    contesta,
                } => {
                    let pids = self.abiertos(&filas, nombre, guion);
                    let antes = vista.nota.clone();
                    let vive = if *contesta && !pids.is_empty() && self.opciones.ensayo.is_some() {
                        vista.nota = "sin consultar el puerto durante el ensayo".into();
                        Vive::NoSeSabe
                    } else {
                        programa(&mut vista, &pids, *contesta, ahora)
                    };
                    if vista.nota != antes {
                        self.apunta(&format!("{clave}: {}", vista.nota));
                    }
                    vive
                }
                Senas::Escribe(e) => escribe(&mut vista, e, ahora).0,
            };
            self.piezas.insert(clave, vista);
            piezas.push(Pieza {
                proyecto: v.proyecto,
                que: v.que,
                prisa: v.prisa,
                vive,
                aguanta: v.aguanta,
            });
        }
        let vivos: HashMap<u32, u64> = filas.iter().map(|f| (f.pid, f.creado)).collect();
        self.guiones
            .retain(|t, _| vivos.get(&t.pid) == Some(&t.created));
        Ok(piezas)
    }

    /// Los procesos con ese nombre y, si se pide, con ese guion.
    fn abiertos(&mut self, filas: &[Fila], nombre: &str, guion: &str) -> Vec<u32> {
        let mut pids = Vec::new();
        for f in filas.iter().filter(|f| f.nombre == nombre) {
            let quien = Target {
                pid: f.pid,
                created: f.creado,
            };
            let corre = guion.is_empty()
                || self
                    .guiones
                    .entry(quien)
                    .or_insert_with(|| {
                        let g = windows::card(quien, &f.nombre).script;
                        g.unwrap_or_default().to_lowercase()
                    })
                    .contains(guion);
            if corre {
                pids.push(f.pid);
            }
        }
        pids
    }

    fn escribe(&mut self, ahora: u64) -> io::Result<()> {
        let f = &self.foto;
        let canal = self
            .canal
            .as_ref()
            .map_or(self.quedo.clone(), Canal::estado);
        let camino =
            |puesto: bool, c: &Camino| json!({"puesto": puesto, "bien": c.bien, "fallo": c.fallo});
        let mut proyectos: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
        for p in &f.piezas {
            let (como, dice) = match &p.vive {
                Vive::NoSeSabe => ("no_se", String::new()),
                Vive::Si(x) => ("bien", x.clone()),
                Vive::Falta(d) => ("falta", tiempo(ahora.saturating_sub(*d))),
                Vive::Mudo(d) => ("mudo", tiempo(ahora.saturating_sub(*d))),
                Vive::Callado(hace, _) => ("callado", tiempo(*hace)),
                Vive::Caida(hace, n) => ("caida", format!("{}, {n} abiertas", tiempo(*hace))),
            };
            proyectos
                .entry(&p.proyecto)
                .or_default()
                .push(json!({"que": p.que, "como": como, "dice": dice}));
        }
        let mal: Vec<Value> = self
            .libro
            .abiertas()
            .iter()
            .filter(|(s, desde)| ahora.saturating_sub(*desde) >= s.aguanta)
            .map(|(s, desde)| {
                json!({"id": s.id, "prisa": s.prisa as u8, "titulo": s.titulo, "texto": s.texto, "desde": desde})
            })
            .collect();
        let dichos: Vec<Value> = self
            .dichos
            .iter()
            .map(|m| json!({"hora": m.hora, "prisa": m.prisa as u8, "titulo": m.titulo, "texto": m.texto}))
            .collect();
        let v = json!({
            "version": 1, "fecha": fecha().0, "utc_ms": ahora, "callado": self.canal.is_none(),
            "portatil": {
                "enchufado": f.luz.map(|l| l.enchufado),
                "bateria": f.luz.and_then(|l| l.bateria),
                "queda_min": f.luz.and_then(|l| l.queda).map(|q| q / MINUTO),
                "grados": f.calor.map(|c| (c.0 * 10.0).round() / 10.0),
                "encendido_h": casa::encendido() / HORA,
                "quiere_reiniciar": f.reinicio,
                "horas_activas": f.horas_activas,
                "sin_red_desde": self.sin_red,
                "libre": f.libre, "llena_hora": f.llena_hora,
                "grabacion_crecio": self.grabacion.crecio, "grabacion_mide": self.grabacion.largo,
                "grabacion_parada_desde": f.grabacion,
                "ssd": f.ssd.map(|s| json!({
                    "grados": s.grados, "gastado": s.gastado, "repuesto": s.repuesto,
                    "escrito_tb": (s.escrito_tb * 10.0).round() / 10.0, "horas": s.horas,
                    "apagones": s.apagones, "errores": s.errores, "alarma": s.alarma})),
            },
            "proyectos": proyectos, "mal": mal, "dichos": dichos,
            "canales": {
                "ntfy": camino(!self.destinos.canal.is_empty(), &canal.ntfy),
                "telegram": camino(!self.destinos.chat.is_empty(), &canal.telegram),
                "esperan": canal.esperan,
            },
        });
        if self.vista.is_dir() {
            replace_json(&self.vista.join("portatil.json"), &v.to_string())?;
        }
        let vistas: Map<String, Value> = self
            .piezas
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    json!({"bien": v.bien, "largo": v.largo, "ritmo": v.ritmo.json()}),
                )
            })
            .collect();
        let e = json!({
            "huella": ahora, "canal": canal.json(), "prueba": self.prueba, "libro": self.libro.json(),
            "piezas": vistas, "dichos": dichos,
        });
        replace_json(&self.opciones.carpeta.join("estado.json"), &e.to_string())?;
        // Una línea cada diez minutos, para ver después cómo iba el portátil.
        if self.minuto.is_multiple_of(10) {
            let (hora, dia) = fecha();
            let num =
                |x: Option<f64>, d| x.map_or_else(String::new, |x| coma(x, d).replace(',', "."));
            csv(
                &self
                    .opciones
                    .carpeta
                    .join(format!("portatil_{}.csv", &dia[..6])),
                "fecha,enchufado,bateria,grados,grados_max,ssd_grados,ssd_escrito_tb,libre_gib",
                format_args!(
                    "{hora},{},{},{},{},{},{},{}",
                    f.luz.map_or("", |l| if l.enchufado { "1" } else { "0" }),
                    num(f.luz.and_then(|l| l.bateria).map(f64::from), 0),
                    num(f.calor.map(|c| c.0), 1),
                    num((self.pico > 0.0).then_some(self.pico), 1),
                    num(f.ssd.map(|s| s.grados), 0),
                    num(f.ssd.map(|s| s.escrito_tb), 1),
                    num(Some(f.libre as f64 / 1_073_741_824.0), 1),
                ),
            )?;
            self.pico = 0.0;
        }
        Ok(())
    }
}

/// Si está abierto y, si se le pide, si contesta en alguno de sus puertos.
fn programa(vista: &mut Vista, pids: &[u32], contesta: bool, ahora: u64) -> Vive {
    if pids.is_empty() {
        vista.nota = "no está abierto".into();
        return vista.bien.map_or(Vive::NoSeSabe, Vive::Falta);
    }
    if !contesta {
        vista.nota = "abierto".into();
        vista.bien = Some(ahora);
        return Vive::Si(String::new());
    }
    let puertos = casa::escuchan(pids);
    let mut fallos = Vec::new();
    for p in &puertos {
        // Una página que protesta también está viva: vale cualquier respuesta.
        match casa::pide(&format!("http://127.0.0.1:{p}/"), None, 10_000) {
            Ok((codigo, _)) => {
                vista.nota = format!("contesta {codigo} en el puerto {p}");
                vista.bien = Some(ahora);
                return Vive::Si("contesta".into());
            }
            Err(e) => fallos.push(e.to_string()),
        }
    }
    vista.nota = format!("{} procesos, puertos {puertos:?}, {fallos:?}", pids.len());
    vista.bien.map_or(Vive::NoSeSabe, Vive::Mudo)
}

/// Hace cuánto escribió, si eso es raro en él y cuántas posiciones tiene.
fn escribe(vista: &mut Vista, e: &Escrito, ahora: u64) -> (Vive, Option<u32>) {
    let nombre = e.ruta.file_name().and_then(|n| n.to_str());
    let ruta = match (nombre.and_then(|n| n.split_once('*')), e.ruta.parent()) {
        (Some((empieza, acaba)), Some(carpeta)) => ultimo(carpeta, empieza, acaba),
        _ => Some(e.ruta.clone()),
    };
    let visto = ruta.and_then(|r| {
        let m = fs::metadata(&r).ok()?;
        Some((en_ms(m.modified().ok()?)?, m.len(), r))
    });
    let Some((hora, largo, ruta)) = visto else {
        return (vista.bien.map_or(Vive::NoSeSabe, Vive::Falta), None);
    };
    // Mide otra cosa que en la vuelta anterior: ha escrito desde entonces.
    let escribio = vista.largo.is_some_and(|l| l != largo);
    vista.largo = Some(largo);
    let ultimo = if escribio { ahora } else { hora };
    let ultimo = vista.bien.map_or(ultimo, |b| b.max(ultimo)).min(ahora);
    vista.bien = Some(ultimo);
    vista.ritmo.anota(ultimo);
    let hace = ahora - ultimo;
    let (fin, abiertas) = if e.fin.is_empty() && e.abiertas.is_empty() {
        (false, None)
    } else {
        e.dice(&el_final(&ruta).unwrap_or_default())
    };
    if fin {
        return (Vive::Si(format!("terminó hace {}", tiempo(hace))), Some(0));
    }
    let raro = e.cada.map(|c| (c, c)).or_else(|| vista.ritmo.raro());
    let vive = match (raro, abiertas) {
        (Some((_, tope)), Some(n)) if hace > tope => Vive::Caida(hace, n),
        (Some((normal, tope)), None) if hace > tope => Vive::Callado(hace, normal),
        (_, Some(n)) => Vive::Si(format!("hace {}, {n} abiertas", tiempo(hace))),
        _ => Vive::Si(format!("hace {}", tiempo(hace))),
    };
    (vive, abiertas)
}

/// Las últimas líneas enteras de un archivo.
fn el_final(ruta: &Path) -> io::Result<String> {
    const COLA: u64 = 64 << 10;
    let mut f = fs::File::open(ruta)?;
    let empieza = f.metadata()?.len().saturating_sub(COLA);
    f.seek(SeekFrom::Start(empieza))?;
    let mut v = Vec::new();
    f.read_to_end(&mut v)?;
    let t = String::from_utf8_lossy(&v);
    let t = match t.split_once('\n') {
        Some((_, resto)) if empieza > 0 => resto,
        _ => &t,
    };
    Ok(t.to_owned())
}

impl Escrito {
    /// Si terminó bien, y cuántas posiciones suman las últimas líneas de cada
    /// voz: la cartera y la de bolsa escriben en el mismo sitio.
    fn dice(&self, final_: &str) -> (bool, Option<u32>) {
        let mut lineas = final_.lines().rev().filter(|l| !l.trim().is_empty());
        let fin = !self.fin.is_empty() && lineas.next().is_some_and(|l| l.contains(&self.fin));
        let mut voces = BTreeMap::new();
        for l in final_.lines().filter(|_| !self.abiertas.is_empty()) {
            let Some((antes, n)) = l.split_once(&self.abiertas) else {
                continue;
            };
            let digito = |c: char| c.is_ascii_digit();
            let n = n.split(|c| !digito(c)).next().unwrap_or_default();
            if let (Some(voz), Ok(n)) = (antes.split(digito).next(), n.parse::<u32>()) {
                voces.insert(voz, n);
            }
        }
        (fin, (!voces.is_empty()).then(|| voces.values().sum()))
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use std::env;
    use std::io::Write;

    fn carpeta(nombre: &str) -> PathBuf {
        let d = env::temp_dir().join(format!("avisa-{}-{nombre}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn lee_lo_que_hay_que_vigilar() {
        let e = Encargo::de(&json!({
            "ntfy": "mio", "grabacion": "C:\\g",
            "proyectos": {
                "Ejemplo": [
                    {"que": "la página", "programa": "Python", "guion": "-m waitress", "contesta": true, "prisa": 2, "aguanta_min": 5},
                    {"que": "las copias", "escribe": "C:\\copias", "cada_min": 1800},
                    {"que": "nada"}
                ],
                "Muestra": [{"que": "lo que escribe", "escribe": "C:\\h"}]
            }
        }));
        assert_eq!((e.canal.as_str(), e.piezas.len()), ("mio", 3));
        assert_eq!(
            e.piezas[0],
            Vigilada {
                proyecto: "Ejemplo".into(),
                que: "la página".into(),
                prisa: Prisa::Pronto,
                aguanta: 5 * MINUTO,
                senas: Senas::Programa {
                    nombre: "python".into(),
                    guion: "-m waitress".into(),
                    contesta: true
                },
            }
        );
        assert!(matches!(&e.piezas[1].senas, Senas::Escribe(e) if e.cada == Some(30 * HORA)));
        assert!(matches!(&e.piezas[2].senas, Senas::Escribe(e) if e.cada.is_none()));
        assert_eq!(Encargo::de(&Value::Null), Encargo::default());
    }

    #[test]
    fn la_clave_se_toma_de_donde_ya_esta() {
        let env = "# TELEGRAM_BOT_TOKEN=vieja\r\nTELEGRAM_BOT_TOKEN=\"12:AB\"\r\n\
                   TELEGRAM_CHAT_ID_VIEJO=5\nexport TELEGRAM_CHAT_ID = -100123  # el mío\nVACIA=\n";
        let v = |n| variable(env, n);
        assert_eq!(v("TELEGRAM_BOT_TOKEN").as_deref(), Some("12:AB"));
        assert_eq!(v("TELEGRAM_CHAT_ID").as_deref(), Some("-100123"));
        assert_eq!((v("VACIA"), v("OTRA")), (None, None));

        // Y si cambia, se entera sin cerrarse.
        let d = carpeta("clave");
        let claves = d.join("datos-ficticios.txt");
        fs::write(&claves, "TELEGRAM_BOT_TOKEN=CLAVE1\nTELEGRAM_CHAT_ID=77\n").unwrap();
        let encargo = json!({"callado": true, "telegram": {"claves": claves, "tema": "Portátil"}});
        fs::write(d.join("avisa.json"), encargo.to_string()).unwrap();
        let opciones = Opciones {
            carpeta: d.clone(),
            ensayo: None,
        };
        let mut r = Ronda::nueva(opciones, d.clone()).unwrap();
        let tiene = |r: &Ronda| (r.destinos.clave.clone(), r.destinos.chat.clone());
        assert_eq!(tiene(&r), ("CLAVE1".into(), "77".into()));
        assert_eq!(r.destinos.tema, "Portátil");
        thread::sleep(Duration::from_millis(30));
        fs::write(&claves, "TELEGRAM_BOT_TOKEN=CLAVE2\nTELEGRAM_CHAT_ID=-5\n").unwrap();
        r.lee_el_encargo().unwrap();
        assert_eq!(tiene(&r), ("CLAVE2".into(), "-5".into()));
        // Deja de estar callado, y vuelve a callarse, sin cerrarlo.
        assert!(r.canal.is_none());
        for callado in [false, true] {
            thread::sleep(Duration::from_millis(30));
            let encargo = json!({"callado": callado, "telegram": {"claves": claves}});
            fs::write(d.join("avisa.json"), encargo.to_string()).unwrap();
            r.lee_el_encargo().unwrap();
            assert_eq!(r.canal.is_none(), callado);
        }
        // En lo que escribe no aparece nada de eso.
        r.vuelta(ya()).unwrap();
        for a in fs::read_dir(&d).unwrap().flatten() {
            let nombre = a.file_name().into_string().unwrap();
            if nombre != "datos-ficticios.txt" {
                let t = fs::read_to_string(a.path()).unwrap();
                assert!(!t.contains("CLAVE"), "{nombre}: {t}");
            }
        }
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn la_hora_de_inicio_manda_antes_que_la_red_y_el_pid() {
        let raiz = carpeta("redes");
        let nueva = raiz.join("run-mainnet-10-2");
        fs::create_dir(&nueva).unwrap();
        let parcial = nueva.join("hour-10-0001.jsonl.gz.partial");
        fs::write(&parcial, b"x").unwrap();
        for hora in 7..=9 {
            fs::create_dir(raiz.join(format!("run-testnet-{hora}-99"))).unwrap();
        }
        // Y un nombre que no dice la hora no estorba
        for otra in ["run-", "run-mainnet", "run-mainnet-hoy-2", "zeta"] {
            fs::create_dir(raiz.join(otra)).unwrap();
        }
        assert_eq!(mas_nuevo(&raiz), Some(parcial));
        fs::remove_dir_all(raiz).unwrap();
    }

    #[test]
    fn la_grabacion_se_sigue_de_un_archivo_a_otro() {
        let raiz = carpeta("graba");
        let run = raiz.join("run-mainnet-1");
        fs::create_dir_all(&run).unwrap();
        let mut g = Grabacion::default();
        let t = 1_798_400_000_000;
        assert_eq!(g.mira(&raiz, t), None);
        assert_eq!(
            g.mira(&raiz, t + 5 * MINUTO),
            Some(t),
            "no verla nunca también es malo"
        );
        let mut g = Grabacion::default();
        assert_eq!(g.mira(&raiz, t), None);
        let mut a = fs::File::create(run.join("hour-1.jsonl.gz.partial")).unwrap();
        a.write_all(b"uno").unwrap();
        assert_eq!(g.mira(&raiz, t + 1_000), None);
        assert_eq!(
            g.mira(&raiz, t + 90_000),
            Some(t + 1_000),
            "lleva minuto y medio parada"
        );
        a.write_all(b"dos").unwrap();
        assert_eq!(g.mira(&raiz, t + 100_000), None);
        // Cambia de hora: el nuevo empieza más corto que el viejo.
        thread::sleep(Duration::from_millis(30));
        fs::remove_file(run.join("hour-1.jsonl.gz.partial")).unwrap_or(());
        drop(a);
        fs::write(run.join("hour-2.jsonl.gz.partial"), b"x").unwrap();
        assert_eq!(g.mira(&raiz, t + 200_000), None);
        assert_eq!(g.mira(&raiz, t + 300_000), Some(t + 200_000));
        // El compresor toca una corrida vieja: no es la de ahora.
        thread::sleep(Duration::from_millis(30));
        let vieja = raiz.join("run-mainnet-0");
        fs::create_dir_all(&vieja).unwrap();
        fs::write(vieja.join("hour-0.tgll2"), b"x").unwrap();
        fs::write(run.join("hour-2.jsonl.gz.partial"), b"xyz").unwrap();
        assert_eq!(Grabacion::default().mira(&raiz, t + 310_000), None);
        assert_eq!(mas_nuevo(&raiz), Some(run.join("hour-2.jsonl.gz.partial")));
        // Y otra corrida, en otra carpeta.
        thread::sleep(Duration::from_millis(30));
        let run = raiz.join("run-mainnet-2");
        fs::create_dir_all(&run).unwrap();
        fs::write(run.join("hour-2.jsonl.gz.partial"), b"xy").unwrap();
        assert_eq!(g.mira(&raiz, t + 400_000), None);
        fs::remove_dir_all(raiz).unwrap();
    }

    fn de(ruta: PathBuf, minutos: Option<u64>) -> Escrito {
        Escrito {
            ruta,
            cada: minutos.map(|m| m * MINUTO),
            ..Escrito::default()
        }
    }

    #[test]
    fn falta_el_archivo_que_ya_se_vio_incluso_con_patron() {
        let d = carpeta("desaparece");
        let ruta = d.join("parte.txt");
        let t = ya();
        for nombre in ["parte.txt", "parte*.txt"] {
            let e = de(d.join(nombre), None);
            let mut vista = Vista::default();
            assert_eq!(escribe(&mut vista, &e, t).0, Vive::NoSeSabe);
            fs::write(&ruta, b"x").unwrap();
            assert!(matches!(escribe(&mut vista, &e, t).0, Vive::Si(_)));
            let desde = vista.bien.unwrap();
            fs::remove_file(&ruta).unwrap();
            for ahora in [t + MINUTO, t + 3 * MINUTO] {
                assert_eq!(escribe(&mut vista, &e, ahora).0, Vive::Falta(desde));
            }
        }
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn lo_que_escribe_a_menudo_se_echa_de_menos() {
        let d = carpeta("escribe");
        let ahora = ya();
        let mut v = Vista::default();
        let mut vive = |e: Escrito, t| escribe(&mut v, &e, t).0;
        assert_eq!(vive(de(d.join("no"), Some(1)), ahora), Vive::NoSeSabe);
        let r = vive(de(d.clone(), Some(1)), ahora + 30_000);
        assert!(matches!(r, Vive::Si(_)), "{r:?}");
        let r = vive(de(d.clone(), Some(1)), ahora + 10 * MINUTO);
        assert!(matches!(r, Vive::Callado(_, MINUTO)), "{r:?}");
        // Sin límite puesto y sin haber aprendido, no dice nada.
        let r = vive(de(d.clone(), None), ahora + 90 * HORA);
        assert!(matches!(r, Vive::Si(_)), "{r:?}");
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn un_archivo_abierto_se_sigue_por_lo_que_mide() {
        let d = carpeta("abierto");
        let mut a = fs::File::create(d.join("salida_1.txt")).unwrap();
        let e = de(d.join("salida_*.txt"), Some(5));
        let recien = Vive::Si("hace 0 segundos".into());
        let ahora = ya();
        let mut v = Vista::default();
        assert!(matches!(escribe(&mut v, &e, ahora).0, Vive::Si(_)));
        let tarde = ahora + 20 * MINUTO;
        let r = escribe(&mut v.clone(), &e, tarde).0;
        assert!(matches!(r, Vive::Callado(..)), "{r:?}");
        a.write_all(b"algo").unwrap();
        assert_eq!(escribe(&mut v, &e, tarde).0, recien);
        // El programa siguiente escribe en otro.
        thread::sleep(Duration::from_millis(30));
        fs::write(d.join("salida_2.txt"), b"x").unwrap();
        assert_eq!(escribe(&mut v, &e, tarde + 20 * MINUTO).0, recien);
        let otra = de(d.join("otra_*.txt"), Some(5));
        let mut otra_vista = Vista::default();
        assert_eq!(escribe(&mut otra_vista, &otra, tarde).0, Vive::NoSeSabe);
        drop(a);
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn la_cartera_que_cae_con_algo_abierto_no_es_la_que_termina() {
        let e = Escrito {
            fin: "a cero".into(),
            abiertas: "posiciones=".into(),
            ..de(PathBuf::new(), Some(5))
        };
        let vivo = "CUENTA 1798424784540 patrimonio=6554.3717 posiciones=12\n\
                    ORDEN 1798424773047 EULUSDT Venta 8.8 Ok(Parte { llenado: 0.0, sigue: true })\n\
                    BOLSA CUENTA 1798424808376 patrimonio=6554.3717 posiciones=3\n\
                    CUENTA 1798424844761 patrimonio=6554.3721 posiciones=11\n";
        assert_eq!(e.dice(vivo), (false, Some(14)));
        let fin = |como: &str| e.dice(&format!("{vivo}FIN {como}\n\n")).0;
        assert!(fin("cuenta a cero") && fin("cartera Seis a cero. AVISO: algo"));
        // Pasa las posiciones al programa siguiente: si no llega, siguen ahí.
        assert!(!fin("RELEVO 14"));
        assert_eq!(e.dice(""), (false, None));

        // Y con un archivo de verdad, más largo que lo que se lee.
        let d = carpeta("cartera");
        let ruta = d.join("salida_1.txt");
        fs::write(&ruta, format!("{}{vivo}", "ORDEN x\n".repeat(20_000))).unwrap();
        let e = Escrito {
            ruta: ruta.clone(),
            ..e
        };
        let t = ya();
        let mut v = Vista::default();
        let (vive, abiertas) = escribe(&mut v, &e, t);
        assert!(matches!(vive, Vive::Si(x) if x.ends_with("14 abiertas")));
        assert_eq!(abiertas, Some(14));
        let (vive, _) = escribe(&mut v, &e, t + 6 * MINUTO);
        assert!(matches!(vive, Vive::Caida(_, 14)), "{vive:?}");
        fs::write(&ruta, format!("{vivo}FIN cuenta a cero\n")).unwrap();
        let (vive, abiertas) = escribe(&mut v, &e, t + 7 * MINUTO);
        assert_eq!(abiertas, Some(0));
        assert!(matches!(vive, Vive::Si(x) if x.starts_with("terminó")));
        let (vive, _) = escribe(&mut v, &e, t + 60 * MINUTO);
        assert_eq!(vive, Vive::Si("terminó hace 53 minutos".into()));
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn entiende_lo_que_escribe_el_guardian() {
        // Recortado del de verdad, del 27 de diciembre de 2026.
        let m = json!({
            "version": 3, "utc_ms": 1_798_424_832_054u64, "nivel": "bien",
            "frase": "La memoria está bien: caben 44 GB más.",
            "memoria": {"usado": 53_169_549_312u64, "horas": null},
            "espera_us": {"medio": 383, "casi_todos": 1535, "peor": 26148},
            "gastan": [{"nombre": "recompresor", "guion": "", "papel": "fondo", "cpu": 7.7}],
            "crecen": [{"nombre": "python", "pid": 9, "de_mb": 100, "a_mb": 900, "minutos": 60, "gb_hora": 0.78}],
        });
        let s = del_guardian(&m);
        assert_eq!((s.nivel.as_str(), s.horas), ("bien", None));
        assert_eq!(s.crece, Some(("python".into(), 0.78)));
        assert_eq!(
            (s.espera_ms, s.gasta),
            (1.535, Some(("recompresor".into(), 7.7)))
        );
        let t = m["utc_ms"].as_u64().unwrap();
        assert!(fresco(&m, t + MINUTO, 3 * MINUTO));
        assert!(!fresco(&m, t + 4 * MINUTO, 3 * MINUTO));
        assert!(!fresco(&Value::Null, t, HORA));
        // Sin guardián, algo se sabe.
        assert!(a_mano().unwrap().frase.starts_with("Caben "));
    }

    #[test]
    fn se_para_y_se_vuelve_a_abrir_con_un_archivo() {
        let d = carpeta("parar");
        assert!(!manda_parar(&d));
        for (dice, para) in [("", true), ("sigue", false), ("para", true)] {
            fs::write(d.join(PARAR), dice).unwrap();
            assert_eq!(manda_parar(&d), para, "{dice}");
        }
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn la_ultima_huella_dice_que_paso() {
        let t = 1_798_400_000_000;
        let min = |m: u64| t + m * MINUTO;
        let como =
            |arranco, adios, ahora| hueco(t, arranco, adios, ahora).map(|h| (h.hasta, h.como));
        // Se fue la corriente: Windows no se despidió desde el arranque anterior.
        assert_eq!(
            como(min(20), Some(t - 90 * HORA), min(22)),
            Some((min(20), Como::DeGolpe))
        );
        assert_eq!(
            como(min(4), Some(min(1)), min(6)),
            Some((min(4), Como::Reinicio))
        );
        // El portátil no se apagó: lo que faltó fue esto.
        assert_eq!(como(t - HORA, None, min(3)), None);
        assert_eq!(
            como(t - HORA, None, min(90)),
            Some((min(90), Como::SinVigilar))
        );
    }

    #[test]
    fn un_ensayo_entero_escribe_y_no_manda() {
        let d = carpeta("ensayo");
        let yo = env::current_exe().unwrap();
        let yo = yo.file_stem().unwrap().to_str().unwrap().to_lowercase();
        let datos = d.join("datos-ficticios.txt");
        fs::write(&datos, "TELEGRAM_BOT_TOKEN=FICTICIO\nTELEGRAM_CHAT_ID=77\n").unwrap();
        fs::write(
            d.join("avisa.json"),
            json!({"ntfy": "x", "telegram": {"claves": datos}, "prueba": 1, "proyectos": {"Prueba": [
                {"que": "este programa", "programa": yo},
                {"que": "uno que no está", "programa": "no_existe"},
                {"que": "su puerto", "programa": yo, "contesta": true},
                {"que": "la carpeta", "escribe": d.to_str(), "cada_min": 60}]}})
            .to_string(),
        )
        .unwrap();
        let antes = ya() - 30 * MINUTO;
        fs::write(d.join("estado.json"), json!({"huella": antes}).to_string()).unwrap();
        let opciones = Opciones {
            carpeta: d.clone(),
            ensayo: Some(Duration::from_secs(1)),
        };
        let mut r = Ronda::nueva(opciones, d.clone()).unwrap();
        assert!(r.canal.is_none());
        assert!(r.destinos.clave.is_empty() && r.destinos.chat.is_empty());
        assert!(r.claves_de.is_none());
        assert_eq!(r.hay_internet(), None, "el ensayo consultó internet");
        r.vuelta(ya()).unwrap();
        let v = lee(&d.join("portatil.json"));
        assert_eq!(v["callado"], true);
        let p = v["proyectos"]["Prueba"].as_array().unwrap();
        let como: Vec<&str> = p.iter().map(|x| x["como"].as_str().unwrap()).collect();
        assert_eq!(como, ["bien", "no_se", "no_se", "bien"]);
        assert_eq!(
            r.piezas["Prueba:su puerto"].nota,
            "sin consultar el puerto durante el ensayo"
        );
        let log = fs::read_dir(&d).unwrap().flatten();
        let log = log.filter(|a| a.path().extension().is_some_and(|x| x == "log"));
        let log: String = log.map(|a| fs::read_to_string(a.path()).unwrap()).collect();
        assert!(
            log.contains("Prueba:uno que no está: no está abierto"),
            "{log}"
        );
        assert!(v["portatil"]["libre"].as_u64().unwrap() > 0);
        assert_eq!(
            v["dichos"].as_array().unwrap().last().unwrap()["titulo"],
            "Prueba de aviso"
        );
        assert_eq!(v["canales"]["ntfy"]["puesto"], true);
        // Media hora sin huella: o se apagó o estuvo cerrado, y se cuenta una vez.
        let cuenta = |r: &Ronda| {
            let suyo = |m: &&Mensaje| m.texto.starts_with("Estuv");
            r.dichos.iter().filter(suyo).count()
        };
        assert_eq!((cuenta(&r), r.foto.huecos.len()), (1, 0), "{:?}", r.dichos);
        r.vuelta(ya() + MINUTO).unwrap();
        assert_eq!(cuenta(&r), 1);
        assert!(r.sin_red.is_none() && r.canal.is_none());
        let e = lee(&d.join("estado.json"));
        assert!(e["huella"].as_u64().unwrap() > antes);
        // Abrirlo otra vez no repite la prueba.
        let opciones = Opciones {
            carpeta: d.clone(),
            ensayo: Some(Duration::from_secs(1)),
        };
        let r = Ronda::nueva(opciones, d.clone()).unwrap();
        let pruebas = r.dichos.iter().filter(|m| m.titulo == "Prueba de aviso");
        assert_eq!(pruebas.count(), 1);
        fs::remove_dir_all(d).unwrap();
    }
}
