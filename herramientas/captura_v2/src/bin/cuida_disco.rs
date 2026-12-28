//! Cuida el disco junto con la captura: mide lo que queda, dice con días de margen quién
//! lo llena y hace sitio con lo que se puede rehacer, para que la grabación, que no se
//! puede repetir, sea lo último que se pare.
//!
//!   cuida_disco vigilar <reglas.json> [--fondo-prioridad idle --fondo-afinidad ultimo ...]
//!       cada 10 min apunta lo libre en LIBRE.jsonl y escribe DISCO.json; cada `foto_cada_h`
//!       recorre el disco y compara con la foto de un día antes
//!   cuida_disco mirar <reglas.json> [--contra <foto.json.zst | mapa.json>] [--exacto]
//!       una foto ahora y quién ha crecido. --exacto pregunta a Windows lo que ocupa de
//!       verdad cada archivo (comprimidos incluidos): tarda mucho más
//!   cuida_disco barrer <reglas.json> [--de-verdad]
//!       lo que sobra y se puede rehacer; sin --de-verdad sólo lo lista
//!   cuida_disco unir <reglas.json> [--de-verdad]
//!       los archivos idénticos de carpetas cerradas pasan a ocupar una sola vez; siguen todos
//!       en su sitio. Sin --de-verdad sólo dice cuánto se libera
//!
//! Sólo borra dos cosas, y siempre con una línea antes y otra después en BARRIDO.jsonl:
//! las piezas intermedias de una carpeta de cargo (la que lleva CACHEDIR.TAG; los programas
//! ya compilados se quedan) y los archivos de una carpeta de temporales. Nunca enlaces,
//! `.git`, cintas, fotos, vídeos ni documentos, ni nada tocado hace menos de lo que diga la regla. Si algo de `salvo` no
//! está, no borra: una errata ahí dejaría sin guardar justo lo que se quería guardar.

#[macro_use]
#[path = "../sin_ventana.rs"]
mod sin_ventana;
#[allow(dead_code, unused_imports)]
#[path = "../modo_fondo.rs"]
mod modo_fondo;
#[path = "../repetidos.rs"]
mod repetidos;

use modo_fondo::ModoFondo;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const GIB: u64 = 1 << 30;
const HORA: u64 = 3_600_000;
const CADA: Duration = Duration::from_secs(600);
/// Primera línea de todo CACHEDIR.TAG (https://bford.info/cachedir/); cargo lo pone en target.
const FIRMA_CACHE: &[u8] = b"Signature: 8a477f597d28d172789f06886806bc55";
/// Lo que cargo rehace solo. Los .exe quedan en target/<perfil>/, fuera de estas carpetas.
const REHACIBLE: [&str; 5] = ["deps", "build", "incremental", ".fingerprint", "doc"];
const PROTEGIDOS: [&str; 31] = [
    "jpg", "jpeg", "png", "gif", "webp", "heic", "bmp", "tif", "tiff", "raw", "psd", "mp4", "mov",
    "mkv", "avi", "webm", "doc", "docx", "xls", "xlsx", "xlsm", "ppt", "pptx", "pdf", "odt", "ods",
    "odp", "rtf", // Las cintas, estén donde estén
    "tgll", "tgll2", "gz",
];
/// Por debajo de esto no merece la pena tocar una carpeta de cargo.
const CACHE_MINIMA: u64 = 50 << 20;
const FOTOS_QUE_QUEDAN: usize = 120;

fn error(m: impl Into<String>) -> io::Error {
    io::Error::other(m.into())
}

fn ahora_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Como lo enseña Windows: 1 GB = 2^30.
fn gb(b: u64) -> String {
    format!("{:.1}", b as f64 / GIB as f64).replace('.', ",")
}

fn clave(p: &Path) -> String {
    let s = p.display().to_string();
    // En Windows valen las dos barras y read_dir contesta con la suya.
    let s = if cfg!(windows) {
        s.replace('/', "\\")
    } else {
        s
    };
    s.trim_end_matches(['\\', '/']).to_string()
}

fn padre(r: &str) -> Option<&str> {
    r.rfind(['\\', '/']).map(|i| &r[..i])
}

fn misma(a: &str, b: &str) -> bool {
    a.replace('\\', "/")
        .eq_ignore_ascii_case(&b.replace('\\', "/"))
}

/// `r` es `raiz` o está dentro.
fn dentro(r: &str, raiz: &str) -> bool {
    r.is_char_boundary(raiz.len())
        && misma(&r[..raiz.len()], raiz)
        && matches!(r.as_bytes().get(raiz.len()), None | Some(b'/' | b'\\'))
}

// ---------- Reglas ----------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Que {
    Compilaciones,
    Temporales,
}

#[derive(Clone, Debug)]
struct Regla {
    que: Que,
    donde: Vec<PathBuf>,
    salvo: Vec<String>,
    sin_tocar_h: u64,
}

#[derive(Clone, Debug)]
struct Reglas {
    raices: Vec<PathBuf>,
    carpeta: PathBuf,
    /// Dónde dejar además DISCO.json, para quien no lee `carpeta` (el tablero).
    copia: Option<PathBuf>,
    /// Carpetas de cintas: entre todas no pasan de `tope_cintas`.
    cintas: Vec<PathBuf>,
    tope_cintas: u64,
    /// Por debajo de aquí la captura se para sola: es su `min_free_bytes`.
    reserva: u64,
    /// Por debajo tampoco se compila (`scripts/cargo_semaforo.sh`): sólo se graba.
    solo_grabar: u64,
    /// Por debajo no empiezan estudios ni encargos grandes.
    trabajo: u64,
    /// Por debajo se avisa y se barre.
    comodo: u64,
    dias_aviso: f64,
    foto_cada_h: u64,
    minimo: u64,
    topes: Vec<(String, u64)>,
    barrer: bool,
    reglas: Vec<Regla>,
    repetidos: Option<repetidos::Regla>,
}

impl Reglas {
    fn lee(p: &Path) -> io::Result<Self> {
        let lee = || Self::de(&serde_json::from_slice(&fs::read(p)?)?);
        lee().map_err(|e: io::Error| error(format!("{}: {e}", p.display())))
    }

    fn de(v: &Value) -> io::Result<Self> {
        let num = |k: &str| {
            v[k].as_f64()
                .filter(|x| *x >= 0.0)
                .ok_or_else(|| error(format!("falta {k} o no es un número")))
        };
        let gib = |k: &str| num(k).map(|x| (x * GIB as f64) as u64);
        let rutas = |v: &Value| -> Vec<PathBuf> {
            v.as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(PathBuf::from)
                .collect()
        };
        // Una suelta dependería de dónde se arranca, y en `salvo` no guardaría nada.
        let enteras = |r: &Value| {
            let (donde, salvo) = (rutas(&r["donde"]), rutas(&r["salvo"]));
            match donde.iter().chain(&salvo).find(|p| !p.is_absolute()) {
                Some(mala) => Err(error(format!("{} no es una ruta entera", mala.display()))),
                None => Ok((donde, salvo)),
            }
        };
        let mut reglas = Vec::new();
        for r in v["barrido"].as_array().into_iter().flatten() {
            let que = match r["que"].as_str() {
                Some("compilaciones") => Que::Compilaciones,
                Some("temporales") => Que::Temporales,
                otro => return Err(error(format!("no sé barrer {otro:?}"))),
            };
            let (donde, salvo) = enteras(r)?;
            // Una errata en la ruta no puede vaciar otra carpeta.
            if que == Que::Temporales {
                if let Some(mala) = donde.iter().find(|d| {
                    let n = d.file_name().map(|n| n.to_string_lossy().to_lowercase());
                    !n.is_some_and(|n| n.contains("tmp") || n.contains("temp"))
                }) {
                    return Err(error(format!("{} no parece de temporales", mala.display())));
                }
            }
            reglas.push(Regla {
                que,
                donde,
                salvo: salvo.iter().map(|p| clave(p)).collect(),
                sin_tocar_h: r["sin_tocar_h"]
                    .as_u64()
                    .filter(|h| *h > 0)
                    .ok_or_else(|| error("cada regla necesita sin_tocar_h"))?,
            });
        }
        let r = Self {
            raices: rutas(&v["raices"]),
            carpeta: v["carpeta"]
                .as_str()
                .map(PathBuf::from)
                .ok_or_else(|| error("falta carpeta"))?,
            copia: v["copia"].as_str().map(PathBuf::from),
            cintas: rutas(&v["cintas"]),
            tope_cintas: gib("tope_cintas_gb")?,
            reserva: gib("reserva_gb")?,
            solo_grabar: gib("solo_grabar_gb")?,
            trabajo: gib("trabajo_gb")?,
            comodo: gib("comodo_gb")?,
            dias_aviso: num("dias_aviso")?,
            foto_cada_h: num("foto_cada_h")?.max(1.0) as u64,
            minimo: v["minimo_mb"].as_u64().unwrap_or(32) << 20,
            topes: v["topes_gb"]
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(k, x)| Some((clave(Path::new(k)), (x.as_f64()? * GIB as f64) as u64)))
                .collect(),
            barrer: v["barrer"].as_bool().unwrap_or(false),
            reglas,
            repetidos: match &v["repetidos"] {
                Value::Null => None,
                x => {
                    let (donde, salvo) = enteras(x)?;
                    Some(repetidos::Regla {
                        donde,
                        salvo: salvo.iter().map(|p| clave(p)).collect(),
                        sin_tocar_d: x["sin_tocar_d"]
                            .as_u64()
                            .filter(|d| *d > 0)
                            .ok_or_else(|| error("repetidos necesita sin_tocar_d"))?,
                        unir: x["unir"].as_bool().unwrap_or(false),
                        cada_d: x["cada_d"].as_u64().unwrap_or(7).max(1),
                    })
                }
            },
        };
        if r.raices.is_empty() {
            return Err(error("faltan raices"));
        }
        if !(r.reserva < r.solo_grabar && r.solo_grabar < r.trabajo && r.trabajo < r.comodo) {
            return Err(error(
                "tiene que ser reserva < solo_grabar < trabajo < comodo",
            ));
        }
        Ok(r)
    }
}

// ---------- Foto del disco ----------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Suma {
    bytes: u64,
    archivos: u64,
    /// Escritura más reciente, en ms UTC.
    nuevo: u64,
}

impl Suma {
    fn mas(&mut self, o: Suma) {
        self.bytes += o.bytes;
        self.archivos += o.archivos;
        self.nuevo = self.nuevo.max(o.nuevo);
    }
}

#[derive(Debug, Default)]
struct Foto {
    utc_ms: u64,
    libre: u64,
    exacta: bool,
    segundos: f64,
    sin_leer: u64,
    /// De una carpeta más pequeña que esto la foto no dice nada.
    minimo: u64,
    carpetas: BTreeMap<String, Suma>,
}

struct Paseo<'a> {
    exacta: bool,
    minimo: u64,
    modo: Option<&'a ModoFondo>,
    vistos: u64,
    sin_leer: u64,
    carpetas: BTreeMap<String, Suma>,
}

impl Paseo<'_> {
    fn entra(&mut self, dir: &Path) -> Suma {
        let mut s = Suma::default();
        let Ok(lista) = fs::read_dir(dir) else {
            self.sin_leer += 1;
            return s;
        };
        for e in lista {
            self.vistos += 1;
            if let Some(m) = self.modo.filter(|_| self.vistos.is_multiple_of(4096)) {
                m.esperar_si_pausa();
            }
            let Ok(e) = e else {
                self.sin_leer += 1;
                continue;
            };
            match e.file_type() {
                // Un enlace cuenta donde está de verdad.
                Ok(t) if t.is_symlink() => {}
                Ok(t) if t.is_dir() => s.mas(self.entra(&e.path())),
                Ok(_) => match e.metadata() {
                    Ok(m) => s.mas(Suma {
                        bytes: if self.exacta {
                            ocupa(&e.path(), &m)
                        } else {
                            m.len()
                        },
                        archivos: 1,
                        nuevo: escrito(&m),
                    }),
                    Err(_) => self.sin_leer += 1,
                },
                Err(_) => self.sin_leer += 1,
            }
        }
        if s.bytes >= self.minimo {
            self.carpetas.insert(clave(dir), s);
        }
        s
    }
}

fn escrito(m: &fs::Metadata) -> u64 {
    m.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_millis() as u64)
}

/// Lo que mide una carpeta, sin guardar nada de lo de dentro.
fn mide(dir: &Path) -> Suma {
    Paseo {
        exacta: false,
        minimo: u64::MAX,
        modo: None,
        vistos: 0,
        sin_leer: 0,
        carpetas: BTreeMap::new(),
    }
    .entra(dir)
}

fn foto(r: &Reglas, exacta: bool, modo: Option<&ModoFondo>) -> io::Result<Foto> {
    let t = Instant::now();
    let mut p = Paseo {
        exacta,
        minimo: r.minimo,
        modo,
        vistos: 0,
        sin_leer: 0,
        carpetas: BTreeMap::new(),
    };
    // La recursión baja tanto como el árbol: con pila de sobra no hay carpeta que la tumbe.
    thread::scope(|s| {
        thread::Builder::new()
            .stack_size(256 << 20)
            .spawn_scoped(s, || {
                // La prioridad de disco es de cada hilo.
                modo.map(ModoFondo::aplicar);
                for raiz in &r.raices {
                    p.entra(raiz);
                }
            })?
            .join()
            .map_err(|_| error("el recorrido se cayó"))
    })?;
    Ok(Foto {
        utc_ms: ahora_ms(),
        libre: libre(&r.carpeta)?.0,
        exacta,
        segundos: t.elapsed().as_secs_f64(),
        sin_leer: p.sin_leer,
        minimo: r.minimo,
        carpetas: p.carpetas,
    })
}

impl Foto {
    fn guarda(&self, dir: &Path) -> io::Result<PathBuf> {
        fs::create_dir_all(dir)?;
        let v = json!({
            "utc_ms": self.utc_ms, "libre": self.libre, "exacta": self.exacta,
            "segundos": self.segundos, "sin_leer": self.sin_leer, "minimo": self.minimo,
            "carpetas": self.carpetas.iter()
                .map(|(k, s)| (k.clone(), json!([s.bytes, s.archivos, s.nuevo])))
                .collect::<serde_json::Map<_, _>>(),
        });
        let p = dir.join(format!("foto_{:013}.json.zst", self.utc_ms));
        let tmp = p.with_extension("tmp");
        fs::write(&tmp, zstd::encode_all(v.to_string().as_bytes(), 9)?)?;
        fs::rename(&tmp, &p)?;
        let mut todas = fotos(dir);
        while todas.len() > FOTOS_QUE_QUEDAN {
            fs::remove_file(todas.remove(0))?;
        }
        Ok(p)
    }

    /// Una foto de este programa, o el mapa.json que se hizo a mano el 5 de diciembre de 2026.
    fn lee(p: &Path, exacta: bool) -> io::Result<Self> {
        let mut b = fs::read(p)?;
        if p.extension().is_some_and(|e| e == "zst") {
            b = zstd::decode_all(&b[..])?;
        }
        let v: Value = serde_json::from_slice(b.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&b))?;
        if let Some(lista) = v["carpetas_top400"].as_array() {
            let campo = if exacta { "asignados" } else { "logicos" };
            let carpetas: BTreeMap<_, _> = lista
                .iter()
                .filter_map(|c| {
                    let s = Suma {
                        bytes: c[campo].as_u64()?,
                        archivos: c["archivos"].as_u64()?,
                        nuevo: 0,
                    };
                    Some((clave(Path::new(c["ruta"].as_str()?)), s))
                })
                .collect();
            return Ok(Self {
                utc_ms: fs::metadata(p).map_or(0, |m| escrito(&m)),
                libre: v["unidad"]["libre"].as_u64().unwrap_or(0),
                exacta,
                minimo: carpetas.values().map(|s| s.bytes).min().unwrap_or(0),
                carpetas,
                ..Self::default()
            });
        }
        let n = |k: &str| {
            v[k].as_u64()
                .ok_or_else(|| error(format!("{}: sin {k}", p.display())))
        };
        Ok(Self {
            utc_ms: n("utc_ms")?,
            libre: n("libre")?,
            exacta: v["exacta"].as_bool().unwrap_or(false),
            segundos: v["segundos"].as_f64().unwrap_or(0.0),
            sin_leer: n("sin_leer")?,
            minimo: n("minimo")?,
            carpetas: v["carpetas"]
                .as_object()
                .ok_or_else(|| error("foto sin carpetas"))?
                .iter()
                .map(|(k, x)| {
                    let n = |i: usize| x[i].as_u64().unwrap_or(0);
                    (
                        k.clone(),
                        Suma {
                            bytes: n(0),
                            archivos: n(1),
                            nuevo: n(2),
                        },
                    )
                })
                .collect(),
        })
    }
}

/// Las fotos guardadas, de la más vieja a la más nueva.
fn fotos(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<_> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.to_string_lossy().ends_with(".json.zst"))
        .collect();
    v.sort();
    v
}

fn hora_de(p: &Path) -> u64 {
    p.file_name()
        .and_then(|n| {
            n.to_str()?
                .strip_prefix("foto_")?
                .split('.')
                .next()?
                .parse()
                .ok()
        })
        .unwrap_or(0)
}

// ---------- Quién lo llena ----------

#[derive(Debug, PartialEq)]
struct Crece {
    ruta: String,
    bytes: u64,
    /// Lo que ocupa ahora.
    ahora: u64,
    /// Carpetas de dentro que antes no estaban.
    nuevas: usize,
}

/// Las carpetas que explican lo que ha crecido, sin contar nada dos veces: baja mientras
/// unas pocas de dentro expliquen la mayor parte y se queda donde el aumento está repartido.
/// Lo que encoge no tapa a lo que crece al lado: cada carpeta suma lo suyo y lo de dentro.
fn quien_crece(antes: &Foto, ahora: &Foto) -> Vec<Crece> {
    let de = |f: &Foto, k: &str| f.carpetas.get(k).map(|s| s.bytes);
    // De una carpeta que falta en una foto sólo se sabe que no llegaba a su mínimo:
    // se cuenta lo seguro y el resto queda en su madre.
    let cambio = |k: &str| match (de(antes, k), de(ahora, k)) {
        (Some(a), Some(b)) => b as i64 - a as i64,
        (None, Some(b)) => b.saturating_sub(antes.minimo) as i64,
        (Some(a), None) => -(a.saturating_sub(ahora.minimo) as i64),
        (None, None) => 0,
    };
    let todas: BTreeSet<&str> = antes
        .carpetas
        .keys()
        .chain(ahora.carpetas.keys())
        .map(String::as_str)
        .collect();
    let mut hijas: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut cola = Vec::new();
    // Las de dentro van detrás de su madre: del revés, cada una llega con las suyas ya sumadas.
    let mut crece: HashMap<&str, u64> = HashMap::new();
    for k in todas.iter().rev().copied() {
        let suyas = hijas.get(k).map_or(&[][..], |v| v);
        let propio = cambio(k) - suyas.iter().map(|h| cambio(h)).sum::<i64>();
        let total = propio.max(0) as u64 + suyas.iter().map(|h| crece[h]).sum::<u64>();
        crece.insert(k, total);
        match padre(k).filter(|p| todas.contains(p)) {
            Some(p) => hijas.entry(p).or_default().push(k),
            None => cola.push(k),
        }
    }
    let umbral = (cola.iter().map(|k| crece[k]).sum::<u64>() / 50).max(4 * ahora.minimo);
    // Una foto que sólo guardó lo muy grande no sabe qué carpetas había.
    let cuenta_nuevas = antes.minimo <= 4 * ahora.minimo;
    let mut sale = Vec::new();
    while let Some(k) = cola.pop() {
        let g = crece[k];
        if g < umbral {
            continue;
        }
        let suyas = hijas.get(k).map_or(&[][..], |v| v);
        let mut grandes: Vec<_> = suyas
            .iter()
            .map(|h| (crece[h], *h))
            .filter(|x| x.0 >= umbral)
            .collect();
        grandes.sort_unstable_by(|a, b| b.cmp(a));
        grandes.truncate(6);
        let suma: u64 = grandes.iter().map(|x| x.0).sum();
        let explican = suma as f64 >= 0.6 * g as f64;
        let resto = if explican { g - suma } else { g };
        if explican {
            cola.extend(grandes.iter().map(|x| x.1));
        }
        if resto >= umbral {
            sale.push(Crece {
                ruta: k.to_string(),
                bytes: resto,
                ahora: de(ahora, k).unwrap_or(0),
                nuevas: suyas
                    .iter()
                    .filter(|h| cuenta_nuevas && de(antes, h).is_none())
                    .count(),
            });
        }
    }
    sale.sort_unstable_by(|a, b| b.bytes.cmp(&a.bytes).then(a.ruta.cmp(&b.ruta)));
    sale.truncate(12);
    sale
}

/// Lo que ha bajado el disco y no está en ninguna carpeta: puntos de restauración,
/// carpetas de Windows sin permiso o archivos que estaban comprimidos y ya no.
fn sin_explicar(antes: &Foto, ahora: &Foto) -> i64 {
    let suma = |f: &Foto| -> i64 {
        f.carpetas
            .iter()
            .filter(|(k, _)| padre(k).is_none_or(|p| !f.carpetas.contains_key(p)))
            .map(|(_, s)| s.bytes as i64)
            .sum()
    };
    (antes.libre as i64 - ahora.libre as i64) - (suma(ahora) - suma(antes))
}

// ---------- Cuánto dura ----------

/// Bytes al día que baja: el peor de la pendiente mediana (Theil-Sen, a la que no engaña una
/// compilación que coge 10 GB y los devuelve) de un día y de tres, y de lo bajado en tres.
fn baja_al_dia(historia: &[(u64, u64)]) -> Option<f64> {
    const DIA: f64 = 24.0 * HORA as f64;
    let fin = historia.last()?.0;
    // Lo apuntado con el reloj adelantado no cuenta.
    let ventana = |horas: u64| {
        let v: Vec<_> = historia
            .iter()
            .filter(|x| x.0 <= fin && x.0 + horas * HORA >= fin)
            .collect();
        // Con menos de un cuarto de la ventana no se sabe nada.
        let hay = v.first().is_some_and(|x| fin - x.0 >= horas * HORA / 4);
        (hay && v.len() > 2).then_some(v)
    };
    let baja =
        |a: &(u64, u64), b: &(u64, u64)| (a.1 as f64 - b.1 as f64) / (b.0 - a.0) as f64 * DIA;
    let mediana = |v: &[&(u64, u64)]| {
        let v: Vec<_> = v.iter().step_by(v.len().div_ceil(300)).collect();
        let mut p: Vec<f64> = Vec::new();
        for (i, a) in v.iter().enumerate() {
            p.extend(v[i + 1..].iter().filter(|b| b.0 > a.0).map(|b| baja(a, b)));
        }
        p.sort_unstable_by(f64::total_cmp);
        p.get(p.len() / 2).copied()
    };
    let tres = ventana(72);
    let total = tres.as_ref().map(|v| baja(v[0], v[v.len() - 1]));
    [
        ventana(24).as_deref().and_then(mediana),
        tres.as_deref().and_then(mediana),
        total,
    ]
    .into_iter()
    .flatten()
    .reduce(f64::max)
}

#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
enum Nivel {
    Bien,
    Avisa,
    ParaTrabajo,
    SoloGrabar,
}

impl Nivel {
    fn nombre(self) -> &'static str {
        match self {
            Self::Bien => "bien",
            Self::Avisa => "avisa",
            Self::ParaTrabajo => "para_trabajo",
            Self::SoloGrabar => "solo_grabar",
        }
    }

    /// Para bajar de nivel hacen falta 5 GB más que para subir: así no va y viene.
    fn de(libre: u64, dias: Option<f64>, r: &Reglas, antes: Nivel) -> Self {
        let pasa = |tope: u64, n: Nivel| libre < tope + if antes >= n { 5 * GIB } else { 0 };
        if pasa(r.solo_grabar, Self::SoloGrabar) {
            Self::SoloGrabar
        } else if pasa(r.trabajo, Self::ParaTrabajo) {
            Self::ParaTrabajo
        } else if pasa(r.comodo, Self::Avisa) || dias.is_some_and(|d| d < r.dias_aviso) {
            Self::Avisa
        } else {
            Self::Bien
        }
    }
}

// ---------- Barrer ----------

#[derive(Debug, PartialEq)]
struct Sobra {
    que: Que,
    ruta: PathBuf,
    suma: Suma,
}

fn protegido(p: &Path) -> bool {
    // Los recibos de una cinta también: sin su receta, la pequeña no vuelve a ser la grande
    let nombre = p.file_name().map(|n| n.to_string_lossy().to_lowercase());
    if nombre.is_some_and(|n| n.contains(".tgll") || n.ends_with(".recode.json")) {
        return true;
    }
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| PROTEGIDOS.iter().any(|x| e.eq_ignore_ascii_case(x)))
}

/// Las carpetas que cargo rehace, dentro de un target (también en target/<plataforma>/<perfil>).
fn piezas(dir: &Path, hondo: u8, sale: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        if !e.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        if REHACIBLE.iter().any(|x| e.file_name() == *x) {
            sale.push(e.path());
        } else if hondo > 0 {
            piezas(&e.path(), hondo - 1, sale);
        }
    }
}

fn es_cache(dir: &Path) -> bool {
    fs::read(dir.join("CACHEDIR.TAG")).is_ok_and(|b| b.starts_with(FIRMA_CACHE))
}

fn sobra_en(dir: &Path, r: &Regla, ahora: u64, sale: &mut Vec<Sobra>) {
    let viejo = |s: &Suma| s.nuevo + r.sin_tocar_h * HORA <= ahora;
    let suya = clave(dir);
    if r.salvo.iter().any(|s| dentro(&suya, s)) {
        return;
    }
    if r.que == Que::Compilaciones && es_cache(dir) {
        // Lo que hay que salvar está dentro: no se toca ninguna de sus piezas
        if r.salvo.iter().any(|s| dentro(s, &suya)) {
            return;
        }
        let mut p = Vec::new();
        piezas(dir, 2, &mut p);
        let mut suma = Suma::default();
        p.iter().for_each(|x| suma.mas(mide(x)));
        // Cuenta lo último que se tocó en toda la carpeta, no sólo en las piezas.
        suma.nuevo = mide(dir).nuevo;
        if suma.bytes >= CACHE_MINIMA && viejo(&suma) {
            sale.push(Sobra {
                que: r.que,
                ruta: dir.to_path_buf(),
                suma,
            });
        }
        return;
    }
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(t) = e.file_type() else { continue };
        if t.is_dir() {
            if e.file_name() != ".git" {
                sobra_en(&e.path(), r, ahora, sale);
            }
        } else if r.que == Que::Temporales
            && t.is_file()
            && !protegido(&e.path())
            && !r.salvo.iter().any(|s| misma(&clave(&e.path()), s))
        {
            let Ok(m) = e.metadata() else { continue };
            let suma = Suma {
                bytes: m.len(),
                archivos: 1,
                nuevo: escrito(&m),
            };
            if viejo(&suma) {
                sale.push(Sobra {
                    que: r.que,
                    ruta: e.path(),
                    suma,
                });
            }
        }
    }
}

/// Lo que sobra según las reglas, de más a menos.
fn lo_que_sobra(r: &Reglas, ahora: u64) -> Vec<Sobra> {
    let mut v = Vec::new();
    for regla in &r.reglas {
        for d in &regla.donde {
            if !fs::symlink_metadata(d).is_ok_and(|m| m.is_symlink()) {
                sobra_en(d, regla, ahora, &mut v);
            }
        }
    }
    v.sort_by_key(|s| std::cmp::Reverse(s.suma.bytes));
    v
}

/// Cuántas cosas se pueden barrer y lo que ocupan.
type Sobrante = (usize, u64);

/// Con el disco ocupado tarda minutos.
fn cuanto_sobra(r: &Reglas) -> Sobrante {
    let v = lo_que_sobra(r, ahora_ms());
    (v.len(), v.iter().map(|s| s.suma.bytes).sum())
}

fn anota(p: &Path, v: &Value) -> io::Result<()> {
    let mut f = File::options().create(true).append(true).open(p)?;
    writeln!(f, "{v}")?;
    f.sync_data()
}

fn escrito_en(p: &Path) -> u64 {
    match fs::metadata(p) {
        Ok(m) if m.is_dir() => mide(p).nuevo,
        Ok(m) => escrito(&m),
        Err(_) => u64::MAX,
    }
}

/// Borra hasta que haya `meta` libres. Devuelve lo que ha quitado.
fn barre(r: &Reglas, sobra: &[Sobra], meta: u64) -> io::Result<u64> {
    let mut salvo = r.reglas.iter().flat_map(|x| &x.salvo);
    if let Some(falta) = salvo.find(|s| !Path::new(s).exists()) {
        return Err(error(format!(
            "no está {falta}, que había que salvar: no se barre"
        )));
    }
    let libro = r.carpeta.join("BARRIDO.jsonl");
    let mut quitado = 0;
    for s in sobra {
        if libre(&r.carpeta)?.0 >= meta {
            break;
        }
        let linea = |evento: &str, fallo: Option<String>| {
            json!({"utc_ms": ahora_ms(), "evento": evento, "ruta": s.ruta.display().to_string(),
                   "bytes": s.suma.bytes, "archivos": s.suma.archivos,
                   "escrito_utc_ms": s.suma.nuevo, "fallo": fallo})
        };
        // Alguien lo ha vuelto a usar desde que se listó.
        if escrito_en(&s.ruta) != s.suma.nuevo {
            continue;
        }
        // Sin línea en el libro no se borra.
        anota(&libro, &linea("intencion", None))?;
        let hecho = match s.que {
            Que::Temporales => fs::remove_file(&s.ruta),
            Que::Compilaciones => {
                let mut p = Vec::new();
                piezas(&s.ruta, 2, &mut p);
                p.iter().try_for_each(fs::remove_dir_all)
            }
        };
        match hecho {
            Ok(()) => {
                quitado += s.suma.bytes;
                anota(&libro, &linea("barrido", None))?;
            }
            // Lo que está en uso se queda para otra vez.
            Err(e) => anota(&libro, &linea("no_se_pudo", Some(e.to_string())))?,
        }
    }
    Ok(quitado)
}

// ---------- Windows ----------

/// (libre, total) de la unidad donde está `p`.
#[cfg(windows)]
fn libre(p: &Path) -> io::Result<(u64, u64)> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let (mut libre, mut total) = (0, 0);
    // SAFETY: ruta acabada en cero y dos enteros propios; el cuarto puntero es opcional.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            ancha(p).as_ptr(),
            &mut libre,
            &mut total,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok((libre, total))
    }
}

#[cfg(windows)]
fn ancha(p: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    let largo = p.as_os_str().len() >= 248 && p.is_absolute() && !p.starts_with(r"\\");
    let antes = if largo { r"\\?\" } else { "" };
    antes
        .encode_utf16()
        .chain(p.as_os_str().encode_wide())
        .chain(Some(0))
        .collect()
}

/// Lo que ocupa de verdad, también si Windows lo tiene comprimido.
#[cfg(windows)]
fn ocupa(p: &Path, m: &fs::Metadata) -> u64 {
    use windows_sys::Win32::Storage::FileSystem::{GetCompressedFileSizeW, INVALID_FILE_SIZE};
    let mut alto = 0;
    // SAFETY: ruta acabada en cero y un entero propio.
    let bajo = unsafe { GetCompressedFileSizeW(ancha(p).as_ptr(), &mut alto) };
    if bajo == INVALID_FILE_SIZE && io::Error::last_os_error().raw_os_error() != Some(0) {
        return m.len();
    }
    u64::from(alto) << 32 | u64::from(bajo)
}

#[cfg(not(windows))]
fn libre(p: &Path) -> io::Result<(u64, u64)> {
    let s = std::process::Command::new("df")
        .args(["-B1", "--output=avail,size"])
        .arg(p)
        .output()?;
    let t = String::from_utf8_lossy(&s.stdout);
    let mut n = t.split_whitespace().skip(2).filter_map(|x| x.parse().ok());
    n.next()
        .zip(n.next())
        .ok_or_else(|| error("df no dijo nada"))
}

#[cfg(not(windows))]
fn ocupa(_: &Path, m: &fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    m.blocks() * 512
}

// ---------- Vigilar ----------

/// Lo que ha encontrado la última foto; dura hasta la siguiente.
#[derive(Default)]
struct Hallazgo {
    utc_ms: u64,
    horas: f64,
    crecen: Vec<Crece>,
    sin_explicar: i64,
    pasados: Vec<(String, u64, u64)>,
    cintas: u64,
    /// Días hasta que las cintas lleguen a su tope, si crecen.
    dias_tope: Option<f64>,
    sobra: Sobrante,
}

fn hallazgo(r: &Reglas, antes: Option<&Foto>, ahora: &Foto, sobra: Sobrante) -> Hallazgo {
    let mide = |f: &Foto, ruta: &str| {
        let suya = f.carpetas.iter().find(|(k, _)| misma(k, ruta));
        suya.map(|x| x.1.bytes)
    };
    let horas = antes.map_or(0.0, |a| {
        ahora.utc_ms.saturating_sub(a.utc_ms) as f64 / HORA as f64
    });
    let suma = |f: &Foto| -> u64 { r.cintas.iter().filter_map(|c| mide(f, &clave(c))).sum() };
    let cintas = suma(ahora);
    // Con unas horas no se sabe a qué ritmo crecen.
    let al_dia = antes
        .filter(|_| horas >= 6.0)
        .map_or(0.0, |a| (cintas as f64 - suma(a) as f64) / horas * 24.0);
    Hallazgo {
        utc_ms: ahora.utc_ms,
        horas,
        crecen: antes.map_or_else(Vec::new, |a| quien_crece(a, ahora)),
        sin_explicar: antes.map_or(0, |a| sin_explicar(a, ahora)),
        pasados: r
            .topes
            .iter()
            .filter_map(|(k, t)| mide(ahora, k).filter(|b| b > t).map(|b| (k.clone(), b, *t)))
            .collect(),
        cintas,
        dias_tope: (al_dia > 0.0).then(|| r.tope_cintas.saturating_sub(cintas) as f64 / al_dia),
        sobra,
    }
}

/// Una frase para la ronda, el tablero o el celular.
fn frase(libre: u64, baja: Option<f64>, dias: Option<f64>, h: &Hallazgo) -> String {
    let mut s = format!("Quedan {} GB", gb(libre));
    match (baja.filter(|b| *b >= 0.1 * GIB as f64), dias) {
        (Some(b), Some(d)) => {
            s += &format!(
                " y baja {} al día: {} días de grabación.",
                gb(b as u64),
                format!("{d:.1}").replace('.', ",")
            );
        }
        _ if baja.is_some() => s += " y no baja.",
        _ => s += ".",
    }
    if let Some(c) = h.crecen.first() {
        s += &format!(
            " Lo que más crece: {} (+{} GB en {:.0} h).",
            c.ruta,
            gb(c.bytes),
            h.horas
        );
    }
    if let Some(d) = h.dias_tope.filter(|d| *d < 45.0) {
        s += &format!(
            " Las cintas ({} GB) llegan a su tope en {d:.0} días.",
            gb(h.cintas)
        );
    }
    if !h.pasados.is_empty() {
        let v: Vec<_> = h
            .pasados
            .iter()
            .map(|(k, b, t)| format!("{k} ({} de {} GB)", gb(*b), gb(*t)))
            .collect();
        s += &format!(" Pasan de su tope: {}.", v.join(", "));
    }
    s
}

fn estado(
    r: &Reglas,
    historia: &[(u64, u64)],
    total: u64,
    antes: Nivel,
    h: &Hallazgo,
) -> (Nivel, Value) {
    let libre = historia.last().map_or(0, |x| x.1);
    let baja = baja_al_dia(historia);
    let dias = baja
        .filter(|b| *b >= 0.1 * GIB as f64)
        .map(|b| libre.saturating_sub(r.reserva) as f64 / b);
    let n = Nivel::de(libre, dias, r, antes);
    let v = json!({
        "utc_ms": historia.last().map(|x| x.0), "libre": libre, "total": total, "nivel": n.nombre(),
        "baja_dia": baja.map(|b| b as i64), "dias": dias.map(|d| (d * 10.0).round() / 10.0),
        "frase": frase(libre, baja, dias, h),
        "foto_utc_ms": h.utc_ms, "foto_horas": h.horas, "sin_explicar": h.sin_explicar,
        "crecen": h.crecen.iter().map(|c| json!({
            "ruta": c.ruta, "bytes": c.bytes, "ahora": c.ahora, "nuevas": c.nuevas})).collect::<Vec<_>>(),
        "pasan_de_su_tope": h.pasados.iter().map(|(k, b, t)| json!({
            "ruta": k, "bytes": b, "tope": t})).collect::<Vec<_>>(),
        "cintas": h.cintas, "tope_cintas": r.tope_cintas,
        "dias_hasta_el_tope": h.dias_tope.map(|d| d.round()),
        "sobra": {"cuantas": h.sobra.0, "bytes": h.sobra.1},
    });
    (n, v)
}

fn pon(p: &Path, texto: &str) -> io::Result<()> {
    let tmp = p.with_extension("tmp");
    fs::write(&tmp, texto)?;
    fs::rename(&tmp, p)
}

/// Lo que quedó escrito la última vez, o nada.
fn lee_json(p: &Path) -> Value {
    let leido = fs::read(p).ok();
    leido
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn lee_historia(p: &Path) -> Vec<(u64, u64)> {
    let Ok(f) = File::open(p) else {
        return Vec::new();
    };
    io::BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter_map(|l| {
            let v: Value = serde_json::from_str(&l).ok()?;
            Some((v["utc_ms"].as_u64()?, v["libre"].as_u64()?))
        })
        .collect()
}

/// La foto con la que comparar una de `ahora`: de su mismo tipo, la más cercana a un día antes.
fn de_un_dia_antes(dir: &Path, ahora: &Foto) -> Option<Foto> {
    let meta = ahora.utc_ms.saturating_sub(24 * HORA);
    let mut v = fotos(dir);
    v.retain(|p| hora_de(p) < ahora.utc_ms);
    v.sort_by_key(|p| hora_de(p).abs_diff(meta));
    v.iter()
        .filter_map(|p| Foto::lee(p, false).ok())
        .find(|f| f.exacta == ahora.exacta)
}

struct Vigia<'a> {
    r: Reglas,
    modo: Option<&'a ModoFondo>,
    historia: Vec<(u64, u64)>,
    nivel: Nivel,
    hallazgo: Hallazgo,
    /// Cuándo se barrió por última vez.
    barrido: u64,
    /// El recorrido que esté en marcha, que vuelve con lo que sobra.
    mirando: Option<thread::JoinHandle<io::Result<(Foto, Sobrante)>>>,
    /// La última vez que se unieron repetidos, y la que esté en marcha.
    unido: Value,
    uniendo: Option<thread::JoinHandle<io::Result<repetidos::Union>>>,
    /// Lo que falló la última vez: nadie mira la salida de un programa sin ventana.
    aviso: Option<String>,
}

impl<'a> Vigia<'a> {
    /// Al volver a abrirse sigue donde iba, con lo que dijo la última foto.
    fn sigue(r: Reglas, modo: Option<&'a ModoFondo>) -> Self {
        let dir = r.carpeta.join("fotos");
        let ultima = fotos(&dir)
            .iter()
            .rev()
            .filter_map(|p| Foto::lee(p, false).ok())
            .find(|f| !f.exacta);
        // Lo que sobra no se vuelve a buscar aquí: tarda minutos, y lo primero es medir.
        let s = &lee_json(&r.carpeta.join("DISCO.json"))["sobra"];
        let n = |k: &str| s[k].as_u64().unwrap_or(0);
        let sobra = (n("cuantas") as usize, n("bytes"));
        Self {
            modo,
            historia: lee_historia(&r.carpeta.join("LIBRE.jsonl")),
            nivel: Nivel::Bien,
            hallazgo: ultima.map_or_else(Hallazgo::default, |f| {
                hallazgo(&r, de_un_dia_antes(&dir, &f).as_ref(), &f, sobra)
            }),
            barrido: 0,
            mirando: None,
            unido: lee_json(&r.carpeta.join("UNIDOS.json")),
            uniendo: None,
            aviso: None,
            r,
        }
    }

    fn pasada(&mut self, ahora: u64, (libre_ya, total): (u64, u64)) -> io::Result<()> {
        let r = &self.r.clone();
        let libro = r.carpeta.join("LIBRE.jsonl");
        self.historia.push((ahora, libre_ya));
        anota(&libro, &json!({"utc_ms": ahora, "libre": libre_ya}))?;
        if self.historia.len() > 20_000 {
            self.historia.drain(..10_000);
            let t: String = self
                .historia
                .iter()
                .map(|(t, l)| format!("{}\n", json!({"utc_ms": t, "libre": l})))
                .collect();
            pon(&libro, &t)?;
        }
        let antes = self.nivel;
        if let Some(h) = self.mirando.take_if(|h| h.is_finished()) {
            let dir = r.carpeta.join("fotos");
            let (f, sobra) = h
                .join()
                .unwrap_or_else(|_| Err(error("el recorrido se cayó")))?;
            self.hallazgo = hallazgo(r, de_un_dia_antes(&dir, &f).as_ref(), &f, sobra);
            f.guarda(&dir)?;
        }
        // Se escribe antes y después: barrer tarda, y mientras tanto alguien puede estar mirando.
        self.escribe(total, antes)?;
        // Si el disco se pone peor, se mira ya quién ha sido, sin esperar a la hora.
        let toca = self.hallazgo.utc_ms + r.foto_cada_h * HORA <= ahora
            || (self.nivel > antes && self.hallazgo.utc_ms + 2 * HORA <= ahora);
        // En otro hilo: con el disco ocupado el recorrido tarda media hora (visto el 27 de
        // diciembre), y lo que queda libre hay que mirarlo siempre.
        if toca && self.mirando.is_none() {
            let (r, modo) = (r.clone(), self.modo.cloned());
            self.mirando = Some(thread::Builder::new().spawn(move || {
                modo.as_ref().map(ModoFondo::aplicar);
                Ok((foto(&r, false, modo.as_ref())?, cuanto_sobra(&r)))
            })?);
        }
        // Buscar lo que sobra recorre muchas carpetas: con prisa cada hora y, si no, con cada foto.
        let descanso = if self.nivel >= Nivel::ParaTrabajo {
            1
        } else {
            r.foto_cada_h
        };
        if r.barrer && self.nivel >= Nivel::Avisa && self.barrido + descanso * HORA <= ahora {
            self.barrido = ahora;
            barre(r, &lo_que_sobra(r, ahora), r.comodo + 5 * GIB)?;
        }
        let unido = self.une_repetidos(ahora);
        self.escribe(total, antes)?;
        unido
    }

    /// Cada varios días y en otro hilo: tarda, y mientras tanto hay que seguir mirando el disco.
    fn une_repetidos(&mut self, ahora: u64) -> io::Result<()> {
        if let Some(h) = self.uniendo.take_if(|h| h.is_finished()) {
            let u = h
                .join()
                .unwrap_or_else(|_| Err(error("unir repetidos se cayó")));
            self.unido = match &u {
                Ok(u) => u.json(),
                Err(e) => json!({"utc_ms": ahora, "fallo": e.to_string()}),
            };
            pon(
                &self.r.carpeta.join("UNIDOS.json"),
                &format!("{:#}\n", self.unido),
            )?;
            u?;
        }
        let Some(g) = self.r.repetidos.clone().filter(|g| g.unir) else {
            return Ok(());
        };
        let ultima = self.unido["utc_ms"].as_u64().unwrap_or(0);
        if self.uniendo.is_none() && ultima + g.cada_d * 24 * HORA <= ahora {
            let (r, modo) = (self.r.clone(), self.modo.cloned());
            self.uniendo =
                Some(thread::Builder::new().spawn(move || {
                    repetidos::unir(&r, &g, SystemTime::now(), true, modo.as_ref())
                })?);
        }
        Ok(())
    }

    fn escribe(&mut self, total: u64, antes: Nivel) -> io::Result<()> {
        let (n, mut v) = estado(&self.r, &self.historia, total, antes, &self.hallazgo);
        self.nivel = n;
        v["aviso"] = json!(self.aviso);
        v["unido"] = self.unido.clone();
        let texto = format!("{v:#}\n");
        if let Some(c) = &self.r.copia {
            // Es para mirar: si no se puede, lo demás sigue.
            pon(c, &texto).unwrap_or_else(|e| eprintln!("AVISO: {}: {e}", c.display()));
        }
        pon(&self.r.carpeta.join("DISCO.json"), &texto)
    }
}

/// Uno solo por carpeta, vigile o barra. `None` si ya hay otro.
fn cerrojo(carpeta: &Path) -> io::Result<Option<File>> {
    let f = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(carpeta.join("cuida_disco.lock"))?;
    match f.try_lock() {
        Ok(()) => Ok(Some(f)),
        Err(fs::TryLockError::WouldBlock) => Ok(None),
        Err(fs::TryLockError::Error(e)) => Err(e),
    }
}

fn vigilar(reglas: &Path, r: Reglas, modo: Option<&ModoFondo>) -> io::Result<()> {
    let Some(_uno) = cerrojo(&r.carpeta)? else {
        eprintln!("ya hay otro vigilando {}: este sale", r.carpeta.display());
        return Ok(());
    };
    if let Some(m) = modo {
        let i = m.aplicar();
        i.errores.iter().for_each(|e| eprintln!("AVISO: {e}"));
    }
    let mut v = Vigia::sigue(r, modo);
    loop {
        if let Some(m) = modo {
            m.esperar_si_pausa();
        }
        // Un cambio en las reglas vale desde la siguiente vuelta, sin cerrar nada.
        let nuevas = Reglas::lee(reglas).and_then(|r| {
            let misma = r.carpeta == v.r.carpeta;
            misma
                .then_some(r)
                .ok_or_else(|| error("para cambiar carpeta hay que cerrarlo"))
        });
        let hecho = libre(&v.r.carpeta).and_then(|l| {
            if let Ok(r) = &nuevas {
                v.r = r.clone();
            }
            v.pasada(ahora_ms(), l)
        });
        v.aviso = hecho.err().or(nuevas.err()).map(|e| e.to_string());
        thread::sleep(CADA);
    }
}

fn mirar(
    r: &Reglas,
    contra: Option<&Path>,
    exacto: bool,
    modo: Option<&ModoFondo>,
) -> io::Result<()> {
    if let Some(m) = modo {
        m.aplicar();
    }
    let dir = r.carpeta.join("fotos");
    let f = foto(r, exacto, modo)?;
    let antes = match contra {
        Some(p) => Some(Foto::lee(p, exacto)?),
        None => de_un_dia_antes(&dir, &f),
    };
    f.guarda(&dir)?;
    let archivos: u64 = r
        .raices
        .iter()
        .filter_map(|x| f.carpetas.get(&clave(x)))
        .map(|s| s.archivos)
        .sum();
    println!(
        "Quedan {} GB. He mirado {archivos} archivos en {:.0} s; {} no se dejan leer.",
        gb(f.libre),
        f.segundos,
        f.sin_leer
    );
    let Some(a) = antes else {
        println!("Es la primera foto: la siguiente ya dirá quién crece.");
        return Ok(());
    };
    println!(
        "Desde hace {:.1} días el disco ha bajado {} GB. Han crecido:",
        f.utc_ms.saturating_sub(a.utc_ms) as f64 / (24.0 * HORA as f64),
        gb(a.libre.saturating_sub(f.libre))
    );
    for c in quien_crece(&a, &f) {
        let n = if c.nuevas > 0 {
            format!(", {} carpetas nuevas", c.nuevas)
        } else {
            String::new()
        };
        println!(
            "  +{:>6} GB  {}  (ocupa {}{n})",
            gb(c.bytes),
            c.ruta,
            gb(c.ahora)
        );
    }
    let x = sin_explicar(&a, &f);
    if x.unsigned_abs() > 2 * GIB {
        println!(
            "  {}{} GB no están en ninguna carpeta que se pueda leer.",
            if x < 0 { "-" } else { "+" },
            gb(x.unsigned_abs())
        );
    }
    Ok(())
}

fn barrer(r: &Reglas, de_verdad: bool) -> io::Result<()> {
    let v = lo_que_sobra(r, ahora_ms());
    let total: u64 = v.iter().map(|s| s.suma.bytes).sum();
    for s in v.iter().take(40) {
        println!(
            "  {:>6} GB  {:?}  {}",
            gb(s.suma.bytes),
            s.que,
            s.ruta.display()
        );
    }
    println!("{} cosas, {} GB que se pueden rehacer.", v.len(), gb(total));
    if de_verdad {
        let _uno = cerrojo(&r.carpeta)?.ok_or_else(|| error("hay otro en marcha: no se barre"))?;
        let antes = libre(&r.carpeta)?.0;
        barre(r, &v, u64::MAX)?;
        println!(
            "Había {} GB libres y ahora hay {}. La lista está en BARRIDO.jsonl.",
            gb(antes),
            gb(libre(&r.carpeta)?.0)
        );
    }
    Ok(())
}

fn unir(r: &Reglas, de_verdad: bool, modo: Option<&ModoFondo>) -> io::Result<()> {
    let g = r
        .repetidos
        .as_ref()
        .ok_or_else(|| error("en las reglas falta «repetidos»"))?;
    // Otro que uniera a la vez usaría el mismo archivo de paso, y uno acabaría con lo del otro.
    let _uno = if de_verdad {
        Some(cerrojo(&r.carpeta)?.ok_or_else(|| error("hay otro en marcha: no se une"))?)
    } else {
        None
    };
    let antes = libre(&r.carpeta)?.0;
    let t = Instant::now();
    let u = repetidos::unir(r, g, SystemTime::now(), de_verdad, modo)?;
    println!(
        "He mirado {} archivos de {} carpetas en las que nadie toca nada desde hace {} días, en {:.0} min.",
        u.mirados,
        u.lotes,
        g.sin_tocar_d,
        t.elapsed().as_secs_f64() / 60.0
    );
    for (k, b) in &u.por_raiz {
        println!("  {:>6} GB  {k}", gb(*b));
    }
    if de_verdad {
        println!(
            "{} archivos repetidos ocupan ahora una sola vez. Había {} GB libres y ahora hay {}.",
            u.archivos,
            gb(antes),
            gb(libre(&r.carpeta)?.0)
        );
    } else {
        println!(
            "Hay {} archivos repetidos: unirlos libera {} GB.",
            u.archivos,
            gb(u.bytes)
        );
    }
    if u.se_quedan > 0 {
        println!(
            "{} se quedan como están: en uso o sin permiso.",
            u.se_quedan
        );
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let tiene = |x: &str| a.iter().any(|y| y == x);
    let (Some(orden), Some(reglas)) = (a.first(), a.get(1)) else {
        eprintln!(
            "uso: cuida_disco vigilar|mirar|barrer|unir <reglas.json> [--contra <foto>] [--exacto] [--de-verdad]"
        );
        std::process::exit(2);
    };
    let r = Reglas::lee(Path::new(reglas))?;
    fs::create_dir_all(&r.carpeta)?;
    let modo = modo_fondo::desde_args(&a);
    match orden.as_str() {
        "vigilar" => vigilar(Path::new(reglas), r, modo.as_ref()),
        "mirar" => {
            let contra = a
                .iter()
                .position(|x| x == "--contra")
                .and_then(|i| a.get(i + 1));
            mirar(&r, contra.map(Path::new), tiene("--exacto"), modo.as_ref())
        }
        "barrer" => barrer(&r, tiene("--de-verdad")),
        "unir" => unir(&r, tiene("--de-verdad"), modo.as_ref()),
        otra => Err(error(format!("no sé hacer {otra}"))),
    }
}

#[cfg(test)]
#[path = "../cuida_disco_pruebas.rs"]
mod pruebas;
