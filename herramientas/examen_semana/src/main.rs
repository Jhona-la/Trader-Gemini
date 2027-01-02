//! El examen de papel de cada día: lo que apuntó graba_bolsa.exe pasa entero por el programa de verdad, con su libro, sus turnos y
//! un segundo de tardanza, y queda escrito lo que habría ganado cada manera. No tiene claves ni pone órdenes.
//!
//! examen_semana RECETA.json [AAAA-MM-DD]
//!
//! Sin nada, en Windows, se pone solo: una tarea que lo corre cada noche a las 19:20 con la receta.json de al lado, sin ventana y con
//! la prioridad más baja, y la primera vez en el momento. Con --quita se va. Lo que dice queda en ultimo.txt.
//!
//! Sin día, hace los que falten: de lunes a viernes, con la grabación entera de ese día en UTC. La receta dice dónde está todo; las
//! rutas que no empiezan por el disco cuelgan de su carpeta. Una que acaba en * vale por todas las que empiezan así; de los
//! contratos, la última:
//!
//! {"grabaciones": ["semana_*"], "programa": "programa_examen.exe", "contratos": "contratos_*", "salida": "examenes",
//!  "cuentas": [50, 500, 2000], "maneras": [{"nombre": "nueva", "entorno": {"TG_CARTERA_BOLSA_SEMANA": "sitio.bin"}}]}
//!
//! `programa` es el de pruebas de la biblioteca (cargo test --release --lib --no-run), que lleva dentro cartera_viva::simula. A cada
//! archivo del entorno se le pone solo su _SHA256. Escribe examenes.csv y EXAMENES.md en `salida`. La carpeta del día ocupa un giga y
//! se borra al acabar; los precios de antes se guardan para no volver a bajarlos.
#![forbid(unsafe_code)]
#![cfg_attr(windows, windows_subsystem = "windows")]

use chrono::{DateTime, Datelike, Days, NaiveDate, NaiveDateTime, Weekday};
use flate2::read::MultiGzDecoder;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
    time::Duration,
};

type Resultado<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const WEB: &str = "https://data.binance.vision/data/futures/um/daily";
const HORA: i64 = 3_600_000;
const MINUTO: i64 = 60_000;
/// Los días de velas que pide el programa al arrancar, con de sobra.
const ANTES: usize = 26;
const SEGUNDOS: usize = 3_600;
/// Lo que tarda de más un aviso antes de darlo por malo.
const TARDE_MS: i64 = 2_000;
/// Lo que tiene que quedar libre en el disco para empezar.
const LIBRE_MB: u64 = 3_000;

#[derive(Deserialize)]
struct Receta {
    grabaciones: Vec<PathBuf>,
    programa: PathBuf,
    contratos: PathBuf,
    salida: PathBuf,
    cuentas: Vec<f64>,
    /// De lunes a viernes.
    maneras: Vec<Manera>,
    /// Con la bolsa cerrada. Sin ninguna, los cierres no se examinan.
    #[serde(default)]
    cierres: Vec<Manera>,
    /// Veces que se pasa cada cosa, con la cuenta un poco distinta cada vez. Diez centavos de más cambian qué órdenes se llenan, y
    /// con una sola pasada el mismo día da 11 o 18 %.
    #[serde(default = "cinco")]
    repite: usize,
}

fn cinco() -> usize {
    5
}

#[derive(Clone, Deserialize)]
struct Manera {
    nombre: String,
    #[serde(default)]
    entorno: BTreeMap<String, String>,
}

/// Un archivo de media hora de la grabadora.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Tramo {
    ms: i64,
    reinicio: u32,
    clase: String,
    ruta: PathBuf,
}

/// libros_AAAAMMDD_HHMM[_N].csv.gz: empieza a esa hora UTC.
fn tramo(ruta: &Path) -> Option<Tramo> {
    let nombre = ruta.file_name()?.to_str()?.strip_suffix(".csv.gz")?;
    let mut v = nombre.split('_');
    let clase = v
        .next()
        .filter(|c| ["libros", "indice", "tratos"].contains(c))?;
    let hora = format!("{}{}", v.next()?, v.next()?);
    let t = NaiveDateTime::parse_from_str(&hora, "%Y%m%d%H%M").ok()?;
    let reinicio = v.next().map_or(Some(0), |x| x.parse().ok())?;
    v.next().is_none().then(|| Tramo {
        ms: t.and_utc().timestamp_millis(),
        reinicio,
        clase: clase.into(),
        ruta: ruta.into(),
    })
}

fn tramos(carpetas: &[PathBuf], ahora: i64) -> Resultado<Vec<Tramo>> {
    let mut todos = Vec::new();
    for c in carpetas {
        for e in fs::read_dir(c).map_err(|e| format!("{}: {e}", c.display()))? {
            todos.extend(tramo(&e?.path()).filter(|t| t.ms + HORA / 2 <= ahora));
        }
    }
    todos.sort();
    Ok(todos)
}

/// Lo que dice una línea: cuándo, de quién, y sus números.
struct Fila {
    t: i64,
    s: String,
    v: [f64; 4],
}

/// Lo de un segundo: la foto que la grabadora vuelca al empezar un archivo, lo que llegó y cuánto se retrasó.
struct Pulso {
    ms: i64,
    fotos: Vec<Fila>,
    filas: Vec<Fila>,
    /// Los cortes de conexión, con su hora: `true` si se abre uno.
    cortes: Vec<(i64, String, bool)>,
}

fn corte(x: &str) -> Option<(String, bool)> {
    let (i, _) = x.char_indices().last()?;
    Some((x[..i].to_owned(), x.ends_with('-')))
}

fn lineas(ruta: &Path) -> Resultado<impl Iterator<Item = std::io::Result<String>>> {
    let f = File::open(ruta).map_err(|e| format!("{}: {e}", ruta.display()))?;
    Ok(BufReader::with_capacity(1 << 18, MultiGzDecoder::new(f)).lines())
}

/// Cada `*` resume el retraso de lo que llegó desde el anterior. Es lo mismo que hace scripts/ticks_a_simula.py.
fn pulsos(
    todos: &[Tramo],
    clase: &str,
    inicio: i64,
    mut da: impl FnMut(Pulso, i64),
) -> Resultado<()> {
    let desde = inicio
        - if clase == "tratos" {
            2 * HORA
        } else {
            HORA / 2
        };
    let suyos = |t: &&Tramo| t.clase == clase && (desde..=inicio + HORA).contains(&t.ms);
    let mut previo: Option<Pulso> = None;
    for tramo in todos.iter().filter(suyos) {
        let mut fotos = Some(Vec::new());
        for linea in lineas(&tramo.ruta)? {
            let linea = linea.map_err(|e| format!("{}: {e}", tramo.ruta.display()))?;
            let mut v = linea.trim_end().split(';');
            let mala = || format!("{}: {linea}", tramo.ruta.display());
            let t: i64 = v.next().and_then(|x| x.parse().ok()).ok_or_else(mala)?;
            let s = v.next().ok_or_else(mala)?;
            match s {
                "*" => {
                    let retraso = v.nth(1).and_then(|x| x.parse().ok()).ok_or_else(mala)?;
                    let sigue = previo.as_ref().is_some_and(|p| t / 1000 == p.ms / 1000 + 1);
                    if let Some(p) = previo.take() {
                        da(p, retraso);
                    }
                    // Al cambiar de archivo se vuelcan otra vez los últimos libros, con su hora de antes
                    let foto = fotos.take().filter(|_| !sigue || tramo.reinicio > 0);
                    previo = Some(Pulso {
                        ms: t,
                        fotos: foto.unwrap_or_default(),
                        filas: Vec::new(),
                        cortes: Vec::new(),
                    });
                    if t >= inicio + HORA + 3_000 && clase != "tratos" {
                        return Ok(());
                    }
                }
                "!" => {
                    let (canal, abre) = v.next().and_then(corte).ok_or_else(mala)?;
                    if let (None, Some(p)) = (&fotos, &mut previo) {
                        p.cortes.push((t, canal, abre));
                    }
                }
                _ => {
                    let mut x = [f64::NAN; 4];
                    for (x, y) in x.iter_mut().zip(v) {
                        *x = y.parse().map_err(|_| mala())?;
                    }
                    let fila = Fila {
                        t,
                        s: s.into(),
                        v: x,
                    };
                    match (&mut fotos, &mut previo) {
                        (Some(f), _) => f.push(fila),
                        (None, Some(p)) => p.filas.push(fila),
                        (None, None) => return Err(mala().into()),
                    }
                }
            }
        }
    }
    if let Some(p) = previo {
        da(p, 0);
    }
    Ok(())
}

/// Una fila de cola.bin: milisegundo de la hora, contrato, clase y cuatro números.
type Suceso = (u32, u16, u16, [f64; 4]);

/// Lo que el simulador lee de una hora, y lo que hace falta para las velas y los minutos de ese día.
struct Hora {
    libro: Vec<f32>,
    indice: Vec<f32>,
    sucesos: Vec<Vec<Suceso>>,
    bien: Vec<bool>,
}

/// La última observación anterior a cada segundo, por contrato.
struct Ultimo(Vec<i64>);

impl Ultimo {
    fn toca(&mut self, i: Option<usize>, t: i64) -> Option<usize> {
        let i = i.filter(|i| self.0.get(*i).is_some_and(|x| t >= *x))?;
        self.0[i] = t;
        Some(i)
    }
}

fn convierte(
    todos: &[Tramo],
    cual: &HashMap<&str, usize>,
    inicio: i64,
    abiertas: &mut BTreeSet<String>,
) -> Resultado<Hora> {
    let n = cual.len();
    let tam = SEGUNDOS * n;
    let mut h = Hora {
        libro: vec![f32::NAN; 5 * tam],
        indice: vec![f32::NAN; tam],
        sucesos: vec![Vec::new(); SEGUNDOS],
        bien: vec![true; SEGUNDOS],
    };
    let mut previos: BTreeMap<usize, (i64, [f64; 4])> = BTreeMap::new();
    let mut llegan: BTreeMap<usize, i64> = BTreeMap::new();
    let clases = ["tratos", "libros", "indice"];
    for clase in clases
        .into_iter()
        .filter(|c| todos.iter().any(|t| t.clase == *c))
    {
        let mut ultimo = Ultimo(vec![-1; tam]);
        let mut marcas = vec![false; SEGUNDOS];
        let mut mala = Ok(());
        // Los cortes van apuntados en las tres series. Los de antes de esta hora sólo se buscan en la más corta
        let mut suyas = BTreeSet::new();
        let abiertas = match clase {
            "tratos" => &mut *abiertas,
            _ => &mut suyas,
        };
        pulsos(todos, clase, inicio, |p, retraso| {
            let seg = usize::try_from((p.ms - inicio).div_euclid(1_000));
            let seg = seg.ok().filter(|s| *s < SEGUNDOS);
            if let Some(s) = seg {
                marcas[s] = true;
                h.bien[s] &= abiertas.is_empty() && retraso <= TARDE_MS;
            }
            let fotos = p
                .fotos
                .iter()
                .map(|f| (f, p.ms.max(f.t), clase == "tratos"));
            let filas = p.filas.iter().map(|f| (f, f.t, retraso > TARDE_MS));
            for (f, visto, tarde) in fotos.chain(filas) {
                let Some(&j) = cual.get(f.s.as_str()) else {
                    continue;
                };
                if f.t >= inicio + HORA {
                    continue;
                }
                // La foto del segundo u lleva lo de antes de u
                let k = (f.t - inicio).div_euclid(1_000) + 1;
                let i = (f.t >= inicio - 2 * HORA)
                    .then(|| k.max(0) as usize * n + j)
                    .filter(|i| *i < tam);
                let ms = visto - inicio;
                let dentro = (0..HORA).contains(&ms).then_some(ms as usize / 1_000);
                let suma = if tarde { 4 } else { 0 };
                match clase {
                    "indice" => {
                        if let Some(s) = dentro.filter(|_| !tarde) {
                            let x = llegan.entry(s).or_insert(ms);
                            *x = ms.max(*x);
                        }
                        if let Some(i) = ultimo.toca(i, f.t) {
                            h.indice[i] = f.v[0] as f32;
                        }
                    }
                    "libros" => {
                        if let Some(i) = ultimo.toca(i, f.t) {
                            h.libro[5 * i] = f.v[0] as f32;
                            h.libro[5 * i + 1] = f.v[2] as f32;
                        }
                        match dentro {
                            Some(s) => h.sucesos[s].push((ms as u32, j as u16, 2 + suma, f.v)),
                            None if ms < 0 && !tarde => {
                                let x = previos.entry(j).or_insert((ms, f.v));
                                if ms >= x.0 {
                                    *x = (ms, f.v);
                                }
                            }
                            None => {}
                        }
                    }
                    _ => {
                        let [p, q, venta, _] = f.v;
                        let vale = |x: f64| x > 0.0 && x.is_finite();
                        if !vale(p) || !vale(q) || venta != 0.0 && venta != 1.0 {
                            mala = Err(format!("trato que no se entiende: {} {}", f.t, f.s));
                            continue;
                        }
                        if let Some(i) = ultimo.toca(i, f.t) {
                            h.libro[5 * i + 2] = p as f32;
                        }
                        if let Some(i) = i.filter(|_| k >= 0) {
                            h.libro[5 * i + 3] = h.libro[5 * i + 3].min(p as f32);
                            h.libro[5 * i + 4] = h.libro[5 * i + 4].max(p as f32);
                        }
                        if let Some(s) = dentro {
                            let fila = [p, q, 0.0, 0.0];
                            h.sucesos[s].push((ms as u32, j as u16, venta as u16 + suma, fila));
                        }
                    }
                }
            }
            for (t, canal, abre) in p.cortes {
                if t < inicio + HORA {
                    let s = usize::try_from((t - inicio).div_euclid(1_000)).ok();
                    if let Some(s) = s.filter(|s| *s < SEGUNDOS) {
                        h.bien[s] = false;
                    }
                    if abre {
                        abiertas.insert(canal);
                    } else {
                        abiertas.remove(&canal);
                    }
                }
            }
        })?;
        mala?;
        for (bien, marca) in h.bien.iter_mut().zip(&marcas) {
            *bien &= marca;
        }
        // Sigue valiendo lo último que se vio. Los extremos de cada segundo no se arrastran
        for i in n..tam {
            if ultimo.0[i] >= 0 {
                continue;
            }
            match clase {
                "indice" => h.indice[i] = h.indice[i - n],
                "libros" => h.libro.copy_within(5 * (i - n)..5 * (i - n) + 2, 5 * i),
                _ => h.libro[5 * i + 2] = h.libro[5 * (i - n) + 2],
            }
        }
    }
    for x in h
        .libro
        .as_chunks_mut::<5>()
        .0
        .iter_mut()
        .filter(|x| x[2].is_nan())
    {
        x[2] = (x[0] + x[1]) / 2.0;
    }
    for (s, ms) in llegan {
        h.sucesos[s].push((ms as u32, 0, 3, [0.0; 4]));
    }
    // Una hora también se puede empezar a leer sin haber abierto la anterior
    let antes = previos.iter().map(|(j, (_, v))| (0, *j as u16, 2, *v));
    h.sucesos[0].splice(..0, antes);
    for s in &mut h.sucesos {
        s.sort_by_key(|x| x.0);
    }
    Ok(h)
}

/// Los canales que siguen cortados al empezar.
fn cortados(todos: &[Tramo], desde: i64) -> Resultado<BTreeSet<String>> {
    let mut abiertas = BTreeSet::new();
    for t in todos.iter().filter(|t| t.ms < desde && t.clase == "tratos") {
        for linea in lineas(&t.ruta)? {
            let linea = linea?;
            let mut v = linea.trim_end().split(';').skip(1);
            if v.next() == Some("!") {
                match v.next().and_then(corte) {
                    Some((canal, true)) => drop(abiertas.insert(canal)),
                    Some((canal, false)) => drop(abiertas.remove(&canal)),
                    None => {}
                }
            }
        }
    }
    Ok(abiertas)
}

fn en_bytes<const N: usize, T: Copy>(v: &[T], f: fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|x| f(*x)).collect()
}

impl Hora {
    fn guarda(&self, carpeta: &Path, hora: i64, n: usize) -> Resultado<()> {
        for (nombre, datos) in [("libro", &self.libro), ("indice", &self.indice)] {
            let ruta = carpeta.join(nombre).join(format!("{hora}.bin"));
            fs::write(ruta, en_bytes(datos, f32::to_le_bytes))?;
        }
        let f = File::create(carpeta.join("cola").join(format!("{hora}.zip")))?;
        let mut z = zip::ZipWriter::new(std::io::BufWriter::new(f));
        let rapido = zip::write::FileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .compression_level(Some(3));
        z.start_file("cola.bin", rapido)?;
        z.write_all(b"COL1")?;
        z.write_all(&(n as u32).to_le_bytes())?;
        z.write_all(&self.bien.iter().map(|x| u8::from(*x)).collect::<Vec<_>>())?;
        for s in &self.sucesos {
            let mut filas = Vec::with_capacity(40 * s.len());
            for (ms, j, clase, v) in s {
                filas.extend(ms.to_le_bytes());
                filas.extend(j.to_le_bytes());
                filas.extend(clase.to_le_bytes());
                filas.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            }
            z.write_all(&filas)?;
        }
        z.finish()?.flush()?;
        Ok(())
    }
}

/// Lo que hay dentro de un archivo de la web pública. Uno vacío es un día en que el contrato no existía.
fn abre(zip: &[u8]) -> Resultado<Vec<Vec<String>>> {
    let mut texto = String::new();
    if !zip.is_empty() {
        let mut z = zip::ZipArchive::new(std::io::Cursor::new(zip))?;
        z.by_index(0)?.read_to_string(&mut texto)?;
    }
    let filas = texto
        .lines()
        .filter(|l| l.starts_with(|c: char| c.is_ascii_digit()));
    Ok(filas
        .map(|l| l.split(',').map(str::to_owned).collect())
        .collect())
}

/// Un archivo de la web pública de Binance, o el que se guardó otra noche.
fn trae(
    web: &reqwest::blocking::Client,
    pide: &Pide,
    guardados: &Path,
) -> Resultado<Vec<Vec<String>>> {
    let (clase, s, cada, dia) = pide;
    let suyo = guardados.join(format!("{dia}_{cada}_{clase}_{s}.zip"));
    if let Some(filas) = fs::read(&suyo).ok().and_then(|b| abre(&b).ok()) {
        return Ok(filas);
    }
    let b = baja(web, pide)?;
    let filas = abre(&b)?;
    // El que falta puede salir mañana, si es de ayer
    if !b.is_empty() || (chrono::Utc::now().date_naive() - *dia).num_days() > 3 {
        let medio = suyo.with_extension("medio");
        fs::write(&medio, &b)?;
        fs::rename(&medio, &suyo)?;
    }
    Ok(filas)
}

/// Los minutos sirven dos noches, y las horas lo que mira el programa.
fn barre(guardados: &Path, dia: NaiveDate) -> Resultado<()> {
    for e in fs::read_dir(guardados)? {
        let ruta = e?.path();
        let nombre = ruta.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let suyo = nombre.get(..10).and_then(|d| d.parse::<NaiveDate>().ok());
        let dura = if nombre.contains("_1m_") {
            7
        } else {
            ANTES as i64 + 7
        };
        if suyo.is_some_and(|d| (dia - d).num_days() > dura) {
            fs::remove_file(&ruta)?;
        }
    }
    Ok(())
}

/// Vacío si ese día no existe.
fn baja(web: &reqwest::blocking::Client, pide: &Pide) -> Resultado<Vec<u8>> {
    let (clase, s, cada, dia) = pide;
    let url = format!("{WEB}/{clase}/{s}/{cada}/{s}-{cada}-{dia}.zip");
    let mut error = String::new();
    for espera in [0, 1, 5, 20] {
        std::thread::sleep(Duration::from_secs(espera));
        let r = match web.get(&url).send() {
            Ok(r) if r.status() == reqwest::StatusCode::NOT_FOUND => return Ok(Vec::new()),
            r => r.and_then(|r| r.error_for_status()).and_then(|r| r.bytes()),
        };
        match r {
            Ok(b) => return Ok(b.to_vec()),
            Err(e) => error = e.to_string(),
        }
    }
    Err(format!("{url}: {error}").into())
}

/// Los pagos de financiación de un día: de cada contrato, en qué hora y la parte que el que compró le paga al que vendió.
type Pagos = HashMap<(String, i64), f64>;

/// Por el dividendo de una acción hay un segundo pago en el mismo instante, con otro `rateType`: cuentan los dos.
fn suma_pagos<'a>(filas: impl IntoIterator<Item = &'a Value>) -> Pagos {
    let mut vistos = BTreeSet::new();
    let mut p = Pagos::new();
    for f in filas {
        let (Some(s), Some(t)) = (f["symbol"].as_str(), f["fundingTime"].as_i64()) else {
            continue;
        };
        let tipo = f["fundingRate"]
            .as_str()
            .and_then(|x| x.parse::<f64>().ok());
        let Some(tipo) = tipo.filter(|x| x.is_finite()) else {
            continue;
        };
        if vistos.insert((s, t, f["rateType"].to_string())) {
            *p.entry((s.to_owned(), t.div_euclid(HORA))).or_default() += tipo;
        }
    }
    p
}

/// A las 0, a las 8 y a las 16 UTC pagan todos. Las horas de ésas que caen dentro de lo que se examina y no trae nadie: sin ellas la
/// cuenta saldría como si esos pagos no existieran.
fn pagos_que_faltan(p: &Periodo, pagos: &Pagos) -> Vec<i64> {
    const CADA: i64 = 8;
    let traen: BTreeSet<_> = pagos.keys().map(|(_, hora)| *hora).collect();
    let de = |ms: i64| ms.div_euclid(CADA * HORA);
    (de(p.desde) + 1..=de(p.hasta))
        .map(|k| k * CADA)
        .filter(|hora| !traen.contains(hora))
        .collect()
}

/// Los pide a Binance de mil en mil y despacio: deja cien peticiones cada cinco minutos y aquí son seis. A la primera pega, se deja.
fn pagos_de(dia: NaiveDate) -> Resultado<Pagos> {
    let web = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()?;
    let hasta = cero(dia) + 24 * HORA - 1;
    let (mut desde, mut filas) = (cero(dia), Vec::new());
    for _ in 0..30 {
        std::thread::sleep(Duration::from_millis(3_100));
        let url = format!("https://fapi.binance.com/fapi/v1/fundingRate?startTime={desde}&endTime={hasta}&limit=1000");
        let r = web.get(url).send()?.error_for_status()?.bytes()?;
        let pagina: Vec<Value> = serde_json::from_slice(&r)?;
        if pagina.iter().any(|f| {
            f["symbol"].as_str().is_none_or(str::is_empty)
                || !f["fundingTime"]
                    .as_i64()
                    .is_some_and(|v| (desde..=hasta).contains(&v))
                || !f["fundingRate"]
                    .as_str()
                    .and_then(|x| x.parse::<f64>().ok())
                    .is_some_and(f64::is_finite)
        }) {
            return Err("página de pagos inválida".into());
        }
        let ultimo = pagina.last().and_then(|f| f["fundingTime"].as_i64());
        let llena = pagina.len() == 1000;
        filas.extend(pagina);
        if !llena {
            return Ok(suma_pagos(&filas));
        }
        // El último instante puede seguir en la página que viene: se vuelve a pedir, y lo repetido no cuenta
        desde = ultimo
            .filter(|t| *t > desde)
            .ok_or("la página de pagos no avanza")?;
    }
    Err("demasiadas páginas de pagos".into())
}

type Pide = (&'static str, String, &'static str, NaiveDate);

/// Las velas de un contrato, hora a hora, y lo que valían él y su acción al acabar cada minuto.
struct Precios {
    velas: Vec<[f64; 8]>,
    minutos: Vec<[f32; 2]>,
}

fn precios_de_antes(
    nombres: &[String],
    dia: NaiveDate,
    dias: usize,
    guardados: &Path,
) -> Resultado<Vec<Precios>> {
    let hace = |n: usize| dia - Days::new(n as u64);
    let mut piden: Vec<(usize, Pide)> = Vec::new();
    for (i, s) in nombres.iter().enumerate() {
        piden.extend((1..=ANTES).map(|k| (i, ("klines", s.clone(), "1h", hace(k)))));
        for clase in ["klines", "indexPriceKlines"] {
            piden.extend((1..=2).map(|k| (i, (clase, s.clone(), "1m", hace(k)))));
        }
    }
    let vacio = || Precios {
        velas: vec![[f64::NAN; 8]; (ANTES + dias) * 24],
        minutos: vec![[f32::NAN; 2]; (2 + dias) * 1_440],
    };
    let precios = Mutex::new(nombres.iter().map(|_| vacio()).collect::<Vec<_>>());
    let web = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(40))
        .build()?;
    let cola = Mutex::new(piden.into_iter());
    let ini = cero(dia) - ANTES as i64 * 24 * HORA;
    let dos = cero(dia) - 48 * HORA;
    let trabaja = || -> Resultado<()> {
        loop {
            let Some((i, pide)) = cola.lock().map_err(|_| "cola rota")?.next() else {
                return Ok(());
            };
            let filas = trae(&web, &pide, guardados)?;
            let mut p = precios.lock().map_err(|_| "precios rotos")?;
            for f in filas {
                let x = |k: usize| f.get(k).and_then(|x| x.parse::<f64>().ok());
                let t = x(0).ok_or("vela sin hora")? as i64;
                let cierre = x(4).ok_or("vela sin cierre")?;
                if pide.2 == "1h" {
                    let v = usize::try_from((t - ini) / HORA).ok();
                    let v = v
                        .and_then(|k| p[i].velas.get_mut(k))
                        .ok_or("vela de otro día")?;
                    for (v, k) in v.iter_mut().zip([4, 2, 3, 7, 8, 10]) {
                        *v = x(k).ok_or("vela incompleta")?;
                    }
                } else {
                    let v = usize::try_from((t - dos) / MINUTO).ok();
                    let v = v
                        .and_then(|k| p[i].minutos.get_mut(k))
                        .ok_or("minuto de otro día")?;
                    // El minuto en que nadie operó no tiene precio
                    match pide.0 {
                        "klines" if x(8).is_none_or(|n| n == 0.0) => {}
                        "klines" => v[0] = cierre as f32,
                        _ => v[1] = cierre as f32,
                    }
                }
            }
        }
    };
    std::thread::scope(|s| {
        let hilos: Vec<_> = (0..12).map(|_| s.spawn(trabaja)).collect();
        for h in hilos {
            h.join().map_err(|_| "se cayó una descarga")??;
        }
        Resultado::Ok(())
    })?;
    precios.into_inner().map_err(|_| "precios rotos".into())
}

fn cero(dia: NaiveDate) -> i64 {
    dia.and_time(Default::default())
        .and_utc()
        .timestamp_millis()
}

/// Lo de hoy sale de lo grabado: cada trato, a su vela y a su minuto, y el índice, a su minuto.
fn precios_de_hoy(
    todos: &[Tramo],
    cero: i64,
    dias: usize,
    cual: &HashMap<&str, usize>,
    p: &mut [Precios],
) -> Resultado<()> {
    let largo = dias as i64 * 24 * HORA;
    let suyos = |t: &&Tramo| t.clase != "libros" && (cero - HORA..cero + largo).contains(&t.ms);
    for tramo in todos.iter().filter(suyos) {
        for linea in lineas(&tramo.ruta)? {
            let linea = linea?;
            let v: Vec<&str> = linea.trim_end().split(';').collect();
            let Some(i) = v.get(1).and_then(|s| cual.get(s)) else {
                continue;
            };
            let x = |k: usize| {
                v.get(k)
                    .and_then(|x| x.parse::<f64>().ok())
                    .ok_or("línea rota")
            };
            let t = x(0)? as i64 - cero;
            if !(0..largo).contains(&t) {
                continue;
            }
            let m = &mut p[*i].minutos[2 * 1_440 + (t / MINUTO) as usize];
            let precio = x(2)?;
            if tramo.clase == "indice" {
                m[1] = precio as f32;
                continue;
            }
            m[0] = precio as f32;
            let v = &mut p[*i].velas[ANTES * 24 + (t / HORA) as usize];
            let (q, compra) = (x(3)?, x(4)? == 0.0);
            if v[0].is_nan() {
                *v = [precio, precio, precio, 0.0, 0.0, 0.0, f64::NAN, f64::NAN];
            }
            (v[0], v[1], v[2]) = (precio, v[1].max(precio), v[2].min(precio));
            v[3] += precio * q;
            v[4] += 1.0;
            v[5] += if compra { q } else { 0.0 };
        }
    }
    Ok(())
}

/// Los contratos de bolsa que se podían operar, con sus reglas.
fn contratos(ruta: &Path) -> Resultado<Value> {
    let mut info: Value =
        serde_json::from_slice(&fs::read(ruta).map_err(|e| format!("{}: {e}", ruta.display()))?)?;
    let suyo = |v: &Value| {
        v["contractType"] == "TRADIFI_PERPETUAL"
            && v["quoteAsset"] == "USDT"
            && v["status"] == "TRADING"
    };
    let todos = info["symbols"].as_array_mut().ok_or("sin contratos")?;
    todos.retain(suyo);
    Ok(info)
}

/// Deja en `carpeta` lo que lee TG_SIMULA. Devuelve la parte de los segundos que vale.
fn prepara(
    todos: &[Tramo],
    carpeta: &Path,
    guardados: &Path,
    p: &Periodo,
    mut info: Value,
    pagos: &Pagos,
) -> Resultado<(f64, usize)> {
    let (dia, dias, horas) = (p.dia, p.dias, p.horas);
    for d in ["libro", "indice", "cola"] {
        fs::create_dir_all(carpeta.join(d))?;
    }
    let nombre = |v: &Value| v["symbol"].as_str().unwrap_or_default().to_owned();
    let mut nombres: Vec<String> = info["symbols"]
        .as_array()
        .into_iter()
        .flatten()
        .map(nombre)
        .collect();
    nombres.sort();
    let mut precios = precios_de_antes(&nombres, dia, dias, guardados)?;
    let cual: HashMap<&str, usize> = nombres
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    precios_de_hoy(todos, cero(dia), dias, &cual, &mut precios)?;
    // Sin historia o sin precio de su acción no hay nada que simular
    let vale = |p: &Precios| {
        p.velas.iter().any(|v| v[0].is_finite()) && p.minutos.iter().any(|m| m[1].is_finite())
    };
    let (nombres, mut precios): (Vec<String>, Vec<Precios>) = nombres
        .into_iter()
        .zip(precios)
        .filter(|(_, p)| vale(p))
        .unzip();
    let quedan: BTreeSet<&String> = nombres.iter().collect();
    if let Some(v) = info["symbols"].as_array_mut() {
        v.retain(|v| quedan.contains(&nombre(v)));
    }
    let cual: HashMap<&str, usize> = nombres
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    // La descarga abarca todo el mercado. Sólo cuentan las horas que llegan a las velas del examen.
    let mut aplicados = 0;
    for ((s, hora), tipo) in pagos {
        let k = ANTES as i64 * 24 + hora - cero(dia) / HORA;
        if let Some(v) = cual
            .get(s.as_str())
            .and_then(|i| precios[*i].velas.get_mut(k as usize))
        {
            v[7] = *tipo;
            aplicados += 1;
        }
    }
    if aplicados == 0 {
        return Err("sin pagos aplicables al examen".into());
    }
    let velas = precios
        .iter()
        .flat_map(|p| p.velas.iter().flat_map(|v| en_bytes(v, f64::to_le_bytes)));
    fs::write(carpeta.join("velas.bin"), velas.collect::<Vec<_>>())?;
    let minutos = precios
        .iter()
        .flat_map(|p| p.minutos.iter().flat_map(|v| en_bytes(v, f32::to_le_bytes)));
    fs::write(carpeta.join("minutos.bin"), minutos.collect::<Vec<_>>())?;
    fs::write(carpeta.join("reglas.json"), serde_json::to_vec(&info)?)?;
    fs::write(carpeta.join("monedas.txt"), nombres.join("\n") + "\n")?;
    let ini = cero(dia) / HORA - ANTES as i64 * 24;
    let eje = json!({"ini": ini, "horas": (ANTES + dias) * 24, "columnas": 5, "minutos": cero(dia) - 48 * HORA});
    fs::write(carpeta.join("eje.json"), eje.to_string())?;
    let mut abiertas = cortados(todos, cero(dia) - 2 * HORA)?;
    let mut bien = 0;
    for k in 0..horas {
        let inicio = cero(dia) + k * HORA;
        let h = convierte(todos, &cual, inicio, &mut abiertas)?;
        bien += h.bien.iter().filter(|x| **x).count();
        h.guarda(carpeta, inicio / HORA, nombres.len())?;
    }
    Ok((bien as f64 / (horas as usize * SEGUNDOS) as f64, aplicados))
}

/// Lo que dio una manera con una cuenta.
#[derive(Debug, PartialEq)]
struct Dio {
    fin: f64,
    /// Lo más que cayó desde lo más alto, en partes de la cuenta.
    cae: f64,
    /// Los contratos que más tuvo a la vez.
    juntos: u32,
    llenas: u32,
}

fn lee(salida: &str) -> Option<Dio> {
    let campo = |l: &str, k: &str| -> Option<f64> {
        let x = l.split_whitespace().find_map(|x| x.strip_prefix(k))?;
        x.trim_end_matches(',').parse().ok()
    };
    let (mut cima, mut cae, mut juntos) = (0.0f64, 0.0f64, 0u32);
    for l in salida.lines().filter(|l| l.starts_with("BOLSA CUENTA ")) {
        let x = campo(l, "patrimonio=")?;
        cima = cima.max(x);
        cae = cae.max(1.0 - x / cima);
        juntos = juntos.max(campo(l, "posiciones=")? as u32);
    }
    let l = salida.lines().find(|l| l.starts_with("FIN "))?;
    let v: Vec<&str> = l.split_whitespace().collect();
    let tras = |k: &str| v.get(v.iter().position(|x| *x == k)? + 1);
    let fin: f64 = tras("->")?.parse().ok()?;
    let llenas = tras("llenas:")?.trim_end_matches(',').parse().ok()?;
    Some(Dio {
        fin,
        cae: cae.max(1.0 - fin / cima.max(fin)),
        juntos,
        llenas,
    })
}

fn sha(ruta: &Path) -> Resultado<String> {
    let datos = fs::read(ruta).map_err(|e| format!("{}: {e}", ruta.display()))?;
    Ok(hex::encode(Sha256::digest(datos)))
}

/// El entorno de una manera, con las rutas enteras y la huella de cada archivo.
fn entorno(m: &Manera, base: &Path) -> Resultado<BTreeMap<String, String>> {
    let mut e = m.entorno.clone();
    for (k, v) in &m.entorno {
        let ruta = base.join(v);
        if ruta.is_file() {
            e.insert(format!("{k}_SHA256"), sha(&ruta)?);
            e.insert(k.clone(), ruta.display().to_string());
        }
    }
    Ok(e)
}

/// Un examen: un día de lunes a viernes, o un cierre entero de la bolsa. `desde` y `hasta` son lo que opera; `dia` y `dias`, los de
/// datos en UTC que hacen falta.
#[derive(Debug, PartialEq)]
struct Periodo {
    nombre: String,
    cierre: bool,
    dia: NaiveDate,
    dias: usize,
    /// Las horas grabadas que se convierten, desde las 00:00 UTC de `dia`.
    horas: i64,
    desde: i64,
    hasta: i64,
}

fn cerrada(ms: i64) -> bool {
    u64::try_from(ms).is_ok_and(strategy_core::bolsa_cerrada::cerrada)
}

/// Un festivo es un cierre, no un día de lunes a viernes.
fn habil(d: NaiveDate) -> bool {
    !cerrada(cero(d) + 15 * HORA)
}

/// Desde que arranca hasta que se cierra todo. Mientras sigue cerrada la bolsa al empezar el día, y el viernes desde las nueve de la
/// noche en UTC, manda la regla de la bolsa cerrada, que se examina aparte.
fn de_semana(dia: NaiveDate) -> Periodo {
    let desde = if cerrada(cero(dia)) { 90 } else { 10 };
    let hasta = match dia.weekday() {
        Weekday::Fri => 20 * 60,
        _ => 24 * 60 - 10,
    };
    Periodo {
        nombre: dia.to_string(),
        cierre: false,
        dia,
        dias: 1,
        horas: 24,
        desde: cero(dia) + desde * MINUTO,
        hasta: cero(dia) + hasta * MINUTO,
    }
}

/// El cierre que empieza a la hora `a` y acaba a la hora `z`, la primera con la bolsa abierta.
fn de_cierre(a: i64, z: i64) -> Option<Periodo> {
    let dia = DateTime::from_timestamp_millis(a)?.date_naive();
    Some(Periodo {
        nombre: format!("cierre {dia}"),
        cierre: true,
        dia,
        dias: usize::try_from((z - cero(dia) + 24 * HORA - 1) / (24 * HORA)).ok()?,
        horas: (z - cero(dia)) / HORA,
        desde: a + 5 * MINUTO,
        // La grabadora se para un cuarto de hora antes de que abra la bolsa
        hasta: z - 30 * MINUTO,
    })
}

fn libre_mb(carpeta: &Path) -> Option<u64> {
    let discos = sysinfo::Disks::new_with_refreshed_list();
    let suyo = discos
        .iter()
        .filter(|d| carpeta.starts_with(d.mount_point()));
    let suyo = suyo.max_by_key(|d| d.mount_point().as_os_str().len())?;
    Some(suyo.available_space() / 1_000_000)
}

fn corre(
    programa: &Path,
    carpeta: &Path,
    p: &Periodo,
    cuenta: f64,
    e: &BTreeMap<String, String>,
) -> Resultado<Dio> {
    let mut c = Command::new(programa);
    c.args([
        "cartera_viva::simula::la_cartera_entera",
        "--ignored",
        "--nocapture",
    ]);
    // Sin lo que traiga la sesión: una opción suelta cambiaría el examen sin decirlo
    for (k, _) in std::env::vars_os().filter(|(k, _)| k.to_string_lossy().starts_with("TG_")) {
        c.env_remove(k);
    }
    c.env("TG_SIMULA", carpeta)
        .env("TG_SIMULA_BOLSA", "1")
        .env("TG_SIMULA_DESDE", p.desde.to_string())
        .env("TG_SIMULA_HASTA", p.hasta.to_string())
        .env("TG_SIMULA_DINERO", cuenta.to_string())
        .envs(e);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // Sin ventana y con la prioridad más baja: lo que opera y lo que graba van antes
        c.creation_flags(0x0800_0000 | 0x0000_0040);
    }
    let r = c
        .output()
        .map_err(|e| format!("{}: {e}", programa.display()))?;
    if !r.status.success() {
        return Err(format!("simulador terminó con {}", r.status).into());
    }
    let salida = String::from_utf8_lossy(&r.stdout);
    lee(&salida).ok_or_else(|| {
        let cola: Vec<_> = salida.lines().rev().take(5).collect();
        format!("no acabó ({}): {}", r.status, cola.join(" / ")).into()
    })
}

const CABECERA: &str =
    "dia,manera,cuenta,fin,gana,cae,juntos,llenas,segundos_buenos,pagos,aplicados";

// Conservar los datos antiguos aunque no acrediten los pagos de esta versión.
fn leidos(ruta: &Path) -> Resultado<Vec<Vec<String>>> {
    let texto = match fs::read_to_string(ruta) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    let mut lineas = texto.lines();
    let titulo = lineas.next().ok_or("CSV de examen vacío")?;
    let numero = titulo.split(',').count();
    if !(9..=11).contains(&numero)
        || titulo
            != CABECERA
                .split(',')
                .take(numero)
                .collect::<Vec<_>>()
                .join(",")
    {
        return Err("cabecera de examen desconocida".into());
    }
    let mut filas = Vec::new();
    for linea in lineas {
        let mut fila: Vec<_> = linea.split(',').map(str::to_owned).collect();
        if fila.len() != numero {
            return Err("fila de examen incompleta".into());
        }
        fila.resize(11, String::new());
        filas.push(fila);
    }
    Ok(filas)
}

fn con_pagos(fila: &[String]) -> bool {
    fila.len() == 11
        && matches!((fila[9].parse::<usize>(),fila[10].parse::<usize>()), (Ok(total), Ok(n)) if n > 0 && n <= total)
}

// Sólo se llega aquí tras terminar todas las combinaciones en la misma descarga.
fn sustituir(filas: &mut Vec<Vec<String>>, nuevas: Vec<Vec<String>>) {
    filas.retain(|f| !nuevas.iter().any(|n| n[..3] == f[..3]));
    filas.extend(nuevas);
}

/// Las dos tablas que se leen: la de lunes a viernes y la de los cierres.
fn informe(filas: &[Vec<String>], repeticiones: &[Vec<String>]) -> String {
    let mut s = String::from("# El examen de papel\n\nLo que habría ganado cada manera con el mercado que grabó el portátil, el libro de verdad, un segundo de tardanza y los pagos de financiación y de dividendos. En porcentaje. Cada número es la media de varias pasadas con la cuenta un poco distinta; lo que va detrás de ± es lo que baila esa media por puro azar de qué órdenes se llenan.\n");
    let (cierres, semana): (Vec<_>, Vec<_>) =
        (filas.iter().cloned()).partition(|f| f[0].starts_with("cierre"));
    for (titulo, crece, suyas) in [
        ("De lunes a viernes", "Crece al día", semana),
        ("Con la bolsa cerrada", "Crece por cierre", cierres),
    ] {
        if !suyas.is_empty() {
            s += &format!("\n## {titulo}\n\n{}", tabla(&suyas, repeticiones, crece));
        }
    }
    s + &seguido(filas)
}

/// Lo mismo con la ganancia dentro, de un examen al siguiente y por orden de fecha, con los días y los cierres juntos.
fn seguido(filas: &[Vec<String>]) -> String {
    let fecha = |f: &[String]| f[0].trim_start_matches("cierre ").to_owned();
    let mut cuentas: BTreeMap<u64, BTreeMap<String, f64>> = BTreeMap::new();
    for f in filas {
        let (Ok(c), Ok(g)) = (f[2].parse::<f64>(), f[4].parse::<f64>()) else {
            continue;
        };
        // De cada fecha, la primera manera que se puso
        let suya = cuentas.entry((c * 100.0).round() as u64).or_default();
        suya.entry(fecha(f)).or_insert(g.max(-0.999).ln_1p());
    }
    let mut s = String::from("\n## Todo seguido, con la ganancia dentro\n\n| Empieza con | Exámenes | Acaba con | A ese ritmo dobla en |\n|---|---|---|---|\n");
    for (c, v) in cuentas {
        let (n, suma) = (v.len() as f64, v.values().sum::<f64>());
        let dobla = match std::f64::consts::LN_2 * n / suma {
            x if x > 0.0 && x < 1e4 => format!("{x:.1} exámenes"),
            _ => "nunca".into(),
        };
        let c = c as f64 / 100.0;
        s += &format!("| {c} USD | {n} | {:.2} USD | {dobla} |\n", c * suma.exp());
    }
    s
}

/// Lo que bailan las pasadas de una fila, en el error de su media.
fn baile(fila: &[String], repeticiones: &[Vec<String>]) -> Option<f64> {
    let v: Vec<f64> = (repeticiones.iter().filter(|r| r[..3] == fila[..3]))
        .filter_map(|r| r[4].parse().ok())
        .collect();
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let s2 = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    (v.len() > 1).then(|| (s2 / n).sqrt())
}

/// Por día, lo que ganó cada manera con cada cuenta, y lo que llevan entre todos.
fn tabla(filas: &[Vec<String>], repeticiones: &[Vec<String>], crece: &str) -> String {
    let mut columnas: Vec<(String, String)> = Vec::new();
    for f in filas {
        let c = (f[1].clone(), f[2].clone());
        if !columnas.contains(&c) {
            columnas.push(c);
        }
    }
    let dias: BTreeSet<&String> = filas.iter().map(|f| &f[0]).collect();
    let mut s = String::from("| |");
    for (m, c) in &columnas {
        s += &format!(" {m}, {c} USD |");
    }
    s += &format!("\n|---|{}\n", "---|".repeat(columnas.len()));
    let gana = |d: &str, (m, c): &(String, String)| -> Option<f64> {
        let f = filas
            .iter()
            .find(|f| f[0] == d && f[1] == *m && f[2] == *c)?;
        f[4].parse().ok()
    };
    for d in &dias {
        s += &format!("| {d} |");
        for c in &columnas {
            let suya = (filas.iter()).find(|f| f[0] == **d && f[1] == c.0 && f[2] == c.1);
            let azar = suya.and_then(|f| baile(f, repeticiones));
            let azar = azar.map_or(String::new(), |x| format!(" ± {:.1}", 100.0 * x));
            s += &gana(d, c).map_or(" |".into(), |x| format!(" {:+.1}{azar} |", 100.0 * x));
        }
        s += "\n";
    }
    s += &format!("| **{crece}** |");
    for c in &columnas {
        let v: Vec<f64> = dias
            .iter()
            .filter_map(|d| gana(d, c))
            .map(|x| x.max(-0.999).ln_1p())
            .collect();
        let media = v.iter().sum::<f64>() / v.len().max(1) as f64;
        s += &format!(" **{:+.1}** |", 100.0 * media.exp_m1());
    }
    s + "\n"
}

/// Lo que se puede examinar: los días de lunes a viernes y los cierres que tienen grabadas casi todas sus medias horas.
fn periodos(todos: &[Tramo]) -> Vec<Periodo> {
    let de = |clase: &str| -> BTreeSet<i64> {
        (todos.iter().filter(|t| t.clase == clase))
            .map(|t| t.ms)
            .collect()
    };
    let hay: BTreeSet<i64> = de("libros").intersection(&de("tratos")).copied().collect();
    let (Some(primera), Some(ultima)) = (hay.first(), hay.last()) else {
        return Vec::new();
    };
    let media = HORA / 2;
    // Al arrancar la grabadora se puede perder la primera media hora
    let entero = |a: i64, z: i64| {
        let tiene = hay.range(a..z).count() as i64;
        tiene * 48 >= (z - a) / media * 47 && hay.contains(&(z - media))
    };
    let dias: BTreeSet<NaiveDate> = hay
        .iter()
        .filter_map(|ms| Some(DateTime::from_timestamp_millis(*ms)?.date_naive()))
        .collect();
    let mut v: Vec<Periodo> = dias
        .into_iter()
        .filter(|d| habil(*d) && entero(cero(*d), cero(*d) + 24 * HORA))
        .map(de_semana)
        .collect();
    let mut empieza = None;
    for h in primera.div_euclid(HORA)..=ultima.div_euclid(HORA) + 1 {
        let h = h * HORA;
        match (cerrada(h), empieza) {
            (true, None) if !cerrada(h - HORA) => empieza = Some(h),
            (false, Some(a)) => {
                empieza = None;
                if entero(a, h) {
                    v.extend(de_cierre(a, h));
                }
            }
            _ => {}
        }
    }
    v
}

/// Lo que cambia la cuenta en cada pasada: nada, y luego uno o dos por ciento.
fn casi(k: usize) -> f64 {
    let lado = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
    1.0 + lado * 0.01 * k.div_ceil(2) as f64
}

/// Varias pasadas a la vez, una por cada cuatro hilos del procesador y cuatro como mucho: piden unos 200 MB cada una.
fn a_la_vez<T: Send, D: Send>(
    trabajos: Vec<T>,
    hace: impl Fn(T) -> Resultado<D> + Sync,
) -> Resultado<Vec<D>> {
    let hilos = std::thread::available_parallelism().map_or(1, |n| (n.get() / 4).clamp(1, 4));
    let cola = Mutex::new(trabajos.into_iter());
    let dieron = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        let trabaja = || -> Resultado<()> {
            loop {
                let Some(t) = cola.lock().map_err(|_| "cola rota")?.next() else {
                    return Ok(());
                };
                let d = hace(t)?;
                dieron.lock().map_err(|_| "resultados rotos")?.push(d);
            }
        };
        let v: Vec<_> = (0..hilos).map(|_| s.spawn(trabaja)).collect();
        for h in v {
            h.join().map_err(|_| "se cayó una pasada")??;
        }
        Resultado::Ok(())
    })?;
    dieron.into_inner().map_err(|_| "resultados rotos".into())
}

const CABECERA2: &str = "dia,manera,cuenta,pasada,gana";

/// Las pasadas sueltas ya hechas.
fn leidas(ruta: &Path) -> Resultado<Vec<Vec<String>>> {
    let texto = match fs::read_to_string(ruta) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    let filas = (texto.lines().skip(1)).map(|l| l.split(',').map(str::to_owned).collect());
    Ok(filas.filter(|v: &Vec<String>| v.len() == 5).collect())
}

fn guarda(ruta: &Path, cabecera: &str, filas: &[Vec<String>]) -> Resultado<()> {
    let cuerpo: String = filas.iter().map(|f| f.join(",") + "\n").collect();
    let nuevo = ruta.with_extension("nuevo");
    fs::write(&nuevo, format!("{cabecera}\n{cuerpo}"))?;
    fs::rename(&nuevo, ruta)?;
    Ok(())
}

/// Una ruta, o todas las que empiezan como una que acaba en *, por orden.
fn las_que(ruta: &Path) -> Resultado<Vec<PathBuf>> {
    let nombre = ruta.file_name().and_then(|n| n.to_str());
    let Some(empieza) = nombre.and_then(|n| n.strip_suffix('*')) else {
        return Ok(vec![ruta.into()]);
    };
    let carpeta = ruta.parent().ok_or("ruta sin carpeta")?;
    let mut v = Vec::new();
    for e in fs::read_dir(carpeta).map_err(|e| format!("{}: {e}", carpeta.display()))? {
        let e = e?;
        if e.file_name()
            .to_str()
            .is_some_and(|n| n.starts_with(empieza))
        {
            v.push(e.path());
        }
    }
    v.sort();
    Ok(v)
}

fn haz(receta: &Path, pide: Option<NaiveDate>) -> Resultado<()> {
    // Sin canonicalize: en Windows cambia la forma de la ruta y ya no se sabe de qué disco es
    let base = std::path::absolute(receta)?
        .parent()
        .ok_or("receta sin carpeta")?
        .to_path_buf();
    let r: Receta = serde_json::from_slice(&fs::read(receta)?)?;
    let salida = base.join(&r.salida);
    let guardados = salida.join("precios");
    fs::create_dir_all(&guardados)?;
    let mut grabaciones = Vec::new();
    for g in &r.grabaciones {
        grabaciones.extend(las_que(&base.join(g))?.into_iter().filter(|c| c.is_dir()));
    }
    let todos = tramos(&grabaciones, chrono::Utc::now().timestamp_millis())?;
    let csv = salida.join("examenes.csv");
    let mut filas = leidos(&csv)?;
    let suyos = las_que(&base.join(&r.contratos))?;
    let info = contratos(suyos.last().ok_or("no está la lista de contratos")?)?;
    let programa = base.join(&r.programa);
    let clave =
        |p: &Periodo, m: &Manera, c: f64| [p.nombre.clone(), m.nombre.clone(), c.to_string()];
    let csv2 = salida.join("repeticiones.csv");
    let mut repeticiones = leidas(&csv2)?;
    // Los festivos que se apuntaron como un día cualquiera
    filas.retain(|f| f[0].parse::<NaiveDate>().map_or(true, habil));
    let listos = periodos(&todos);
    let mut fallos = Vec::new();
    let hechos: Vec<Periodo> = match pide {
        None => listos,
        Some(d) => listos.into_iter().filter(|p| p.dia == d).collect(),
    };
    if let (Some(d), true) = (pide, hechos.is_empty()) {
        return Err(format!("al {d} le faltan horas grabadas, o no empieza ahí un cierre").into());
    }
    let repite = r.repite.max(1);
    for p in &hechos {
        let maneras = if p.cierre { &r.cierres } else { &r.maneras };
        let serie: Vec<(&Manera, f64)> = maneras
            .iter()
            .flat_map(|m| r.cuentas.iter().map(move |c| (m, *c)))
            .collect();
        let hecha = |m: &Manera, c: f64| {
            let k = clave(p, m, c);
            let veces = repeticiones.iter().filter(|f| f[..3] == k).count();
            veces == repite && filas.iter().any(|f| f[..3] == k && con_pagos(f))
        };
        if serie.iter().all(|&(m, c)| hecha(m, c)) {
            continue;
        }
        let hacen_falta = LIBRE_MB + 1_300 * p.dias as u64;
        if let Some(mb) = libre_mb(&salida).filter(|mb| *mb < hacen_falta) {
            return Err(
                format!("quedan {mb} MB libres y hacen falta {hacen_falta}: hoy no").into(),
            );
        }
        let nombre = &p.nombre;
        let carpeta = salida.join(format!("trabajo_{}", nombre.replace(' ', "_")));
        let hecho = (|| {
            let mut pagos = Pagos::new();
            for k in 0..p.dias {
                pagos.extend(pagos_de(p.dia + Days::new(k as u64))?);
            }
            if let Some(hora) = pagos_que_faltan(p, &pagos).first() {
                let cuando =
                    DateTime::from_timestamp_millis(hora * HORA).ok_or("hora imposible")?;
                let cuando = cuando.format("%Y-%m-%d a las %H:%M");
                return Err(format!("faltan los pagos del {cuando} UTC").into());
            }
            let (bien, aplicados) = prepara(&todos, &carpeta, &guardados, p, info.clone(), &pagos)?;
            di(&format!(
                "{nombre}: vale el {:.1} % de los segundos",
                100.0 * bien
            ));
            let mut trabajos = Vec::new();
            for &(m, c) in &serie {
                let e = entorno(m, &base)?;
                trabajos.extend((0..repite).map(|k| (m, c, k, e.clone())));
            }
            let dieron = a_la_vez(trabajos, |(m, c, k, e)| {
                let cuenta = c * casi(k);
                let d = corre(&programa, &carpeta, p, cuenta, &e)?;
                Ok((clave(p, m, c), k, (d.fin / cuenta).max(1e-3).ln(), d))
            })?;
            let (mut nuevas, mut sueltas) = (Vec::new(), Vec::new());
            for &(m, c) in &serie {
                let k = clave(p, m, c);
                let v: Vec<_> = dieron.iter().filter(|d| d.0 == k).collect();
                let media = |f: &dyn Fn(&Dio, f64) -> f64| {
                    v.iter().map(|d| f(&d.3, d.2)).sum::<f64>() / v.len().max(1) as f64
                };
                let gana = media(&|_, x| x).exp_m1();
                let [a, b, x] = k;
                for d in &v {
                    sueltas.push(vec![
                        a.clone(),
                        b.clone(),
                        x.clone(),
                        d.1.to_string(),
                        format!("{:.6}", d.2.exp_m1()),
                    ]);
                }
                di(&format!(
                    "{nombre} {} {c}: {:+.2} %",
                    m.nombre,
                    100.0 * gana
                ));
                nuevas.push(vec![
                    a,
                    b,
                    x,
                    format!("{:.4}", c * (1.0 + gana)),
                    format!("{gana:.6}"),
                    format!("{:.6}", media(&|d, _| d.cae)),
                    v.iter().map(|d| d.3.juntos).max().unwrap_or(0).to_string(),
                    format!("{:.0}", media(&|d, _| f64::from(d.llenas))),
                    format!("{bien:.4}"),
                    pagos.len().to_string(),
                    aplicados.to_string(),
                ]);
            }
            Resultado::Ok((nuevas, sueltas))
        })();
        // Un giga por día: no se queda ni aunque falle
        let _ = fs::remove_dir_all(&carpeta);
        // Uno que falla no deja sin examen a los demás
        match hecho {
            Ok((nuevas, sueltas)) => {
                sustituir(&mut filas, nuevas);
                sustituir(&mut repeticiones, sueltas);
            }
            Err(e) => {
                fallos.push(format!("{nombre}: {e}"));
                continue;
            }
        }
        filas.sort_by(|a, b| a[0].cmp(&b[0]));
        guarda(&csv2, CABECERA2, &repeticiones)?;
        guarda(&csv, CABECERA, &filas)?;
        let validas: Vec<_> = filas.iter().filter(|f| con_pagos(f)).cloned().collect();
        fs::write(salida.join("EXAMENES.md"), informe(&validas, &repeticiones))?;
        barre(&guardados, p.dia)?;
    }
    if fallos.is_empty() {
        Ok(())
    } else {
        Err(fallos.join("\n").into())
    }
}

/// Lo que dice, en pantalla y en ultimo.txt: en Windows corre sin ventana.
fn di(que: &str) {
    println!("{que}");
    let suyo = std::env::current_exe().map(|e| e.with_file_name("ultimo.txt"));
    let hora = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
    let abierto = suyo.and_then(|r| fs::OpenOptions::new().append(true).create(true).open(r));
    if let Ok(mut f) = abierto {
        let _ = writeln!(f, "{hora} {que}");
    }
}

const TAREA: &str = "Trader Gemini examen de papel";

/// La tarea de Windows. No arranca con la batería, no despierta el portátil y, si a esa hora estaba apagado, corre al encenderlo.
fn tarea(exe: &Path, usuario: &str) -> String {
    let limpio = |x: &str| {
        x.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    let carpeta = exe.parent().unwrap_or(Path::new("."));
    let (exe, carpeta) = (
        limpio(&exe.display().to_string()),
        limpio(&carpeta.display().to_string()),
    );
    let usuario = limpio(usuario);
    format!(
        r#"<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
<RegistrationInfo><Description>Pasa el día grabado por el programa de la cartera y apunta lo que habría ganado. No opera ni usa claves. Se quita con: examen_semana.exe --quita</Description></RegistrationInfo>
<Triggers><CalendarTrigger><StartBoundary>2026-12-29T19:20:00</StartBoundary><Enabled>true</Enabled><ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay></CalendarTrigger></Triggers>
<Principals><Principal id="Author"><UserId>{usuario}</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
<Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy><DisallowStartIfOnBatteries>true</DisallowStartIfOnBatteries><StopIfGoingOnBatteries>false</StopIfGoingOnBatteries><StartWhenAvailable>true</StartWhenAvailable><WakeToRun>false</WakeToRun><ExecutionTimeLimit>PT4H</ExecutionTimeLimit><Priority>10</Priority></Settings>
<Actions Context="Author"><Exec><Command>{exe}</Command><Arguments>receta.json</Arguments><WorkingDirectory>{carpeta}</WorkingDirectory></Exec></Actions>
</Task>"#
    )
}

fn schtasks(a: &[&str]) -> Resultado<()> {
    let windows = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
    let mut c = Command::new(Path::new(&windows).join("System32").join("schtasks.exe"));
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000);
    let r = c.args(a).output()?;
    if r.status.success() {
        Ok(())
    } else {
        Err(format!(
            "schtasks {}: {}",
            a[0],
            String::from_utf8_lossy(&r.stderr).trim()
        )
        .into())
    }
}

fn pon() -> Resultado<()> {
    let exe = std::env::current_exe()?;
    if !exe.with_file_name("receta.json").is_file() {
        return Err("falta receta.json al lado".into());
    }
    let de = |k: &str| std::env::var(k).unwrap_or_default();
    let usuario = format!("{}\\{}", de("USERDOMAIN"), de("USERNAME"));
    let xml = exe.with_file_name("tarea.xml");
    let texto: Vec<u8> = [0xfeff]
        .into_iter()
        .chain(tarea(&exe, &usuario).encode_utf16())
        .flat_map(u16::to_le_bytes)
        .collect();
    fs::write(&xml, texto)?;
    let puesta = schtasks(&[
        "/Create",
        "/TN",
        TAREA,
        "/XML",
        &xml.display().to_string(),
        "/F",
    ]);
    let _ = fs::remove_file(&xml);
    puesta?;
    di("puesta: corre cada noche a las 19:20, y ahora");
    schtasks(&["/Run", "/TN", TAREA])
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dia = a.get(1).map(|d| d.parse::<NaiveDate>());
    let hecho = match (a.first().map(String::as_str), dia) {
        (Some("--quita"), None) => {
            schtasks(&["/Delete", "/TN", TAREA, "/F"]).map(|()| di("quitada"))
        }
        (None, _) if cfg!(windows) => pon(),
        (Some(_), Some(Err(e))) => Err(format!("el día va así, 2026-12-28: {e}").into()),
        (Some(receta), d) if a.len() <= 2 => {
            di("empieza");
            haz(Path::new(receta), d.and_then(Result::ok)).map(|()| di("acaba"))
        }
        _ => Err("examen_semana RECETA.json [AAAA-MM-DD]".into()),
    };
    if let Err(e) = hecho {
        di(&format!("no pudo: {e}"));
        std::process::exit(1);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use flate2::{write::GzEncoder, Compression};

    const INICIO: i64 = 1_798_416_000_000;

    fn carpeta(cual: &str) -> PathBuf {
        let c = std::env::temp_dir().join(format!("examen_{cual}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&c);
        fs::create_dir_all(&c).unwrap();
        c
    }

    fn escribe(c: &Path, nombre: &str, lineas: &[String]) {
        let mut g = GzEncoder::new(File::create(c.join(nombre)).unwrap(), Compression::fast());
        g.write_all((lineas.join("\n") + "\n").as_bytes()).unwrap();
        g.finish().unwrap();
    }

    fn pulso(s: i64, retraso: i64) -> String {
        format!("{};*;0;{retraso}", INICIO + s * 1_000)
    }

    #[test]
    fn el_nombre_dice_cuando_empieza() {
        let t = tramo(Path::new("x/libros_20261228_0030.csv.gz")).unwrap();
        assert_eq!((t.ms, t.reinicio), (INICIO + 1_800_000, 0));
        assert_eq!(
            tramo(Path::new("tratos_20261228_0030_2.csv.gz"))
                .unwrap()
                .reinicio,
            2
        );
        for malo in [
            "libros_20261228.csv.gz",
            "otros_20261228_0030.csv.gz",
            "libros_20261228_0030.csv",
            "libros_20261228_0030_1_2.csv.gz",
        ] {
            assert_eq!(tramo(Path::new(malo)), None, "{malo}");
        }
    }

    #[test]
    fn una_hora_se_convierte_sin_mirar_adelante_y_apunta_lo_que_no_vale() {
        let c = carpeta("hora");
        let en = |ms: i64, resto: &str| format!("{};{resto}", INICIO + ms);
        // La foto del principio trae el libro de A de antes de la hora. En el segundo 3 llega tarde, y del 5 al 6 se corta
        let mut l = vec![
            en(-5_000, "A;9;1;11;1"),
            pulso(0, 0),
            en(400, "A;10;1;11;2"),
            pulso(1, 0),
            pulso(2, 0),
            pulso(3, 0),
            en(3_500, "A;20;1;21;1"),
            pulso(4, 5_000),
            en(5_100, "!;uno-;x"),
            pulso(5, 0),
            pulso(6, 0),
            en(6_200, "!;uno+;x"),
            pulso(7, 0),
        ];
        l.extend((8..1_800).map(|s| pulso(s, 0)));
        escribe(&c, "libros_20261228_0000.csv.gz", &l);
        escribe(
            &c,
            "libros_20261228_0030.csv.gz",
            &(1_800..3_600).map(|s| pulso(s, 0)).collect::<Vec<_>>(),
        );
        let mut t = vec![
            pulso(0, 0),
            pulso(1, 0),
            en(1_250, "A;10.5;3;1"),
            en(1_300, "A;10.4;1;0"),
            en(1_350, "B;7;1;0"),
        ];
        t.extend((2..1_800).map(|s| pulso(s, 0)));
        escribe(&c, "tratos_20261228_0000.csv.gz", &t);
        escribe(
            &c,
            "tratos_20261228_0030.csv.gz",
            &(1_800..3_600).map(|s| pulso(s, 0)).collect::<Vec<_>>(),
        );
        let todos = tramos(std::slice::from_ref(&c), INICIO + 24 * HORA).unwrap();
        assert_eq!(todos.len(), 4);
        assert_eq!(
            tramos(std::slice::from_ref(&c), INICIO + HORA - 1)
                .unwrap()
                .len(),
            2
        );
        let cual = HashMap::from([("A", 0)]);
        let h = convierte(&todos, &cual, INICIO, &mut BTreeSet::new()).unwrap();
        // En el segundo 0 se sabe lo de antes; lo que llega a los 400 ms, en el 1
        let libro = |s: usize| &h.libro[5 * s..5 * s + 5];
        assert_eq!(libro(0)[..3], [9.0, 11.0, 10.0]);
        assert_eq!(libro(1)[..2], [10.0, 11.0]);
        // Los dos tratos del segundo 1 se ven en el 2: el último, el más bajo y el más alto. Los extremos no siguen
        assert_eq!(libro(2)[2..], [10.4, 10.4, 10.5]);
        assert!(libro(3)[2] == 10.4 && libro(3)[3].is_nan());
        let malos: Vec<_> = (0..SEGUNDOS).filter(|s| !h.bien[*s]).collect();
        assert_eq!(malos, [3, 5, 6]);
        // El libro de antes abre la hora, y lo que llegó tarde va marcado para que no llene a nadie
        assert_eq!(
            h.sucesos[0],
            [
                (0, 0, 2, [9.0, 1.0, 11.0, 1.0]),
                (400, 0, 2, [10.0, 1.0, 11.0, 2.0])
            ]
        );
        assert_eq!(
            h.sucesos[1],
            [
                (1_250, 0, 1, [10.5, 3.0, 0.0, 0.0]),
                (1_300, 0, 0, [10.4, 1.0, 0.0, 0.0])
            ]
        );
        assert_eq!(h.sucesos[3], [(3_500, 0, 6, [20.0, 1.0, 21.0, 1.0])]);
        fs::remove_dir_all(&c).unwrap();
    }

    #[test]
    fn se_lee_lo_que_dijo_el_programa() {
        let s = "BOLSA CUENTA 1 patrimonio=50.0 posiciones=0\nBOLSA CUENTA 2 patrimonio=60.0 posiciones=48\nBOLSA CUENTA 3 patrimonio=54.0 posiciones=40\nFIN Ok(None) dinero 50 -> 57.4833 Suma { esperando: 1.0, llenas: 988, de_paso: 147 }\n";
        let d = lee(s).unwrap();
        assert_eq!((d.fin, d.juntos, d.llenas), (57.4833, 48, 988));
        assert!((d.cae - 0.1).abs() < 1e-12);
        // Sin la línea del final no hay resultado, aunque ganara
        assert_eq!(lee(&s[..100]), None);
    }

    #[test]
    fn el_informe_junta_los_dias_y_aparta_los_cierres() {
        let f = |d: &str, g: &str| -> Vec<String> {
            [d, "nueva", "50", "0", g, "0", "1", "1", "1"]
                .map(str::to_owned)
                .into()
        };
        let filas = [
            f("2026-12-28", "0.21"),
            f("2026-12-29", "0"),
            f("cierre 2026-12-25", "0.5"),
        ];
        let pasada = |k: &str, g: &str| -> Vec<String> {
            ["2026-12-28", "nueva", "50", k, g]
                .map(str::to_owned)
                .into()
        };
        let pasadas = [pasada("0", "0.20"), pasada("1", "0.22")];
        let s = informe(&filas, &pasadas);
        for x in [
            "| 2026-12-28 | +21.0 ± 1.0 |",
            "| 2026-12-29 | +0.0 |",
            "| **Crece al día** | **+10.0** |",
            "| cierre 2026-12-25 | +50.0 |",
            "| **Crece por cierre** | **+50.0** |",
            "| 50 USD | 3 | 90.75 USD | 3.5 exámenes |",
        ] {
            assert!(s.contains(x), "{x}\n{s}");
        }
        assert!(baile(&filas[1], &pasadas).is_none());
    }

    /// Las medias horas que grabaría el portátil de `a` a `z`, sin las que se dicen.
    fn grabado(a: i64, z: i64, sin: &[i64]) -> Vec<Tramo> {
        (a..z)
            .step_by(HORA as usize / 2)
            .filter(|ms| !sin.contains(ms))
            .flat_map(|ms| {
                ["libros", "tratos"].map(|clase| Tramo {
                    ms,
                    reinicio: 0,
                    clase: clase.into(),
                    ruta: PathBuf::new(),
                })
            })
            .collect()
    }

    #[test]
    fn se_examina_cada_dia_entero_y_cada_cierre_entero_y_un_festivo_es_cierre() {
        let dia = |d: &str| d.parse::<NaiveDate>().unwrap();
        // Del domingo 27 a mediodía al lunes 4 de enero, a las 00:45 UTC, con Año Nuevo en medio
        let (a, z) = (
            cero(dia("2026-12-27")) + 12 * HORA,
            cero(dia("2027-01-04")) + HORA,
        );
        let v = periodos(&grabado(a, z, &[]));
        let nombres: Vec<_> = v.iter().map(|p| p.nombre.as_str()).collect();
        // El cierre de Navidad ya había empezado, y el 1 de enero no es un día de bolsa
        assert_eq!(
            nombres,
            [
                "2026-12-28",
                "2026-12-29",
                "2026-12-30",
                "2026-12-31",
                "cierre 2027-01-01"
            ]
        );
        let p = &v[4];
        assert!(p.cierre && p.dias == 4 && p.horas == 73);
        assert_eq!(p.desde, cero(dia("2027-01-01")) + HORA + 5 * MINUTO);
        assert_eq!(p.hasta, cero(dia("2027-01-04")) + 30 * MINUTO);
        // El lunes a la una y media, y los demás a las 00:10
        assert_eq!(v[0].desde - cero(v[0].dia), 90 * MINUTO);
        assert_eq!(v[1].desde - cero(v[1].dia), 10 * MINUTO);
        // Sin la última media hora no hay cierre, y a un día le puede faltar una
        let falta = [cero(dia("2027-01-04")) + HORA / 2, cero(dia("2026-12-29"))];
        let v = periodos(&grabado(a, z, &falta));
        assert!(v.len() == 4 && v.iter().all(|p| !p.cierre));
        let falta = [0, 1].map(|k| cero(dia("2026-12-29")) + k * HORA);
        assert!(periodos(&grabado(a, z, &falta))
            .iter()
            .all(|p| p.nombre != "2026-12-29"));
        assert!(periodos(&[]).is_empty() && !habil(dia("2027-01-01")) && habil(dia("2026-12-31")));
    }

    #[test]
    fn las_pasadas_cambian_poco_la_cuenta_y_salen_todas() {
        let v: Vec<_> = (0..5).map(casi).collect();
        assert!(v[0] == 1.0 && v.iter().all(|x| (x - 1.0).abs() < 0.021));
        assert!((v.iter().sum::<f64>() - 5.0).abs() < 1e-9);
        let mut o = a_la_vez((0..40).collect(), |x: i32| Ok(x * 2)).unwrap();
        o.sort_unstable();
        assert_eq!(o, (0..40).map(|x| x * 2).collect::<Vec<_>>());
        let falla = a_la_vez(
            vec![1, 2, 3],
            |x| if x == 2 { Err("no".into()) } else { Ok(x) },
        );
        assert!(falla.is_err());
    }

    #[test]
    fn las_carpetas_nuevas_entran_solas_y_de_los_contratos_vale_el_ultimo() {
        let c = carpeta("las_que");
        for n in ["semana_20270104", "semana_20261228", "cierre_20261227"] {
            fs::create_dir(c.join(n)).unwrap();
        }
        let nombres = |v: Vec<PathBuf>| -> Vec<String> {
            v.iter()
                .map(|r| r.file_name().unwrap().to_str().unwrap().to_owned())
                .collect()
        };
        assert_eq!(
            nombres(las_que(&c.join("semana_*")).unwrap()),
            ["semana_20261228", "semana_20270104"]
        );
        assert_eq!(nombres(las_que(&c.join("una")).unwrap()), ["una"]);
        assert!(las_que(&c.join("no_esta").join("x*")).is_err());
        fs::remove_dir_all(&c).unwrap();
    }

    #[test]
    fn lo_bajado_se_barre_cuando_ya_no_sirve() {
        let c = carpeta("barre");
        for n in [
            "2026-12-20_1m_klines_A.zip",
            "2026-12-27_1m_klines_A.zip",
            "2026-12-01_1h_klines_A.zip",
            "2026-11-20_1h_klines_A.zip",
            "otro.txt",
        ] {
            fs::write(c.join(n), b"").unwrap();
        }
        barre(&c, NaiveDate::from_ymd_opt(2026, 12, 28).unwrap()).unwrap();
        let mut quedan: Vec<_> = fs::read_dir(&c)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        quedan.sort();
        assert_eq!(
            quedan,
            [
                "2026-12-01_1h_klines_A.zip",
                "2026-12-27_1m_klines_A.zip",
                "otro.txt"
            ]
        );
        assert!(abre(b"").unwrap().is_empty() && abre(b"roto").is_err());
        fs::remove_dir_all(&c).unwrap();
    }

    #[test]
    fn la_tarea_es_la_de_menos_prioridad_y_no_arranca_con_la_bateria() {
        let t = tarea(Path::new("/a & b/examen_semana.exe"), "PC\\yo");
        for x in [
            "<Priority>10</Priority>",
            "<DisallowStartIfOnBatteries>true</DisallowStartIfOnBatteries>",
            "T19:20:00</StartBoundary>",
            "<Command>/a &amp; b/examen_semana.exe</Command>",
            "<UserId>PC\\yo</UserId>",
            "<Arguments>receta.json</Arguments>",
            "LeastPrivilege",
        ] {
            assert!(t.contains(x), "{x}");
        }
    }

    #[test]
    fn un_dia_fallido_no_borra_el_historico_ni_mezcla_intentos() {
        let dir = carpeta("pagos");
        let archivo = dir.join("examenes.csv");
        assert!(leidos(&archivo).unwrap().is_empty());
        for n in 9..=11 {
            let titulo = CABECERA.split(',').take(n).collect::<Vec<_>>().join(",");
            let viejo = "2026-12-28,nueva,50,51,0.02,0.01,1,2,0.95,0,0"
                .split(',')
                .take(n)
                .collect::<Vec<_>>()
                .join(",");
            fs::write(&archivo, format!("{titulo}\n{viejo}\n")).unwrap();
            let mut filas = leidos(&archivo).unwrap();
            let otra = filas[0].clone();
            assert!(!con_pagos(&otra));
            let mut hoy = otra.clone();
            hoy[0] = "2026-12-29".into();
            hoy[9] = "240".into();
            assert!(!con_pagos(&hoy));
            hoy[10] = "100".into();
            assert!(con_pagos(&hoy));
            sustituir(&mut filas, vec![hoy.clone()]);
            assert_eq!(filas[0], otra);
            hoy[10] = "80".into();
            sustituir(&mut filas, vec![hoy.clone()]);
            assert_eq!(filas, vec![otra, hoy]);
        }
        fs::write(&archivo, format!("{CABECERA}\nrota\n")).unwrap();
        assert!(leidos(&archivo).is_err());
        assert!(leidos(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn un_cierre_con_un_dia_sin_pagos_no_da_cifra() {
        let dia = |d: &str| d.parse::<NaiveDate>().unwrap();
        let hora = |d: &str, h: i64| cero(dia(d)) / HORA + h;
        // El de Año Nuevo: del jueves a las 21:00 UTC al lunes a la una
        let p = de_cierre(hora("2026-12-31", 21) * HORA, hora("2027-01-04", 1) * HORA).unwrap();
        let mut pagos: Pagos = (0..13)
            .map(|k| (("KOUSDT".to_owned(), hora("2026-12-31", 8 * k)), 1e-4))
            .collect();
        assert!(pagos_que_faltan(&p, &pagos).is_empty());
        pagos.retain(|(_, h), _| !(hora("2027-01-02", 0)..hora("2027-01-03", 0)).contains(h));
        let faltan = [0, 8, 16].map(|h| hora("2027-01-02", h));
        assert_eq!(pagos_que_faltan(&p, &pagos), faltan);
        // Lo de antes de empezar y lo de después de acabar no se pide
        let corto = Periodo {
            desde: hora("2027-01-04", 0) * HORA + 10 * MINUTO,
            hasta: hora("2027-01-04", 15) * HORA,
            ..p
        };
        assert_eq!(
            pagos_que_faltan(&corto, &Pagos::new()),
            [hora("2027-01-04", 8)]
        );
    }

    #[test]
    fn el_pago_del_dividendo_se_suma_y_lo_repetido_no() {
        let t = 1_795_482_001_000i64;
        let f = |s: &str, t: i64, x: &str, tipo: &str| json!({"symbol": s, "fundingTime": t, "fundingRate": x, "rateType": tipo});
        let filas = [
            f("COSTUSDT", t - 1_000, "0.0001", "FUNDING_RATE"),
            f("COSTUSDT", t, "-0.0271", "DIVIDEND"),
            f("COSTUSDT", t, "-0.0271", "DIVIDEND"),
            f("AAPLUSDT", t + HORA, "0", "FUNDING_RATE"),
            f("ROTOUSDT", t, "nada", "FUNDING_RATE"),
        ];
        let p = suma_pagos(&filas);
        assert_eq!(p.len(), 2);
        let hora = t / HORA;
        assert!((p[&("COSTUSDT".to_owned(), hora)] + 0.027).abs() < 1e-12);
        assert_eq!(p[&("AAPLUSDT".to_owned(), hora + 1)], 0.0);
    }
}
