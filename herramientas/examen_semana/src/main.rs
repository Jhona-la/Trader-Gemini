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
    maneras: Vec<Manera>,
}

#[derive(Deserialize)]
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
        velas: vec![[f64::NAN; 8]; (ANTES + 1) * 24],
        minutos: vec![[f32::NAN; 2]; 3 * 1_440],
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
    cual: &HashMap<&str, usize>,
    p: &mut [Precios],
) -> Resultado<()> {
    let suyos = |t: &&Tramo| t.clase != "libros" && (cero - HORA..cero + 24 * HORA).contains(&t.ms);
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
            if !(0..24 * HORA).contains(&t) {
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
    dia: NaiveDate,
    mut info: Value,
    pagos: &Pagos,
) -> Resultado<f64> {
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
    let mut precios = precios_de_antes(&nombres, dia, guardados)?;
    let cual: HashMap<&str, usize> = nombres
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    precios_de_hoy(todos, cero(dia), &cual, &mut precios)?;
    for ((s, hora), tipo) in pagos {
        let k = ANTES as i64 * 24 + hora - cero(dia) / HORA;
        if let Some(v) = cual
            .get(s.as_str())
            .and_then(|i| precios[*i].velas.get_mut(k as usize))
        {
            v[7] = *tipo;
        }
    }
    // Sin historia o sin precio de su acción no hay nada que simular
    let vale = |p: &Precios| {
        p.velas.iter().any(|v| v[0].is_finite()) && p.minutos.iter().any(|m| m[1].is_finite())
    };
    let (nombres, precios): (Vec<String>, Vec<Precios>) = nombres
        .into_iter()
        .zip(precios)
        .filter(|(_, p)| vale(p))
        .unzip();
    let quedan: BTreeSet<&String> = nombres.iter().collect();
    if let Some(v) = info["symbols"].as_array_mut() {
        v.retain(|v| quedan.contains(&nombre(v)));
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
    let eje = json!({"ini": ini, "horas": (ANTES + 1) * 24, "columnas": 5, "minutos": cero(dia) - 48 * HORA});
    fs::write(carpeta.join("eje.json"), eje.to_string())?;
    let cual: HashMap<&str, usize> = nombres
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut abiertas = cortados(todos, cero(dia) - 2 * HORA)?;
    let mut bien = 0;
    for k in 0..24 {
        let inicio = cero(dia) + k * HORA;
        let h = convierte(todos, &cual, inicio, &mut abiertas)?;
        bien += h.bien.iter().filter(|x| **x).count();
        h.guarda(carpeta, inicio / HORA, nombres.len())?;
    }
    Ok(bien as f64 / (24 * SEGUNDOS) as f64)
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

/// Desde que arranca hasta que se cierra todo. El lunes hasta la una, y el viernes desde las nueve de la noche en UTC, manda la regla
/// de la bolsa cerrada, que tiene su propio repaso.
fn horario(dia: NaiveDate) -> (i64, i64) {
    let desde = match dia.weekday() {
        Weekday::Mon => 90,
        _ => 10,
    };
    let hasta = match dia.weekday() {
        Weekday::Fri => 20 * 60,
        _ => 24 * 60 - 10,
    };
    (cero(dia) + desde * MINUTO, cero(dia) + hasta * MINUTO)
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
    dia: NaiveDate,
    cuenta: f64,
    e: &BTreeMap<String, String>,
) -> Resultado<Dio> {
    let (desde, hasta) = horario(dia);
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
        .env("TG_SIMULA_DESDE", desde.to_string())
        .env("TG_SIMULA_HASTA", hasta.to_string())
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
    let salida = String::from_utf8_lossy(&r.stdout);
    lee(&salida).ok_or_else(|| {
        let cola: Vec<_> = salida.lines().rev().take(5).collect();
        format!("no acabó ({}): {}", r.status, cola.join(" / ")).into()
    })
}

const CABECERA: &str = "dia,manera,cuenta,fin,gana,cae,juntos,llenas,segundos_buenos,pagos";

/// Lo escrito hasta ahora: día, manera y cuenta, y el resto de la fila. Las de antes de cobrar los pagos no valen y se repiten.
fn leidos(ruta: &Path) -> Vec<Vec<String>> {
    let texto = fs::read_to_string(ruta).unwrap_or_default();
    let filas = texto
        .lines()
        .skip(1)
        .map(|l| l.split(',').map(str::to_owned).collect::<Vec<_>>());
    filas
        .filter(|v| v.len() == CABECERA.split(',').count())
        .collect()
}

/// La tabla que se lee: por día, lo que ganó cada manera con cada cuenta, y lo que llevan entre todos.
fn informe(filas: &[Vec<String>]) -> String {
    let mut columnas: Vec<(String, String)> = Vec::new();
    for f in filas {
        let c = (f[1].clone(), f[2].clone());
        if !columnas.contains(&c) {
            columnas.push(c);
        }
    }
    let dias: BTreeSet<&String> = filas.iter().map(|f| &f[0]).collect();
    let mut s = String::from("# El examen de papel, día a día\n\nLo que habría ganado cada manera con el mercado que grabó el portátil, el libro de verdad, un segundo de tardanza y los pagos de financiación y de dividendos. En porcentaje.\n\n| Día |");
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
            s += &gana(d, c).map_or(" |".into(), |x| format!(" {:+.1} |", 100.0 * x));
        }
        s += "\n";
    }
    s += "| **Crece al día** |";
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

/// Los días que se pueden hacer: de lunes a viernes, con las 48 medias horas de las dos series que hacen falta.
fn enteros(todos: &[Tramo]) -> Vec<NaiveDate> {
    let mut hay: BTreeMap<NaiveDate, BTreeSet<(&str, i64)>> = BTreeMap::new();
    for t in todos.iter().filter(|t| t.clase != "indice") {
        if let Some(d) = DateTime::from_timestamp_millis(t.ms) {
            hay.entry(d.date_naive())
                .or_default()
                .insert((&t.clase, t.ms));
        }
    }
    let habil = |d: &NaiveDate| !matches!(d.weekday(), Weekday::Sat | Weekday::Sun);
    // Al arrancar la grabadora se puede perder la primera media hora
    hay.into_iter()
        .filter(|(d, v)| habil(d) && v.len() >= 94)
        .map(|(d, _)| d)
        .collect()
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
    let mut filas = leidos(&csv);
    let suyos = las_que(&base.join(&r.contratos))?;
    let info = contratos(suyos.last().ok_or("no está la lista de contratos")?)?;
    let programa = base.join(&r.programa);
    let clave = |d: NaiveDate, m: &Manera, c: f64| [d.to_string(), m.nombre.clone(), c.to_string()];
    let listos = enteros(&todos);
    let mut fallos = Vec::new();
    let dias = match pide {
        None => listos,
        Some(d) if listos.contains(&d) => vec![d],
        Some(d) => {
            return Err(
                format!("al {d} le faltan horas grabadas, o no es de lunes a viernes").into(),
            )
        }
    };
    for dia in dias {
        let mut faltan = Vec::new();
        for m in &r.maneras {
            for c in &r.cuentas {
                if !filas.iter().any(|f| f[..3] == clave(dia, m, *c)) {
                    faltan.push((m, *c));
                }
            }
        }
        if faltan.is_empty() {
            continue;
        }
        if let Some(mb) = libre_mb(&salida).filter(|mb| *mb < LIBRE_MB) {
            return Err(format!("quedan {mb} MB libres y hacen falta {LIBRE_MB}: hoy no").into());
        }
        let carpeta = salida.join(format!("trabajo_{dia}"));
        let hecho = (|| {
            let pagos = pagos_de(dia).unwrap_or_else(|e| {
                di(&format!(
                    "{dia}: sin los pagos de financiación ni los dividendos: {e}"
                ));
                Pagos::new()
            });
            let bien = prepara(&todos, &carpeta, &guardados, dia, info.clone(), &pagos)?;
            di(&format!(
                "{dia}: vale el {:.1} % de los segundos",
                100.0 * bien
            ));
            for (m, c) in &faltan {
                let d = corre(&programa, &carpeta, dia, *c, &entorno(m, &base)?)?;
                let gana = d.fin / c - 1.0;
                di(&format!("{dia} {} {c}: {:+.2} %", m.nombre, 100.0 * gana));
                let [a, b, x] = clave(dia, m, *c);
                filas.push(vec![
                    a,
                    b,
                    x,
                    format!("{:.4}", d.fin),
                    format!("{gana:.6}"),
                    format!("{:.6}", d.cae),
                    d.juntos.to_string(),
                    d.llenas.to_string(),
                    format!("{bien:.4}"),
                    pagos.len().to_string(),
                ]);
            }
            Resultado::Ok(())
        })();
        // Un giga: no se queda ni aunque falle
        let _ = fs::remove_dir_all(&carpeta);
        // Un día que falla no deja sin examen a los demás
        if let Err(e) = hecho {
            fallos.push(format!("{dia}: {e}"));
        }
        filas.sort_by(|a, b| a[0].cmp(&b[0]));
        let cuerpo: String = filas.iter().map(|f| f.join(",") + "\n").collect();
        fs::write(csv.with_extension("nuevo"), format!("{CABECERA}\n{cuerpo}"))?;
        fs::rename(csv.with_extension("nuevo"), &csv)?;
        fs::write(salida.join("EXAMENES.md"), informe(&filas))?;
        barre(&guardados, dia)?;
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
    fn el_informe_junta_los_dias_y_solo_se_hacen_los_enteros() {
        let f = |d: &str, g: &str| {
            ["2026-12-", "nueva", "50", "0", g, "0", "1", "1", "1"]
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    if i == 0 {
                        format!("{x}{d}")
                    } else {
                        (*x).to_owned()
                    }
                })
                .collect::<Vec<_>>()
        };
        let s = informe(&[f("28", "0.21"), f("29", "0")]);
        assert!(
            s.contains("| 2026-12-28 | +21.0 |") && s.contains("| **Crece al día** | **+10.0** |"),
            "{s}"
        );
        let t = |clase: &str, k: i64| Tramo {
            ms: INICIO + k * HORA / 2,
            reinicio: 0,
            clase: clase.into(),
            ruta: PathBuf::new(),
        };
        let dia = |de: i64, n: i64| {
            ["libros", "tratos"]
                .into_iter()
                .flat_map(move |c| (de..de + n).map(move |k| t(c, k)))
        };
        // El lunes entero, el martes a medias y el domingo de antes
        let todos: Vec<_> = dia(0, 48).chain(dia(48, 20)).chain(dia(-48, 48)).collect();
        assert_eq!(
            enteros(&todos),
            [NaiveDate::from_ymd_opt(2026, 12, 28).unwrap()]
        );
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
