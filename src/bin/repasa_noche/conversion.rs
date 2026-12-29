//! La foto del segundo s sólo conoce operaciones con t < s. El * siguiente
//! califica el lote anterior. Los tratos tardíos no se ejecutan.
use super::*;
use chrono::NaiveDateTime;
use data_pipeline::flate2::read::MultiGzDecoder;
use std::io::{BufReader, BufWriter, Write};

const CLASES: [&str; 3] = ["tratos", "libros", "indice"];
const FILAS: usize = 6_000_000;
const LOTE: usize = 200_000;
const SEGUNDOS: usize = 3600;
const MEDIA: u64 = HORA / 2;
type Fila = [u8; 40];

fn opciones_zip() -> zip::write::FileOptions {
    zip::write::FileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .compression_level(Some(3))
        .last_modified_time(zip::DateTime::default())
}

#[derive(Clone, Debug)]
pub(super) struct Tramo {
    ms: u64,
    reinicio: u32,
    clase: usize,
    ruta: PathBuf,
    sha: String,
}

fn nombre(s: &str) -> Option<(u64, u32, usize)> {
    let mut partes = s.strip_suffix(".csv.gz")?.split('_');
    let tipo = partes.next()?;
    let clase = CLASES.iter().position(|x| *x == tipo)?;
    let hora = format!("{}{}00", partes.next()?, partes.next()?);
    let fecha = NaiveDateTime::parse_from_str(&hora, "%Y%m%d%H%M%S").ok()?;
    let ms = u64::try_from(fecha.and_utc().timestamp_millis()).ok()?;
    let reinicio = partes.next().unwrap_or("0").parse().ok()?;
    (partes.next().is_none() && ms % MEDIA == 0).then_some((ms, reinicio, clase))
}

pub(super) fn inventario(raiz: &Path, inicio: u64, fin: u64) -> Resultado<Vec<Tramo>> {
    if fin > Utc::now().timestamp_millis() as u64 {
        return Err("todavía no se ha cerrado la última media hora".into());
    }
    let mut rutas = Vec::new();
    for entrada in fs::read_dir(raiz)? {
        let entrada = entrada?;
        let Some((ms, reinicio, clase)) = nombre(&entrada.file_name().to_string_lossy()) else {
            continue;
        };
        if ms >= fin || (clase != 0 && ms + MEDIA < inicio) {
            continue;
        }
        if !entrada.file_type()?.is_file() {
            return Err("tramo ajeno a la grabación".into());
        }
        let ruta = entrada.path();
        let sha = huella(&ruta)?;
        rutas.push(Tramo {
            ms,
            reinicio,
            clase,
            ruta,
            sha,
        });
    }
    rutas.sort_by_key(|t| (t.ms, t.reinicio, t.clase));
    if rutas
        .windows(2)
        .any(|p| (p[0].ms, p[0].reinicio, p[0].clase) == (p[1].ms, p[1].reinicio, p[1].clase))
    {
        return Err("dos archivos del mismo tramo".into());
    }
    for ms in (inicio..fin).step_by(MEDIA as usize) {
        for (clase, tipo) in CLASES.iter().enumerate() {
            if !rutas.iter().any(|t| t.ms == ms && t.clase == clase) {
                return Err(format!("falta {tipo} en la media hora {ms}").into());
            }
        }
    }
    Ok(rutas)
}

fn lector(t: &Tramo) -> Resultado<impl BufRead> {
    Ok(BufReader::with_capacity(
        128 * 1024,
        MultiGzDecoder::new(BufReader::new(fs::File::open(&t.ruta)?)),
    ))
}

fn aviso(abiertas: &mut BTreeSet<String>, v: &str) -> Resultado<()> {
    if let Some(ruta) = v.strip_suffix('-') {
        abiertas.insert(ruta.into());
    } else if let Some(ruta) = v.strip_suffix('+') {
        abiertas.remove(ruta);
    } else {
        return Err("aviso de corte sin sentido".into());
    }
    Ok(())
}

pub(super) fn previos(rutas: &[Tramo], inicio: u64) -> Resultado<BTreeSet<String>> {
    let mut abiertas = BTreeSet::new();
    for t in rutas
        .iter()
        .filter(|t| t.clase == 0 && t.ms + 2 * HORA < inicio)
    {
        let mut r = lector(t)?;
        let mut linea = String::new();
        loop {
            linea.clear();
            if r.by_ref().take(1025).read_line(&mut linea)? == 0 {
                break;
            }
            if linea.len() > 1024 {
                return Err("aviso previo excesivo".into());
            }
            if let Some((_, v)) = linea.trim_end().split_once(";!;") {
                aviso(&mut abiertas, v)?;
            }
        }
    }
    Ok(abiertas)
}

/// El orden de la grabación se congela antes de escribir índices de contrato.
pub(super) fn contratos(rutas: &[Tramo], inicio: u64) -> Resultado<BTreeSet<String>> {
    let t = rutas
        .iter()
        .find(|t| t.ms == inicio && t.clase == 1)
        .ok_or("sin foto inicial")?;
    let mut nombres = BTreeSet::new();
    let mut r = lector(t)?;
    let mut l = String::new();
    loop {
        l.clear();
        if r.by_ref().take(1025).read_line(&mut l)? == 0 {
            return Err("faltan pulsos de libro".into());
        }
        if l.len() > 1024 {
            return Err("foto excesiva".into());
        }
        let s = l.split(';').nth(1).ok_or("foto inicial ilegible")?;
        if s == "*" {
            break;
        }
        if s.ends_with("USDT") {
            nombres.insert(s.to_owned());
        }
        if nombres.len() > 384 {
            return Err("más de 384 contratos".into());
        }
    }
    if nombres.is_empty() {
        return Err("falta la foto inicial del libro".into());
    }
    Ok(nombres)
}

fn fila(ms: u32, j: usize, clase: u16, v: [f64; 4]) -> Fila {
    let mut f = [0; 40];
    f[..4].copy_from_slice(&ms.to_le_bytes());
    f[4..6].copy_from_slice(&(j as u16).to_le_bytes());
    f[6..8].copy_from_slice(&clase.to_le_bytes());
    for (p, x) in f[8..].chunks_exact_mut(8).zip(v) {
        p.copy_from_slice(&x.to_le_bytes());
    }
    f
}

#[derive(Debug)]
struct Dato {
    t: u64,
    j: usize,
    v: [f64; 4],
    aviso: Option<String>,
}

#[derive(Default)]
struct Pulso {
    ms: u64,
    fotos: Vec<Dato>,
    filas: Vec<Dato>,
}

pub(super) struct Hora {
    inicio: u64,
    n: usize,
    pub(super) libro: Vec<[f32; 5]>,
    pub(super) indice: Vec<f32>,
    pub(super) bien: Vec<u8>,
    sucesos: Vec<Vec<Fila>>,
    cantidad: usize,
    llegan: Vec<Option<u32>>,
    previos: Vec<Option<(u64, Fila)>>,
    orden: Vec<usize>,
    pub(super) resumen: Vec<[f64; 3]>,
}

impl Hora {
    fn nueva(inicio: u64, n: usize) -> Self {
        Self {
            inicio,
            n,
            libro: vec![[f32::NAN; 5]; n * SEGUNDOS],
            indice: vec![f32::NAN; n * SEGUNDOS],
            bien: vec![1; SEGUNDOS],
            sucesos: vec![vec![]; SEGUNDOS],
            cantidad: 0,
            llegan: vec![None; SEGUNDOS],
            previos: vec![None; n],
            orden: Vec::new(),
            resumen: vec![[0.; 3]; n],
        }
    }

    fn agrega(&mut self, ms: u32, f: Fila) -> Resultado<()> {
        if self.cantidad >= FILAS {
            return Err("hora demasiado grande para el límite de memoria".into());
        }
        self.cantidad += 1;
        self.sucesos[ms as usize / 1000].push(f);
        Ok(())
    }

    fn segundo(&self, t: u64) -> Option<usize> {
        let s = (t.checked_sub(self.inicio)? / 1000) as usize;
        (s < SEGUNDOS).then_some(s)
    }

    fn lote(
        &mut self,
        p: &Pulso,
        clase: usize,
        retraso: u64,
        marcas: &mut [bool],
        ultimo: &mut [i64],
        abiertas: &mut BTreeSet<String>,
    ) -> Resultado<()> {
        if let Some(s) = self.segundo(p.ms) {
            marcas[s] = true;
            if !abiertas.is_empty() || retraso > 2000 {
                self.bien[s] = 0;
            }
        }
        for (d, foto) in p
            .fotos
            .iter()
            .map(|x| (x, true))
            .chain(p.filas.iter().map(|x| (x, false)))
        {
            let (t, j, v) = (d.t, d.j, d.v);
            if t >= self.inicio + HORA {
                continue;
            }
            if let Some(a) = &d.aviso {
                if let Some(s) = self.segundo(t) {
                    self.bien[s] = 0;
                }
                aviso(abiertas, a)?;
                continue;
            }
            let tarde = if foto { clase == 0 } else { retraso > 2000 };
            let visto = if foto { p.ms.max(t) } else { t };
            let k = (t as i64 - self.inicio as i64).div_euclid(1000) + 1;
            let i = k.max(0) as usize * self.n + j;
            if t + 2 * HORA >= self.inicio && i < ultimo.len() && t as i64 >= ultimo[i] {
                ultimo[i] = t as i64;
                match clase {
                    0 => self.libro[i][2] = v[0] as f32,
                    1 => {
                        self.libro[i][0] = v[0] as f32;
                        self.libro[i][1] = v[2] as f32;
                    }
                    _ => self.indice[i] = v[0] as f32,
                }
            }
            if clase == 0 && (0..3600).contains(&k) {
                let l = &mut self.libro[i];
                l[3] = l[3].min(v[0] as f32);
                l[4] = l[4].max(v[0] as f32);
            }
            if clase == 1
                && visto < self.inicio
                && !tarde
                && self.previos[j].is_none_or(|x| visto >= x.0)
            {
                if self.previos[j].is_none() {
                    self.orden.push(j);
                }
                self.previos[j] = Some((visto, fila(0, j, 2, v)));
            }
            let Some(s) = self.segundo(visto) else {
                continue;
            };
            let ms = (visto - self.inicio) as u32;
            match clase {
                0 => {
                    let venta = v[2] as u16;
                    self.agrega(
                        ms,
                        fila(ms, j, venta + 4 * u16::from(tarde), [v[0], v[1], 0., 0.]),
                    )?;
                }
                1 => self.agrega(ms, fila(ms, j, 2 + 4 * u16::from(tarde), v))?,
                _ if !tarde => self.llegan[s] = Some(ms.max(self.llegan[s].unwrap_or(0))),
                _ => {}
            }
        }
        Ok(())
    }

    fn lee(
        &mut self,
        rutas: &[Tramo],
        clase: usize,
        monedas: &BTreeMap<&str, usize>,
        abiertas: &mut BTreeSet<String>,
    ) -> Resultado<()> {
        let mut ultimo = vec![-1i64; self.libro.len()];
        let mut marcas = vec![false; SEGUNDOS];
        let mut previo: Option<Pulso> = None;
        let desde = self
            .inicio
            .saturating_sub(if clase == 0 { 2 * HORA } else { MEDIA });
        let hasta = self.inicio + HORA;
        let mut linea = String::new();
        'archivos: for t in rutas
            .iter()
            .filter(|t| t.clase == clase && (desde..=hasta).contains(&t.ms))
        {
            let mut fotos = Some(Vec::new());
            let mut r = lector(t)?;
            let mut leidos = 0;
            loop {
                linea.clear();
                let bytes = r.by_ref().take(1025).read_line(&mut linea)?;
                if bytes == 0 {
                    break;
                }
                leidos += bytes;
                if bytes > 1024 || leidos > 512 * 1024 * 1024 || !linea.ends_with('\n') {
                    return Err("tramo truncado o excesivo".into());
                }
                let mut partes = linea.trim_end().split(';');
                let ms: u64 = partes.next().ok_or("sin hora")?.parse()?;
                let s = partes.next().ok_or("sin contrato")?;
                if s == "*" {
                    if ms < t.ms || ms >= t.ms + MEDIA {
                        return Err("pulso de otra media hora".into());
                    }
                    let retraso: u64 = partes.nth(1).ok_or("sin retraso")?.parse()?;
                    if let Some(p) = previo.take() {
                        if ms <= p.ms {
                            return Err("pulsos repetidos o fuera de orden".into());
                        }
                        self.lote(&p, clase, retraso, &mut marcas, &mut ultimo, abiertas)?;
                        if ms / 1000 == p.ms / 1000 + 1 && t.reinicio == 0 {
                            fotos = None;
                        }
                    }
                    if ms >= self.inicio + HORA + 3000 && clase != 0 {
                        break 'archivos;
                    }
                    previo = Some(Pulso {
                        ms,
                        fotos: fotos.take().unwrap_or_default(),
                        filas: Vec::new(),
                    });
                    continue;
                }
                let mut dato = Dato {
                    t: ms,
                    j: 0,
                    v: [0.; 4],
                    aviso: None,
                };
                if s == "!" {
                    dato.aviso = Some(partes.next().ok_or("aviso incompleto")?.into());
                } else {
                    let Some(&j) = monedas.get(s) else { continue };
                    dato.j = j;
                    for x in &mut dato.v[..[3, 4, 1][clase]] {
                        *x = partes.next().ok_or("fila incompleta")?.parse()?;
                        if !x.is_finite() || *x < 0. || *x > f32::MAX as f64 {
                            return Err("valor de mercado inválido".into());
                        }
                    }
                    let v = dato.v;
                    if partes.next().is_some()
                        || v[0] <= 0.
                        || clase == 0 && (v[1] <= 0. || !(v[2] == 0. || v[2] == 1.))
                        || clase == 1 && v[2] <= v[0]
                    {
                        return Err("precio, cantidad o lado inválido".into());
                    }
                }
                let fila = match &mut fotos {
                    Some(f) => f,
                    None => &mut previo.as_mut().ok_or("sin primer pulso")?.filas,
                };
                if fila.len() >= LOTE {
                    return Err("lote sin pulso".into());
                }
                fila.push(dato);
            }
            if fotos.is_some() {
                return Err("tramo sin pulsos".into());
            }
        }
        if let Some(p) = previo {
            self.lote(&p, clase, 0, &mut marcas, &mut ultimo, abiertas)?;
        }
        for (b, m) in self.bien.iter_mut().zip(marcas) {
            if !m {
                *b = 0;
            }
        }
        for (i, &t) in ultimo.iter().enumerate().skip(self.n) {
            if t >= 0 {
                continue;
            }
            let j = i - self.n;
            match clase {
                0 => self.libro[i][2] = self.libro[j][2],
                1 => {
                    self.libro[i][0] = self.libro[j][0];
                    self.libro[i][1] = self.libro[j][1];
                }
                _ => self.indice[i] = self.indice[j],
            }
        }
        Ok(())
    }

    fn termina(&mut self) -> Resultado<()> {
        for l in &mut self.libro {
            if l[2].is_nan() {
                l[2] = ((l[0] as f64 + l[1] as f64) * 0.5) as f32;
            }
        }
        for s in 0..SEGUNDOS {
            if let Some(ms) = self.llegan[s] {
                self.agrega(ms, fila(ms, 0, 3, [0.; 4]))?;
            }
        }
        let antes = self
            .orden
            .iter()
            .filter_map(|&j| self.previos[j].map(|p| p.1));
        self.sucesos[0].splice(..0, antes);
        let numero = |f: &Fila, i: usize| {
            let mut b = [0; 8];
            b.copy_from_slice(&f[i..i + 8]);
            f64::from_le_bytes(b)
        };
        for grupo in &mut self.sucesos {
            grupo.sort_by_key(|f| u32::from_le_bytes([f[0], f[1], f[2], f[3]]));
            for f in grupo.iter().filter(|f| f[6] < 2) {
                let j = u16::from_le_bytes([f[4], f[5]]) as usize;
                let (p, q) = (numero(f, 8), numero(f, 16));
                self.resumen[j][0] += p * q;
                self.resumen[j][1] += 1.;
                if f[6] == 0 {
                    self.resumen[j][2] += q;
                }
            }
        }
        Ok(())
    }

    pub(super) fn guarda(&self, carpeta: &Path) -> Resultado<()> {
        let h = self.inicio / HORA;
        let [libro, indice, cola] = productos(carpeta, h);
        let bytes: Vec<u8> = self
            .libro
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        disco::escribe(&libro, &bytes)?;
        drop(bytes);
        let bytes: Vec<u8> = self.indice.iter().flat_map(|x| x.to_le_bytes()).collect();
        disco::escribe(&indice, &bytes)?;
        fs::create_dir_all(carpeta.join("cola"))?;
        let tmp = cola.with_extension("parte");
        {
            disco::reserva(260_000_000)?;
            let mut z = zip::ZipWriter::new(BufWriter::new(fs::File::create(&tmp)?));
            let opciones = opciones_zip();
            z.start_file("cola.bin", opciones)?;
            z.write_all(b"COL1")?;
            z.write_all(&(self.n as u32).to_le_bytes())?;
            z.write_all(&self.bien)?;
            for s in &self.sucesos {
                z.write_all(s.as_flattened())?;
            }
            let mut archivo = z.finish()?;
            archivo.flush()?;
            archivo.get_ref().sync_all()?;
        }
        fs::rename(tmp, cola)?;
        Ok(())
    }
}

pub(super) fn convierte(
    rutas: &[Tramo],
    nombres: &[String],
    inicio: u64,
    abiertas: &mut BTreeSet<String>,
) -> Resultado<Hora> {
    if nombres.is_empty() || nombres.len() > 384 || inicio % HORA != 0 {
        return Err("eje incorrecto".into());
    }
    let monedas: BTreeMap<_, _> = nombres
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    if monedas.len() != nombres.len() {
        return Err("contratos repetidos".into());
    }
    let mut hora = Hora::nueva(inicio, nombres.len());
    hora.lee(rutas, 0, &monedas, abiertas)?;
    for c in 1..=2 {
        hora.lee(rutas, c, &monedas, &mut BTreeSet::new())?;
    }
    hora.termina()?;
    Ok(hora)
}

fn productos(carpeta: &Path, h: u64) -> [PathBuf; 3] {
    [
        carpeta.join(format!("libro/{h}.bin")),
        carpeta.join(format!("indice/{h}.bin")),
        carpeta.join(format!("cola/{h}.zip")),
    ]
}

#[derive(Serialize, Deserialize)]
pub(super) struct Sello {
    entrada: String,
    pub(super) archivos: Vec<String>,
    pub(super) abiertas: BTreeSet<String>,
    pub(super) malos: usize,
    pub(super) prefijo: usize,
    pub(super) sufijo: usize,
    pub(super) resumen: Vec<[u64; 3]>,
}

pub(super) fn prepara(
    carpeta: &Path,
    rutas: &[Tramo],
    nombres: &[String],
    h: u64,
    desde: u64,
    hasta: u64,
    abiertas: &mut BTreeSet<String>,
) -> Resultado<Sello> {
    let inicio = h * HORA;
    let tramos: Vec<_> = rutas
        .iter()
        .filter(|t| {
            t.ms <= inicio + HORA && t.ms + if t.clase == 0 { 2 * HORA } else { MEDIA } >= inicio
        })
        .map(|t| (t.ms, t.reinicio, t.clase, &t.sha))
        .collect();
    let entrada = firma(&(VERSION, h, desde, hasta, nombres, &*abiertas, tramos))?;
    let ruta = carpeta.join(format!("horas/{h}.json"));
    let archivos = || {
        productos(carpeta, h)
            .iter()
            .map(|p| huella(p))
            .collect::<Resultado<Vec<_>>>()
    };
    if let Ok(s) = lee_json::<Sello>(&ruta) {
        if s.entrada == entrada
            && s.resumen.len() == nombres.len()
            && archivos().is_ok_and(|a| a == s.archivos)
        {
            abiertas.clone_from(&s.abiertas);
            return Ok(s);
        }
    }
    let hora = convierte(rutas, nombres, inicio, abiertas)?;
    let i = (desde.saturating_sub(inicio) / 1000) as usize;
    let j = (((hasta - inicio) / 1000 + 1) as usize).min(SEGUNDOS);
    let tramo = &hora.bien[i..j];
    let malos = tramo.iter().filter(|&&b| b == 0).count();
    let peor = tramo.split(|&b| b != 0).map(|r| r.len()).max().unwrap_or(0);
    if malos * 20 > tramo.len() || peor > 30 {
        return Err(format!(
            "grabación rota en hora {h}: {malos} segundos bloqueados, {peor} seguidos"
        )
        .into());
    }
    hora.guarda(carpeta)?;
    let prefijo = tramo.iter().take_while(|&&b| b == 0).count();
    let sufijo = tramo.iter().rev().take_while(|&&b| b == 0).count();
    // Los bits conservan exactamente las sumas de los tratos al reanudar desde JSON.
    let resumen = hora
        .resumen
        .into_iter()
        .map(|v| v.map(f64::to_bits))
        .collect();
    let sello = Sello {
        entrada,
        archivos: archivos()?,
        abiertas: abiertas.clone(),
        malos,
        prefijo,
        sufijo,
        resumen,
    };
    guarda_json(&ruta, &sello)?;
    Ok(sello)
}

/// Reindexa sólo si algún contrato no tuvo libro en más de media noche.
/// Se lee la conversión ya sellada. Nunca se vuelven a descomprimir los ticks.
pub(super) fn selecciona(
    origen: &Path,
    destino: &Path,
    h: u64,
    validos: &[bool],
    firmas: &[String],
) -> Resultado<Vec<String>> {
    let [libro, indice, cola] = productos(origen, h);
    let [l, i, c] = productos(destino, h);
    let marca = destino.join(format!("horas/{h}.json"));
    let fuente = firma(&(VERSION, h, validos, firmas))?;
    let sellos = || {
        productos(destino, h)
            .iter()
            .map(|p| huella(p))
            .collect::<Resultado<Vec<_>>>()
    };
    if let Ok((antes, salidas)) = lee_json::<(String, Vec<String>)>(&marca) {
        if antes == fuente && sellos().is_ok_and(|a| a == salidas) {
            return Ok(salidas);
        }
    }
    let mut n = 0u32;
    let mapa: Vec<_> = validos
        .iter()
        .map(|&v| {
            if v {
                n += 1;
                Some((n - 1) as u16)
            } else {
                None
            }
        })
        .collect();
    for (ruta, nueva, ancho) in [(libro, l, 20), (indice, i, 4)] {
        let b = fs::read(ruta)?;
        let mut elegido = Vec::with_capacity(SEGUNDOS * n as usize * ancho);
        for (j, f) in b.chunks_exact(ancho).enumerate() {
            if validos[j % validos.len()] {
                elegido.extend_from_slice(f);
            }
        }
        disco::escribe(&nueva, &elegido)?;
    }
    fs::create_dir_all(destino.join("cola"))?;
    let temporal = c.with_extension("parte");
    {
        let mut z = zip::ZipArchive::new(fs::File::open(cola)?)?;
        let archivo = z.by_name("cola.bin")?;
        let tam = archivo.size();
        let mut r = BufReader::new(archivo);
        let mut cabecera = [0; 3608];
        r.read_exact(&mut cabecera)?;
        cabecera[4..8].copy_from_slice(&n.to_le_bytes());
        disco::reserva(260_000_000)?;
        let mut w = zip::ZipWriter::new(BufWriter::new(fs::File::create(&temporal)?));
        w.start_file("cola.bin", opciones_zip())?;
        w.write_all(&cabecera)?;
        let mut f = [0; 40];
        let mut bloque = Vec::with_capacity(128 * 1024);
        for _ in 0..(tam - 3608) / 40 {
            r.read_exact(&mut f)?;
            if f[6] != 3 {
                let viejo = u16::from_le_bytes([f[4], f[5]]) as usize;
                let Some(j) = mapa[viejo] else { continue };
                f[4..6].copy_from_slice(&j.to_le_bytes());
            }
            bloque.extend_from_slice(&f);
            if bloque.len() >= 128 * 1024 {
                w.write_all(&bloque)?;
                bloque.clear();
            }
        }
        if !r.fill_buf()?.is_empty() {
            return Err("sobran bytes en la cola".into());
        }
        w.write_all(&bloque)?;
        let mut archivo = w.finish()?;
        archivo.flush()?;
        archivo.get_ref().sync_all()?;
    }
    fs::rename(temporal, c)?;
    let salidas = sellos()?;
    guarda_json(&marca, &(fuente, &salidas))?;
    Ok(salidas)
}
