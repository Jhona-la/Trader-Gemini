//! Los archivos idénticos de las carpetas cerradas pasan a ocupar una sola vez.
//!
//! Cada uno sigue en su sitio, con su nombre, y se lee igual: son nombres del mismo contenido
//! (enlaces duros). Una carpeta está cerrada cuando nada de dentro se ha tocado en
//! `sin_tocar_d` días. Lo unido queda de sólo lectura, porque escribir encima de uno lo
//! cambiaría en todos; borrarlo o sustituirlo no afecta a los demás. UNIDOS_*.jsonl.zst
//! guarda qué se unió con qué y las fechas y la huella que tenía cada archivo.

use super::*;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    io::Read,
    sync::atomic::{AtomicUsize, Ordering},
};

/// Los más pequeños caben en su propia ficha: unirlos no libera nada.
const MINIMO: u64 = 1 << 10;
/// NTFS no deja más de 1024 nombres por archivo.
const NOMBRES: u64 = if cfg!(test) { 4 } else { 1000 };
/// De lo grande se compara primero el principio: lo distinto no hace falta leerlo entero.
const PRINCIPIO: u64 = 1 << 20;
/// Lo que un programa escribe encima con sólo abrirlo.
const VIVOS: [&str; 9] = [
    "db", "sqlite", "sqlite3", "db-wal", "db-shm", "wal", "shm", "mdb", "lock",
];
const HILOS: usize = 2;
/// Cómo se llama el nombre nuevo hasta que ocupa el sitio del repetido.
const NUEVO: &str = ".uno~";

#[derive(Clone, Debug, PartialEq)]
pub struct Regla {
    pub donde: Vec<PathBuf>,
    pub salvo: Vec<String>,
    pub sin_tocar_d: u64,
    /// Con esto lo hace solo, cada `cada_d` días.
    pub unir: bool,
    pub cada_d: u64,
}

struct Archivo {
    carpeta: u32,
    nombre: OsString,
    bytes: u64,
    escrito: SystemTime,
}

/// Todo lo que hay en las carpetas cerradas.
#[derive(Default)]
struct Cerradas {
    lotes: usize,
    carpetas: Vec<(PathBuf, SystemTime)>,
    archivos: Vec<Archivo>,
    mirados: usize,
    restos: Vec<PathBuf>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Union {
    pub utc_ms: u64,
    pub lotes: usize,
    pub mirados: usize,
    /// Nombres que sobran o que ya se han unido, y lo que ocupaban.
    pub archivos: u64,
    pub bytes: u64,
    /// En uso, sin permiso o cambiados mientras se miraban.
    pub se_quedan: u64,
    pub por_raiz: BTreeMap<String, u64>,
}

impl Cerradas {
    fn ruta(&self, i: usize) -> PathBuf {
        let a = &self.archivos[i];
        self.carpetas[a.carpeta as usize].0.join(&a.nombre)
    }

    /// Añade una carpeta entera, o nada si algo de dentro es posterior a `limite`.
    fn lote(&mut self, raiz: PathBuf, limite: SystemTime, salvo: &[String]) {
        let (c, a, m) = (self.carpetas.len(), self.archivos.len(), self.mirados);
        let mut pila = vec![raiz];
        while let Some(dir) = pila.pop() {
            let suya = clave(&dir);
            if salvo.iter().any(|s| dentro(&suya, s)) {
                continue;
            }
            // Sólo comparar archivo por archivo donde hay nombres que salvar.
            let hijos = salvo
                .iter()
                .any(|s| padre(s).is_some_and(|p| misma(p, &suya)));
            let salvo = if hijos { salvo } else { &[] };
            // Lo que no se deja leer se queda como está.
            if !self.una(dir, limite, &mut pila, salvo).unwrap_or(true) {
                self.carpetas.truncate(c);
                self.archivos.truncate(a);
                self.mirados = m;
                return;
            }
        }
        self.lotes += 1;
    }

    fn una(
        &mut self,
        dir: PathBuf,
        limite: SystemTime,
        pila: &mut Vec<PathBuf>,
        salvo: &[String],
    ) -> io::Result<bool> {
        // También si .git es el propio lote. Los objetos vuelven a pasar por salvo.
        if dir.ends_with(".git") {
            let objetos = dir.join("objects");
            if fs::symlink_metadata(&objetos).is_ok_and(|m| m.is_dir()) {
                pila.push(objetos);
            }
            return Ok(true);
        }
        let fecha = fs::metadata(&dir)?.modified()?;
        let n = self.carpetas.len() as u32;
        let mut mios = Vec::new();
        for e in fs::read_dir(&dir)? {
            let e = e?;
            let t = e.file_type()?;
            if t.is_symlink() {
                continue;
            }
            if t.is_dir() {
                pila.push(e.path());
                continue;
            }
            if salvo.iter().any(|s| misma(&clave(&e.path()), s)) {
                // Para unir aquí habría que ocupar ese nombre temporal.
                if e.file_name() == NUEVO {
                    return Ok(false);
                }
                continue;
            }
            if e.file_name() == NUEVO {
                // Quedó de un corte: es un nombre de más de algo que sigue en su sitio.
                self.restos.push(e.path());
                continue;
            }
            self.mirados += 1;
            let m = e.metadata()?;
            let escrito = m.modified()?;
            // Una copia recién hecha puede conservar la fecha de escritura del original.
            let creado = if cfg!(windows) { m.created()? } else { escrito };
            if escrito.max(creado) > limite {
                return Ok(false);
            }
            let nombre = e.file_name();
            let vivo = Path::new(&nombre)
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| VIVOS.iter().any(|v| x.eq_ignore_ascii_case(v)));
            if m.len() >= MINIMO && !vivo {
                mios.push(Archivo {
                    carpeta: n,
                    nombre,
                    bytes: m.len(),
                    escrito,
                });
            }
        }
        // La fecha de una carpeta cambia al poner, quitar o renombrar algo dentro.
        if fecha > limite {
            return Ok(false);
        }
        self.carpetas.push((dir, fecha));
        self.archivos.append(&mut mios);
        Ok(true)
    }
}

/// SHA-256 de los primeros `hasta` bytes.
fn huella(p: &Path, id: (u64, u64), hasta: u64) -> Option<[u8; 32]> {
    let f = File::open(p).ok()?;
    // Un editor pudo sustituir al representante sin cambiar su tamaño ni su fecha.
    if identidad_abierta(&f).ok()?.0 != id {
        return None;
    }
    let mut f = f.take(hasta);
    let mut h = Sha256::new();
    let mut b = vec![0; 1 << 16];
    loop {
        match f.read(&mut b).ok()? {
            0 => return Some(h.finalize().into()),
            n => h.update(&b[..n]),
        }
    }
}

fn en_paralelo<T: Sync, R: Send>(
    v: &[T],
    modo: Option<&ModoFondo>,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let turno = AtomicUsize::new(0);
    let mut sale: Vec<(usize, R)> = thread::scope(|s| {
        let hilos: Vec<_> = (0..HILOS)
            .map(|_| {
                s.spawn(|| {
                    // La prioridad de disco es de cada hilo.
                    modo.map(ModoFondo::aplicar);
                    let mut mios = Vec::new();
                    loop {
                        let i = turno.fetch_add(1, Ordering::Relaxed);
                        let Some(x) = v.get(i) else { break mios };
                        if let Some(m) = modo {
                            m.esperar_si_pausa();
                        }
                        mios.push((i, f(x)));
                    }
                })
            })
            .collect();
        hilos
            .into_iter()
            .flat_map(|h| h.join().expect("un hilo se cayó"))
            .collect()
    });
    sale.sort_unstable_by_key(|x| x.0);
    sale.into_iter().map(|x| x.1).collect()
}

/// Identidad observada antes de leer un solo nombre del grupo.
#[derive(Clone, Copy)]
struct Nombre {
    i: usize,
    id: (u64, u64),
}

/// Un grupo por archivo físico. Sólo se lee si hay otro del mismo tamaño.
fn por_archivo(c: &Cerradas, modo: Option<&ModoFondo>) -> Vec<Vec<Nombre>> {
    let mut tallas = HashMap::new();
    for a in &c.archivos {
        *tallas.entry(a.bytes).or_insert(0usize) += 1;
    }
    let v: Vec<_> = (0..c.archivos.len())
        .filter(|&i| tallas[&c.archivos[i].bytes] > 1)
        .collect();
    let ids = en_paralelo(&v, modo, |&i| Some(identidad(&c.ruta(i)).ok()?.0));
    let mut g: HashMap<(u64, u64), Vec<Nombre>> = HashMap::new();
    for (i, id) in v.iter().zip(ids) {
        if let Some(id) = id {
            g.entry(id).or_default().push(Nombre { i: *i, id });
        }
    }
    // Si todos los nombres de esa talla son del mismo archivo, ni siquiera se lee el principio.
    g.into_values()
        .filter(|x| x.len() < tallas[&c.archivos[x[0].i].bytes])
        .collect()
}

/// Los grupos de archivos con el mismo contenido, los que más ocupan primero.
fn iguales(c: &Cerradas, modo: Option<&ModoFondo>) -> Vec<(Vec<Nombre>, [u8; 32])> {
    let agrupa = |v: Vec<Vec<Nombre>>, hasta: u64| {
        let h = en_paralelo(&v, modo, |x| huella(&c.ruta(x[0].i), x[0].id, hasta));
        let mut g: HashMap<(u64, [u8; 32]), Vec<Vec<Nombre>>> = HashMap::new();
        for (x, h) in v.into_iter().zip(h) {
            if let Some(h) = h {
                g.entry((c.archivos[x[0].i].bytes, h)).or_default().push(x);
            }
        }
        g.retain(|_, v| v.len() > 1);
        g
    };
    let primero = agrupa(por_archivo(c, modo), PRINCIPIO);
    let (enteros, largos): (Vec<_>, Vec<_>) =
        primero.into_iter().partition(|((b, _), _)| *b <= PRINCIPIO);
    let largos = agrupa(largos.into_iter().flat_map(|x| x.1).collect(), u64::MAX);
    let mut g: Vec<_> = enteros
        .into_iter()
        .chain(largos)
        .map(|((_, h), v)| {
            let mut v: Vec<_> = v.into_iter().flatten().collect();
            v.sort_unstable_by_key(|n| n.i);
            (v, h)
        })
        .collect();
    g.sort_unstable_by_key(|(v, _)| {
        std::cmp::Reverse((c.archivos[v[0].i].bytes * v.len() as u64, v[0].i))
    });
    g
}

struct Ficha {
    i: usize,
    ruta: PathBuf,
    id: (u64, u64),
    nombres: u64,
    ocupa: u64,
    /// Era de sólo lectura antes de tocar nada.
    fijo: bool,
}

impl Ficha {
    /// Nada si ha cambiado desde que se miró.
    fn de(c: &Cerradas, nombre: Nombre) -> Option<Self> {
        let i = nombre.i;
        let ruta = c.ruta(i);
        let m = fs::metadata(&ruta).ok()?;
        let a = &c.archivos[i];
        if m.len() != a.bytes || m.modified().ok()? != a.escrito {
            return None;
        }
        let (id, nombres) = identidad(&ruta).ok()?;
        // También puede cambiar un nombre que no se leyó.
        if id != nombre.id {
            return None;
        }
        Some(Self {
            i,
            id,
            nombres,
            ocupa: ocupa(&ruta, &m),
            fijo: m.permissions().readonly(),
            ruta,
        })
    }

    /// Abierto, si es todavía el mismo archivo, tal cual, y nadie lo tiene para escribir. En Windows, nadie puede escribir en
    /// él hasta que se suelte.
    fn quieto(&self, a: &Archivo) -> Option<File> {
        let f = abre_quieto(&self.ruta).ok()?;
        let m = f.metadata().ok()?;
        let suyo = m.len() == a.bytes && m.modified().ok()? == a.escrito;
        (suyo
            && identidad_abierta(&f).ok()?.0 == self.id
            && identidad(&self.ruta).ok()?.0 == self.id)
            .then_some(f)
    }
}

/// Lo abre para leer, y falla si otro lo tiene abierto para escribir.
#[cfg(windows)]
fn abre_quieto(p: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ};
    let ajeno = FILE_SHARE_READ | FILE_SHARE_DELETE;
    File::options().read(true).share_mode(ajeno).open(p)
}

#[cfg(not(windows))]
fn abre_quieto(p: &Path) -> io::Result<File> {
    File::open(p)
}

/// (unidad, número de archivo) y cuántos nombres tiene.
fn identidad(p: &Path) -> io::Result<((u64, u64), u64)> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        identidad_abierta(&File::options().access_mode(0).open(p)?)
    }
    #[cfg(not(windows))]
    {
        Ok(identidad_unix(&fs::metadata(p)?))
    }
}

#[cfg(windows)]
fn identidad_abierta(f: &File) -> io::Result<((u64, u64), u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    // SAFETY: el identificador vive hasta el final y la estructura es nuestra.
    let i = unsafe {
        let mut i: BY_HANDLE_FILE_INFORMATION = std::mem::zeroed();
        if GetFileInformationByHandle(f.as_raw_handle(), &mut i) == 0 {
            return Err(io::Error::last_os_error());
        }
        i
    };
    let n = u64::from(i.nFileIndexHigh) << 32 | u64::from(i.nFileIndexLow);
    Ok((
        (u64::from(i.dwVolumeSerialNumber), n),
        u64::from(i.nNumberOfLinks),
    ))
}

#[cfg(not(windows))]
fn identidad_abierta(f: &File) -> io::Result<((u64, u64), u64)> {
    Ok(identidad_unix(&f.metadata()?))
}

#[cfg(not(windows))]
fn identidad_unix(m: &fs::Metadata) -> ((u64, u64), u64) {
    use std::os::unix::fs::MetadataExt;
    ((m.dev(), m.ino()), m.nlink())
}

fn solo_lectura(p: &Path, si: bool) -> io::Result<()> {
    let mut x = fs::metadata(p)?.permissions();
    if x.readonly() != si {
        #[allow(clippy::permissions_set_readonly_false)]
        x.set_readonly(si);
        fs::set_permissions(p, x)?;
    }
    Ok(())
}

/// Windows no siempre borra lo de sólo lectura sin quitárselo antes. Al que tiene más nombres no se le quita: el permiso es del
/// archivo, y los demás se quedarían sin él.
fn borra(p: &Path) -> io::Result<()> {
    fs::remove_file(p).or_else(|e| {
        let (_, nombres) = identidad(p)?;
        if nombres > 1 {
            return Err(e);
        }
        solo_lectura(p, false)?;
        fs::remove_file(p)
    })
}

/// `x` pasa a ser otro nombre de `bueno`. El cambio es de una vez: si falla, todo sigue como estaba. `quietos` los abre justo
/// antes, y no da nada si desde que se compararon se guardó algo en cualquiera de los dos. Lo que da no se suelta hasta que
/// el nombre ha cambiado.
fn une<T>(bueno: &Path, x: &Path, quietos: impl FnOnce() -> Option<T>) -> io::Result<()> {
    let fijo = |p: &Path| fs::metadata(p).map(|m| m.permissions().readonly());
    let (bueno_fijo, x_fijo) = (fijo(bueno)?, fijo(x)?);
    let nuevo = x.with_file_name(NUEVO);
    if nuevo.exists() {
        borra(&nuevo)?;
    }
    fs::hard_link(bueno, &nuevo)?;
    solo_lectura(x, false)
        .and_then(|()| {
            let _abiertos = quietos().ok_or_else(|| error("ha cambiado mientras se miraba"))?;
            fs::rename(&nuevo, x)
        })
        .inspect_err(|_| {
            let _ = borra(&nuevo);
            let _ = solo_lectura(bueno, bueno_fijo);
            let _ = solo_lectura(x, x_fijo);
        })
}

#[cfg(windows)]
fn pon_fecha(dir: &Path, t: SystemTime) -> io::Result<()> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_WRITE_ATTRIBUTES,
    };
    File::options()
        .access_mode(FILE_WRITE_ATTRIBUTES)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(dir)?
        .set_modified(t)
}

#[cfg(not(windows))]
fn pon_fecha(dir: &Path, t: SystemTime) -> io::Result<()> {
    File::open(dir)?.set_modified(t)
}

/// Busca los repetidos de las carpetas cerradas y, `de_verdad`, los une.
pub fn unir(
    r: &Reglas,
    regla: &Regla,
    ahora: SystemTime,
    de_verdad: bool,
    modo: Option<&ModoFondo>,
) -> io::Result<Union> {
    modo.map(ModoFondo::aplicar);
    let limite = ahora - Duration::from_secs(regla.sin_tocar_d * 86_400);
    let mut c = Cerradas::default();
    for d in &regla.donde {
        // La propia raíz también puede ser un enlace o la carpeta de Git.
        if !fs::symlink_metadata(d).is_ok_and(|m| m.is_dir()) {
            continue;
        }
        if d.ends_with(".git") {
            c.lote(d.clone(), limite, &regla.salvo);
            continue;
        }
        for e in fs::read_dir(d).into_iter().flatten().flatten() {
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                c.lote(e.path(), limite, &regla.salvo);
            }
        }
    }
    if de_verdad {
        c.restos.iter().for_each(|p| drop(borra(p)));
    }
    let mut u = Union {
        utc_ms: ahora_ms(),
        lotes: c.lotes,
        mirados: c.mirados,
        ..Union::default()
    };
    let mut libro = None;
    for (grupo, h) in iguales(&c, modo) {
        if let Some(m) = modo {
            m.esperar_si_pausa();
        }
        let cuantos = grupo.len();
        let mut v: Vec<_> = grupo.into_iter().filter_map(|n| Ficha::de(&c, n)).collect();
        u.se_quedan += (cuantos - v.len()) as u64;
        // Se queda el que menos ocupa (Windows ya lo tiene comprimido) y, a igualdad, el más viejo.
        v.sort_by_key(|f| (f.ocupa, c.archivos[f.i].escrito));
        let mut aqui: HashMap<(u64, u64), u64> = HashMap::new();
        for f in &v {
            *aqui.entry(f.id).or_default() += 1;
        }
        // El permiso es del archivo, no del nombre. Uno con otro nombre donde no se mira se queda como está: unirlo no libera
        // nada, y le cambiaría el permiso al otro
        let todos = v.len();
        v.retain(|f| f.nombres == aqui[&f.id]);
        u.se_quedan += (todos - v.len()) as u64;
        let mut bueno = 0;
        let mut nombres = v.first().map_or(0, |f| f.nombres);
        for k in 1..v.len() {
            if v[k].id == v[bueno].id {
                continue;
            }
            if nombres >= NOMBRES {
                // No le caben más nombres: el siguiente empieza otro.
                bueno = k;
                nombres = v[k].nombres;
                continue;
            }
            let (x, b) = (&v[k], &v[bueno]);
            let a = &c.archivos[x.i];
            if de_verdad {
                let linea = json!({
                    "archivo": x.ruta.display().to_string(), "igual_que": b.ruta.display().to_string(),
                    "bytes": a.bytes, "ocupaba": x.ocupa, "sha256": &hex(&h)[..32],
                    "escrito_utc_ms": en_ms(a.escrito),
                    "creado_utc_ms": fs::metadata(&x.ruta).and_then(|m| m.created()).map_or(0, en_ms),
                });
                // Sin línea en el libro no se une.
                if libro.is_none() {
                    let p = r.carpeta.join(format!("UNIDOS_{:013}.jsonl.zst", u.utc_ms));
                    libro = Some(zstd::Encoder::new(File::create(p)?, 9)?);
                }
                let l = libro.as_mut().expect("recién puesto");
                writeln!(l, "{linea}")?;
                let quietos = || Some((b.quieto(&c.archivos[b.i])?, x.quieto(a)?));
                if let Err(e) = une(&b.ruta, &x.ruta, quietos) {
                    writeln!(l, "{}", json!({"no": e.to_string()}))?;
                    let _ = solo_lectura(&x.ruta, x.fijo);
                    u.se_quedan += 1;
                    continue;
                }
                let _ = solo_lectura(&b.ruta, true);
                // Que unir no haga parecer reciente una carpeta que no lo es.
                let (dir, fecha) = &c.carpetas[a.carpeta as usize];
                let _ = pon_fecha(dir, *fecha);
                // Si se corta la luz, que falten pocas líneas.
                if u.archivos.is_multiple_of(2000) {
                    l.flush()?;
                }
            }
            nombres += 1;
            u.archivos += 1;
            // Un contenido con más nombres en otro sitio no se libera.
            if x.nombres == aqui[&x.id] {
                aqui.insert(x.id, u64::MAX);
                u.bytes += x.ocupa;
                let raiz = regla.donde.iter().find(|d| x.ruta.starts_with(d));
                *u.por_raiz
                    .entry(raiz.map_or_else(String::new, |d| clave(d)))
                    .or_default() += x.ocupa;
            }
        }
    }
    if let Some(l) = libro {
        l.finish()?.sync_all()?;
    }
    Ok(u)
}

fn en_ms(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

impl Union {
    pub fn json(&self) -> Value {
        json!({"utc_ms": self.utc_ms, "carpetas": self.lotes, "archivos": self.archivos,
               "bytes": self.bytes, "se_quedan": self.se_quedan})
    }
}

#[cfg(test)]
#[path = "repetidos_pruebas.rs"]
mod pruebas;
