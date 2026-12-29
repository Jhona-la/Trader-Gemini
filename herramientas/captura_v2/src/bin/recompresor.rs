//! Recompresor TGLL0001 -> TGLL0002 y gzip JSONL -> TGLL0002 (decision D121):
//! tercer binario del paquete captura_v2. Proceso aparte que NO toca la
//! captura y NO borra nada, salvo que vigilar lleve --retirar <libro>: entonces
//! quita el TGLL0001 de las horas viejas cuyo TGLL0002 ya lo rehace byte a byte
//! y lo anota en ese libro de borrado (D120; los pasos, en src/retiro.rs). El
//! .jsonl.gz no lo borra nunca.
//!
//! Protocolo V3 (D120) para cada archivo que produce, en este orden:
//!   1) el TGLL0002 se escribe en un temporal y se cierra con sync_all;
//!   2) se VUELVE A LEER DESDE DISCO y se decodifica entero; en recomprimir, esa
//!      misma pasada rehace el TGLL0001 y deja en el manifiesto su huella,
//!      tamaño y receta (retorno_tgll1_sha256, retorno_tgll1_bytes y retorno_tgll1_receta);
//!   3) el SHA256, los bytes y las lineas de lo decodificado deben ser iguales
//!      a los del recode.json de la hora (recomprimir) o a los calculados en
//!      la misma pasada de descompresion (desde-gz);
//!   4) el SHA256 del archivo comprimido queda anotado en el manifiesto;
//!   5) solo entonces el temporal se renombra al nombre final y el manifiesto
//!      se publica tambien con temporal y rename propios.
//!
//! Recuperacion (H1, hallazgo bloqueante de la N1): si el proceso muere entre
//! el rename del final y el manifiesto, queda un .tgll2 (o una salida de
//! desde-gz) SIN su .json y la hora quedaria bloqueada para siempre ("ya
//! existe"). En recomprimir y en desde-gz, un final existente sin manifiesto
//! se decodifica ENTERO desde disco y se compara con la referencia (el
//! recode.json de la hora o la pasada del gz): solo si SHA256, bytes y lineas
//! coinciden se publica el manifiesto con "recuperado": true y se devuelve
//! ok; si no coinciden, error SIN tocar el archivo (lo decide el integrador
//! con el libro). Un final existente CON su manifiesto da "ya existe": nunca
//! se sobreescribe un final existente.
//!
//! Subcomandos:
//!   recompresor recomprimir <hora.tgll>
//!   recompresor desde-gz <archivo.jsonl.gz> <salida.tgll2>
//!   recompresor vigilar <raiz> [--una-pasada] [--registro <archivo>]
//!                       [--frescura-s <segundos>]
//!                       [--retirar <libro> [--conserva-h <horas>]
//!                                          [--modelo4-h <horas>]]
//!   recompresor restaurar <hora.tgll2> <salida.tgll>
//!
//! Semantica de desde-gz (H3): "identical": true en el manifiesto significa
//! "identico a lo legible del gzip": lo escrito paso la verificacion V3
//! completa contra el contenido que el descompresor entrego. "gzip_completo"
//! dice si hubo corte: false cuando el gzip estaba truncado o corrupto (y
//! entonces gzip_bytes_legibles es el prefijo conservado y gzip_error el
//! error del descompresor).
//!
//! vigilar (H4 y H5): --registro <archivo> anade (append) una linea JSON por
//! hora procesada (el manifiesto o el error), para correr oculto sin consola.
//! --frescura-s <n> ajusta la guarda de frescura (por defecto 600 s: una hora
//! sellada hace menos de eso se deja para pasadas siguientes, porque la
//! captura puede seguir trabajando en la corrida). --retirar <libro> quita los
//! TGLL0001 que ya sobran, primero esos porque liberan sitio sin escribir nada, y
//! --conserva-h <n> deja los de las ultimas n horas (por defecto 72).
//! --modelo4-h <n> guarda con el modelo 4 las horas que terminaron hace n o mas:
//! las nuevas salen ya asi y, cuando no queda otra cosa que hacer, pasa una a una
//! las que ya solo quedan en TGLL0002 (src/estrecha.rs). Solo corre un vigilar
//! por raiz: si ya hay otro, este sale con codigo 0.
//!
//! restaurar escribe en otra ruta el mismo TGLL0001, bit a bit, de una hora a la
//! que ya se le quito.
//!
//! Codigos de salida: 0 ok, 1 verificacion fallida (borra SOLO su temporal),
//! 2 uso (argumentos mal dados, incluida la salida que no termina en .tgll2
//! de desde-gz, H2). Sin unsafe salvo la llamada documentada a
//! SetPriorityClass (Windows, via windows-sys, que ya esta en el paquete) y
//! sin unwrap/expect sobre datos.

// Decodificador TGLL0001 del paquete, SIN copiarlo: vive en src/codec.rs junto
// a este binario (src/bin/). encode solo lo usan las pruebas de este archivo;
// en produccion el TGLL0001 lo escribe la captura, de ahi el allow(dead_code).
#[macro_use]
#[path = "../sin_ventana.rs"]
mod sin_ventana;
#[path = "../codec.rs"]
#[allow(dead_code)]
mod codec;

// Codec TGLL0002 r2b (tgll2.rs + rc.rs del r2b) en src/. El propio tgll2.rs
// trae rc.rs con #[path = "rc.rs"], que resuelve junto a el en src/.
#[path = "../tgll2.rs"]
mod tgll2;

#[path = "../retiro.rs"]
mod retiro;

#[path = "../estrecha.rs"]
mod estrecha;

// El binario solo usa parte del modulo comun (y en Linux nada de Windows).
#[allow(dead_code, unused_imports)]
#[path = "../modo_fondo.rs"]
mod modo_fondo;

use flate2::read::MultiGzDecoder;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

// ---------- Constantes con nombre y motivo ----------

/// Frescura por defecto de vigilar (H5: --frescura-s la ajusta): una hora
/// sellada hace menos de esto se considera recien escrita y se deja para
/// pasadas siguientes: la captura puede seguir trabajando en la corrida.
const FRESCURA: Duration = Duration::from_secs(600);
/// Espera entre pasadas del vigilante (D121: bucle que espera horas nuevas).
const PASADA: Duration = Duration::from_secs(60);
/// Reintento de una hora que fallo: 10 min despues, para no girar en caliente.
const REINTENTO: Duration = Duration::from_secs(600);
/// Intentos por hora y proceso antes de dejarla suspendida hasta reiniciar.
const MAX_INTENTOS: u32 = 3;
/// TGLL0001 que --retirar deja sin tocar por defecto: los de los tres ultimos
/// dias, que son los que mas se leen.
const CONSERVA: Duration = Duration::from_secs(72 * 3600);
/// Lo que dura una hora de captura: el nombre lleva su principio, no su final.
const HORA: Duration = Duration::from_secs(3600);

// ---------- Utilidades ----------

fn err(m: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m)
}

/// Error de USO (H2): main lo traduce a codigo de salida 2, distinto del 1 de
/// fallo operativo o de verificacion. Se distingue por ErrorKind::InvalidInput
/// (err usa InvalidData).
fn err_uso(m: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, m)
}

/// Codigo de salida de main para un error (H2): 2 si es de uso
/// (ErrorKind::InvalidInput, como la salida sin .tgll2 de desde-gz), 1 si es
/// operativo o de verificacion (InvalidData y el resto).
fn codigo_de_salida(e: &io::Error) -> i32 {
    if e.kind() == io::ErrorKind::InvalidInput {
        2
    } else {
        1
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

/// SHA256 del contenido de un archivo, leido a trozos grandes.
fn sha_archivo(p: &Path) -> io::Result<String> {
    let mut f = BufReader::with_capacity(1 << 22, std::fs::File::open(p)?);
    let mut h = Sha256::new();
    io::copy(&mut f, &mut h)?;
    Ok(hex(&h.finalize()))
}

/// Ruta con un sufijo pegado al nombre (X.tgll2 -> X.tgll2.tmp).
fn con_sufijo(ruta: &Path, sufijo: &str) -> PathBuf {
    let mut s = ruta.as_os_str().to_os_string();
    s.push(sufijo);
    PathBuf::from(s)
}

// Los comandos directos y vigilar comparten el temporal de cada salida.
// El archivo queda en su sitio para que nadie bloquee otro archivo con el mismo nombre.
fn reservar_salida(salida: &Path) -> io::Result<std::fs::File> {
    let archivo = std::fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(con_sufijo(salida, ".lock"))?;
    match archivo.try_lock() {
        Ok(()) => Ok(archivo),
        Err(std::fs::TryLockError::WouldBlock) => Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            format!("salida ocupada: {}", salida.display()),
        )),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

// ---------- Sumidero que deja huella ----------

/// Sumidero que calcula SHA256, cuenta bytes y cuenta lineas (LF, mas una
/// si el ultimo byte no es LF) de todo lo que recibe. Sirve para verificar
/// DESDE DISCO lo que decodifica tgll2 contra lo esperado.
struct Huella {
    h: Sha256,
    bytes: u64,
    lf: u64,
    ultimo: u8,
}

impl Huella {
    fn nuevo() -> Self {
        Self {
            h: Sha256::new(),
            bytes: 0,
            lf: 0,
            ultimo: b'\n',
        }
    }

    fn actualizar(&mut self, d: &[u8]) {
        self.h.update(d);
        self.bytes += d.len() as u64;
        self.lf += d.iter().filter(|&&b| b == b'\n').count() as u64;
        if let Some(&b) = d.last() {
            self.ultimo = b;
        }
    }

    fn hex(&self) -> String {
        hex(&self.h.clone().finalize())
    }

    /// Lineas totales: LF contados, y una mas si el flujo no termina en LF.
    fn lineas(&self) -> u64 {
        self.lf
            + if self.bytes > 0 && self.ultimo != b'\n' {
                1
            } else {
                0
            }
    }
}

impl Write for Huella {
    fn write(&mut self, d: &[u8]) -> io::Result<usize> {
        self.actualizar(d);
        Ok(d.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// ---------- Canal acotado entre decodificador y codificador ----------

/// Lector que recibe trozos por un canal: une el hilo que decodifica el
/// TGLL0001 (o el gzip) con el hilo que codifica el TGLL0002, sin escribir el
/// JSONL en disco. El canal es acotado (8 trozos de 4 MiB) para que el
/// productor no se adelante mas de ~32 MiB al codificador.
struct LectorCanal {
    rx: mpsc::Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
}

impl Read for LectorCanal {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        while self.pos == self.buf.len() {
            match self.rx.recv() {
                Ok(v) => {
                    self.buf = v;
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = out.len().min(self.buf.len() - self.pos);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Escritor que manda trozos de 4 MiB por el canal.
struct EscritorCanal {
    tx: mpsc::SyncSender<Vec<u8>>,
    buf: Vec<u8>,
}

impl Write for EscritorCanal {
    fn write(&mut self, d: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(d);
        if self.buf.len() >= 4 << 20 {
            self.flush()?;
        }
        Ok(d.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            let v = std::mem::take(&mut self.buf);
            self.tx
                .send(v)
                .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "canal cerrado"))?;
        }
        Ok(())
    }
}

impl Drop for EscritorCanal {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

// ---------- Manifiesto ----------

/// Publica el manifiesto como el resto del paquete: primero el .json.tmp con
/// sync_all, luego rename al nombre final. Nunca queda un .json a medias.
fn escribir_manifiesto(ruta: &Path, man: &Value) -> io::Result<()> {
    let tmp = con_sufijo(ruta, ".tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        let texto =
            serde_json::to_string_pretty(man).map_err(|e| io::Error::other(e.to_string()))?;
        f.write_all(texto.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, ruta)
}

// ---------- recomprimir: TGLL0001 -> TGLL0002 ----------

/// Reportes y tiempos de una codificacion verificada.
struct Verificado {
    rep_enc: tgll2::Report,
    rep_dec: codec::Report,
    rep1: codec::Report,
    /// Bytes y SHA256 del TGLL0001 rehecho desde el temporal.
    vuelta: Huella,
    encode_s: f64,
    verify_s: f64,
}

/// Codifica el JSONL decodificado del TGLL0001 al TGLL0002 en `tmp` y aplica
/// el protocolo V3: sync_all, relectura desde disco y decodificacion entera, que
/// de paso rehace el TGLL0001 con su receta. Un hilo decodifica TGLL0001 y este
/// hilo codifica TGLL0002 (un solo hilo de codificacion, D121).
fn codificar_y_verificar_tgll2(
    tgll1: &Path,
    tmp: &Path,
    receta: codec::Params,
    (raw_sha, raw_bytes, rows): (&str, u64, u64),
    modelo: u8,
) -> io::Result<Verificado> {
    // 1. TGLL0001 -> canal acotado -> TGLL0002 temporal
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(8);
    let p1 = tgll1.to_path_buf();
    let hilo = thread::spawn(move || -> io::Result<codec::Report> {
        let f = std::fs::File::open(&p1)?;
        let mut w = EscritorCanal {
            tx,
            buf: Vec::with_capacity(4 << 20),
        };
        let r = codec::decode(f, &mut w)?;
        w.flush()?;
        Ok(r)
    });
    let t_enc = Instant::now();
    let rep_enc = {
        let f = std::fs::File::create(tmp)?;
        let mut out = BufWriter::with_capacity(1 << 22, f);
        let r = tgll2::encode_con(
            modelo,
            BufReader::with_capacity(
                1 << 22,
                LectorCanal {
                    rx,
                    buf: Vec::new(),
                    pos: 0,
                },
            ),
            &mut out,
        )?;
        let f = out.into_inner().map_err(|e| e.into_error())?;
        f.sync_all()?;
        r
    };
    let encode_s = t_enc.elapsed().as_secs_f64();
    let rep1 = hilo
        .join()
        .map_err(|_| err("hilo del decodificador TGLL0001".into()))??;
    if rep1.raw_sha256 != raw_sha || rep_enc.raw_sha256 != raw_sha {
        return Err(err(format!(
            "SHA del JSONL al codificar distinto del recode.json (decodificado {} vs codificado {})",
            rep1.raw_sha256, rep_enc.raw_sha256
        )));
    }
    // 2. Protocolo V3: VOLVER A LEER el temporal DESDE DISCO y decodificarlo
    // entero. Quien cuenta y firma lo decodificado es el codificador TGLL0001,
    // que lo recibe del canal; rehacer ya lo coteja con el informe del lector.
    let t_ver = Instant::now();
    let mut vuelta = Huella::nuevo();
    let rep_dec = retiro::rehacer(tmp, receta, &mut vuelta)?;
    if rep_dec.raw_sha256 != raw_sha || rep_dec.raw_bytes != raw_bytes || rep_dec.lines != rows {
        return Err(err(format!(
            "VERIFICACION FALLIDA: sha {} bytes {} lineas {}",
            rep_dec.raw_sha256, rep_dec.raw_bytes, rep_dec.lines
        )));
    }
    let verify_s = t_ver.elapsed().as_secs_f64();
    Ok(Verificado {
        rep_enc,
        rep_dec,
        rep1,
        vuelta,
        encode_s,
        verify_s,
    })
}

/// H1: decodifica ENTERO desde disco un TGLL0002 final que quedo sin
/// manifiesto (muerte entre el rename del final y el manifiesto) y lo compara
/// con la referencia: el recode.json de la hora en recomprimir, la pasada del
/// gz en desde-gz. Compara el SHA256, los bytes y las lineas de lo
/// decodificado, con el cruce del propio decodificador. Si no decodifica o no
/// coincide, error SIN tocar el archivo: lo decide el integrador con el
/// libro. Devuelve el reporte del decodificador y los segundos de la pasada.
fn decodificar_y_comparar(
    ruta: &Path,
    sha: &str,
    bytes: u64,
    lineas: u64,
) -> io::Result<(tgll2::Report, f64)> {
    let t = Instant::now();
    let mut hu = Huella::nuevo();
    let rep_dec = tgll2::decode(
        BufReader::with_capacity(1 << 22, std::fs::File::open(ruta)?),
        &mut hu,
    )
    .map_err(|e| {
        err(format!(
            "{} no decodifica desde disco ({}); no se toca",
            ruta.display(),
            e
        ))
    })?;
    let verify_s = t.elapsed().as_secs_f64();
    if hu.hex() != sha
        || hu.bytes != bytes
        || hu.lineas() != lineas
        || rep_dec.raw_sha256 != sha
        || rep_dec.raw_bytes != bytes
        || rep_dec.lines != lineas
    {
        return Err(err(format!(
            "{} no coincide con la referencia (sha {} bytes {} lineas {}); no se toca",
            ruta.display(),
            hu.hex(),
            hu.bytes,
            hu.lineas()
        )));
    }
    Ok((rep_dec, verify_s))
}

/// Subcomando recomprimir: pasa una hora sellada en TGLL0001 a TGLL0002
/// verificado, con su manifiesto .tgll2.json. Devuelve el manifiesto.
/// En caso de fallo borra SOLO el temporal propio. Un final ya existente con
/// su manifiesto da error ("ya existe"): nunca se sobreescribe; sin
/// manifiesto se recupera (H1) solo si pasa la comparacion desde disco.
fn recomprimir(tgll1: &Path, modelo: u8) -> io::Result<Value> {
    let nombre = tgll1
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| err("nombre de archivo no valido".into()))?
        .to_string();
    let base = nombre
        .strip_suffix(".tgll")
        .ok_or_else(|| err(format!("{nombre}: no termina en .tgll")))?
        .to_string();
    let dir = tgll1.parent().unwrap_or(Path::new(".")).to_path_buf();

    // El recode.json de la hora (lo escribe store::recode al sellar): es la
    // referencia de identidad del JSONL crudo y del propio TGLL0001.
    let recode_path = dir.join(format!("{base}.recode.json"));
    let rj: Value = serde_json::from_slice(&std::fs::read(&recode_path)?)
        .map_err(|e| err(format!("{}: {}", recode_path.display(), e)))?;
    let g = |k: &str| rj.get(k).cloned().unwrap_or(Value::Null);
    if g("identical") != Value::Bool(true) || g("format").as_str() != Some("TGLL0001") {
        return Err(err(format!(
            "{nombre}: recode.json sin identical=true o formato distinto"
        )));
    }
    let sha_tgll1 = sha_archivo(tgll1)?;
    if Some(sha_tgll1.as_str()) != g("sha256").as_str() {
        return Err(err(format!(
            "{nombre}: SHA256 del TGLL0001 {sha_tgll1} distinto del recode.json"
        )));
    }
    let raw_sha = g("raw_jsonl_sha256").as_str().unwrap_or("").to_string();
    let raw_bytes = g("raw_jsonl_bytes").as_u64().unwrap_or(u64::MAX);
    let rows = g("rows").as_u64().unwrap_or(u64::MAX);

    let tmp = dir.join(format!("{base}.tgll2.tmp"));
    let fin = dir.join(format!("{base}.tgll2"));
    let _reserva = reservar_salida(&fin)?;
    let mj = dir.join(format!("{base}.tgll2.json"));
    if fin.exists() {
        // H1: si el proceso murio entre el rename del final y el manifiesto,
        // el .tgll2 queda sin su .tgll2.json y la hora quedaria bloqueada para
        // siempre ("ya existe"). Si falta el manifiesto, se decodifica el
        // final ENTERO desde disco y, SOLO si SHA256, bytes y lineas coinciden
        // con la referencia del recode.json, se publica el manifiesto con
        // "recuperado": true. Si no coinciden, error SIN tocar el archivo: lo
        // decide el integrador con el libro. El final nunca se sobreescribe.
        if !mj.exists() {
            let (rep_dec, verify_s) = decodificar_y_comparar(&fin, &raw_sha, raw_bytes, rows)?;
            let sha2_arch = sha_archivo(&fin)?;
            let bytes2 = std::fs::metadata(&fin)?.len();
            let bytes1 = std::fs::metadata(tgll1)?.len();
            // Recuperado: no hubo temporal ni codificacion en esta corrida
            // (null), y el TGLL0001 no se redecodifica: la identidad del JSONL
            // la trae el recode.json (raw_jsonl_*), ya validado arriba.
            let man = json!({
                "schema": 1,
                "format": "TGLL0002",
                "modelo": tgll2::modelo_de(std::fs::File::open(&fin)?)?,
                "file": format!("{base}.tgll2"),
                "bytes": bytes2,
                "sha256": sha2_arch,
                "temporal": null,
                "renombrado_a": format!("{base}.tgll2"),
                "protocolo": "V3",
                "source_file": nombre,
                "source_format": "TGLL0001",
                "source_bytes": bytes1,
                "source_sha256": sha_tgll1,
                "tgll1_decoded_sha256": null,
                "raw_jsonl_sha256": raw_sha,
                "raw_jsonl_bytes": raw_bytes,
                "rows": rows,
                "decoded_rows": rep_dec.lines,
                "decoded_sha256": rep_dec.raw_sha256,
                "fallback_lines": rep_dec.fallback_lines,
                "verified_from_disk": true,
                "identical": true,
                "recuperado": true,
                "encode_s": null,
                "verify_s": verify_s,
                "ratio_vs_tgll1": bytes1 as f64 / bytes2.max(1) as f64,
            });
            escribir_manifiesto(&mj, &man)?;
            return Ok(man);
        }
        return Err(err(format!("ya existe {}", fin.display())));
    }

    let receta = retiro::receta(&rj)?;
    let resultado =
        codificar_y_verificar_tgll2(tgll1, &tmp, receta, (&raw_sha, raw_bytes, rows), modelo);
    let v = match resultado {
        Ok(v) => v,
        Err(e) => {
            // Codigo 1: se borra SOLO el temporal de esta corrida.
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };

    let sha2_arch = sha_archivo(&tmp)?;
    let bytes2 = std::fs::metadata(&tmp)?.len();
    let bytes1 = std::fs::metadata(tgll1)?.len();
    std::fs::rename(&tmp, &fin)?;
    let man = json!({
        "schema": 1,
        "format": "TGLL0002",
        "modelo": modelo,
        "file": format!("{base}.tgll2"),
        "bytes": bytes2,
        "sha256": sha2_arch,
        "temporal": format!("{base}.tgll2.tmp"),
        "renombrado_a": format!("{base}.tgll2"),
        "protocolo": "V3",
        "source_file": nombre,
        "source_format": "TGLL0001",
        "source_bytes": bytes1,
        "source_sha256": sha_tgll1,
        "tgll1_decoded_sha256": v.rep1.raw_sha256,
        "raw_jsonl_sha256": raw_sha,
        "raw_jsonl_bytes": raw_bytes,
        "rows": rows,
        "decoded_rows": v.rep_dec.lines,
        "decoded_sha256": v.rep_dec.raw_sha256,
        "retorno_tgll1_sha256": v.vuelta.hex(),
        "retorno_tgll1_bytes": v.vuelta.bytes,
        "retorno_tgll1_receta": retiro::receta_de_vuelta(receta),
        "fallback_lines": v.rep_enc.fallback_lines,
        "verified_from_disk": true,
        "identical": true,
        "encode_s": v.encode_s,
        "verify_s": v.verify_s,
        "ratio_vs_tgll1": bytes1 as f64 / bytes2.max(1) as f64,
    });
    escribir_manifiesto(&mj, &man)?;
    Ok(man)
}

// ---------- desde-gz: gzip JSONL -> TGLL0002 ----------

/// Lector que descomprime el gzip en flujo (MultiGzDecoder, tambien acepta
/// varios miembros) y va calculando en la MISMA pasada el SHA256, los bytes y
/// las lineas del contenido descomprimido, sin escribir el JSONL en disco.
/// Si el descompresor falla (gzip truncado o corrupto), el error se guarda y
/// se comporta como fin de archivo: se conserva todo lo legible y el
/// manifiesto queda con gzip_completo=false y los bytes legibles.
struct LectorGz {
    dec: MultiGzDecoder<BufReader<std::fs::File>>,
    hu: Huella,
    error: Option<io::Error>,
}

impl LectorGz {
    fn nuevo(gz: &Path) -> io::Result<Self> {
        let f = std::fs::File::open(gz)?;
        Ok(Self {
            dec: MultiGzDecoder::new(BufReader::with_capacity(1 << 22, f)),
            hu: Huella::nuevo(),
            error: None,
        })
    }

    /// true si el flujo termino limpio, sin ningun error del descompresor.
    fn completo(&self) -> bool {
        self.error.is_none()
    }
}

impl Read for LectorGz {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        match self.dec.read(out) {
            Ok(0) => Ok(0),
            Ok(n) => {
                self.hu.actualizar(&out[..n]);
                Ok(n)
            }
            Err(e) => {
                self.error = Some(e);
                Ok(0)
            }
        }
    }
}

/// Subcomando desde-gz: para las fuentes gzip viejas sin TGLL. Descomprime en
/// flujo, codifica TGLL0002 en un temporal, verifica DESDE DISCO contra el
/// SHA256, bytes y lineas calculados en la misma pasada y escribe el
/// manifiesto. Un gzip truncado entrega todo lo legible con
/// gzip_completo=false. En caso de fallo borra SOLO su temporal. La salida
/// debe terminar en .tgll2 (H2, codigo 2 si no). Un final existente sin su
/// manifiesto se recupera (H1) con la pasada del gz de referencia; con
/// manifiesto, "ya existe" sin sobreescribir.
fn desde_gz(gz: &Path, salida: &Path) -> io::Result<Value> {
    let nombre_gz = gz
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| err("nombre del gzip no valido".into()))?
        .to_string();
    let nombre_salida = salida
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| err("nombre de salida no valido".into()))?
        .to_string();
    // H2: la salida debe terminar en .tgll2; si no, error de USO, que main
    // traduce a codigo de salida 2 (distinto del 1 de verificacion).
    if !nombre_salida.ends_with(".tgll2") {
        return Err(err_uso(format!(
            "la salida debe terminar en .tgll2, recibido: {nombre_salida}"
        )));
    }
    let _reserva = reservar_salida(salida)?;
    let sha_gz = sha_archivo(gz)?;
    let bytes_gz = std::fs::metadata(gz)?.len();
    let mj = con_sufijo(salida, ".json");
    if salida.exists() {
        // H1: final sin manifiesto (muerte entre el rename del final y el
        // manifiesto). La referencia es la pasada del gz: se re-descomprime y
        // se mide; SOLO si el final decodificado desde disco coincide con ella
        // (SHA256, bytes y lineas) se publica el manifiesto con
        // "recuperado": true. Si no, error SIN tocar el archivo: lo decide el
        // integrador con el libro. El final nunca se sobreescribe.
        if !mj.exists() {
            let mut lector = LectorGz::nuevo(gz)?;
            let mut sumidero = [0u8; 1 << 16];
            while lector.read(&mut sumidero)? != 0 {}
            let crudo_sha = lector.hu.hex();
            let crudo_bytes = lector.hu.bytes;
            let crudo_lineas = lector.hu.lineas();
            let gzip_completo = lector.completo();
            let gzip_error = lector.error.as_ref().map(|e| e.to_string());
            let (rep_dec, verify_s) =
                decodificar_y_comparar(salida, &crudo_sha, crudo_bytes, crudo_lineas)?;
            let sha2_arch = sha_archivo(salida)?;
            let bytes2 = std::fs::metadata(salida)?.len();
            // Recuperado: sin temporal ni codificacion en esta corrida (null).
            // H3: identical = identico a lo legible del gzip; gzip_completo
            // dice si hubo corte (ver el README del binario, arriba).
            let man = json!({
                "schema": 1,
                "format": "TGLL0002",
                "file": nombre_salida,
                "bytes": bytes2,
                "sha256": sha2_arch,
                "temporal": null,
                "renombrado_a": nombre_salida,
                "protocolo": "V3",
                "source_file": nombre_gz,
                "source_format": "jsonl.gz",
                "source_bytes": bytes_gz,
                "source_sha256": sha_gz,
                "gzip_completo": gzip_completo,
                "gzip_bytes_legibles": crudo_bytes,
                "gzip_error": gzip_error,
                "raw_jsonl_sha256": crudo_sha,
                "raw_jsonl_bytes": crudo_bytes,
                "rows": crudo_lineas,
                "fallback_lines": rep_dec.fallback_lines,
                "verified_from_disk": true,
                "identical": true,
                "recuperado": true,
                "encode_s": null,
                "verify_s": verify_s,
                "ratio_vs_gz": bytes_gz as f64 / bytes2.max(1) as f64,
            });
            escribir_manifiesto(&mj, &man)?;
            return Ok(man);
        }
        return Err(err(format!("ya existe {}", salida.display())));
    }
    let tmp = con_sufijo(salida, ".tmp");

    let resultado = {
        let mut lector = LectorGz::nuevo(gz)?;
        let t_enc = Instant::now();
        let rep_enc = {
            let f = std::fs::File::create(&tmp)?;
            let mut out = BufWriter::with_capacity(1 << 22, f);
            let r = tgll2::encode(BufReader::with_capacity(1 << 22, &mut lector), &mut out)?;
            let f = out.into_inner().map_err(|e| e.into_error())?;
            f.sync_all()?;
            r
        };
        let encode_s = t_enc.elapsed().as_secs_f64();
        // Huella del crudo descomprimido calculada en la misma pasada.
        let crudo_sha = lector.hu.hex();
        let crudo_bytes = lector.hu.bytes;
        let crudo_lineas = lector.hu.lineas();
        let gzip_completo = lector.completo();
        let gzip_error = lector.error.as_ref().map(|e| e.to_string());
        // Protocolo V3: VOLVER A LEER el temporal DESDE DISCO y decodificarlo entero.
        let t_ver = Instant::now();
        let mut hu = Huella::nuevo();
        let rep_dec = tgll2::decode(
            BufReader::with_capacity(1 << 22, std::fs::File::open(&tmp)?),
            &mut hu,
        )?;
        let verify_s = t_ver.elapsed().as_secs_f64();
        if hu.hex() != crudo_sha
            || hu.bytes != crudo_bytes
            || hu.lineas() != crudo_lineas
            || rep_enc.raw_sha256 != crudo_sha
            || rep_enc.raw_bytes != crudo_bytes
            || rep_enc.lines != crudo_lineas
            || rep_dec.raw_sha256 != crudo_sha
            || rep_dec.raw_bytes != crudo_bytes
            || rep_dec.lines != crudo_lineas
        {
            Err(err(format!(
                "VERIFICACION FALLIDA: sha {} bytes {} lineas {}",
                hu.hex(),
                hu.bytes,
                hu.lineas()
            )))
        } else {
            Ok((
                rep_enc,
                encode_s,
                verify_s,
                crudo_sha,
                crudo_bytes,
                crudo_lineas,
                gzip_completo,
                gzip_error,
            ))
        }
    };

    let (
        rep_enc,
        encode_s,
        verify_s,
        crudo_sha,
        crudo_bytes,
        crudo_lineas,
        gzip_completo,
        gzip_error,
    ) = match resultado {
        Ok(t) => t,
        Err(e) => {
            // Codigo 1: se borra SOLO el temporal de esta corrida.
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };

    let sha2_arch = sha_archivo(&tmp)?;
    let bytes2 = std::fs::metadata(&tmp)?.len();
    std::fs::rename(&tmp, salida)?;
    // H3: identical=true significa "identico a lo legible del gzip": lo
    // escrito paso la verificacion V3 completa contra lo que el descompresor
    // entrego. gzip_completo dice si hubo corte: false si el gzip estaba
    // truncado o corrupto (gzip_bytes_legibles es el prefijo conservado y
    // gzip_error el error del descompresor). Ver el README del binario.
    let man = json!({
        "schema": 1,
        "format": "TGLL0002",
        "file": nombre_salida,
        "bytes": bytes2,
        "sha256": sha2_arch,
        "temporal": format!("{nombre_salida}.tmp"),
        "renombrado_a": nombre_salida,
        "protocolo": "V3",
        "source_file": nombre_gz,
        "source_format": "jsonl.gz",
        "source_bytes": bytes_gz,
        "source_sha256": sha_gz,
        "gzip_completo": gzip_completo,
        "gzip_bytes_legibles": crudo_bytes,
        "gzip_error": gzip_error,
        "raw_jsonl_sha256": crudo_sha,
        "raw_jsonl_bytes": crudo_bytes,
        "rows": crudo_lineas,
        "fallback_lines": rep_enc.fallback_lines,
        "verified_from_disk": true,
        "identical": true,
        "encode_s": encode_s,
        "verify_s": verify_s,
        "ratio_vs_gz": bytes_gz as f64 / bytes2.max(1) as f64,
    });
    escribir_manifiesto(&mj, &man)?;
    Ok(man)
}

// ---------- vigilar: cola de horas selladas, de la mas vieja a la mas nueva ----------

/// Extensiones que identifican los archivos de una hora (nombres de la
/// captura: hour-{utc_ms}-{seq}). El orden importa: los sufijos largos primero.
/// Los temporales propios (.tgll2.tmp, .tgll2.json.tmp) no estan y se ignoran.
const SUFIJOS: &[&str] = &[
    ".manifest.json",
    ".recode.json",
    ".tgll2.json",
    ".jsonl.gz.partial",
    ".tgll.partial",
    ".jsonl.gz",
    ".tgll2",
    ".tgll",
];

/// Base de hora de un nombre de archivo si termina en un sufijo conocido.
fn base_de(nombre: &str) -> Option<&str> {
    SUFIJOS.iter().find_map(|suf| nombre.strip_suffix(suf))
}

/// Clave de orden de una hora: "hour-{utc_ms}-{seq}" -> (utc_ms, seq). Si el
/// nombre no parsea, va detras de todas las que si (no debe ocurrir: main.rs
/// de la captura siempre escribe hour-<numero>-<4 digitos>).
fn clave_de(nombre: &str) -> (u8, u64, u32) {
    let parsed = nombre
        .strip_prefix("hour-")
        .and_then(|resto| resto.rsplit_once('-'))
        .and_then(|(ms, seq)| match (ms.parse::<u64>(), seq.parse::<u32>()) {
            (Ok(ms), Ok(seq)) => Some((ms, seq)),
            _ => None,
        });
    match parsed {
        Some((ms, seq)) => (0, ms, seq),
        None => (1, 0, 0),
    }
}

/// Estado de una hora segun los archivos que tiene.
struct EstadoHora {
    tiene_tgll: bool,
    tiene_parcial: bool,
    /// None: sin .recode.json (o ilegible). Some(true): identical=true.
    recode_identico: Option<bool>,
    tiene_tgll2_json: bool,
    mtime_tgll: Option<SystemTime>,
    mtime_recode: Option<SystemTime>,
    clave: (u8, u64, u32),
}

/// Una hora sellada que aun tiene su TGLL0001.
struct Hora {
    dir: PathBuf,
    nombre: String,
    tgll: PathBuf,
    clave: (u8, u64, u32),
    /// Ya tiene su TGLL0002 con manifiesto: no hay que recomprimirla.
    gemelo: bool,
}

impl Hora {
    fn clave_fallo(&self) -> String {
        format!("{}|{}", self.dir.display(), self.nombre)
    }
}

/// identical=true del recode.json; None si no se puede leer o parsear.
fn recode_identico(ruta: &Path) -> Option<bool> {
    let b = std::fs::read(ruta).ok()?;
    let v: Value = serde_json::from_slice(&b).ok()?;
    Some(v.get("identical") == Some(&Value::Bool(true)))
}

/// true si alguno de los tiempos dados esta a menos de `max` de ahora (o es
/// futuro por reloj torcido): la hora se considera recien escrita.
fn modificado_hace_menos_de(tiempos: [Option<SystemTime>; 2], max: Duration) -> bool {
    tiempos
        .into_iter()
        .flatten()
        .any(|t| match SystemTime::now().duration_since(t) {
            Ok(d) => d < max,
            Err(_) => true,
        })
}

/// Busca en `raiz` las horas candidatas: hour-*.tgll con .recode.json
/// identical=true, de la mas vieja a la mas nueva, y anota cuales tienen ya su
/// .tgll2.json. Salta la hora mas reciente de cada corrida viva (la que tiene
/// .partial o no tiene recode.json) y las modificadas hace menos de `frescura`
/// (H5: la fija quien llama; FRESCURA es el defecto de 600 s).
fn horas_candidatas(raiz: &Path, frescura: Duration) -> io::Result<Vec<Hora>> {
    let mut horas: Vec<Hora> = Vec::new();
    for corrida in std::fs::read_dir(raiz)?.flatten() {
        let ruta = corrida.path();
        if !corrida.metadata().map(|m| m.is_dir()).unwrap_or(false) {
            continue;
        }
        let mut estados: HashMap<String, EstadoHora> = HashMap::new();
        for f in std::fs::read_dir(&ruta)?.flatten() {
            let nombre = f.file_name().to_string_lossy().to_string();
            let Some(base) = base_de(&nombre) else {
                continue;
            };
            if !base.starts_with("hour-") {
                continue;
            }
            let est = estados.entry(base.to_string()).or_insert(EstadoHora {
                tiene_tgll: false,
                tiene_parcial: false,
                recode_identico: None,
                tiene_tgll2_json: false,
                mtime_tgll: None,
                mtime_recode: None,
                clave: clave_de(base),
            });
            if nombre.ends_with(".tgll") {
                est.tiene_tgll = true;
                est.mtime_tgll = f.metadata().and_then(|m| m.modified()).ok();
            } else if nombre.ends_with(".tgll2.json") {
                est.tiene_tgll2_json = true;
            } else if nombre.ends_with(".recode.json") {
                est.recode_identico = recode_identico(&ruta.join(&nombre));
                est.mtime_recode = f.metadata().and_then(|m| m.modified()).ok();
            } else if nombre.ends_with(".partial") {
                est.tiene_parcial = true;
            }
        }
        if estados.is_empty() {
            continue;
        }
        // La hora mas reciente decide si la corrida esta viva: tiene .partial
        // o aun no tiene recode.json (la captura sigue trabajando en ella).
        let mas_reciente = estados
            .iter()
            .max_by(|(n1, e1), (n2, e2)| (e1.clave, n1).cmp(&(e2.clave, n2)))
            .map(|(n, _)| n.clone());
        let viva = match &mas_reciente {
            Some(n) => estados[n].tiene_parcial || estados[n].recode_identico.is_none(),
            None => false,
        };
        for (base, e) in &estados {
            // La edad del .tgll manda; si no se pudo leer, se trata de fresca.
            let edad_desconocida = e.tiene_tgll && e.mtime_tgll.is_none();
            let fresca = edad_desconocida
                || modificado_hace_menos_de([e.mtime_tgll, e.mtime_recode], frescura);
            let es_mas_reciente = mas_reciente.as_deref() == Some(base.as_str());
            let candidata = e.tiene_tgll
                && e.recode_identico == Some(true)
                && !(viva && es_mas_reciente)
                && !fresca;
            if candidata {
                horas.push(Hora {
                    dir: ruta.clone(),
                    nombre: base.clone(),
                    tgll: ruta.join(format!("{base}.tgll")),
                    clave: e.clave,
                    gemelo: e.tiene_tgll2_json,
                });
            }
        }
    }
    horas.sort_by(|a, b| (a.clave, &a.nombre).cmp(&(b.clave, &b.nombre)));
    Ok(horas)
}

/// Estado de una hora que fallo en vigilar.
struct Fallo {
    intentos: u32,
    /// None: suspendida tras MAX_INTENTOS hasta reiniciar el proceso.
    proximo: Option<Instant>,
}

/// H4: linea JSON de registro de una hora procesada por vigilar: el
/// manifiesto si salio bien, el error si fallo. Una linea por hora
/// procesada, para correr oculto sin consola.
fn linea_registro(h: &Hora, resultado: &io::Result<Value>) -> Value {
    match resultado {
        Ok(man) => json!({
            "hora": h.nombre,
            "tgll": h.tgll.display().to_string(),
            "ok": true,
            "manifiesto": man,
        }),
        Err(e) => json!({
            "hora": h.nombre,
            "tgll": h.tgll.display().to_string(),
            "ok": false,
            "error": e.to_string(),
        }),
    }
}

/// H4: anade (append) una linea JSON al archivo de registro de vigilar. Crea
/// el archivo si no existe y asienta cada linea con sync_all. Si el registro
/// no se puede escribir, el error se propaga: corriendo oculto nadie veria un
/// aviso, mejor parar (fail-closed) y que quien lanzo lo revise.
fn agregar_a_registro(ruta: &Path, linea: &Value) -> io::Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(ruta)?;
    let texto = serde_json::to_string(linea).map_err(|e| io::Error::other(e.to_string()))?;
    writeln!(f, "{texto}")?;
    f.sync_all()
}

/// Lo que pide --retirar: en que libro se anota, cuanto se conserva y con que
/// modelo se guarda lo viejo.
struct Retiro {
    libro: PathBuf,
    conserva: Duration,
    /// Desde que edad se guarda con el modelo 4; None: nunca.
    modelo4: Option<Duration>,
}

impl Retiro {
    fn toca(&self, h: &Hora) -> bool {
        termino_hace(h.clave, self.conserva)
    }
}

/// true si la hora de esa clave termino hace `edad` o mas. Un nombre del que no
/// se lee la hora no es viejo nunca.
fn termino_hace((sin_hora, ms, _): (u8, u64, u32), edad: Duration) -> bool {
    let fin = UNIX_EPOCH + Duration::from_millis(ms) + HORA;
    sin_hora == 0
        && SystemTime::now()
            .duration_since(fin)
            .is_ok_and(|hace| hace >= edad)
}

/// Lo que le falta a una hora: recomprimirla si no tiene gemelo y, si --retirar
/// lo pide y ya es vieja, quitar su TGLL0001. Devuelve lo hecho.
fn trabajar(h: &Hora, retiro: Option<&Retiro>) -> io::Result<Value> {
    let mut hecho = if h.gemelo {
        json!({})
    } else {
        eprintln!("recomprimir {}", h.tgll.display());
        let edad = retiro.and_then(|r| r.modelo4);
        let modelo = match edad.is_some_and(|e| termino_hace(h.clave, e)) {
            true => tgll2::MODELO_4,
            false => tgll2::MODELO_3,
        };
        recomprimir(&h.tgll, modelo)?
    };
    if let Some(r) = retiro.filter(|r| r.toca(h)) {
        eprintln!("retirar {}", h.tgll.display());
        hecho["retirado"] = retiro::retirar(&h.tgll, &r.libro)?;
    }
    Ok(hecho)
}

/// Una pasada sobre las horas dadas, una a una y en ese orden, con el reintento
/// y la suspension de las que fallan. Nunca mas de un hilo de codificacion
/// (llamadas secuenciales a recomprimir). Con registro (H4) anade una linea JSON
/// por hora procesada. Devuelve true si ninguna fallo.
fn procesar_horas(
    horas: &[Hora],
    fallos: &mut HashMap<String, Fallo>,
    registro: Option<&Path>,
    modo: Option<&modo_fondo::ModoFondo>,
    retiro: Option<&Retiro>,
) -> io::Result<bool> {
    let mut hubo_fallo = false;
    for h in horas {
        // D142: la pausa por bandera se mira ANTES de cada hora (nunca a
        // mitad), para que una pasada larga no retrase la pausa. Y la RAM.
        esperar_turno(modo, registro);
        let clave_fallo = h.clave_fallo();
        if let Some(f) = fallos.get(&clave_fallo) {
            match f.proximo {
                None => {
                    eprintln!("suspendida {} ({} intentos)", h.nombre, f.intentos);
                    continue;
                }
                Some(t) if Instant::now() < t => continue,
                Some(_) => {}
            }
        }
        let resultado = trabajar(h, retiro);
        match &resultado {
            Ok(man) => {
                println!("{man}");
                fallos.remove(&clave_fallo);
            }
            Err(e) => {
                // Codigo 1: recomprimir ya borro SOLO su temporal.
                eprintln!("ERROR {e}");
                let f = fallos.entry(clave_fallo).or_insert(Fallo {
                    intentos: 0,
                    proximo: Some(Instant::now()),
                });
                f.intentos += 1;
                f.proximo = if f.intentos >= MAX_INTENTOS {
                    None
                } else {
                    Some(Instant::now() + REINTENTO)
                };
                hubo_fallo = true;
            }
        }
        if let Some(reg) = registro {
            agregar_a_registro(reg, &linea_registro(h, &resultado))?;
        }
    }
    Ok(!hubo_fallo)
}

/// Pasa al modelo 4 la primera hora que falte (src/estrecha.rs). true si ha hecho
/// una, bien o mal. Una que falla no se repite hasta reiniciar el proceso.
/// El fallo queda en `hubo_fallos` aunque se conviertan más cintas después.
fn estrechar_una(
    raiz: &Path,
    retiro: &Retiro,
    edad: Duration,
    vistas: &mut HashSet<PathBuf>,
    registro: Option<&Path>,
    hubo_fallos: &mut bool,
) -> io::Result<bool> {
    let cintas = estrecha::candidatas(raiz, edad, vistas).unwrap_or_else(|e| {
        *hubo_fallos = true;
        eprintln!("AVISO: no se pudo recorrer {} ({e})", raiz.display());
        Vec::new()
    });
    for cinta in cintas {
        let hecho = estrecha::estrechar(&cinta, &retiro.libro);
        vistas.insert(cinta.clone());
        let linea = match hecho {
            Ok(None) => continue,
            Ok(Some(linea)) => json!({"ok": true, "modelo4": linea}),
            Err(e) => {
                *hubo_fallos = true;
                json!({"ok": false, "cinta": cinta.display().to_string(), "error": e.to_string()})
            }
        };
        eprintln!("{linea}");
        if let Some(reg) = registro {
            agregar_a_registro(reg, &linea)?;
        }
        return Ok(true);
    }
    Ok(false)
}

/// Un solo vigilar por raiz: dos a la vez escribirian el mismo temporal. None si
/// ya hay otro. El cerrojo dura lo que el archivo abierto: si el proceso muere,
/// lo suelta el sistema.
fn cerrojo(raiz: &Path) -> io::Result<Option<std::fs::File>> {
    let f = std::fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(raiz.join("recompresor.lock"))?;
    match f.try_lock() {
        Ok(()) => Ok(Some(f)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

/// Subcomando vigilar: recorre `raiz`, recomprime las horas candidatas de la
/// mas vieja a la mas nueva y llama a recomprimir una a una (nunca mas de un
/// hilo de codificacion). Con --una-pasada termina; sin el, espera 60 s entre
/// pasadas. Una hora que falla se reintenta a los 10 min y tras 3 fallos queda
/// suspendida. Sin --retirar nunca borra nada. Con --registro (H4) deja una
/// linea JSON por hora procesada; --frescura-s (H5) fija la guarda de frescura
/// (defecto: 600 s).
fn vigilar(
    raiz: &Path,
    una_pasada: bool,
    registro: Option<&Path>,
    frescura: Duration,
    modo: Option<modo_fondo::ModoFondo>,
    retiro: Option<&Retiro>,
) -> io::Result<()> {
    let Some(_unico) = cerrojo(raiz)? else {
        eprintln!("ya hay otro vigilar en {}: este sale", raiz.display());
        return Ok(());
    };
    // D121: prioridad Idle para no competir con la captura. Si la llamada
    // falla, se avisa y se sigue: quien lanza puede imponerla desde fuera.
    if let Err(e) = poner_prioridad_idle() {
        eprintln!("AVISO: prioridad Idle no aplicada ({e}); lanzar el proceso con prioridad Idle");
    }
    if let Some(m) = &modo {
        aplicar_modo_fondo(m, registro);
    }
    let mut fallos: HashMap<String, Fallo> = HashMap::new();
    let mut vistas = HashSet::new();
    let mut hubo_fallos = false;
    loop {
        esperar_turno(modo.as_ref(), registro);
        let mut horas = match horas_candidatas(raiz, frescura) {
            Ok(h) => h,
            Err(e) => {
                hubo_fallos = true;
                eprintln!("AVISO: no se pudo recorrer {} ({})", raiz.display(), e);
                Vec::new()
            }
        };
        // Las que ya tienen gemelo solo cuentan si toca retirarlas, y van primero
        // (el orden es estable): liberan sitio y no escriben nada.
        horas.retain(|h| !h.gemelo || retiro.is_some_and(|r| r.toca(h)));
        horas.sort_by_key(|h| !h.gemelo);
        hubo_fallos |= !procesar_horas(&horas, &mut fallos, registro, modo.as_ref(), retiro)?;
        // Si no hay nada mas que hacer, una vieja al modelo 4 y a mirar otra vez.
        if let Some((r, edad)) = retiro.and_then(|r| Some((r, r.modelo4?))) {
            if horas.iter().all(|h| fallos.contains_key(&h.clave_fallo()))
                && estrechar_una(raiz, r, edad, &mut vistas, registro, &mut hubo_fallos)?
            {
                continue;
            }
        }
        if una_pasada {
            if hubo_fallos {
                return Err(err("la pasada terminó con errores".into()));
            }
            return Ok(());
        }
        thread::sleep(PASADA);
    }
}

// ---------- Prioridad Idle (Windows) ----------

/// Se pone a si mismo en prioridad Idle (D121): el recompresor va detras de la
/// captura. Unica llamada insegura del binario, a la API de Win32 via
/// windows-sys, que ya esta en el paquete con la feature Win32_System_Threading.
/// GetCurrentProcess devuelve un handle propio (no hay que cerrarlo) y
/// SetPriorityClass solo cambia la clase de prioridad de ese proceso.
#[cfg(windows)]
fn poner_prioridad_idle() -> io::Result<()> {
    // unsafe: llamada a la API de C de Win32; no toca memoria mas alla del
    // handle propio devuelto por GetCurrentProcess.
    unsafe {
        let proceso = windows_sys::Win32::System::Threading::GetCurrentProcess();
        let ok = windows_sys::Win32::System::Threading::SetPriorityClass(
            proceso,
            windows_sys::Win32::System::Threading::IDLE_PRIORITY_CLASS,
        );
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Fuera de Windows no hay llamada equivalente: se avisa en vigilar y queda a
/// cargo de quien lanza el proceso darle prioridad baja.
#[cfg(not(windows))]
fn poner_prioridad_idle() -> io::Result<()> {
    Ok(())
}

// ---------- main ----------

/// Linea de uso y salida con codigo 2 (uso incorrecto).
fn uso() -> ! {
    eprintln!(
        "uso: recompresor recomprimir <hora.tgll> | desde-gz <archivo.jsonl.gz> <salida.tgll2> | vigilar <raiz> [--una-pasada] [--registro <archivo>] [--frescura-s <segundos>] [--retirar <libro> [--conserva-h <horas>] [--modelo4-h <horas>]] | restaurar <hora.tgll2> <salida.tgll>"
    );
    std::process::exit(2)
}

/// Argumentos de vigilar (H4, H5):
/// vigilar <raiz> [--una-pasada] [--registro <archivo>] [--frescura-s <n>]
///         [--retirar <libro> [--conserva-h <n>] [--modelo4-h <n>]].
/// La raiz es el primer argumento sin -- (los flags pueden ir en cualquier
/// orden despues). Cualquier flag desconocido, valor ausente o n que no
/// parsea, o --conserva-h o --modelo4-h sin --retirar: uso (codigo 2). Por
/// defecto, sin registro, frescura de 600 s y sin retirar nada.
fn vigilar_de_args(a: &[String], modo: Option<modo_fondo::ModoFondo>) -> io::Result<()> {
    let mut raiz: Option<&str> = None;
    let mut una_pasada = false;
    let mut registro: Option<PathBuf> = None;
    let mut frescura = FRESCURA;
    let mut libro: Option<PathBuf> = None;
    let mut conserva: Option<Duration> = None;
    let mut modelo4: Option<Duration> = None;
    let mut i = 2;
    while i < a.len() {
        let arg = a[i].as_str();
        match arg {
            "--una-pasada" => una_pasada = true,
            "--registro" => match a.get(i + 1) {
                Some(v) => {
                    registro = Some(PathBuf::from(v));
                    i += 1;
                }
                None => uso(),
            },
            "--retirar" => match a.get(i + 1) {
                Some(v) => {
                    libro = Some(PathBuf::from(v));
                    i += 1;
                }
                None => uso(),
            },
            "--conserva-h" | "--modelo4-h" => {
                match a.get(i + 1).and_then(|v| v.parse::<u32>().ok()) {
                    Some(h) if arg == "--conserva-h" => conserva = Some(HORA * h),
                    Some(h) => modelo4 = Some(HORA * h),
                    None => uso(),
                }
                i += 1;
            }
            "--frescura-s" => match a.get(i + 1) {
                Some(v) => match v.parse::<u64>() {
                    Ok(s) => {
                        frescura = Duration::from_secs(s);
                        i += 1;
                    }
                    Err(_) => uso(),
                },
                None => uso(),
            },
            _ => {
                if raiz.is_none() && !arg.starts_with("--") {
                    raiz = Some(arg);
                } else {
                    uso();
                }
            }
        }
        i += 1;
    }
    if (conserva.is_some() || modelo4.is_some()) && libro.is_none() {
        uso();
    }
    let retiro = libro.map(|libro| Retiro {
        libro,
        conserva: conserva.unwrap_or(CONSERVA),
        modelo4,
    });
    match raiz {
        Some(r) => vigilar(
            Path::new(r),
            una_pasada,
            registro.as_deref(),
            frescura,
            modo,
            retiro.as_ref(),
        ),
        None => uso(),
    }
}

/// Separa los argumentos del modo fondo del resto, sin tocar el entorno.
/// Devuelve (resto, fondo): `resto` es la lista original sin los tokens
/// `--fondo-*` (ni sus valores); `fondo` contiene esos tokens en orden.
pub fn separar_args_fondo(args: &[String]) -> (Vec<String>, Vec<String>) {
    let mut resto = Vec::new();
    let mut fondo = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--fondo-prioridad" | "--fondo-afinidad" | "--fondo-pausa" => {
                fondo.push(arg.to_string());
                if i + 1 < args.len() {
                    fondo.push(args[i + 1].clone());
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "--fondo-eco" => {
                fondo.push(arg.to_string());
                i += 1;
            }
            _ => {
                resto.push(arg.to_string());
                i += 1;
            }
        }
    }
    (resto, fondo)
}

/// Rehacer una hora llega a pedir 1,3 GB. Con menos libre que esto, seria
/// quitarselos a la grabacion y a los calculos para ahorrar disco.
const RAM_PARA_UNA_HORA: u64 = 2 << 30;
/// Lo mas que se espera: el disco tambien se llena.
const ESPERA_RAM: Duration = Duration::from_secs(2 * 3600);

fn anotar(registro: Option<&Path>, linea: &Value) {
    if let Some(reg) = registro {
        let _ = agregar_a_registro(reg, linea);
    } else {
        eprintln!("{linea}");
    }
}

/// Entre una hora y otra, espera a que haya RAM de sobra; a las dos horas hace
/// una igual. Devuelve lo que espero.
fn esperar_ram(
    registro: Option<&Path>,
    libre: impl Fn() -> Option<u64>,
    dormir: impl Fn(Duration),
) -> Duration {
    const VUELTA: Duration = Duration::from_secs(30);
    let mut esperado = Duration::ZERO;
    while esperado < ESPERA_RAM {
        let Some(hay) = libre().filter(|&hay| hay < RAM_PARA_UNA_HORA) else {
            break;
        };
        if esperado.is_zero() {
            anotar(registro, &json!({"tipo": "espera_ram", "libre": hay}));
        }
        dormir(VUELTA);
        esperado += VUELTA;
    }
    if !esperado.is_zero() {
        anotar(
            registro,
            &json!({"tipo": "sigue", "segundos": esperado.as_secs()}),
        );
    }
    esperado
}

/// Lo que se mira antes de cada hora, si va en modo fondo: que nadie haya
/// pedido pausa y que haya RAM.
fn esperar_turno(modo: Option<&modo_fondo::ModoFondo>, registro: Option<&Path>) {
    if modo.is_some() {
        pausa_si_toca(modo, registro);
        esperar_ram(registro, modo_fondo::ram_libre, thread::sleep);
    }
}

/// D142: si hay modo fondo con bandera de pausa y la bandera existe, deja
/// una linea "pausa" en el registro (o stderr), espera a que desaparezca y
/// deja una linea "reanuda" con los segundos esperados. Sin bandera no hace
/// nada. Solo se llama entre horas.
fn pausa_si_toca(modo: Option<&modo_fondo::ModoFondo>, registro: Option<&Path>) {
    let Some(m) = modo else { return };
    let Some(ruta) = &m.bandera_pausa else { return };
    if !ruta.exists() {
        return;
    }
    anotar(
        registro,
        &json!({"tipo": "pausa", "ruta": ruta.display().to_string()}),
    );
    let inicio = Instant::now();
    m.esperar_si_pausa();
    let secs = inicio.elapsed().as_secs();
    anotar(registro, &json!({"tipo": "reanuda", "segundos": secs}));
}

/// Aplica el modo fondo y deja una linea JSON "modo_fondo" en el registro
/// (o en stderr si no hay registro). Los errores del Informe no paran nada.
fn aplicar_modo_fondo(modo: &modo_fondo::ModoFondo, registro: Option<&Path>) {
    let informe = modo.aplicar();
    let linea = serde_json::json!({
        "tipo": "modo_fondo",
        "modo_fondo": true,
        "pasos": informe.pasos,
        "errores": informe.errores,
    });
    if let Some(reg) = registro {
        let _ = agregar_a_registro(reg, &linea);
    } else {
        eprintln!("{linea}");
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let hubo_fondo = a.iter().any(|x| {
        matches!(
            x.as_str(),
            "--fondo-prioridad" | "--fondo-afinidad" | "--fondo-eco" | "--fondo-pausa"
        )
    });
    let (resto, fondo_args) = separar_args_fondo(&a);
    let modo: Option<modo_fondo::ModoFondo> = if hubo_fondo {
        match modo_fondo::desde_args(fondo_args.iter().cloned()) {
            Some(m) => Some(m),
            None => {
                eprintln!("ERROR modo fondo: argumentos incompletos o invalidos");
                std::process::exit(2);
            }
        }
    } else {
        None
    };

    let r: io::Result<()> = match resto.get(1).map(|s| s.as_str()) {
        Some("recomprimir") if resto.len() == 3 => {
            if let Some(m) = &modo {
                aplicar_modo_fondo(m, None);
            }
            recomprimir(Path::new(&resto[2]), tgll2::MODELO_3).map(|man| println!("{man}"))
        }
        Some("desde-gz") if resto.len() == 4 => {
            if let Some(m) = &modo {
                aplicar_modo_fondo(m, None);
            }
            desde_gz(Path::new(&resto[2]), Path::new(&resto[3])).map(|man| println!("{man}"))
        }
        Some("vigilar") => vigilar_de_args(&resto, modo),
        Some("restaurar") if resto.len() == 4 => {
            if let Some(m) = &modo {
                aplicar_modo_fondo(m, None);
            }
            retiro::restaurar(Path::new(&resto[2]), Path::new(&resto[3]))
                .map(|man| println!("{man}"))
        }
        _ => uso(),
    };
    if let Err(e) = r {
        eprintln!("ERROR {e}");
        // H2: error de uso -> codigo 2; fallo operativo o de verificacion -> 1.
        std::process::exit(codigo_de_salida(&e));
    }
}

// ---------- Pruebas ----------

#[cfg(test)]
mod pruebas {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::fs;

    /// Parametros pequenos de TGLL0001 (los mismos del modulo de pruebas de
    /// codec.rs: codec.rs:525-529).
    const P: codec::Params = codec::Params {
        zstd_level: 3,
        block_raw_bytes: 64,
        window_log: 20,
    };

    /// Carpeta temporal propia de la prueba (solo artefactos de la prueba; se
    /// borra al terminar).
    fn carpeta(nombre: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "recompresor_prueba_{}_{}",
            nombre,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Linea de captura como las reales (sobre "frame" con payload de depth),
    /// variando los numeros. Igual a la de las pruebas de codec.rs:551.
    fn linea_depth(i: u64) -> String {
        let row = r#"{"connection":1,"depth_generation":null,"ingest_seq":7,"kind":"frame","payload":"{\"stream\":\"btcusdt@depth@100ms\",\"data\":{\"e\":\"depthUpdate\",\"E\":1794690000123,\"b\":[[\"0.00100\",\"12.300\"]]}}","recv_mono_ns":5,"recv_utc_ms":1794690000125,"route":"public","seq":3,"stream":"btcusdt@depth@100ms","symbol":"BTCUSDT"}"#;
        row.replace("\"ingest_seq\":7", &format!("\"ingest_seq\":{i}"))
            .replace(
                "\"E\":1794690000123",
                &format!("\"E\":{}", 1794690000123 + i),
            )
            .replace(
                "\"recv_mono_ns\":5",
                &format!("\"recv_mono_ns\":{}", 5 + 100 * i),
            )
            .replace(
                "\"recv_utc_ms\":1794690000125",
                &format!("\"recv_utc_ms\":{}", 1794690000125 + i),
            )
            .replace("\"seq\":3", &format!("\"seq\":{i}"))
            + "\n"
    }

    /// Escribe en `dir` un JSONL y un TGLL0001 pequeno hecho con codec::encode,
    /// como pide el encargo. Devuelve (ruta .tgll, JSONL, reporte, SHA del .tgll).
    fn fixture_tgll1(dir: &Path, nombre: &str) -> (PathBuf, String, codec::Report, String) {
        let mut jsonl = String::new();
        for i in 0..30u64 {
            jsonl.push_str(&linea_depth(i));
            if i % 7 == 0 {
                jsonl.push_str(&format!("linea rara {i} sin json\n"));
            }
        }
        let (ruta_tgll, rep, sha) = tgll1_de(dir, nombre, &jsonl);
        (ruta_tgll, jsonl, rep, sha)
    }

    fn tgll1_de(dir: &Path, nombre: &str, jsonl: &str) -> (PathBuf, codec::Report, String) {
        let ruta_tgll = dir.join(format!("{nombre}.tgll"));
        let rep =
            codec::encode(jsonl.as_bytes(), fs::File::create(&ruta_tgll).unwrap(), P).unwrap();
        let sha = sha_archivo(&ruta_tgll).unwrap();
        (ruta_tgll, rep, sha)
    }

    /// Escribe en `dir` un gzip JSONL pequeno (fuente.jsonl.gz) con `n` lineas
    /// de depth y, si se pide, una linea rara cada 5. Devuelve (ruta .gz, JSONL).
    fn fixture_gz(dir: &Path, n: u64, con_raras: bool) -> (PathBuf, String) {
        let mut jsonl = String::new();
        for i in 0..n {
            jsonl.push_str(&linea_depth(i));
            if con_raras && i % 5 == 0 {
                jsonl.push_str(&format!("otra linea rara {i}\n"));
            }
        }
        let ruta_gz = dir.join("fuente.jsonl.gz");
        {
            let f = fs::File::create(&ruta_gz).unwrap();
            let mut w = GzEncoder::new(f, Compression::default());
            w.write_all(jsonl.as_bytes()).unwrap();
            w.finish().unwrap();
        }
        (ruta_gz, jsonl)
    }

    /// recode.json como el que escribe store::recode (store.rs:92-104).
    fn escribir_recode(dir: &Path, nombre: &str, rep: &codec::Report, sha: &str, rows: u64) {
        let recode = json!({
            "schema": 1, "format": "TGLL0001", "file": format!("{nombre}.tgll"),
            "bytes": fs::metadata(dir.join(format!("{nombre}.tgll"))).unwrap().len(),
            "sha256": sha,
            "raw_jsonl_sha256": rep.raw_sha256, "raw_jsonl_bytes": rep.raw_bytes, "rows": rows,
            "zstd_level": P.zstd_level, "zstd_window_log": P.window_log,
            "block_raw_bytes": P.block_raw_bytes,
            "identical": true,
        });
        fs::write(
            dir.join(format!("{nombre}.recode.json")),
            serde_json::to_vec(&recode).unwrap(),
        )
        .unwrap();
    }

    /// Pone el mtime de un archivo una hora en el pasado, para saltar la
    /// guarda de 10 min de vigilar en las pruebas.
    fn envejecer(ruta: &Path) {
        let f = fs::File::options().write(true).open(ruta).unwrap();
        let viejo = SystemTime::now() - Duration::from_secs(3600);
        f.set_times(fs::FileTimes::new().set_modified(viejo))
            .unwrap();
    }

    #[test]
    fn recomprimir_ida_y_vuelta_con_tgll1_pequeno() {
        let dir = carpeta("ida");
        let (ruta_tgll, jsonl, rep, sha) = fixture_tgll1(&dir, "hour-0-0001");
        escribir_recode(&dir, "hour-0-0001", &rep, &sha, rep.lines);
        let bloqueo = fs::File::create(dir.join("hour-0-0001.tgll2.lock")).unwrap();
        bloqueo.try_lock().unwrap();
        assert_eq!(
            recomprimir(&ruta_tgll, 3).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        drop(bloqueo);
        let man = recomprimir(&ruta_tgll, 3).unwrap();
        assert!(
            !dir.join("hour-0-0001.tgll2.tmp").exists(),
            "el temporal ya no existe"
        );
        assert!(
            dir.join("hour-0-0001.tgll2").exists(),
            "el archivo final existe"
        );
        assert!(
            dir.join("hour-0-0001.tgll2.json").exists(),
            "el manifiesto existe"
        );
        assert_eq!(man["identical"], true);
        assert_eq!(man["verified_from_disk"], true);
        assert_eq!(man["protocolo"], "V3");
        assert_eq!(man["temporal"], "hour-0-0001.tgll2.tmp");
        assert_eq!(man["renombrado_a"], "hour-0-0001.tgll2");
        assert_eq!(man["rows"], rep.lines);
        assert_eq!(man["raw_jsonl_sha256"], rep.raw_sha256.as_str());
        // Ida y vuelta del TGLL0002 desde disco: bytes exactos del JSONL original.
        let mut dec = Vec::new();
        tgll2::decode(
            fs::File::open(dir.join("hour-0-0001.tgll2")).unwrap(),
            &mut dec,
        )
        .unwrap();
        assert_eq!(
            dec,
            jsonl.as_bytes(),
            "el TGLL0002 decodificado debe ser el JSONL exacto"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn recomprimir_recupera_el_tgll2_sin_manifiesto() {
        let dir = carpeta("recupera");
        let (ruta_tgll, jsonl, rep, sha) = fixture_tgll1(&dir, "hour-0-0001");
        escribir_recode(&dir, "hour-0-0001", &rep, &sha, rep.lines);
        let man1 = recomprimir(&ruta_tgll, 3).unwrap();
        assert!(
            man1.get("recuperado").is_none(),
            "el manifiesto normal no lleva recuperado"
        );
        let ruta_fin = dir.join("hour-0-0001.tgll2");
        let ruta_mj = dir.join("hour-0-0001.tgll2.json");
        let sha_fin = sha_archivo(&ruta_fin).unwrap();
        // Muerte entre el rename del final y el manifiesto: queda el .tgll2
        // final SIN su .tgll2.json.
        fs::remove_file(&ruta_mj).unwrap();
        let man = recomprimir(&ruta_tgll, 3).unwrap();
        assert_eq!(man["recuperado"], true, "manifiesto de recuperacion");
        assert_eq!(man["identical"], true);
        assert_eq!(man["verified_from_disk"], true);
        assert_eq!(man["protocolo"], "V3");
        assert_eq!(man["rows"], rep.lines);
        assert_eq!(man["raw_jsonl_sha256"], rep.raw_sha256.as_str());
        assert_eq!(man["sha256"], sha_fin.as_str());
        assert_eq!(man["temporal"], Value::Null);
        assert_eq!(man["encode_s"], Value::Null);
        // No reescribe el final: mismo SHA256 antes y despues.
        assert_eq!(
            sha_archivo(&ruta_fin).unwrap(),
            sha_fin,
            "el .tgll2 final no se reescribe"
        );
        assert!(ruta_mj.exists(), "el manifiesto queda publicado");
        assert!(
            !dir.join("hour-0-0001.tgll2.tmp").exists(),
            "sin temporal en la recuperacion"
        );
        let mut dec = Vec::new();
        tgll2::decode(fs::File::open(&ruta_fin).unwrap(), &mut dec).unwrap();
        assert_eq!(dec, jsonl.as_bytes(), "el final decodifica el JSONL exacto");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn recomprimir_no_toca_el_tgll2_alterado_sin_manifiesto() {
        let dir = carpeta("alterado");
        let (ruta_tgll, _jsonl, rep, sha) = fixture_tgll1(&dir, "hour-0-0001");
        escribir_recode(&dir, "hour-0-0001", &rep, &sha, rep.lines);
        let _ = recomprimir(&ruta_tgll, 3).unwrap();
        let ruta_fin = dir.join("hour-0-0001.tgll2");
        let ruta_mj = dir.join("hour-0-0001.tgll2.json");
        fs::remove_file(&ruta_mj).unwrap();
        // Altera el final: truncar un byte corta la cola del TGLL0002 (la
        // tabla de bloques) y la decodificacion desde disco debe fallar.
        let mut bytes = fs::read(&ruta_fin).unwrap();
        let largo = bytes.len();
        bytes.truncate(largo - 1);
        fs::write(&ruta_fin, &bytes).unwrap();
        let sha_alterado = sha_archivo(&ruta_fin).unwrap();
        let e = recomprimir(&ruta_tgll, 3).unwrap_err();
        assert!(e.to_string().contains("no se toca"), "mensaje: {e}");
        assert_eq!(
            sha_archivo(&ruta_fin).unwrap(),
            sha_alterado,
            "el archivo alterado queda intacto"
        );
        assert!(
            !ruta_mj.exists(),
            "sin manifiesto sobre un final que no coincide"
        );
        assert!(!dir.join("hour-0-0001.tgll2.tmp").exists(), "sin temporal");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn recomprimir_con_rows_mas_uno_falla_sin_archivo_final() {
        let dir = carpeta("rows");
        let (ruta_tgll, _jsonl, rep, sha) = fixture_tgll1(&dir, "hour-0-0001");
        escribir_recode(&dir, "hour-0-0001", &rep, &sha, rep.lines + 1);
        let e = recomprimir(&ruta_tgll, 3).unwrap_err();
        assert!(
            e.to_string().contains("VERIFICACION FALLIDA"),
            "mensaje: {e}"
        );
        assert!(!dir.join("hour-0-0001.tgll2").exists(), "sin archivo final");
        assert!(
            !dir.join("hour-0-0001.tgll2.tmp").exists(),
            "borra SOLO su temporal"
        );
        assert!(
            !dir.join("hour-0-0001.tgll2.json").exists(),
            "sin manifiesto"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn desde_gz_ida_y_vuelta_con_gzip_pequeno() {
        let dir = carpeta("gz");
        let mut jsonl = String::new();
        for i in 0..40u64 {
            jsonl.push_str(&linea_depth(i));
            if i % 5 == 0 {
                jsonl.push_str(&format!("otra linea rara {i}\n"));
            }
        }
        let ruta_gz = dir.join("fuente.jsonl.gz");
        {
            let f = fs::File::create(&ruta_gz).unwrap();
            let mut w = GzEncoder::new(f, Compression::default());
            w.write_all(jsonl.as_bytes()).unwrap();
            w.finish().unwrap();
        }
        let salida = dir.join("fuente.tgll2");
        let bloqueo = fs::File::create(dir.join("fuente.tgll2.lock")).unwrap();
        bloqueo.try_lock().unwrap();
        assert_eq!(
            desde_gz(&ruta_gz, &salida).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        drop(bloqueo);
        let man = desde_gz(&ruta_gz, &salida).unwrap();
        assert_eq!(man["gzip_completo"], true);
        assert_eq!(man["identical"], true);
        assert_eq!(man["rows"], jsonl.lines().count() as u64);
        assert_eq!(man["raw_jsonl_bytes"], jsonl.len() as u64);
        assert!(
            !dir.join("fuente.tgll2.tmp").exists(),
            "el temporal ya no existe"
        );
        assert!(
            dir.join("fuente.tgll2.json").exists(),
            "el manifiesto existe"
        );
        let mut dec = Vec::new();
        tgll2::decode(fs::File::open(&salida).unwrap(), &mut dec).unwrap();
        assert_eq!(
            dec,
            jsonl.as_bytes(),
            "el TGLL0002 decodificado debe ser el JSONL exacto"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn desde_gz_recupera_la_salida_sin_manifiesto() {
        let dir = carpeta("gzrecupera");
        let (ruta_gz, jsonl) = fixture_gz(&dir, 40, true);
        let salida = dir.join("fuente.tgll2");
        let _ = desde_gz(&ruta_gz, &salida).unwrap();
        let sha_salida = sha_archivo(&salida).unwrap();
        // Muerte entre el rename de la salida y el manifiesto.
        fs::remove_file(dir.join("fuente.tgll2.json")).unwrap();
        let man = desde_gz(&ruta_gz, &salida).unwrap();
        assert_eq!(man["recuperado"], true, "manifiesto de recuperacion");
        assert_eq!(man["identical"], true);
        assert_eq!(man["gzip_completo"], true);
        assert_eq!(man["rows"], jsonl.lines().count() as u64);
        assert_eq!(man["temporal"], Value::Null);
        assert_eq!(
            sha_archivo(&salida).unwrap(),
            sha_salida,
            "la salida no se reescribe"
        );
        assert!(
            dir.join("fuente.tgll2.json").exists(),
            "el manifiesto queda publicado"
        );
        assert!(
            !dir.join("fuente.tgll2.tmp").exists(),
            "sin temporal en la recuperacion"
        );
        let mut dec = Vec::new();
        tgll2::decode(fs::File::open(&salida).unwrap(), &mut dec).unwrap();
        assert_eq!(
            dec,
            jsonl.as_bytes(),
            "la salida decodifica el JSONL exacto"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn desde_gz_no_toca_la_salida_alterada_sin_manifiesto() {
        let dir = carpeta("gzalterada");
        let (ruta_gz, _jsonl) = fixture_gz(&dir, 20, false);
        let salida = dir.join("fuente.tgll2");
        let _ = desde_gz(&ruta_gz, &salida).unwrap();
        fs::remove_file(dir.join("fuente.tgll2.json")).unwrap();
        // Altera la salida: truncar un byte corta la cola del TGLL0002.
        let mut bytes = fs::read(&salida).unwrap();
        let largo = bytes.len();
        bytes.truncate(largo - 1);
        fs::write(&salida, &bytes).unwrap();
        let sha_alterada = sha_archivo(&salida).unwrap();
        let e = desde_gz(&ruta_gz, &salida).unwrap_err();
        assert!(e.to_string().contains("no se toca"), "mensaje: {e}");
        assert_eq!(
            sha_archivo(&salida).unwrap(),
            sha_alterada,
            "la salida alterada queda intacta"
        );
        assert!(
            !dir.join("fuente.tgll2.json").exists(),
            "sin manifiesto sobre una salida que no coincide"
        );
        assert!(!dir.join("fuente.tgll2.tmp").exists(), "sin temporal");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn desde_gz_con_gzip_truncado_guarda_lo_legible() {
        let dir = carpeta("trunc");
        let mut jsonl = String::new();
        for i in 0..200u64 {
            jsonl.push_str(&linea_depth(i));
        }
        let ruta_gz = dir.join("viejo.jsonl.gz");
        {
            let f = fs::File::create(&ruta_gz).unwrap();
            let mut w = GzEncoder::new(f, Compression::default());
            w.write_all(jsonl.as_bytes()).unwrap();
            w.finish().unwrap();
        }
        // Truncar dentro de los datos deflate: queda un prefijo legible y
        // sin cola de gzip.
        let completo = fs::read(&ruta_gz).unwrap();
        let mut truncado = completo.clone();
        truncado.truncate(completo.len() * 2 / 3);
        fs::write(&ruta_gz, &truncado).unwrap();
        let salida = dir.join("viejo.tgll2");
        let man = desde_gz(&ruta_gz, &salida).unwrap();
        assert_eq!(
            man["gzip_completo"], false,
            "el gzip truncado no esta completo"
        );
        let legibles = man["gzip_bytes_legibles"].as_u64().unwrap();
        assert!(
            legibles > 0 && (legibles as usize) < jsonl.len(),
            "debe quedar un prefijo legible: {legibles}"
        );
        assert_eq!(man["raw_jsonl_bytes"], legibles);
        assert_eq!(
            man["identical"], true,
            "lo guardado pasa la verificacion V3"
        );
        // El TGLL0002 decodificado es EXACTAMENTE el prefijo legible.
        let mut dec = Vec::new();
        tgll2::decode(fs::File::open(&salida).unwrap(), &mut dec).unwrap();
        assert_eq!(dec.len(), legibles as usize);
        assert_eq!(&dec[..], &jsonl.as_bytes()[..legibles as usize]);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn desde_gz_rechaza_la_salida_sin_tgll2_con_codigo_2() {
        let dir = carpeta("sufijo");
        let (ruta_gz, _jsonl) = fixture_gz(&dir, 10, false);
        let salida = dir.join("fuente.bin");
        let e = desde_gz(&ruta_gz, &salida).unwrap_err();
        assert!(e.to_string().contains(".tgll2"), "mensaje: {e}");
        assert_eq!(
            e.kind(),
            io::ErrorKind::InvalidInput,
            "es error de uso, no de verificacion"
        );
        assert_eq!(codigo_de_salida(&e), 2, "main sale con codigo 2");
        assert!(!salida.exists(), "no se crea la salida");
        assert!(!dir.join("fuente.bin.tmp").exists(), "sin temporal");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vigilar_salta_la_hora_sin_recode_json() {
        let dir = carpeta("vigila");
        let corrida = dir.join("corrida-5932");
        fs::create_dir(&corrida).unwrap();
        // Hora en curso de una corrida viva: .tgll sin recode.json no es candidata.
        fixture_tgll1(&corrida, "hour-0-0001");
        // Hora sellada vieja: con recode.json identical=true y mtime antiguo.
        let (ruta_sellada, _, rep_sellada, sha_sellada) =
            fixture_tgll1(&corrida, "hour-3600000-0002");
        escribir_recode(
            &corrida,
            "hour-3600000-0002",
            &rep_sellada,
            &sha_sellada,
            rep_sellada.lines,
        );
        envejecer(&ruta_sellada);
        envejecer(&corrida.join("hour-3600000-0002.recode.json"));
        let horas = horas_candidatas(&dir, FRESCURA).unwrap();
        let nombres: Vec<&str> = horas.iter().map(|h| h.nombre.as_str()).collect();
        assert_eq!(
            nombres,
            ["hour-3600000-0002"],
            "la hora sin recode.json no es candidata"
        );
        assert_eq!(horas[0].tgll, corrida.join("hour-3600000-0002.tgll"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vigilar_salta_la_hora_modificada_hace_menos_de_10_min() {
        let dir = carpeta("reciente");
        let corrida = dir.join("corrida-23596");
        fs::create_dir(&corrida).unwrap();
        // Hora sellada hace tiempo: candidata.
        let (vieja, _, rep_vieja, sha_vieja) = fixture_tgll1(&corrida, "hour-0-0001");
        escribir_recode(
            &corrida,
            "hour-0-0001",
            &rep_vieja,
            &sha_vieja,
            rep_vieja.lines,
        );
        envejecer(&vieja);
        envejecer(&corrida.join("hour-0-0001.recode.json"));
        // Hora sellada recien (mtime de ahora): no es candidata por frescura.
        let (_ruta_fresca, _, rep_fresca, sha_fresca) =
            fixture_tgll1(&corrida, "hour-7200000-0002");
        escribir_recode(
            &corrida,
            "hour-7200000-0002",
            &rep_fresca,
            &sha_fresca,
            rep_fresca.lines,
        );
        let horas = horas_candidatas(&dir, FRESCURA).unwrap();
        let nombres: Vec<&str> = horas.iter().map(|h| h.nombre.as_str()).collect();
        assert_eq!(nombres, ["hour-0-0001"], "la hora fresca se salta");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vigilar_con_registro_escribe_una_linea_por_hora() {
        let dir = carpeta("registro");
        let corrida = dir.join("corrida-8801");
        fs::create_dir(&corrida).unwrap();
        // Hora vieja que sale bien.
        let (ruta_ok, _, rep_ok, sha_ok) = fixture_tgll1(&corrida, "hour-0-0001");
        escribir_recode(&corrida, "hour-0-0001", &rep_ok, &sha_ok, rep_ok.lines);
        envejecer(&ruta_ok);
        envejecer(&corrida.join("hour-0-0001.recode.json"));
        // Hora vieja que falla la verificacion: recode.json con rows+1.
        let (ruta_mal, _, rep_mal, sha_mal) = fixture_tgll1(&corrida, "hour-3600000-0002");
        escribir_recode(
            &corrida,
            "hour-3600000-0002",
            &rep_mal,
            &sha_mal,
            rep_mal.lines + 1,
        );
        envejecer(&ruta_mal);
        envejecer(&corrida.join("hour-3600000-0002.recode.json"));
        let horas = horas_candidatas(&dir, FRESCURA).unwrap();
        assert_eq!(horas.len(), 2, "las dos horas son candidatas");
        let registro = dir.join("vigilado.jsonl");
        let mut fallos: HashMap<String, Fallo> = HashMap::new();
        let sin_fallos = procesar_horas(&horas, &mut fallos, Some(&registro), None, None).unwrap();
        assert!(!sin_fallos, "la segunda hora falla la verificacion");
        let texto = fs::read_to_string(&registro).unwrap();
        let lineas: Vec<&str> = texto.lines().collect();
        assert_eq!(lineas.len(), 2, "una linea JSON por hora procesada");
        let l1: Value = serde_json::from_str(lineas[0]).unwrap();
        assert_eq!(l1["hora"], "hour-0-0001");
        assert_eq!(l1["ok"], true);
        assert_eq!(l1["manifiesto"]["format"], "TGLL0002");
        assert_eq!(l1["manifiesto"]["rows"], rep_ok.lines);
        let l2: Value = serde_json::from_str(lineas[1]).unwrap();
        assert_eq!(l2["hora"], "hour-3600000-0002");
        assert_eq!(l2["ok"], false);
        let error = l2["error"].as_str().unwrap();
        assert!(error.contains("VERIFICACION FALLIDA"), "error: {error}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vigilar_con_frescura_cero_deja_entrar_la_hora_reciente() {
        let dir = carpeta("frescura0");
        let corrida = dir.join("corrida-4412");
        fs::create_dir(&corrida).unwrap();
        // Hora sellada recien (mtime de ahora): con la frescura por defecto se
        // salta (prueba de arriba); con --frescura-s 0 entra.
        let (_ruta, _, rep, sha) = fixture_tgll1(&corrida, "hour-0-0001");
        escribir_recode(&corrida, "hour-0-0001", &rep, &sha, rep.lines);
        let por_defecto = horas_candidatas(&dir, FRESCURA).unwrap();
        assert!(
            por_defecto.is_empty(),
            "con la frescura por defecto (600 s) se salta"
        );
        let cero = horas_candidatas(&dir, Duration::from_secs(0)).unwrap();
        let nombres: Vec<&str> = cero.iter().map(|h| h.nombre.as_str()).collect();
        assert_eq!(
            nombres,
            ["hour-0-0001"],
            "con --frescura-s 0 la deja entrar"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Una hora sellada con sus dos copias (la deja recomprimir). Devuelve la
    /// ruta del .tgll y sus bytes.
    fn hora_con_gemelo(dir: &Path, nombre: &str) -> (PathBuf, Vec<u8>) {
        let (tgll, _, rep, sha) = fixture_tgll1(dir, nombre);
        escribir_recode(dir, nombre, &rep, &sha, rep.lines);
        let man = recomprimir(&tgll, 3).unwrap();
        assert_eq!(man["retorno_tgll1_sha256"], sha.as_str());
        let bytes = fs::read(&tgll).unwrap();
        assert_eq!(man["retorno_tgll1_bytes"], bytes.len());
        (tgll, bytes)
    }

    /// Cambia un recibo ya escrito.
    fn retocar(ruta: &Path, cambio: impl FnOnce(&mut Value)) {
        let mut v: Value = serde_json::from_slice(&fs::read(ruta).unwrap()).unwrap();
        cambio(&mut v);
        fs::write(ruta, serde_json::to_vec(&v).unwrap()).unwrap();
    }

    /// El manifiesto de los TGLL0002 hechos antes de esta version: sin la vuelta.
    fn sin_vuelta(v: &mut Value) {
        let m = v.as_object_mut().unwrap();
        assert!(m.remove("retorno_tgll1_sha256").is_some());
        assert!(m.remove("retorno_tgll1_bytes").is_some());
    }

    /// Cambia un bit en medio del archivo.
    fn voltear(ruta: &Path) {
        let mut b = fs::read(ruta).unwrap();
        let medio = b.len() / 2;
        b[medio] ^= 1;
        fs::write(ruta, b).unwrap();
    }

    fn eventos(libro: &Path) -> Vec<Value> {
        fs::read_to_string(libro)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn retirar_borra_solo_el_tgll1_y_restaurar_lo_devuelve_igual() {
        for viejo in [false, true] {
            let dir = carpeta(&format!("retira_{viejo}"));
            let (tgll, original) = hora_con_gemelo(&dir, "hour-0-0001");
            if viejo {
                retocar(&dir.join("hour-0-0001.tgll2.json"), sin_vuelta);
            }
            let libro = dir.join("libro.jsonl");
            retiro::retirar(&tgll, &libro).unwrap();
            assert!(!tgll.exists(), "el TGLL0001 ya no esta");
            for queda in ["tgll2", "tgll2.json", "recode.json"] {
                assert!(tgll.with_extension(queda).exists(), "queda el .{queda}");
            }
            let ev = eventos(&libro);
            assert_eq!(ev.len(), 2);
            assert_eq!(ev[0]["evento"], "intencion");
            assert_eq!(
                ev[0]["vuelta"],
                if viejo {
                    "comprobada ahora"
                } else {
                    "comprobada al recomprimir"
                }
            );
            assert_eq!(ev[1]["evento"], "retirado");
            assert_eq!(ev[1]["bytes"], original.len());

            // La vuelta, en otra ruta y sin pisar lo que haya.
            let gemelo = tgll.with_extension("tgll2");
            let salida = dir.join("otra-vez.tgll");
            retiro::restaurar(&gemelo, &salida).unwrap();
            assert_eq!(fs::read(&salida).unwrap(), original, "bit a bit");
            fs::write(&salida, b"de otro").unwrap();
            assert!(retiro::restaurar(&gemelo, &salida).is_err());
            assert_eq!(fs::read(&salida).unwrap(), b"de otro", "no sobreescribe");
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn sin_zstd_level_despues_de_la_vuelta_conserva_el_original() {
        let dir = carpeta("receta_incompleta");
        let (tgll, original) = hora_con_gemelo(&dir, "hour-0-0001");
        let libro = dir.join("libro.jsonl");
        retocar(&tgll.with_extension("recode.json"), |v| {
            assert!(v.as_object_mut().unwrap().remove("zstd_level").is_some());
        });
        let resultado = retiro::retirar(&tgll, &libro);
        assert!(
            resultado.is_err() && tgll.exists(),
            "se retiró el original sin zstd_level después de acreditar la vuelta"
        );
        assert!(
            resultado
                .unwrap_err()
                .to_string()
                .contains("sin zstd_level")
        );
        assert_eq!(fs::read(&tgll).unwrap(), original);
        assert!(!libro.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    /// Entre la comprobación y el borrado se escribe en el libro: con el recibo de libro, cambia justo ahí.
    #[test]
    fn si_cambia_un_recibo_despues_de_comprobar_la_cinta_se_queda() {
        for recibo in ["recode.json", "tgll2.json"] {
            let dir = carpeta(&format!("cambia_{recibo}"));
            let (tgll, original) = hora_con_gemelo(&dir, "hour-0-0001");
            assert!(retiro::retirar(&tgll, &tgll.with_extension(recibo)).is_err());
            assert_eq!(fs::read(&tgll).unwrap(), original, "{recibo}");
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn solo_vale_la_vuelta_con_la_misma_receta() {
        let dir = carpeta("receta_cambiada");
        let (tgll, original) = hora_con_gemelo(&dir, "hour-0-0001");
        let libro = dir.join("libro.jsonl");
        let manifiesto = tgll.with_extension("tgll2.json");
        let recibido = retiro::leer_json(&manifiesto).unwrap();
        assert_eq!(
            recibido["retorno_tgll1_receta"],
            retiro::receta_de_vuelta(P)
        );
        let recibo = tgll.with_extension("recode.json");
        retocar(&recibo, |v| v["block_raw_bytes"] = json!(1 << 20));
        let error = retiro::retirar(&tgll, &libro).unwrap_err();
        assert!(error.to_string().contains("no rehace el mismo TGLL0001"));
        assert_eq!(fs::read(&tgll).unwrap(), original);
        assert!(!libro.exists());

        // Antes se guardaban huella y tamaño sin identificar la receta.
        retocar(&recibo, |v| v["block_raw_bytes"] = json!(P.block_raw_bytes));
        retocar(&manifiesto, |v| {
            v.as_object_mut().unwrap().remove("retorno_tgll1_receta");
        });
        let registro = retiro::retirar(&tgll, &libro).unwrap();
        assert_eq!(registro["vuelta"], "comprobada ahora");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn retirar_no_toca_nada_si_algo_no_cuadra() {
        type Dano = fn(&Path);
        let casos: [(&str, Dano, &str); 10] = [
            (
                "un bit del .tgll2",
                |t| voltear(&t.with_extension("tgll2")),
                "el .tgll2 no es el de su manifiesto",
            ),
            (
                "un bit del .tgll",
                |t| voltear(t),
                "el .tgll no es el de su recibo",
            ),
            (
                "recibos de JSONL distintos",
                |t| {
                    retocar(&t.with_extension("recode.json"), |v| {
                        v["raw_jsonl_sha256"] = json!("00")
                    })
                },
                "los recibos de las dos copias no cuadran",
            ),
            (
                "captura sin verificar",
                |t| {
                    retocar(&t.with_extension("recode.json"), |v| {
                        v["identical"] = json!(false)
                    })
                },
                "los recibos de las dos copias no cuadran",
            ),
            (
                "TGLL0002 sin releer de disco",
                |t| {
                    retocar(&t.with_extension("tgll2.json"), |v| {
                        v["verified_from_disk"] = json!(false)
                    })
                },
                "los recibos de las dos copias no cuadran",
            ),
            (
                "otra receta",
                |t| {
                    retocar(&t.with_extension("tgll2.json"), sin_vuelta);
                    retocar(&t.with_extension("recode.json"), |v| {
                        v["block_raw_bytes"] = json!(1 << 20)
                    });
                },
                "no rehace el mismo TGLL0001",
            ),
            (
                "sin receta",
                |t| {
                    retocar(&t.with_extension("tgll2.json"), sin_vuelta);
                    retocar(&t.with_extension("recode.json"), |v| {
                        v.as_object_mut().unwrap().remove("zstd_level");
                    });
                },
                "recode.json sin zstd_level",
            ),
            (
                "hora sin cerrar",
                |t| fs::write(t.with_extension("jsonl.gz"), b"gz").unwrap(),
                "la hora no esta cerrada",
            ),
            (
                "sin .tgll2",
                |t| fs::remove_file(t.with_extension("tgll2")).unwrap(),
                "",
            ),
            (
                "sin manifiesto",
                |t| fs::remove_file(t.with_extension("tgll2.json")).unwrap(),
                "tgll2.json",
            ),
        ];
        for (caso, danar, motivo) in casos {
            let dir = carpeta("no_retira");
            let (tgll, _) = hora_con_gemelo(&dir, "hour-0-0001");
            danar(&tgll);
            let antes = fs::read(&tgll).unwrap();
            let libro = dir.join("libro.jsonl");
            let e = retiro::retirar(&tgll, &libro).unwrap_err().to_string();
            assert!(e.contains(motivo), "{caso}: {e}");
            assert_eq!(fs::read(&tgll).unwrap(), antes, "{caso}: el .tgll sigue");
            assert!(eventos(&libro).is_empty(), "{caso}: nada en el libro");
            fs::remove_dir_all(&dir).unwrap();
        }
        // Sin poder anotar en el libro tampoco se borra.
        let dir = carpeta("sin_libro");
        let (tgll, _) = hora_con_gemelo(&dir, "hour-0-0001");
        assert!(retiro::retirar(&tgll, &dir).is_err());
        assert!(tgll.exists(), "sin libro no se borra");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn restaurar_no_deja_nada_si_no_sale_igual() {
        let dir = carpeta("no_vuelve");
        let (tgll, _) = hora_con_gemelo(&dir, "hour-0-0001");
        retocar(&dir.join("hour-0-0001.recode.json"), |v| {
            v["block_raw_bytes"] = json!(1 << 20)
        });
        let salida = dir.join("mal.tgll");
        let e = retiro::restaurar(&tgll.with_extension("tgll2"), &salida).unwrap_err();
        assert!(e.to_string().contains("no es el TGLL0001"), "{e}");
        assert!(!salida.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vigilar_retira_solo_si_se_le_pide_y_solo_lo_viejo() {
        let dir = carpeta("cola");
        let corrida = dir.join("corrida-9248");
        fs::create_dir(&corrida).unwrap();
        // Tres horas selladas hace rato: dos de 1970 (una ya con gemelo) y una de
        // hace dos horas.
        let hace_dos = ms_de_hace(2);
        let reciente = format!("hour-{hace_dos}-0003");
        hora_con_gemelo(&corrida, "hour-0-0001");
        for nombre in ["hour-3600000-0002", reciente.as_str()] {
            let (_, _, rep, sha) = fixture_tgll1(&corrida, nombre);
            escribir_recode(&corrida, nombre, &rep, &sha, rep.lines);
        }
        for f in fs::read_dir(&corrida).unwrap().flatten() {
            envejecer(&f.path());
        }
        let hay = |nombre: &str, ext: &str| corrida.join(format!("{nombre}.{ext}")).exists();
        let libro = dir.join("libro.jsonl");
        let registro = dir.join("registro.jsonl");
        let retiro = Retiro {
            libro: libro.clone(),
            conserva: CONSERVA,
            modelo4: None,
        };

        // Con otro vigilar en la misma raiz no hace nada.
        let otro = cerrojo(&dir).unwrap().expect("el cerrojo estaba libre");
        vigilar(&dir, true, None, FRESCURA, None, Some(&retiro)).unwrap();
        assert!(hay("hour-0-0001", "tgll") && !hay("hour-3600000-0002", "tgll2"));
        drop(otro);

        // Sin --retirar recomprime y no quita nada.
        vigilar(&dir, true, None, FRESCURA, None, None).unwrap();
        for nombre in ["hour-0-0001", "hour-3600000-0002", reciente.as_str()] {
            assert!(hay(nombre, "tgll") && hay(nombre, "tgll2"), "{nombre}");
        }
        assert!(!libro.exists());

        // Con --retirar quita las viejas y deja la de hace dos horas.
        vigilar(&dir, true, Some(&registro), FRESCURA, None, Some(&retiro)).unwrap();
        assert!(!hay("hour-0-0001", "tgll") && !hay("hour-3600000-0002", "tgll"));
        assert!(hay(&reciente, "tgll"), "la reciente se conserva");
        assert_eq!(eventos(&libro).len(), 4);
        let hechas = eventos(&registro);
        assert_eq!(hechas.len(), 2, "la reciente ya no tiene trabajo");
        assert_eq!(hechas[0]["manifiesto"]["retirado"]["evento"], "intencion");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vigilar_retira_primero_y_luego_recomprime_y_retira_lo_que_queda() {
        let dir = carpeta("orden");
        let corrida = dir.join("corrida-18380");
        fs::create_dir(&corrida).unwrap();
        // La mas vieja no tiene gemelo; la siguiente si.
        let (_, _, rep, sha) = fixture_tgll1(&corrida, "hour-0-0001");
        escribir_recode(&corrida, "hour-0-0001", &rep, &sha, rep.lines);
        hora_con_gemelo(&corrida, "hour-3600000-0002");
        for f in fs::read_dir(&corrida).unwrap().flatten() {
            envejecer(&f.path());
        }
        let registro = dir.join("registro.jsonl");
        let retiro = Retiro {
            libro: dir.join("libro.jsonl"),
            conserva: CONSERVA,
            modelo4: None,
        };
        vigilar(&dir, true, Some(&registro), FRESCURA, None, Some(&retiro)).unwrap();
        let hechas = eventos(&registro);
        let orden: Vec<_> = hechas.iter().map(|h| h["hora"].as_str().unwrap()).collect();
        assert_eq!(orden, ["hour-3600000-0002", "hour-0-0001"]);
        // La recomprimida se retira en la misma vuelta, sin rehacerla dos veces.
        let ultima = &hechas[1]["manifiesto"];
        assert_eq!(ultima["format"], "TGLL0002");
        assert_eq!(ultima["retirado"]["vuelta"], "comprobada al recomprimir");
        assert!(!corrida.join("hour-0-0001.tgll").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Una corrida con una hora de 1970, de lineas como las de verdad, ya sin su
    /// TGLL0001. Devuelve la carpeta, la cinta que queda y los bytes quitados.
    fn cinta_sola(nombre: &str) -> (PathBuf, PathBuf, Vec<u8>) {
        let dir = carpeta(nombre);
        let corrida = dir.join("corrida-1");
        fs::create_dir(&corrida).unwrap();
        let jsonl: String = (0..600u64)
            .map(|i| {
                let (ms, q) = (1794690000000 + 7 * i, i * i % 977);
                let datos = format!(
                    r#"{{"stream":"btcusdt@bookTicker","data":{{"e":"bookTicker","u":{},"s":"BTCUSDT","ps":"BTCUSDT","b":"50486.{:02}","B":"{q}","a":"50487.10","A":"{}","T":{ms},"E":{ms},"st":1}}}}"#,
                    9_000_000 + 31 * i, i / 40, q / 3,
                );
                format!(
                    r#"{{"connection":1,"depth_generation":null,"ingest_seq":{i},"kind":"frame","payload":{},"recv_mono_ns":{},"recv_utc_ms":{},"route":"public","seq":{i},"shard":0,"stream":"btcusdt@bookTicker","symbol":"BTCUSDT"}}"#,
                    json!(datos), 7_000_000 * i + 100 * q, ms + 5,
                ) + "\n"
            })
            .collect();
        let (tgll, rep, sha) = tgll1_de(&corrida, "hour-0-0001", &jsonl);
        escribir_recode(&corrida, "hour-0-0001", &rep, &sha, rep.lines);
        let man = recomprimir(&tgll, 3).unwrap();
        assert_eq!(man["fallback_lines"], 0);
        let bytes = fs::read(&tgll).unwrap();
        retiro::retirar(&tgll, &dir.join("libro.jsonl")).unwrap();
        (dir, tgll.with_extension("tgll2"), bytes)
    }

    fn modelo(cinta: &Path) -> u8 {
        tgll2::modelo_de(fs::File::open(cinta).unwrap()).unwrap()
    }

    #[test]
    fn una_pasada_falla_si_no_puede_convertir_la_cinta_al_modelo_4() {
        let (dir, cinta, _) = cinta_sola("fallo_modelo4");
        retocar(&cinta.with_extension("tgll2.json"), |v| {
            v["verified_from_disk"] = json!(false)
        });
        let retiro = Retiro {
            libro: dir.join("libro.jsonl"),
            conserva: CONSERVA,
            modelo4: Some(Duration::ZERO),
        };
        let registro = dir.join("registro.jsonl");
        let resultado = vigilar(&dir, true, Some(&registro), FRESCURA, None, Some(&retiro));
        let lineas = eventos(&registro);
        assert_eq!(lineas.len(), 1);
        assert_eq!(lineas[0]["ok"], false);
        assert_eq!(modelo(&cinta), 3);
        assert_eq!(codigo_de_salida(&resultado.unwrap_err()), 1);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn vigilar_pasa_lo_viejo_al_modelo_4_solo_si_se_le_pide() {
        let (dir, vieja, original) = cinta_sola("modelo4");
        let corrida = dir.join("corrida-1");
        // Al lado, una de hace dos horas que aun no tiene TGLL0002.
        let reciente = format!("hour-{}-0002", ms_de_hace(2));
        let (_, _, rep, sha) = fixture_tgll1(&corrida, &reciente);
        escribir_recode(&corrida, &reciente, &rep, &sha, rep.lines);
        for f in fs::read_dir(&corrida).unwrap().flatten() {
            envejecer(&f.path());
        }
        let libro = dir.join("libro.jsonl");
        let pide = |horas: Option<u32>| Retiro {
            libro: libro.clone(),
            conserva: CONSERVA,
            modelo4: horas.map(|h| HORA * h),
        };
        let pasada = |r: &Retiro| vigilar(&dir, true, None, FRESCURA, None, Some(r)).unwrap();

        pasada(&pide(None));
        let reciente = corrida.join(format!("{reciente}.tgll2"));
        assert_eq!((modelo(&vieja), modelo(&reciente)), (3, 3));
        let antes = fs::metadata(&vieja).unwrap().len();

        // Con 24 horas, solo la de 1970; y una vez hecha no se repite.
        pasada(&pide(Some(24)));
        assert_eq!((modelo(&vieja), modelo(&reciente)), (4, 3));
        assert!(fs::metadata(&vieja).unwrap().len() < antes);
        let apuntes = eventos(&libro);
        assert_eq!(apuntes.last().unwrap()["evento"], "modelo4");
        pasada(&pide(Some(24)));
        assert_eq!(eventos(&libro).len(), apuntes.len());

        // El manifiesto es el de la cinta nueva, y de ella sale el mismo TGLL0001.
        let manifiesto = retiro::leer_json(&vieja.with_extension("tgll2.json")).unwrap();
        assert!(retiro::es_el_de_su_recibo(&vieja, &manifiesto).unwrap());
        assert_eq!(manifiesto["modelo"], 4);
        assert_eq!(manifiesto["en_el_modelo_3"]["bytes"], antes);
        let vuelta = dir.join("vuelta.tgll");
        retiro::restaurar(&vieja, &vuelta).unwrap();
        assert_eq!(fs::read(&vuelta).unwrap(), original);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn una_hora_nueva_puede_salir_ya_en_el_modelo_4() {
        let dir = carpeta("directa");
        let corrida = dir.join("corrida-1");
        fs::create_dir(&corrida).unwrap();
        let (tgll, _, rep, sha) = fixture_tgll1(&corrida, "hour-0-0001");
        escribir_recode(&corrida, "hour-0-0001", &rep, &sha, rep.lines);
        for f in fs::read_dir(&corrida).unwrap().flatten() {
            envejecer(&f.path());
        }
        let r = Retiro {
            libro: dir.join("libro.jsonl"),
            conserva: CONSERVA,
            modelo4: Some(Duration::ZERO),
        };
        vigilar(&dir, true, None, FRESCURA, None, Some(&r)).unwrap();
        assert!(!tgll.exists());
        assert_eq!(modelo(&tgll.with_extension("tgll2")), 4);
        // Nada que volver a pasar: solo la intencion y el retiro.
        vigilar(&dir, true, None, FRESCURA, None, Some(&r)).unwrap();
        assert_eq!(eventos(&r.libro).len(), 2);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn estrechar_termina_lo_que_un_corte_dejo_a_medias() {
        let (dir, cinta, _) = cinta_sola("a_medias");
        let (libro, manifiesto) = (dir.join("libro.jsonl"), cinta.with_extension("tgll2.json"));
        let el_de_antes = fs::read(&manifiesto).unwrap();
        estrecha::estrechar(&cinta, &libro).unwrap().unwrap();
        let (bien, archivo) = (fs::read(&manifiesto).unwrap(), fs::read(&cinta).unwrap());
        assert!(estrecha::estrechar(&cinta, &libro).unwrap().is_none());
        // Muerte entre cambiar la cinta y su manifiesto.
        fs::write(&manifiesto, el_de_antes).unwrap();
        estrecha::estrechar(&cinta, &libro).unwrap().unwrap();
        assert_eq!(fs::read(&manifiesto).unwrap(), bien);
        assert_eq!(fs::read(&cinta).unwrap(), archivo);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn estrechar_no_toca_la_unica_copia_si_algo_no_cuadra() {
        type Dano = fn(&Path);
        let casos: [(&str, Dano, &str); 4] = [
            (
                "otro JSONL",
                |c| {
                    retocar(&c.with_extension("tgll2.json"), |v| {
                        v["raw_jsonl_sha256"] = json!("00")
                    })
                },
                "no se toca",
            ),
            (
                "un bit de la cinta",
                |c| voltear(c),
                "no es el archivo de su manifiesto",
            ),
            (
                "sin verificar",
                |c| {
                    retocar(&c.with_extension("tgll2.json"), |v| {
                        v["verified_from_disk"] = json!(false)
                    })
                },
                "no acredita la hora",
            ),
            (
                "sin manifiesto",
                |c| fs::remove_file(c.with_extension("tgll2.json")).unwrap(),
                "tgll2.json",
            ),
        ];
        for (caso, danar, motivo) in casos {
            let (dir, cinta, _) = cinta_sola("no_estrecha");
            danar(&cinta);
            let (antes, libro) = (fs::read(&cinta).unwrap(), dir.join("otro_libro.jsonl"));
            let e = estrecha::estrechar(&cinta, &libro).unwrap_err().to_string();
            assert!(e.contains(motivo), "{caso}: {e}");
            assert_eq!(fs::read(&cinta).unwrap(), antes, "{caso}");
            assert!(!cinta.with_extension("tgll2.tmp").exists(), "{caso}");
            assert!(!libro.exists(), "{caso}: nada en el libro");
            fs::remove_dir_all(&dir).unwrap();
        }
        // Sin poder apuntarlo tampoco se cambia.
        let (dir, cinta, _) = cinta_sola("no_estrecha_sin_libro");
        assert!(estrecha::estrechar(&cinta, &dir).is_err());
        assert_eq!(modelo(&cinta), 3);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sin_hora_en_el_nombre_o_con_la_hora_en_el_futuro_no_se_retira() {
        let r = Retiro {
            libro: PathBuf::new(),
            conserva: Duration::ZERO,
            modelo4: None,
        };
        let h = |nombre: &str| Hora {
            dir: PathBuf::new(),
            nombre: nombre.into(),
            tgll: PathBuf::new(),
            clave: clave_de(nombre),
            gemelo: true,
        };
        assert!(!r.toca(&h("hour-manana-0001")));
        assert!(!r.toca(&h(&format!("hour-{}-0001", ms_de_hace(0)))));
        assert!(r.toca(&h(&format!("hour-{}-0001", ms_de_hace(2)))));
    }

    /// Milisegundos UTC de hace `horas` horas.
    fn ms_de_hace(horas: u32) -> u128 {
        (SystemTime::now() - HORA * horas)
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis()
    }

    #[test]
    fn separacion_sin_fondo_deja_todo() {
        let args = vec![
            "recompresor".to_string(),
            "vigilar".to_string(),
            "raiz".to_string(),
            "--registro".to_string(),
            "r".to_string(),
        ];
        let (resto, fondo) = separar_args_fondo(&args);
        assert_eq!(resto, args);
        assert!(fondo.is_empty());
    }

    #[test]
    fn separacion_con_los_cuatro() {
        let args = vec![
            "recompresor".to_string(),
            "vigilar".to_string(),
            "raiz".to_string(),
            "--fondo-prioridad".to_string(),
            "idle".to_string(),
            "--fondo-afinidad".to_string(),
            "ultimo".to_string(),
            "--fondo-eco".to_string(),
            "--fondo-pausa".to_string(),
            "C:/tmp/p.flag".to_string(),
        ];
        let (resto, fondo) = separar_args_fondo(&args);
        assert_eq!(resto, vec!["recompresor", "vigilar", "raiz"]);
        assert_eq!(fondo.len(), 7);
        let modo = modo_fondo::desde_args(fondo.iter().cloned()).expect("valido");
        assert_eq!(modo.prioridad, modo_fondo::Prioridad::Idle);
        assert!(modo.eco_qos);
    }

    #[test]
    fn separacion_con_uno_incompleto() {
        let args = vec![
            "x".to_string(),
            "--fondo-prioridad".to_string(),
            "idle".to_string(),
            "--fondo-afinidad".to_string(),
        ];
        let (_resto, fondo) = separar_args_fondo(&args);
        assert!(modo_fondo::desde_args(fondo.iter().cloned()).is_none());
    }

    #[test]
    fn separacion_con_valor_invalido() {
        let args = vec![
            "x".to_string(),
            "--fondo-prioridad".to_string(),
            "alto".to_string(),
            "--fondo-afinidad".to_string(),
            "ultimo".to_string(),
            "--fondo-eco".to_string(),
        ];
        let (_resto, fondo) = separar_args_fondo(&args);
        assert!(modo_fondo::desde_args(fondo.iter().cloned()).is_none());
    }

    #[test]
    fn espera_a_que_haya_ram_y_no_para_siempre() {
        let dir = std::env::temp_dir().join(format!("tgll2-ram-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let espera = |nombre: &str, libre: &dyn Fn(u32) -> Option<u64>| {
            let veces = std::cell::Cell::new(0);
            let reg = dir.join(nombre);
            let esperado = esperar_ram(
                Some(&reg),
                || {
                    veces.set(veces.get() + 1);
                    libre(veces.get())
                },
                |_| {},
            );
            let anotado = fs::read_to_string(&reg).unwrap_or_default();
            (esperado, anotado)
        };
        let (poca, sobra) = (Some(1 << 30), Some(3 << 30));
        assert_eq!(espera("sobra", &|_| sobra), (Duration::ZERO, String::new()));
        assert_eq!(espera("nose", &|_| None), (Duration::ZERO, String::new()));
        // A la tercera ya hay: un minuto, y queda dicho al empezar y al acabar.
        let (esperado, anotado) = espera("luego", &|n| if n < 3 { poca } else { sobra });
        assert_eq!(esperado, Duration::from_secs(60));
        assert_eq!(anotado.lines().count(), 2, "{anotado}");
        assert!(anotado.contains("espera_ram") && anotado.contains("\"segundos\":60"));
        // Si no llega nunca, a las dos horas trabaja igual.
        assert_eq!(espera("nunca", &|_| poca).0, ESPERA_RAM);
        fs::remove_dir_all(&dir).unwrap();
    }
}
