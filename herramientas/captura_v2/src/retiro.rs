//! Retirada del TGLL0001 de una hora que su TGLL0002 ya sabe rehacer byte a
//! byte, y la vuelta atras.
//!
//! recomprimir deja la hora en la mitad, pero mientras el TGLL0001 siga al lado
//! el disco paga las dos copias. La regla es la de siempre: antes de borrar el
//! original se rehace y se compara su SHA256; si cambia un solo bit, no se
//! borra. retirar exige, en este orden:
//!   1) la hora esta cerrada (sin .jsonl.gz) y los recibos de las dos copias
//!      hablan del mismo JSONL y del mismo TGLL0001;
//!   2) los dos archivos EN DISCO son los de sus recibos (bytes y SHA256);
//!   3) se exige la receta actual completa y una vuelta exacta con ella.
//!      Sin constancia de los mismos parámetros se repite la vuelta;
//!   4) una linea "intencion" en el libro, asentada en disco, ANTES de borrar;
//!   5) se borra solo el .tgll: el .tgll2, los recibos y el manifiesto quedan;
//!   6) una linea "retirado" en el libro.
//!
//! Si algo de 1 a 4 falla, error y el .tgll sigue en su sitio. Una "intencion"
//! sin su "retirado" es un corte entre 4 y 6: manda lo que haya en disco.
//!
//! restaurar es la vuelta: escribe en otra ruta el mismo .tgll, bit a bit, con
//! la receta que la captura dejo en el recode.json.

use super::{
    EscritorCanal, Huella, LectorCanal, agregar_a_registro, codec, err, sha_archivo, tgll2,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufReader, BufWriter, Write},
    path::Path,
    sync::mpsc,
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// Campos que los dos recibos deben decir igual: (recode.json, tgll2.json).
const COMUNES: [(&str, &str); 6] = [
    ("file", "source_file"),
    ("bytes", "source_bytes"),
    ("sha256", "source_sha256"),
    ("raw_jsonl_bytes", "raw_jsonl_bytes"),
    ("raw_jsonl_sha256", "raw_jsonl_sha256"),
    ("rows", "rows"),
];

pub(super) fn en_ms(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

pub(super) fn leer_json(ruta: &Path) -> io::Result<Value> {
    fs::read(ruta)
        .and_then(|b| serde_json::from_slice(&b).map_err(io::Error::from))
        .map_err(|e| err(format!("{}: {e}", ruta.display())))
}

/// true si el archivo en disco tiene los bytes y el SHA256 que dice su recibo.
pub(super) fn es_el_de_su_recibo(ruta: &Path, recibo: &Value) -> io::Result<bool> {
    Ok(recibo["bytes"].as_u64() == Some(fs::metadata(ruta)?.len())
        && recibo["sha256"].as_str() == Some(sha_archivo(ruta)?.as_str()))
}

/// Con que parametros escribio la captura el TGLL0001 (store::recode los deja
/// en el recode.json). Sin ellos no hay vuelta exacta.
pub(super) fn receta(recode: &Value) -> io::Result<codec::Params> {
    let campo = |k: &str| {
        recode[k]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| err(format!("recode.json sin {k} valido: no hay receta")))
    };
    Ok(codec::Params {
        zstd_level: i32::try_from(campo("zstd_level")?)
            .map_err(|_| err("recode.json con zstd_level fuera de rango".into()))?,
        window_log: campo("zstd_window_log")?,
        block_raw_bytes: campo("block_raw_bytes")? as usize,
    })
}

/// Los parámetros que realmente recibió el codificador en la vuelta.
pub(super) fn receta_de_vuelta(p: codec::Params) -> Value {
    json!({
        "zstd_level": p.zstd_level,
        "zstd_window_log": p.window_log,
        "block_raw_bytes": p.block_raw_bytes,
    })
}

/// Une al que lee con el que escribe sin pasar el JSONL por el disco: un hilo
/// hace `leer` hacia un canal acotado y este hace `escribir` desde el.
pub(super) fn en_cadena<A: Send, B>(
    leer: impl FnOnce(&mut EscritorCanal) -> io::Result<A> + Send,
    escribir: impl FnOnce(LectorCanal) -> io::Result<B>,
) -> io::Result<(A, B)> {
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(8);
    let (leido, escrito) = thread::scope(|s| {
        let hilo = s.spawn(move || {
            let mut w = EscritorCanal {
                tx,
                buf: Vec::with_capacity(4 << 20),
            };
            let r = leer(&mut w)?;
            w.flush()?;
            Ok(r)
        });
        // escribir se queda con el receptor: al volver, bien o mal, lo suelta y
        // el hilo que lee no puede quedarse esperando sitio en el canal.
        let escrito = escribir(LectorCanal {
            rx,
            buf: Vec::new(),
            pos: 0,
        });
        let leido = hilo
            .join()
            .unwrap_or_else(|_| Err(err("el hilo que lee la hora".into())));
        (leido, escrito)
    });
    match (leido, escrito) {
        (Ok(l), Ok(e)) => Ok((l, e)),
        // Canal cerrado: el fallo de verdad es el del que escribe.
        (Err(l), Err(e)) if l.kind() == io::ErrorKind::BrokenPipe => Err(e),
        (Err(e), _) | (_, Err(e)) => Err(e),
    }
}

/// Lee un TGLL0002 DESDE DISCO, lo decodifica entero y con esas lineas rehace
/// el TGLL0001 en `salida`. Un hilo decodifica y este codifica. Devuelve el
/// informe del JSONL que paso por el medio, con las cuentas del lector y las
/// del codificador comparadas entre si.
pub(super) fn rehacer(
    origen: &Path,
    p: codec::Params,
    salida: impl Write,
) -> io::Result<codec::Report> {
    let entrada = BufReader::with_capacity(1 << 22, fs::File::open(origen)?);
    let (l, h) = en_cadena(
        |w| tgll2::decode(entrada, w),
        |r| codec::encode(r, salida, p),
    )?;
    if (l.raw_sha256.as_str(), l.raw_bytes, l.lines)
        != (h.raw_sha256.as_str(), h.raw_bytes, h.lines)
    {
        return Err(err(format!(
            "{}: el lector y el codificador no vieron el mismo JSONL",
            origen.display()
        )));
    }
    Ok(h)
}

/// Retira el TGLL0001 de una hora con los seis pasos de la cabecera. Devuelve
/// la linea "intencion" del libro.
pub(super) fn retirar(tgll1: &Path, libro: &Path) -> io::Result<Value> {
    let no = |que: &str| err(format!("{}: {que}; no se retira", tgll1.display()));
    let junto = |extension: &str| tgll1.with_extension(extension);

    // 1. La hora esta cerrada y los recibos hablan de lo mismo.
    if junto("jsonl.gz").exists() {
        return Err(no("su .jsonl.gz sigue al lado: la hora no esta cerrada"));
    }
    let recode = leer_json(&junto("recode.json"))?;
    let gemelo = leer_json(&junto("tgll2.json"))?;
    if recode["identical"] != true
        || recode["format"] != "TGLL0001"
        || gemelo["identical"] != true
        || gemelo["verified_from_disk"] != true
        || gemelo["format"] != "TGLL0002"
        || COMUNES
            .iter()
            .any(|(r, g)| recode[r].is_null() || recode[r] != gemelo[g])
    {
        return Err(no("los recibos de las dos copias no cuadran"));
    }

    // 2. Los archivos en disco son los de los recibos.
    let queda = junto("tgll2");
    if !es_el_de_su_recibo(tgll1, &recode)? {
        return Err(no("el .tgll no es el de su recibo"));
    }
    if !es_el_de_su_recibo(&queda, &gemelo)? {
        return Err(no("el .tgll2 no es el de su manifiesto"));
    }

    // 3. La huella por sí sola no acredita la receta que queda en disco.
    let actual = receta(&recode)?;
    let es_el_mismo =
        |sha: &Value, bytes: &Value| *sha == recode["sha256"] && *bytes == recode["bytes"];
    let ya_comprobado = gemelo["retorno_tgll1_receta"] == receta_de_vuelta(actual)
        && es_el_mismo(
            &gemelo["retorno_tgll1_sha256"],
            &gemelo["retorno_tgll1_bytes"],
        );
    let t = Instant::now();
    if !ya_comprobado {
        let mut hu = Huella::nuevo();
        rehacer(&queda, actual, &mut hu)?;
        if !es_el_mismo(&json!(hu.hex()), &json!(hu.bytes)) {
            return Err(no("el TGLL0002 no rehace el mismo TGLL0001"));
        }
    }

    // 4. Al libro, y asentado, antes de tocar nada.
    let ruta = tgll1.display().to_string();
    let intencion = json!({
        "evento": "intencion",
        "utc_ms": en_ms(SystemTime::now()),
        "tgll": ruta,
        "bytes": recode["bytes"],
        "sha256": recode["sha256"],
        "modificado_utc_ms": fs::metadata(tgll1)?.modified().map(en_ms)?,
        "queda": queda.display().to_string(),
        "queda_bytes": gemelo["bytes"],
        "queda_sha256": gemelo["sha256"],
        "raw_jsonl_sha256": recode["raw_jsonl_sha256"],
        "rows": recode["rows"],
        "vuelta": if ya_comprobado { "comprobada al recomprimir" } else { "comprobada ahora" },
        "vuelta_s": t.elapsed().as_secs_f64(),
    });
    agregar_a_registro(libro, &intencion)?;

    // 5 y 6. Borrar solo el .tgll y dejar constancia.
    // El cotejo y el asiento pueden tardar. Si cambió alguno de los dos recibos, conservar la cinta.
    if leer_json(&junto("recode.json"))? != recode {
        return Err(no("cambió el recode.json durante la comprobación"));
    }
    if leer_json(&junto("tgll2.json"))? != gemelo {
        return Err(no("cambió el tgll2.json durante la comprobación"));
    }
    fs::remove_file(tgll1)?;
    let retirado = json!({
        "evento": "retirado",
        "utc_ms": en_ms(SystemTime::now()),
        "tgll": ruta,
        "bytes": recode["bytes"],
    });
    agregar_a_registro(libro, &retirado)?;
    Ok(intencion)
}

/// La vuelta: escribe en `salida` el TGLL0001 exacto de una hora a partir de su
/// TGLL0002 y del recode.json que quedo al lado. No sobreescribe: si `salida`
/// existe, error. Si lo escrito no es el de su recibo, borra solo eso.
pub(super) fn restaurar(origen: &Path, salida: &Path) -> io::Result<Value> {
    let recode = leer_json(&origen.with_extension("recode.json"))?;
    let p = receta(&recode)?;
    let f = fs::File::create_new(salida)?;
    let escrito = (|| {
        let mut w = BufWriter::with_capacity(1 << 22, f);
        rehacer(origen, p, &mut w)?;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        if es_el_de_su_recibo(salida, &recode)? {
            Ok(())
        } else {
            Err(err(format!(
                "{}: lo rehecho no es el TGLL0001 de su recibo",
                origen.display()
            )))
        }
    })();
    if let Err(e) = escrito {
        let _ = fs::remove_file(salida);
        return Err(e);
    }
    Ok(json!({
        "restaurado": salida.display().to_string(),
        "bytes": recode["bytes"],
        "sha256": recode["sha256"],
        "rows": recode["rows"],
    }))
}
