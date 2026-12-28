//! Pasa al modelo 4 las horas que ya solo quedan en TGLL0002: el mismo
//! contenedor y alrededor de una quinta parte menos.
//!
//! Es la unica copia de la hora, asi que la regla es la del retiro: la nueva se
//! escribe al lado, se vuelve a leer DESDE DISCO, tiene que dar el mismo JSONL
//! (SHA256, bytes y lineas del manifiesto) y se apunta en el libro. Solo
//! entonces ocupa el sitio de la vieja, de una vez.
//!
//! Si todo se corta entre cambiar el archivo y su manifiesto, la vez siguiente
//! lo encuentra ya en el modelo 4: lo comprueba y escribe el manifiesto.
//!
//! Un programa compilado antes del modelo 4 no abre estas cintas ("version del
//! modelo 3 esperada") y leerlas cuesta alrededor del doble: por eso se pide
//! con --modelo4-h y es para las viejas.

use super::{
    agregar_a_registro, clave_de, decodificar_y_comparar, err, escribir_manifiesto,
    retiro::{en_cadena, en_ms, es_el_de_su_recibo, leer_json},
    sha_archivo, termino_hace, tgll2,
};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{self, BufReader, BufWriter},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

/// Las horas de `raiz` que terminaron hace `edad` o mas y ya no tienen su
/// TGLL0001, de la mas vieja a la mas nueva, sin las `vistas`.
pub(super) fn candidatas(
    raiz: &Path,
    edad: Duration,
    vistas: &HashSet<PathBuf>,
) -> io::Result<Vec<PathBuf>> {
    let mut v = Vec::new();
    for corrida in fs::read_dir(raiz)?.flatten().filter(|c| c.path().is_dir()) {
        for f in fs::read_dir(corrida.path())?.flatten() {
            let (cinta, nombre) = (f.path(), f.file_name());
            let Some(base) = nombre.to_str().and_then(|n| n.strip_suffix(".tgll2")) else {
                continue;
            };
            let clave = clave_de(base);
            if termino_hace(clave, edad)
                && !vistas.contains(&cinta)
                && !cinta.with_extension("tgll").exists()
            {
                v.push((clave, cinta));
            }
        }
    }
    v.sort();
    Ok(v.into_iter().map(|(_, cinta)| cinta).collect())
}

/// Pasa una hora al modelo 4 y pone su manifiesto al dia. Devuelve la linea del
/// libro, o None si ya estaba hecha.
pub(super) fn estrechar(cinta: &Path, libro: &Path) -> io::Result<Option<Value>> {
    let no = |que: &str| err(format!("{}: {que}; se queda como estaba", cinta.display()));
    let ruta_manifiesto = cinta.with_extension("tgll2.json");
    let mut manifiesto = leer_json(&ruta_manifiesto)?;
    let cambiada = tgll2::modelo_de(File::open(cinta)?)? == tgll2::MODELO_4;
    if cambiada && manifiesto["modelo"] == tgll2::MODELO_4 {
        return Ok(None);
    }
    let (Some(sha), Some(bytes), Some(lineas), true) = (
        manifiesto["raw_jsonl_sha256"].as_str(),
        manifiesto["raw_jsonl_bytes"].as_u64(),
        manifiesto["rows"].as_u64(),
        manifiesto["identical"] == true && manifiesto["verified_from_disk"] == true,
    ) else {
        return Err(no("su manifiesto no acredita la hora"));
    };

    let tmp = cinta.with_extension("tgll2.tmp");
    let nueva = if cambiada { cinta } else { &tmp };
    let antes = json!({"bytes": manifiesto["bytes"], "sha256": manifiesto["sha256"]});
    let hecho = (|| {
        if !cambiada {
            if !es_el_de_su_recibo(cinta, &manifiesto)? {
                return Err(no("no es el archivo de su manifiesto"));
            }
            let entrada = BufReader::with_capacity(1 << 22, File::open(cinta)?);
            let mut salida = BufWriter::with_capacity(1 << 22, File::create(&tmp)?);
            en_cadena(
                |w| tgll2::decode(entrada, w),
                |r| {
                    let r = BufReader::with_capacity(1 << 22, r);
                    tgll2::encode_con(tgll2::MODELO_4, r, &mut salida)
                },
            )?;
            salida
                .into_inner()
                .map_err(|e| e.into_error())?
                .sync_all()?;
        }
        decodificar_y_comparar(nueva, sha, bytes, lineas)?;
        let ocupa = fs::metadata(nueva)?.len();
        if !cambiada && antes["bytes"].as_u64().is_none_or(|b| ocupa >= b) {
            return Err(no("en el modelo 4 no ocupa menos"));
        }
        let linea = json!({
            "evento": "modelo4",
            "utc_ms": en_ms(SystemTime::now()),
            "cinta": cinta.display().to_string(),
            "antes": antes,
            "ahora": {"bytes": ocupa, "sha256": sha_archivo(nueva)?},
            "raw_jsonl_sha256": sha,
            "rows": lineas,
        });
        agregar_a_registro(libro, &linea)?;
        if !cambiada {
            fs::rename(&tmp, cinta)?;
        }
        Ok(linea)
    })();
    if hecho.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    let linea: Value = hecho?;
    for campo in ["bytes", "sha256"] {
        manifiesto[campo] = linea["ahora"][campo].clone();
    }
    manifiesto["modelo"] = json!(tgll2::MODELO_4);
    manifiesto["en_el_modelo_3"] = antes;
    escribir_manifiesto(&ruta_manifiesto, &manifiesto)?;
    Ok(Some(linea))
}
