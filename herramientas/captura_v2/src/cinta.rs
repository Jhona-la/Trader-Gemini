//! Lector dual de cintas TGLL para captura_v2.
//!
//! Una hora de captura puede estar en el formato original TGLL0001
//! (`codec.rs`) o en el recomprimido TGLL0002 (`tgll2.rs`). Este modulo lee
//! los 8 primeros bytes, elige el decodificador por la cabecera y devuelve un
//! resumen comun (lineas, bytes y SHA-256 del JSONL original). Tambien
//! resuelve que archivo usar cuando existen las dos versiones de una hora:
//! solo prefiere el .tgll2 si su manifiesto acredita que la verificacion
//! contra disco dio identical=true y verified_from_disk=true.
//!
//! Los dos modulos se cargan con #[path] para que el archivo compile solo,
//! igual que tgll2.rs carga rc.rs: si el integrador ya declara `mod codec;`
//! o `mod tgll2;` en la raiz del crate, existen dos copias y ambas compilan.
//!
//! Requisito de compilacion: este archivo carga `codec.rs` y `tgll2.rs` del
//! mismo directorio con #[path]. `tgll2.rs` (y su `rc.rs`) no estan en el
//! arbol de 76ba81250: llegan con el recompresor r2 y hay que integrarlos
//! antes de declarar `mod cinta;`.
//!
//! Sin unwrap/expect fuera de las pruebas: todo dato invalido o archivo
//! ausente es Err(io::Error).

#[path = "codec.rs"]
mod codec;

#[path = "tgll2.rs"]
mod tgll2;

use serde_json::Value;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Cabecera del formato original.
const MAGIA_V1: &[u8; 8] = b"TGLL0001";
/// Cabecera del formato recomprimido.
const MAGIA_V2: &[u8; 8] = b"TGLL0002";
/// Bytes de cabecera que se leen antes de elegir decodificador.
const CABECERA: usize = 8;

/// Resultado comun de decodificar una cinta, sea TGLL0001 o TGLL0002.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resumen {
    /// Lineas JSONL escritas en el sumidero.
    pub lineas: u64,
    /// Bytes del JSONL original (los mismos que se escribieron).
    pub bytes: u64,
    /// SHA-256 en hexadecimal del JSONL original, verificado por el codec.
    pub sha256: String,
}

/// Decodifica `ruta` en `sumidero` eligiendo el codec por la cabecera.
///
/// Devuelve el resumen del JSONL original. Un archivo de menos de 8 bytes o
/// con una cabecera que no sea TGLL0001 ni TGLL0002 es `InvalidData` con un
/// mensaje que nombra lo encontrado.
pub fn decodificar(ruta: &Path, sumidero: &mut impl Write) -> io::Result<Resumen> {
    let mut archivo = File::open(ruta)?;
    let mut cabecera = [0u8; CABECERA];
    let mut leidos = 0;
    while leidos < CABECERA {
        match archivo.read(&mut cabecera[leidos..]) {
            Ok(0) => break,
            Ok(n) => leidos += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    if leidos < CABECERA {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "cinta: {} tiene {} bytes y no llega a la cabecera de {}",
                ruta.display(),
                leidos,
                CABECERA
            ),
        ));
    }
    // La cabecera ya leida se devuelve al flujo para que el codec vea el
    // archivo completo desde el primer byte.
    let flujo = io::Cursor::new(cabecera).chain(archivo);
    if &cabecera == MAGIA_V1 {
        let r = codec::decode(flujo, sumidero)?;
        Ok(Resumen {
            lineas: r.lines,
            bytes: r.raw_bytes,
            sha256: r.raw_sha256,
        })
    } else if &cabecera == MAGIA_V2 {
        exigir_manifiesto_v2(ruta)?;
        let r = tgll2::decode(flujo, sumidero)?;
        Ok(Resumen {
            lineas: r.lines,
            bytes: r.raw_bytes,
            sha256: r.raw_sha256,
        })
    } else {
        Err(magia_desconocida(&cabecera))
    }
}

/// Ruta de la cinta que conviene leer para una hora dada.
///
/// Decision D140a: el .tgll decodifica unas 5 veces mas rapido que el .tgll2
/// (19 s frente a 98 s por hora), asi que se prefiere mientras exista. Solo si
/// no hay .tgll se usa `<base>.tgll2`, y siempre que su `<base>.tgll2.json`
/// declare `identical=true` y `verified_from_disk=true`. Si no hay ninguna
/// cinta valida, error NotFound.
///
/// La firma devuelve `io::Result<PathBuf>` (no `PathBuf`) porque el encargo
/// pide error cuando no hay ninguna cinta: es la unica forma de cumplirlo sin
/// panic ni unwrap fuera de pruebas.
pub fn ruta_preferida(base_hora: &Path) -> io::Result<PathBuf> {
    let tgll = con_sufijo(base_hora, ".tgll");
    let tgll2 = con_sufijo(base_hora, ".tgll2");
    let manifiesto = con_sufijo(base_hora, ".tgll2.json");
    // D140a: el .tgll decodifica ~5x mas rapido, asi que se prefiere mientras
    // exista. El .tgll2 solo se usa si no hay .tgll y su manifiesto acredita
    // identical=true y verified_from_disk=true.
    if tgll.is_file() {
        return Ok(tgll);
    }
    if tgll2.is_file() && manifiesto_verificado(&manifiesto) {
        return Ok(tgll2);
    }
    let motivo = if tgll2.is_file() {
        "el .tgll2 existe pero su manifiesto no acredita identical=true y verified_from_disk=true"
    } else {
        "no existe ni el .tgll ni el .tgll2"
    };
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "cinta: no hay ruta preferida para {}: {}; se esperaba {} o {} valido",
            base_hora.display(),
            motivo,
            tgll.display(),
            tgll2.display()
        ),
    ))
}

/// D140a: una cinta TGLL0002 solo se decodifica si su manifiesto
/// (`<cinta>.json`, el mismo `<base>.tgll2.json` que mira ruta_preferida)
/// acredita identical=true y verified_from_disk=true. Si no, NotFound y no se
/// escribe nada en el sumidero.
fn exigir_manifiesto_v2(ruta: &Path) -> io::Result<()> {
    let manifiesto = con_sufijo(ruta, ".json");
    if manifiesto_verificado(&manifiesto) {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "cinta: {} es TGLL0002 y su manifiesto {} no acredita identical=true y verified_from_disk=true",
            ruta.display(),
            manifiesto.display()
        ),
    ))
}

/// Anade un sufijo al nombre completo de la base, sin tocar su extension.
fn con_sufijo(base: &Path, sufijo: &str) -> PathBuf {
    let mut nombre = base.as_os_str().to_os_string();
    nombre.push(sufijo);
    PathBuf::from(nombre)
}

/// true solo si el manifiesto se puede leer, es JSON y declara las dos
/// banderas de verificacion en true. Cualquier otro caso es false: la cinta
/// recomprimida no se usa y ruta_preferida devuelve NotFound (solo se consulta
/// cuando no hay .tgll).
fn manifiesto_verificado(ruta: &Path) -> bool {
    let texto = match fs::read_to_string(ruta) {
        Ok(t) => t,
        Err(_) => return false,
    };
    let doc: Value = match serde_json::from_str(&texto) {
        Ok(v) => v,
        Err(_) => return false,
    };
    doc.get("identical").and_then(Value::as_bool) == Some(true)
        && doc.get("verified_from_disk").and_then(Value::as_bool) == Some(true)
}

/// Error de cabecera desconocida, con los bytes encontrados en hexadecimal.
fn magia_desconocida(cabecera: &[u8; CABECERA]) -> io::Error {
    let hex: Vec<String> = cabecera.iter().map(|b| format!("{b:02X}")).collect();
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "cinta: cabecera desconocida [{}]; se esperaba TGLL0001 o TGLL0002",
            hex.join(" ")
        ),
    )
}

#[cfg(test)]
mod pruebas {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::time::{SystemTime, UNIX_EPOCH};

    /// JSONL de muestra con la forma real de la captura (claves en orden
    /// alfabetico y payload como texto JSON escapado).
    const JSONL: &str = concat!(
        r#"{"connection":1,"depth_generation":null,"ingest_seq":7,"kind":"frame","payload":"{\"stream\":\"btcusdt@depth@100ms\",\"data\":{\"e\":\"depthUpdate\",\"E\":1794690000123}}","recv_mono_ns":5,"recv_utc_ms":1794690000125,"route":"public","seq":3,"stream":"btcusdt@depth@100ms","symbol":"BTCUSDT"}"#,
        "\n",
        r#"{"connection":1,"depth_generation":null,"ingest_seq":8,"kind":"frame","payload":"{\"stream\":\"btcusdt@aggTrade\",\"data\":{\"e\":\"aggTrade\",\"E\":1794690000223}}","recv_mono_ns":6,"recv_utc_ms":1794690000225,"route":"public","seq":4,"stream":"btcusdt@aggTrade","symbol":"BTCUSDT"}"#,
        "\n",
    );

    /// Directorio temporal unico por prueba; se borra al final.
    fn dir_temporal(nombre: &str) -> PathBuf {
        let marca = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "cinta_pruebas_{}_{}_{}",
            std::process::id(),
            marca,
            nombre
        ));
        fs::create_dir_all(&dir).expect("crear directorio temporal");
        dir
    }

    fn escribir(ruta: &Path, bytes: &[u8]) {
        fs::write(ruta, bytes).expect("escribir archivo de prueba");
    }

    fn codificar_v1(jsonl: &str) -> Vec<u8> {
        const P: codec::Params = codec::Params {
            zstd_level: 3,
            block_raw_bytes: 64,
            window_log: 20,
        };
        let mut salida = Vec::new();
        codec::encode(jsonl.as_bytes(), &mut salida, P).expect("encode TGLL0001");
        salida
    }

    fn codificar_v2(jsonl: &str) -> Vec<u8> {
        let mut salida = Vec::new();
        tgll2::encode(io::Cursor::new(jsonl.as_bytes()), &mut salida).expect("encode TGLL0002");
        salida
    }

    #[test]
    fn mismo_jsonl_en_los_dos_formatos_da_el_mismo_resumen() {
        let dir = dir_temporal("dual");
        let ruta_v1 = dir.join("hora.tgll");
        let ruta_v2 = dir.join("hora.tgll2");
        escribir(&ruta_v1, &codificar_v1(JSONL));
        escribir(&ruta_v2, &codificar_v2(JSONL));
        escribir(
            &con_sufijo(&ruta_v2, ".json"),
            br#"{"identical":true,"verified_from_disk":true}"#,
        );

        let mut salida_v1 = Vec::new();
        let mut salida_v2 = Vec::new();
        let resumen_v1 = decodificar(&ruta_v1, &mut salida_v1).expect("decodificar TGLL0001");
        let resumen_v2 = decodificar(&ruta_v2, &mut salida_v2).expect("decodificar TGLL0002");

        assert_eq!(resumen_v1, resumen_v2, "el resumen difiere entre formatos");
        assert_eq!(resumen_v1.lineas, 2);
        assert_eq!(resumen_v1.bytes, JSONL.len() as u64);
        assert_eq!(
            resumen_v1.sha256,
            format!("{:x}", Sha256::digest(JSONL.as_bytes()))
        );
        assert_eq!(salida_v1, JSONL.as_bytes());
        assert_eq!(salida_v2, JSONL.as_bytes());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ruta_preferida_exige_manifiesto_verificado() {
        let dir = dir_temporal("ruta");
        let base = dir.join("hour-1");
        let tgll = con_sufijo(&base, ".tgll");
        let tgll2 = con_sufijo(&base, ".tgll2");
        let manifiesto = con_sufijo(&base, ".tgll2.json");
        escribir(&tgll, b"cinta original");
        escribir(&tgll2, b"cinta recomprimida");

        // Con .tgll presente, gana el .tgll siempre (D140a: 5x mas rapido),
        // aunque el manifiesto del .tgll2 sea valido.
        escribir(
            &manifiesto,
            br#"{"identical":true,"verified_from_disk":true}"#,
        );
        assert_eq!(ruta_preferida(&base).expect("con tgll gana tgll"), tgll);
        escribir(
            &manifiesto,
            br#"{"identical":false,"verified_from_disk":true}"#,
        );
        assert_eq!(ruta_preferida(&base).expect("tgll ignora manifiesto"), tgll);

        // Sin .tgll, gana el .tgll2 solo con manifiesto valido.
        let base_solo_v2 = dir.join("hour-2");
        let tgll2_solo = con_sufijo(&base_solo_v2, ".tgll2");
        let manifiesto_solo = con_sufijo(&base_solo_v2, ".tgll2.json");
        escribir(&tgll2_solo, b"cinta recomprimida");
        let error = ruta_preferida(&base_solo_v2).expect_err("sin manifiesto debe fallar");
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        escribir(
            &manifiesto_solo,
            br#"{"identical":false,"verified_from_disk":true}"#,
        );
        let error = ruta_preferida(&base_solo_v2).expect_err("manifiesto invalido debe fallar");
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        escribir(
            &manifiesto_solo,
            br#"{"identical":true,"verified_from_disk":true}"#,
        );
        assert_eq!(
            ruta_preferida(&base_solo_v2).expect("solo tgll2 valido"),
            tgll2_solo
        );

        // Ninguna de las dos: error NotFound.
        let base_vacia = dir.join("hour-3");
        let error = ruta_preferida(&base_vacia).expect_err("deberia faltar la cinta");
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn magia_desconocida_es_error_claro() {
        let dir = dir_temporal("magia");
        let ruta = dir.join("rara.tgll");
        escribir(&ruta, b"TGLL0003 con datos");
        let error = decodificar(&ruta, &mut io::sink()).expect_err("deberia rechazar la cabecera");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        let texto = error.to_string();
        assert!(
            texto.contains("TGLL0001"),
            "mensaje sin la cabecera esperada: {texto}"
        );
        assert!(
            texto.contains("TGLL0002"),
            "mensaje sin la cabecera esperada: {texto}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn archivo_mas_corto_que_la_cabecera_es_error() {
        let dir = dir_temporal("corto");
        let ruta = dir.join("corta.tgll");
        escribir(&ruta, b"TGLL");
        let error =
            decodificar(&ruta, &mut io::sink()).expect_err("deberia rechazar el archivo corto");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(
            error.to_string().contains("cabecera"),
            "mensaje poco claro: {error}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ruta_preferida_rechaza_manifiesto_que_no_acredita() {
        let dir = dir_temporal("ruta2");
        let base = dir.join("hour-4");
        let manifiesto = con_sufijo(&base, ".tgll2.json");
        escribir(&con_sufijo(&base, ".tgll2"), b"cinta recomprimida");
        for texto in [
            br#"{"identical":true,"verified_from_disk":false}"#.as_slice(),
            br#"{"identical":false,"verified_from_disk":false}"#.as_slice(),
            b"no es json".as_slice(),
            b"\xff\xfe".as_slice(),
            br#"["identical"]"#.as_slice(),
            br#"{"identical":"true","verified_from_disk":true}"#.as_slice(),
            br#"{"identical":true}"#.as_slice(),
        ] {
            escribir(&manifiesto, texto);
            let error = ruta_preferida(&base).expect_err("manifiesto que no acredita debe fallar");
            assert_eq!(
                error.kind(),
                io::ErrorKind::NotFound,
                "manifiesto: {texto:?}"
            );
        }
        let base_solo_v1 = dir.join("hour-5");
        let tgll_solo = con_sufijo(&base_solo_v1, ".tgll");
        escribir(&tgll_solo, b"cinta original");
        assert_eq!(
            ruta_preferida(&base_solo_v1).expect("solo tgll gana tgll"),
            tgll_solo
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn decodificar_rechaza_tgll2_sin_manifiesto_verificado() {
        let dir = dir_temporal("sinmanifiesto");
        let ruta_v2 = dir.join("hora.tgll2");
        let manifiesto = con_sufijo(&ruta_v2, ".json");
        escribir(&ruta_v2, &codificar_v2(JSONL));
        let mut salida = Vec::new();
        let error = decodificar(&ruta_v2, &mut salida).expect_err("sin manifiesto debe fallar");
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        escribir(
            &manifiesto,
            br#"{"identical":true,"verified_from_disk":false}"#,
        );
        let error = decodificar(&ruta_v2, &mut salida).expect_err("sin verificar debe fallar");
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert!(salida.is_empty(), "no debe escribir nada sin verificar");
        let _ = fs::remove_dir_all(&dir);
    }
}
