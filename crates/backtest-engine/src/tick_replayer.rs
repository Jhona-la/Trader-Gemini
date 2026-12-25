//! High-performance memory-mapped binary tick replayer.
//!
//! R2.4 — Formato versionado: los archivos nuevos comienzan con un header
//! `magic (8 bytes "TGMTICK1")`. Un archivo con otro magic, otra versión o un
//! tamaño no múltiplo del registro se RECHAZA con error explícito — antes un
//! lector compilado contra otra versión de `BinTick` deserializaba basura en
//! silencio. Los archivos legacy sin header (todo el histórico actual) se
//! aceptan con la marca de compatibilidad y una única advertencia por archivo.

use quantum_arena::TickEvent;
use std::path::Path;

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct BinTick {
    pub timestamp: u64,
    pub bid_price: f64,
    pub ask_price: f64,
    pub bid_qty: f64,
    pub ask_qty: f64,
}

/// Magic + versión del formato en un solo literal de 8 bytes.
///
/// D-721 (DÉCIMA OLA · auditoría integral): EL MAGIC DICE EL ORIGEN, NO SÓLO LA
/// VERSIÓN. La corrección de D-691 hizo que el forense distinguiera «datos
/// reales» de «velas expandidas» POR LA CABECERA, pero `parquet_to_bin` —el
/// generador sintético cuyo no-causalidad motivó D-691— escribía exactamente el
/// mismo literal que el tape de aggTrades reales. Hoy acierta por accidente
/// (los ficheros sintéticos en disco son legado sin cabecera); en cuanto se
/// regeneren —y el propio lector se lo pide al operador— el forense declararía
/// «versionado» un fichero sintético y toda la advertencia de D-691 se apagaría.
/// Ahora hay dos magics del mismo tamaño y los lectores aceptan ambos.
pub const TICK_MAGIC: &[u8; 8] = b"TGMTICK1";

/// Tape de aggTrades REALES del exchange (alias explícito de `TICK_MAGIC`, que
/// es el que ya escribe `binance_vision_sync`).
pub const TICK_MAGIC_REAL: &[u8; 8] = TICK_MAGIC;

/// Velas expandidas a subticks por `parquet_to_bin`: NO son ticks (D-691).
pub const TICK_MAGIC_SYNTH: &[u8; 8] = b"TGMSYNT1";

/// El tope cubre el original entero, incluidos los ocho bytes de cabecera.
pub fn tope_cinta(args: &[String]) -> Result<u64, String> {
    let maximo = match args.iter().position(|a| a == "--max-records") {
        Some(i) => args
            .get(i + 1)
            .and_then(|n| n.parse::<u64>().ok())
            .filter(|&n| n > 0)
            .ok_or("--max-records requiere un entero positivo")?,
        None => 2_000_000,
    };
    maximo
        .checked_mul(crate::label_evidence::RECORD_BYTES as u64)
        .and_then(|n| n.checked_add(TICK_MAGIC.len() as u64))
        .ok_or_else(|| "Presupuesto de cinta fuera de rango".to_string())
}

/// TGMTICK1 también transporta aggTrades con cantidades sintéticas. Sólo el manifiesto
/// de l2-to-tgmtick1 identifica las cotizaciones de un tramo concreto.
pub fn libro_observado(ruta: &Path, simbolo: &str, bytes: &[u8]) -> bool {
    let Some(nombre) = ruta.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let Ok(archivo) = std::fs::File::open(ruta.with_file_name("TGMTICK1.manifest.json")) else {
        return false;
    };
    use std::io::Read;
    let mut lector = std::io::BufReader::new(archivo).take(16 * 1024 * 1024 + 1);
    let Ok(sello) = serde_json::from_reader(&mut lector) else {
        return false;
    };
    lector.limit() > 0 && coincide_libro(&sello, nombre, simbolo, bytes)
}

fn coincide_libro(sello: &serde_json::Value, nombre: &str, simbolo: &str, bytes: &[u8]) -> bool {
    use sha2::{Digest, Sha256};
    let Ok((TickOrigin::Real, cuerpo)) = try_cuerpo_de_ticks(bytes) else {
        return false;
    };
    let registro = crate::label_evidence::RECORD_BYTES;
    if sello["schema"] != 1
        || sello["format"] != "TGMTICK1"
        || sello["representation"] != "observed_l1_quotes"
        || sello["endianness"] != "little"
        || sello["record_bytes"] != registro as u64
    {
        return false;
    }
    let Some(simbolos) = sello["symbols"].as_array() else {
        return false;
    };
    simbolos.iter().any(|s| {
        s["symbol"] == simbolo
            && s["parts"].as_array().is_some_and(|partes| {
                partes.iter().any(|p| {
                    p["file"] == nombre
                        && p["bytes"] == bytes.len() as u64
                        && p["rows"] == (cuerpo.len() / registro) as u64
                        && p["sha256"] == format!("{:x}", Sha256::digest(bytes))
                })
            })
    })
}

/// Origen declarado por la cabecera de un fichero de ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickOrigin {
    /// aggTrades reales del exchange.
    Real,
    /// Velas expandidas: microestructura fabricada (D-691).
    Sintetico,
    /// Legado sin cabecera: origen desconocido, se trata como sintético.
    LegadoSinCabecera,
}

/// LG-15 (Línea G) — CUERPO DE UN FICHERO DE TICKS SIN SU CABECERA.
///
/// `evolver` y `evolution` mapeaban `data/{SYM}_ticks.bin` desde el byte 0 e
/// ignoraban la cabecera de 8 B (`TGMSYNT1`/`TGMTRAW…`): cada registro salía
/// desplazado (timestamp = bits de una cantidad, bid ≈ 1e-311, ask = bid real)
/// y el flujo se ordenaba por cantidad, no por tiempo; el evolver promovía el
/// genoma que mejor operaba esa basura. Devuelve el origen y los bytes de los
/// registros, ya sin cabecera.
pub fn try_cuerpo_de_ticks(bytes: &[u8]) -> std::io::Result<(TickOrigin, &[u8])> {
    let (origen, cabecera) = TickOrigin::try_from_header(bytes)?;
    let cuerpo = &bytes[cabecera..];
    validate_alignment(cuerpo.len(), Path::new("cuerpo_de_ticks"))?;
    Ok((origen, cuerpo))
}

/// Compatibilidad fail-closed: un llamante antiguo tampoco acepta otro formato.
pub fn cuerpo_de_ticks(bytes: &[u8]) -> std::io::Result<(TickOrigin, &[u8])> {
    try_cuerpo_de_ticks(bytes)
}

impl TickOrigin {
    /// Lee el origen de los primeros bytes de un fichero de ticks.
    pub fn try_from_header(bytes: &[u8]) -> std::io::Result<(TickOrigin, usize)> {
        crate::input_format::require_tick_input(bytes)?;
        Ok(if bytes.len() >= 8 && &bytes[..8] == TICK_MAGIC_REAL {
            (TickOrigin::Real, 8)
        } else if bytes.len() >= 8 && &bytes[..8] == TICK_MAGIC_SYNTH {
            (TickOrigin::Sintetico, 8)
        } else {
            (TickOrigin::LegadoSinCabecera, 0)
        })
    }

    pub fn from_header(bytes: &[u8]) -> std::io::Result<(TickOrigin, usize)> {
        Self::try_from_header(bytes)
    }

    pub fn descripcion(self) -> &'static str {
        match self {
            TickOrigin::Real => "aggTrades REALES del exchange (TGMTRAW/TGMTICK1)",
            TickOrigin::Sintetico => {
                "VELAS EXPANDIDAS por parquet_to_bin — microestructura fabricada (D-691)"
            }
            TickOrigin::LegadoSinCabecera => {
                "legado SIN cabecera: origen desconocido, se asume sintético (D-691)"
            }
        }
    }

    /// ¿Sirve para dictar un veredicto sobre microestructura?
    pub fn es_real(self) -> bool {
        matches!(self, TickOrigin::Real)
    }
}

fn validate_alignment(len: usize, path: &Path) -> std::io::Result<()> {
    let tick_size = std::mem::size_of::<BinTick>();
    if len % tick_size != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "{}: tamaño {} no es múltiplo del registro de {} bytes — archivo corrupto o de otro formato",
                path.display(),
                len,
                tick_size
            ),
        ));
    }
    Ok(())
}

pub fn load_binary_ticks(path: &Path, coin_id: usize) -> std::io::Result<Vec<TickEvent>> {
    load_binary_ticks_with_limit(path, coin_id, None)
}

/// Load the same first `max_ticks` events as the complete loader, without
/// allocating or converting the remaining records. Zero returns an empty Vec
/// after validating the tape's header/alignment, including the unselected tail.
/// The file stays memory-mapped; iteration touches only the selected records.
pub fn load_binary_ticks_prefix(
    path: &Path,
    coin_id: usize,
    max_ticks: usize,
) -> std::io::Result<Vec<TickEvent>> {
    load_binary_ticks_with_limit(path, coin_id, Some(max_ticks))
}

fn load_binary_ticks_with_limit(
    path: &Path,
    coin_id: usize,
    max_ticks: Option<usize>,
) -> std::io::Result<Vec<TickEvent>> {
    // TGB-C: `path` es la cinta LÓGICA. Si el `.bin` no existe (NotFound y sólo NotFound), se usa
    // `path + ".tgb"`, restituido y verificado entero (SHA-256 del original incluido) ANTES de parsear un solo
    // registro; si existen los dos, manda el `.bin`. El `.bin` sigue mapeado en memoria, sin copia.
    let tape = tick_tape::logica::open_logical_tape(path, tick_tape::tgb::Presupuesto::sin_tope())?;
    let bytes = tape.as_bytes();
    let tick_size = std::mem::size_of::<BinTick>();
    let (_, header_len) = TickOrigin::try_from_header(bytes)?;

    let (data_ptr, data_len, legacy): (usize, usize, bool) = if header_len == TICK_MAGIC.len() {
        // Formato versionado: header de 8 bytes + registros alineados.
        validate_alignment(bytes.len() - 8, path)?;
        (8, bytes.len() - 8, false)
    } else {
        // Legacy sin header (histórico pre-R2.4): compatible, advertido.
        validate_alignment(bytes.len(), path)?;
        (0, bytes.len(), true)
    };

    if legacy {
        eprintln!(
            "⚠️ [TICK-REPLAYER] {} en formato LEGACY sin header — regenerar con parquet_to_bin para versionado (R2.4).",
            path.display()
        );
    }

    let total_ticks = data_len / tick_size;
    let num_ticks = max_ticks.map_or(total_ticks, |limit| total_ticks.min(limit));
    // TGB-C: cada campo se lee con `from_le_bytes`/`from_bits` (mismos bits que el cast `repr(C)` anterior en
    // little-endian), sin depender de la alineación del respaldo: un original vacío no tiene puntero alineado.
    let registros = &bytes[data_ptr..data_ptr + num_ticks * tick_size];
    let campo = |r: &[u8], i: usize| {
        let mut a = [0u8; 8];
        a.copy_from_slice(&r[i * 8..i * 8 + 8]);
        u64::from_le_bytes(a)
    };
    let slice = registros.chunks_exact(tick_size).map(|r| BinTick {
        timestamp: campo(r, 0),
        bid_price: f64::from_bits(campo(r, 1)),
        ask_price: f64::from_bits(campo(r, 2)),
        bid_qty: f64::from_bits(campo(r, 3)),
        ask_qty: f64::from_bits(campo(r, 4)),
    });

    let mut ticks = Vec::new();
    ticks.try_reserve_exact(num_ticks).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            format!(
                "{}: no memory for {num_ticks} tick events: {e}",
                path.display()
            ),
        )
    })?;
    for t in slice {
        ticks.push(TickEvent {
            coin_id,
            timestamp: t.timestamp,
            bid_price: if t.bid_price.is_finite() && t.bid_price > 0.0 {
                t.bid_price
            } else {
                0.0
            },
            ask_price: if t.ask_price.is_finite() && t.ask_price > 0.0 {
                t.ask_price
            } else {
                0.0
            },
            bid_qty: if t.bid_qty.is_finite() && t.bid_qty >= 0.0 {
                t.bid_qty
            } else {
                0.0
            },
            ask_qty: if t.ask_qty.is_finite() && t.ask_qty >= 0.0 {
                t.ask_qty
            } else {
                0.0
            },
        });
    }
    Ok(ticks)
}

/// TGB-E: la cinta `preferida` (p. ej. el REAL) si existe como `.bin` o `.bin.tgb`; `respaldo` (p. ej. el
/// sintético) sólo si faltan LAS DOS representaciones de la preferida. Un error de acceso (permiso, directorio)
/// se devuelve: no se cede al respaldo. Una preferida corrupta se elige igual y su carga falla.
pub fn elegir_cinta<'a>(preferida: &'a Path, respaldo: &'a Path) -> std::io::Result<&'a Path> {
    if tick_tape::logica::hay_cinta(preferida)? { Ok(preferida) } else { Ok(respaldo) }
}

/// TGB-E: las cintas de `files` presentes como `.bin` o `.bin.tgb` (multimoneda), una vez cada una. Sólo la
/// ausencia de las dos representaciones omite una moneda; cualquier otro error aborta.
pub fn cintas_presentes<'a>(files: Vec<(&'a Path, usize)>) -> std::io::Result<Vec<(&'a Path, usize)>> {
    let mut presentes = Vec::with_capacity(files.len());
    for (p, cid) in files {
        if tick_tape::logica::hay_cinta(p)? {
            presentes.push((p, cid));
        }
    }
    Ok(presentes)
}

pub fn load_multi_coin_binary_ticks(files: &[(&Path, usize)]) -> std::io::Result<Vec<TickEvent>> {
    let mut all_ticks = Vec::new();
    for (path, cid) in files {
        // R2.4: un archivo ilegible ABORTA la carga multi-moneda con su error
        // — antes `if let Ok` lo silenciaba y el símbolo desaparecía del
        // backtest sin rastro.
        all_ticks.append(&mut load_binary_ticks(path, *cid)?);
    }
    all_ticks.sort_by_key(|t| t.timestamp);
    Ok(all_ticks)
}

#[cfg(test)]
mod tests_lg15 {
    use super::*;

    #[test]
    fn una_cabecera_de_operaciones_no_acredita_el_libro() {
        use sha2::{Digest, Sha256};
        let mut cinta = TICK_MAGIC_REAL.to_vec();
        cinta.extend_from_slice(&[0; 40]);
        let nombre = "BTCUSDT_ticks_l1_0001.bin";
        let mut sello = serde_json::json!({
            "schema": 1, "format": "TGMTICK1", "representation": "observed_l1_quotes",
            "record_bytes": 40, "endianness": "little",
            "symbols": [{"symbol": "BTCUSDT", "parts": [{
                "file": nombre, "rows": 1, "bytes": 48,
                "sha256": format!("{:x}", Sha256::digest(&cinta))
            }]}]
        });
        assert!(coincide_libro(&sello, nombre, "BTCUSDT", &cinta));
        assert!(!coincide_libro(&sello, nombre, "ETHUSDT", &cinta));
        assert!(!coincide_libro(&sello, "otro.bin", "BTCUSDT", &cinta));
        sello["representation"] = "aggTrades".into();
        assert!(!coincide_libro(&sello, nombre, "BTCUSDT", &cinta));
        sello["representation"] = "observed_l1_quotes".into();
        cinta[47] ^= 1;
        assert!(!coincide_libro(&sello, nombre, "BTCUSDT", &cinta));
    }

    #[test]
    fn el_tope_conserva_la_cinta_entera_y_rechaza_un_registro_mas() {
        use tick_tape::tgb::{FalloTgb, Presupuesto, empaquetar, fallo_de, restituir_tgb};
        let mut original = TICK_MAGIC_REAL.to_vec();
        original.extend_from_slice(&[7; 40]);
        let tope = Presupuesto::hasta(tope_cinta(&["--max-records".into(), "1".into()]).unwrap());
        let tgb = empaquetar(&original).unwrap();
        assert_eq!(
            restituir_tgb(&tgb, tope).unwrap().as_bytes(),
            original.as_slice()
        );
        original.extend_from_slice(&[8; 40]);
        let error = restituir_tgb(&empaquetar(&original).unwrap(), tope)
            .err()
            .unwrap();
        assert_eq!(fallo_de(&error), Some(FalloTgb::Presupuesto));
    }

    #[test]
    fn el_tope_no_confunde_ventana_con_archivo_ni_desborda() {
        assert_eq!(
            tope_cinta(&["--max-ticks".into(), "500".into()]),
            Ok(80_000_008)
        );
        for n in ["0".to_string(), u64::MAX.to_string()] {
            assert!(tope_cinta(&["--max-records".into(), n]).is_err());
        }
    }

    /// El primer registro de un tape con cabecera sale con su timestamp y su
    /// bid exactos; sin cabecera, el cuerpo es el fichero entero.
    #[test]
    fn lg15_el_cuerpo_empieza_tras_la_cabecera() {
        let mut bytes = TICK_MAGIC_SYNTH.to_vec();
        let tick = BinTick {
            timestamp: 1_700_000_000_000,
            bid_price: 100.0,
            ask_price: 100.5,
            bid_qty: 2.0,
            ask_qty: 3.0,
        };
        let crudo: [u8; std::mem::size_of::<BinTick>()] = unsafe { std::mem::transmute(tick) };
        bytes.extend_from_slice(&crudo);
        let (origen, cuerpo) = cuerpo_de_ticks(&bytes).unwrap();
        assert!(matches!(origen, TickOrigin::Sintetico));
        assert_eq!(cuerpo.len(), std::mem::size_of::<BinTick>());
        let leido: BinTick = unsafe { std::ptr::read_unaligned(cuerpo.as_ptr() as *const BinTick) };
        assert_eq!(leido.timestamp, 1_700_000_000_000);
        assert_eq!(leido.bid_price, 100.0);
        let (origen_legado, todo) = cuerpo_de_ticks(&crudo).unwrap();
        assert!(matches!(origen_legado, TickOrigin::LegadoSinCabecera));
        assert_eq!(todo.len(), crudo.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_file(path: &Path, bytes: &[u8]) {
        std::fs::write(path, bytes).expect("write temp");
    }

    #[test]
    fn test_r24_versioned_roundtrip_and_legacy_compat() {
        let dir = std::env::temp_dir();
        let tick = BinTick {
            timestamp: 1_700_000_000_000,
            bid_price: 100.0,
            ask_price: 100.1,
            bid_qty: 1.0,
            ask_qty: 2.0,
        };
        let recs = unsafe { std::slice::from_raw_parts(&tick as *const BinTick as *const u8, 40) };

        // Formato versionado: magic + registro.
        let v_path = dir.join("tgm_tick_v1_test.bin");
        write_file(&v_path, TICK_MAGIC);
        write_file(&v_path, recs); // append via segunda escritura no vale: reescribir
        let mut full = TICK_MAGIC.to_vec();
        full.extend_from_slice(recs);
        write_file(&v_path, &full);
        let ticks = load_binary_ticks(&v_path, 3).expect("versioned load");
        assert_eq!(ticks.len(), 1);
        assert_eq!(ticks[0].coin_id, 3);
        assert_eq!(ticks[0].timestamp, tick.timestamp);
        assert!((ticks[0].ask_price - 100.1).abs() < 1e-9);

        // Legacy sin header: mismo registro, sin magic.
        let l_path = dir.join("tgm_tick_legacy_test.bin");
        write_file(&l_path, recs);
        let ticks = load_binary_ticks(&l_path, 0).expect("legacy load");
        assert_eq!(ticks.len(), 1);

        // Archivo corrupto (tamaño no múltiplo): rechazo ruidoso.
        let c_path = dir.join("tgm_tick_corrupt_test.bin");
        write_file(&c_path, &full[..full.len() - 7]);
        assert!(load_binary_ticks(&c_path, 0).is_err());

        let _ = std::fs::remove_file(&v_path);
        let _ = std::fs::remove_file(&l_path);
        let _ = std::fs::remove_file(&c_path);
    }
}
