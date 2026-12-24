//! L2 · Prueba Rust focal redactada para el fixture sintetico nativo que supera `AUSENTE: E`
//! y alcanza `depth_anchor` conservando byte a byte la linea 6 del cruce 13.
//!
//! Encargo: `20261127-1107-agyapp-l2-fixture-nativo`
//! Estado: REDACTADA SIN EJECUCION RUST (`D89-D92`; cero invocaciones a Cargo o rustc en este encargo).
//! Consumidor de referencia: `tree_b` congelado (`20261125-1201-qoder-dv363p2`) + parche `0854`
//! (`6ccffe858f534b79d7bff03637132dc8f55b2a0927d6ac75376fdfb9654d400a`) + parche v2 `0955`
//! (`2980d0624ea99d1b05856088364b3fc30ce3fb3f2ebbb3f96aedfec3e9740ad1`).
//!
//! Cobertura focal (5 pruebas):
//! 1) Control historico reducido (`hour-3600000-0002`, copia exacta del cruce 13): falla en la
//!    fila 1 con `"AUSENTE: E"`, 0 `Atom` en spool y `depth_anchor` nunca visitada (X1).
//! 2) Fixture sintetico nativo derivado (`hour-3600000-0003`): supera los 5 frames y el snapshot,
//!    alcanza la fila 6 (`depth_anchor`), conserva los 698 bytes exactos con LF del cruce 13
//!    (`raw_line_sha256 = 21e19efd...`, `payload_sha256 = f53493ac...`), sella en `TGMEVT02` y
//!    completa `visit_merged` + `Replay` bajo `CON_PODA` (`depth_anchors = 1`, `quotes = 3`,
//!    `filtered = 2`, `boundaries = 1`, `infrastructure = 0`).
//! 3) Control de capacidad v1: el mismo segmento nativo derivado bajo `observed-events-v1` pasa
//!    las filas 1..5 (`5` `Atom` en `TGMEVT01`) y rechaza exactamente en la fila 6 con
//!    `"depth_anchor requiere contrato observed-events-v2"`.
//! 4) Negativos de recibo atado al bundle previo (NEG-A, NEG-B, NEG-C, NEG-D): los 8 `Atom`
//!    (incluida `Event::DepthAnchor` con huella exacta `21e19efd...`) se vuelcan al spool
//!    diagnostico `TGMEVT02` y `source_receipt` rechaza sin crear `sealed.json`.
//! 5) Separacion estricta de identidades y parseo `TGMOBS02`: todos los digests derivados
//!    (`RUN.json`, crudo, gzip, manifiesto, recibo y bundle) difieren del cruce 13, mientras la
//!    linea 6 `depth_anchor` coincide byte a byte.
//!
//! Como conectarla en la copia privada completa del integrador (sin modificar `0955` ni el arbol compartido):
//! 1. Aplicar sobre copia privada de `tree_b` los parches `0854` y `0955`.
//! 2. Copiar este archivo a `crates/backtest-engine/src/observed_events/l2_fixture_nativo_depth_anchor_tests.rs`.
//! 3. Declarar al final de `crates/backtest-engine/src/observed_events/tests.rs`:
//!    ```rust
//!    #[path = "l2_fixture_nativo_depth_anchor_tests.rs"]
//!    mod l2_fixture_nativo_depth_anchor_tests;
//!    ```
//! 4. Exportar `TG_L2_FIXTURE_NATIVO_DIR="<ruta_absoluta_a_fixtures>"` y ejecutar por semaforo:
//!    `bash scripts/cargo_semaforo.sh test --offline --locked -p backtest-engine --lib observed_events::tests::l2_fixture_nativo_depth_anchor_tests:: -- --test-threads=1`

use super::{Spy, artifact, bundle, config, macros, scratch, write_json};
use crate::observed_events::{
    book::{Delta, Snapshot},
    capture::{
        Atom, DepthAnchor, DepthAnchorEvidence, DepthAnchorFrame, DepthAnchorSnapshot, Event,
    },
    contract::{
        Artifact, Bundle, CAPABILITY, CAPABILITY_DEPTH_ANCHOR, Contract, FORMAT_V1, FORMAT_V2,
        Role, Source,
    },
    replay::{MacroRow, Replay},
    seal_bundle, tgll,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

const RUN_ID: &str = "run-gap-sintetico";
const HOUR_MS: u64 = 3_600_000;
const TARGET_SYMBOL: &str = "L2TEST";
const OTHER_SYMBOL: &str = "OTROLIBRO";

// --- Control historico reducido (copia exacta del cruce 13) ---
const CTRL_SEGMENT: &str = "hour-3600000-0002";
const CTRL_RUN_JSON_BYTES: u64 = 509;
const CTRL_RUN_JSON_SHA256: &str =
    "c87b523b60e180ef85fbf886e70c883682f68bb4cfc7d39cb3a2031c9f4cee70";
const CTRL_RAW_BYTES: u64 = 2663;
const CTRL_RAW_SHA256: &str = "d4fb8cf3713d17929a22380f55ac62159a36f04abd0ecae479ae0a6c7a63ae3a";
const CTRL_GZIP_BYTES: u64 = 648;
const CTRL_GZIP_SHA256: &str = "f04b8e7b6f4b9f606ddca43ea97f0305553d32902d3c288f0ae2bd5f711f7a61";
const CTRL_MANIFEST_BYTES: u64 = 864;
const CTRL_MANIFEST_SHA256: &str =
    "e5738d983032fae46ba1b046fd15f9fe107c2a5d97b5804b172ad616c59cdcf3";
const CTRL_BUNDLE_SHA256: &str = "091ef6fb1a18cdaf08725f22ce05b43de1a6d4fcb91ab63173bed9a57eef5bf3";

// --- Fixture sintetico nativo derivado (identidad y digests propios) ---
const DER_SEGMENT: &str = "hour-3600000-0003";
const DER_RUN_JSON_BYTES: u64 = 575;
const DER_RUN_JSON_SHA256: &str =
    "01637a6b4e2740e0c86f6ab69da93c00cfcfabdad36bfad16d687c0a981f7155";
const DER_RAW_BYTES: u64 = 3698;
const DER_RAW_SHA256: &str = "5855a30b846214db195c7c38543598fb3fe18a29f933e71cb17e4b01b409eed6";
const DER_GZIP_BYTES: u64 = 860;
const DER_GZIP_SHA256: &str = "03ad1741944e035bdc93f29533dedc2a43d07d19332b0f6c5fc5eb29d8a3fc07";
const DER_MANIFEST_BYTES: u64 = 876;
const DER_MANIFEST_SHA256: &str =
    "48d3a4ba86304bac7103969770b647e5a2f3a28b1cc4840b11a53e1eb79133f9";
const DER_RECEIPT_FIXTURE_SHA256: &str =
    "17be96bd59d3c556921fcf28ed5da30fb17ecc691012f1074c7bc5c3884afa2d";
const DER_BUNDLE_BYTES: u64 = 2120;
const DER_BUNDLE_SHA256: &str = "554631bab4dec6fcb95e440893aa367b6189e16592eeb19532a1c33c7ef430b7";
const DER_CONTRACT_SHA256: &str =
    "6c28c6be180678e2ad7ab8e0163189aa5bc942558b6e4c8b07f8eb867eaf1090";

// --- Linea 6 depth_anchor conservada byte a byte (incluido LF) ---
const ANCHOR_LINE_INDEX: usize = 5;
const ANCHOR_LINE_BYTES_WITH_LF: usize = 698;
const ANCHOR_RAW_LINE_SHA256: &str =
    "21e19efdc436f487afea4416e144abc599e25b06d6e9b1b27b7560a8f35b09f9";
const ANCHOR_RAW_LINE_NO_LF_SHA256: &str =
    "d40fdee22978b1d25050000fb10c8fef39704601f07123d90e26deabf408a25b";
const ANCHOR_PAYLOAD_BYTES: usize = 404;
const ANCHOR_PAYLOAD_SHA256: &str =
    "f53493aca89359329c82e32fb5110bd329889c30a3b2f3f2a08151a8fdab534c";

const EXPECTED_INGEST_SEQ: [u64; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
const DER_LINE_SHA256: [&str; 8] = [
    "aa97c81e14d895730cac03378bf5e5b36ba21970b64d144763a547f3207bbee1",
    "6b95481e5b0b5fd9fbc1bab9ec7217466996943200478c9412eb06e01e189fea",
    "ba07e9a0e16c02d858fdfcdea1a0ac4565fdb26c0a9dcf7088fb1f5dbac367c4",
    "eb3f5deee543aef69dfa8a74211f765b8108e86bf75ac779f7ad203f31a652b2",
    "8c3b3d1ed61ea9a6936f192398a337e87f3ef0a65c101cfaf4b556307ed41237",
    ANCHOR_RAW_LINE_SHA256,
    "88f1401010a5a1d37687de3693a5f24def1abf03521a34ee8395808e5375d34a",
    "71ab24353b9f0141c747fbaf9734fb182b074ac04b06b3c2328b27503ea2d174",
];

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/l2_nativo")
}

fn read_verified(path: &Path, expected_bytes: u64, expected_sha256: &str) -> Vec<u8> {
    let bytes =
        fs::read(path).unwrap_or_else(|e| panic!("no se pudo leer {}: {e}", path.display()));
    assert_eq!(
        bytes.len() as u64,
        expected_bytes,
        "longitud inesperada en {}",
        path.display()
    );
    assert_eq!(
        sha256_hex(&bytes),
        expected_sha256,
        "SHA-256 inesperado en {}",
        path.display()
    );
    bytes
}

fn l2_macros() -> Vec<MacroRow> {
    let mut rows = macros();
    rows[0].valid_until_ms = 4_000_000;
    rows
}

fn native_contract(version_v2: bool, universe: &[&str]) -> Contract {
    let mut c = config();
    if version_v2 {
        c.format = FORMAT_V2.into();
        c.capability = CAPABILITY_DEPTH_ANCHOR.into();
    } else {
        c.format = FORMAT_V1.into();
        c.capability = CAPABILITY.into();
    }
    c.target = TARGET_SYMBOL.into();
    c.universe = universe.iter().map(|s| (*s).to_owned()).collect();
    c.runs = vec![RUN_ID.into()];
    c
}

fn native_bundle(version_v2: bool) -> Bundle {
    let mut b = bundle();
    if version_v2 {
        b.format = FORMAT_V2.into();
        b.capability = CAPABILITY_DEPTH_ANCHOR.into();
    } else {
        b.format = FORMAT_V1.into();
        b.capability = CAPABILITY.into();
    }
    b.symbol = TARGET_SYMBOL.into();
    b.score_start_ms = HOUR_MS;
    b.score_end_ms = HOUR_MS + 3_600_000;
    b
}

fn select_for_symbols(
    root: &Path,
    c: &mut Contract,
    sources: &[Source],
    decision: &str,
    allowed: &[&str],
) {
    let mut rows: Vec<Value> = sources
        .iter()
        .map(|s| {
            json!({
                "run": s.run,
                "segment": s.segment,
                "hour_ms": s.hour_ms,
                "decision": decision,
                "allowed": allowed,
                "excluded": {},
                "auxiliaries": {},
            })
        })
        .collect();
    let published = write_json(
        &root.join(format!("hours-{decision}.json")),
        Value::Array(rows.clone()),
    );
    for (i, row) in rows.iter_mut().enumerate() {
        let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&*row).unwrap()));
        row["published_hours"] = serde_json::to_value(&published).unwrap();
        row["published_record"] = json!(i);
        row["published_record_sha256"] = json!(hash);
    }
    c.selection = write_json(
        &root.join(format!("selection-{decision}.json")),
        Value::Array(rows),
    );
}

fn read_candidate_atoms(path: &Path, magic: &[u8; 8]) -> Vec<Atom> {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.starts_with(magic), "magia de spool discrepante");
    let mut pos = 8usize;
    let mut atoms = Vec::new();
    while pos < bytes.len() {
        let len =
            usize::try_from(u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap())).unwrap();
        pos += 8;
        let atom: Atom = serde_json::from_slice(&bytes[pos..pos + len]).unwrap();
        pos += len;
        atoms.push(atom);
    }
    assert_eq!(pos, bytes.len());
    atoms
}

/// Construye un `Source` real de prueba en carpeta temporal `root/run-gap-sintetico/` a partir
/// de los bytes exactos verificados del disco (RUN.json, crudo JSONL, gzip y manifiesto nativo),
/// codificando un archivo `.tgll` real mediante `tgll::encode` y emitiendo su recibo consistente.
fn materialize_source_from_fixture(
    root: &Path,
    segment: &str,
    run_bytes: &[u8],
    raw_jsonl: &[u8],
    gz_bytes: &[u8],
    manifest_bytes: &[u8],
) -> (Source, Artifact) {
    let run_dir = root.join(RUN_ID);
    fs::create_dir_all(&run_dir).unwrap();

    let run_path = run_dir.join("RUN.json");
    fs::write(&run_path, run_bytes).unwrap();
    let run_manifest = artifact(&run_path);

    let gz_path = run_dir.join(format!("{segment}.jsonl.gz"));
    fs::write(&gz_path, gz_bytes).unwrap();
    let gz_art = artifact(&gz_path);

    let manifest_path = run_dir.join(format!("{segment}.manifest.json"));
    fs::write(&manifest_path, manifest_bytes).unwrap();
    let manifest_art = artifact(&manifest_path);

    let mut encoded = Vec::new();
    let report = tgll::encode(
        raw_jsonl,
        &mut encoded,
        tgll::Params {
            zstd_level: 1,
            block_raw_bytes: 4096,
            window_log: 20,
        },
    )
    .unwrap();
    assert_eq!(report.lines, 8);
    assert_eq!(report.raw_bytes, raw_jsonl.len() as u64);
    assert_eq!(report.raw_sha256, sha256_hex(raw_jsonl));
    assert_eq!(report.raw_fallback_lines, 0);

    let tgll_path = run_dir.join(format!("{segment}.tgll"));
    fs::write(&tgll_path, encoded).unwrap();
    let tgll_art = artifact(&tgll_path);

    let receipt = write_json(
        &run_dir.join(format!("{segment}.recode.json")),
        json!({
            "schema": 1,
            "format": "TGLL0001",
            "identical": true,
            "run": RUN_ID,
            "run_manifest_sha256": run_manifest.sha256,
            "segment": segment,
            "file": format!("{segment}.tgll"),
            "sha256": tgll_art.sha256,
            "bytes": tgll_art.bytes,
            "utc_hour_ms": HOUR_MS,
            "raw_jsonl_sha256": report.raw_sha256,
            "raw_jsonl_bytes": report.raw_bytes,
            "rows": report.lines,
            "decoded_sha256": report.raw_sha256,
            "decoded_bytes": report.raw_bytes,
            "decoded_rows": report.lines,
            "source_file": format!("{segment}.jsonl.gz"),
            "source_sha256": gz_art.sha256,
            "source_bytes": gz_art.bytes,
        }),
    );

    let source = Source {
        run: RUN_ID.into(),
        segment: segment.into(),
        hour_ms: HOUR_MS,
        tgll: tgll_art,
        manifest: manifest_art,
        receipt: receipt.clone(),
        run_manifest,
        gzip: Some(gz_art),
        clock: None,
        raw_sha256: report.raw_sha256,
        raw_bytes: report.raw_bytes,
        rows: report.lines,
    };
    (source, receipt)
}

fn expected_cruce13_depth_anchor() -> DepthAnchor {
    DepthAnchor {
        witness_schema: 1,
        run_id: RUN_ID.into(),
        shard: 0,
        symbol: TARGET_SYMBOL.into(),
        generation: 2,
        raw_line_sha256: ANCHOR_RAW_LINE_SHA256.into(),
        evidence: DepthAnchorEvidence {
            snapshot: DepthAnchorSnapshot {
                seq: 2,
                last_update_id: 205,
                recv_mono_ns: 1_010_000,
                request_mono_ns: 1_009_900,
            },
            apertura: DepthAnchorFrame {
                seq: 7,
                connection: 1,
                recv_mono_ns: 1_009_000,
                first: 200,
                last: 207,
                previous: 198,
            },
            depth_gap_seq: Some(6),
            encaje: DepthAnchorFrame {
                seq: 7,
                connection: 1,
                recv_mono_ns: 1_009_000,
                first: 200,
                last: 207,
                previous: 198,
            },
            frente: DepthAnchorFrame {
                seq: 8,
                connection: 1,
                recv_mono_ns: 1_011_000,
                first: 208,
                last: 212,
                previous: 207,
            },
            espera: None,
            hueco_pendiente: false,
            cota_sucesores: 128,
        },
    }
}

#[test]
fn control_historico_reducido_cruce13_cae_en_primer_frame_con_ausente_e_antes_de_depth_anchor() {
    let fx = fixture_root()
        .join("control_historico_reducido")
        .join(RUN_ID);
    let run_bytes = read_verified(
        &fx.join("RUN.json"),
        CTRL_RUN_JSON_BYTES,
        CTRL_RUN_JSON_SHA256,
    );
    let raw_jsonl = read_verified(
        &fx.join(format!("{CTRL_SEGMENT}.jsonl")),
        CTRL_RAW_BYTES,
        CTRL_RAW_SHA256,
    );
    let gz_bytes = read_verified(
        &fx.join(format!("{CTRL_SEGMENT}.jsonl.gz")),
        CTRL_GZIP_BYTES,
        CTRL_GZIP_SHA256,
    );
    let manifest_bytes = read_verified(
        &fx.join(format!("{CTRL_SEGMENT}.manifest.json")),
        CTRL_MANIFEST_BYTES,
        CTRL_MANIFEST_SHA256,
    );

    let root = scratch();
    let (source, _) = materialize_source_from_fixture(
        &root,
        CTRL_SEGMENT,
        &run_bytes,
        &raw_jsonl,
        &gz_bytes,
        &manifest_bytes,
    );
    let mut c = native_contract(true, &[TARGET_SYMBOL]);
    select_for_symbols(
        &root,
        &mut c,
        std::slice::from_ref(&source),
        "CON_PODA",
        &[TARGET_SYMBOL],
    );

    let mut part = native_bundle(true);
    part.sources.push(source);
    let dir = root.join("candidate-control-reducido-x1");
    let err = seal_bundle(part, &c, &dir)
        .err()
        .expect("el cruce reducido debe abortar en fila 1 con AUSENTE: E");

    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(err.to_string(), "AUSENTE: E");
    assert!(!dir.join("sealed.json").exists());
    let rejected: Value =
        serde_json::from_slice(&fs::read(dir.join("rejected.json")).unwrap()).unwrap();
    assert_eq!(rejected["status"], "rejected");
    assert_eq!(rejected["reason"], "AUSENTE: E");

    // Ningun Atom se escribe: la fila 6 (depth_anchor) nunca se alcanza.
    let spooled = read_candidate_atoms(&dir.join("source-0.candidate"), b"TGMEVT02");
    assert!(spooled.is_empty());
}

#[test]
fn fixture_nativo_derivado_supera_frames_alcanza_depth_anchor_con_identidad_byte_a_byte_y_llega_a_replay()
 {
    let base = fixture_root();
    let ctrl_raw = read_verified(
        &base
            .join("control_historico_reducido")
            .join(RUN_ID)
            .join(format!("{CTRL_SEGMENT}.jsonl")),
        CTRL_RAW_BYTES,
        CTRL_RAW_SHA256,
    );
    let der_dir = base.join("derivado_nativo").join(RUN_ID);
    let run_bytes = read_verified(
        &der_dir.join("RUN.json"),
        DER_RUN_JSON_BYTES,
        DER_RUN_JSON_SHA256,
    );
    let raw_jsonl = read_verified(
        &der_dir.join(format!("{DER_SEGMENT}.jsonl")),
        DER_RAW_BYTES,
        DER_RAW_SHA256,
    );
    let gz_bytes = read_verified(
        &der_dir.join(format!("{DER_SEGMENT}.jsonl.gz")),
        DER_GZIP_BYTES,
        DER_GZIP_SHA256,
    );
    let manifest_bytes = read_verified(
        &der_dir.join(format!("{DER_SEGMENT}.manifest.json")),
        DER_MANIFEST_BYTES,
        DER_MANIFEST_SHA256,
    );

    // Identidad exacta byte a byte de la linea 6 (depth_anchor, incluido LF) frente al cruce 13.
    let ctrl_lines: Vec<&[u8]> = ctrl_raw.split_inclusive(|&b| b == b'\n').collect();
    let der_lines: Vec<&[u8]> = raw_jsonl.split_inclusive(|&b| b == b'\n').collect();
    assert_eq!(ctrl_lines.len(), 8);
    assert_eq!(der_lines.len(), 8);
    for (idx, line) in der_lines.iter().enumerate() {
        assert_eq!(sha256_hex(line), DER_LINE_SHA256[idx], "linea {}", idx + 1);
    }
    let anchor_line = der_lines[ANCHOR_LINE_INDEX];
    assert_eq!(anchor_line, ctrl_lines[ANCHOR_LINE_INDEX]);
    assert_eq!(anchor_line.len(), ANCHOR_LINE_BYTES_WITH_LF);
    assert_eq!(anchor_line.last(), Some(&b'\n'));
    assert_eq!(sha256_hex(anchor_line), ANCHOR_RAW_LINE_SHA256);
    assert_eq!(
        sha256_hex(&anchor_line[..anchor_line.len() - 1]),
        ANCHOR_RAW_LINE_NO_LF_SHA256
    );
    assert_ne!(ANCHOR_RAW_LINE_SHA256, ANCHOR_RAW_LINE_NO_LF_SHA256);

    let root = scratch();
    let (source, _) = materialize_source_from_fixture(
        &root,
        DER_SEGMENT,
        &run_bytes,
        &raw_jsonl,
        &gz_bytes,
        &manifest_bytes,
    );
    let mut c = native_contract(true, &[TARGET_SYMBOL]);
    select_for_symbols(
        &root,
        &mut c,
        std::slice::from_ref(&source),
        "CON_PODA",
        &[TARGET_SYMBOL],
    );

    let mut part = native_bundle(true);
    part.sources.push(source);
    let dir = root.join("candidate-derivado-nativo-v2");
    let sealed = seal_bundle(part, &c, &dir).unwrap();
    assert!(dir.join("sealed.json").is_file());
    assert!(!dir.join("rejected.json").exists());

    let receipt_json: Value =
        serde_json::from_slice(&fs::read(dir.join("sealed.json")).unwrap()).unwrap();
    assert_eq!(receipt_json["status"], "sealed");
    assert_eq!(receipt_json["format"], "TGMEVT02");
    assert_eq!(receipt_json["capability"], CAPABILITY_DEPTH_ANCHOR);

    let mut atoms = Vec::new();
    sealed
        .visit_merged(&c, |atom| {
            atoms.push(atom);
            Ok(())
        })
        .unwrap();
    assert_eq!(atoms.len(), 8);
    assert_eq!(
        atoms.iter().map(|a| a.origin.seq).collect::<Vec<_>>(),
        EXPECTED_INGEST_SEQ.to_vec()
    );

    // Filas 1 y 8 (OTROLIBRO) filtradas por CON_PODA tras pasar parse_row completo.
    assert!(!atoms[0].keep);
    assert_eq!(atoms[0].symbol.as_deref(), Some(OTHER_SYMBOL));
    assert!(!atoms[7].keep);
    assert_eq!(atoms[7].symbol.as_deref(), Some(OTHER_SYMBOL));

    // Cadena L2TEST: depth_gap, apertura, snapshot, frente, depth_anchor, extremo.
    assert_eq!(atoms[1].event, Event::Boundary("depth_gap".into()));
    assert_eq!(
        atoms[2].event,
        Event::Depth(Delta {
            generation: 2,
            first: 200,
            last: 207,
            previous: 198,
            bids: vec![("100.00".into(), "2.50".into())],
            asks: vec![("100.50".into(), "3.00".into())],
        })
    );
    assert_eq!(
        atoms[3].event,
        Event::Snapshot(Snapshot {
            generation: 2,
            last: 205,
            bids: vec![("100.00".into(), "2.00".into())],
            asks: vec![("100.50".into(), "3.00".into())],
        })
    );
    assert_eq!(
        atoms[4].event,
        Event::Depth(Delta {
            generation: 2,
            first: 208,
            last: 212,
            previous: 207,
            bids: vec![("100.10".into(), "2.75".into())],
            asks: vec![("100.50".into(), "2.80".into())],
        })
    );

    let anchor_atom = &atoms[ANCHOR_LINE_INDEX];
    assert!(anchor_atom.keep);
    assert_eq!(anchor_atom.symbol.as_deref(), Some(TARGET_SYMBOL));
    assert_eq!(anchor_atom.event_ms, None);
    assert_eq!(anchor_atom.transaction_ms, None);
    assert_eq!(anchor_atom.origin.run, RUN_ID);
    assert_eq!(anchor_atom.origin.segment, DER_SEGMENT);
    assert_eq!(anchor_atom.origin.row, 6);
    assert_eq!(anchor_atom.origin.seq, 7);
    assert_eq!(anchor_atom.origin.capture_seq, 9);
    assert_eq!(anchor_atom.origin.recv, 3_601_012);
    assert_eq!(anchor_atom.origin.mono, 1_012_000);
    assert_eq!(anchor_atom.origin.route, "public");
    assert_eq!(anchor_atom.origin.shard, Some(0));
    assert_eq!(anchor_atom.origin.connection, 0);
    assert_eq!(anchor_atom.origin.stream, None);
    assert_eq!(anchor_atom.origin.payload_sha256, ANCHOR_PAYLOAD_SHA256);
    assert_eq!(
        anchor_atom.event,
        Event::DepthAnchor(expected_cruce13_depth_anchor())
    );
    assert_ne!(anchor_atom.event, Event::Clock);

    // Replay preserva la epoca del libro y cuenta el ancla sin tocar infrastructure.
    let mut replay = Replay::new(&c, &sealed.bundle, Spy::default(), l2_macros()).unwrap();
    for atom in atoms {
        replay.push(atom).unwrap();
    }
    replay.finish().unwrap();
    assert_eq!(replay.epoch, 1);
    assert_eq!(replay.accounting.rows, 8);
    assert_eq!(replay.accounting.filtered, 2);
    assert_eq!(replay.accounting.boundaries, 1);
    assert_eq!(replay.accounting.depth_anchors, 1);
    assert_eq!(replay.accounting.infrastructure, 0);
    assert_eq!(replay.accounting.quotes, 3);
    assert_eq!(replay.path.calls.len(), 3);
    assert_eq!(replay.har_history.through(3_601_014).unwrap().len(), 3);
}

#[test]
fn fixture_nativo_derivado_bajo_v1_supera_primeros_cinco_eventos_y_rechaza_en_fila_6_por_capacidad()
{
    let der_dir = fixture_root().join("derivado_nativo").join(RUN_ID);
    let run_bytes = read_verified(
        &der_dir.join("RUN.json"),
        DER_RUN_JSON_BYTES,
        DER_RUN_JSON_SHA256,
    );
    let raw_jsonl = read_verified(
        &der_dir.join(format!("{DER_SEGMENT}.jsonl")),
        DER_RAW_BYTES,
        DER_RAW_SHA256,
    );
    let gz_bytes = read_verified(
        &der_dir.join(format!("{DER_SEGMENT}.jsonl.gz")),
        DER_GZIP_BYTES,
        DER_GZIP_SHA256,
    );
    let manifest_bytes = read_verified(
        &der_dir.join(format!("{DER_SEGMENT}.manifest.json")),
        DER_MANIFEST_BYTES,
        DER_MANIFEST_SHA256,
    );

    let root = scratch();
    let (source, _) = materialize_source_from_fixture(
        &root,
        DER_SEGMENT,
        &run_bytes,
        &raw_jsonl,
        &gz_bytes,
        &manifest_bytes,
    );
    let mut c = native_contract(false, &[TARGET_SYMBOL]);
    select_for_symbols(
        &root,
        &mut c,
        std::slice::from_ref(&source),
        "CON_PODA",
        &[TARGET_SYMBOL],
    );

    let mut part = native_bundle(false);
    part.sources.push(source);
    let dir = root.join("candidate-derivado-bajo-v1");
    let err = seal_bundle(part, &c, &dir)
        .err()
        .expect("bajo v1 la fila 6 depth_anchor debe rechazarse por capacidad");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(
        err.to_string(),
        "depth_anchor requiere contrato observed-events-v2"
    );
    assert!(!dir.join("sealed.json").exists());
    assert!(dir.join("rejected.json").is_file());

    // Las filas 1..5 si pasan parse_row v1 (prueba que X1 esta resuelto antes del ancla).
    let spooled = read_candidate_atoms(&dir.join("source-0.candidate"), b"TGMEVT01");
    assert_eq!(spooled.len(), 5);
    assert_eq!(
        spooled.iter().map(|a| a.origin.seq).collect::<Vec<_>>(),
        vec![2, 3, 4, 5, 6]
    );
}

#[test]
fn fixture_nativo_derivado_rechaza_recibo_atado_al_bundle_previo_tras_alcanzar_depth_anchor() {
    let base = fixture_root();
    let der_dir = base.join("derivado_nativo").join(RUN_ID);
    let run_bytes = read_verified(
        &der_dir.join("RUN.json"),
        DER_RUN_JSON_BYTES,
        DER_RUN_JSON_SHA256,
    );
    let raw_jsonl = read_verified(
        &der_dir.join(format!("{DER_SEGMENT}.jsonl")),
        DER_RAW_BYTES,
        DER_RAW_SHA256,
    );
    let gz_bytes = read_verified(
        &der_dir.join(format!("{DER_SEGMENT}.jsonl.gz")),
        DER_GZIP_BYTES,
        DER_GZIP_SHA256,
    );
    let manifest_bytes = read_verified(
        &der_dir.join(format!("{DER_SEGMENT}.manifest.json")),
        DER_MANIFEST_BYTES,
        DER_MANIFEST_SHA256,
    );

    // Preparamos tambien el recibo real del control previo (hour-3600000-0002) para NEG-A.
    let ctrl_dir = base.join("control_historico_reducido").join(RUN_ID);
    let ctrl_run_bytes = read_verified(
        &ctrl_dir.join("RUN.json"),
        CTRL_RUN_JSON_BYTES,
        CTRL_RUN_JSON_SHA256,
    );
    let ctrl_raw_jsonl = read_verified(
        &ctrl_dir.join(format!("{CTRL_SEGMENT}.jsonl")),
        CTRL_RAW_BYTES,
        CTRL_RAW_SHA256,
    );
    let ctrl_gz_bytes = read_verified(
        &ctrl_dir.join(format!("{CTRL_SEGMENT}.jsonl.gz")),
        CTRL_GZIP_BYTES,
        CTRL_GZIP_SHA256,
    );
    let ctrl_manifest_bytes = read_verified(
        &ctrl_dir.join(format!("{CTRL_SEGMENT}.manifest.json")),
        CTRL_MANIFEST_BYTES,
        CTRL_MANIFEST_SHA256,
    );
    let prev_root = scratch();
    let (_, prev_receipt_art) = materialize_source_from_fixture(
        &prev_root,
        CTRL_SEGMENT,
        &ctrl_run_bytes,
        &ctrl_raw_jsonl,
        &ctrl_gz_bytes,
        &ctrl_manifest_bytes,
    );
    let prev_receipt_doc: Value =
        serde_json::from_slice(&fs::read(&prev_receipt_art.path).unwrap()).unwrap();

    let cases: [(&str, &str); 4] = [
        (
            "neg_a_recibo_completo_bundle_previo",
            "recibo de otro segmento/hora/unidad",
        ),
        (
            "neg_b_recibo_crudo_bundle_previo",
            "unidades crudas discrepantes",
        ),
        (
            "neg_c_doble_crudo_previo_source_y_recibo",
            "visitante/crudo/filas discrepantes",
        ),
        (
            "neg_d_recibo_gzip_bundle_previo",
            "manifiesto gzip/recibo discrepante",
        ),
    ];

    for (label, expected_err) in cases {
        let root = scratch();
        let (mut source, good_receipt_art) = materialize_source_from_fixture(
            &root,
            DER_SEGMENT,
            &run_bytes,
            &raw_jsonl,
            &gz_bytes,
            &manifest_bytes,
        );
        let mut doc: Value =
            serde_json::from_slice(&fs::read(&good_receipt_art.path).unwrap()).unwrap();
        match label {
            "neg_a_recibo_completo_bundle_previo" => {
                doc = prev_receipt_doc.clone();
            }
            "neg_b_recibo_crudo_bundle_previo" => {
                doc["raw_jsonl_sha256"] = json!(CTRL_RAW_SHA256);
                doc["raw_jsonl_bytes"] = json!(CTRL_RAW_BYTES);
                doc["decoded_sha256"] = json!(CTRL_RAW_SHA256);
                doc["decoded_bytes"] = json!(CTRL_RAW_BYTES);
            }
            "neg_c_doble_crudo_previo_source_y_recibo" => {
                doc["raw_jsonl_sha256"] = json!(CTRL_RAW_SHA256);
                doc["raw_jsonl_bytes"] = json!(CTRL_RAW_BYTES);
                doc["decoded_sha256"] = json!(CTRL_RAW_SHA256);
                doc["decoded_bytes"] = json!(CTRL_RAW_BYTES);
                source.raw_sha256 = CTRL_RAW_SHA256.into();
                source.raw_bytes = CTRL_RAW_BYTES;
            }
            "neg_d_recibo_gzip_bundle_previo" => {
                doc["source_file"] = json!(format!("{CTRL_SEGMENT}.jsonl.gz"));
                doc["source_sha256"] = json!(CTRL_GZIP_SHA256);
                doc["source_bytes"] = json!(CTRL_GZIP_BYTES);
            }
            _ => unreachable!(),
        }
        source.receipt = write_json(&source.receipt.path, doc);

        let mut c = native_contract(true, &[TARGET_SYMBOL]);
        select_for_symbols(
            &root,
            &mut c,
            std::slice::from_ref(&source),
            "CON_PODA",
            &[TARGET_SYMBOL],
        );
        let mut part = native_bundle(true);
        part.sources.push(source);
        let dir = root.join(format!("candidate-{label}"));
        let err = seal_bundle(part, &c, &dir)
            .err()
            .unwrap_or_else(|| panic!("{label} debio rechazarse en source_receipt"));

        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "caso {label}");
        assert_eq!(err.to_string(), expected_err, "caso {label}");
        assert!(!dir.join("sealed.json").exists(), "caso {label}");
        let rejected: Value =
            serde_json::from_slice(&fs::read(dir.join("rejected.json")).unwrap()).unwrap();
        assert_eq!(rejected["status"], "rejected", "caso {label}");
        assert_eq!(rejected["reason"], expected_err, "caso {label}");

        // En todos los negativos, los 8 Atom (incluyendo depth_anchor intacta) alcanzan el spool antes de source_receipt.
        let spooled = read_candidate_atoms(&dir.join("source-0.candidate"), b"TGMEVT02");
        assert_eq!(spooled.len(), 8, "caso {label}");
        assert_eq!(
            spooled[ANCHOR_LINE_INDEX].event,
            Event::DepthAnchor(expected_cruce13_depth_anchor()),
            "caso {label}"
        );
    }
}

#[test]
fn identidades_derivadas_son_estrictamente_distintas_del_cruce_original_salvo_linea_ancla() {
    assert_ne!(DER_SEGMENT, CTRL_SEGMENT);
    assert_ne!(DER_RUN_JSON_SHA256, CTRL_RUN_JSON_SHA256);
    assert_ne!(DER_RAW_SHA256, CTRL_RAW_SHA256);
    assert_ne!(DER_GZIP_SHA256, CTRL_GZIP_SHA256);
    assert_ne!(DER_MANIFEST_SHA256, CTRL_MANIFEST_SHA256);
    assert_ne!(DER_BUNDLE_SHA256, CTRL_BUNDLE_SHA256);
    assert_ne!(DER_RECEIPT_FIXTURE_SHA256, DER_MANIFEST_SHA256);

    // Verifica que la plantilla TGMOBS02 derivada parsea estrictamente con Bundle::parse.
    let bundle_path = fixture_root()
        .join("derivado_nativo")
        .join("bundle_derivado_v2.fixture.tgmobs02");
    let bundle_raw = read_verified(&bundle_path, DER_BUNDLE_BYTES, DER_BUNDLE_SHA256);
    let parsed = Bundle::parse(&bundle_raw).unwrap();
    assert_eq!(parsed.format, FORMAT_V2);
    assert_eq!(parsed.capability, CAPABILITY_DEPTH_ANCHOR);
    assert_eq!(parsed.role, Role::Train);
    assert_eq!(parsed.contract_sha256, DER_CONTRACT_SHA256);
    assert_eq!(parsed.symbol, TARGET_SYMBOL);
    assert_eq!(parsed.sources.len(), 1);
    assert_eq!(parsed.sources[0].run, RUN_ID);
    assert_eq!(parsed.sources[0].segment, DER_SEGMENT);
    assert_eq!(parsed.sources[0].raw_sha256, DER_RAW_SHA256);
    assert_eq!(parsed.sources[0].raw_bytes, DER_RAW_BYTES);
    assert_eq!(parsed.sources[0].rows, 8);

    // Verifica payload_sha256 y longitud decodificada de la linea 6.
    let anchor_line = read_verified(
        &fixture_root()
            .join("derivado_nativo")
            .join(RUN_ID)
            .join(format!("{DER_SEGMENT}.jsonl")),
        DER_RAW_BYTES,
        DER_RAW_SHA256,
    );
    let lines: Vec<&[u8]> = anchor_line.split_inclusive(|&b| b == b'\n').collect();
    let row: Value =
        serde_json::from_slice(&lines[ANCHOR_LINE_INDEX][..lines[ANCHOR_LINE_INDEX].len() - 1])
            .unwrap();
    let payload_text = row["payload"].as_str().unwrap();
    assert_eq!(payload_text.len(), ANCHOR_PAYLOAD_BYTES);
    assert_eq!(sha256_hex(payload_text.as_bytes()), ANCHOR_PAYLOAD_SHA256);
}
