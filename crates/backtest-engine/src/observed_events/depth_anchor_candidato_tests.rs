//! Pruebas Rust del candidato `depth_anchor` sobre normalizacion, `seal_bundle` y `Replay`
//! en copia privada del consumidor `tree_b` (`20261125-1201-qoder-dv363p2`).
//!
//! Estado: REDACTADA SIN EJECUCION RUST (D89-D92; sin invocacion de Cargo en este encargo).
//! Cobertura focal requerida:
//! 1) Control historico (L2 sin `depth_anchor` + `heartbeat` historico + `Accounting` sin cambios).
//! 2) Ancla valida preservada (directa `gen=2` con `depth_gap_seq` y en espera `gen=1`
//!    `adelantada_sin_hueco`), sin mapear a `Event::Clock` ni disparar `Event::Boundary`.
//! 3) Ancla mal formada o de ambito ajeno rechazada antes de sellar (simbolo fuera de shard,
//!    ruta ajena, shard ajeno, `run_id` ajeno, `connection != 0`, `stream` presente,
//!    `witness_schema != 1`, `depth_generation == 0`, payload no textual/invalido/clave extra/clave
//!    omitida, `hueco_pendiente=true`, `cota_sucesores=0`, `L` fuera de encaje, reloj monotono
//!    invertido, orden de `seq` roto, `depth_gap_seq` incoherente con generacion, `espera` invalida).
//! 4) Ancla valida con recibo invalido (`identical=false`) que atraviesa `parse_row` (6/6 `Atom`)
//!    y alcanza `source_receipt` (`"recibo sin identidad TGLL"`).
//! 5) Tipo desconocido (`r2_plan`, `evento_desconocido_x`) rechazado con
//!    `"infraestructura desconocida; no ignorar"` incluso si se declara en `infrastructure_kinds`,
//!    y `depth_anchor` mal formado nunca cae a `Event::Clock` aunque figure en `infrastructure_kinds`.
//! 6) Ancla valida de simbolo intercalado filtrado (`OTROLIBRO`) preservada en `TGMEVT02` con
//!    `keep=false` sin contaminar `BTCUSDT` en `Replay`.
//!
//! Ejecucion pendiente por el integrador (D89-D92, REGLAS_DE_TRABAJO.md:15):
//! `bash scripts/cargo_semaforo.sh test --offline --locked -p backtest-engine --lib observed_events::tests::depth_anchor_candidato_tests:: -- --test-threads=1`

use super::{Spy, artifact, bundle, config, macros, scratch, select, source_fixture, write_json};
use crate::observed_events::{
    book::{Delta, Snapshot},
    capture::{
        Atom, DepthAnchor, DepthAnchorEvidence, DepthAnchorFrame, DepthAnchorSnapshot,
        DepthAnchorWait, Event, decode_spool_atom,
    },
    contract::{
        Bundle, CAPABILITY, CAPABILITY_DEPTH_ANCHOR, Contract, FORMAT_V1, FORMAT_V2,
        ObservedVersion, Role, Source,
    },
    replay::{MacroRow, Replay},
    seal_bundle, tgll,
    training::{ObservedSession, capabilities},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{io, path::Path};

const RUN_ID: &str = "run-fixture";
const SEGMENT: &str = "hour-3600000-0002";
const HOUR_MS: u64 = 3_600_000;
const SYMBOL: &str = "BTCUSDT";
const OTHER_SYMBOL: &str = "OTROLIBRO";
const DEPTH_STREAM: &str = "btcusdt@depth@100ms";
const DEPTH_GENERATION: u64 = 2;

const EXPECTED_UNKNOWN_INFRA_ERR: &str = "infraestructura desconocida; no ignorar";
const EXPECTED_RECEIPT_IDENTITY_ERR: &str = "recibo sin identidad TGLL";

fn l2_macros() -> Vec<MacroRow> {
    let mut rows = macros();
    rows[0].valid_until_ms = 4_000_000;
    rows
}

#[allow(clippy::too_many_arguments)] // una fila cruda por campo
fn depth_update_row(
    seq: u64,
    ingest_seq: u64,
    recv_utc_ms: u64,
    recv_mono_ns: u64,
    event_ms: u64,
    generation: u64,
    first: u64,
    last: u64,
    previous: u64,
    bid: (&str, &str),
    ask: (&str, &str),
) -> Value {
    let payload = json!({
        "stream": DEPTH_STREAM,
        "data": {
            "e": "depthUpdate",
            "E": event_ms,
            "T": event_ms,
            "s": SYMBOL,
            "U": first,
            "u": last,
            "pu": previous,
            "b": [[bid.0, bid.1]],
            "a": [[ask.0, ask.1]],
        }
    });
    json!({
        "kind": "frame",
        "route": "public",
        "shard": 0,
        "connection": 1,
        "seq": seq,
        "ingest_seq": ingest_seq,
        "recv_utc_ms": recv_utc_ms,
        "recv_mono_ns": recv_mono_ns,
        "run_id": RUN_ID,
        "symbol": SYMBOL,
        "stream": DEPTH_STREAM,
        "depth_generation": generation,
        "payload": payload.to_string(),
    })
}

#[allow(clippy::too_many_arguments)] // una fila cruda por campo
fn snapshot_row(
    seq: u64,
    ingest_seq: u64,
    request_utc_ms: u64,
    request_mono_ns: u64,
    recv_utc_ms: u64,
    recv_mono_ns: u64,
    generation: u64,
    last_update_id: u64,
) -> Value {
    let payload = json!({
        "lastUpdateId": last_update_id,
        "E": request_utc_ms,
        "T": request_utc_ms,
        "bids": [["100.00", "2.00"]],
        "asks": [["100.50", "3.00"]],
    });
    json!({
        "kind": "snapshot",
        "route": "rest",
        "shard": Value::Null,
        "shard_request": 0,
        "connection": 0,
        "seq": seq,
        "ingest_seq": ingest_seq,
        "request_utc_ms": request_utc_ms,
        "request_mono_ns": request_mono_ns,
        "recv_utc_ms": recv_utc_ms,
        "recv_mono_ns": recv_mono_ns,
        "http_status": 200,
        "last_update_id": last_update_id,
        "run_id": RUN_ID,
        "symbol": SYMBOL,
        "stream": Value::Null,
        "depth_generation": generation,
        "payload": payload.to_string(),
    })
}

/// Control historico Binance L2 (5 filas, sin `depth_anchor`), identico byte a byte al control
/// de `0649-agyapp-l2-tree-b-frontera`.
fn control_binance_l2_rows() -> Vec<Value> {
    let depth_gap = json!({
        "kind": "depth_gap",
        "route": "public",
        "shard": 0,
        "connection": 1,
        "seq": 6,
        "ingest_seq": 3,
        "recv_utc_ms": 3_601_009,
        "recv_mono_ns": 1_009_000,
        "run_id": RUN_ID,
        "symbol": SYMBOL,
        "stream": DEPTH_STREAM,
        "depth_generation": DEPTH_GENERATION,
        "previous_u": 116,
        "U": 200,
        "pu": 198,
        "u": 207,
        "reason": "depth predecessor deadline exceeded",
    });
    let apertura = depth_update_row(
        7,
        4,
        3_601_009,
        1_009_000,
        3_601_008,
        DEPTH_GENERATION,
        200,
        207,
        198,
        ("100.00", "2.50"),
        ("100.50", "3.00"),
    );
    let snapshot = snapshot_row(
        2,
        5,
        3_601_009,
        1_009_900,
        3_601_010,
        1_010_000,
        DEPTH_GENERATION,
        205,
    );
    let frente = depth_update_row(
        8,
        6,
        3_601_011,
        1_011_000,
        3_601_010,
        DEPTH_GENERATION,
        208,
        212,
        207,
        ("100.10", "2.75"),
        ("100.50", "2.80"),
    );
    let extremo = depth_update_row(
        10,
        8,
        3_601_013,
        1_013_000,
        3_601_012,
        DEPTH_GENERATION,
        213,
        218,
        212,
        ("100.20", "2.60"),
        ("100.50", "2.70"),
    );
    vec![depth_gap, apertura, snapshot, frente, extremo]
}

fn depth_anchor_direct_evidence_json() -> Value {
    json!({
        "snapshot": {
            "seq": 2,
            "L": 205,
            "recv_mono_ns": 1_010_000,
            "request_mono_ns": 1_009_900,
        },
        "apertura": {
            "seq": 7,
            "connection": 1,
            "recv_mono_ns": 1_009_000,
            "U": 200,
            "u": 207,
            "pu": 198,
        },
        "depth_gap_seq": 6,
        "encaje": {
            "seq": 7,
            "connection": 1,
            "recv_mono_ns": 1_009_000,
            "U": 200,
            "u": 207,
            "pu": 198,
        },
        "frente": {
            "seq": 8,
            "connection": 1,
            "recv_mono_ns": 1_011_000,
            "U": 208,
            "u": 212,
            "pu": 207,
        },
        "espera": Value::Null,
        "hueco_pendiente": false,
        "cota_sucesores": 128,
    })
}

fn depth_anchor_direct_row() -> Value {
    json!({
        "kind": "depth_anchor",
        "route": "public",
        "shard": 0,
        "connection": 0,
        "seq": 9,
        "ingest_seq": 7,
        "recv_utc_ms": 3_601_012,
        "recv_mono_ns": 1_012_000,
        "run_id": RUN_ID,
        "symbol": SYMBOL,
        "depth_generation": DEPTH_GENERATION,
        "witness_schema": 1,
        "payload": depth_anchor_direct_evidence_json().to_string(),
    })
}

/// Secuencia valida de primera generacion (`gen=1`, `depth_gap_seq=null`) con ruta en espera
/// `adelantada_sin_hueco` (`public_l2.rs:326-335,373-387`).
fn waiting_anchor_rows() -> Vec<Value> {
    let apertura = depth_update_row(
        1,
        1,
        3_601_001,
        1_001_000,
        3_601_000,
        1,
        100,
        100,
        99,
        ("100.00", "2.00"),
        ("100.50", "3.00"),
    );
    let snapshot = snapshot_row(1, 2, 3_601_001, 1_001_500, 3_601_002, 1_002_000, 1, 103);
    let encaje = depth_update_row(
        2,
        3,
        3_601_003,
        1_003_000,
        3_601_002,
        1,
        101,
        105,
        100,
        ("100.10", "2.50"),
        ("100.50", "2.90"),
    );
    let evidence = json!({
        "snapshot": {
            "seq": 1,
            "L": 103,
            "recv_mono_ns": 1_002_000,
            "request_mono_ns": 1_001_500,
        },
        "apertura": {
            "seq": 1,
            "connection": 1,
            "recv_mono_ns": 1_001_000,
            "U": 100,
            "u": 100,
            "pu": 99,
        },
        "depth_gap_seq": Value::Null,
        "encaje": {
            "seq": 2,
            "connection": 1,
            "recv_mono_ns": 1_003_000,
            "U": 101,
            "u": 105,
            "pu": 100,
        },
        "frente": {
            "seq": 2,
            "connection": 1,
            "recv_mono_ns": 1_003_000,
            "U": 101,
            "u": 105,
            "pu": 100,
        },
        "espera": {
            "resultado": "adelantada_sin_hueco",
            "frente": {
                "seq": 1,
                "connection": 1,
                "recv_mono_ns": 1_001_000,
                "U": 100,
                "u": 100,
                "pu": 99,
            },
            "observada_mono_ns": 1_002_500,
            "observada_utc_ms": 3_601_002,
        },
        "hueco_pendiente": false,
        "cota_sucesores": 128,
    });
    let anchor = json!({
        "kind": "depth_anchor",
        "route": "public",
        "shard": 0,
        "connection": 0,
        "seq": 3,
        "ingest_seq": 4,
        "recv_utc_ms": 3_601_004,
        "recv_mono_ns": 1_004_000,
        "run_id": RUN_ID,
        "symbol": SYMBOL,
        "depth_generation": 1,
        "witness_schema": 1,
        "payload": evidence.to_string(),
    });
    let extremo = depth_update_row(
        4,
        5,
        3_601_005,
        1_005_000,
        3_601_004,
        1,
        106,
        110,
        105,
        ("100.20", "2.60"),
        ("100.50", "2.70"),
    );
    vec![apertura, snapshot, encaje, anchor, extremo]
}

fn l2_source_fixture_with_symbols(
    root: &Path,
    segment: &str,
    rows: &[Value],
    shard_symbols: &[&str],
) -> Source {
    let dir = root.join(RUN_ID);
    if !dir.exists() {
        std::fs::create_dir(&dir).unwrap();
    }
    let run_path = dir.join("RUN.json");
    if !run_path.exists() {
        write_json(
            &run_path,
            json!({
                "schema": 2,
                "tool": "captura_v2",
                "shards": [{"shard": 0, "route": "public", "symbols": shard_symbols}],
            }),
        );
    }
    let mut raw = Vec::new();
    for row in rows {
        raw.extend(serde_json::to_vec(row).unwrap());
        raw.push(b'\n');
    }
    let mut encoded = Vec::new();
    let report = tgll::encode(
        &raw[..],
        &mut encoded,
        tgll::Params {
            zstd_level: 1,
            block_raw_bytes: 4096,
            window_log: 20,
        },
    )
    .unwrap();
    assert_eq!(report.lines, rows.len() as u64);
    assert_eq!(report.raw_fallback_lines, 0);
    let tgll_path = dir.join(format!("{segment}.tgll"));
    std::fs::write(&tgll_path, encoded).unwrap();
    let tgll = artifact(&tgll_path);
    let gzip_sha = format!("{:x}", Sha256::digest(b"compressed-fixture"));
    let manifest = write_json(
        &dir.join(format!("{segment}.manifest.json")),
        json!({
            "file": format!("{segment}.jsonl.gz"),
            "sha256": gzip_sha,
            "bytes": 18,
            "rows": report.lines,
            "utc_hour_ms": HOUR_MS,
        }),
    );
    let receipt = write_json(
        &dir.join(format!("{segment}.recode.json")),
        json!({
            "format": "TGLL0001",
            "identical": true,
            "file": format!("{segment}.tgll"),
            "sha256": tgll.sha256,
            "bytes": tgll.bytes,
            "utc_hour_ms": HOUR_MS,
            "raw_jsonl_sha256": report.raw_sha256,
            "raw_jsonl_bytes": report.raw_bytes,
            "rows": report.lines,
            "decoded_sha256": report.raw_sha256,
            "decoded_bytes": report.raw_bytes,
            "decoded_rows": report.lines,
            "source_sha256": gzip_sha,
            "source_bytes": 18,
            "source_file": format!("{segment}.jsonl.gz"),
        }),
    );
    Source {
        run: RUN_ID.into(),
        segment: segment.into(),
        hour_ms: HOUR_MS,
        tgll,
        manifest,
        receipt,
        run_manifest: artifact(&run_path),
        gzip: None,
        clock: None,
        raw_sha256: report.raw_sha256,
        raw_bytes: report.raw_bytes,
        rows: report.lines,
    }
}

fn l2_source_fixture(root: &Path, segment: &str, rows: &[Value]) -> Source {
    l2_source_fixture_with_symbols(root, segment, rows, &[SYMBOL])
}

fn poison_receipt_identical_false(source: &mut Source) {
    let mut doc: Value =
        serde_json::from_slice(&std::fs::read(&source.receipt.path).unwrap()).unwrap();
    doc["identical"] = json!(false);
    source.receipt = write_json(&source.receipt.path, doc);
}

fn depth_anchor_contract() -> Contract {
    let mut c = config();
    c.format = FORMAT_V2.into();
    c.capability = CAPABILITY_DEPTH_ANCHOR.into();
    c
}

fn depth_anchor_bundle() -> Bundle {
    let mut part = bundle();
    part.format = FORMAT_V2.into();
    part.capability = CAPABILITY_DEPTH_ANCHOR.into();
    part
}

fn read_candidate_atoms(path: &Path, magic: &[u8; 8]) -> Vec<Atom> {
    let bytes = std::fs::read(path).unwrap();
    assert!(bytes.starts_with(magic));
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

fn line_sha256_lf(row: &Value) -> String {
    let mut bytes = serde_json::to_vec(row).unwrap();
    bytes.push(b'\n');
    format!("{:x}", Sha256::digest(bytes))
}

fn assert_first_four_l2_atoms(atoms: &[Atom]) {
    assert!(atoms.len() >= 4);
    assert_eq!(
        atoms[..4].iter().map(|a| a.origin.seq).collect::<Vec<_>>(),
        vec![3, 4, 5, 6]
    );
    assert!(
        atoms[..4]
            .iter()
            .all(|a| a.keep && a.symbol.as_deref() == Some(SYMBOL))
    );
    assert_eq!(atoms[0].event, Event::Boundary("depth_gap".into()));
    assert_eq!(
        atoms[1].event,
        Event::Depth(Delta {
            generation: DEPTH_GENERATION,
            first: 200,
            last: 207,
            previous: 198,
            bids: vec![("100.00".into(), "2.50".into())],
            asks: vec![("100.50".into(), "3.00".into())],
        })
    );
    assert_eq!(
        atoms[2].event,
        Event::Snapshot(Snapshot {
            generation: DEPTH_GENERATION,
            last: 205,
            bids: vec![("100.00".into(), "2.00".into())],
            asks: vec![("100.50".into(), "3.00".into())],
        })
    );
    assert_eq!(
        atoms[3].event,
        Event::Depth(Delta {
            generation: DEPTH_GENERATION,
            first: 208,
            last: 212,
            previous: 207,
            bids: vec![("100.10".into(), "2.75".into())],
            asks: vec![("100.50".into(), "2.80".into())],
        })
    );
}

#[test]
fn control_historico_l2_y_heartbeat_sin_depth_anchor_conservan_paridad_y_llegan_a_source_receipt() {
    // Parte A: control historico Binance L2 (sin depth_anchor).
    let root = scratch();
    let mut c = config();
    let rows = control_binance_l2_rows();
    let source = l2_source_fixture(&root, SEGMENT, &rows);
    select(&root, &mut c, std::slice::from_ref(&source), "ENTERA");

    let mut part = bundle();
    part.sources.push(source.clone());
    let dir_ok = root.join("candidate-historico-l2-ok");
    let sealed = seal_bundle(part, &c, &dir_ok).unwrap();
    assert!(dir_ok.join("sealed.json").is_file());
    assert!(!dir_ok.join("rejected.json").exists());

    let mut atoms = Vec::new();
    sealed
        .visit_merged(&c, |atom| {
            atoms.push(atom);
            Ok(())
        })
        .unwrap();
    assert_eq!(atoms.len(), 5);
    assert_first_four_l2_atoms(&atoms);
    assert_eq!(atoms[4].origin.seq, 8);
    assert!(
        atoms
            .iter()
            .all(|a| !matches!(a.event, Event::DepthAnchor(_)))
    );

    // Control de recibo invalido sobre datos historicos: llega a source_receipt.
    let mut source_bad = source;
    poison_receipt_identical_false(&mut source_bad);
    let mut part_bad = bundle();
    part_bad.sources.push(source_bad);
    let dir_bad = root.join("candidate-historico-l2-recibo");
    let err = seal_bundle(part_bad, &c, &dir_bad)
        .err()
        .expect("recibo invalido debe rechazarse en source_receipt");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(err.to_string(), EXPECTED_RECEIPT_IDENTITY_ERR);
    assert_eq!(
        read_candidate_atoms(&dir_bad.join("source-0.candidate"), b"TGMEVT01"),
        atoms
    );

    // Parte B: control historico heartbeat via source_fixture original de tests.rs.
    let root_hb = scratch();
    let mut c_hb = config();
    let hb_source = source_fixture(&root_hb, "hour-hb", &[(1, 10), (2, 20)]);
    select(
        &root_hb,
        &mut c_hb,
        std::slice::from_ref(&hb_source),
        "ENTERA",
    );
    let mut hb_part = bundle();
    hb_part.sources.push(hb_source);
    let hb_sealed = seal_bundle(hb_part, &c_hb, &root_hb.join("candidate-hb")).unwrap();
    let mut replay = Replay::new(&c_hb, &hb_sealed.bundle, Spy::default(), l2_macros()).unwrap();
    hb_sealed
        .visit_merged(&c_hb, |atom| {
            assert_eq!(atom.event, Event::Clock);
            replay.push(atom)
        })
        .unwrap();
    replay.finish().unwrap();
    assert_eq!(replay.accounting.rows, 2);
    assert_eq!(replay.accounting.infrastructure, 2);
    assert_eq!(replay.accounting.depth_anchors, 0);
    let accounting_json = serde_json::to_value(&replay.accounting).unwrap();
    assert!(
        accounting_json.get("depth_anchors").is_none(),
        "con 0 anclas, la serializacion historica de Accounting no agrega claves nuevas"
    );
}

#[test]
fn ancla_valida_directa_y_en_espera_se_preservan_en_seal_bundle_y_replay_sin_mapear_a_heartbeat() {
    // Subcaso 1: ancla directa (gen=2, depth_gap_seq=6, espera=null).
    let root = scratch();
    let mut c = depth_anchor_contract();
    let mut rows = control_binance_l2_rows();
    let anchor_row = depth_anchor_direct_row();
    let expected_raw_line_sha = line_sha256_lf(&anchor_row);
    let expected_payload_sha = format!(
        "{:x}",
        Sha256::digest(anchor_row["payload"].as_str().unwrap().as_bytes())
    );
    rows.insert(4, anchor_row);

    let source = l2_source_fixture(&root, SEGMENT, &rows);
    select(&root, &mut c, std::slice::from_ref(&source), "ENTERA");
    let mut part = depth_anchor_bundle();
    part.sources.push(source);
    let dir = root.join("candidate-ancla-directa");
    let sealed = seal_bundle(part, &c, &dir).unwrap();
    assert!(dir.join("sealed.json").is_file());
    assert!(!dir.join("rejected.json").exists());

    let mut atoms = Vec::new();
    sealed
        .visit_merged(&c, |atom| {
            atoms.push(atom);
            Ok(())
        })
        .unwrap();
    assert_eq!(atoms.len(), 6);
    assert_first_four_l2_atoms(&atoms);

    let anchor_atom = &atoms[4];
    assert!(anchor_atom.keep);
    assert_eq!(anchor_atom.symbol.as_deref(), Some(SYMBOL));
    assert_eq!(anchor_atom.event_ms, None);
    assert_eq!(anchor_atom.transaction_ms, None);
    assert_eq!(anchor_atom.origin.run, RUN_ID);
    assert_eq!(anchor_atom.origin.route, "public");
    assert_eq!(anchor_atom.origin.shard, Some(0));
    assert_eq!(anchor_atom.origin.connection, 0);
    assert_eq!(anchor_atom.origin.stream, None);
    assert_eq!(anchor_atom.origin.seq, 7);
    assert_eq!(anchor_atom.origin.capture_seq, 9);
    assert_eq!(anchor_atom.origin.recv, 3_601_012);
    assert_eq!(anchor_atom.origin.mono, 1_012_000);
    assert_eq!(anchor_atom.origin.payload_sha256, expected_payload_sha);

    let expected_direct = DepthAnchor {
        witness_schema: 1,
        run_id: RUN_ID.into(),
        shard: 0,
        symbol: SYMBOL.into(),
        generation: DEPTH_GENERATION,
        raw_line_sha256: expected_raw_line_sha,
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
    };
    assert_eq!(anchor_atom.event, Event::DepthAnchor(expected_direct));
    assert_ne!(anchor_atom.event, Event::Clock);

    // Replay preserva la epoca del libro, no incrementa infrastructure y no inyecta TraceCall/mid.
    let mut replay = Replay::new(&c, &sealed.bundle, Spy::default(), l2_macros()).unwrap();
    for atom in atoms {
        replay.push(atom).unwrap();
    }
    replay.finish().unwrap();
    assert_eq!(replay.epoch, 1);
    assert_eq!(replay.accounting.rows, 6);
    assert_eq!(replay.accounting.boundaries, 1);
    assert_eq!(replay.accounting.infrastructure, 0);
    assert_eq!(replay.accounting.depth_anchors, 1);
    assert_eq!(replay.accounting.quotes, 3);
    assert_eq!(replay.path.calls.len(), 3);
    assert_eq!(replay.har_history.through(3_601_013).unwrap().len(), 3);

    // Subcaso 2: ancla en espera (gen=1, depth_gap_seq=null, espera=adelantada_sin_hueco).
    let root_wait = scratch();
    let mut c_wait = depth_anchor_contract();
    let wait_rows = waiting_anchor_rows();
    let wait_raw_line_sha = line_sha256_lf(&wait_rows[3]);
    let wait_source = l2_source_fixture(&root_wait, "hour-3600000-0001", &wait_rows);
    select(
        &root_wait,
        &mut c_wait,
        std::slice::from_ref(&wait_source),
        "ENTERA",
    );
    let mut wait_part = depth_anchor_bundle();
    wait_part.sources.push(wait_source);
    let wait_sealed = seal_bundle(
        wait_part,
        &c_wait,
        &root_wait.join("candidate-ancla-espera"),
    )
    .unwrap();
    let mut wait_atoms = Vec::new();
    wait_sealed
        .visit_merged(&c_wait, |atom| {
            wait_atoms.push(atom);
            Ok(())
        })
        .unwrap();
    assert_eq!(wait_atoms.len(), 5);
    let expected_wait = DepthAnchor {
        witness_schema: 1,
        run_id: RUN_ID.into(),
        shard: 0,
        symbol: SYMBOL.into(),
        generation: 1,
        raw_line_sha256: wait_raw_line_sha,
        evidence: DepthAnchorEvidence {
            snapshot: DepthAnchorSnapshot {
                seq: 1,
                last_update_id: 103,
                recv_mono_ns: 1_002_000,
                request_mono_ns: 1_001_500,
            },
            apertura: DepthAnchorFrame {
                seq: 1,
                connection: 1,
                recv_mono_ns: 1_001_000,
                first: 100,
                last: 100,
                previous: 99,
            },
            depth_gap_seq: None,
            encaje: DepthAnchorFrame {
                seq: 2,
                connection: 1,
                recv_mono_ns: 1_003_000,
                first: 101,
                last: 105,
                previous: 100,
            },
            frente: DepthAnchorFrame {
                seq: 2,
                connection: 1,
                recv_mono_ns: 1_003_000,
                first: 101,
                last: 105,
                previous: 100,
            },
            espera: Some(DepthAnchorWait {
                resultado: "adelantada_sin_hueco".into(),
                frente: DepthAnchorFrame {
                    seq: 1,
                    connection: 1,
                    recv_mono_ns: 1_001_000,
                    first: 100,
                    last: 100,
                    previous: 99,
                },
                observada_mono_ns: 1_002_500,
                observada_utc_ms: 3_601_002,
            }),
            hueco_pendiente: false,
            cota_sucesores: 128,
        },
    };
    assert_eq!(wait_atoms[3].event, Event::DepthAnchor(expected_wait));

    let mut wait_replay =
        Replay::new(&c_wait, &wait_sealed.bundle, Spy::default(), l2_macros()).unwrap();
    for atom in wait_atoms {
        wait_replay.push(atom).unwrap();
    }
    wait_replay.finish().unwrap();
    assert_eq!(wait_replay.epoch, 0);
    assert_eq!(wait_replay.accounting.boundaries, 0);
    assert_eq!(wait_replay.accounting.infrastructure, 0);
    assert_eq!(wait_replay.accounting.depth_anchors, 1);
    assert_eq!(wait_replay.accounting.quotes, 2);
}

#[test]
fn ancla_mal_formada_y_ambito_ajeno_se_rechazan_sin_sellar() {
    let cases: Vec<(&str, Value, &str)> = vec![
        (
            "simbolo_fuera_de_shard",
            {
                let mut row = depth_anchor_direct_row();
                row["symbol"] = json!("ETHUSDT");
                row
            },
            "simbolo fuera del shard RUN",
        ),
        (
            "ruta_market_ajena",
            {
                let mut row = depth_anchor_direct_row();
                row["route"] = json!("market");
                row
            },
            "depth_anchor fuera de public",
        ),
        (
            "ruta_rest_ajena",
            {
                let mut row = depth_anchor_direct_row();
                row["route"] = json!("rest");
                row["shard"] = Value::Null;
                row
            },
            "depth_anchor fuera de public",
        ),
        (
            "shard_no_declarado",
            {
                let mut row = depth_anchor_direct_row();
                row["shard"] = json!(9);
                row
            },
            "shard/ruta no declarado en RUN",
        ),
        (
            "instancia_run_id_ajeno",
            {
                let mut row = depth_anchor_direct_row();
                row["run_id"] = json!("run-ajeno");
                row
            },
            "depth_anchor de instancia/RUN ajeno",
        ),
        (
            "connection_no_cero",
            {
                let mut row = depth_anchor_direct_row();
                row["connection"] = json!(1);
                row
            },
            "depth_anchor fuera de ambito public/shard/connection",
        ),
        (
            "stream_no_nulo",
            {
                let mut row = depth_anchor_direct_row();
                row["stream"] = json!(DEPTH_STREAM);
                row
            },
            "depth_anchor no admite stream",
        ),
        (
            "witness_schema_no_soportado",
            {
                let mut row = depth_anchor_direct_row();
                row["witness_schema"] = json!(2);
                row
            },
            "witness_schema de depth_anchor no soportado",
        ),
        (
            "generacion_cero",
            {
                let mut row = depth_anchor_direct_row();
                row["depth_generation"] = json!(0);
                row
            },
            "depth_anchor con generacion cero",
        ),
        (
            "payload_inline_no_textual",
            {
                let mut row = depth_anchor_direct_row();
                row["payload"] = depth_anchor_direct_evidence_json();
                row
            },
            "depth_anchor sin payload textual",
        ),
        (
            "payload_json_invalido",
            {
                let mut row = depth_anchor_direct_row();
                row["payload"] = json!("{not-json}");
                row
            },
            "key must be a string",
        ),
        (
            "payload_campo_desconocido",
            {
                let mut ev = depth_anchor_direct_evidence_json();
                ev["campo_extra"] = json!(true);
                let mut row = depth_anchor_direct_row();
                row["payload"] = json!(ev.to_string());
                row
            },
            "depth_anchor payload invalido:",
        ),
        (
            "payload_sin_clave_espera_explicita",
            {
                let mut ev = depth_anchor_direct_evidence_json();
                ev.as_object_mut().unwrap().remove("espera");
                let mut row = depth_anchor_direct_row();
                row["payload"] = json!(ev.to_string());
                row
            },
            "depth_anchor payload sin claves opcionales explicitas",
        ),
        (
            "hueco_pendiente_true",
            {
                let mut ev = depth_anchor_direct_evidence_json();
                ev["hueco_pendiente"] = json!(true);
                let mut row = depth_anchor_direct_row();
                row["payload"] = json!(ev.to_string());
                row
            },
            "depth_anchor con hueco pendiente",
        ),
        (
            "cota_sucesores_cero",
            {
                let mut ev = depth_anchor_direct_evidence_json();
                ev["cota_sucesores"] = json!(0);
                let mut row = depth_anchor_direct_row();
                row["payload"] = json!(ev.to_string());
                row
            },
            "depth_anchor sin cota de sucesores",
        ),
        (
            "snapshot_l_fuera_de_encaje",
            {
                let mut ev = depth_anchor_direct_evidence_json();
                ev["snapshot"]["L"] = json!(208);
                let mut row = depth_anchor_direct_row();
                row["payload"] = json!(ev.to_string());
                row
            },
            "depth_anchor L fuera de encaje",
        ),
        (
            "snapshot_no_posterior_a_apertura",
            {
                let mut ev = depth_anchor_direct_evidence_json();
                ev["snapshot"]["request_mono_ns"] = json!(1_008_500);
                ev["snapshot"]["recv_mono_ns"] = json!(1_009_000);
                let mut row = depth_anchor_direct_row();
                row["payload"] = json!(ev.to_string());
                row
            },
            "depth_anchor snapshot no posterior a apertura",
        ),
        (
            "testigo_anterior_a_frente_monotono",
            {
                let mut row = depth_anchor_direct_row();
                row["recv_mono_ns"] = json!(1_010_500);
                row
            },
            "depth_anchor marca monotona posterior al testigo",
        ),
        (
            "ordinal_frente_no_anterior_a_testigo",
            {
                let mut row = depth_anchor_direct_row();
                row["seq"] = json!(8);
                row
            },
            "depth_anchor seq de frame fuera de rango",
        ),
        (
            "gen2_sin_depth_gap_seq",
            {
                let mut ev = depth_anchor_direct_evidence_json();
                ev["depth_gap_seq"] = Value::Null;
                let mut row = depth_anchor_direct_row();
                row["payload"] = json!(ev.to_string());
                row
            },
            "depth_anchor depth_gap_seq inconsistente con generacion",
        ),
        (
            "espera_con_frente_no_menor_que_l",
            {
                let mut ev = depth_anchor_direct_evidence_json();
                ev["apertura"]["u"] = json!(210);
                ev["encaje"] = ev["frente"].clone();
                ev["snapshot"]["L"] = json!(210);
                ev["espera"] = json!({
                    "resultado": "adelantada_sin_hueco",
                    "frente": ev["apertura"].clone(),
                    "observada_mono_ns": 1_011_500,
                    "observada_utc_ms": 3_601_011,
                });
                let mut row = depth_anchor_direct_row();
                row["payload"] = json!(ev.to_string());
                row
            },
            "depth_anchor frente de espera inconsistente",
        ),
    ];

    for (label, bad_anchor, expected_substr) in cases {
        let root = scratch();
        let mut c = depth_anchor_contract();
        let mut rows = control_binance_l2_rows();
        rows.insert(4, bad_anchor);
        let source = l2_source_fixture(&root, SEGMENT, &rows);
        select(&root, &mut c, std::slice::from_ref(&source), "ENTERA");

        let mut part = depth_anchor_bundle();
        part.sources.push(source);
        let dir = root.join(format!("candidate-bad-{label}"));
        let err = seal_bundle(part, &c, &dir)
            .err()
            .unwrap_or_else(|| panic!("caso {label} debio fallar"));
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "caso {label}");
        assert!(
            err.to_string().contains(expected_substr),
            "caso {label}: obtenido {:?}, esperado {:?}",
            err.to_string(),
            expected_substr
        );
        assert!(!dir.join("sealed.json").exists(), "caso {label}");
        let rejected: Value =
            serde_json::from_slice(&std::fs::read(dir.join("rejected.json")).unwrap()).unwrap();
        assert_eq!(rejected["status"], "rejected", "caso {label}");
        assert_eq!(rejected["reason"], err.to_string(), "caso {label}");
        let spooled = read_candidate_atoms(&dir.join("source-0.candidate"), b"TGMEVT02");
        assert_eq!(spooled.len(), 4, "caso {label}");
        assert_first_four_l2_atoms(&spooled);
    }
}

#[test]
fn ancla_valida_con_recibo_invalido_atraviesa_parse_row_y_llega_a_source_receipt() {
    // Contraste directo con 0649 Fase 2C: antes el ancla abortaba en parse_row con 4 Atom;
    // con el candidato los 6 Atom (incluido Event::DepthAnchor) se vuelcan a source-0.candidate
    // y el rechazo se produce exactamente en source_receipt ("recibo sin identidad TGLL").
    let root = scratch();
    let mut c = depth_anchor_contract();
    let mut rows = control_binance_l2_rows();
    let anchor_row = depth_anchor_direct_row();
    let expected_raw_line_sha = line_sha256_lf(&anchor_row);
    rows.insert(4, anchor_row);

    let mut source = l2_source_fixture(&root, SEGMENT, &rows);
    select(&root, &mut c, std::slice::from_ref(&source), "ENTERA");
    poison_receipt_identical_false(&mut source);

    let mut part = depth_anchor_bundle();
    part.sources.push(source);
    let dir = root.join("candidate-ancla-recibo-invalido");
    let err = seal_bundle(part, &c, &dir)
        .err()
        .expect("recibo con identical=false debe rechazarse en source_receipt");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(err.to_string(), EXPECTED_RECEIPT_IDENTITY_ERR);
    assert_ne!(err.to_string(), EXPECTED_UNKNOWN_INFRA_ERR);
    assert!(!dir.join("sealed.json").exists());
    let rejected: Value =
        serde_json::from_slice(&std::fs::read(dir.join("rejected.json")).unwrap()).unwrap();
    assert_eq!(rejected["status"], "rejected");
    assert_eq!(rejected["reason"], EXPECTED_RECEIPT_IDENTITY_ERR);

    let spooled = read_candidate_atoms(&dir.join("source-0.candidate"), b"TGMEVT02");
    assert_eq!(spooled.len(), 6);
    assert_first_four_l2_atoms(&spooled);
    match &spooled[4].event {
        Event::DepthAnchor(anchor) => {
            assert_eq!(anchor.witness_schema, 1);
            assert_eq!(anchor.run_id, RUN_ID);
            assert_eq!(anchor.symbol, SYMBOL);
            assert_eq!(anchor.generation, DEPTH_GENERATION);
            assert_eq!(anchor.raw_line_sha256, expected_raw_line_sha);
            assert_eq!(anchor.evidence.snapshot.last_update_id, 205);
        }
        other => panic!("fila 5 debio preservar Event::DepthAnchor, obtenido {other:?}"),
    }
    assert_eq!(spooled[5].origin.seq, 8);
}

#[test]
fn tipo_desconocido_permanece_rechazado_incluso_si_se_declara_en_infrastructure_kinds() {
    for unknown_kind in ["r2_plan", "evento_desconocido_x", "depth_anchor_v2"] {
        let root = scratch();
        let mut c = depth_anchor_contract();
        let mut rows = control_binance_l2_rows();
        let unknown_row = json!({
            "kind": unknown_kind,
            "route": "public",
            "shard": 0,
            "connection": 0,
            "seq": 9,
            "ingest_seq": 7,
            "recv_utc_ms": 3_601_012,
            "recv_mono_ns": 1_012_000,
            "run_id": RUN_ID,
            "symbol": SYMBOL,
            "payload": json!({"nota": "tipo desconocido no admitido"}).to_string(),
        });
        rows.insert(4, unknown_row);

        let source = l2_source_fixture(&root, SEGMENT, &rows);
        select(&root, &mut c, std::slice::from_ref(&source), "ENTERA");

        // Fase A: contrato base.
        let mut part_default = depth_anchor_bundle();
        part_default.sources.push(source.clone());
        let dir_default = root.join(format!("candidate-unknown-default-{unknown_kind}"));
        let err = seal_bundle(part_default, &c, &dir_default)
            .err()
            .expect("tipo desconocido debe rechazarse");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(err.to_string(), EXPECTED_UNKNOWN_INFRA_ERR);
        assert!(!dir_default.join("sealed.json").exists());
        assert_eq!(
            read_candidate_atoms(&dir_default.join("source-0.candidate"), b"TGMEVT02").len(),
            4
        );

        // Fase B: incluso agregandolo a Contract.infrastructure_kinds sigue rechazado.
        let mut c_extended = c.clone();
        c_extended.infrastructure_kinds.push(unknown_kind.into());
        let mut part_ext = depth_anchor_bundle();
        part_ext.sources.push(source);
        let dir_ext = root.join(format!("candidate-unknown-ext-{unknown_kind}"));
        let err_ext = seal_bundle(part_ext, &c_extended, &dir_ext)
            .err()
            .expect("lista blanca compilada debe mantener rechazo de tipo desconocido");
        assert_eq!(err_ext.kind(), io::ErrorKind::InvalidData);
        assert_eq!(err_ext.to_string(), EXPECTED_UNKNOWN_INFRA_ERR);
        assert_eq!(
            read_candidate_atoms(&dir_ext.join("source-0.candidate"), b"TGMEVT02").len(),
            4
        );
    }

    // Fase C: agregar "depth_anchor" a infrastructure_kinds NO degrada una ancla invalida a Clock.
    let root = scratch();
    let mut c = depth_anchor_contract();
    c.infrastructure_kinds.push("depth_anchor".into());
    let mut rows = control_binance_l2_rows();
    let mut bad_anchor = depth_anchor_direct_row();
    bad_anchor["run_id"] = json!("run-ajeno");
    rows.insert(4, bad_anchor);
    let source = l2_source_fixture(&root, SEGMENT, &rows);
    select(&root, &mut c, std::slice::from_ref(&source), "ENTERA");
    let mut part = depth_anchor_bundle();
    part.sources.push(source);
    let dir = root.join("candidate-anchor-no-fallback-clock");
    let err = seal_bundle(part, &c, &dir)
        .err()
        .expect("ancla invalida no debe caer a Event::Clock");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(err.to_string(), "depth_anchor de instancia/RUN ajeno");
}

#[test]
fn ancla_filtrada_por_seleccion_preserva_evidencia_en_tgmevt02_sin_contaminar_target_en_replay() {
    // Escenario alineado con 13_CRUCE_L2_DR9: segundo simbolo OTROLIBRO en el mismo shard 0
    // declarado en RUN.json, pero fuera de selection.allowed=["BTCUSDT"].
    let root = scratch();
    let mut c = depth_anchor_contract();
    let mut rows = control_binance_l2_rows();
    rows.insert(4, depth_anchor_direct_row());
    let mut other_anchor = depth_anchor_direct_row();
    other_anchor["symbol"] = json!(OTHER_SYMBOL);
    other_anchor["seq"] = json!(11);
    other_anchor["ingest_seq"] = json!(9);
    other_anchor["recv_utc_ms"] = json!(3_601_014);
    other_anchor["recv_mono_ns"] = json!(1_014_000);
    rows.push(other_anchor);

    let source = l2_source_fixture_with_symbols(&root, SEGMENT, &rows, &[SYMBOL, OTHER_SYMBOL]);
    select(&root, &mut c, std::slice::from_ref(&source), "CON_PODA");
    let mut part = depth_anchor_bundle();
    part.sources.push(source);
    let sealed = seal_bundle(part, &c, &root.join("candidate-intercalado")).unwrap();

    let mut atoms = Vec::new();
    sealed
        .visit_merged(&c, |atom| {
            atoms.push(atom);
            Ok(())
        })
        .unwrap();
    assert_eq!(atoms.len(), 7);
    assert!(atoms[4].keep);
    assert_eq!(atoms[4].symbol.as_deref(), Some(SYMBOL));
    assert!(!atoms[6].keep);
    assert_eq!(atoms[6].symbol.as_deref(), Some(OTHER_SYMBOL));
    assert!(matches!(atoms[6].event, Event::DepthAnchor(_)));

    let mut replay = Replay::new(&c, &sealed.bundle, Spy::default(), l2_macros()).unwrap();
    for atom in atoms {
        replay.push(atom).unwrap();
    }
    replay.finish().unwrap();
    assert_eq!(replay.accounting.rows, 7);
    assert_eq!(replay.accounting.depth_anchors, 1);
    assert_eq!(replay.accounting.filtered, 1);
    assert_eq!(replay.accounting.infrastructure, 0);
    assert_eq!(replay.accounting.quotes, 3);
}

fn bundle_bytes(magic: &[u8], part: &Bundle) -> Vec<u8> {
    let mut bytes = magic.to_vec();
    serde_json::to_writer(&mut bytes, part).unwrap();
    bytes
}

#[test]
fn discovery_y_pares_exactos_de_contrato_bundle_y_capacidad() {
    let discovery: Value = serde_json::from_str(&capabilities().unwrap()).unwrap();
    assert_eq!(
        discovery["capabilities"],
        json!([CAPABILITY, CAPABILITY_DEPTH_ANCHOR])
    );
    let executable = artifact(&std::env::current_exe().unwrap());
    assert_eq!(discovery["binary_sha256"], executable.sha256);
    assert_eq!(discovery["binary_bytes"], executable.bytes);

    let c_v1 = config();
    let c_v2 = depth_anchor_contract();
    let mut v1 = bundle();
    // La validacion de metadatos no necesita abrir la fuente.
    let root = scratch();
    v1.sources.push(l2_source_fixture(
        &root,
        SEGMENT,
        &control_binance_l2_rows(),
    ));
    let mut v2 = depth_anchor_bundle();
    v2.sources = v1.sources.clone();

    for (magic, part, own, other) in [
        (b"TGMOBS01\n", &v1, &c_v1, &c_v2),
        (b"TGMOBS02\n", &v2, &c_v2, &c_v1),
    ] {
        let parsed = Bundle::parse(&bundle_bytes(magic, part)).unwrap();
        assert!(
            parsed
                .validate(own, &part.contract_sha256, Role::Train)
                .is_ok()
        );
        assert!(
            parsed
                .validate(other, &part.contract_sha256, Role::Train)
                .is_err()
        );
    }

    assert!(Bundle::parse(&bundle_bytes(b"TGMOBS01\n", &v2)).is_err());
    assert!(Bundle::parse(&bundle_bytes(b"TGMOBS02\n", &v1)).is_err());
    let mut foreign = v2;
    foreign.capability = format!("{CAPABILITY_DEPTH_ANCHOR}/ajena");
    assert!(Bundle::parse(&bundle_bytes(b"TGMOBS02\n", &foreign)).is_err());
    let mut foreign_contract = c_v2.clone();
    foreign_contract.capability = CAPABILITY.into();
    assert!(foreign_contract.validate().is_err());

    let dir = root.join("productor-v1-con-contrato-v2");
    let err = seal_bundle(v1, &c_v2, &dir).err().unwrap();
    assert_eq!(err.to_string(), "bundle incompatible con contrato");
    assert!(!dir.exists());

    // El selector v1 con contrato v2 falla antes de resolver las rutas de entrada.
    let definition = write_json(&root.join("contract.json"), json!(c_v2));
    let mut args = vec![
        "train_forest".into(),
        SYMBOL.into(),
        "--input-format".into(),
        FORMAT_V1.into(),
        "--observed-contract".into(),
        definition.path.to_string_lossy().into_owned(),
        "--manifest-budget-bytes".into(),
        definition.bytes.to_string(),
    ];
    let err = ObservedSession::prepare(&mut args, |_, _, _, _| (0.0, 0.0))
        .err()
        .unwrap();
    assert_eq!(err.to_string(), "selector observado discrepa del contrato");
}

#[test]
fn depth_anchor_declarado_v1_se_rechaza_antes_del_payload_y_sin_sellado() {
    let root = scratch();
    let mut c = config();
    c.infrastructure_kinds.push("depth_anchor".into());
    let mut part = bundle();
    let mut anchor = depth_anchor_direct_row();
    anchor["payload"] = json!("no es JSON");
    let mut rows = control_binance_l2_rows();
    rows.insert(4, anchor);
    part.sources.push(l2_source_fixture(&root, SEGMENT, &rows));
    select(&root, &mut c, &part.sources, "ENTERA");
    let dir = root.join("candidate-ancla-mal-declarada");

    let err = seal_bundle(part, &c, &dir).err().unwrap();
    assert_eq!(
        err.to_string(),
        "depth_anchor requiere contrato observed-events-v2"
    );
    assert!(!dir.join("sealed.json").exists());
    assert!(dir.join("rejected.json").exists());
    let atoms = read_candidate_atoms(&dir.join("source-0.candidate"), b"TGMEVT01");
    assert_eq!(atoms.len(), 4);
    assert_first_four_l2_atoms(&atoms);

    // El spool v1 tambien rechaza la etiqueta antes de interpretar su contenido.
    let mut injected = serde_json::to_value(&atoms[0]).unwrap();
    injected["event"] = json!({"DepthAnchor": "payload de Atom deliberadamente invalido"});
    let bytes = serde_json::to_vec(&injected).unwrap();
    let err = decode_spool_atom(&bytes, ObservedVersion::V1).unwrap_err();
    assert!(
        err.to_string()
            .contains("registro TGMEVT01 incompatible: unknown variant")
    );
    assert!(err.to_string().contains("DepthAnchor"));
}

#[test]
fn historico_conserva_frames_y_recibo_v1_y_v2_declara_su_capacidad() {
    let root = scratch();
    let mut c_v1 = config();
    let mut part_v1 = bundle();
    part_v1.sources.push(l2_source_fixture(
        &root,
        SEGMENT,
        &control_binance_l2_rows(),
    ));
    select(&root, &mut c_v1, &part_v1.sources, "ENTERA");
    let mut c_v2 = depth_anchor_contract();
    c_v2.selection = c_v1.selection.clone();
    let mut part_v2 = depth_anchor_bundle();
    part_v2.sources = part_v1.sources.clone();
    let dir_v1 = root.join("candidate-v1");
    let dir_v2 = root.join("candidate-v2");
    let sealed_v1 = seal_bundle(part_v1, &c_v1, &dir_v1).unwrap();
    let mut sealed_v2 = seal_bundle(part_v2, &c_v2, &dir_v2).unwrap();

    let spool_v1 = std::fs::read(dir_v1.join("source-0.candidate")).unwrap();
    let spool_v2 = std::fs::read(dir_v2.join("source-0.candidate")).unwrap();
    let frames_v1 = spool_v1.strip_prefix(b"TGMEVT01").unwrap();
    let frames_v2 = spool_v2.strip_prefix(b"TGMEVT02").unwrap();
    assert_eq!(frames_v1, frames_v2);

    let read_receipt = |dir: &Path| -> Value {
        serde_json::from_slice(&std::fs::read(dir.join("sealed.json")).unwrap()).unwrap()
    };
    let receipt_v1 = read_receipt(&dir_v1);
    let receipt_v2 = read_receipt(&dir_v2);
    let source_v1 = artifact(&dir_v1.join("source-0.candidate"));
    let source_v2 = artifact(&dir_v2.join("source-0.candidate"));
    assert_eq!(
        receipt_v1,
        json!({"status":"sealed","format":"TGMEVT01","sources":[source_v1]})
    );
    assert_eq!(
        receipt_v2,
        json!({"status":"sealed","format":"TGMEVT02","capability":CAPABILITY_DEPTH_ANCHOR,"sources":[source_v2]})
    );
    assert!(sealed_v1.visit_merged(&c_v1, |_| Ok(())).is_ok());
    assert!(sealed_v2.visit_merged(&c_v2, |_| Ok(())).is_ok());

    // Incluso si se reetiqueta el Bundle en memoria, la magia corta antes del primer Atom.
    sealed_v2.bundle.format = FORMAT_V1.into();
    sealed_v2.bundle.capability = CAPABILITY.into();
    let err = sealed_v2
        .visit_merged(&c_v1, |_| {
            panic!("se leyo un Atom con cabecera incompatible")
        })
        .unwrap_err();
    assert_eq!(err.to_string(), "cabecera shard invalida");
}

#[test]
fn v2_conserva_orden_entre_segmentos_y_huella_cruda_hasta_replay() {
    let root = scratch();
    let mut c = depth_anchor_contract();
    let control = control_binance_l2_rows();
    let anchor = depth_anchor_direct_row();
    let expected_sha = line_sha256_lf(&anchor);
    let anchor_seq = anchor["ingest_seq"].as_u64().unwrap();
    let late = l2_source_fixture(&root, "late", &[anchor, control[4].clone()]);
    let early = l2_source_fixture(&root, "early", &control[..4]);
    let mut part = depth_anchor_bundle();
    part.sources = vec![late, early];
    select(&root, &mut c, &part.sources, "ENTERA");
    let sealed = seal_bundle(part, &c, &root.join("candidate")).unwrap();
    let mut replay = Replay::new(&c, &sealed.bundle, Spy::default(), l2_macros()).unwrap();
    let mut trace = Vec::new();
    sealed
        .visit_merged(&c, |atom| {
            trace.push((atom.origin.seq, atom.origin.segment.clone()));
            if let Event::DepthAnchor(anchor) = &atom.event {
                assert_eq!(anchor.raw_line_sha256, expected_sha);
            }
            replay.push(atom)
        })
        .unwrap();
    let expected: Vec<_> = control[..4]
        .iter()
        .map(|row| (row["ingest_seq"].as_u64().unwrap(), "early".to_owned()))
        .chain([
            (anchor_seq, "late".to_owned()),
            (
                control[4]["ingest_seq"].as_u64().unwrap(),
                "late".to_owned(),
            ),
        ])
        .collect();
    assert_eq!(trace, expected);
    assert_eq!(replay.accounting.depth_anchors, 1);
}
