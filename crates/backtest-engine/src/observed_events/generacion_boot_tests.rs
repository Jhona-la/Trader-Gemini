//! Arnes nativo de la generacion entre segmentos de un mismo RUN.
//!
//! Propuesta de la tarea 20261128-0336-qoder-l2-generacion-entre-segmentos
//! (agente qoder, modo lectura). NO COMPILADO: sin cargo por encargo. Su
//! sintaxis no esta verificada y se entrega como mapeo del fixture nativo
//! para el turno Rust del titular del semaforo.
//!
//! Prerrequisitos (composicion declarada, ninguno aplicado):
//!   1. Sujeto 1443 (replay.rs e4e041bb..., capture.rs b6e5618a...,
//!      contract.rs 5b58e42e...).
//!   2. Candidato 0232: lector del sello (clock: Option<Artifact> en Source,
//!      read_clock_seal + verify_clock_row; diffs del 0232).
//!   3. Propuesta 0305: transporte del sello al registro del spool (Origin
//!      gana clock_unit_ns/clock_zero_ms/clock_name/clock_boot_seq) y guarda
//!      O6 de unidad (diffs/propuesta-transporte-linaje.diff).
//!   4. Propuesta 0336: guarda de generacion (diffs/propuesta-generacion-boot.diff
//!      de esta carpeta: sealed_boot_seq por RUN, reset en el cambio de RUN,
//!      rechazo de regresion y detencion del aumento no definido, todo ANTES
//!      de prefix.update).
//!
//! Registro (patron de tests.rs:1984-1991 con path explicito): anadir en
//! tests.rs, junto a los otros dos modulos de fixture:
//!   #[path = "generacion_boot_tests.rs"]
//!   mod generacion_boot_tests;
//!
//! Los bytes embebidos son los insumos sellados del 0131/0232 verificados
//! por huella (5855a30b... la base, 01637a6b... el RUN, 636c7bd4... el
//! descriptor genuino). Los descriptores derivados solo mutan
//! generation.boot_seq (o run_id en el RUN nuevo) y se serializan compactos
//! con claves ordenadas: mismos bytes y misma huella que el oraculo Python
//! de esta carpeta (verificacion-oraculo.json, insumos).

use super::*;
use crate::observed_events::contract::{CAPABILITY_DEPTH_ANCHOR, FORMAT_V2};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RUN_ID: &str = "run-gap-sintetico";
const RUN_OTRO: &str = "run-otro-corrida";
const SEG_A: &str = "hour-3600000-0003";
const SEG_B: &str = "hour-3600000-0005";
const HOUR_MS: u64 = 3_600_000;
const STARTED_MS: u64 = 3_600_000;
const FACTOR_US: u64 = 1_000;

const SHA_BASE: &str = "5855a30b846214db195c7c38543598fb3fe18a29f933e71cb17e4b01b409eed6";
const SHA_RUN: &str = "01637a6b4e2740e0c86f6ab69da93c00cfcfabdad36bfad16d687c0a981f7155";
const SHA_CLOCK_US: &str = "636c7bd440b020969f6b386718486bd4532d220e5ebf3d32f29207302a35009a";
const SHA_CLOCK_BOOT2: &str = "f68dea25144dac0fd23c0da8ab0db703e361324c163d5772f30b4824b0588d27";
const SHA_CLOCK_BOOT3: &str = "2835394fe9f71ffc8962aaf8c916276995788d80b518565ab45dc7cfb0d44747";
const SHA_CLOCK_OTRO: &str = "ca343f01033fec0c925f435dce199997db3fa141c85acef776af63f0d861913d";

const MSG_REGRESION: &str = "regresion de generacion de reloj dentro del RUN";
const MSG_AUMENTO: &str =
    "boot_seq de reloj crece dentro del RUN: regla vigente no define el reinicio";

// Bytes exactos del insumo sellado base-0003.jsonl del 0131 (8 filas).
const BASE_ROWS: &str = r#"{"connection":1,"depth_generation":2,"ingest_seq":2,"kind":"frame","payload":"{\"data\":{\"E\":3601006,\"T\":3601006,\"U\":495,\"a\":[[\"50.50\",\"2.00\"]],\"b\":[[\"50.00\",\"1.50\"]],\"e\":\"depthUpdate\",\"pu\":494,\"s\":\"OTROLIBRO\",\"u\":500},\"stream\":\"otrolibro@depth@100ms\"}","recv_mono_ns":1007000,"recv_utc_ms":3601007,"route":"public","run_id":"run-gap-sintetico","seq":5,"shard":0,"stream":"otrolibro@depth@100ms","symbol":"OTROLIBRO"}
{"U":200,"connection":1,"depth_generation":2,"ingest_seq":3,"kind":"depth_gap","previous_u":116,"pu":198,"reason":"depth predecessor deadline exceeded","recv_mono_ns":1009000,"recv_utc_ms":3601009,"route":"public","run_id":"run-gap-sintetico","seq":6,"shard":0,"stream":"l2test@depth@100ms","symbol":"L2TEST","u":207}
{"connection":1,"depth_generation":2,"ingest_seq":4,"kind":"frame","payload":"{\"data\":{\"E\":3601008,\"T\":3601008,\"U\":200,\"a\":[[\"100.50\",\"3.00\"]],\"b\":[[\"100.00\",\"2.50\"]],\"e\":\"depthUpdate\",\"pu\":198,\"s\":\"L2TEST\",\"u\":207},\"stream\":\"l2test@depth@100ms\"}","recv_mono_ns":1009000,"recv_utc_ms":3601009,"route":"public","run_id":"run-gap-sintetico","seq":7,"shard":0,"stream":"l2test@depth@100ms","symbol":"L2TEST"}
{"connection":0,"depth_generation":2,"http_status":200,"ingest_seq":5,"kind":"snapshot","last_update_id":205,"payload":"{\"E\":3601009,\"T\":3601009,\"asks\":[[\"100.50\",\"3.00\"]],\"bids\":[[\"100.00\",\"2.00\"]],\"lastUpdateId\":205}","recv_mono_ns":1010000,"recv_utc_ms":3601010,"request_mono_ns":1009900,"request_utc_ms":3601009,"route":"rest","run_id":"run-gap-sintetico","seq":2,"shard":null,"shard_request":0,"stream":null,"symbol":"L2TEST"}
{"connection":1,"depth_generation":2,"ingest_seq":6,"kind":"frame","payload":"{\"data\":{\"E\":3601010,\"T\":3601010,\"U\":208,\"a\":[[\"100.50\",\"2.80\"]],\"b\":[[\"100.10\",\"2.75\"]],\"e\":\"depthUpdate\",\"pu\":207,\"s\":\"L2TEST\",\"u\":212},\"stream\":\"l2test@depth@100ms\"}","recv_mono_ns":1011000,"recv_utc_ms":3601011,"route":"public","run_id":"run-gap-sintetico","seq":8,"shard":0,"stream":"l2test@depth@100ms","symbol":"L2TEST"}
{"connection":0,"depth_generation":2,"ingest_seq":7,"kind":"depth_anchor","payload":"{\"apertura\":{\"U\":200,\"connection\":1,\"pu\":198,\"recv_mono_ns\":1009000,\"seq\":7,\"u\":207},\"cota_sucesores\":128,\"depth_gap_seq\":6,\"encaje\":{\"U\":200,\"connection\":1,\"pu\":198,\"recv_mono_ns\":1009000,\"seq\":7,\"u\":207},\"espera\":null,\"frente\":{\"U\":208,\"connection\":1,\"pu\":207,\"recv_mono_ns\":1011000,\"seq\":8,\"u\":212},\"hueco_pendiente\":false,\"snapshot\":{\"L\":205,\"recv_mono_ns\":1010000,\"request_mono_ns\":1009900,\"seq\":2}}","recv_mono_ns":1012000,"recv_utc_ms":3601012,"route":"public","run_id":"run-gap-sintetico","seq":9,"shard":0,"symbol":"L2TEST","witness_schema":1}
{"connection":1,"depth_generation":2,"ingest_seq":8,"kind":"frame","payload":"{\"data\":{\"E\":3601012,\"T\":3601012,\"U\":213,\"a\":[[\"100.50\",\"2.70\"]],\"b\":[[\"100.20\",\"2.60\"]],\"e\":\"depthUpdate\",\"pu\":212,\"s\":\"L2TEST\",\"u\":218},\"stream\":\"l2test@depth@100ms\"}","recv_mono_ns":1013000,"recv_utc_ms":3601013,"route":"public","run_id":"run-gap-sintetico","seq":10,"shard":0,"stream":"l2test@depth@100ms","symbol":"L2TEST"}
{"connection":1,"depth_generation":2,"ingest_seq":9,"kind":"frame","payload":"{\"data\":{\"E\":3601013,\"T\":3601013,\"U\":495,\"a\":[[\"50.50\",\"1.90\"]],\"b\":[[\"50.00\",\"1.60\"]],\"e\":\"depthUpdate\",\"pu\":494,\"s\":\"OTROLIBRO\",\"u\":500},\"stream\":\"otrolibro@depth@100ms\"}","recv_mono_ns":1014000,"recv_utc_ms":3601014,"route":"public","run_id":"run-gap-sintetico","seq":11,"shard":0,"stream":"otrolibro@depth@100ms","symbol":"OTROLIBRO"}
"#;

// Bytes exactos del RUN.json sellado del 1107 (started_utc_ms 3600000).
const RUN_JSON: &str = r#"{
  "archive_order": "ingest_seq is global across UTC-hour segments; seq is per shard",
  "derivacion_fixture": "20261127-1107-agyapp-l2-fixture-nativo",
  "origen": "sintetico",
  "payload_encoding": "original UTF-8 text as a JSON string",
  "public_redundancy": {
    "depth_rows": 128
  },
  "schema": 2,
  "shards": [
    {
      "route": "public",
      "shard": 0,
      "symbols": [
        "L2TEST",
        "OTROLIBRO"
      ]
    }
  ],
  "started_utc_ms": 3600000,
  "symbols": [
    "L2TEST",
    "OTROLIBRO"
  ],
  "tool": "captura_v2",
  "venue": "sintetico"
}
"#;

// Bytes exactos del descriptor CLOCK genuino (boot_seq 1, us-relativo-run).
const CLOCK_US: &str = r#"{"clock_schema":1,"expected":{"formula":"(recv_utc_ms - started_utc_ms) * 1000","tolerance_ns":0},"family":"monotonic","field":"recv_mono_ns","generation":{"boot_seq":1,"run_id":"run-gap-sintetico","started_utc_ms":3600000},"kind":"derivado","origin":{"derivacion":"20261127-1107-agyapp-l2-fixture-nativo","origen":"sintetico","tool":"captura_v2"},"unit":{"name":"us-relativo-run","unit_ns":1000,"zero":"started_utc_ms"}}
"#;

fn sha256_hex(datos: &[u8]) -> String {
    format!("{:x}", Sha256::digest(datos))
}

fn filas(texto: &str) -> Vec<Value> {
    texto
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

// Segmento B del caso G: las 8 filas de la base con ingest_seq/recv/seq
// avanzados 8 y mono recalculado con la formula canonica us desde
// started_utc_ms del RUN (identica derivacion a gen_oraculo.py).
fn filas_derivadas_us() -> Vec<Value> {
    filas(BASE_ROWS)
        .into_iter()
        .map(|mut f| {
            let ingest = f["ingest_seq"].as_u64().unwrap() + 8;
            let recv = f["recv_utc_ms"].as_u64().unwrap() + 8;
            f["ingest_seq"] = json!(ingest);
            f["recv_utc_ms"] = json!(recv);
            f["recv_mono_ns"] = json!((recv - STARTED_MS) * FACTOR_US);
            f["seq"] = json!(f["seq"].as_u64().unwrap() + 8);
            f
        })
        .collect()
}

// Descriptor derivado: muta generation.boot_seq del genuino. La
// re-serializacion compacta con claves ordenadas (serde_json::Map es
// BTreeMap sin la feature preserve_order) reproduce los bytes del oraculo.
fn descriptor_con_boot(boot: u64) -> Vec<u8> {
    let mut sello: Value = serde_json::from_str(CLOCK_US).unwrap();
    sello["generation"]["boot_seq"] = json!(boot);
    let mut bytes = serde_json::to_vec(&sello).unwrap();
    bytes.push(b'\n');
    bytes
}

fn descriptor_run_otro() -> Vec<u8> {
    let mut sello: Value = serde_json::from_str(CLOCK_US).unwrap();
    sello["generation"]["run_id"] = json!(RUN_OTRO);
    let mut bytes = serde_json::to_vec(&sello).unwrap();
    bytes.push(b'\n');
    bytes
}

// Fuente de un segmento en su propia raiz: RUN.json sellado, TGLL de las
// filas, recibo con ancla clock_manifest_sha256 y artefacto CLOCK-<run>.json
// (patron de l2_source_fixture_with_symbols del sujeto, con el sello del
// candidato 0232). descriptor: None = legado sin ancla ni artefacto.
fn fuente_generacion(
    root: &Path,
    run: &str,
    segment: &str,
    filas_seg: &[Value],
    descriptor: Option<&[u8]>,
) -> Source {
    let dir = root.join(run);
    std::fs::create_dir_all(&dir).unwrap();
    let run_path = dir.join("RUN.json");
    if !run_path.exists() {
        std::fs::write(&run_path, RUN_JSON.as_bytes()).unwrap();
    }
    let mut raw = Vec::new();
    for fila in filas_seg {
        raw.extend(serde_json::to_vec(fila).unwrap());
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
    assert_eq!(report.lines, filas_seg.len() as u64);
    let tgll_path = dir.join(format!("{segment}.tgll"));
    std::fs::write(&tgll_path, encoded).unwrap();
    let tgll = artifact(&tgll_path);
    let gzip_sha = format!("{:x}", Sha256::digest(b"compressed-fixture"));
    let manifest = write_json(
        &dir.join(format!("{segment}.manifest.json")),
        json!({"file":format!("{segment}.jsonl.gz"),"sha256":gzip_sha,"bytes":18,"rows":report.lines,"utc_hour_ms":HOUR_MS}),
    );
    let mut recibo = json!({
        "format":"TGLL0001",
        "identical":true,
        "file":format!("{segment}.tgll"),
        "sha256":tgll.sha256,
        "bytes":tgll.bytes,
        "utc_hour_ms":HOUR_MS,
        "raw_jsonl_sha256":report.raw_sha256,
        "raw_jsonl_bytes":report.raw_bytes,
        "rows":report.lines,
        "decoded_sha256":report.raw_sha256,
        "decoded_bytes":report.raw_bytes,
        "decoded_rows":report.lines,
        "source_sha256":gzip_sha,
        "source_bytes":18,
        "source_file":format!("{segment}.jsonl.gz"),
        "run":run,
        "run_manifest_sha256":sha256_hex(RUN_JSON.as_bytes()),
        "segment":segment,
    });
    let clock = descriptor.map(|bytes| {
        let clock_path = dir.join(format!("CLOCK-{run}.json"));
        std::fs::write(&clock_path, bytes).unwrap();
        recibo["clock_manifest_sha256"] = json!(sha256_hex(bytes));
        artifact(&clock_path)
    });
    let receipt = write_json(&dir.join(format!("{segment}.recode.json")), recibo);
    Source {
        run: run.into(),
        segment: segment.into(),
        hour_ms: HOUR_MS,
        tgll,
        manifest,
        receipt,
        run_manifest: artifact(&run_path),
        gzip: None,
        clock,
        raw_sha256: report.raw_sha256,
        raw_bytes: report.raw_bytes,
        rows: report.lines,
    }
}

fn contrato_generacion(runs: &[&str]) -> Contract {
    let mut c = config();
    c.format = FORMAT_V2.into();
    c.capability = CAPABILITY_DEPTH_ANCHOR.into();
    c.universe = vec!["L2TEST".into(), "OTROLIBRO".into()];
    c.target = "L2TEST".into();
    c.runs = runs.iter().map(|r| (*r).into()).collect();
    c
}

fn bundle_generacion(sources: Vec<Source>) -> Bundle {
    let mut part = bundle();
    part.format = FORMAT_V2.into();
    part.capability = CAPABILITY_DEPTH_ANCHOR.into();
    part.symbol = "L2TEST".into();
    part.sources = sources;
    part
}

// Corre seal_bundle + visit_merged + Replay::push y devuelve
// (error del replay, filas acreditadas en accounting, atomos visitados).
fn correr_caso(runs: &[&str], fuentes: Vec<Source>) -> (Option<io::Error>, u64, u64) {
    let root = scratch();
    let mut c = contrato_generacion(runs);
    select(&root, &mut c, &fuentes, "ENTERA");
    let part = bundle_generacion(fuentes);
    let sealed = seal_bundle(part, &c, &root.join("candidate-generacion")).unwrap();
    let mut replay = Replay::new(&c, &sealed.bundle, Spy::default(), macros()).unwrap();
    let mut visitados = 0u64;
    let resultado = sealed.visit_merged(&c, |atom| {
        visitados += 1;
        replay.push(atom)
    });
    (resultado.err(), replay.accounting.rows, visitados)
}

#[test]
fn huellas_de_los_insumos_sellados_y_los_descriptores_derivados() {
    assert_eq!(sha256_hex(BASE_ROWS.as_bytes()), SHA_BASE);
    assert_eq!(sha256_hex(RUN_JSON.as_bytes()), SHA_RUN);
    assert_eq!(sha256_hex(CLOCK_US.as_bytes()), SHA_CLOCK_US);
    // El descriptor genuino re-serializa byte a byte (canonico compacto).
    assert_eq!(descriptor_con_boot(1), CLOCK_US.as_bytes());
    // Derivados del caso G: solo generation.boot_seq cambia.
    assert_eq!(sha256_hex(&descriptor_con_boot(2)), SHA_CLOCK_BOOT2);
    assert_eq!(sha256_hex(&descriptor_con_boot(3)), SHA_CLOCK_BOOT3);
    // RUN nuevo: solo generation.run_id cambia (identidad propia, boot 1).
    assert_eq!(sha256_hex(&descriptor_run_otro()), SHA_CLOCK_OTRO);
    // Orden del merge: 16 filas, secuencia 2..17 estrictamente creciente.
    let mut secuencia: Vec<u64> = filas(BASE_ROWS)
        .iter()
        .chain(filas_derivadas_us().iter())
        .map(|f| f["ingest_seq"].as_u64().unwrap())
        .collect();
    let original = secuencia.clone();
    secuencia.sort();
    secuencia.dedup();
    assert_eq!(original, secuencia);
    assert_eq!(secuencia.first().copied(), Some(2));
    assert_eq!(secuencia.last().copied(), Some(17));
}

#[test]
fn g1_regresion_de_generacion_2_a_1_se_rechaza_antes_de_extender_el_prefix() {
    let root = scratch();
    let fuente_a = fuente_generacion(
        &root.join("raiz-a"),
        RUN_ID,
        SEG_A,
        &filas(BASE_ROWS),
        Some(&descriptor_con_boot(2)),
    );
    let fuente_b = fuente_generacion(
        &root.join("raiz-b"),
        RUN_ID,
        SEG_B,
        &filas_derivadas_us(),
        Some(CLOCK_US.as_bytes()),
    );
    let (error, filas_acreditadas, visitados) = correr_caso(&[RUN_ID], vec![fuente_a, fuente_b]);
    let error = error.expect("la regresion 2->1 debe rechazarse");
    assert_eq!(error.to_string(), MSG_REGRESION);
    // Punto de rechazo ANTES de extender el prefix: accounting.rows se
    // incrementa tras prefix.update (replay.rs:582 del sujeto), y el latch
    // de push (replay.rs:524-531) congela el replay en el primer error.
    // 8 filas acreditadas == la fila 9 (ingest_seq 10) nunca entro al linaje.
    assert_eq!(filas_acreditadas, 8);
    assert_eq!(visitados, 9);
}

#[test]
fn g2_gemelo_2_a_2_es_elegible() {
    let root = scratch();
    let fuente_a = fuente_generacion(
        &root.join("raiz-a"),
        RUN_ID,
        SEG_A,
        &filas(BASE_ROWS),
        Some(&descriptor_con_boot(2)),
    );
    let fuente_b = fuente_generacion(
        &root.join("raiz-b"),
        RUN_ID,
        SEG_B,
        &filas_derivadas_us(),
        Some(&descriptor_con_boot(2)),
    );
    let (error, filas_acreditadas, _) = correr_caso(&[RUN_ID], vec![fuente_a, fuente_b]);
    assert!(error.is_none(), "el gemelo 2->2 continua la generacion");
    assert_eq!(filas_acreditadas, 16);
}

#[test]
fn g3_run_distinto_parte_en_1_con_identidad_propia() {
    let root = scratch();
    let fuente_a = fuente_generacion(
        &root.join("raiz-a"),
        RUN_ID,
        SEG_A,
        &filas(BASE_ROWS),
        Some(&descriptor_con_boot(2)),
    );
    let filas_otro: Vec<Value> = filas(BASE_ROWS)
        .into_iter()
        .map(|mut f| {
            f["run_id"] = json!(RUN_OTRO);
            f
        })
        .collect();
    let fuente_c = fuente_generacion(
        &root.join("raiz-c"),
        RUN_OTRO,
        SEG_A,
        &filas_otro,
        Some(&descriptor_run_otro()),
    );
    let (error, filas_acreditadas, _) = correr_caso(&[RUN_ID, RUN_OTRO], vec![fuente_a, fuente_c]);
    assert!(
        error.is_none(),
        "el reset por RUN (533-545) permite partir en 1"
    );
    assert_eq!(filas_acreditadas, 16);
}

#[test]
fn g4_aumento_2_a_3_queda_detenido_fail_closed() {
    let root = scratch();
    let fuente_a = fuente_generacion(
        &root.join("raiz-a"),
        RUN_ID,
        SEG_A,
        &filas(BASE_ROWS),
        Some(&descriptor_con_boot(2)),
    );
    let fuente_b = fuente_generacion(
        &root.join("raiz-b"),
        RUN_ID,
        SEG_B,
        &filas_derivadas_us(),
        Some(&descriptor_con_boot(3)),
    );
    let (error, filas_acreditadas, visitados) = correr_caso(&[RUN_ID], vec![fuente_a, fuente_b]);
    let error = error.expect("el aumento 2->3 debe detenerse fail-closed");
    assert_eq!(error.to_string(), MSG_AUMENTO);
    assert_eq!(filas_acreditadas, 8);
    assert_eq!(visitados, 9);
}

#[test]
fn g5_legado_nd_permanece_distinto_y_sin_rechazo() {
    let root = scratch();
    let fuente_a = fuente_generacion(&root.join("raiz-a"), RUN_ID, SEG_A, &filas(BASE_ROWS), None);
    let fuente_b = fuente_generacion(
        &root.join("raiz-b"),
        RUN_ID,
        SEG_B,
        &filas_derivadas_us(),
        None,
    );
    let (error, filas_acreditadas, _) = correr_caso(&[RUN_ID], vec![fuente_a, fuente_b]);
    assert!(
        error.is_none(),
        "con clock None la guarda no opiniona (N/D)"
    );
    assert_eq!(filas_acreditadas, 16);
    // El linaje del legado (campos null en el prefix por el transporte 0305)
    // queda distinto de cualquier generacion sellada: ver M2R del oraculo
    // (matriz-oraculo.tsv) para la relacion de digests.
}

#[test]
fn g1_prefijo_directo_8_tras_rechazo_de_la_fila_9() {
    // Pines calculados externamente con los spools TGMEVT02 del turno 0607.
    const CORTE_8: &str = "5186ea10b66a37cda08dff0dfafd638778401b2bf3e6a284f7b78d21a470fd95";
    const POSITIVO_16: &str = "6f4caa9c5adf6eae0783ccbe6b030286ec87bb1b904ae9e2172da0678099ce50";
    const POSITIVO_MUTADO_16: &str =
        "7cdeb94d52fd3bf02dc27da3c4c89e0dc777d034bf1ac0a94d32f118f16a2d81";
    const RAW_B: &str = "9f150ff52a4170a0ea38f91642d15149784fa36f2251a9d6103ac3d4d222cb9b";
    const RAW_B_MUTADO: &str = "64042285dbd7abf2aba3f70b9eafd765058096f038ae4c7c6dd9dc036789b221";

    #[derive(Debug)]
    struct Medicion {
        acreditadas: u64,
        visitadas: u64,
        error: Option<String>,
        antes_de_9: String,
        al_terminar_visita: String,
        cursor: Option<(u64, u64)>,
    }

    fn medir(clock_b: &[u8], mutar: bool) -> Medicion {
        let root = scratch();
        let fuente_a = fuente_generacion(
            &root.join("raiz-a"),
            RUN_ID,
            SEG_A,
            &filas(BASE_ROWS),
            Some(&descriptor_con_boot(2)),
        );
        let mut fila_b = filas_derivadas_us();
        assert_eq!(fila_b[1]["ingest_seq"], json!(11));
        assert_eq!(fila_b[1]["kind"], json!("depth_gap"));
        if mutar {
            fila_b[1]["reason"] = json!("prefijo g: cambio posterior al rechazo");
        }
        let fuente_b =
            fuente_generacion(&root.join("raiz-b"), RUN_ID, SEG_B, &fila_b, Some(clock_b));
        assert_eq!(
            fuente_b.raw_sha256,
            if mutar { RAW_B_MUTADO } else { RAW_B }
        );

        let fuentes = vec![fuente_a, fuente_b];
        let mut c = contrato_generacion(&[RUN_ID]);
        select(&root, &mut c, &fuentes, "ENTERA");
        let sealed = seal_bundle(
            bundle_generacion(fuentes),
            &c,
            &root.join("candidate-generacion"),
        )
        .unwrap();
        let mut replay = Replay::new(&c, &sealed.bundle, Spy::default(), macros()).unwrap();
        let mut visitadas = 0;
        let mut antes_de_9 = None;
        let resultado = sealed.visit_merged(&c, |atom| {
            visitadas += 1;
            assert_eq!(atom.origin.seq, visitadas + 1);
            if visitadas == 9 {
                assert_eq!(replay.accounting.rows, 8);
                assert_eq!(replay.cursor(), Some((3_601_014, 9)));
                assert_eq!(atom.origin.row, 1);
                assert_eq!(atom.origin.segment, SEG_B);
                antes_de_9 = Some(replay.prefix_sha256_for_test());
            }
            replay.push(atom)
        });
        assert!(replay.frozen.is_empty());
        Medicion {
            acreditadas: replay.accounting.rows,
            visitadas,
            error: resultado.err().map(|error| error.to_string()),
            antes_de_9: antes_de_9.expect("la visita debe alcanzar la fila 9"),
            al_terminar_visita: replay.prefix_sha256_for_test(),
            cursor: replay.cursor(),
        }
    }

    let g1 = medir(CLOCK_US.as_bytes(), false);
    let g1_mutado = medir(CLOCK_US.as_bytes(), true);
    for rechazo in [&g1, &g1_mutado] {
        assert_eq!((rechazo.acreditadas, rechazo.visitadas), (8, 9));
        assert_eq!(rechazo.error.as_deref(), Some(MSG_REGRESION));
        assert_eq!(rechazo.cursor, Some((3_601_014, 9)));
        assert_eq!(rechazo.antes_de_9, CORTE_8);
        assert_eq!(rechazo.al_terminar_visita, rechazo.antes_de_9);
    }

    let boot2 = descriptor_con_boot(2);
    let g2 = medir(&boot2, false);
    let g2_mutado = medir(&boot2, true);
    for (positivo, esperado) in [(&g2, POSITIVO_16), (&g2_mutado, POSITIVO_MUTADO_16)] {
        assert_eq!((positivo.acreditadas, positivo.visitadas), (16, 16));
        assert!(positivo.error.is_none());
        assert_eq!(positivo.cursor, Some((3_601_022, 17)));
        assert_eq!(positivo.antes_de_9, CORTE_8);
        assert_eq!(positivo.al_terminar_visita, esperado);
    }
    assert_ne!(g2.al_terminar_visita, g2_mutado.al_terminar_visita);
    println!("prefijo interno de prueba g1={g1:?} g1_mutado={g1_mutado:?}");
    println!("prefijo interno de prueba g2={g2:?} g2_mutado={g2_mutado:?}");
}
