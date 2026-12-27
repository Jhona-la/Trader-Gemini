//! Todos los numeros de este archivo son fixtures sinteticos, no calibracion.
//! Ejecutar por el integrador en serie por el registro global del core.
use super::*;
use super::{
    book::{Book, BookUpdate, Delta, Snapshot},
    capture::{Atom, Event, Mark, Origin, Trade},
    contract::*,
    core_path::*,
    replay::*,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

fn placeholder() -> Artifact {
    Artifact {
        path: PathBuf::from("fixture-no-io"),
        sha256: "a".repeat(64),
        bytes: 1,
    }
}
fn config() -> Contract {
    let a = placeholder();
    Contract {
        format: "observed-events-v1".into(),
        capability: CAPABILITY.into(),
        quote_source: "snapshot_depth_l1".into(),
        target: "BTCUSDT".into(),
        universe: vec!["BTCUSDT".into()],
        runs: vec!["run-fixture".into(), "run-second".into()],
        normalizer: a.clone(),
        bridge: a.clone(),
        binary: a.clone(),
        calibration: a.clone(),
        measurement: a.clone(),
        calendar: a.clone(),
        selection: a.clone(),
        instruments: a.clone(),
        macro_series: a,
        required_context: vec![],
        infrastructure_kinds: vec!["heartbeat".into()],
        parameters: Parameters {
            horizon_ms: 2,
            stride_ms: 2,
            warmup_ms: 1,
            first_sample_ms: 3,
            max_attempts: 100,
            quote_ttl_ms: 100,
            trade_ttl_ms: 100,
            context_ttl_ms: 10,
            capital: 1000.0,
            trees: 2,
            lr: 0.1,
            depth: 2,
            min_child: 1,
            lambda: 1.0,
            patience: 1,
            gate_margin: 0.01,
        },
        limits: Limits {
            block_bytes: 100_000,
            line_bytes: 20_000,
            dictionary_bytes: 1_000_000,
            io_bytes: 4096,
            zstd_window_log: 20,
            manifest_bytes: 1_000_000,
            frame_bytes: 30_000,
            spool_bytes: 1_000_000,
            sources: 8,
            levels: 16,
            pending_depth: 16,
            dedup: 100,
            price_points: 100,
            pending_labels: 100,
            samples: 100,
        },
    }
}
fn bundle() -> Bundle {
    Bundle {
        format: "observed-events-v1".into(),
        capability: CAPABILITY.into(),
        role: Role::Train,
        contract_sha256: "b".repeat(64),
        symbol: "BTCUSDT".into(),
        score_start_ms: 0,
        score_end_ms: 20,
        sources: vec![],
    }
}
fn quote() -> Quote {
    Quote {
        bid: 100.0,
        ask: 102.0,
        bid_qty: 2.0,
        ask_qty: 3.0,
    }
}
fn snapshot() -> Snapshot {
    Snapshot {
        generation: 1,
        last: 10,
        bids: vec![("100".into(), "2".into())],
        asks: vec![("102".into(), "3".into())],
    }
}
fn delta(first: u64, last: u64, previous: u64) -> Delta {
    Delta {
        generation: 1,
        first,
        last,
        previous,
        bids: vec![],
        asks: vec![],
    }
}
fn atom(seq: u64, t: u64, event: Event) -> Atom {
    Atom {
        origin: Origin {
            run: "run-fixture".into(),
            segment: "hour-fixture".into(),
            tgll_sha256: "c".repeat(64),
            row: seq,
            seq,
            recv: t,
            mono: t * 100,
            capture_seq: seq,
            route: "market".into(),
            stream: None,
            shard: Some(0),
            connection: 1,
            payload_sha256: "d".repeat(64),
            clock_unit_ns: None,
            clock_zero_ms: None,
            clock_name: None,
            clock_boot_seq: None,
        },
        symbol: Some("BTCUSDT".into()),
        event_ms: Some(t),
        transaction_ms: None,
        keep: true,
        event,
    }
}
fn trade(id: u64) -> Trade {
    Trade {
        id,
        price: 101.0,
        quantity: 0.25,
        maker: true,
    }
}
fn macros() -> Vec<MacroRow> {
    let mut omni = vec![0.0; 54];
    omni[21] = 100.0;
    omni[22] = 1000.0;
    omni[23] = 2000.0;
    omni[24] = 20.0;
    vec![MacroRow {
        available_ms: 0,
        event_ms: 0,
        valid_until_ms: 1000,
        omni,
    }]
}
#[derive(Default)]
struct Spy {
    calls: Vec<TraceCall>,
    resets: Vec<u64>,
    liquidations: usize,
}
impl EnginePath for Spy {
    fn reset_epoch(&mut self, e: u64) -> Result<()> {
        self.resets.push(e);
        Ok(())
    }
    fn call(&mut self, c: &TraceCall, _: &[f64; 54]) -> Result<()> {
        c.validate()?;
        self.calls.push(c.clone());
        Ok(())
    }
    fn liquidation(&mut self, _: &str, e: u64, t: u64, _: bool, n: f64) -> Result<()> {
        require(t <= e && n.is_finite() && n >= 0.0, "fixture liquidation")?;
        self.liquidations += 1;
        Ok(())
    }
    fn vector(&mut self, _: &str, _: &[f64; 54]) -> Result<(Vec<f32>, Vec<usize>)> {
        let mut v = vec![0.0; god_engine_core::ml_inference::NanoForest::ML_VECTOR_DIM];
        for (i, c) in self.calls.iter().enumerate() {
            let k = i % v.len();
            v[k] += c.current_price as f32;
        }
        Ok((v, vec![]))
    }
    fn check(&self) -> Result<()> {
        Ok(())
    }
}
fn seeded<'a>(c: &'a Contract, b: &'a Bundle) -> Replay<'a, Spy> {
    let mut r = Replay::new(c, b, Spy::default(), macros()).unwrap();
    r.push(atom(1, 1, Event::Snapshot(snapshot()))).unwrap();
    r.push(atom(2, 1, Event::Depth(delta(10, 10, 9)))).unwrap();
    r.push(atom(3, 1, Event::Trade(trade(1)))).unwrap();
    r
}
fn group<P: EnginePath>(r: &mut Replay<'_, P>, seq: u64, t: u64, id: u64) {
    r.push(atom(seq, t, Event::Depth(delta(id + 9, id + 9, id + 8))))
        .unwrap();
    r.push(atom(seq + 1, t, Event::Trade(trade(id)))).unwrap();
}
static NEXT: AtomicU64 = AtomicU64::new(0);
fn scratch() -> PathBuf {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!(
        "tg-observed-v1-{}-{now}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&p).unwrap();
    p
}
fn artifact(path: &Path) -> Artifact {
    let (bytes, sha256) = digest(path).unwrap();
    Artifact {
        path: path.into(),
        bytes,
        sha256,
    }
}
fn write_json(path: &Path, v: Value) -> Artifact {
    std::fs::write(path, serde_json::to_vec(&v).unwrap()).unwrap();
    artifact(path)
}
fn source_stub() -> Source {
    let a = placeholder();
    Source {
        run: "run-fixture".into(),
        segment: "hour-fixture".into(),
        hour_ms: 0,
        tgll: a.clone(),
        manifest: a.clone(),
        receipt: a.clone(),
        run_manifest: a,
        gzip: None,
        clock: None,
        raw_sha256: "e".repeat(64),
        raw_bytes: 1,
        rows: 1,
    }
}
fn heartbeat(seq: u64, t: u64) -> Vec<u8> {
    serde_json::to_vec(&json!({"kind":"heartbeat","route":"market","shard":0,"connection":1,"seq":seq,"ingest_seq":seq,"recv_utc_ms":t,"recv_mono_ns":t*100})).unwrap()
}
fn source_fixture(root: &Path, segment: &str, rows: &[(u64, u64)]) -> Source {
    let dir = root.join("run-fixture");
    if !dir.exists() {
        std::fs::create_dir(&dir).unwrap();
    }
    let run_path = dir.join("RUN.json");
    if !run_path.exists() {
        write_json(
            &run_path,
            json!({"schema":2,"tool":"captura_v2","shards":[{"shard":0,"route":"market","symbols":["BTCUSDT"]}]}),
        );
    }
    let mut raw = Vec::new();
    for (seq, t) in rows {
        raw.extend(heartbeat(*seq, *t));
        raw.push(b'\n');
    }
    let mut encoded = Vec::new();
    let report = tgll::encode(
        &raw[..],
        &mut encoded,
        tgll::Params {
            zstd_level: 1,
            block_raw_bytes: 256,
            window_log: 20,
        },
    )
    .unwrap();
    let tgll_path = dir.join(format!("{segment}.tgll"));
    std::fs::write(&tgll_path, encoded).unwrap();
    let tgll = artifact(&tgll_path);
    let gzip_sha = format!("{:x}", Sha256::digest(b"compressed-fixture"));
    let manifest = write_json(
        &dir.join(format!("{segment}.manifest.json")),
        json!({"file":format!("{segment}.jsonl.gz"),"sha256":gzip_sha,"bytes":18,"rows":report.lines,"utc_hour_ms":0}),
    );
    let receipt = write_json(
        &dir.join(format!("{segment}.recode.json")),
        json!({"format":"TGLL0001","identical":true,"file":format!("{segment}.tgll"),"sha256":tgll.sha256,"bytes":tgll.bytes,"utc_hour_ms":0,"raw_jsonl_sha256":report.raw_sha256,"raw_jsonl_bytes":report.raw_bytes,"rows":report.lines,"decoded_sha256":report.raw_sha256,"decoded_bytes":report.raw_bytes,"decoded_rows":report.lines,"source_sha256":gzip_sha,"source_bytes":18,"source_file":format!("{segment}.jsonl.gz")}),
    );
    Source {
        run: "run-fixture".into(),
        segment: segment.into(),
        hour_ms: 0,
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
fn select(root: &Path, c: &mut Contract, sources: &[Source], decision: &str) {
    let mut rows: Vec<Value> = sources.iter().map(|s|json!({"run":s.run,"segment":s.segment,"hour_ms":s.hour_ms,"decision":decision,"allowed":["BTCUSDT"],"excluded":{},"auxiliaries":{}})).collect();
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

#[test]
fn selection_cannot_rewrite_published_fences() {
    let root = scratch();
    let mut c = config();
    let source = source_fixture(&root, "hour-a", &[(1, 1)]);
    select(&root, &mut c, std::slice::from_ref(&source), "ENTERA");
    let mut rows: Value =
        serde_json::from_slice(&std::fs::read(&c.selection.path).unwrap()).unwrap();
    rows[0]["excluded"] = json!(["BTCUSDT"]);
    c.selection = write_json(&root.join("changed-selection.json"), rows);
    let mut b = bundle();
    b.sources.push(source);
    assert!(seal_bundle(b, &c, &root.join("candidate")).is_err());
}

#[test]
fn cli_capabilities_and_roles() {
    let c = config();
    assert!(c.validate().is_ok());
    for mode in ["observed-events-v99", "", "--in"] {
        assert!(
            input_spec(&[
                "bin".into(),
                "BTCUSDT".into(),
                "--input-format".into(),
                mode.into()
            ])
            .is_err()
        );
    }
    assert!(
        input_spec(&[
            "bin".into(),
            "BTCUSDT".into(),
            "--input-format=observed-events-v1".into()
        ])
        .is_err()
    );
    let mut args: Vec<String> = [
        "bin",
        "BTCUSDT",
        "--input-format",
        "observed-events-v1",
        "--in",
        "a",
        "--early-stop-in",
        "early",
        "--val-in",
        "b",
        "--test-in",
        "c",
        "--observed-contract",
        "contract",
        "--observed-work-dir",
        "work",
        "--manifest-budget-bytes",
        "1000000",
        "--out-dir",
        "out",
        "--label",
        "vol",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert!(observed_cli(&args, &c).is_ok());
    args.extend(["--horizon-ms".into(), "999".into()]);
    assert!(observed_cli(&args, &c).is_err());
    args.truncate(args.len() - 2);
    for flag in ["--promote", "--unknown"] {
        let mut a = args.clone();
        a.push(flag.into());
        assert!(observed_cli(&a, &c).is_err());
    }
    let i = args.iter().position(|a| a == "vol").unwrap();
    args[i] = "volu".into();
    assert!(observed_cli(&args, &c).is_err());
    let mut b = bundle();
    b.sources.push(source_stub());
    assert!(b.validate(&c, &"b".repeat(64), Role::Selection).is_err());
}

#[test]
fn unsupported_observed_input_rejected_by_shared_readers() {
    for magic in [
        b"TGMOBS01",
        b"TGMOBS02",
        b"TGMEVT01",
        b"TGMEVT02",
        b"TGLL0001",
        b"TGMOBS99",
    ] {
        let mut bytes = vec![0; 40];
        bytes[..8].copy_from_slice(magic);
        assert!(crate::tick_replayer::TickOrigin::try_from_header(&bytes).is_err());
        assert!(crate::tick_replayer::try_cuerpo_de_ticks(&bytes).is_err());
        assert!(crate::label_evidence::Tape::parse(&bytes, true).is_err());
    }
}

#[test]
fn snapshot_depth_reconstruction() {
    let mut b = Book::new(16, 16);
    assert!(matches!(
        b.delta(delta(9, 9, 8)).unwrap(),
        BookUpdate::Waiting
    ));
    assert!(matches!(
        b.snapshot(snapshot()).unwrap(),
        BookUpdate::Waiting
    ));
    let mut bridge = delta(10, 11, 9);
    bridge.bids = vec![("99".into(), "7".into()), ("100.000".into(), "0".into())];
    let BookUpdate::Ready(q) = b.delta(bridge).unwrap() else {
        panic!("bridge")
    };
    assert_eq!(q.bid, 99.0);
    assert_eq!(q.bid_qty, 7.0);
    let mut withdrawal = delta(12, 12, 11);
    withdrawal.bids = vec![("98".into(), "0".into()), ("99".into(), "0".into())];
    assert!(matches!(b.delta(withdrawal).unwrap(), BookUpdate::Boundary));
    assert!(b.quote().is_err());
}

#[test]
fn decimal_price_order_and_absolute_quantities() {
    let mut b = Book::new(16, 16);
    let mut snap = snapshot();
    snap.bids = vec![("9.9".into(), "1".into()), ("10.000".into(), "2".into())];
    b.snapshot(snap).unwrap();
    let mut d = delta(10, 10, 9);
    d.bids = vec![("10".into(), "3".into())];
    let BookUpdate::Ready(q) = b.delta(d).unwrap() else {
        panic!()
    };
    assert_eq!((q.bid, q.bid_qty), (10.0, 3.0));
}

#[test]
fn snapshot_bridge_edges_generation_and_pu() {
    for (first, last, ready) in [(9, 10, true), (10, 10, true), (11, 11, false)] {
        let mut b = Book::new(16, 16);
        b.snapshot(snapshot()).unwrap();
        assert_eq!(
            matches!(
                b.delta(delta(first, last, first - 1)).unwrap(),
                BookUpdate::Ready(_)
            ),
            ready
        );
    }
    let mut b = Book::new(16, 16);
    b.snapshot(snapshot()).unwrap();
    b.delta(delta(10, 10, 9)).unwrap();
    assert!(matches!(
        b.delta(delta(11, 11, 8)).unwrap(),
        BookUpdate::Boundary
    ));
    let mut b = Book::new(16, 16);
    b.delta(delta(10, 10, 9)).unwrap();
    let mut s = snapshot();
    s.generation = 2;
    assert!(matches!(b.snapshot(s).unwrap(), BookUpdate::Boundary));
}

#[test]
fn observed_book_prevents_core_fallback() {
    for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut q = quote();
        q.bid_qty = value;
        assert!(q.validate().is_err());
        let mut q = quote();
        q.ask_qty = value;
        assert!(q.validate().is_err());
    }
    let mut q = quote();
    q.bid = q.ask;
    assert!(q.validate().is_err());
    q = quote();
    q.bid_qty = f64::MAX;
    q.ask_qty = f64::MAX;
    assert!(q.validate().is_err());
    let mut q = quote();
    q.bid = f64::MAX / 2.0;
    q.ask = f64::MAX;
    assert!(q.validate().is_err());
    let c = config();
    let b = bundle();
    let mut r = Replay::new(&c, &b, Spy::default(), macros()).unwrap();
    r.push(atom(1, 1, Event::Trade(trade(1)))).unwrap();
    assert!(r.path.calls.is_empty());
    assert_eq!(r.accounting.missing_book_trades, 1);
}

#[test]
fn only_observed_aggtrades_update_flow() {
    let c = config();
    let b = bundle();
    let mut r = seeded(&c, &b);
    assert_eq!(r.path.calls.iter().filter(|c| c.is_trade).count(), 1);
    r.push(atom(4, 1, Event::Trade(trade(1)))).unwrap();
    assert_eq!(r.accounting.duplicate_trades, 1);
    assert_eq!(r.path.calls.len(), 2);
    let mut conflict = trade(1);
    conflict.quantity = 2.0;
    assert!(r.push(atom(5, 1, Event::Trade(conflict))).is_err());
    assert!(r.finish().is_err());
    assert_eq!(r.path.calls[0].trade_qty, 0.0);
    assert!(!r.path.calls[0].is_trade);
    assert_eq!(r.path.calls[1].trade_qty, 0.25);
    assert!(r.path.calls[1].maker);
}

#[test]
fn quote_source_is_single_and_stable() {
    let c = config();
    let b = bundle();
    let mut r = seeded(&c, &b);
    let mut other = quote();
    other.bid = 900.0;
    other.ask = 901.0;
    r.push(atom(
        4,
        1,
        Event::BookTicker {
            quote: other,
            id: 99,
        },
    ))
    .unwrap();
    assert_eq!(r.path.calls.len(), 2);
    assert_eq!(r.path.calls[0].quote, quote());
    r.push(atom(5, 2, Event::Boundary("gap".into()))).unwrap();
    r.push(atom(6, 3, Event::Trade(trade(2)))).unwrap();
    assert_eq!(r.path.calls.len(), 2);
}

#[test]
fn equal_time_group_cut() {
    let c = config();
    let b = bundle();
    let mut r = seeded(&c, &b);
    group(&mut r, 4, 3, 2);
    assert!(r.frozen.is_empty());
    r.push(atom(6, 3, Event::Trade(trade(2)))).unwrap();
    assert!(r.frozen.is_empty());
    let mut next = atom(7, 5, Event::Clock);
    next.keep = false;
    r.push(next).unwrap();
    assert_eq!(r.frozen.len(), 1);
    assert_eq!(r.frozen[0].cut_seq, 6);
    assert_eq!(r.frozen[0].t, 3);
    assert_eq!(r.frozen[0].baseline, 0.0);
}

#[test]
fn future_suffix_cannot_change_features() {
    let c = config();
    let b = bundle();
    let run = |price: &str| {
        let mut r = seeded(&c, &b);
        group(&mut r, 4, 3, 2);
        let mut d = delta(12, 12, 11);
        d.asks = vec![("102".into(), "0".into()), (price.into(), "3".into())];
        r.push(atom(6, 5, Event::Depth(d))).unwrap();
        r.push(atom(7, 5, Event::Trade(trade(3)))).unwrap();
        r.finish().unwrap();
        (r.frozen[0].clone(), r.samples[0].label)
    };
    let (a, ya) = run("104");
    let (b, yb) = run("106");
    assert_eq!(a, b);
    assert_ne!(ya, yb);
}

#[test]
fn forward_labels_and_trailing_baseline() {
    let points = [
        (10, 500.0),
        (10, 900.0),
        (11, 110.0),
        (12, 121.0),
        (13, 999.0),
    ];
    let y = realized(points.into_iter(), 100.0, 10, 12)
        .unwrap()
        .unwrap();
    assert_eq!(y, (0.1f64 * 0.1 + 0.1 * 0.1).sqrt() * 100.0);
    assert_eq!(
        realized([(11, 100.0)].into_iter(), 100.0, 10, 12).unwrap(),
        Some(0.0)
    );
    assert_eq!(
        realized([(10, 999.0)].into_iter(), 100.0, 10, 12).unwrap(),
        None
    );
}

#[test]
fn warmup_and_coverage_epochs() {
    let mut c = config();
    c.parameters.warmup_ms = 100;
    let b = bundle();
    let mut r = seeded(&c, &b);
    group(&mut r, 4, 3, 2);
    r.finish().unwrap();
    assert!(r.frozen.is_empty());
    let c = config();
    let mut r = seeded(&c, &b);
    group(&mut r, 4, 3, 2);
    r.push(atom(6, 4, Event::Boundary("stall".into()))).unwrap();
    assert_eq!(r.frozen.len(), 1);
    r.finish().unwrap();
    assert!(r.samples.is_empty());
    assert_eq!(r.frozen[0].epoch, 0);
    assert!(r.epoch > 0);
    let mut r = seeded(&c, &b);
    let mut other = atom(1, 3, Event::Clock);
    other.origin.run = "run-second".into();
    r.push(other).unwrap();
    assert!(r.epoch > 0);
    assert!(r.coverage.is_empty());
}

#[test]
fn context_and_macro_asof() {
    let c = config();
    let b = bundle();
    let mut r = seeded(&c, &b);
    let mut m = atom(
        4,
        4,
        Event::Mark(Mark {
            price: 4.0,
            funding: Some(0.01),
            next_funding: Some(9999),
        }),
    );
    m.symbol = Some("FTMUSDT".into());
    m.event_ms = Some(2);
    r.push(m).unwrap();
    assert_eq!(
        r.context.as_of("FTMUSDT", 4, r.epoch, 10).unwrap(),
        Some(4.0)
    );
    assert!(r.context.as_of("FTMUSDT", 3, r.epoch, 10).is_err());
    assert_eq!(r.context.as_of("FTMUSDT", 15, r.epoch, 10).unwrap(), None);
    assert_eq!(r.path.calls.len(), 2);
    r.push(atom(5, 16, Event::Boundary("RUN".into()))).unwrap();
    assert_eq!(r.context.as_of("FTMUSDT", 16, r.epoch, 10).unwrap(), None);
    let mut rows = macros();
    rows[0].available_ms = 10;
    assert!(macro_asof(&rows, 9).is_err());
    assert!(macro_asof(&rows, 10).is_ok());
    rows[0].event_ms = 11;
    assert!(macro_asof(&rows, 10).is_err());
}

#[test]
fn liquidation_separation() {
    let c = config();
    let b = bundle();
    let mut r = seeded(&c, &b);
    r.push(atom(
        4,
        4,
        Event::Force {
            event_ms: 2,
            trade_ms: 1,
            buy: false,
            notional: 20.0,
        },
    ))
    .unwrap();
    assert_eq!(r.path.calls.len(), 2);
    assert_eq!(r.path.liquidations, 1);
    assert!(
        r.push(atom(
            5,
            5,
            Event::Force {
                event_ms: 2,
                trade_ms: 3,
                buy: true,
                notional: 20.0
            }
        ))
        .is_err()
    );
}

#[test]
fn bounded_state_and_budget_failure() {
    let mut b = Book::new(1, 1);
    let mut s = snapshot();
    s.bids.push(("99".into(), "1".into()));
    assert!(b.snapshot(s).is_err());
    let mut b = Book::new(16, 1);
    b.delta(delta(9, 9, 8)).unwrap();
    assert!(b.delta(delta(10, 10, 9)).is_err());
    let mut c = config();
    c.limits.dedup = 1;
    let part = bundle();
    let mut r = seeded(&c, &part);
    assert!(r.push(atom(4, 3, Event::Trade(trade(2)))).is_err());
    let mut c = config();
    c.limits.price_points = 1;
    let mut r = seeded(&c, &part);
    assert!(r.push(atom(4, 2, Event::Depth(delta(11, 11, 10)))).is_err());
}

#[test]
fn source_identity_and_hash_units() {
    let root = scratch();
    let mut c = config();
    let mut source = source_fixture(&root, "hour-a", &[(1, 1)]);
    select(&root, &mut c, std::slice::from_ref(&source), "ENTERA");
    source.raw_sha256 = source.tgll.sha256.clone();
    let mut b = bundle();
    b.sources.push(source);
    let dir = root.join("candidate");
    assert!(seal_bundle(b, &c, &dir).is_err());
    assert!(!dir.join("sealed.json").exists());
    assert!(dir.join("rejected.json").exists());
    let mut a = artifact(&c.selection.path);
    a.sha256 = "0".repeat(64);
    assert!(a.verify().is_err());
}

#[test]
fn selection_and_accounting() {
    let c = config();
    let source = source_stub();
    let raw = heartbeat(1, 10);
    assert!(
        !capture::normalize_fixture(&raw, &source, &c, json!({}), json!({}), json!({}))
            .unwrap()
            .symbol
            .is_some()
    );
    let root = scratch();
    let mut c = config();
    let source = source_fixture(&root, "hour-a", &[(1, 1)]);
    select(&root, &mut c, std::slice::from_ref(&source), "FUERA");
    let mut b = bundle();
    let mut unavailable = source;
    unavailable.tgll.path = root.join("no-se-abre.tgll");
    b.sources.push(unavailable);
    let sealed = seal_bundle(b, &c, &root.join("candidate")).unwrap();
    let mut count = 0;
    sealed
        .visit_merged(&c, |_| {
            count += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(count, 0);
}

#[test]
fn merge_and_clock_prefix() {
    let root = scratch();
    let mut c = config();
    let a = source_fixture(&root, "hour-a", &[(1, 10), (3, 20)]);
    let b = source_fixture(&root, "hour-b", &[(2, 30), (4, 25)]);
    select(&root, &mut c, &[a.clone(), b.clone()], "ENTERA");
    let mut part = bundle();
    part.sources = vec![b, a];
    let sealed = seal_bundle(part, &c, &root.join("candidate")).unwrap();
    let part = sealed.bundle.clone();
    let mut replay = Replay::new(&c, &part, Spy::default(), macros()).unwrap();
    let mut trace = Vec::new();
    sealed
        .visit_merged(&c, |mut a| {
            a.keep = false;
            let seq = a.origin.seq;
            replay.push(a)?;
            trace.push((seq, replay.cursor().unwrap().0));
            Ok(())
        })
        .unwrap();
    assert_eq!(trace, vec![(1, 10), (2, 30), (3, 30), (4, 30)]);
}

#[test]
fn late_integrity_is_transactional() {
    let root = scratch();
    let mut c = config();
    let mut source = source_fixture(&root, "hour-a", &[(1, 1), (2, 2)]);
    select(&root, &mut c, std::slice::from_ref(&source), "ENTERA");
    let encoded = std::fs::read(&source.tgll.path).unwrap();
    let mut payload = Vec::new();
    zstd::stream::Decoder::new(&encoded[8..])
        .unwrap()
        .read_to_end(&mut payload)
        .unwrap();
    let index = payload.len() - 2;
    payload[index] ^= 1;
    let mut corrupt = tgll::MAGIC.to_vec();
    let mut z = zstd::stream::Encoder::new(&mut corrupt, 1).unwrap();
    z.window_log(20).unwrap();
    z.write_all(&payload).unwrap();
    z.finish().unwrap();
    std::fs::write(&source.tgll.path, corrupt).unwrap();
    source.tgll = artifact(&source.tgll.path);
    let mut part = bundle();
    part.sources.push(source);
    let dir = root.join("candidate");
    assert!(seal_bundle(part, &c, &dir).is_err());
    assert!(dir.join("source-0.candidate").metadata().unwrap().len() > 8);
    assert!(dir.join("rejected.json").exists());
    assert!(!dir.join("sealed.json").exists());
}

#[test]
fn tgll_bytes_and_lines_parity() {
    let raw = b"{\"v\":\"0001\"}\r\n\nraw\0fallback\n{\"v\":\"0002\"}";
    let mut encoded = Vec::new();
    let a = tgll::encode(
        &raw[..],
        &mut encoded,
        tgll::Params {
            zstd_level: 1,
            block_raw_bytes: 8,
            window_log: 20,
        },
    )
    .unwrap();
    let mut decoded = Vec::new();
    let b = tgll::decode(&encoded[..], &mut decoded).unwrap();
    assert_eq!(&decoded, raw);
    assert_eq!(a.raw_sha256, b.raw_sha256);
    let mut visited = Vec::new();
    let c = tgll::visit_lines(
        &encoded[..],
        tgll::VisitLimits {
            max_block_bytes: 10000,
            max_line_bytes: 1000,
            max_dictionary_bytes: 100000,
            io_buffer_bytes: 4096,
            zstd_window_log_max: 20,
        },
        |line| {
            visited.extend_from_slice(line);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(visited, raw);
    assert_eq!(
        (a.lines, a.raw_bytes, a.raw_sha256),
        (c.lines, c.raw_bytes, c.raw_sha256)
    );
}

#[test]
fn purge_and_later_holdout() {
    let frozen = |t, end| Frozen {
        t,
        label_end: end,
        epoch: 0,
        run: "run-fixture".into(),
        cut_seq: t,
        baseline: 0.0,
        features: vec![],
        sanitized: vec![],
        row_payload_sha256: String::new(),
        prefix_sha256: String::new(),
    };
    let sample = |t, end| Sample {
        frozen: frozen(t, end),
        label: 0.0,
    };
    let mut train = vec![sample(1, 4), sample(2, 5), sample(3, 6)];
    let selection = vec![sample(5, 7)];
    let test = vec![sample(8, 10)];
    purge_and_holdout(&mut train, &selection, &test).unwrap();
    assert_eq!(train.len(), 1);
    assert!(purge_and_holdout(&mut train, &selection, &[sample(7, 9)]).is_err());
    let mut a = bundle();
    a.score_end_ms = 4;
    a.sources = vec![source_stub()];
    let mut b = a.clone();
    b.role = Role::Selection;
    b.score_start_ms = 5;
    b.score_end_ms = 7;
    let mut d = b.clone();
    d.role = Role::Test;
    d.score_start_ms = 8;
    d.score_end_ms = 10;
    assert!(validate_roles(&[a, b, d]).is_err());
}

#[test]
fn future_event_and_global_sequence_rejected() {
    let c = config();
    let b = bundle();
    let mut r = seeded(&c, &b);
    let mut a = atom(4, 3, Event::Trade(trade(2)));
    a.event_ms = Some(4);
    assert!(r.push(a).is_err());
    assert!(r.finish().is_err());
    let mut r = seeded(&c, &b);
    assert!(r.push(atom(3, 3, Event::Clock)).is_err());
    let mut r = seeded(&c, &b);
    r.push(atom(5, 3, Event::Clock)).unwrap();
    assert!(r.epoch > 0);
    assert!(r.coverage.is_empty());
}

fn micro(bp: f64, bq: f64, ap: f64, aq: f64) -> (f64, f64) {
    let total = bq + aq;
    let mid = (bp + ap) / 2.0;
    ((bq - aq) / total, ((bp * aq + ap * bq) / total - mid) / mid)
}
fn instruments() -> Vec<Instrument> {
    vec![Instrument {
        symbol: "BTCUSDT".into(),
        step_size: 0.001,
        tick_size: 0.01,
        min_qty: 0.001,
        min_notional: 5.0,
        max_leverage: 10,
        maker_fee: 0.0002,
        taker_fee: 0.0005,
    }]
}

#[test]
fn full_service_vector_parity() {
    let _entorno = crate::entorno_replay::observado();
    use god_engine_core::stateful_engine::{
        KLINE_INTERVAL_MS, KLINE_MACRO_EMA_PERIOD, OBSERVED_WARMUP_MS,
    };
    // Un evento por vela durante la memoria real; los numeros de reloj proceden del core.
    let mut times: Vec<u64> = (0..=KLINE_MACRO_EMA_PERIOD)
        .map(|i| 1 + i * KLINE_INTERVAL_MS)
        .collect();
    let warm_end = 1 + OBSERVED_WARMUP_MS;
    times.extend([warm_end + 2, warm_end + 4]);
    let mut c = config();
    c.parameters.warmup_ms = OBSERVED_WARMUP_MS;
    c.parameters.quote_ttl_ms = KLINE_INTERVAL_MS;
    c.parameters.trade_ttl_ms = KLINE_INTERVAL_MS;
    c.parameters.max_attempts = times.len() + 1;
    c.limits.dedup = times.len() + 1;
    let mut b = bundle();
    b.score_end_ms = *times.last().unwrap();
    let mut macro_rows = macros();
    macro_rows[0].valid_until_ms = b.score_end_ms;
    let omni = macro_asof(&macro_rows, 0).unwrap();
    let path = CorePath::new(&c, instruments(), micro).unwrap();
    let mut r = Replay::new(&c, &b, path, macro_rows).unwrap();
    r.push(atom(1, 1, Event::Snapshot(snapshot()))).unwrap();
    for (i, time) in times.iter().copied().enumerate() {
        let id = i as u64 + 1;
        group(&mut r, 2 * id, time, id);
    }
    r.finish().unwrap();
    let candidate = r.frozen.clone();
    drop(r);
    let mut reference = CorePath::new(&c, instruments(), micro).unwrap();
    reference.reset_epoch(0).unwrap();
    let mut expected = Vec::new();
    // Oraculo independiente: llamadas directas, sin reconstruccion ni Replay.
    for (i, time) in times.iter().copied().enumerate() {
        let seq = 2 * (i as u64 + 1);
        for (offset, is_trade, qty) in [(0, false, 0.0), (1, true, 0.25)] {
            reference
                .call(
                    &TraceCall {
                        symbol: "BTCUSDT".into(),
                        epoch: 0,
                        available_ms: time,
                        ingest_seq: seq + offset,
                        quote: quote(),
                        current_price: 101.0,
                        trade_qty: qty,
                        is_trade,
                        maker: is_trade,
                    },
                    &omni,
                )
                .unwrap();
        }
        if time >= warm_end && time + c.parameters.horizon_ms <= b.score_end_ms {
            expected.push(reference.vector("BTCUSDT", &omni).unwrap());
        }
    }
    assert_eq!(candidate.len(), expected.len());
    assert!(!candidate.is_empty());
    for (a, (v, s)) in candidate.iter().zip(expected) {
        identical_vectors(&a.features, &v, &a.sanitized, &s).unwrap();
    }
    reference.check().unwrap();
}

#[test]
fn full_vector_checks_spectral_and_sanitization() {
    let a = vec![0.0; god_engine_core::ml_inference::NanoForest::ML_VECTOR_DIM];
    let mut b = a.clone();
    b[40] = 1.0;
    assert!(identical_vectors(&a, &b, &[], &[]).is_err());
    assert!(identical_vectors(&a, &a, &[40], &[]).is_err());
}

fn raw_atom(
    seq: u64,
    t: u64,
    kind: &str,
    route: &str,
    stream: Option<&str>,
    payload: Value,
) -> Atom {
    let mut row = json!({"kind":kind,"route":route,"shard":if route=="rest"{Value::Null}else{json!(0)},"connection":1,"seq":seq,"ingest_seq":seq,"recv_utc_ms":t,"recv_mono_ns":t*100,"symbol":"BTCUSDT","stream":stream,"payload":payload.to_string(),"depth_generation":1});
    if kind == "snapshot" {
        row["request_utc_ms"] = json!(t);
        row["http_status"] = json!(200);
        row["last_update_id"] = payload["lastUpdateId"].clone();
    }
    capture::normalize_fixture(
        &serde_json::to_vec(&row).unwrap(),
        &source_stub(),
        &config(),
        json!(["BTCUSDT"]),
        json!({}),
        json!({}),
    )
    .unwrap()
}
fn raw_reference_atoms() -> Vec<Atom> {
    let mut rows = vec![raw_atom(
        1,
        1,
        "snapshot",
        "rest",
        None,
        json!({"lastUpdateId":10,"E":1,"T":1,"bids":[["100","2"]],"asks":[["102","3"]]}),
    )];
    for (time, seq, id) in [(1, 2, 1), (3, 4, 2), (5, 6, 3)] {
        rows.push(raw_atom(seq,time,"frame","public",Some("btcusdt@depth@100ms"),json!({"e":"depthUpdate","s":"BTCUSDT","E":time,"T":time,"U":id+9,"u":id+9,"pu":id+8,"b":[],"a":[]})));
        rows.push(raw_atom(seq+1,time,"frame","market",Some("btcusdt@aggTrade"),json!({"e":"aggTrade","s":"BTCUSDT","E":time,"T":time,"a":id,"p":"101","q":"0.25","m":true})));
    }
    rows
}

#[test]
fn normalization_raw_reference_trace() {
    let atoms = raw_reference_atoms();
    assert_eq!(atoms[0].event, Event::Snapshot(snapshot()));
    assert_eq!(atoms[1].event, Event::Depth(delta(10, 10, 9)));
    assert_eq!(atoms[2].event, Event::Trade(trade(1)));
    assert_eq!(atoms[2].event_ms, Some(1));
    assert_eq!(atoms[2].transaction_ms, Some(1));
    assert_eq!(atoms[2].origin.stream.as_deref(), Some("btcusdt@aggTrade"));
    let c = config();
    let b = bundle();
    let mut r = Replay::new(&c, &b, Spy::default(), macros()).unwrap();
    for a in atoms {
        r.push(a).unwrap();
    }
    r.finish().unwrap();
    let mut expected = Vec::new();
    for (time, seq) in [(1, 2), (3, 4), (5, 6)] {
        expected.push(TraceCall {
            symbol: "BTCUSDT".into(),
            epoch: 0,
            available_ms: time,
            ingest_seq: seq,
            quote: quote(),
            current_price: 101.0,
            trade_qty: 0.0,
            is_trade: false,
            maker: false,
        });
        expected.push(TraceCall {
            symbol: "BTCUSDT".into(),
            epoch: 0,
            available_ms: time,
            ingest_seq: seq + 1,
            quote: quote(),
            current_price: 101.0,
            trade_qty: 0.25,
            is_trade: true,
            maker: true,
        });
    }
    assert_eq!(r.path.calls, expected);
}

#[test]
fn calibration_and_measurement_are_bound() {
    let root = scratch();
    let mut c = config();
    std::fs::write(root.join("proof.txt"), b"evidencia sintetica de fixture").unwrap();
    let proof = artifact(&root.join("proof.txt"));
    c.calibration = write_json(
        &root.join("calibration.json"),
        json!({"parameters":c.parameters,"evidence":{"role":"train","command":"fixture","output":proof,"inputs":[proof]}}),
    );
    c.measurement = write_json(
        &root.join("measurement.json"),
        json!({"limits":c.limits,"evidence":{"role":"measurement","command":"fixture","output":proof,"inputs":[proof]}}),
    );
    c.calendar = write_json(
        &root.join("calendar.json"),
        json!({"first_sample_ms":c.parameters.first_sample_ms,"stride_ms":c.parameters.stride_ms}),
    );
    c.verify_parameter_artifacts().unwrap();
    c.parameters.horizon_ms += 1;
    assert!(c.verify_parameter_artifacts().is_err());
    c.parameters.horizon_ms -= 1;
    c.limits.dedup += 1;
    assert!(c.verify_parameter_artifacts().is_err());
}

#[test]
fn stale_mandatory_source_starts_epoch_even_filtered() {
    let mut c = config();
    c.parameters.quote_ttl_ms = 2;
    let b = bundle();
    let mut r = seeded(&c, &b);
    let mut a = atom(4, 4, Event::Clock);
    a.keep = false;
    r.push(a).unwrap();
    assert!(r.epoch > 0);
    assert!(r.coverage.is_empty());
}

#[test]
fn spool_and_record_budget_failure_is_transactional() {
    for record_failure in [false, true] {
        let root = scratch();
        let mut c = config();
        let source = source_fixture(&root, "hour-a", &[(1, 1)]);
        select(&root, &mut c, std::slice::from_ref(&source), "CON_PODA");
        if record_failure {
            c.limits.frame_bytes = 1;
        } else {
            c.limits.spool_bytes = 8;
        }
        let mut b = bundle();
        b.sources.push(source);
        let dir = root.join("candidate");
        assert!(seal_bundle(b, &c, &dir).is_err());
        assert!(!dir.join("sealed.json").exists());
        assert!(dir.join("rejected.json").exists());
    }
}

#[test]
fn pending_label_budget_is_enforced() {
    let mut c = config();
    c.parameters.horizon_ms = 4;
    c.parameters.first_sample_ms = 5;
    c.parameters.stride_ms = 1;
    c.limits.pending_labels = 1;
    let b = bundle();
    let mut r = seeded(&c, &b);
    group(&mut r, 4, 5, 2);
    group(&mut r, 6, 6, 3);
    assert!(r.push(atom(8, 7, Event::Depth(delta(13, 13, 12)))).is_err());
    assert!(r.finish().is_err());
}

#[test]
fn duplicate_global_sequence_is_not_a_market_duplicate() {
    let root = scratch();
    let mut c = config();
    let a = source_fixture(&root, "hour-a", &[(1, 1)]);
    let b = source_fixture(&root, "hour-b", &[(1, 2)]);
    select(&root, &mut c, &[a.clone(), b.clone()], "ENTERA");
    let mut part = bundle();
    part.sources = vec![a, b];
    let sealed = seal_bundle(part, &c, &root.join("candidate")).unwrap();
    assert!(sealed.visit_merged(&c, |_| Ok(())).is_err());
}

#[test]
fn observed_feature_preflight_is_pure() {
    let mut fe = god_engine_core::stateful_engine::StatefulEngine::new();
    assert!(fe.preflight_observed_tick(101.0, f64::NAN, 1).is_err());
    fe.preflight_observed_tick(101.0, 0.25, 1).unwrap();
    assert_eq!((fe.tick_count, fe.current_ts), (0, 0));
    fe.try_process_tick(101.0, 0.25, 1).unwrap();
    assert_eq!(fe.tick_count, 1);
    assert!(fe.preflight_observed_tick(101.0, 0.25, 0).is_err());
    fe.preflight_observed_tick(101.0, 0.0, 1).unwrap();
}

// ADAPTADOR-V3: regresiones N2. Fixtures sinteticos, sin datos ni calibracion reales.
#[test]
fn header_compatibility_never_silently_accepts_observed() {
    for magic in [
        b"TGMOBS01",
        b"TGMEVT01",
        b"TGLL0001",
        b"TGMOBS99",
        b"TGLL9999",
    ] {
        let mut bytes = vec![0; std::mem::size_of::<crate::tick_replayer::BinTick>()];
        bytes[..magic.len()].copy_from_slice(magic);
        assert!(crate::tick_replayer::TickOrigin::try_from_header(&bytes).is_err());
        assert!(crate::tick_replayer::TickOrigin::from_header(&bytes).is_err());
        assert!(crate::tick_replayer::cuerpo_de_ticks(&bytes).is_err());
    }
}

#[test]
fn observed_volatility_does_not_use_l1_quantity_imbalance() {
    let run = |bid_qty: &str, ask_qty: &str| {
        let c = config();
        let b = bundle();
        let mut r = Replay::new(&c, &b, Spy::default(), macros()).unwrap();
        let mut s = snapshot();
        s.bids[0].1 = bid_qty.into();
        s.asks[0].1 = ask_qty.into();
        r.push(atom(1, 1, Event::Snapshot(s))).unwrap();
        group(&mut r, 2, 1, 1);
        group(&mut r, 4, 3, 2);
        let mut d = delta(12, 12, 11);
        d.asks = vec![("102".into(), "0".into()), ("104".into(), ask_qty.into())];
        r.push(atom(6, 5, Event::Depth(d))).unwrap();
        r.push(atom(7, 5, Event::Trade(trade(3)))).unwrap();
        r.finish().unwrap();
        r.samples
            .iter()
            .map(|s| (s.frozen.baseline, s.label))
            .collect::<Vec<_>>()
    };
    let symmetric = run("2", "2");
    let imbalanced = run("2000", "0.003");
    assert!(!symmetric.is_empty());
    assert!(symmetric.iter().any(|(_, y)| *y > 0.0));
    assert_eq!(symmetric, imbalanced);
}

#[test]
fn production_warmup_is_derived_from_the_feature_engine() {
    use god_engine_core::stateful_engine::{
        KLINE_INTERVAL_MS, KLINE_MACRO_EMA_PERIOD, OBSERVED_WARMUP_MS,
    };
    assert_eq!(
        OBSERVED_WARMUP_MS,
        KLINE_INTERVAL_MS * KLINE_MACRO_EMA_PERIOD
    );
    let mut c = config();
    c.parameters.warmup_ms = OBSERVED_WARMUP_MS - 1;
    assert!(c.validate_training_warmup().is_err());
    c.parameters.warmup_ms = OBSERVED_WARMUP_MS;
    assert!(c.validate_training_warmup().is_ok());
}

#[test]
fn run_change_resets_clock_pending_labels_and_warmup() {
    let mut c = config();
    c.parameters.warmup_ms = 4;
    let b = bundle();
    let mut r = seeded(&c, &b);
    group(&mut r, 4, 3, 2);
    group(&mut r, 6, 5, 3);
    r.push(atom(8, 6, Event::Clock)).unwrap();
    assert!(!r.frozen.is_empty());
    let mut other = atom(1, 1, Event::Clock);
    other.origin.run = "run-second".into();
    r.push(other).unwrap();
    assert_eq!(r.cursor(), Some((1, 1)));
    assert!(r.coverage.is_empty());
    assert!(r.samples.is_empty());
    let epoch = r.epoch;
    let push = |r: &mut Replay<'_, Spy>, seq, t, event| {
        let mut a = atom(seq, t, event);
        a.origin.run = "run-second".into();
        r.push(a).unwrap();
    };
    push(&mut r, 2, 1, Event::Snapshot(snapshot()));
    for (seq, t, id) in [(3, 1, 1), (5, 3, 2), (7, 5, 3)] {
        push(&mut r, seq, t, Event::Depth(delta(id + 9, id + 9, id + 8)));
        push(&mut r, seq + 1, t, Event::Trade(trade(id)));
        if t < 5 {
            assert!(r.frozen.iter().all(|f| f.epoch != epoch));
        }
    }
    r.finish().unwrap();
    assert!(r.samples.is_empty());
    let current: Vec<_> = r.frozen.iter().filter(|f| f.epoch == epoch).collect();
    assert!(!current.is_empty());
    assert!(current.iter().all(|f| f.run == "run-second" && f.t >= 5));
}

#[test]
fn sequence_gap_drops_pending_and_requires_fresh_coverage_warmup() {
    let mut c = config();
    c.parameters.warmup_ms = 4;
    let b = bundle();
    let mut r = seeded(&c, &b);
    group(&mut r, 4, 3, 2);
    group(&mut r, 6, 5, 3);
    r.push(atom(8, 6, Event::Clock)).unwrap();
    r.push(atom(10, 7, Event::Clock)).unwrap(); // falta la secuencia 9
    let epoch = r.epoch;
    assert!(epoch > 0);
    assert!(r.coverage.is_empty());
    assert!(r.samples.is_empty());
    let mut rebuilt = snapshot();
    rebuilt.last = 13; // primer puente de la nueva cobertura: delta del trade fixture 4
    r.push(atom(11, 7, Event::Snapshot(rebuilt))).unwrap();
    group(&mut r, 12, 7, 4);
    group(&mut r, 14, 9, 5);
    assert!(r.frozen.iter().all(|f| f.epoch != epoch));
    group(&mut r, 16, 11, 6);
    r.finish().unwrap();
    assert!(r.samples.is_empty());
    assert!(
        r.coverage
            .values()
            .all(|span| span.epoch == epoch && span.first >= 7)
    );
    let current: Vec<_> = r.frozen.iter().filter(|f| f.epoch == epoch).collect();
    assert!(!current.is_empty());
    assert!(current.iter().all(|f| f.t >= 11));
}

#[test]
fn core_epoch_reset_removes_analytics_and_cached_quotes() {
    let _entorno = crate::entorno_replay::observado();
    let c = config();
    let mut path = CorePath::new(&c, instruments(), micro).unwrap();
    path.reset_epoch(0).unwrap();
    let omni = macro_asof(&macros(), 0).unwrap();
    let depth = TraceCall {
        symbol: "BTCUSDT".into(),
        epoch: 0,
        available_ms: 1,
        ingest_seq: 1,
        quote: quote(),
        current_price: quote().mid(),
        trade_qty: 0.0,
        is_trade: false,
        maker: false,
    };
    path.call(&depth, &omni).unwrap();
    let coin = quantum_arena::symbol_registry::try_index("BTCUSDT").unwrap();
    assert_eq!(path.core().unwrap().feature_engines[coin].tick_count, 1);
    path.reset_epoch(1).unwrap();
    let fe = &path.core().unwrap().feature_engines[coin];
    assert_eq!(fe.tick_count, 0);
    assert_eq!(fe.current_ts, 0);
    assert_eq!(fe.kline_ema_macro, 0.0);
    let mut stale = depth;
    stale.epoch = 1;
    stale.is_trade = true;
    stale.trade_qty = 0.25;
    assert!(path.call(&stale, &omni).is_err());
    path.check().unwrap();
}

#[test]
fn core_path_enforces_warmup_and_builds_candles_once_per_event() {
    let _entorno = crate::entorno_replay::observado();
    use god_engine_core::stateful_engine::{KLINE_INTERVAL_MS, OBSERVED_WARMUP_MS};
    let c = config();
    let b = bundle();
    let path = CorePath::new(&c, instruments(), micro).unwrap();
    let mut r = Replay::new(&c, &b, path, macros()).unwrap();
    assert_eq!(r.effective_warmup_ms, OBSERVED_WARMUP_MS);
    r.push(atom(1, 1, Event::Snapshot(snapshot()))).unwrap();
    group(&mut r, 2, 1, 1);
    group(&mut r, 4, 3, 2);
    r.finish().unwrap();
    assert!(r.frozen.is_empty());
    let mut path = r.path;
    let omni = macro_asof(&macros(), 0).unwrap();
    let time = KLINE_INTERVAL_MS + 1;
    let call = TraceCall {
        symbol: "BTCUSDT".into(),
        epoch: 0,
        available_ms: time,
        ingest_seq: 6,
        quote: quote(),
        current_price: quote().mid(),
        trade_qty: 0.0,
        is_trade: false,
        maker: false,
    };
    let coin = quantum_arena::symbol_registry::try_index("BTCUSDT").unwrap();
    let count = path.core().unwrap().feature_engines[coin].tick_count;
    path.call(&call, &omni).unwrap();
    let fe = &path.core().unwrap().feature_engines[coin];
    assert_eq!(fe.tick_count, count + 1);
    assert_eq!(fe.kline_start_ms, time);
    assert!(fe.kline_ema_macro > 0.0);
}

#[test]
fn observed_cli_rejects_canonical_tick_only_options() {
    let c = config();
    let base: Vec<String> = [
        "bin",
        "BTCUSDT",
        "--input-format",
        "observed-events-v1",
        "--in",
        "a",
        "--early-stop-in",
        "early",
        "--val-in",
        "b",
        "--test-in",
        "c",
        "--label",
        "vol",
        "--observed-contract",
        "contract",
        "--observed-work-dir",
        "work",
        "--out-dir",
        "out",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert!(observed_cli(&base, &c).is_ok());
    for flag in [
        "--cache",
        "--cache-dir",
        "--generation-index",
        "--generation-index-sha256",
    ] {
        let mut args = base.clone();
        args.extend([flag.into(), "fixture".into()]);
        assert!(observed_cli(&args, &c).is_err());
    }
}

#[test]
fn observed_har_records_only_target_depth_with_sealed_origin() {
    let c = config();
    let b = bundle();
    let mut r = seeded(&c, &b);
    group(&mut r, 4, 3, 2);
    group(&mut r, 6, 5, 3);
    r.finish().unwrap();
    assert!(!r.samples.is_empty());
    let sample = &r.samples[0];
    let marks = r.har_history.through(sample.frozen.t).unwrap();
    assert_eq!(marks.len(), 2); // Ni snapshot en espera ni aggTrade agregan mids.
    assert!(marks.iter().all(|m| m.available_ms <= sample.frozen.t
        && m.ingest_seq <= sample.frozen.cut_seq
        && m.run == sample.frozen.run
        && m.epoch == sample.frozen.epoch
        && m.symbol == c.target
        && m.generation == 1));
    assert_eq!(marks[0].tgll_sha256, "c".repeat(64));
    assert_eq!(marks[0].segment, "hour-fixture");
    assert_eq!(marks[0].row, 2);
    assert_eq!(marks[0].payload_sha256, "d".repeat(64));
}

#[test]
fn observed_har_replay_prefix_is_unchanged_by_future_prices() {
    let run = |future_ask: &str| {
        let c = config();
        let b = bundle();
        let mut r = seeded(&c, &b);
        group(&mut r, 4, 3, 2);
        let prefix = r.har_history.through(3).unwrap().to_vec();
        let mut d = delta(12, 12, 11);
        d.asks = vec![("102".into(), "0".into()), (future_ask.into(), "3".into())];
        r.push(atom(6, 5, Event::Depth(d))).unwrap();
        r.push(atom(7, 5, Event::Trade(trade(3)))).unwrap();
        r.finish().unwrap();
        assert_eq!(prefix, r.har_history.through(3).unwrap());
        (prefix, r.samples[0].frozen.clone(), r.samples[0].label)
    };
    let before = run("104");
    let after = run("204");
    assert_eq!(before.0, after.0);
    assert_eq!(before.1, after.1);
    assert_ne!(before.2, after.2);
}

#[test]
fn observed_har_keeps_all_depths_until_the_sample_group_closes() {
    let c = config();
    let b = bundle();
    let mut r = seeded(&c, &b);
    group(&mut r, 4, 3, 2);
    let mut d = delta(12, 12, 11);
    d.asks = vec![("102".into(), "0".into()), ("104".into(), "3".into())];
    r.push(atom(6, 3, Event::Depth(d))).unwrap();
    r.push(atom(7, 5, Event::Clock)).unwrap();
    r.finish().unwrap();
    let frozen = r.frozen.iter().find(|s| s.t == 3).unwrap();
    let marks = r.har_history.through(frozen.t).unwrap();
    assert_eq!(marks.len(), 3);
    assert_eq!(marks.last().unwrap().ingest_seq, frozen.cut_seq);
    assert_eq!(marks.last().unwrap().mid, 102.0);
    assert!(frozen.baseline > 0.0);
}

#[test]
fn observed_har_preserves_boundary_identity_instead_of_joining_epochs() {
    let c = config();
    let b = bundle();
    let mut r = seeded(&c, &b);
    group(&mut r, 4, 3, 2);
    r.push(atom(6, 4, Event::Boundary("fixture-gap".into())))
        .unwrap();
    r.push(atom(7, 5, Event::Snapshot(snapshot()))).unwrap();
    r.push(atom(8, 5, Event::Depth(delta(10, 10, 9)))).unwrap();
    r.finish().unwrap();
    let marks = r.har_history.through(5).unwrap();
    assert_eq!(marks.len(), 3);
    assert!(marks[0].same_epoch(&marks[1]));
    assert!(!marks[1].same_epoch(&marks[2]));
    assert!(marks[2].epoch > marks[1].epoch);
    assert_eq!(marks[2].available_ms, 5);
}

#[test]
fn observed_har_budget_failure_is_explicit_without_changing_forest_samples() {
    let run = |limit| {
        let mut c = config();
        c.limits.price_points = limit;
        let b = bundle();
        let mut r = seeded(&c, &b);
        for (seq, t, id) in [(4, 3, 2), (6, 5, 3), (8, 7, 4), (10, 9, 5)] {
            group(&mut r, seq, t, id);
        }
        r.finish().unwrap();
        (r.samples, r.har_history)
    };
    let (expected, _) = run(100);
    let (actual, bounded) = run(2);
    assert!(!actual.is_empty());
    assert_eq!(expected, actual);
    assert_eq!(bounded.through(3).unwrap().len(), 2);
    assert!(
        bounded
            .through(5)
            .unwrap_err()
            .to_string()
            .contains("HAR_NO_VIABLE")
    );
    assert_eq!(bounded.through(3).unwrap().len(), 2);
}

// Fixtures sinteticos de roles. Los cortes efectivos proceden del calendario sellado.
fn four_roles() -> Vec<Bundle> {
    ROLE_FLAGS
        .into_iter()
        .enumerate()
        .map(|(i, (_, role))| {
            let mut b = bundle();
            b.role = role;
            b.score_start_ms = i as u64 * 100;
            b.score_end_ms = (i as u64 + 1) * 100;
            let mut source = source_stub();
            source.run = format!("role-{i}");
            source.segment = format!("segment-{i}");
            source.tgll.sha256 = format!("{i:064x}");
            b.sources = vec![source];
            b
        })
        .collect()
}

fn role_sample(bundle: &Bundle, t: u64, horizon: u64) -> Sample {
    Sample {
        frozen: Frozen {
            t,
            label_end: t + horizon,
            epoch: 0,
            run: bundle.sources[0].run.clone(),
            cut_seq: t,
            baseline: 1.0,
            features: vec![t as f32],
            sanitized: vec![],
            row_payload_sha256: "a".repeat(64),
            prefix_sha256: "b".repeat(64),
        },
        label: t as f64,
    }
}

fn four_sample_sets(bundles: &[Bundle], horizon: u64) -> Vec<Vec<Sample>> {
    bundles
        .iter()
        .map(|b| {
            [
                b.score_start_ms,
                b.score_end_ms - horizon - 1,
                b.score_end_ms - horizon,
            ]
            .iter()
            .map(|&t| role_sample(b, t, horizon))
            .collect()
        })
        .collect()
}

#[test]
fn observed_early_stop_wire_roles_preserve_existing_names_and_accept_plan_aliases() {
    for (wire, role) in [
        ("train", Role::Train),
        ("train_ajuste", Role::Train),
        ("early_stop", Role::EarlyStop),
        ("train_early_stop", Role::EarlyStop),
        ("selection", Role::Selection),
        ("test", Role::Test),
    ] {
        let decoded: Role = serde_json::from_value(json!(wire)).unwrap();
        assert_eq!(decoded, role);
    }
    assert_eq!(serde_json::to_value(Role::Train).unwrap(), json!("train"));
    assert_eq!(
        serde_json::to_value(Role::EarlyStop).unwrap(),
        json!("early_stop")
    );
    assert!(serde_json::from_value::<Role>(json!("unknown")).is_err());
}

#[test]
fn observed_four_roles_accept_adjacent_declared_boundaries() {
    assert!(validate_roles(&four_roles()).is_ok());
}

#[test]
fn observed_four_roles_reject_missing_duplicate_or_reordered_early_stop() {
    let b = four_roles();
    assert!(validate_roles(&[b[0].clone(), b[2].clone(), b[3].clone()]).is_err());
    let mut wrong = b.clone();
    wrong.swap(1, 2);
    assert!(validate_roles(&wrong).is_err());
    wrong = b.clone();
    wrong[1].role = Role::Selection;
    assert!(validate_roles(&wrong).is_err());
}

#[test]
fn observed_four_roles_reject_temporal_overlap_at_any_boundary() {
    for i in 0..3 {
        let mut b = four_roles();
        b[i].score_end_ms += 1;
        assert!(validate_roles(&b).is_err());
    }
}

#[test]
fn observed_early_stop_rejects_reused_tgll_or_run_segment_with_every_other_role() {
    for other in [0, 2, 3] {
        let mut b = four_roles();
        b[1].sources[0].tgll.sha256 = b[other].sources[0].tgll.sha256.clone();
        assert!(
            validate_roles(&b)
                .unwrap_err()
                .to_string()
                .contains("fuente repetida entre roles")
        );
        let mut b = four_roles();
        b[1].sources[0].run = b[other].sources[0].run.clone();
        assert_ne!(b[1].sources[0].segment, b[other].sources[0].segment);
        assert_ne!(b[1].sources[0].tgll.sha256, b[other].sources[0].tgll.sha256);
        validate_roles(&b).unwrap();
        b[1].sources[0].segment = b[other].sources[0].segment.clone();
        assert!(
            validate_roles(&b)
                .unwrap_err()
                .to_string()
                .contains("fuente repetida entre roles")
        );
    }
}

fn actual_partition_fixture(alternative: &str) -> (Contract, Vec<Bundle>, PartitionPlan, Value) {
    let plan: Value =
        serde_json::from_str(include_str!("../../../../docs/particiones_v4.json")).unwrap();
    let selected = &plan["alternativas"][alternative];
    let start = selected["train"]["inicio_ms"].as_u64().unwrap();
    let end = selected["train"]["fin_ms"].as_u64().unwrap();
    // Punto interno sintetico para validar el contrato; el motor no elige este valor.
    let cut = start + (end - start) / 2;
    let mut b = four_roles();
    b[0].score_start_ms = start;
    b[0].score_end_ms = cut;
    b[1].score_start_ms = cut;
    b[1].score_end_ms = end;
    for (i, name) in [(2, "seleccion"), (3, "prueba_final")] {
        b[i].score_start_ms = selected[name]["inicio_ms"].as_u64().unwrap();
        b[i].score_end_ms = selected[name]["fin_ms"].as_u64().unwrap();
    }
    let mut c = config();
    c.parameters.horizon_ms = plan["horizonte_ms"].as_u64().unwrap();
    let pin = PartitionPlan {
        partitions_v4: placeholder(),
        alternative: alternative.into(),
        early_stop_start_ms: cut,
    };
    (c, b, pin, plan)
}

#[test]
fn observed_partition_plan_preserves_all_published_v4_alternatives() {
    for choice in ["A", "B", "C"] {
        let (c, b, pin, plan) = actual_partition_fixture(choice);
        validate_partition_plan(&c, &b, &pin, &plan).unwrap();
    }
}

#[test]
fn observed_partition_plan_rejects_every_changed_outer_boundary() {
    let (c, b, pin, plan) = actual_partition_fixture("A");
    for i in 0..4 {
        let mut wrong = b.clone();
        wrong[i].score_start_ms += 1;
        assert!(validate_partition_plan(&c, &wrong, &pin, &plan).is_err());
        let mut wrong = b.clone();
        wrong[i].score_end_ms -= 1;
        assert!(validate_partition_plan(&c, &wrong, &pin, &plan).is_err());
    }
}

#[test]
fn observed_partition_plan_rejects_unpinned_split_or_unknown_alternative() {
    let (c, b, mut pin, plan) = actual_partition_fixture("B");
    pin.early_stop_start_ms += 1;
    assert!(validate_partition_plan(&c, &b, &pin, &plan).is_err());
    pin.early_stop_start_ms -= 1;
    pin.alternative = "missing".into();
    assert!(validate_partition_plan(&c, &b, &pin, &plan).is_err());
}

#[test]
fn observed_partition_plan_rejects_horizon_embargo_or_missing_marks() {
    let (mut c, b, pin, mut plan) = actual_partition_fixture("C");
    c.parameters.horizon_ms += 1;
    assert!(validate_partition_plan(&c, &b, &pin, &plan).is_err());
    c.parameters.horizon_ms -= 1;
    plan["embargo_ms"] = json!(0);
    assert!(validate_partition_plan(&c, &b, &pin, &plan).is_err());
    plan["embargo_ms"] = json!(c.parameters.horizon_ms);
    plan["alternativas"]["C"]["train"]["fin_ms"] = Value::Null;
    assert!(validate_partition_plan(&c, &b, &pin, &plan).is_err());
}

#[test]
fn observed_calibration_rejects_early_stop_selection_and_test_inputs() {
    let b = four_roles();
    validate_calibration_inputs(&b[0], &[b[0].sources[0].tgll.clone()]).unwrap();
    for other in [1, 2, 3] {
        assert!(validate_calibration_inputs(&b[0], &[b[other].sources[0].tgll.clone()]).is_err());
        assert!(
            validate_calibration_inputs(&b[other], &[b[other].sources[0].tgll.clone()]).is_err()
        );
    }
    assert!(validate_calibration_inputs(&b[0], &[]).is_err());
}

#[test]
fn observed_embargo_is_half_open_at_all_three_boundaries() {
    let b = four_roles();
    let mut samples = four_sample_sets(&b, 10);
    let receipts = training::admit_partition_samples(&b, &mut samples, 10).unwrap();
    assert_eq!(receipts.len(), 3);
    for (i, receipt) in receipts.iter().enumerate() {
        let boundary = b[i + 1].score_start_ms;
        assert_eq!(
            (receipt.embargo_start_ms, receipt.embargo_end_exclusive_ms),
            (boundary - 10, boundary)
        );
        assert_eq!(
            (receipt.before, receipt.excluded, receipt.retained),
            (3, 1, 2)
        );
        assert_eq!(samples[i].last().unwrap().frozen.t, boundary - 10 - 1);
        assert_eq!(samples[i + 1][0].frozen.t, boundary);
        assert!(samples[i].iter().all(|s| s.frozen.label_end < boundary));
    }
    assert_eq!(samples[3].len(), 3);
}

#[test]
fn observed_embargo_uses_declared_boundary_even_after_late_warmup() {
    let b = four_roles();
    let mut samples = four_sample_sets(&b, 10);
    for i in 1..4 {
        samples[i][0] = role_sample(&b[i], b[i].score_start_ms + 30, 10);
    }
    let receipts = training::admit_partition_samples(&b, &mut samples, 10).unwrap();
    for (i, receipt) in receipts.iter().enumerate() {
        assert_eq!(receipt.boundary_ms, b[i + 1].score_start_ms);
        assert_eq!(receipt.excluded, 1);
    }
}

#[test]
fn observed_embargo_never_moves_selection_or_test_rows_into_training() {
    let b = four_roles();
    let mut samples = four_sample_sets(&b, 10);
    for (i, filas) in samples.iter_mut().enumerate().skip(1) {
        for row in filas {
            row.label = -(i as f64);
        }
    }
    training::admit_partition_samples(&b, &mut samples, 10).unwrap();
    assert_eq!(
        samples[0].iter().map(|s| s.label).collect::<Vec<_>>(),
        vec![0.0, 89.0]
    );
    for i in 1..4 {
        assert!(
            samples[i]
                .iter()
                .all(|s| s.label == -(i as f64) && s.frozen.run == b[i].sources[0].run)
        );
    }
}

#[test]
fn observed_embargo_rejects_empty_role_without_selection_fallback() {
    let b = four_roles();
    for empty in 0..4 {
        let mut samples = four_sample_sets(&b, 10);
        samples[empty].clear();
        assert!(training::admit_partition_samples(&b, &mut samples, 10).is_err());
    }
}

#[test]
fn observed_embargo_rejects_foreign_horizon_chronology_or_role() {
    let b = four_roles();
    let mut samples = four_sample_sets(&b, 10);
    samples[1][0].frozen.label_end += 1;
    assert!(training::admit_partition_samples(&b, &mut samples, 10).is_err());
    let mut samples = four_sample_sets(&b, 10);
    samples[1].swap(0, 1);
    assert!(training::admit_partition_samples(&b, &mut samples, 10).is_err());
    let mut samples = four_sample_sets(&b, 10);
    samples[1][0] = role_sample(&b[0], b[0].score_start_ms, 10);
    assert!(training::admit_partition_samples(&b, &mut samples, 10).is_err());
}

#[test]
fn observed_actual_v4_embargo_matches_published_intervals_and_internal_split() {
    for choice in ["A", "B", "C"] {
        let (c, b, pin, plan) = actual_partition_fixture(choice);
        let horizon = c.parameters.horizon_ms;
        let mut samples = four_sample_sets(&b, horizon);
        let receipts = training::admit_partition_samples(&b, &mut samples, horizon).unwrap();
        assert_eq!(receipts[0].boundary_ms, pin.early_stop_start_ms);
        for (receipt, published) in receipts[1..].iter().zip(
            plan["alternativas"][choice]["fronteras"]
                .as_array()
                .unwrap(),
        ) {
            assert_eq!(
                receipt.boundary_ms,
                published["frontera_ms"].as_u64().unwrap()
            );
            assert_eq!(
                json!([receipt.embargo_start_ms, receipt.embargo_end_exclusive_ms]),
                published["embargo_ms"]
            );
        }
    }
}

#[test]
fn observed_actual_v4_shared_run_keeps_labels_before_next_role() {
    for choice in ["A", "B", "C"] {
        let (mut c, mut b, pin, plan) = actual_partition_fixture(choice);
        // Identidad sintetica compartida; las fronteras y el horizonte salen de v4.
        let shared_run = b[0].sources[0].run.clone();
        c.runs = vec![shared_run.clone()];
        for bundle in &mut b {
            bundle.sources[0].run = shared_run.clone();
            bundle
                .validate(&c, &bundle.contract_sha256, bundle.role.clone())
                .unwrap();
        }
        let source_pairs: std::collections::BTreeSet<_> = b
            .iter()
            .map(|bundle| (&bundle.sources[0].run, &bundle.sources[0].segment))
            .collect();
        let source_hashes: std::collections::BTreeSet<_> = b
            .iter()
            .map(|bundle| &bundle.sources[0].tgll.sha256)
            .collect();
        assert_eq!(source_pairs.len(), b.len());
        assert_eq!(source_hashes.len(), b.len());
        validate_partition_plan(&c, &b, &pin, &plan).unwrap();
        let horizon = plan["horizonte_ms"].as_u64().unwrap();
        assert_eq!(horizon, plan["embargo_ms"].as_u64().unwrap());
        let mut samples = four_sample_sets(&b, horizon);
        let receipts = training::admit_partition_samples(&b, &mut samples, horizon).unwrap();
        for (left, receipt) in receipts.iter().enumerate() {
            let right = left + 1;
            let boundary = b[right].score_start_ms;
            assert_eq!(b[left].score_end_ms, boundary);
            assert_eq!(receipt.boundary_ms, boundary);
            assert_eq!(receipt.embargo_start_ms, boundary - horizon);
            assert_eq!(receipt.embargo_end_exclusive_ms, boundary);
            assert!(receipt.excluded > 0);
            assert!(samples[left].iter().all(|s| s.frozen.run == shared_run
                && s.frozen.t < boundary - horizon
                && s.frozen.label_end < boundary));
            let last_label = samples[left].last().unwrap().frozen.label_end;
            let first_right_mark = samples[right].first().unwrap().frozen.t;
            assert_eq!(first_right_mark, boundary);
            assert!(last_label < first_right_mark);
        }
    }
}

#[test]
fn observed_early_stop_cli_rejects_missing_empty_duplicate_and_equal_form() {
    let c = config();
    let base: Vec<String> = [
        "bin",
        "BTCUSDT",
        "--input-format",
        "observed-events-v1",
        "--in",
        "a",
        "--early-stop-in",
        "early",
        "--val-in",
        "b",
        "--test-in",
        "c",
        "--label",
        "vol",
        "--observed-contract",
        "contract",
        "--observed-work-dir",
        "work",
        "--out-dir",
        "out",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    observed_cli(&base, &c).unwrap();
    let i = base.iter().position(|v| v == "--early-stop-in").unwrap();
    let mut missing = base.clone();
    missing.drain(i..i + 2);
    assert!(observed_cli(&missing, &c).is_err());
    let mut empty = base.clone();
    empty[i + 1].clear();
    assert!(observed_cli(&empty, &c).is_err());
    let mut duplicate = base.clone();
    duplicate.extend(["--early-stop-in".into(), "another".into()]);
    assert!(observed_cli(&duplicate, &c).is_err());
    let mut equal = missing;
    equal.push("--early-stop-in=early".into());
    assert!(observed_cli(&equal, &c).is_err());
}

#[path = "depth_anchor_candidato_tests.rs"]
mod depth_anchor_candidato_tests;

#[path = "l2_fixture_nativo_depth_anchor_tests.rs"]
mod l2_fixture_nativo_depth_anchor_tests;

#[path = "core_path_compat_tests.rs"]
mod core_path_compat_tests;

#[path = "generacion_boot_tests.rs"]
mod generacion_boot_tests;

#[path = "prefix_receipt_tests.rs"]
mod prefix_receipt_tests;
