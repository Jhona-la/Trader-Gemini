use super::*;
use flate2::Compression;
use flate2::write::GzEncoder;
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};

struct Case(PathBuf);
static ORDINAL: AtomicU64 = AtomicU64::new(0);

impl Case {
    fn new() -> Result<Self> {
        let path = env::temp_dir().join(format!(
            "test-l2-to-ticks-{}-{}",
            std::process::id(),
            ORDINAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path)?;
        let case = Self(path);
        fs::create_dir(case.run())?;
        fs::write(
            case.run().join("RUN.json"),
            br#"{"schema":1,"venue":"mainnet","symbols":["XRPUSDT"]}"#,
        )?;
        Ok(case)
    }

    fn run(&self) -> PathBuf {
        self.0.join("run")
    }
    fn out(&self) -> PathBuf {
        self.0.join("out")
    }

    fn seal(&self, hour: u64, index: u64, rows: &[Value]) -> Result<String> {
        let lines = rows.iter().map(|row| {
            let mut raw = serde_json::to_vec(row)?;
            raw.push(b'\n');
            Ok((number(row, "recv_utc_ms")?, raw))
        }).collect::<Result<Vec<_>>>()?;
        self.seal_lines(hour, index, &lines)
    }

    fn seal_lines(&self, hour: u64, index: u64, rows: &[(u64, Vec<u8>)]) -> Result<String> {
        let mut gzip = GzEncoder::new(Vec::new(), Compression::fast());
        let mut first = u64::MAX;
        let mut last = 0;
        for (ms, raw) in rows {
            gzip.write_all(raw)?;
            first = first.min(*ms);
            last = last.max(*ms);
        }
        let compressed = gzip.finish()?;
        let name = format!("hour-{hour}-{index:04}");
        let file = format!("{name}.jsonl.gz");
        let manifest = format!("{name}.manifest.json");
        fs::write(self.run().join(&file), &compressed)?;
        fs::write(
            self.run().join(&manifest),
            serde_json::to_vec(&json!({
                "file": file, "bytes": compressed.len(), "sha256": format!("{:x}", Sha256::digest(&compressed)),
                "utc_hour_ms": hour, "first_recv_utc_ms": first, "last_recv_utc_ms": last, "rows": rows.len()
            }))?,
        )?;
        Ok(manifest)
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        for directory in [self.out(), self.run(), self.0.clone()] {
            if let Ok(entries) = fs::read_dir(&directory) {
                for entry in entries.flatten() {
                    let _ = fs::remove_file(entry.path());
                }
            }
            let _ = fs::remove_dir(directory);
        }
    }
}

fn event(seq: u64, ms: u64, kind: &str) -> Value {
    json!({"ingest_seq":seq,"recv_utc_ms":ms,"kind":kind,"route":"public","connection":1})
}

fn depth(seq: u64, ms: u64, previous: u64, last: u64, bid: u64) -> Value {
    let mut row = event(seq, ms, "frame");
    row["symbol"] = json!("XRPUSDT");
    row["stream"] = json!("xrpusdt@depth5");
    row["payload"] = json!(json!({"stream":"xrpusdt@depth5","data":{
        "e":"depthUpdate","s":"XRPUSDT","T":1,"E":u64::MAX,"U":previous+1,"u":last,"pu":previous,
        "b":[[(bid-1).to_string(),"99".to_owned()],[bid.to_string(),"2".to_owned()]],
        "a":[[(bid+2).to_string(),"99".to_owned()],[(bid+1).to_string(),"3".to_owned()]]
    }}).to_string());
    row
}

fn bytes(case: &Case, result: &Value, index: usize) -> Result<Vec<u8>> {
    let part = &result["symbols"][0]["parts"][index];
    let data = fs::read(case.out().join(string(part, "file")?))?;
    assert_eq!(part["sha256"], format!("{:x}", Sha256::digest(&data)));
    assert_eq!(&data[..8], tape::MAGIC);
    assert_eq!((data.len() - 8) % 40, 0);
    Ok(data)
}

fn record(data: &[u8], index: usize) -> Result<(u64, [f64; 4])> {
    let row = &data[8 + index * 40..8 + (index + 1) * 40];
    Ok((
        u64::from_le_bytes(row[..8].try_into()?),
        [
            f64::from_le_bytes(row[8..16].try_into()?),
            f64::from_le_bytes(row[16..24].try_into()?),
            f64::from_le_bytes(row[24..32].try_into()?),
            f64::from_le_bytes(row[32..40].try_into()?),
        ],
    ))
}

#[test]
fn first_quote_per_millisecond_is_causal_even_when_later_quote_has_older_exchange_time()
-> Result<()> {
    let case = Case::new()?;
    case.seal(
        0,
        1,
        &[
            depth(1, 9, 10, 11, 100),
            depth(2, 9, 11, 12, 200),
            depth(3, 10, 12, 13, 300),
        ],
    )?;
    let result = convert(&case.run(), &case.out(), vec![])?;
    let data = bytes(&case, &result, 0)?;
    assert_eq!(data.len(), 88);
    assert_eq!(record(&data, 0)?, (9, [100.0, 101.0, 2.0, 3.0]));
    assert_eq!(record(&data, 1)?, (10, [300.0, 301.0, 2.0, 3.0]));
    assert_eq!(result["symbols"][0]["dropped_same_recv_ms"], 1);
    Ok(())
}

#[test]
fn missing_updates_and_socket_gaps_create_distinct_files_without_filling() -> Result<()> {
    let case = Case::new()?;
    case.seal(
        0,
        1,
        &[
            depth(1, 9, 10, 11, 100),
            depth(2, 100, 20, 21, 200),
            event(3, 110, "socket_gap"),
            depth(4, 900, 99, 100, 300),
        ],
    )?;
    let result = convert(&case.run(), &case.out(), vec![])?;
    let symbol = &result["symbols"][0];
    assert_eq!(symbol["parts"].as_array().map(Vec::len), Some(3));
    assert_eq!(symbol["gaps"][0]["reasons"]["top5_update_gap"], 1);
    assert_eq!(symbol["gaps"][0]["resumed_at_recv_utc_ms"], 100);
    assert_eq!(symbol["gaps"][1]["reasons"]["public_socket_gap"], 1);
    assert_eq!(symbol["gaps"][1]["resumed_at_recv_utc_ms"], 900);
    for (index, ms) in [9, 100, 900].into_iter().enumerate() {
        let data = bytes(&case, &result, index)?;
        assert_eq!(data.len(), 48);
        assert_eq!(record(&data, 0)?.0, ms);
    }
    Ok(())
}

#[test]
fn adjacent_hour_segments_merge_by_global_ingest_order() -> Result<()> {
    let case = Case::new()?;
    let previous = case.seal(
        0,
        1,
        &[
            depth(1, HOUR_MS - 2, 10, 11, 100),
            event(3, HOUR_MS - 1, "snapshot"),
        ],
    )?;
    let next = case.seal(
        HOUR_MS,
        2,
        &[
            depth(2, HOUR_MS + 1, 11, 12, 200),
            depth(4, HOUR_MS + 2, 12, 13, 300),
        ],
    )?;
    let result = convert(&case.run(), &case.out(), vec![next, previous])?;
    assert_eq!(result["symbols"][0]["gaps"], json!([]));
    assert_eq!(bytes(&case, &result, 0)?.len(), 128);
    Ok(())
}

#[test]
fn missing_archive_hour_and_sequence_never_join_label_intervals() -> Result<()> {
    let case = Case::new()?;
    case.seal(0, 1, &[depth(1, 9, 10, 11, 100)])?;
    case.seal(2 * HOUR_MS, 3, &[depth(3, 2 * HOUR_MS + 1, 11, 12, 200)])?;
    let result = convert(&case.run(), &case.out(), vec![])?;
    let symbol = &result["symbols"][0];
    assert_eq!(symbol["gaps"][0]["reasons"]["missing_utc_hour"], 1);
    assert_eq!(symbol["gaps"][0]["reasons"]["missing_ingest_sequence"], 1);
    assert_eq!(symbol["parts"].as_array().map(Vec::len), Some(2));
    Ok(())
}

#[test]
fn time_regression_and_unknown_public_frames_open_censored_intervals() -> Result<()> {
    let case = Case::new()?;
    let mut invalid_frame = event(4, 12, "frame");
    invalid_frame["parse_error"] = json!(true);
    case.seal(
        0,
        1,
        &[
            depth(1, 9, 10, 11, 100),
            depth(2, 8, 11, 12, 200),
            depth(3, 11, 12, 13, 300),
            invalid_frame,
            depth(5, 13, 13, 14, 400),
        ],
    )?;
    let result = convert(&case.run(), &case.out(), vec![])?;
    let symbol = &result["symbols"][0];
    assert_eq!(symbol["gaps"][0]["reasons"]["quote_clock_regression"], 1);
    assert_eq!(symbol["gaps"][1]["reasons"]["unclassified_public_frame"], 1);
    for (index, ms) in [9, 11, 13].into_iter().enumerate() {
        assert_eq!(record(&bytes(&case, &result, index)?, 0)?.0, ms);
    }
    Ok(())
}

#[test]
fn sha_mismatch_and_overlapping_ingest_sequences_leave_no_output() -> Result<()> {
    let case = Case::new()?;
    let name = case.seal(0, 1, &[depth(1, 9, 10, 11, 100)])?;
    let manifest = case.run().join(&name);
    let mut seal: Value = serde_json::from_slice(&fs::read(&manifest)?)?;
    seal["sha256"] = json!("0".repeat(64));
    fs::write(&manifest, serde_json::to_vec(&seal)?)?;
    let Err(error) = convert(&case.run(), &case.out(), vec![]) else {
        return Err(invalid("accepted incorrect SHA-256"));
    };
    assert!(error.to_string().contains("seal verification failed"));
    assert!(!case.out().exists());
    case.seal(0, 1, &[depth(1, 9, 10, 11, 100)])?;
    case.seal(HOUR_MS, 2, &[depth(1, HOUR_MS + 1, 11, 12, 200)])?;
    let Err(error) = convert(&case.run(), &case.out(), vec![]) else {
        return Err(invalid("accepted overlapping ingest sequence"));
    };
    assert!(error.to_string().contains("overlapping ingest_seq"));
    assert!(!case.out().exists());
    Ok(())
}

#[test]
fn late_previous_hour_cannot_reopen_after_a_missing_hour_boundary() -> Result<()> {
    let case = Case::new()?;
    case.seal(0, 1, &[depth(1, 9, 10, 11, 100), depth(3, 10, 11, 12, 200)])?;
    let mut market = event(2, 2 * HOUR_MS + 1, "frame");
    market["route"] = json!("market");
    case.seal(
        2 * HOUR_MS,
        3,
        &[market, depth(4, 2 * HOUR_MS + 2, 12, 13, 300)],
    )?;
    let result = convert(&case.run(), &case.out(), vec![])?;
    let symbol = &result["symbols"][0];
    assert_eq!(symbol["gaps"][0]["resumed_at_recv_utc_ms"], 2 * HOUR_MS + 2);
    assert_eq!(result["ignored_before_missing_hour_boundary"], 1);
    assert_eq!(bytes(&case, &result, 1)?.len(), 48);
    let native = &result["native_events"];
    assert_eq!(native["archive_gaps"], json!([{
        "kind": "missing_utc_hour", "first_missing_utc_hour_ms": HOUR_MS,
        "resume_utc_hour_ms": 2 * HOUR_MS, "next_observed_ingest_seq": 2
    }]));
    let raw = native_bytes(&case.out(), native)?;
    let observed = raw.split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(observed[2]["ingest_seq"], 3);
    assert_eq!(observed[2]["recv_utc_ms"], 10);
    Ok(())
}

#[test]
fn zero_receipt_is_censored_and_never_reaches_trainer() -> Result<()> {
    let case = Case::new()?;
    case.seal(0, 1, &[depth(1, 0, 10, 11, 100), depth(2, 9, 11, 12, 200)])?;
    let result = convert(&case.run(), &case.out(), vec![])?;
    assert_eq!(
        result["symbols"][0]["gaps"][0]["reasons"]["invalid_quote_receipt"],
        1
    );
    assert_eq!(record(&bytes(&case, &result, 0)?, 0)?.0, 9);
    Ok(())
}

fn native_frame(seq: u64, ms: u64, route: &str, stream: &str, symbol: &str, raw: &str) -> Value {
    let mut row = event(seq, ms, "frame");
    row["route"] = json!(route);
    row["stream"] = json!(stream);
    row["symbol"] = json!(symbol);
    row["seq"] = json!(seq);
    row["recv_mono_ns"] = json!(ms * 1_000_000 + seq);
    row["payload"] = json!(raw);
    row
}

fn native_jsonl(row: &Value) -> Result<(u64, Vec<u8>)> {
    let mut raw = b"  ".to_vec();
    serde_json::to_writer(&mut raw, row)?;
    raw.extend_from_slice(b" \r\n");
    Ok((number(row, "recv_utc_ms")?, raw))
}

fn native_bytes(out: &Path, manifest: &Value) -> Result<Vec<u8>> {
    let compressed = fs::read(out.join(string(manifest, "file")?))?;
    assert_eq!(manifest["bytes"], compressed.len() as u64);
    assert_eq!(manifest["sha256"], format!("{:x}", Sha256::digest(&compressed)));
    let mut raw = Vec::new();
    flate2::read::GzDecoder::new(compressed.as_slice()).read_to_end(&mut raw)?;
    Ok(raw)
}

fn legacy_bytes(ms: u64, bid: f64) -> Vec<u8> {
    let mut binary = tape::MAGIC.to_vec();
    binary.extend_from_slice(&ms.to_le_bytes());
    for field in [bid, bid + 1.0, 2.0, 3.0] {
        binary.extend_from_slice(&field.to_le_bytes());
    }
    binary
}

#[test]
fn roundtrip_native_events() -> Result<()> {
    let case = Case::new()?;
    let public_open = event(1, HOUR_MS - 10, "socket_open");
    let mut market_open = event(2, HOUR_MS - 9, "socket_open");
    market_open["route"] = json!("market");
    let first_quote = depth(3, HOUR_MS - 1, 10, 11, 100);
    let trade = native_frame(
        4, HOUR_MS - 1, "public", "xrpusdt@trade", "XRPUSDT",
        r#"{ "stream":"xrpusdt@trade", "data":{"e":"trade","E":500,"T":499,"s":"XRPUSDT","p":"100.000","q":"1.00","m":false,"t":18446744073709551614,"X":"MARKET","unknown":"a"} }"#,
    );
    let mark = native_frame(
        5, HOUR_MS + 1, "market", "xrpusdt@markPrice@1s", "XRPUSDT",
        r#"{ "stream":"xrpusdt@markPrice@1s", "data":{"e":"markPriceUpdate","E":100,"T":99999999999,"s":"XRPUSDT","p":"100.000","r":"0.0001","i":"99.900","P":"0.000","ap":"100.010","st":1} }"#,
    );
    let second_quote = depth(6, HOUR_MS - 1, 11, 12, 200);
    let second_trade = native_frame(
        7, HOUR_MS - 1, "public", "xrpusdt@trade", "XRPUSDT",
        r#"{"stream":"xrpusdt@trade","data":{"e":"trade","E":400,"T":399,"s":"XRPUSDT","p":"100.001","q":"1.00","m":true,"t":18446744073709551615,"st":1}}"#,
    );
    let mut diff = depth(8, HOUR_MS + 1, 12, 13, 210);
    diff["stream"] = json!("xrpusdt@depth@100ms");
    let liquidation = native_frame(
        9, HOUR_MS + 2, "market", "!forceOrder@arr", "HOTUSDT",
        r#"{"stream":"!forceOrder@arr","data":{"e":"forceOrder","E":99,"st":2,"ps":"HOTUSDT","o":{"s":"HOTUSDT","S":"SELL","o":"LIMIT","f":"IOC","q":"10.0","p":"1.0100","ap":"1.0100","X":"FILLED","l":"10.0","z":"10.0","T":98}}}"#,
    );
    let mut market_gap = event(10, HOUR_MS + 3, "socket_gap");
    market_gap["route"] = json!("market");
    market_gap["reason"] = json!("fixture disconnect");
    let mut market_reopen = event(12, HOUR_MS + 4, "socket_open");
    market_reopen["route"] = json!("market");
    market_reopen["connection"] = json!(2);
    let mut malformed = event(13, HOUR_MS + 5, "frame");
    malformed["route"] = json!("market");
    malformed["connection"] = json!(2);
    malformed["payload"] = json!("{ invalid JSON");
    malformed["parse_error"] = json!(true);
    let last_quote = depth(14, HOUR_MS + 5, 13, 14, 300);
    let public_stop = event(15, HOUR_MS + 6, "socket_stop");
    let mut market_stop = event(16, HOUR_MS + 6, "socket_stop");
    market_stop["route"] = json!("market");
    market_stop["connection"] = json!(2);

    let rows = [
        public_open, market_open, first_quote, trade, mark, second_quote, second_trade, diff,
        liquidation, market_gap, market_reopen, malformed, last_quote, public_stop, market_stop,
    ];
    let lines = rows.iter().map(native_jsonl).collect::<Result<Vec<_>>>()?;
    let previous = [0, 1, 2, 3, 5, 6].map(|i| lines[i].clone());
    let next = [4, 7, 8, 9, 10, 11, 12, 13, 14].map(|i| lines[i].clone());
    let previous = case.seal_lines(0, 1, &previous)?;
    let next = case.seal_lines(HOUR_MS, 2, &next)?;

    let result = convert(&case.run(), &case.out(), vec![next, previous])?;
    let native = &result["native_events"];
    assert_eq!(native["rows"], 14);
    assert_eq!(native["first_ingest_seq"], 1);
    assert_eq!(native["last_ingest_seq"], 16);
    assert_eq!(native["streams"], json!({
        "!forceOrder@arr":1, "xrpusdt@markPrice@1s":1, "xrpusdt@trade":2, "xrpusdt@depth5":3
    }));
    assert_eq!(native["routes"]["market"]["socket_gap"], 1);
    assert_eq!(native["routes"]["market"]["socket_open"], 2);
    assert_eq!(native["routes"]["market"]["unclassified_frame"], 1);
    assert_eq!(native["routes"]["public"]["socket_stop"], 1);
    assert_eq!(native["archive_gaps"], json!([{
        "kind":"missing_ingest_sequence",
        "first_missing_ingest_seq":11, "last_missing_ingest_seq":11, "next_observed_ingest_seq":12
    }]));
    let expected: Vec<u8> = lines.iter().enumerate()
        .filter(|(index, _)| *index != 7)
        .flat_map(|(_, (_, raw))| raw.iter().copied())
        .collect();
    assert_eq!(native_bytes(&case.out(), native)?, expected);

    assert_eq!(result["symbols"][0]["dropped_same_recv_ms"], 1);
    assert_eq!(bytes(&case, &result, 0)?, legacy_bytes(HOUR_MS - 1, 100.0));
    assert_eq!(bytes(&case, &result, 1)?, legacy_bytes(HOUR_MS + 5, 300.0));
    Ok(())
}

#[test]
#[ignore = "requires the independently sealed Testnet smoke directory"]
fn native_events_sealed_testnet_smoke() -> Result<()> {
    let run = env::var_os("TG_L2_NATIVE_SMOKE_TESTNET")
        .map(PathBuf::from)
        .ok_or_else(|| invalid("set TG_L2_NATIVE_SMOKE_TESTNET to the Testnet smoke run"))?;
    let metadata: Value = serde_json::from_slice(&fs::read(run.join("RUN.json"))?)?;
    if string(&metadata, "venue")? != "testnet" {
        return Err(invalid("smoke expects Testnet capture"));
    }
    let mut segment = Segment::open(&run, "hour-1794452400000-0001.manifest.json".to_owned())?;
    assert_eq!(segment.provenance()["sha256"],
        "af0dba488276d0a95cff1c74ed00b5345888460730452fcb1a068420caf87e71");
    let case = Case::new()?;
    let mut native = NativeEvents::open(&case.0)?;
    let mut expected = Vec::new();
    while let Some(row) = segment.next()? {
        native.observe(&row)?;
        let stream = row.event["stream"].as_str();
        let kind = string(&row.event, "kind")?;
        if stream.is_some_and(|stream| {
            stream.ends_with("@trade")
                || stream.ends_with("@depth5")
                || stream.ends_with("@markPrice@1s")
                || stream == "!forceOrder@arr"
        }) || matches!(kind, "socket_open" | "socket_stop")
        {
            expected.extend_from_slice(&row.raw);
        }
    }
    let manifest = native.seal()?;
    assert_eq!(manifest["rows"], 1_008);
    assert_eq!(manifest["streams"]["!forceOrder@arr"], 2);
    for (suffix, expected) in [("@trade", 776), ("@depth5", 94), ("@markPrice@1s", 132)] {
        let streams = manifest["streams"].as_object()
            .ok_or_else(|| invalid("missing smoke streams"))?;
        let rows = streams.keys().filter(|stream| stream.ends_with(suffix))
            .try_fold(0, |total, stream| Ok::<_, Box<dyn std::error::Error>>(
                total + number(&manifest["streams"], stream)?
            ))?;
        assert_eq!(rows, expected);
    }
    assert_eq!(native_bytes(&case.0, &manifest)?, expected);
    Ok(())
}
