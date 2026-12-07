use crate::archive::Row;
use crate::{Result, invalid, string};
use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

const FILE: &str = "events.jsonl.gz";

struct HashWrite {
    file: File,
    digest: Sha256,
    bytes: u64,
}

impl Write for HashWrite {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let written = self.file.write(buffer)?;
        self.digest.update(&buffer[..written]);
        self.bytes += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

pub struct NativeEvents {
    gzip: GzEncoder<BufWriter<HashWrite>>,
    rows: u64,
    first_sequence: Option<u64>,
    last_sequence: Option<u64>,
    min_received_ms: Option<u64>,
    max_received_ms: Option<u64>,
    streams: BTreeMap<String, u64>,
    routes: BTreeMap<String, BTreeMap<&'static str, u64>>,
    archive_gaps: Vec<Value>,
}

impl NativeEvents {
    pub fn open(output: &Path) -> Result<Self> {
        let writer = HashWrite {
            file: File::create_new(output.join(FILE))?,
            digest: Sha256::new(),
            bytes: 0,
        };
        Ok(Self {
            gzip: GzEncoder::new(BufWriter::new(writer), Compression::fast()),
            rows: 0,
            first_sequence: None,
            last_sequence: None,
            min_received_ms: None,
            max_received_ms: None,
            streams: BTreeMap::new(),
            routes: BTreeMap::new(),
            archive_gaps: Vec::new(),
        })
    }

    pub fn missing_sequence(&mut self, previous_sequence: u64, next: &Row) {
        self.archive_gaps.push(json!({
            "kind": "missing_ingest_sequence",
            "first_missing_ingest_seq": previous_sequence + 1,
            "last_missing_ingest_seq": next.sequence - 1,
            "next_observed_ingest_seq": next.sequence
        }));
    }

    pub fn missing_hours(&mut self, first_missing_hour: u64, resume_hour: u64, next: &Row) {
        self.archive_gaps.push(json!({
            "kind": "missing_utc_hour",
            "first_missing_utc_hour_ms": first_missing_hour,
            "resume_utc_hour_ms": resume_hour,
            "next_observed_ingest_seq": next.sequence
        }));
    }

    pub fn observe(&mut self, row: &Row) -> Result<()> {
        let route = string(&row.event, "route")?;
        let kind = string(&row.event, "kind")?;
        let (category, stream) = match (route, kind) {
            ("public" | "market", "socket_open") => ("socket_open", None),
            ("public" | "market", "socket_gap") => ("socket_gap", None),
            ("public" | "market", "socket_stop") => ("socket_stop", None),
            ("public" | "market", "frame") => match (route, row.event["stream"].as_str()) {
                (_, _) if row.event["parse_error"].as_bool() == Some(true) => ("unclassified_frame", None),
                (_, None) => ("unclassified_frame", None),
                ("public", Some(stream))
                    if stream.ends_with("@trade") || stream.ends_with("@depth5") =>
                {
                    ("frame", Some(stream))
                }
                ("market", Some(stream))
                    if stream == "!forceOrder@arr" || stream.ends_with("@markPrice@1s") =>
                {
                    ("frame", Some(stream))
                }
                _ => return Ok(()),
            },
            _ => return Ok(()),
        };
        if !row.raw.ends_with(b"\n") {
            return Err(invalid(format!(
                "missing native JSONL delimiter at ingest_seq {}",
                row.sequence
            )));
        }
        self.gzip.write_all(&row.raw)?;
        self.rows += 1;
        self.first_sequence.get_or_insert(row.sequence);
        self.last_sequence = Some(row.sequence);
        let received_ms = row.received_ms;
        self.min_received_ms =
            Some(self.min_received_ms.map_or(received_ms, |min| min.min(received_ms)));
        self.max_received_ms =
            Some(self.max_received_ms.map_or(received_ms, |max| max.max(received_ms)));
        let route_counts = self.routes.entry(route.to_owned()).or_default();
        *route_counts.entry(category).or_default() += 1;
        if let Some(stream) = stream {
            *self.streams.entry(stream.to_owned()).or_default() += 1;
        }
        Ok(())
    }

    pub fn seal(self) -> Result<Value> {
        let mut writer = self.gzip.finish()?;
        writer.flush()?;
        let sealed = writer.get_ref();
        sealed.file.sync_all()?;
        Ok(json!({
            "schema": 1,
            "format": "capture_jsonl_gzip",
            "file": FILE,
            "sha256": format!("{:x}", sealed.digest.clone().finalize()),
            "bytes": sealed.bytes,
            "rows": self.rows,
            "order_field": "ingest_seq",
            "first_ingest_seq": self.first_sequence,
            "last_ingest_seq": self.last_sequence,
            "min_recv_utc_ms": self.min_received_ms,
            "max_recv_utc_ms": self.max_received_ms,
            "left_censored": true,
            "right_censored": true,
            "streams": self.streams,
            "routes": self.routes,
            "archive_gaps": self.archive_gaps
        }))
    }
}
