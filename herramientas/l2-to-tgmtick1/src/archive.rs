use crate::{Result, invalid, number, string};
use flate2::read::MultiGzDecoder;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

pub const HOUR_MS: u64 = 3_600_000;
const MANIFEST_SUFFIX: &str = ".manifest.json";

pub fn sealed_manifests(run: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in fs::read_dir(run)? {
        let entry = entry?;
        if let Some(name) = entry.file_name().to_str().filter(|name| is_manifest(name)) {
            names.push(name.to_owned());
        }
    }
    Ok(names)
}

fn is_manifest(name: &str) -> bool {
    let Some(stem) = name
        .strip_prefix("hour-")
        .and_then(|s| s.strip_suffix(MANIFEST_SUFFIX))
    else {
        return false;
    };
    let Some((hour, ordinal)) = stem.split_once('-') else {
        return false;
    };
    !hour.is_empty()
        && !ordinal.is_empty()
        && stem
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'-')
        && ordinal.bytes().all(|byte| byte.is_ascii_digit())
}

struct HashRead {
    file: File,
    digest: Sha256,
    bytes: u64,
}

impl Read for HashRead {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let n = self.file.read(buffer)?;
        self.digest.update(&buffer[..n]);
        self.bytes += n as u64;
        Ok(n)
    }
}

pub struct Row {
    pub sequence: u64,
    pub received_ms: u64,
    pub event: Value,
    pub raw: Vec<u8>,
}

pub struct Segment {
    decoder: BufReader<MultiGzDecoder<HashRead>>,
    name: String,
    file: String,
    manifest_hash: String,
    data_hash: String,
    bytes: u64,
    rows: u64,
    pub hour: u64,
    first_ms: u64,
    last_ms: u64,
    seen_rows: u64,
    min_ms: u64,
    max_ms: u64,
    last_sequence: u64,
}

fn regular_file(path: &Path) -> Result<()> {
    if !fs::symlink_metadata(path)?.file_type().is_file() {
        return Err(invalid(format!(
            "expected a regular file: {}",
            path.display()
        )));
    }
    Ok(())
}

impl Segment {
    pub fn open(run: &Path, name: String) -> Result<Self> {
        if !is_manifest(&name) {
            return Err(invalid(format!(
                "not a sealed segment manifest name: {name}"
            )));
        }
        let manifest_path = run.join(&name);
        regular_file(&manifest_path)?;
        let manifest_bytes = fs::read(manifest_path)?;
        let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
        let stem = name.trim_end_matches(MANIFEST_SUFFIX);
        let file = format!("{stem}.jsonl.gz");
        let hour = number(&manifest, "utc_hour_ms")?;
        let rows = number(&manifest, "rows")?;
        let bytes = number(&manifest, "bytes")?;
        let first_ms = number(&manifest, "first_recv_utc_ms")?;
        let last_ms = number(&manifest, "last_recv_utc_ms")?;
        let data_hash = string(&manifest, "sha256")?;
        if string(&manifest, "file")? != file
            || stem.split('-').nth(1).and_then(|value| value.parse().ok()) != Some(hour)
            || hour % HOUR_MS != 0
            || rows == 0
            || bytes == 0
            || first_ms > last_ms
            || first_ms / HOUR_MS * HOUR_MS != hour
            || last_ms / HOUR_MS * HOUR_MS != hour
            || data_hash.len() != 64
            || !data_hash.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(invalid(format!("invalid seal: {name}")));
        }
        let data_path = run.join(&file);
        regular_file(&data_path)?;
        let data = File::open(data_path)?;
        if data.metadata()?.len() != bytes {
            return Err(invalid(format!("sealed byte count mismatch: {name}")));
        }
        let reader = HashRead {
            file: data,
            digest: Sha256::new(),
            bytes: 0,
        };
        Ok(Self {
            decoder: BufReader::new(MultiGzDecoder::new(reader)),
            name,
            file,
            manifest_hash: format!("{:x}", Sha256::digest(manifest_bytes)),
            data_hash: data_hash.to_ascii_lowercase(),
            bytes,
            rows,
            hour,
            first_ms,
            last_ms,
            seen_rows: 0,
            min_ms: u64::MAX,
            max_ms: 0,
            last_sequence: 0,
        })
    }

    pub fn next(&mut self) -> Result<Option<Row>> {
        let mut raw = Vec::new();
        if self.decoder.read_until(b'\n', &mut raw)? == 0 {
            // MultiGzDecoder verifies the gzip member CRC before reporting EOF.
            let input = self.decoder.get_ref().get_ref();
            if input.bytes != self.bytes
                || format!("{:x}", input.digest.clone().finalize()) != self.data_hash
                || self.seen_rows != self.rows
                || self.min_ms != self.first_ms
                || self.max_ms != self.last_ms
            {
                return Err(invalid(format!("seal verification failed: {}", self.name)));
            }
            return Ok(None);
        }
        let event: Value = serde_json::from_slice(&raw)?;
        let sequence = number(&event, "ingest_seq")?;
        let received_ms = number(&event, "recv_utc_ms")?;
        if sequence <= self.last_sequence || received_ms / HOUR_MS * HOUR_MS != self.hour {
            return Err(invalid(format!(
                "invalid ingest order or UTC hour: {}",
                self.name
            )));
        }
        self.last_sequence = sequence;
        self.seen_rows += 1;
        self.min_ms = self.min_ms.min(received_ms);
        self.max_ms = self.max_ms.max(received_ms);
        Ok(Some(Row {
            sequence,
            received_ms,
            event,
            raw,
        }))
    }

    pub fn provenance(&self) -> Value {
        json!({
            "manifest": self.name, "manifest_sha256": self.manifest_hash,
            "file": self.file, "sha256": self.data_hash, "bytes": self.bytes,
            "rows": self.rows, "utc_hour_ms": self.hour,
            "first_recv_utc_ms": self.first_ms, "last_recv_utc_ms": self.last_ms
        })
    }
}
