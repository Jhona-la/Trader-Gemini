mod archive;
mod native_events;
mod tape;

use archive::{HOUR_MS, Row, Segment};
use native_events::NativeEvents;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use tape::SymbolTape;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn invalid(message: impl Into<String>) -> Box<dyn std::error::Error> {
    io::Error::new(io::ErrorKind::InvalidData, message.into()).into()
}

fn number(value: &Value, field: &str) -> Result<u64> {
    value[field]
        .as_u64()
        .ok_or_else(|| invalid(format!("invalid {field}")))
}

fn string<'a>(value: &'a Value, field: &str) -> Result<&'a str> {
    value[field]
        .as_str()
        .ok_or_else(|| invalid(format!("invalid {field}")))
}

struct Staging {
    directory: PathBuf,
    destination: PathBuf,
    published: bool,
}

impl Staging {
    fn new(run: &Path, requested: &Path) -> Result<Self> {
        let parent = requested
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .canonicalize()?;
        let name = requested
            .file_name()
            .ok_or_else(|| invalid("invalid output directory"))?;
        let destination = parent.join(name);
        if destination.starts_with(run) || destination.symlink_metadata().is_ok() {
            return Err(invalid(
                "output must be new and outside the capture directory",
            ));
        }
        let directory = parent.join(format!(".l2-conversion-{}.partial", std::process::id()));
        fs::create_dir(&directory)?;
        Ok(Self {
            directory,
            destination,
            published: false,
        })
    }

    fn publish(mut self) -> Result<()> {
        fs::rename(&self.directory, &self.destination)?;
        self.published = true;
        Ok(())
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.published {
            if let Ok(entries) = fs::read_dir(&self.directory) {
                for entry in entries.flatten() {
                    let _ = fs::remove_file(entry.path());
                }
            }
            let _ = fs::remove_dir(&self.directory);
        }
    }
}

fn all_gap(
    symbols: &mut BTreeMap<String, SymbolTape>,
    row: &Row,
    reason: &'static str,
) -> Result<()> {
    for symbol in symbols.values_mut() {
        symbol.censor(row, reason)?;
    }
    Ok(())
}

fn dispatch(symbols: &mut BTreeMap<String, SymbolTape>, row: &Row, out: &Path) -> Result<()> {
    if string(&row.event, "route")? != "public" {
        return Ok(());
    }
    match string(&row.event, "kind")? {
        "socket_gap" => all_gap(symbols, row, "public_socket_gap")?,
        "socket_open" => {
            for symbol in symbols.values_mut() {
                symbol.public_connection(row)?;
            }
        }
        "frame" => match row.event["stream"].as_str() {
            Some(stream) => {
                if let Some(symbol) = symbols.get_mut(stream) {
                    symbol.frame(row, out)?;
                }
            }
            None => all_gap(symbols, row, "unclassified_public_frame")?,
        },
        // The REST snapshots and depth_gap refer to the separate diff stream.
        _ => {}
    }
    Ok(())
}

fn convert(run: &Path, output: &Path, mut names: Vec<String>) -> Result<Value> {
    let run = run.canonicalize()?;
    if names.is_empty() {
        names = archive::sealed_manifests(&run)?;
    }
    names.sort_unstable();
    if names.is_empty() || names.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid(
            "select at least one sealed manifest, each at most once",
        ));
    }

    let run_bytes = fs::read(run.join("RUN.json"))?;
    let metadata: Value = serde_json::from_slice(&run_bytes)?;
    if number(&metadata, "schema")? != 1 || string(&metadata, "venue")? != "mainnet" {
        return Err(invalid("expected a schema-1 mainnet capture"));
    }
    let listed = metadata["symbols"]
        .as_array()
        .ok_or_else(|| invalid("invalid symbols"))?;
    let mut symbols = BTreeMap::new();
    for symbol in listed {
        let symbol = SymbolTape::new(
            symbol
                .as_str()
                .ok_or_else(|| invalid("invalid symbol"))?
                .to_owned(),
        )?;
        if symbols.insert(symbol.stream.clone(), symbol).is_some() {
            return Err(invalid("duplicate symbol in RUN.json"));
        }
    }
    if symbols.is_empty() {
        return Err(invalid("RUN.json has no symbols"));
    }

    let mut segments = names
        .into_iter()
        .map(|name| Segment::open(&run, name))
        .collect::<Result<Vec<_>>>()?;
    segments.sort_by_key(|segment| segment.hour);
    let boundaries: Vec<_> = segments
        .windows(2)
        .filter(|pair| pair[1].hour.saturating_sub(pair[0].hour) > HOUR_MS)
        .map(|pair| (pair[0].hour + HOUR_MS, pair[1].hour))
        .collect();
    let mut boundaries = boundaries.into_iter().peekable();
    let stage = Staging::new(&run, output)?;
    let mut native = NativeEvents::open(&stage.directory)?;
    let mut heap = BinaryHeap::new();
    let mut waiting = Vec::with_capacity(segments.len());
    for (index, segment) in segments.iter_mut().enumerate() {
        let row = segment.next()?;
        if let Some(row) = &row {
            heap.push(Reverse((row.sequence, index)));
        }
        waiting.push(row);
    }

    let mut sequence = 0u64;
    let mut rows = 0u64;
    let mut earliest_resumption_ms = 0;
    let mut ignored_before_missing_hour_boundary = 0u64;
    while let Some(Reverse((_, index))) = heap.pop() {
        let row = waiting[index]
            .take()
            .ok_or_else(|| invalid("missing merge row"))?;
        if row.sequence <= sequence {
            return Err(invalid(format!("overlapping ingest_seq {}", row.sequence)));
        }
        if row.sequence > sequence + 1 {
            native.missing_sequence(sequence, &row);
            all_gap(&mut symbols, &row, "missing_ingest_sequence")?;
        }
        while let Some((first_missing_hour, resume_hour)) =
            boundaries.next_if(|&(_, resume_hour)| row.received_ms >= resume_hour)
        {
            earliest_resumption_ms = resume_hour;
            native.missing_hours(first_missing_hour, resume_hour, &row);
            all_gap(&mut symbols, &row, "missing_utc_hour")?;
        }
        native.observe(&row)?;
        if row.received_ms >= earliest_resumption_ms {
            dispatch(&mut symbols, &row, &stage.directory)?;
        } else {
            ignored_before_missing_hour_boundary += 1;
        }
        sequence = row.sequence;
        rows += 1;
        waiting[index] = segments[index].next()?;
        if let Some(next) = &waiting[index] {
            heap.push(Reverse((next.sequence, index)));
        }
    }

    let symbols = symbols
        .into_values()
        .map(SymbolTape::finish)
        .collect::<Result<Vec<_>>>()?;
    if !symbols.iter().any(|symbol| {
        symbol["parts"]
            .as_array()
            .is_some_and(|parts| !parts.is_empty())
    }) {
        return Err(invalid("no valid native top-five quotes"));
    }
    let native_events = native.seal()?;
    let provenance = json!({
        "schema": 1, "format": "TGMTICK1", "record_bytes": 40, "endianness": "little",
        "source": "observed Binance USD-M @depth5 partial snapshots",
        "representation": "observed_l1_quotes", "time_field": "recv_utc_ms",
        "same_ms_policy": "first in ingest_seq",
        "left_censored": true, "right_censored": true,
        "run_directory": run, "run_metadata_sha256": format!("{:x}", Sha256::digest(run_bytes)),
        "ingest_rows": rows, "last_ingest_seq": sequence,
        "ignored_before_missing_hour_boundary": ignored_before_missing_hour_boundary,
        "inputs": segments.iter().map(Segment::provenance).collect::<Vec<_>>(),
        "symbols": symbols,
        "native_events": native_events
    });
    let mut manifest = BufWriter::new(File::create_new(
        stage.directory.join("TGMTICK1.manifest.json"),
    )?);
    serde_json::to_writer_pretty(&mut manifest, &provenance)?;
    manifest.write_all(b"\n")?;
    manifest.flush()?;
    manifest.get_ref().sync_all()?;
    drop(manifest);
    stage.publish()?;
    Ok(provenance)
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let usage = "usage: capture-l2-to-ticks RUN_DIR NEW_OUTPUT_DIR [hour-….manifest.json ...]";
    let run = args.next().ok_or_else(|| invalid(usage))?;
    let output = args.next().ok_or_else(|| invalid(usage))?;
    let names = args
        .map(|arg| {
            arg.into_string()
                .map_err(|_| invalid("invalid manifest name encoding"))
        })
        .collect::<Result<Vec<_>>>()?;
    let provenance = convert(Path::new(&run), Path::new(&output), names)?;
    println!("verified {} archive rows", provenance["ingest_rows"]);
    if let Some(symbols) = provenance["symbols"].as_array() {
        for symbol in symbols {
            let parts = symbol["parts"]
                .as_array()
                .ok_or_else(|| invalid("missing tape parts"))?;
            let rows = parts.iter().try_fold(0, |total, part| {
                Ok::<_, Box<dyn std::error::Error>>(total + number(part, "rows")?)
            })?;
            let gaps = symbol["gaps"].as_array().map_or(0, Vec::len);
            println!(
                "{}: {} ticks, {} parts, {} declared gaps",
                string(symbol, "symbol")?,
                rows,
                parts.len(),
                gaps
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
