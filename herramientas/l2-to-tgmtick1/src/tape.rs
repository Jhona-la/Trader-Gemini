use crate::archive::Row;
use crate::{Result, invalid};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"TGMTICK1";

struct Quote {
    first: u64,
    last: u64,
    previous: u64,
    values: [f64; 4],
}

fn best(levels: &Value, bid: bool) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    for level in levels.as_array()? {
        let price = level[0].as_str()?.parse::<f64>().ok()?;
        let quantity = level[1].as_str()?.parse::<f64>().ok()?;
        if !price.is_finite() || price <= 0.0 || !quantity.is_finite() || quantity < 0.0 {
            return None;
        }
        if quantity > 0.0
            && best.is_none_or(|(other, _)| if bid { price > other } else { price < other })
        {
            best = Some((price, quantity));
        }
    }
    best
}

fn quote(row: &Row, stream: &str, symbol: &str) -> Option<Quote> {
    let frame: Value = serde_json::from_str(row.event["payload"].as_str()?).ok()?;
    let data = &frame["data"];
    let first = data["U"].as_u64()?;
    let last = data["u"].as_u64()?;
    let previous = data["pu"].as_u64()?;
    let (bid, bq) = best(&data["b"], true)?;
    let (ask, aq) = best(&data["a"], false)?;
    if frame["stream"].as_str()? != stream
        || row.event["symbol"].as_str()? != symbol
        || data["s"].as_str()? != symbol
        || data["e"].as_str()? != "depthUpdate"
        || first > last
        || previous > last
        || bid > ask
        || !(bq + aq).is_finite()
    {
        return None;
    }
    Some(Quote {
        first,
        last,
        previous,
        values: [bid, ask, bq, aq],
    })
}

struct Part {
    name: String,
    file: BufWriter<File>,
    digest: Sha256,
    first: (u64, u64),
    last: (u64, u64),
    count: u64,
}

impl Part {
    fn open(out: &Path, symbol: &str, ordinal: usize, row: &Row) -> Result<Self> {
        let name = format!("{symbol}_ticks_l1_{ordinal:04}.bin");
        let mut file = BufWriter::new(File::create_new(out.join(&name))?);
        file.write_all(MAGIC)?;
        Ok(Self {
            name,
            file,
            digest: Sha256::new_with_prefix(MAGIC),
            first: (row.received_ms, row.sequence),
            last: (row.received_ms, row.sequence),
            count: 0,
        })
    }

    fn push(&mut self, row: &Row, quote: Quote) -> Result<()> {
        let mut bytes = [0; 40];
        bytes[..8].copy_from_slice(&row.received_ms.to_le_bytes());
        for (chunk, value) in bytes[8..].chunks_exact_mut(8).zip(quote.values) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        self.file.write_all(&bytes)?;
        self.digest.update(bytes);
        self.last = (row.received_ms, row.sequence);
        self.count += 1;
        Ok(())
    }

    fn seal(mut self) -> Result<Value> {
        self.file.flush()?;
        self.file.get_ref().sync_all()?;
        Ok(json!({
            "file": self.name, "sha256": format!("{:x}", self.digest.finalize()),
            "rows": self.count, "bytes": MAGIC.len() as u64 + 40 * self.count,
            "first_recv_utc_ms": self.first.0, "last_recv_utc_ms": self.last.0,
            "first_ingest_seq": self.first.1, "last_ingest_seq": self.last.1
        }))
    }
}

struct Gap {
    last_quote_ms: Option<u64>,
    first_notice: (u64, u64),
    last_notice: (u64, u64),
    reasons: BTreeMap<&'static str, u64>,
}

impl Gap {
    fn report(self, next: Option<&Row>) -> Value {
        json!({
            "after_quote_recv_utc_ms": self.last_quote_ms,
            "first_notice_ingest_seq": self.first_notice.0,
            "first_notice_recv_utc_ms": self.first_notice.1,
            "last_notice_ingest_seq": self.last_notice.0,
            "last_notice_recv_utc_ms": self.last_notice.1,
            "resumed_at_ingest_seq": next.map(|row| row.sequence),
            "resumed_at_recv_utc_ms": next.map(|row| row.received_ms),
            "reasons": self.reasons
        })
    }
}

pub struct SymbolTape {
    pub stream: String,
    symbol: String,
    connection: Option<u64>,
    last_update: Option<u64>,
    last_ms: Option<u64>,
    open: Option<Part>,
    parts: Vec<Value>,
    gaps: Vec<Value>,
    pending_gap: Option<Gap>,
    same_ms: u64,
    duplicates: u64,
}

impl SymbolTape {
    pub fn new(symbol: String) -> Result<Self> {
        if symbol.is_empty()
            || !symbol
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        {
            return Err(invalid(format!("invalid symbol: {symbol}")));
        }
        Ok(Self {
            stream: format!("{}@depth5", symbol.to_ascii_lowercase()),
            symbol,
            connection: None,
            last_update: None,
            last_ms: None,
            open: None,
            parts: Vec::new(),
            gaps: Vec::new(),
            pending_gap: None,
            same_ms: 0,
            duplicates: 0,
        })
    }

    pub fn censor(&mut self, row: &Row, reason: &'static str) -> Result<()> {
        if let Some(part) = self.open.take() {
            self.parts.push(part.seal()?);
        }
        self.last_update = None;
        let at = (row.sequence, row.received_ms);
        let gap = self.pending_gap.get_or_insert_with(|| Gap {
            last_quote_ms: self.last_ms,
            first_notice: at,
            last_notice: at,
            reasons: BTreeMap::new(),
        });
        gap.last_notice = at;
        *gap.reasons.entry(reason).or_default() += 1;
        Ok(())
    }

    pub fn public_connection(&mut self, row: &Row) -> Result<bool> {
        let Some(connection) = row.event["connection"].as_u64() else {
            self.censor(row, "missing_public_connection")?;
            return Ok(false);
        };
        if let Some(previous) = self.connection {
            if connection < previous {
                self.censor(row, "old_public_connection")?;
                return Ok(false);
            }
            if connection > previous {
                self.censor(row, "public_connection_changed")?;
            }
        }
        self.connection = Some(connection);
        Ok(true)
    }

    pub fn frame(&mut self, row: &Row, out: &Path) -> Result<()> {
        if !self.public_connection(row)? {
            return Ok(());
        }
        if row.received_ms == 0 {
            return self.censor(row, "invalid_quote_receipt");
        }
        let Some(quote) = quote(row, &self.stream, &self.symbol) else {
            return self.censor(row, "invalid_top5_snapshot");
        };
        if self.last_ms.is_some_and(|last| row.received_ms < last) {
            return self.censor(row, "quote_clock_regression");
        }
        if let Some(last) = self.last_update {
            if quote.last == last {
                self.duplicates += 1;
                return Ok(());
            }
            if quote.last < last {
                return self.censor(row, "top5_update_regression");
            }
            if quote.previous != last || quote.first <= last {
                // The current message is an independent partial snapshot. It can
                // begin a new interval at its own receipt, never fill the gap.
                self.censor(row, "top5_update_gap")?;
            }
        }
        self.last_update = Some(quote.last);
        if self.last_ms == Some(row.received_ms) {
            // A later quote may update continuity, but cannot replace the first
            // quote at this timestamp or acquire a manufactured timestamp.
            self.same_ms += 1;
            return Ok(());
        }
        if let Some(gap) = self.pending_gap.take() {
            self.gaps.push(gap.report(Some(row)));
        }
        if self.open.is_none() {
            self.open = Some(Part::open(out, &self.symbol, self.parts.len() + 1, row)?);
        }
        if let Some(part) = self.open.as_mut() {
            part.push(row, quote)?;
        }
        self.last_ms = Some(row.received_ms);
        Ok(())
    }

    pub fn finish(mut self) -> Result<Value> {
        if let Some(part) = self.open.take() {
            self.parts.push(part.seal()?);
        }
        if let Some(gap) = self.pending_gap.take() {
            self.gaps.push(gap.report(None));
        }
        Ok(json!({
            "symbol": self.symbol, "stream": self.stream, "parts": self.parts,
            "gaps": self.gaps, "dropped_same_recv_ms": self.same_ms,
            "dropped_duplicate_update": self.duplicates
        }))
    }
}
