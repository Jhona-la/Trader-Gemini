use super::{Result, bad, require};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, VecDeque},
};

/// Decimal de precio exacto. No se ordenan niveles por una conversion f64.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Decimal {
    integer: String,
    fraction: String,
}
impl Decimal {
    fn parse(text: &str) -> Result<Self> {
        let mut parts = text.split('.');
        let integer = parts.next().unwrap_or("");
        let fraction = parts.next().unwrap_or("");
        require(
            parts.next().is_none()
                && !integer.is_empty()
                && integer.bytes().all(|b| b.is_ascii_digit())
                && fraction.bytes().all(|b| b.is_ascii_digit()),
            "decimal exacto invalido",
        )?;
        let integer = integer.trim_start_matches('0');
        Ok(Self {
            integer: if integer.is_empty() {
                "0".into()
            } else {
                integer.into()
            },
            fraction: fraction.trim_end_matches('0').into(),
        })
    }
    fn zero(&self) -> bool {
        self.integer == "0" && self.fraction.is_empty()
    }
    fn value(&self) -> Result<f64> {
        let value: f64 = format!(
            "{}.{}",
            self.integer,
            if self.fraction.is_empty() {
                "0"
            } else {
                &self.fraction
            }
        )
        .parse()
        .map_err(|_| bad("decimal no representable"))?;
        require(
            value.is_finite() && (self.zero() || value > 0.0),
            "decimal desborda/subdesborda f64",
        )?;
        Ok(value)
    }
}
impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        self.integer
            .len()
            .cmp(&other.integer.len())
            .then_with(|| self.integer.cmp(&other.integer))
            .then_with(|| {
                self.fraction
                    .bytes()
                    .chain(std::iter::repeat(b'0'))
                    .take(self.fraction.len().max(other.fraction.len()))
                    .cmp(
                        other
                            .fraction
                            .bytes()
                            .chain(std::iter::repeat(b'0'))
                            .take(self.fraction.len().max(other.fraction.len())),
                    )
            })
    }
}
impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Quote {
    pub bid: f64,
    pub ask: f64,
    pub bid_qty: f64,
    pub ask_qty: f64,
}
impl Quote {
    pub fn validate(&self) -> Result<()> {
        require(
            [self.bid, self.ask, self.bid_qty, self.ask_qty]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
                && self.ask > self.bid,
            "libro AUSENTE/cruzado/cantidad no positiva",
        )?;
        let total = self.bid_qty + self.ask_qty;
        let prices = self.bid + self.ask;
        let numerator = self.bid * self.ask_qty + self.ask * self.bid_qty;
        require(
            (numerator / total).is_finite() && numerator / total > 0.0,
            "microprecio no representable",
        )?;
        require(
            total.is_finite()
                && prices.is_finite()
                && numerator.is_finite()
                && self.mid().is_finite()
                && self.mid() > 0.0,
            "derivados de libro no finitos",
        )?;
        require(
            ((self.bid_qty - self.ask_qty) / total).is_finite()
                && ((numerator / total - self.mid()) / self.mid()).is_finite(),
            "OBI/microprecio no finitos",
        )
    }
    pub fn mid(&self) -> f64 {
        (self.bid + self.ask) / 2.0
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct Delta {
    pub generation: u64,
    pub first: u64,
    pub last: u64,
    pub previous: u64,
    pub bids: Vec<(String, String)>,
    pub asks: Vec<(String, String)>,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct Snapshot {
    pub generation: u64,
    pub last: u64,
    pub bids: Vec<(String, String)>,
    pub asks: Vec<(String, String)>,
}
#[derive(Debug)]
pub(crate) enum BookUpdate {
    Waiting,
    Ready(Quote),
    Boundary,
}

pub(crate) struct Book {
    pub generation: Option<u64>,
    snapshot: Option<u64>,
    last: Option<u64>,
    bids: BTreeMap<Decimal, Decimal>,
    asks: BTreeMap<Decimal, Decimal>,
    pending: VecDeque<Delta>,
    levels: usize,
    max_pending: usize,
}
impl Book {
    pub fn new(levels: usize, max_pending: usize) -> Self {
        Self {
            generation: None,
            snapshot: None,
            last: None,
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            pending: VecDeque::new(),
            levels,
            max_pending,
        }
    }
    pub fn clear(&mut self) {
        self.generation = None;
        self.snapshot = None;
        self.last = None;
        self.bids.clear();
        self.asks.clear();
        self.pending.clear();
    }
    pub fn quote(&self) -> Result<Quote> {
        require(self.last.is_some(), "libro no sincronizado")?;
        let (bp, bq) = self
            .bids
            .last_key_value()
            .ok_or_else(|| bad("best bid agotado"))?;
        let (ap, aq) = self
            .asks
            .first_key_value()
            .ok_or_else(|| bad("best ask agotado"))?;
        let q = Quote {
            bid: bp.value()?,
            ask: ap.value()?,
            bid_qty: bq.value()?,
            ask_qty: aq.value()?,
        };
        q.validate()?;
        Ok(q)
    }
    fn apply_side(
        side: &mut BTreeMap<Decimal, Decimal>,
        levels: &[(String, String)],
        max: usize,
    ) -> Result<()> {
        for (price, quantity) in levels {
            let p = Decimal::parse(price)?;
            let q = Decimal::parse(quantity)?;
            require(!p.zero(), "precio de nivel cero")?;
            p.value()?;
            q.value()?;
            if q.zero() {
                side.remove(&p);
            } else {
                require(
                    side.contains_key(&p) || side.len() < max,
                    "presupuesto niveles agotado",
                )?;
                side.insert(p, q);
            }
        }
        Ok(())
    }
    fn apply(&mut self, d: &Delta) -> Result<()> {
        require(d.first <= d.last, "intervalo U/u invalido")?;
        Self::apply_side(&mut self.bids, &d.bids, self.levels)?;
        Self::apply_side(&mut self.asks, &d.asks, self.levels)?;
        self.last = Some(d.last);
        Ok(())
    }
    fn bridge(&mut self) -> Result<BookUpdate> {
        let Some(snapshot) = self.snapshot else {
            return Ok(BookUpdate::Waiting);
        };
        while self.pending.front().is_some_and(|d| d.last < snapshot) {
            self.pending.pop_front();
        }
        let Some(first) = self.pending.pop_front() else {
            return Ok(BookUpdate::Waiting);
        };
        if !(first.first <= snapshot && snapshot <= first.last) {
            self.clear();
            return Ok(BookUpdate::Boundary);
        }
        self.apply(&first)?;
        while let Some(d) = self.pending.pop_front() {
            if self.last.is_none_or(|last| d.previous != last) {
                self.clear();
                return Ok(BookUpdate::Boundary);
            }
            self.apply(&d)?;
        }
        match self.quote() {
            Ok(q) => Ok(BookUpdate::Ready(q)),
            Err(_) => {
                self.clear();
                Ok(BookUpdate::Boundary)
            }
        }
    }
    pub fn snapshot(&mut self, s: Snapshot) -> Result<BookUpdate> {
        if self.generation.is_some_and(|g| g != s.generation) {
            return Ok(BookUpdate::Boundary);
        }
        // Un snapshot no adelanta el estado ni sustituye un libro ya sincronizado.
        require(
            self.last.is_none(),
            "snapshot duplicado sobre libro sincronizado",
        )?;
        self.generation = Some(s.generation);
        self.snapshot = Some(s.last);
        self.bids.clear();
        self.asks.clear();
        Self::apply_side(&mut self.bids, &s.bids, self.levels)?;
        Self::apply_side(&mut self.asks, &s.asks, self.levels)?;
        self.bridge()
    }
    pub fn delta(&mut self, d: Delta) -> Result<BookUpdate> {
        if self.generation.is_some_and(|g| g != d.generation) {
            return Ok(BookUpdate::Boundary);
        }
        self.generation = Some(d.generation);
        if let Some(last) = self.last {
            if d.previous != last {
                self.clear();
                return Ok(BookUpdate::Boundary);
            }
            self.apply(&d)?;
            return match self.quote() {
                Ok(q) => Ok(BookUpdate::Ready(q)),
                Err(_) => {
                    self.clear();
                    Ok(BookUpdate::Boundary)
                }
            };
        }
        require(
            self.pending.len() < self.max_pending,
            "presupuesto de deltas pendientes agotado",
        )?;
        self.pending.push_back(d);
        self.bridge()
    }
}
