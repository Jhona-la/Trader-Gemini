use super::{
    Result, bad,
    book::{Book, BookUpdate, Quote},
    capture::{Atom, Event, Mark, Origin, Trade},
    contract::{Bundle, Contract},
    require,
};
use god_engine_core::ml_inference::NanoForest;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TraceCall {
    pub symbol: String,
    pub epoch: u64,
    pub available_ms: u64,
    pub ingest_seq: u64,
    pub quote: Quote,
    pub current_price: f64,
    pub trade_qty: f64,
    pub is_trade: bool,
    pub maker: bool,
}
impl TraceCall {
    pub fn validate(&self) -> Result<()> {
        self.quote.validate()?;
        require(
            self.current_price.is_finite()
                && self.current_price > 0.0
                && self.trade_qty.is_finite()
                && (self.current_price * self.trade_qty).is_finite(),
            "evento core no finito",
        )?;
        require(
            if self.is_trade {
                self.trade_qty > 0.0
            } else {
                self.trade_qty == 0.0 && !self.maker && self.current_price == self.quote.mid()
            },
            "flags/cantidad del evento incoherentes",
        )
    }
}
pub trait EnginePath {
    /// Cero solo en caminos sinteticos; CorePath exige la memoria del motor.
    fn minimum_warmup_ms(&self) -> u64 {
        0
    }
    fn reset_epoch(&mut self, epoch: u64) -> Result<()>;
    fn call(&mut self, call: &TraceCall, omni: &[f64; 54]) -> Result<()>;
    fn liquidation(
        &mut self,
        symbol: &str,
        event_ms: u64,
        trade_ms: u64,
        buy: bool,
        notional: f64,
    ) -> Result<()>;
    fn vector(&mut self, symbol: &str, omni: &[f64; 54]) -> Result<(Vec<f32>, Vec<usize>)>;
    fn check(&self) -> Result<()>;
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MacroRow {
    pub available_ms: u64,
    pub event_ms: u64,
    pub valid_until_ms: u64,
    pub omni: Vec<f64>,
}
pub(crate) fn macro_asof(rows: &[MacroRow], t: u64) -> Result<[f64; 54]> {
    let end = rows.partition_point(|r| r.available_ms <= t);
    let row = end
        .checked_sub(1)
        .and_then(|i| rows.get(i))
        .filter(|r| r.event_ms <= t && t <= r.valid_until_ms)
        .ok_or_else(|| bad("macro externo AUSENTE/stall"))?;
    require(
        row.event_ms <= row.available_ms
            && row.omni.len() == 54
            && row.omni.iter().all(|v| v.is_finite()),
        "macro sin linaje temporal/vector valido",
    )?;
    row.omni
        .as_slice()
        .try_into()
        .map_err(|_| bad("dimension macro invalida"))
}

#[derive(Clone, Debug)]
struct ContextValue {
    mark: Mark,
    event: u64,
    available: u64,
    seq: u64,
    epoch: u64,
}
#[derive(Default)]
pub struct PriceContext {
    latest: BTreeMap<String, ContextValue>,
    last_query: Option<u64>,
}
impl PriceContext {
    fn observe(
        &mut self,
        symbol: String,
        mark: Mark,
        event: u64,
        available: u64,
        seq: u64,
        epoch: u64,
    ) -> Result<()> {
        require(
            mark.price.is_finite() && mark.price > 0.0 && event <= available,
            "mark futuro/invalido",
        )?;
        if self
            .latest
            .get(&symbol)
            .is_none_or(|old| (event, seq) > (old.event, old.seq))
        {
            self.latest.insert(
                symbol,
                ContextValue {
                    mark,
                    event,
                    available,
                    seq,
                    epoch,
                },
            );
        }
        Ok(())
    }
    pub fn as_of(&mut self, symbol: &str, t: u64, epoch: u64, ttl: u64) -> Result<Option<f64>> {
        require(
            self.last_query.is_none_or(|old| t >= old),
            "consulta as-of retrocede",
        )?;
        self.last_query = Some(t);
        Ok(self
            .latest
            .get(symbol)
            .filter(|r| {
                r.epoch == epoch
                    && r.available <= t
                    && r.event <= t
                    && t - r.available <= ttl
                    && t - r.event <= ttl
            })
            .map(|r| r.mark.price))
    }
    fn clear(&mut self) {
        self.latest.clear();
        self.last_query = None;
    }
    fn expired(&self, symbols: &[String], t: u64, epoch: u64, ttl: u64) -> bool {
        symbols.iter().any(|s| {
            self.latest.get(s).is_some_and(|r| {
                r.epoch == epoch
                    && (t.saturating_sub(r.available) > ttl || t.saturating_sub(r.event) > ttl)
            })
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Frozen {
    pub t: u64,
    pub label_end: u64,
    pub epoch: u64,
    pub run: String,
    pub cut_seq: u64,
    pub baseline: f64,
    pub features: Vec<f32>,
    pub sanitized: Vec<usize>,
    pub row_payload_sha256: String,
    pub prefix_sha256: String,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Sample {
    pub frozen: Frozen,
    pub label: f64,
}
struct Pending {
    frozen: Frozen,
    previous: f64,
    sum_sq: f64,
    count: usize,
}
#[derive(Clone, Copy, Debug)]
struct PricePoint {
    t: u64,
    mid: f64,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct CoverageKey {
    pub run: String,
    pub symbol: String,
    pub channel: String,
    pub generation: u64,
}
#[derive(Clone, Debug, Serialize)]
pub struct CoverageSpan {
    pub epoch: u64,
    pub first: u64,
    pub last: u64,
}
fn is_zero(v: &u64) -> bool {
    *v == 0
}
#[derive(Default, Serialize)]
pub struct Accounting {
    pub rows: u64,
    pub filtered: u64,
    pub infrastructure: u64,
    #[serde(skip_serializing_if = "is_zero")]
    pub depth_anchors: u64,
    pub duplicate_trades: u64,
    pub missing_book_trades: u64,
    pub boundaries: u64,
    pub attempts: usize,
    pub quotes: u64,
    pub trades: u64,
}

pub struct Replay<'a, P: EnginePath> {
    c: &'a Contract,
    bundle: &'a Bundle,
    pub path: P,
    pub epoch: u64,
    pub effective_warmup_ms: u64,
    books: BTreeMap<String, Book>,
    quotes: BTreeMap<String, (Quote, u64, u64)>,
    trades: BTreeMap<(String, u64), (Trade, String)>,
    last_trade: BTreeMap<String, u64>,
    high_trade: BTreeMap<String, u64>,
    pub coverage: BTreeMap<CoverageKey, CoverageSpan>,
    pub context: PriceContext,
    macro_rows: Vec<MacroRow>,
    run: Option<String>,
    last_seq: Option<u64>,
    available: Option<u64>,
    group: Option<u64>,
    last_origin: Option<Origin>,
    // Unidad sellada del RUN en curso para la guarda O6 de la frontera.
    sealed_unit: Option<u64>,
    // Generacion sellada del RUN en curso: la guarda de regresion la
    // mantiene por RUN y el bloque de cambio de RUN la borra.
    sealed_boot_seq: Option<u64>,
    next_sample: u64,
    points: VecDeque<PricePoint>,
    pending: VecDeque<Pending>,
    pub samples: Vec<Sample>,
    pub har_history: super::history::CausalHistory,
    pub frozen: Vec<Frozen>,
    pub accounting: Accounting,
    failed: bool,
    prefix: Sha256,
}
impl<'a, P: EnginePath> Replay<'a, P> {
    pub fn new(
        c: &'a Contract,
        bundle: &'a Bundle,
        mut path: P,
        macro_rows: Vec<MacroRow>,
    ) -> Result<Self> {
        c.validate()?;
        require(
            macro_rows
                .windows(2)
                .all(|w| w[0].available_ms <= w[1].available_ms)
                && macro_rows.iter().all(|r| {
                    r.event_ms <= r.available_ms
                        && r.valid_until_ms >= r.available_ms
                        && r.omni.len() == 54
                        && r.omni.iter().all(|v| v.is_finite())
                }),
            "macro sin linaje/orden/dimension validos",
        )?;
        let effective_warmup_ms = c.parameters.warmup_ms.max(path.minimum_warmup_ms());
        path.reset_epoch(0)?;
        Ok(Self {
            c,
            bundle,
            path,
            epoch: 0,
            effective_warmup_ms,
            books: BTreeMap::new(),
            quotes: BTreeMap::new(),
            trades: BTreeMap::new(),
            last_trade: BTreeMap::new(),
            high_trade: BTreeMap::new(),
            coverage: BTreeMap::new(),
            context: PriceContext::default(),
            macro_rows,
            run: None,
            last_seq: None,
            available: None,
            group: None,
            last_origin: None,
            sealed_unit: None,
            sealed_boot_seq: None,
            next_sample: c.parameters.first_sample_ms,
            points: VecDeque::new(),
            pending: VecDeque::new(),
            samples: Vec::new(),
            har_history: super::history::CausalHistory::new(c.limits.price_points),
            frozen: Vec::new(),
            accounting: Accounting::default(),
            failed: false,
            prefix: Sha256::new(),
        })
    }
    fn boundary(&mut self) -> Result<()> {
        self.epoch = self
            .epoch
            .checked_add(1)
            .ok_or_else(|| bad("epoca desborda"))?;
        self.accounting.boundaries += 1;
        self.books.clear();
        self.last_trade.clear();
        self.quotes.clear();
        self.coverage.clear();
        self.context.clear();
        self.pending.clear();
        self.points.clear();
        self.last_origin = None;
        // La deduplicacion de mercado no se olvida dentro de un RUN.
        self.path.reset_epoch(self.epoch)
    }
    fn cover(&mut self, symbol: &str, channel: &str, generation: u64, t: u64) -> Result<()> {
        let key = CoverageKey {
            run: self
                .run
                .clone()
                .ok_or_else(|| bad("cover sin RUN establecido"))?,
            symbol: symbol.into(),
            channel: channel.into(),
            generation,
        };
        self.coverage
            .entry(key)
            .and_modify(|span| span.last = t)
            .or_insert(CoverageSpan {
                epoch: self.epoch,
                first: t,
                last: t,
            });
        Ok(())
    }
    fn covered(&self, start: u64, end: u64) -> bool {
        ["depth", "aggTrade"].iter().all(|channel| {
            self.coverage.iter().any(|(k, v)| {
                k.symbol == self.c.target
                    && k.channel == *channel
                    && v.epoch == self.epoch
                    && v.first <= start
                    && v.last >= end
            })
        })
    }
    fn first_ready(&self) -> Option<u64> {
        let mut start = 0;
        for channel in ["depth", "aggTrade"] {
            let first = self
                .coverage
                .iter()
                .filter(|(k, v)| {
                    k.symbol == self.c.target && k.channel == channel && v.epoch == self.epoch
                })
                .map(|(_, v)| v.first)
                .min()?;
            start = start.max(first);
        }
        Some(start)
    }
    fn price(&mut self, t: u64, mid: f64) -> Result<()> {
        require(mid.is_finite() && mid > 0.0, "mid no admisible")?;
        for p in &mut self.pending {
            if p.frozen.t < t && t <= p.frozen.label_end {
                let r = (mid - p.previous) / p.previous;
                p.sum_sq += r * r;
                p.previous = mid;
                p.count += 1;
                require(p.sum_sq.is_finite(), "volatilidad futura desborda")?;
            }
        }
        let left = t.saturating_sub(self.c.parameters.horizon_ms);
        while self.points.len() > 1 && self.points.get(1).is_some_and(|p| p.t <= left) {
            self.points.pop_front();
        }
        require(
            self.points.len() < self.c.limits.price_points,
            "presupuesto puntos de precio agotado",
        )?;
        self.points.push_back(PricePoint { t, mid });
        Ok(())
    }
    fn baseline(&self, t: u64) -> Result<Option<f64>> {
        let Some(left) = t.checked_sub(self.c.parameters.horizon_ms) else {
            return Ok(None);
        };
        let Some(anchor) = self.points.iter().rev().find(|p| p.t <= left) else {
            return Ok(None);
        };
        realized(
            self.points.iter().map(|p| (p.t, p.mid)),
            anchor.mid,
            left,
            t,
        )
    }
    fn close_group(&mut self) -> Result<()> {
        let Some(t) = self.group else { return Ok(()) };
        self.path.check()?;
        // Finalizar una etiqueta no cambia el vector ni la admision causal congelados.
        let mut remaining = VecDeque::new();
        while let Some(p) = self.pending.pop_front() {
            if t >= p.frozen.label_end && self.covered(p.frozen.t, p.frozen.label_end) {
                if p.count > 0 {
                    require(
                        self.samples.len() < self.c.limits.samples,
                        "presupuesto muestras agotado",
                    )?;
                    let label = p.sum_sq.sqrt() * 100.0;
                    require(label.is_finite(), "etiqueta no finita")?;
                    self.samples.push(Sample {
                        frozen: p.frozen,
                        label,
                    });
                }
            } else {
                remaining.push_back(p)
            }
        }
        self.pending = remaining;
        if t < self.next_sample
            || t < self.bundle.score_start_ms
            || t > self.bundle.score_end_ms
            || self.accounting.attempts >= self.c.parameters.max_attempts
        {
            return Ok(());
        }
        // Calendario absoluto congelado, independiente del span o del sufijo.
        let steps = ((t - self.next_sample) / self.c.parameters.stride_ms)
            .checked_add(1)
            .ok_or_else(|| bad("calendario desborda"))?;
        self.next_sample = self
            .next_sample
            .checked_add(
                steps
                    .checked_mul(self.c.parameters.stride_ms)
                    .ok_or_else(|| bad("calendario desborda"))?,
            )
            .ok_or_else(|| bad("calendario desborda"))?;
        self.accounting.attempts += 1;
        let Some(start) = self.first_ready() else {
            return Ok(());
        };
        let Some(left) = t.checked_sub(self.c.parameters.horizon_ms) else {
            return Ok(());
        };
        let warm_end = start
            .checked_add(self.effective_warmup_ms)
            .ok_or_else(|| bad("warmup desborda"))?;
        if t < warm_end || !self.covered(left, t) {
            return Ok(());
        }
        let Some((quote, quote_at, _)) = self.quotes.get(&self.c.target) else {
            return Ok(());
        };
        if t - *quote_at > self.c.parameters.quote_ttl_ms {
            return Ok(());
        }
        let anchor = quote.mid();
        for symbol in &self.c.required_context {
            if self
                .context
                .as_of(symbol, t, self.epoch, self.c.parameters.context_ttl_ms)?
                .is_none()
            {
                return Ok(());
            }
        }
        let omni = match macro_asof(&self.macro_rows, t) {
            Ok(v) => v,
            Err(_) => return Ok(()),
        };
        let Some(baseline) = self.baseline(t)? else {
            return Ok(());
        };
        let label_end = t
            .checked_add(self.c.parameters.horizon_ms)
            .ok_or_else(|| bad("horizonte desborda"))?;
        if label_end > self.bundle.score_end_ms {
            return Ok(());
        }
        let (features, sanitized) = self.path.vector(&self.c.target, &omni)?;
        require(
            features.len() == NanoForest::ML_VECTOR_DIM && features.iter().all(|v| v.is_finite()),
            "vector completo invalido",
        )?;
        let origin = self
            .last_origin
            .as_ref()
            .ok_or_else(|| bad("corte causal ausente"))?;
        let frozen = Frozen {
            t,
            label_end,
            epoch: self.epoch,
            run: origin.run.clone(),
            cut_seq: origin.seq,
            baseline,
            features,
            sanitized,
            row_payload_sha256: origin.payload_sha256.clone(),
            prefix_sha256: format!("{:x}", self.prefix.clone().finalize()),
        };
        require(
            self.pending.len() < self.c.limits.pending_labels
                && self.frozen.len() < self.c.limits.samples,
            "presupuesto pendientes/rasgos agotado",
        )?;
        self.frozen.push(frozen.clone());
        self.pending.push_back(Pending {
            frozen,
            previous: anchor,
            sum_sq: 0.0,
            count: 0,
        });
        Ok(())
    }
    pub(crate) fn push(&mut self, atom: Atom) -> Result<()> {
        require(!self.failed, "replay previamente rechazado")?;
        let result = self.push_inner(atom);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn push_inner(&mut self, atom: Atom) -> Result<()> {
        let changed = self.run.as_ref().is_some_and(|r| r != &atom.origin.run);
        if changed {
            self.close_group()?;
            self.boundary()?;
            self.trades.clear();
            self.last_trade.clear();
            self.high_trade.clear();
            self.prefix = Sha256::new();
            self.last_seq = None;
            self.available = None;
            self.group = None;
            self.next_sample = self.c.parameters.first_sample_ms;
            self.sealed_unit = None;
            self.sealed_boot_seq = None;
        }
        self.run = Some(atom.origin.run.clone());
        require(
            self.last_seq.is_none_or(|s| atom.origin.seq > s),
            "secuencia global no creciente",
        )?;
        let a = self
            .available
            .map_or(atom.origin.recv, |old| old.max(atom.origin.recv));
        if self.group.is_some_and(|t| a > t) {
            self.close_group()?;
        }
        if self
            .last_seq
            .is_some_and(|s| s.checked_add(1) != Some(atom.origin.seq))
        {
            self.boundary()?;
        }
        require(
            atom.event_ms.is_none_or(|t| t <= a) && atom.transaction_ms.is_none_or(|t| t <= a),
            "E/T observacional futuro",
        )?;
        // Guarda O6 en la frontera: la unidad sellada del RUN no puede contradecirse.
        if let Some(unit) = atom.origin.clock_unit_ns {
            require(
                self.sealed_unit.is_none_or(|old| old == unit),
                "unidad de reloj contradictoria dentro del RUN",
            )?;
            self.sealed_unit = Some(unit);
        }
        // Guarda de generacion: dentro del RUN el contador de arranques
        // sellado no regresa. El aumento (reinicio del grabador) no esta
        // definido por la regla vigente: exigiria acreditar el reset del
        // mono en la frontera de generacion, y esa regla no existe.
        if let Some(boot) = atom.origin.clock_boot_seq {
            if let Some(old) = self.sealed_boot_seq {
                require(
                    boot >= old,
                    "regresion de generacion de reloj dentro del RUN",
                )?;
                require(
                    boot <= old,
                    "boot_seq de reloj crece dentro del RUN: regla vigente no define el reinicio",
                )?;
            }
            self.sealed_boot_seq = Some(boot);
        }
        // Linaje causal por filas/payload, independiente del hash de un archivo con sufijo distinto.
        // Unidad, zero, nombre canonico y generacion acompanan al mono en el prefix.
        self.prefix.update(serde_json::to_vec(&(
            &atom.origin.run,
            &atom.origin.segment,
            atom.origin.row,
            atom.origin.seq,
            atom.origin.recv,
            atom.origin.mono,
            &atom.origin.clock_unit_ns,
            &atom.origin.clock_zero_ms,
            &atom.origin.clock_name,
            &atom.origin.clock_boot_seq,
            &atom.origin.payload_sha256,
            &atom.event,
        ))?);
        self.available = Some(a);
        self.group = Some(a);
        self.last_seq = Some(atom.origin.seq);
        self.last_origin = Some(atom.origin.clone());
        self.accounting.rows += 1;
        let expired_book = self
            .quotes
            .values()
            .any(|(_, at, _)| a.saturating_sub(*at) > self.c.parameters.quote_ttl_ms);
        let expired_trade = self.coverage.iter().any(|(k, v)| {
            k.channel == "aggTrade"
                && v.epoch == self.epoch
                && a.saturating_sub(v.last) > self.c.parameters.trade_ttl_ms
        });
        if expired_book
            || expired_trade
            || self.context.expired(
                &self.c.required_context,
                a,
                self.epoch,
                self.c.parameters.context_ttl_ms,
            )
        {
            self.boundary()?;
        }
        // Incluso una fila descartada ya participo del reloj y del corte global.
        if matches!(atom.event, Event::Boundary(_)) {
            self.boundary()?;
            return Ok(());
        }
        if !atom.keep {
            self.accounting.filtered += 1;
            return Ok(());
        }
        let Some(symbol) = atom.symbol.clone() else {
            self.accounting.infrastructure += 1;
            return Ok(());
        };
        if matches!(symbol.as_str(), "FTMUSDT" | "WAVESUSDT")
            && !matches!(atom.event, Event::Mark(_) | Event::Clock)
        {
            return Err(bad("FTM/WAVES solo contexto de precio"));
        }
        if self
            .quotes
            .get(&symbol)
            .is_some_and(|(_, at, _)| a - *at > self.c.parameters.quote_ttl_ms)
        {
            self.boundary()?;
        }
        match atom.event {
            Event::Clock => {
                self.accounting.infrastructure += 1;
            }
            Event::Boundary(_) => {
                self.boundary()?;
            }
            Event::DepthAnchor(anchor) => {
                anchor.validate(&atom.origin, &symbol)?;
                self.accounting.depth_anchors += 1;
            }
            Event::Mark(mark) => self.context.observe(
                symbol,
                mark,
                atom.event_ms.ok_or_else(|| bad("mark sin E"))?,
                a,
                atom.origin.seq,
                self.epoch,
            )?,
            Event::BookTicker { quote, .. } => {
                quote.validate()?; /* auditoria: sin llamada al core ni punto de precio */
            }
            Event::Force {
                event_ms,
                trade_ms,
                buy,
                notional,
            } => self
                .path
                .liquidation(&symbol, event_ms, trade_ms, buy, notional)?,
            Event::Depth(delta) => {
                let generation = delta.generation;
                if self
                    .books
                    .get(&symbol)
                    .is_some_and(|b| b.generation.is_some_and(|g| g != generation))
                {
                    self.boundary()?;
                }
                let book = self.books.entry(symbol.clone()).or_insert_with(|| {
                    Book::new(self.c.limits.levels, self.c.limits.pending_depth)
                });
                let outcome = book.delta(delta)?;
                self.book_outcome(&symbol, generation, a, &atom.origin, outcome)?;
            }
            Event::Snapshot(snapshot) => {
                let generation = snapshot.generation;
                if self
                    .books
                    .get(&symbol)
                    .is_some_and(|b| b.generation.is_some_and(|g| g != generation))
                {
                    self.boundary()?;
                }
                let book = self.books.entry(symbol.clone()).or_insert_with(|| {
                    Book::new(self.c.limits.levels, self.c.limits.pending_depth)
                });
                let outcome = book.snapshot(snapshot)?;
                self.book_outcome(&symbol, generation, a, &atom.origin, outcome)?;
            }
            Event::Trade(trade) => {
                let key = (symbol.clone(), trade.id);
                if let Some((old, payload)) = self.trades.get(&key) {
                    require(
                        old == &trade && payload == &atom.origin.payload_sha256,
                        "identidad aggTrade con contenido discrepante",
                    )?;
                    self.accounting.duplicate_trades += 1;
                    return Ok(());
                }
                require(
                    self.trades.len() < self.c.limits.dedup,
                    "presupuesto deduplicacion agotado; no suponer igualdad",
                )?;
                require(
                    self.high_trade
                        .get(&symbol)
                        .is_none_or(|old| trade.id > *old),
                    "ID antiguo sin igualdad demostrada",
                )?;
                if let Some(old) = self.last_trade.get(&symbol) {
                    require(
                        trade.id > *old,
                        "ID aggTrade antiguo sin prueba de igualdad",
                    )?;
                    if old.checked_add(1) != Some(trade.id) {
                        self.boundary()?;
                    }
                }
                self.last_trade.insert(symbol.clone(), trade.id);
                self.high_trade.insert(symbol.clone(), trade.id);
                self.trades
                    .insert(key, (trade.clone(), atom.origin.payload_sha256.clone()));
                let Some((quote, at, generation)) = self.quotes.get(&symbol).cloned() else {
                    self.accounting.missing_book_trades += 1;
                    self.boundary()?;
                    return Ok(());
                };
                require(
                    a >= at && a - at <= self.c.parameters.quote_ttl_ms,
                    "trade sin libro as-of vigente",
                )?;
                let call = TraceCall {
                    symbol: symbol.clone(),
                    epoch: self.epoch,
                    available_ms: a,
                    ingest_seq: atom.origin.seq,
                    quote,
                    current_price: trade.price,
                    trade_qty: trade.quantity,
                    is_trade: true,
                    maker: trade.maker,
                };
                call.validate()?;
                let omni = macro_asof(&self.macro_rows, a)?;
                self.path.call(&call, &omni)?;
                self.accounting.trades += 1;
                self.cover(&symbol, "aggTrade", generation, a)?;
            }
        }
        Ok(())
    }
    fn book_outcome(
        &mut self,
        symbol: &str,
        generation: u64,
        t: u64,
        origin: &Origin,
        outcome: BookUpdate,
    ) -> Result<()> {
        match outcome {
            BookUpdate::Waiting => Ok(()),
            BookUpdate::Boundary => self.boundary(),
            BookUpdate::Ready(quote) => {
                quote.validate()?;
                let omni = macro_asof(&self.macro_rows, t)?;
                let call = TraceCall {
                    symbol: symbol.into(),
                    epoch: self.epoch,
                    available_ms: t,
                    ingest_seq: origin.seq,
                    current_price: quote.mid(),
                    quote: quote.clone(),
                    trade_qty: 0.0,
                    is_trade: false,
                    maker: false,
                };
                call.validate()?;
                self.path.call(&call, &omni)?;
                self.quotes
                    .insert(symbol.into(), (quote.clone(), t, generation));
                self.cover(symbol, "depth", generation, t)?;
                self.accounting.quotes += 1;
                if symbol == self.c.target {
                    self.price(t, quote.mid())?;
                    // Misma admision, orden y mid que etiquetas/persistencia.
                    self.har_history.record(super::history::PriceMark {
                        available_ms: t,
                        mid: quote.mid(),
                        symbol: symbol.into(),
                        run: origin.run.clone(),
                        epoch: self.epoch,
                        generation,
                        segment: origin.segment.clone(),
                        tgll_sha256: origin.tgll_sha256.clone(),
                        row: origin.row,
                        ingest_seq: origin.seq,
                        payload_sha256: origin.payload_sha256.clone(),
                    });
                }
                Ok(())
            }
        }
    }
    pub fn finish(&mut self) -> Result<()> {
        require(!self.failed, "replay fallido no puede sellar muestras")?;
        self.close_group()?;
        self.pending.clear();
        self.path.check()
    }
    #[cfg(test)]
    pub(super) fn prefix_sha256_for_test(&self) -> String {
        format!("{:x}", self.prefix.clone().finalize())
    }

    pub fn cursor(&self) -> Option<(u64, u64)> {
        self.available.zip(self.last_seq)
    }
}

pub(crate) fn realized(
    points: impl Iterator<Item = (u64, f64)>,
    anchor: f64,
    start: u64,
    end: u64,
) -> Result<Option<f64>> {
    require(
        end > start && anchor.is_finite() && anchor > 0.0,
        "ventana/ancla invalida",
    )?;
    let (mut previous, mut sum, mut count, mut last) = (anchor, 0.0, 0usize, None);
    for (t, mid) in points {
        require(last.is_none_or(|old| t >= old), "serie desordenada")?;
        last = Some(t);
        if start < t && t <= end {
            require(mid.is_finite() && mid > 0.0, "mid invalido")?;
            let r = (mid - previous) / previous;
            sum += r * r;
            previous = mid;
            count += 1;
        }
    }
    let value: f64 = sum.sqrt() * 100.0;
    require(value.is_finite(), "volatilidad no finita")?;
    Ok((count > 0).then_some(value))
}

pub fn purge_and_holdout(
    train: &mut Vec<Sample>,
    selection: &[Sample],
    test: &[Sample],
) -> Result<()> {
    let first = selection
        .first()
        .ok_or_else(|| bad("seleccion sin muestras"))?
        .frozen
        .t;
    train.retain(|s| s.frozen.label_end < first);
    let end = selection
        .iter()
        .map(|s| s.frozen.label_end)
        .max()
        .ok_or_else(|| bad("seleccion sin muestras"))?;
    require(
        test.first().is_some_and(|s| s.frozen.t > end),
        "test no posterior al fin informacional de seleccion",
    )
}
