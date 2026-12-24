use super::{
    Result, bad,
    book::{Delta, Quote, Snapshot},
    contract::{Artifact, Bundle, Contract, ObservedVersion, Source, digest},
    require, tgll,
};
use serde::{Deserialize, Serialize, de::IgnoredAny};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::{File, OpenOptions},
    io::{BufReader, Read, Write},
    path::Path,
};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct Origin {
    pub run: String,
    pub segment: String,
    pub tgll_sha256: String,
    pub row: u64,
    pub seq: u64,
    pub recv: u64,
    pub mono: u64,
    pub capture_seq: u64,
    pub route: String,
    pub stream: Option<String>,
    pub shard: Option<u64>,
    pub connection: u64,
    pub payload_sha256: String,
    // Transporte del sello de reloj a la frontera Replay: None = legado N/D,
    // serializado como null, nunca 0.
    pub clock_unit_ns: Option<u64>,
    pub clock_zero_ms: Option<u64>,
    pub clock_name: Option<String>,
    pub clock_boot_seq: Option<u64>,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct Trade {
    pub id: u64,
    pub price: f64,
    pub quantity: f64,
    pub maker: bool,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct Mark {
    pub price: f64,
    pub funding: Option<f64>,
    pub next_funding: Option<u64>,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DepthAnchorSnapshot {
    pub seq: u64,
    #[serde(rename = "L")]
    pub last_update_id: u64,
    pub recv_mono_ns: u64,
    pub request_mono_ns: u64,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DepthAnchorFrame {
    pub seq: u64,
    pub connection: u64,
    pub recv_mono_ns: u64,
    #[serde(rename = "U")]
    pub first: u64,
    #[serde(rename = "u")]
    pub last: u64,
    #[serde(rename = "pu")]
    pub previous: u64,
}
impl DepthAnchorFrame {
    fn validate(&self, witness_mono_ns: u64, capture_seq: u64) -> Result<()> {
        require(
            self.seq > 0 && self.seq < capture_seq,
            "depth_anchor seq de frame fuera de rango",
        )?;
        require(
            self.first <= self.last && self.previous < self.last,
            "depth_anchor intervalo U/u/pu invalido",
        )?;
        require(
            self.recv_mono_ns <= witness_mono_ns,
            "depth_anchor marca monotona posterior al testigo",
        )
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DepthAnchorWait {
    pub resultado: String,
    pub frente: DepthAnchorFrame,
    pub observada_mono_ns: u64,
    pub observada_utc_ms: u64,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DepthAnchorEvidence {
    pub snapshot: DepthAnchorSnapshot,
    pub apertura: DepthAnchorFrame,
    pub depth_gap_seq: Option<u64>,
    pub encaje: DepthAnchorFrame,
    pub frente: DepthAnchorFrame,
    pub espera: Option<DepthAnchorWait>,
    pub hueco_pendiente: bool,
    pub cota_sucesores: u64,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct DepthAnchor {
    pub witness_schema: u64,
    pub run_id: String,
    pub shard: u64,
    pub symbol: String,
    pub generation: u64,
    pub raw_line_sha256: String,
    pub evidence: DepthAnchorEvidence,
}
impl DepthAnchor {
    pub(crate) fn validate(&self, origin: &Origin, symbol: &str) -> Result<()> {
        require(
            self.witness_schema == 1,
            "witness_schema de depth_anchor no soportado",
        )?;
        require(
            origin.route == "public"
                && origin.stream.is_none()
                && origin.connection == 0
                && origin.shard == Some(self.shard),
            "depth_anchor fuera de ambito public/shard/connection",
        )?;
        require(
            !self.run_id.is_empty() && self.run_id == origin.run,
            "depth_anchor de instancia/RUN ajeno",
        )?;
        require(
            !self.symbol.is_empty() && self.symbol == symbol,
            "depth_anchor simbolo inconsistente",
        )?;
        require(self.generation > 0, "depth_anchor con generacion cero")?;
        require(
            origin.seq > 0 && origin.capture_seq > 0,
            "depth_anchor sin ordinal positivo",
        )?;
        require(
            self.raw_line_sha256.len() == 64
                && self
                    .raw_line_sha256
                    .bytes()
                    .all(|x| x.is_ascii_hexdigit() && !x.is_ascii_uppercase()),
            "depth_anchor huella de linea invalida",
        )?;
        let ev = &self.evidence;
        require(!ev.hueco_pendiente, "depth_anchor con hueco pendiente")?;
        require(ev.cota_sucesores > 0, "depth_anchor sin cota de sucesores")?;
        require(
            ev.snapshot.seq > 0
                && ev.snapshot.request_mono_ns <= ev.snapshot.recv_mono_ns
                && ev.snapshot.recv_mono_ns <= origin.mono,
            "depth_anchor snapshot/reloj monotono invalido",
        )?;
        ev.apertura.validate(origin.mono, origin.capture_seq)?;
        ev.encaje.validate(origin.mono, origin.capture_seq)?;
        ev.frente.validate(origin.mono, origin.capture_seq)?;
        require(
            ev.apertura.recv_mono_ns < ev.snapshot.recv_mono_ns,
            "depth_anchor snapshot no posterior a apertura",
        )?;
        require(
            ev.encaje.first <= ev.snapshot.last_update_id
                && ev.snapshot.last_update_id <= ev.encaje.last,
            "depth_anchor L fuera de encaje",
        )?;
        require(
            ev.apertura.seq <= ev.encaje.seq
                && ev.encaje.seq <= ev.frente.seq
                && ev.apertura.last <= ev.encaje.last
                && ev.encaje.last <= ev.frente.last
                && (ev.apertura.seq != ev.encaje.seq || ev.apertura == ev.encaje)
                && (ev.encaje.seq != ev.frente.seq || ev.encaje == ev.frente)
                && (ev.apertura.seq == ev.encaje.seq || ev.apertura.last < ev.encaje.last)
                && (ev.encaje.seq == ev.frente.seq || ev.encaje.last < ev.frente.last),
            "depth_anchor orden de frames inconsistente",
        )?;
        match (self.generation, ev.depth_gap_seq) {
            (1, None) => {}
            (g, Some(gap_seq)) if g > 1 && gap_seq > 0 && gap_seq < ev.apertura.seq => {}
            _ => {
                return Err(bad(
                    "depth_anchor depth_gap_seq inconsistente con generacion",
                ));
            }
        }
        if let Some(wait) = &ev.espera {
            require(
                wait.resultado == "adelantada_sin_hueco",
                "depth_anchor resultado de espera invalido",
            )?;
            wait.frente.validate(origin.mono, origin.capture_seq)?;
            require(
                ev.apertura.seq <= wait.frente.seq
                    && wait.frente.seq < ev.encaje.seq
                    && (ev.apertura.seq != wait.frente.seq || ev.apertura == wait.frente)
                    && (ev.apertura.seq == wait.frente.seq || ev.apertura.last < wait.frente.last)
                    && wait.frente.last < ev.snapshot.last_update_id,
                "depth_anchor frente de espera inconsistente",
            )?;
            require(
                ev.snapshot.recv_mono_ns <= wait.observada_mono_ns
                    && wait.observada_mono_ns <= origin.mono,
                "depth_anchor reloj monotono de espera invalido",
            )?;
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[allow(clippy::large_enum_variant)] // casi todos los eventos son libros; una caja añadiría una reserva por fila
pub(crate) enum Event {
    Clock,
    Boundary(String),
    DepthAnchor(DepthAnchor),
    BookTicker {
        quote: Quote,
        id: u64,
    },
    Depth(Delta),
    Snapshot(Snapshot),
    Trade(Trade),
    Mark(Mark),
    Force {
        event_ms: u64,
        trade_ms: u64,
        buy: bool,
        notional: f64,
    },
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct Atom {
    pub origin: Origin,
    pub symbol: Option<String>,
    pub event_ms: Option<u64>,
    pub transaction_ms: Option<u64>,
    pub keep: bool,
    pub event: Event,
}

fn u(v: &Value, k: &str) -> Result<u64> {
    v[k].as_u64().ok_or_else(|| bad(&format!("AUSENTE: {k}")))
}
fn s<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v[k].as_str().ok_or_else(|| bad(&format!("AUSENTE: {k}")))
}
fn n(v: &Value, k: &str) -> Result<f64> {
    let x: f64 = s(v, k)?.parse().map_err(|_| bad("decimal invalido"))?;
    require(x.is_finite(), "numero no finito")?;
    Ok(x)
}
fn levels(v: &Value, k: &str, max: usize) -> Result<Vec<(String, String)>> {
    let a = v[k].as_array().ok_or_else(|| bad("niveles ausentes"))?;
    require(a.len() <= max, "limite niveles de payload")?;
    a.iter()
        .map(|p| {
            let a = p.as_array().ok_or_else(|| bad("nivel invalido"))?;
            require(a.len() == 2, "nivel sin precio/cantidad")?;
            Ok((
                a[0].as_str()
                    .ok_or_else(|| bad("precio decimal ausente"))?
                    .into(),
                a[1].as_str()
                    .ok_or_else(|| bad("cantidad decimal ausente"))?
                    .into(),
            ))
        })
        .collect()
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    run: String,
    segment: String,
    hour_ms: u64,
    decision: String,
    allowed: Value,
    excluded: Value,
    auxiliaries: Value,
    published_hours: Artifact,
    published_record: usize,
    published_record_sha256: String,
}
impl Selection {
    fn verify_published(&self, c: &Contract) -> Result<()> {
        let published: Value =
            serde_json::from_slice(&self.published_hours.read(c.limits.manifest_bytes)?)?;
        let rows = published
            .as_array()
            .or_else(|| published["horas"].as_array())
            .ok_or_else(|| bad("esquema de horas publicado no soportado"))?;
        let row = rows
            .get(self.published_record)
            .ok_or_else(|| bad("registro de horas AUSENTE"))?;
        require(
            format!("{:x}", Sha256::digest(serde_json::to_vec(row)?))
                == self.published_record_sha256,
            "hash de registro publicado discrepante",
        )?;
        require(
            row["run"] == self.run
                && row["segment"] == self.segment
                && row["hour_ms"].as_u64() == Some(self.hour_ms)
                && row["decision"] == self.decision,
            "identidad/decision distinta del registro de horas",
        )?;
        require(
            symbols(&row["allowed"])? == symbols(&self.allowed)?
                && symbols(&row["excluded"])? == symbols(&self.excluded)?
                && symbols(&row["auxiliaries"])? == symbols(&self.auxiliaries)?,
            "vallas distintas del registro publicado",
        )
    }
}

struct BoundedRecord {
    bytes: Vec<u8>,
    limit: usize,
}
impl Write for BoundedRecord {
    fn write(&mut self, bytes: &[u8]) -> Result<usize> {
        let end = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| bad("registro desborda"))?;
        require(
            end <= self.limit,
            "registro excede presupuesto antes de reservar",
        )?;
        self.bytes
            .try_reserve(bytes.len())
            .map_err(|_| bad("sin memoria para registro presupuestado"))?;
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

fn verify_envelope_scope(line: &[u8], run: &Value) -> Result<()> {
    let row: Value = serde_json::from_slice(line)?;
    if row["kind"] == "depth_anchor" {
        require(row["route"] == "public", "depth_anchor fuera de public")?;
    }
    if row["route"] == "rest" {
        return require(row["shard"].is_null(), "REST con shard no nulo");
    }
    let shard = u(&row, "shard")?;
    let shards = run["shards"]
        .as_array()
        .ok_or_else(|| bad("RUN sin shards"))?;
    let matches: Vec<_> = shards
        .iter()
        .filter(|s| s["shard"].as_u64() == Some(shard) && s["route"] == row["route"])
        .collect();
    require(matches.len() == 1, "shard/ruta no declarado en RUN")?;
    if (row["kind"] == "frame" && row["stream"] != "!forceOrder@arr")
        || row["kind"] == "depth_anchor"
    {
        let symbol = s(&row, "symbol")?;
        require(
            matches[0]["symbols"]
                .as_array()
                .is_some_and(|symbols| symbols.iter().any(|s| s.as_str() == Some(symbol))),
            "simbolo fuera del shard RUN",
        )?;
    }
    Ok(())
}
fn symbols(v: &Value) -> Result<BTreeSet<String>> {
    if v.as_object().is_some_and(|o| o.is_empty()) {
        return Ok(BTreeSet::new());
    }
    let a = v
        .as_array()
        .ok_or_else(|| bad("lista de seleccion invalida"))?;
    a.iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| bad("simbolo de seleccion invalido"))
        })
        .collect()
}

fn parse_row(
    line: &[u8],
    source: &Source,
    row: u64,
    c: &Contract,
    version: ObservedVersion,
    selection: &Selection,
) -> Result<Atom> {
    let envelope: Value = serde_json::from_slice(line)?;
    let kind = s(&envelope, "kind")?;
    require(
        version == ObservedVersion::V2 || kind != "depth_anchor",
        "depth_anchor requiere contrato observed-events-v2",
    )?;
    let route = s(&envelope, "route")?;
    require(
        matches!(route, "public" | "market" | "rest"),
        "ruta desconocida",
    )?;
    let payload_text = envelope["payload"].as_str();
    let payload: Value = match payload_text {
        Some(text) => serde_json::from_str(text)?,
        None => Value::Null,
    };
    let data = payload.get("data").unwrap_or(&payload);
    let mut symbol = envelope["symbol"].as_str().map(str::to_owned);
    let stream = envelope["stream"].as_str().map(str::to_owned);
    let mut event_ms = None;
    let mut transaction_ms = None;
    let event = if kind == "frame" {
        let stream_name = stream.as_deref().ok_or_else(|| bad("frame sin stream"))?;
        if let Some(wrapped) = payload["stream"].as_str() {
            require(wrapped == stream_name, "stream del payload discrepa")?;
        }
        event_ms = Some(u(data, "E")?);
        match s(data, "e")? {
            "depthUpdate" => {
                require(route == "public", "depth fuera de public")?;
                let sym = s(data, "s")?;
                require(
                    symbol.as_deref() == Some(sym)
                        && stream_name == format!("{}@depth@100ms", sym.to_ascii_lowercase()),
                    "depth simbolo/stream discrepante",
                )?;
                transaction_ms = Some(u(data, "T")?);
                Event::Depth(Delta {
                    generation: u(&envelope, "depth_generation")?,
                    first: u(data, "U")?,
                    last: u(data, "u")?,
                    previous: u(data, "pu")?,
                    bids: levels(data, "b", c.limits.levels)?,
                    asks: levels(data, "a", c.limits.levels)?,
                })
            }
            "bookTicker" => {
                require(route == "public", "bookTicker fuera de public")?;
                let sym = s(data, "s")?;
                require(
                    symbol.as_deref() == Some(sym)
                        && stream_name == format!("{}@bookTicker", sym.to_ascii_lowercase()),
                    "book simbolo/stream discrepante",
                )?;
                transaction_ms = Some(u(data, "T")?);
                let quote = Quote {
                    bid: n(data, "b")?,
                    ask: n(data, "a")?,
                    bid_qty: n(data, "B")?,
                    ask_qty: n(data, "A")?,
                };
                quote.validate()?;
                Event::BookTicker {
                    quote,
                    id: u(data, "u")?,
                }
            }
            "aggTrade" => {
                require(route == "market", "aggTrade fuera de market")?;
                let sym = s(data, "s")?;
                require(
                    symbol.as_deref() == Some(sym)
                        && stream_name == format!("{}@aggTrade", sym.to_ascii_lowercase()),
                    "aggTrade simbolo/stream discrepante",
                )?;
                transaction_ms = Some(u(data, "T")?);
                let price = n(data, "p")?;
                let quantity = n(data, "q")?;
                require(
                    price > 0.0 && quantity > 0.0 && (price * quantity).is_finite(),
                    "trade invalido",
                )?;
                Event::Trade(Trade {
                    id: u(data, "a")?,
                    price,
                    quantity,
                    maker: data["m"]
                        .as_bool()
                        .ok_or_else(|| bad("lado maker AUSENTE"))?,
                })
            }
            "markPriceUpdate" => {
                require(route == "market", "mark fuera de market")?;
                let sym = s(data, "s")?;
                require(
                    symbol.as_deref() == Some(sym)
                        && stream_name == format!("{}@markPrice@1s", sym.to_ascii_lowercase()),
                    "mark simbolo/stream discrepante",
                )?;
                let price = n(data, "p")?;
                require(price > 0.0, "mark invalido")?;
                // T es proximo funding, no transaccion ni disponibilidad.
                Event::Mark(Mark {
                    price,
                    funding: if data.get("r").is_some() {
                        Some(n(data, "r")?)
                    } else {
                        None
                    },
                    next_funding: data.get("T").map(|_| u(data, "T")).transpose()?,
                })
            }
            "forceOrder" => {
                require(
                    route == "market" && stream_name == "!forceOrder@arr",
                    "forceOrder ruta/stream discrepante",
                )?;
                let order = &data["o"];
                let sym = s(order, "s")?;
                symbol = Some(sym.into());
                let t = u(order, "T")?;
                transaction_ms = Some(t);
                let side = s(order, "S")?;
                require(matches!(side, "BUY" | "SELL"), "lado forceOrder invalido")?;
                let quantity = n(order, "z")?;
                let price = n(order, "ap")?;
                let notional = quantity * price;
                let event_ms = event_ms.ok_or_else(|| bad("forceOrder sin E"))?;
                require(
                    quantity >= 0.0 && price > 0.0 && notional.is_finite() && t <= event_ms,
                    "unidades forceOrder invalidas",
                )?;
                Event::Force {
                    event_ms,
                    trade_ms: t,
                    buy: side == "BUY",
                    notional,
                }
            }
            _ => return Err(bad("clase de mercado desconocida")),
        }
    } else if kind == "snapshot" {
        require(
            route == "rest" && envelope["http_status"].as_u64() == Some(200),
            "snapshot REST no valido",
        )?;
        let last = u(data, "lastUpdateId")?;
        // Conservar los relojes del cuerpo cuando existen; la disponibilidad
        // del snapshot sigue siendo la respuesta REST observada, nunca su T.
        event_ms = data.get("E").map(|_| u(data, "E")).transpose()?;
        transaction_ms = data.get("T").map(|_| u(data, "T")).transpose()?;
        require(
            envelope["last_update_id"].as_u64() == Some(last),
            "snapshot IDs discrepantes",
        )?;
        require(
            u(&envelope, "request_utc_ms")? <= u(&envelope, "recv_utc_ms")?,
            "snapshot respuesta anterior a solicitud",
        )?;
        Event::Snapshot(Snapshot {
            generation: u(&envelope, "depth_generation")?,
            last,
            bids: levels(data, "bids", c.limits.levels)?,
            asks: levels(data, "asks", c.limits.levels)?,
        })
    } else if kind == "depth_anchor" {
        require(route == "public", "depth_anchor fuera de public")?;
        require(
            envelope.get("stream").is_none_or(Value::is_null),
            "depth_anchor no admite stream",
        )?;
        let shard = u(&envelope, "shard")?;
        let anchor_symbol = symbol
            .as_deref()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| bad("depth_anchor sin simbolo"))?;
        let run_id = s(&envelope, "run_id")?;
        let witness_schema = u(&envelope, "witness_schema")?;
        let generation = u(&envelope, "depth_generation")?;
        let raw_payload = payload_text.ok_or_else(|| bad("depth_anchor sin payload textual"))?;
        let payload_obj = payload
            .as_object()
            .ok_or_else(|| bad("depth_anchor payload no es objeto JSON"))?;
        require(
            payload_obj.contains_key("depth_gap_seq") && payload_obj.contains_key("espera"),
            "depth_anchor payload sin claves opcionales explicitas",
        )?;
        let evidence: DepthAnchorEvidence = serde_json::from_str(raw_payload)
            .map_err(|e| bad(&format!("depth_anchor payload invalido: {e}")))?;
        Event::DepthAnchor(DepthAnchor {
            witness_schema,
            run_id: run_id.into(),
            shard,
            symbol: anchor_symbol.into(),
            generation,
            raw_line_sha256: format!("{:x}", Sha256::digest(line)),
            evidence,
        })
    } else if matches!(
        kind,
        "depth_gap"
            | "book_gap"
            | "agg_gap"
            | "stall"
            | "stall_end"
            | "snapshot_error"
            | "agg_fill"
            | "agg_fill_error"
            | "disconnect"
            | "connected"
            | "error"
            | "socket_gap"
            | "socket_close"
            | "socket_open"
            | "rest_429"
            | "rest_ban"
            | "rest_ban_inherited"
    ) {
        Event::Boundary(kind.into())
    } else {
        require(
            matches!(
                kind,
                "heartbeat"
                    | "exchange_info"
                    | "rotation_open"
                    | "rotation_promote"
                    | "rotation_start"
                    | "rotation_hold"
                    | "rotation_retire"
            ) && c.infrastructure_kinds.iter().any(|k| k == kind),
            "infraestructura desconocida; no ignorar",
        )?;
        Event::Clock
    };
    let allowed = symbols(&selection.allowed)?;
    let excluded = symbols(&selection.excluded)?;
    let aux = symbols(&selection.auxiliaries)?;
    let keep = match &symbol {
        Some(sym) => {
            let admitted = allowed.contains(sym) && !excluded.contains(sym);
            require(
                !admitted || c.universe.contains(sym) || c.required_context.contains(sym),
                "simbolo admitido fuera de universo",
            )?;
            admitted && (!matches!(event, Event::Force { .. }) || aux.contains("!FORCEORDER"))
        }
        None => matches!(event, Event::Clock | Event::Boundary(_)),
    };
    let origin = Origin {
        run: source.run.clone(),
        segment: source.segment.clone(),
        tgll_sha256: source.tgll.sha256.clone(),
        row,
        seq: u(&envelope, "ingest_seq")?,
        recv: u(&envelope, "recv_utc_ms")?,
        mono: u(&envelope, "recv_mono_ns")?,
        capture_seq: u(&envelope, "seq")?,
        route: route.into(),
        stream,
        shard: envelope["shard"].as_u64(),
        connection: u(&envelope, "connection")?,
        payload_sha256: format!(
            "{:x}",
            Sha256::digest(payload_text.map_or(line, |p| p.as_bytes()))
        ),
        clock_unit_ns: None,
        clock_zero_ms: None,
        clock_name: None,
        clock_boot_seq: None,
    };
    if let Event::DepthAnchor(anchor) = &event {
        let sym = symbol
            .as_deref()
            .ok_or_else(|| bad("depth_anchor sin simbolo"))?;
        anchor.validate(&origin, sym)?;
    }
    Ok(Atom {
        origin,
        symbol,
        event_ms,
        transaction_ms,
        keep,
        event,
    })
}

struct SealedSource {
    artifact: Artifact,
    run: String,
}
pub struct SealedBundle {
    sources: Vec<SealedSource>,
    pub bundle: Bundle,
}

// Sello de reloj CLOCK-<run_id>.json: unidad, origen y generacion de
// recv_mono_ns ancladas por clock_manifest_sha256 en el recibo del segmento.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClockUnit {
    name: String,
    unit_ns: u64,
    zero: String,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClockGeneration {
    run_id: String,
    boot_seq: u64,
    started_utc_ms: u64,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClockOrigin {
    tool: String,
    origen: String,
    derivacion: String,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClockExpected {
    formula: String,
    tolerance_ns: u64,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ClockSeal {
    clock_schema: u64,
    field: String,
    family: String,
    kind: String,
    unit: ClockUnit,
    generation: ClockGeneration,
    origin: ClockOrigin,
    expected: ClockExpected,
}
impl ClockSeal {
    // Vale porque read_clock_seal ya rechazo unit_ns fuera del grid decimal.
    fn factor(&self) -> u64 {
        1_000_000 / self.unit.unit_ns
    }
}

// O1 anclaje, O3 contrato de unidad y O2 identidad del descriptor de reloj.
// None = legado sin clock_manifest_sha256: la unidad del mono queda N/D.
fn read_clock_seal(source: &Source, run: &Value, c: &Contract) -> Result<Option<ClockSeal>> {
    let receipt: Value = serde_json::from_slice(&source.receipt.read(c.limits.manifest_bytes)?)?;
    let anchored = match receipt.get("clock_manifest_sha256") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| bad("clock_manifest_sha256 no es texto"))?,
        ),
    };
    let artifact = match source.clock.as_ref() {
        Some(artifact) => artifact,
        None => {
            require(
                anchored.is_none(),
                "sello de reloj incoherente: ancla sin artefacto en el bundle",
            )?;
            return Ok(None);
        }
    };
    let anchored = anchored
        .ok_or_else(|| bad("sello de reloj incoherente: artefacto sin ancla en el recibo"))?;
    let root = source
        .tgll
        .path
        .parent()
        .ok_or_else(|| bad("fuente sin directorio RUN"))?
        .canonicalize()?;
    require(
        root.file_name().and_then(|s| s.to_str()) == Some(source.run.as_str()),
        "fuente en otro RUN",
    )?;
    require(
        artifact
            .path
            .parent()
            .ok_or_else(|| bad("artefacto de reloj sin RUN"))?
            .canonicalize()?
            == root,
        "artefacto de reloj fuera del directorio RUN",
    )?;
    require(
        artifact.path.file_name().and_then(|s| s.to_str())
            == Some(format!("CLOCK-{}.json", source.run).as_str()),
        "nombre de artefacto de reloj discrepante",
    )?;
    artifact.verify()?;
    require(
        artifact.sha256 == anchored,
        "sha256 del descriptor de reloj != clock_manifest_sha256",
    )?;
    let seal: ClockSeal = serde_json::from_slice(&artifact.read(c.limits.manifest_bytes)?)
        .map_err(|e| bad(&format!("descriptor de reloj invalido: {e}")))?;
    require(seal.clock_schema == 1, "clock_schema de reloj no soportado")?;
    require(
        seal.field == "recv_mono_ns" && seal.family == "monotonic" && seal.kind == "derivado",
        "campo/familia/clase de reloj no admitidos",
    )?;
    let (name, factor) = match seal.unit.unit_ns {
        1 => ("ns-relativo-run", 1_000_000u64),
        1_000 => ("us-relativo-run", 1_000u64),
        1_000_000 => ("ms-relativo-run", 1u64),
        _ => return Err(bad("unit_ns de reloj fuera del grid decimal {ms,us,ns}")),
    };
    require(
        seal.unit.name == name,
        "nombre de unidad de reloj no canonico",
    )?;
    require(
        seal.unit.zero == "started_utc_ms",
        "zero de reloj no soportado",
    )?;
    require(
        seal.expected.formula == format!("(recv_utc_ms - started_utc_ms) * {factor}"),
        "formula de reloj distinta de la canonica de unit_ns",
    )?;
    require(
        seal.generation.run_id == source.run,
        "generacion de reloj ajena: run_id != RUN del fuente",
    )?;
    require(
        seal.generation.started_utc_ms == u(run, "started_utc_ms")?,
        "started_utc_ms de reloj != RUN.started_utc_ms",
    )?;
    require(seal.generation.boot_seq >= 1, "boot_seq de reloj invalida")?;
    require(
        run["tool"] == seal.origin.tool.as_str()
            && run["origen"] == seal.origin.origen.as_str()
            && run["derivacion_fixture"] == seal.origin.derivacion.as_str(),
        "origen de reloj ajeno: tool/origen/derivacion != RUN",
    )?;
    Ok(Some(seal))
}

// O4 formula por fila y O5 monotonicidad dentro de la generacion sellada.
// Con None (legado) la guarda no opiniona: la unidad del mono queda N/D.
fn verify_clock_row(
    seal: Option<&ClockSeal>,
    prev: &mut Option<u64>,
    recv: u64,
    mono: u64,
) -> Result<()> {
    let Some(seal) = seal else {
        return Ok(());
    };
    let expected = (recv as i128 - seal.generation.started_utc_ms as i128) * seal.factor() as i128;
    let delta = (mono as i128 - expected).abs();
    require(
        delta <= seal.expected.tolerance_ns as i128,
        "recv_mono_ns discrepa de la formula sellada",
    )?;
    if let Some(old) = *prev {
        require(mono >= old, "recv_mono_ns decrece sin boot_seq nueva")?;
    }
    *prev = Some(mono);
    Ok(())
}

fn source_receipt(source: &Source, report: &tgll::Report, c: &Contract) -> Result<()> {
    source.run_manifest.verify()?;
    let root = source
        .tgll
        .path
        .parent()
        .ok_or_else(|| bad("fuente sin directorio RUN"))?
        .canonicalize()?;
    require(
        root.file_name().and_then(|s| s.to_str()) == Some(source.run.as_str()),
        "fuente en otro RUN",
    )?;
    for artifact in [
        &source.tgll,
        &source.manifest,
        &source.receipt,
        &source.run_manifest,
    ] {
        require(
            artifact
                .path
                .parent()
                .ok_or_else(|| bad("artefacto sin RUN"))?
                .canonicalize()?
                == root,
            "artefactos de RUN distintos",
        )?;
    }
    require(
        source.tgll.path.file_name().and_then(|s| s.to_str())
            == Some(format!("{}.tgll", source.segment).as_str())
            && source.manifest.path.file_name().and_then(|s| s.to_str())
                == Some(format!("{}.manifest.json", source.segment).as_str())
            && source.receipt.path.file_name().and_then(|s| s.to_str())
                == Some(format!("{}.recode.json", source.segment).as_str())
            && source
                .run_manifest
                .path
                .file_name()
                .and_then(|s| s.to_str())
                == Some("RUN.json"),
        "nombre/segmento de fuente discrepante",
    )?;
    let run: Value = serde_json::from_slice(&source.run_manifest.read(c.limits.manifest_bytes)?)?;
    require(
        run["tool"] == "captura_v2" && run["schema"] == 2,
        "identidad de capturador RUN desconocida",
    )?;
    let receipt: Value = serde_json::from_slice(&source.receipt.read(c.limits.manifest_bytes)?)?;
    let manifest: Value = serde_json::from_slice(&source.manifest.read(c.limits.manifest_bytes)?)?;
    require(
        receipt["format"] == "TGLL0001" && receipt["identical"] == true,
        "recibo sin identidad TGLL",
    )?;
    let file = source
        .tgll
        .path
        .file_name()
        .and_then(|p| p.to_str())
        .ok_or_else(|| bad("nombre fuente invalido"))?;
    require(
        receipt["file"] == file
            && receipt["sha256"] == source.tgll.sha256
            && receipt["bytes"] == source.tgll.bytes
            && receipt["utc_hour_ms"] == source.hour_ms,
        "recibo de otro segmento/hora/unidad",
    )?;
    require(
        receipt["raw_jsonl_sha256"] == source.raw_sha256
            && receipt["raw_jsonl_bytes"] == source.raw_bytes
            && receipt["rows"] == source.rows
            && receipt["decoded_sha256"] == source.raw_sha256
            && receipt["decoded_bytes"] == source.raw_bytes
            && receipt["decoded_rows"] == source.rows,
        "unidades crudas discrepantes",
    )?;
    require(
        report.raw_sha256 == source.raw_sha256
            && report.raw_bytes == source.raw_bytes
            && report.lines == source.rows,
        "visitante/crudo/filas discrepantes",
    )?;
    require(
        manifest["sha256"] == receipt["source_sha256"]
            && manifest["bytes"] == receipt["source_bytes"]
            && manifest["rows"] == source.rows
            && manifest["utc_hour_ms"] == source.hour_ms
            && manifest["file"] == receipt["source_file"],
        "manifiesto gzip/recibo discrepante",
    )?;
    if let Some(gzip) = &source.gzip {
        gzip.verify()?;
        require(
            receipt["source_sha256"] == gzip.sha256 && receipt["source_bytes"] == gzip.bytes,
            "hash gzip intercambiado",
        )?;
    }
    Ok(())
}

pub fn seal_bundle(bundle: Bundle, c: &Contract, dir: &Path) -> Result<SealedBundle> {
    let version = bundle.version_for(c)?;
    let spool_format = version.spool_format();
    require(!dir.exists(), "carpeta candidata ya existe; conservarla")?;
    std::fs::create_dir(dir)?;
    let result: Result<SealedBundle> = (|| {
        let selections: Vec<Selection> =
            serde_json::from_slice(&c.selection.read(c.limits.manifest_bytes)?)?;
        let mut sources = Vec::new();
        let mut total = 0u64;
        require(
            bundle.sources.len() <= c.limits.sources,
            "presupuesto fuentes agotado",
        )?;
        for (index, source) in bundle.sources.iter().enumerate() {
            let matches: Vec<_> = selections
                .iter()
                .filter(|r| {
                    r.run == source.run
                        && r.segment == source.segment
                        && r.hour_ms == source.hour_ms
                })
                .collect();
            require(
                matches.len() == 1,
                "seleccion exacta de RUN/segmento/hora ausente o ambigua",
            )?;
            let selection = matches[0];
            selection.verify_published(c)?;
            require(
                matches!(selection.decision.as_str(), "FUERA" | "ENTERA" | "CON_PODA"),
                "decision seleccion desconocida",
            )?;
            // FUERA no abre el TGLL. Todo hueco que deje entre secuencias admitidas
            // provoca frontera global en Replay; no acredita continuidad del mercado.
            if selection.decision == "FUERA" {
                continue;
            }
            source.tgll.verify()?;
            let run: Value =
                serde_json::from_slice(&source.run_manifest.read(c.limits.manifest_bytes)?)?;
            // El sello de reloj se verifica antes de la visita: descriptor ajeno
            // o con hash distinto al ancla se rechaza antes de aceptar fila alguna.
            let clock = read_clock_seal(source, &run, c)?;
            let path = dir.join(format!("source-{index}.candidate"));
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            total = total
                .checked_add(spool_format.len() as u64)
                .ok_or_else(|| bad("spool desborda"))?;
            require(total <= c.limits.spool_bytes, "presupuesto spool")?;
            out.write_all(spool_format.as_bytes())?;
            let mut row = 0u64;
            let mut last = None;
            // O5: mono de la fila anterior dentro de la generacion sellada.
            let mut clock_prev: Option<u64> = None;
            let report = tgll::visit_file(
                &source.tgll.path,
                tgll::VisitLimits {
                    max_block_bytes: c.limits.block_bytes,
                    max_line_bytes: c.limits.line_bytes,
                    max_dictionary_bytes: c.limits.dictionary_bytes,
                    io_buffer_bytes: c.limits.io_bytes,
                    zstd_window_log_max: c.limits.zstd_window_log,
                },
                |line| {
                    row = row.checked_add(1).ok_or_else(|| bad("filas desbordan"))?;
                    verify_envelope_scope(line, &run)?;
                    let mut atom = parse_row(line, source, row, c, version, selection)?;
                    if let Some(seal) = clock.as_ref() {
                        atom.origin.clock_unit_ns = Some(seal.unit.unit_ns);
                        atom.origin.clock_zero_ms = Some(seal.generation.started_utc_ms);
                        atom.origin.clock_name = Some(seal.unit.name.clone());
                        atom.origin.clock_boot_seq = Some(seal.generation.boot_seq);
                    }
                    verify_clock_row(
                        clock.as_ref(),
                        &mut clock_prev,
                        atom.origin.recv,
                        atom.origin.mono,
                    )?;
                    require(
                        last.is_none_or(|v| atom.origin.seq > v),
                        "secuencia local repetida/desordenada",
                    )?;
                    last = Some(atom.origin.seq);
                    let mut record = BoundedRecord {
                        bytes: Vec::new(),
                        limit: c.limits.frame_bytes,
                    };
                    serde_json::to_writer(&mut record, &atom)?;
                    let bytes = record.bytes;
                    total = total
                        .checked_add(8)
                        .and_then(|n| n.checked_add(bytes.len() as u64))
                        .ok_or_else(|| bad("spool desborda"))?;
                    require(total <= c.limits.spool_bytes, "presupuesto spool agotado")?;
                    out.write_all(&(bytes.len() as u64).to_le_bytes())?;
                    out.write_all(&bytes)?;
                    Ok(())
                },
            )?;
            out.flush()?;
            out.sync_all()?;
            source_receipt(source, &report, c)?;
            source.tgll.verify()?;
            let (bytes, sha256) = digest(&path)?;
            sources.push(SealedSource {
                artifact: Artifact {
                    path,
                    bytes,
                    sha256,
                },
                run: source.run.clone(),
            });
        }
        // Solo este punto crea un recibo de admision para el conjunto completo.
        let mut receipt = json!({"status":"sealed","format":spool_format,"sources":sources.iter().map(|s|&s.artifact).collect::<Vec<_>>()});
        if version == ObservedVersion::V2 {
            receipt["capability"] = json!(bundle.capability);
        }
        let mut out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join("sealed.json"))?;
        serde_json::to_writer_pretty(&mut out, &receipt)?;
        out.sync_all()?;
        Ok(SealedBundle { sources, bundle })
    })();
    if let Err(error) = &result {
        let mut diagnostic = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join("rejected.json"))?;
        serde_json::to_writer_pretty(
            &mut diagnostic,
            &json!({"status":"rejected","reason":error.to_string()}),
        )?;
    }
    result
}

#[cfg(test)]
pub(super) fn normalize_fixture(
    line: &[u8],
    source: &Source,
    c: &Contract,
    allowed: Value,
    excluded: Value,
    auxiliaries: Value,
) -> Result<Atom> {
    parse_row(
        line,
        source,
        1,
        c,
        c.version()?,
        &Selection {
            run: source.run.clone(),
            segment: source.segment.clone(),
            hour_ms: source.hour_ms,
            decision: "CON_PODA".into(),
            allowed,
            excluded,
            auxiliaries,
            published_hours: source.run_manifest.clone(),
            published_record: 0,
            published_record_sha256: String::new(),
        },
    )
}

// Se inspecciona la etiqueta v1 sin construir un Event ni materializar su payload.
#[derive(Deserialize)]
struct LegacyRecord {
    #[serde(rename = "event")]
    _event: LegacyEventTag,
}

#[derive(Deserialize)]
enum LegacyEventTag {
    Clock,
    Boundary(IgnoredAny),
    BookTicker(IgnoredAny),
    Depth(IgnoredAny),
    Snapshot(IgnoredAny),
    Trade(IgnoredAny),
    Mark(IgnoredAny),
    Force(IgnoredAny),
}

pub(super) fn decode_spool_atom(bytes: &[u8], version: ObservedVersion) -> Result<Atom> {
    if version == ObservedVersion::V1 {
        serde_json::from_slice::<LegacyRecord>(bytes)
            .map_err(|e| bad(&format!("registro TGMEVT01 incompatible: {e}")))?;
    }
    Ok(serde_json::from_slice(bytes)?)
}

struct Cursor {
    reader: BufReader<File>,
    next: Option<Atom>,
    run: String,
    max: usize,
    version: ObservedVersion,
}
impl Cursor {
    fn advance(&mut self) -> Result<()> {
        let mut length = [0u8; 8];
        let n = self.reader.read(&mut length[..1])?;
        if n == 0 {
            self.next = None;
            return Ok(());
        }
        self.reader.read_exact(&mut length[1..])?;
        let len = u64::from_le_bytes(length);
        require(
            len > 0 && len <= self.max as u64,
            "frame invalido/fuera de presupuesto",
        )?;
        let mut bytes = vec![0; usize::try_from(len).map_err(|_| bad("frame no representable"))?];
        self.reader.read_exact(&mut bytes)?;
        let atom = decode_spool_atom(&bytes, self.version)?;
        require(atom.origin.run == self.run, "RUN del shard discrepante")?;
        self.next = Some(atom);
        Ok(())
    }
}
impl SealedBundle {
    pub(crate) fn visit_merged(
        &self,
        c: &Contract,
        mut visit: impl FnMut(Atom) -> Result<()>,
    ) -> Result<()> {
        let version = self.bundle.version_for(c)?;
        let mut cursors = Vec::new();
        for source in &self.sources {
            source.artifact.verify()?;
            let mut reader =
                BufReader::with_capacity(c.limits.io_bytes, File::open(&source.artifact.path)?);
            let mut magic = [0; 8];
            reader.read_exact(&mut magic)?;
            require(
                magic.as_slice() == version.spool_format().as_bytes(),
                "cabecera shard invalida",
            )?;
            let mut cursor = Cursor {
                reader,
                next: None,
                run: source.run.clone(),
                max: c.limits.frame_bytes,
                version,
            };
            cursor.advance()?;
            cursors.push(cursor);
        }
        let mut last: Option<(usize, u64)> = None;
        loop {
            let mut candidates = Vec::new();
            for (i, r) in cursors.iter().enumerate() {
                if let Some(a) = r.next.as_ref() {
                    let run = c
                        .runs
                        .iter()
                        .position(|run| run == &a.origin.run)
                        .ok_or_else(|| bad("RUN del shard fuera del contrato"))?;
                    candidates.push((i, run, a.origin.seq));
                }
            }
            let Some((index, run, seq)) = candidates
                .into_iter()
                .min_by_key(|(_, run, seq)| (*run, *seq))
            else {
                break;
            };
            require(
                last.is_none_or(|old| (run, seq) > old),
                "ingest_seq global repetido/desordenado",
            )?;
            last = Some((run, seq));
            let Some(atom) = cursors[index].next.take() else {
                break;
            };
            visit(atom)?;
            cursors[index].advance()?;
        }
        for source in &self.sources {
            source.artifact.verify()?;
        }
        Ok(())
    }
}
