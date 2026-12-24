//! Mids del mismo replay sellado; no ajusta HAR ni calcula sus ventanas.
use super::{Result, bad};
use serde::Serialize;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PriceMark {
    pub available_ms: u64,
    pub mid: f64,
    pub symbol: String,
    pub run: String,
    pub epoch: u64,
    pub generation: u64,
    pub segment: String,
    pub tgll_sha256: String,
    pub row: u64,
    pub ingest_seq: u64,
    pub payload_sha256: String,
}

impl PriceMark {
    pub fn same_epoch(&self, other: &Self) -> bool {
        self.run == other.run
            && self.symbol == other.symbol
            && self.epoch == other.epoch
            && self.generation == other.generation
    }
}

/// Cota independiente del diagnostico tomada de limits.price_points del contrato.
/// Al agotarse no se altera ninguna muestra: solo falta HAR desde ese instante.
#[derive(Clone, Debug, Serialize)]
pub struct CausalHistory {
    marks: Vec<PriceMark>,
    limit: usize,
    unavailable_from_ms: Option<u64>,
    unavailable_reason: Option<String>,
}

impl CausalHistory {
    pub fn new(limit: usize) -> Self {
        Self {
            marks: Vec::new(),
            limit,
            unavailable_from_ms: None,
            unavailable_reason: None,
        }
    }

    pub fn record(&mut self, mark: PriceMark) {
        if self.unavailable_from_ms.is_some() {
            return;
        }
        let reason = if self
            .marks
            .last()
            .is_some_and(|old| old.available_ms > mark.available_ms)
        {
            Some("reloj observado retrocede entre RUN; historial no ordenable causalmente")
        } else if self.marks.len() >= self.limit {
            Some("presupuesto limits.price_points agotado para historial HAR")
        } else {
            None
        };
        if let Some(reason) = reason {
            self.unavailable_from_ms = Some(mark.available_ms);
            self.unavailable_reason = Some(reason.into());
        } else {
            self.marks.push(mark);
        }
    }

    /// El corte precede a cualquier validacion numerica del consumidor HAR.
    /// Un agotamiento posterior a end tampoco invalida el prefijo anterior.
    pub fn through(&self, end: u64) -> Result<&[PriceMark]> {
        if self.unavailable_from_ms.is_some_and(|t| t <= end) {
            return Err(bad(&format!(
                "HAR_NO_VIABLE: {} (desde {:?}, limite {})",
                self.unavailable_reason
                    .as_deref()
                    .unwrap_or("historial no disponible"),
                self.unavailable_from_ms,
                self.limit
            )));
        }
        let count = self.marks.partition_point(|m| m.available_ms <= end);
        Ok(&self.marks[..count])
    }
}
