//! TIPOS DE ORDEN BINANCE (F1.1) — Respuestas tipadas del ciclo de vida de órdenes.
//!
//! QUÉ: structs serde que parsean la respuesta REAL de /fapi/v1/order (POST/GET/DELETE).
//! POR QUÉ: sin esto no hay reconciliación posible: fills parciales, avgPrice,
//!          rechazos y estados quedaban invisibles (audit F1).
//! CÓMO: Binance Futures envía números como strings ("executedQty":"0.0");
//!       `string_or_f64` los tolera y también acepta números nativos.

use serde::Deserialize;

/// Deserializa números finitos como string o número JSON. El signo se conserva:
/// income, rebates y posiciones SHORT pueden ser negativos legítimamente.
/// Rechazar NaN/inf no valida identidad, completitud ni semántica de cada campo.
pub fn string_or_f64<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Val {
        S(String),
        F(f64),
        N(serde_json::Number),
    }
    let value = match Val::deserialize(deserializer)? {
        Val::F(f) => Ok(f),
        Val::N(n) => n
            .as_f64()
            .ok_or_else(|| serde::de::Error::custom("número fuera de rango f64")),
        Val::S(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| serde::de::Error::custom(format!("string no numérica: {}", s))),
    }?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("número no finito"))
    }
}

/// Deserializa números opcionales finitos como `Option<f64>` a partir de string o número JSON.
/// Si el campo está ausente o es null o string vacía, produce `Ok(None)`.
/// Si el campo contiene un número válido ("0.0", 0.0, 105.25), produce `Ok(Some(f64))`.
/// Evita que campos ausentes se deserialicen silenciosamente como 0.0 cuando se usa serde(default).
pub fn string_or_f64_opt<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Val {
        S(String),
        F(f64),
        N(serde_json::Number),
    }
    let opt = Option::<Val>::deserialize(deserializer)?;
    let val = match opt {
        None => return Ok(None),
        Some(Val::F(f)) => f,
        Some(Val::N(n)) => n
            .as_f64()
            .ok_or_else(|| serde::de::Error::custom("número fuera de rango f64"))?,
        Some(Val::S(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            trimmed
                .parse::<f64>()
                .map_err(|_| serde::de::Error::custom(format!("string no numérica: {}", s)))?
        }
    };
    if val.is_finite() {
        Ok(Some(val))
    } else {
        Err(serde::de::Error::custom("número no finito"))
    }
}

/// Fill individual dentro de una orden ejecutada.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct Fill {
    #[serde(deserialize_with = "string_or_f64", default)]
    pub price: f64,
    #[serde(deserialize_with = "string_or_f64", default)]
    pub qty: f64,
    #[serde(deserialize_with = "string_or_f64", default)]
    pub commission: f64,
    #[serde(rename = "commissionAsset", default)]
    pub commission_asset: String,
    #[serde(rename = "tradeId", default)]
    pub trade_id: u64,
}

/// `true`, o el texto "true". Cualquier otra cosa es que no: un nulo no puede impedir leer las demás.
fn si_o_no<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    let v = serde_json::Value::deserialize(d)?;
    Ok(v == true || v == "true")
}

/// El texto, o vacío si viene otra cosa. Para los campos que sólo sirven de prueba: sin ellos la orden no
/// demuestra nada, pero las demás se leen.
fn texto_o_nada<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let v = serde_json::Value::deserialize(d)?;
    Ok(v.as_str().unwrap_or_default().to_owned())
}

/// Orden ALGO (condicional) abierta — GET /fapi/v1/openAlgoOrders.
/// OCO-F5: los brackets TP/SL viven en el servicio de Algo desde la
/// migración 2025-12-09 y NO aparecen en /fapi/v1/openOrders.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct OpenAlgoOrder {
    #[serde(rename = "algoId", default)]
    pub algo_id: u64,
    #[serde(rename = "clientAlgoId", default)]
    pub client_algo_id: String,
    #[serde(default)]
    pub symbol: String,
    #[serde(rename = "reduceOnly", deserialize_with = "si_o_no", default)]
    pub solo_reducir: bool,
    /// STOP_MARKET | TAKE_PROFIT_MARKET | TRAILING_STOP_MARKET | …
    #[serde(rename = "orderType", default)]
    pub order_type: String,
    #[serde(rename = "positionSide", default)]
    pub position_side: String,
    #[serde(rename = "side", deserialize_with = "texto_o_nada", default)]
    pub lado: String,
    #[serde(rename = "closePosition", deserialize_with = "si_o_no", default)]
    pub cierre_total: bool,
    /// NEW | TRIGGERING | TRIGGERED | FINISHED | CANCELED | REJECTED | EXPIRED
    /// B1.3-fix: SIN el rename explícito serde buscaba la clave literal
    /// "algo_status" y el campo quedaba VACÍO — todo bracket parecía muerto
    /// y el watchdog duplicaba piernas en cada ciclo.
    #[serde(rename = "algoStatus", default)]
    pub algo_status: String,
    #[serde(rename = "workingType", deserialize_with = "texto_o_nada", default)]
    pub referencia: String,
    #[serde(rename = "triggerPrice", deserialize_with = "string_or_f64", default)]
    pub trigger_price: f64,
    #[serde(deserialize_with = "string_or_f64", default)]
    pub quantity: f64,
}

/// Reconocimiento completo de una orden (POST ack, GET query, cancel response).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct OrderAck {
    #[serde(rename = "orderId", default)]
    pub order_id: u64,
    #[serde(default)]
    pub symbol: String,
    /// NEW | PARTIALLY_FILLED | FILLED | CANCELED | EXPIRED | PENDING_CANCEL | REJECTED
    #[serde(default)]
    pub status: String,
    #[serde(rename = "clientOrderId", default)]
    pub client_order_id: String,
    #[serde(rename = "origQty", deserialize_with = "string_or_f64", default)]
    pub orig_qty: f64,
    #[serde(rename = "executedQty", deserialize_with = "string_or_f64", default)]
    pub executed_qty: f64,
    #[serde(rename = "cumQuote", deserialize_with = "string_or_f64", default)]
    pub cum_quote: f64,
    #[serde(rename = "avgPrice", deserialize_with = "string_or_f64", default)]
    pub avg_price: f64,
    #[serde(deserialize_with = "string_or_f64", default)]
    pub price: f64,
    #[serde(default)]
    pub side: String,
    #[serde(rename = "type", default)]
    pub order_type: String,
    #[serde(rename = "reduceOnly", deserialize_with = "si_o_no", default)]
    pub solo_reducir: bool,
    #[serde(rename = "timeInForce", deserialize_with = "texto_o_nada", default)]
    pub vigencia: String,
    #[serde(rename = "positionSide", deserialize_with = "texto_o_nada", default)]
    pub lado_posicion: String,
    #[serde(rename = "updateTime", default)]
    pub update_time: u64,
    #[serde(default)]
    pub fills: Vec<Fill>,
}

impl OrderAck {
    pub(crate) fn lado_reductor(&self, hedge: bool) -> Option<bool> {
        match (hedge, self.lado_posicion.as_str(), self.side.as_str()) {
            (true, "LONG", "SELL") => Some(true),
            (true, "SHORT", "BUY") => Some(false),
            (false, "BOTH", "SELL") if self.solo_reducir => Some(true),
            (false, "BOTH", "BUY") if self.solo_reducir => Some(false),
            _ => None,
        }
    }

    /// Sólo los objetivos vivos del bot con evidencia de cierre en el modo observado.
    pub fn lado_objetivo(&self, hedge: bool) -> Option<bool> {
        let sello = self.client_order_id.strip_prefix("wdTP_GTX_")?;
        if sello.len() != 16
            || !sello.bytes().all(|b| b.is_ascii_digit())
            || !self.is_active()
            || self.order_type != "LIMIT"
            || self.vigencia != "GTX"
            || self.order_id == 0
            || self.symbol.is_empty()
            || self.price <= 0.0
            || self.executed_qty < 0.0
            || self.remaining_qty() <= 0.0
            || (self.status == "PARTIALLY_FILLED") != (self.executed_qty > 0.0)
        {
            return None;
        }
        self.lado_reductor(hedge)
    }

    // FIX #1502: Comparaciones insensibles a mayúsculas y espacios en blanco
    #[inline(always)]
    pub fn is_filled(&self) -> bool {
        self.status.trim().eq_ignore_ascii_case("FILLED")
    }

    #[inline(always)]
    pub fn is_active(&self) -> bool {
        let s = self.status.trim();
        s.eq_ignore_ascii_case("NEW") || s.eq_ignore_ascii_case("PARTIALLY_FILLED")
    }

    /// F1-028 / CL-212 (N49): evidencia legacy de llenado para diagnóstico.
    /// No prueba un cierre completo: esa decisión exige `classify_close_ack`,
    /// con identidad, estado, cantidad y remanente coherentes.
    #[inline(always)]
    pub fn prueba_llenado(&self) -> bool {
        (self.executed_qty.is_finite() && self.executed_qty > 0.0)
            || self.is_filled()
            || self.status.trim().eq_ignore_ascii_case("PARTIALLY_FILLED")
    }

    /// Cantidad restante por ejecutar (>= 0).
    #[inline(always)]
    pub fn remaining_qty(&self) -> f64 {
        let rem = self.orig_qty - self.executed_qty;
        if rem.is_finite() {
            rem.max(0.0)
        } else {
            0.0
        }
    }

    /// Comisión total pagada en los fills reportados.
    pub fn total_commission(&self) -> f64 {
        self.fills
            .iter()
            .map(|f| {
                if f.commission.is_finite() && f.commission >= 0.0 {
                    f.commission
                } else {
                    0.0
                }
            })
            .sum()
    }
}

/// F1-031: Informe estructurado de ejecución real para retroalimentación
/// de slippage, comisiones y EV bayesiano.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct FillReport {
    pub client_order_id: String,
    pub symbol: String,
    pub executed_qty: f64,
    pub avg_price: f64,
    pub commission: f64,
    pub is_filled: bool,
    pub status: String,
}

impl FillReport {
    pub fn from_ack(ack: &OrderAck) -> Self {
        Self {
            client_order_id: ack.client_order_id.clone(),
            symbol: ack.symbol.clone(),
            executed_qty: ack.executed_qty,
            avg_price: ack.avg_price,
            commission: ack.total_commission(),
            is_filled: ack.is_filled(),
            status: ack.status.clone(),
        }
    }
}

/// Error estructurado de la API Binance ({ "code": -2010, "msg": "..." }).
#[derive(Debug, Clone, Deserialize)]
pub struct BinanceApiError {
    pub code: i64,
    pub msg: String,
}

/// F3.5 — Entrada de /fapi/v1/income: la VERDAD contable del exchange.
/// incomeType: REALIZED_PNL | COMMISSION | FUNDING_FEE | ...
/// `income` es un string CON SIGNO (positivo = a favor nuestro).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct IncomeEntry {
    #[serde(default)]
    pub symbol: String,
    #[serde(rename = "incomeType", default)]
    pub income_type: String,
    #[serde(deserialize_with = "string_or_f64")]
    pub income: f64,
    #[serde(default)]
    pub asset: String,
    #[serde(default)]
    pub time: u64,
    #[serde(rename = "tranId", default)]
    pub tran_id: u64,
    #[serde(rename = "tradeId", default)]
    pub trade_id: String,
}

pub fn truncate(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

/// Parsea el body 2xx de una orden a OrderAck.
pub fn parse_order_body(body: &str) -> Result<OrderAck, String> {
    serde_json::from_str(body)
        .map_err(|e| format!("ACK_PARSE_ERROR: {} body={}", e, truncate(body, 200)))
}

/// Convierte un body de rechazo (4xx) en un Err descriptivo y NO ambiguo.
pub fn parse_reject_body(body: &str, http_status: u16) -> String {
    if let Ok(e) = serde_json::from_str::<BinanceApiError>(body) {
        format!("REJECTED code={} msg={}", e.code, truncate(&e.msg, 200))
    } else {
        format!("REJECTED http={} body={}", http_status, truncate(body, 200))
    }
}

/// Códigos que exigen reacción específica del executor (mapa mínimo F1; crece en F1.8).
pub mod error_codes {
    pub const DUPLICATED_ORDER: i64 = -4116; // newClientOrderId repetido activo
    /// Ya hay un STOP o TAKE_PROFIT con closePosition en ese sentido.
    pub const CIERRE_TOTAL_REPETIDO: i64 = -4130;
    /// -1106 PARAM_NOT_REQUIRED: «Parameter '%s' sent when not required.»
    /// En el cierre del aplanado lo da el reduceOnly enviado a una cuenta hedge.
    pub const PARAM_NOT_REQUIRED: i64 = -1106;
    /// -1000 UNKNOWN: «An unknown error occured while processing the request.»
    /// La documentación no dice si la orden quedó (N43, CL-220).
    pub const UNKNOWN: i64 = -1000;
    pub const EXECUTION_STATUS_UNKNOWN: i64 = -1006;
    pub const BACKEND_TIMEOUT: i64 = -1007;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ack_with_string_numbers() {
        let body = r#"{
            "orderId": 123, "symbol": "BTCUSDT", "status": "PARTIALLY_FILLED",
            "clientOrderId": "abc", "origQty": "2.0", "executedQty": "0.5",
            "cumQuote": "30.0", "avgPrice": "60.0", "price": "0", "side": "BUY",
            "type": "MARKET", "updateTime": 1700000000000,
            "fills": [{"price": "60.0", "qty": "0.5", "commission": "0.0002", "commissionAsset": "BNB", "tradeId": 1}]
        }"#;
        let ack: OrderAck = serde_json::from_str(body).expect("parse ack");
        assert_eq!(ack.order_id, 123);
        assert!((ack.executed_qty - 0.5).abs() < 1e-12);
        assert!((ack.remaining_qty() - 1.5).abs() < 1e-12);
        assert!(ack.is_active() && !ack.is_filled());
        assert!((ack.total_commission() - 0.0002).abs() < 1e-12);
    }

    #[test]
    fn parse_error_body() {
        let body = r#"{"code": -2010, "msg": "Account has insufficient balance"}"#;
        let e: BinanceApiError = serde_json::from_str(body).expect("parse error");
        assert_eq!(e.code, -2010);
    }

    #[test]
    fn test_parse_reject_body_and_nan_commission_sanitization() {
        let reject_json = r#"{"code": -4116, "msg": "Duplicate client order id"}"#;
        let reject_msg = parse_reject_body(reject_json, 400);
        assert!(reject_msg.contains("code=-4116"));
        assert!(reject_msg.contains("Duplicate client order id"));

        let unparseable = parse_reject_body("502 Bad Gateway", 502);
        assert!(reject_msg.contains("code="));
        assert!(unparseable.contains("http=502"));

        let ack = OrderAck {
            orig_qty: f64::NAN,
            executed_qty: 0.0,
            fills: vec![
                Fill {
                    commission: f64::NAN,
                    ..Default::default()
                },
                Fill {
                    commission: -0.5,
                    ..Default::default()
                },
                Fill {
                    commission: 0.05,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert_eq!(ack.remaining_qty(), 0.0);
        assert!((ack.total_commission() - 0.05).abs() < 1e-12);
    }
}
