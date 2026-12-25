//! Exchange observations are not interchangeable with fills or local reservations.
//! These contracts validate USD-M query responses, not profitability,
//! snapshot freshness, or attribution of aggregate exposure to a particular intent.
use crate::{executor::ActivePosition, FillReport, OrderAck, OrderResolution, OrderStatus};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum CloseEvidenceError {
    MissingIdentity,
    InvalidQuantity,
    InconsistentStatus,
    MismatchedIntent,
    Residual { remaining_qty: f64 },
}

impl std::fmt::Display for CloseEvidenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingIdentity => write!(
                f,
                "CLOSE_UNKNOWN: missing exchange identity; reconciliation required; protection preserved"
            ),
            Self::InvalidQuantity => write!(
                f,
                "CLOSE_UNKNOWN: invalid close quantity; reconciliation required; protection preserved"
            ),
            Self::InconsistentStatus => write!(
                f,
                "CLOSE_UNKNOWN: status and quantities disagree; reconciliation required; protection preserved"
            ),
            Self::MismatchedIntent => write!(
                f,
                "CLOSE_UNKNOWN: acknowledgement does not match close intent; reconciliation required; protection preserved"
            ),
            Self::Residual { remaining_qty } => write!(
                f,
                "CLOSE_RESIDUAL: remaining_qty={remaining_qty}; reconciliation required; protection preserved"
            ),
        }
    }
}

impl std::error::Error for CloseEvidenceError {}

#[derive(Debug, Clone, PartialEq)]
pub enum CloseSettlement {
    Closed(FillReport),
    Residual {
        report: FillReport,
        remaining_qty: f64,
    },
    Unknown(CloseEvidenceError),
}

pub fn classify_close_ack(ack: &OrderAck) -> CloseSettlement {
    if ack.order_id == 0
        || ack.symbol.is_empty()
        || ack.symbol.trim() != ack.symbol
        || ack.client_order_id.is_empty()
        || ack.client_order_id.trim() != ack.client_order_id
        || !matches!(ack.side.as_str(), "BUY" | "SELL")
    {
        return CloseSettlement::Unknown(CloseEvidenceError::MissingIdentity);
    }
    if [
        ack.orig_qty,
        ack.executed_qty,
        ack.avg_price,
        ack.cum_quote,
        ack.price,
    ]
    .into_iter()
    .any(|value| !value.is_finite())
        || ack.orig_qty <= 0.0
        || ack.executed_qty <= 0.0
        || ack.executed_qty > ack.orig_qty
        || ack.avg_price < 0.0
        || ack.cum_quote < 0.0
        || ack.price < 0.0
    {
        return CloseSettlement::Unknown(CloseEvidenceError::InvalidQuantity);
    }

    let remaining_qty = ack.orig_qty - ack.executed_qty;
    let report = FillReport::from_ack(ack);
    match OrderStatus::parse(&ack.status) {
        OrderStatus::Filled if remaining_qty == 0.0 => CloseSettlement::Closed(report),
        OrderStatus::PartiallyFilled if remaining_qty > 0.0 => CloseSettlement::Residual {
            report,
            remaining_qty,
        },
        OrderStatus::Canceled | OrderStatus::Expired if remaining_qty == 0.0 => {
            CloseSettlement::Closed(report)
        }
        OrderStatus::Canceled | OrderStatus::Expired => CloseSettlement::Residual {
            report,
            remaining_qty,
        },
        OrderStatus::New
        | OrderStatus::PartiallyFilled
        | OrderStatus::Filled
        | OrderStatus::Rejected
        | OrderStatus::Unknown => CloseSettlement::Unknown(CloseEvidenceError::InconsistentStatus),
    }
}

pub fn classify_close_ack_for_intent(
    ack: &OrderAck,
    client_order_id: &str,
    symbol: &str,
    side: &str,
    orig_qty: f64,
) -> CloseSettlement {
    if !orig_qty.is_finite() || orig_qty <= 0.0 {
        return CloseSettlement::Unknown(CloseEvidenceError::InvalidQuantity);
    }
    if ack.client_order_id != client_order_id
        || ack.symbol != symbol
        || ack.side != side
        || ack.orig_qty != orig_qty
    {
        return CloseSettlement::Unknown(CloseEvidenceError::MismatchedIntent);
    }
    classify_close_ack(ack)
}

// Required wire fields: unlike the legacy internal DTO, absent positionAmt must
// not default to zero. Additional venue fields are intentionally allowed.
#[derive(Deserialize)]
struct PositionRow {
    symbol: String,
    #[serde(
        rename = "positionAmt",
        deserialize_with = "crate::order_types::string_or_f64"
    )]
    amount: f64,
    #[serde(
        rename = "entryPrice",
        deserialize_with = "crate::order_types::string_or_f64"
    )]
    entry_price: f64,
    #[serde(deserialize_with = "crate::order_types::string_or_f64")]
    leverage: f64,
    /// #595: edad del exchange; default 0 (desconocido) si el venue no lo manda.
    #[serde(rename = "updateTime", default)]
    update_time: u64,
    #[serde(rename = "positionSide")]
    position_side: String,
}

// Compartir identidad, signo y unicidad sin exigir precio ni margen para cerrar.
pub(crate) fn registrar_pierna(
    vistas: &mut HashMap<String, u8>,
    simbolo: &str,
    lado: &str,
    cantidad: f64,
) -> bool {
    if simbolo.is_empty() || simbolo.trim() != simbolo || !cantidad.is_finite() {
        return false;
    }
    let bit = match lado {
        "BOTH" => 1,
        "LONG" if cantidad >= 0.0 => 2,
        "SHORT" if cantidad <= 0.0 => 4,
        _ => return false,
    };
    let mascara = vistas.entry(simbolo.to_owned()).or_default();
    if (*mascara & bit) != 0 || (*mascara != 0 && (bit == 1 || *mascara == 1)) {
        return false;
    }
    *mascara |= bit;
    true
}

/// Parse the whole snapshot or fail; never return a silently filtered subset.
/// Only exact zero denotes no exposure. A small quantity may be untradeable but
/// is still exposure; order lot filters belong to a different contract.
pub fn parse_active_positions(text: &str) -> Result<Vec<ActivePosition>, String> {
    let rows: Vec<PositionRow> = serde_json::from_str(text)
        .map_err(|e| format!("POSITION_EVIDENCE_INVALID: schema: {e}"))?;
    let mut legs = HashMap::<String, u8>::new();
    let mut positions = Vec::new();
    for (index, row) in rows.into_iter().enumerate() {
        let invalid = || format!("POSITION_EVIDENCE_INVALID: row {index} domain/leg");
        if !registrar_pierna(&mut legs, &row.symbol, &row.position_side, row.amount)
            || !row.entry_price.is_finite()
            || row.entry_price < 0.0
            || !row.leverage.is_finite()
            || row.leverage < 1.0
            || row.leverage.fract() != 0.0
            || (row.amount != 0.0 && row.entry_price <= 0.0)
        {
            return Err(invalid());
        }
        if row.amount != 0.0 {
            positions.push(ActivePosition {
                symbol: row.symbol,
                qty: row.amount.abs(),
                entry_price: row.entry_price,
                leverage: row.leverage,
                is_long: row.amount > 0.0,
                update_time: row.update_time,
            });
        }
    }
    Ok(positions)
}

/// CAPITAL-UNICO — el activo de margen cuyo saldo es el capital de la cuenta,
/// el MISMO que el user-data stream publica en `on_capital` (ACCOUNT_UPDATE,
/// `B[].a == "USDT"`). Los demás activos de la cartera no cuentan.
pub const ACTIVO_DE_MARGEN: &str = "USDT";

/// Lectura del capital de `/fapi/v2/account`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapitalCuenta {
    /// `walletBalance` del activo [`ACTIVO_DE_MARGEN`] en `assets[]`.
    pub capital: f64,
    /// `totalWalletBalance` (todos los activos), sólo para el aviso.
    pub total_todos_los_activos: Option<f64>,
    /// `multiAssetsMargin`, si la respuesta lo trae.
    pub multi_activo: Option<bool>,
}

impl CapitalCuenta {
    /// Aviso para el arranque cuando la cuenta tiene saldo fuera del activo de
    /// margen o está en modo multi-activo: ese saldo NO entra en el capital
    /// (lo conservador: menos capital, tamaños menores). `None` si no hay nada
    /// que avisar.
    pub fn aviso(&self) -> Option<String> {
        let otros = self
            .total_todos_los_activos
            .map(|t| t - self.capital)
            .filter(|d| d.is_finite() && d.abs() > 0.01);
        if self.multi_activo != Some(true) && otros.is_none() {
            return None;
        }
        let mut s = format!(
            "CAPITAL-UNICO: el capital es el saldo de {ACTIVO_DE_MARGEN} ({:.4}).",
            self.capital
        );
        if let (Some(t), Some(d)) = (self.total_todos_los_activos, otros) {
            s.push_str(&format!(
                " La cartera suma {t:.4} con todos los activos: {d:.4} en otros activos NO cuentan para tamaño ni frenos."
            ));
        }
        if self.multi_activo == Some(true) {
            s.push_str(
                " La cuenta está en MODO MULTI-ACTIVO (multiAssetsMargin=true): el margen puede usar otros activos, pero el motor sólo cuenta el saldo del activo de margen. Decisión del operador: pasar la cuenta a modo de un solo activo o aceptar esta medida.",
            );
        }
        Some(s)
    }
}

fn numero_cuenta(v: Option<&serde_json::Value>) -> Option<f64> {
    match v? {
        serde_json::Value::String(s) => s.parse::<f64>().ok(),
        serde_json::Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// La fila de `assets[]` del activo de margen, sin sustitutos: sin `assets[]`,
/// sin el activo o repetido, falla cerrado (los mismos fallos que
/// `capital_y_rechazo_3a`, ahora compartidos con el saldo exacto).
fn fila_del_activo(account: &serde_json::Value) -> Result<&serde_json::Value, String> {
    let assets = account
        .get("assets")
        .and_then(|a| a.as_array())
        .ok_or_else(|| "ACCOUNT_EVIDENCE_INVALID: sin assets[]".to_string())?;
    let mut filas = assets
        .iter()
        .filter(|a| a.get("asset").and_then(|s| s.as_str()) == Some(ACTIVO_DE_MARGEN));
    let fila = filas.next().ok_or_else(|| {
        format!("ACCOUNT_EVIDENCE_INVALID: sin el activo de margen {ACTIVO_DE_MARGEN} en assets[]")
    })?;
    if filas.next().is_some() {
        return Err(format!(
            "ACCOUNT_EVIDENCE_INVALID: activo {ACTIVO_DE_MARGEN} repetido en assets[]"
        ));
    }
    Ok(fila)
}

/// DINERO-EXACTO r1 (Anexo F): el `walletBalance` del activo de margen de
/// /fapi/v2/account con su TEXTO decimal exacto, para el saldo de borde del
/// certificado de ciclos (la lectura legada sigue en f64 para el freno).
/// El `Err` EXTERNO es el fallo cerrado de schema (sin assets[], activo
/// ausente o repetido); el `Err` INTERIOR es el importe N/D con su causa
/// (numero JSON sin texto, ausente, ilegible...): el recibo publica la causa,
/// nunca un cero inventado ni un f64 reconvertido.
pub fn parse_saldo_venue(
    text: &str,
) -> Result<Result<crate::importe_venue::ImporteVenue, crate::importe_venue::CausaImporteNd>, String>
{
    let account: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("ACCOUNT_EVIDENCE_INVALID: schema: {e}"))?;
    let fila = fila_del_activo(&account)?;
    Ok(crate::importe_venue::importe_venue(
        fila.get("walletBalance"),
    ))
}

/// CL-8 + CAPITAL-UNICO — capital de la cuenta = `walletBalance` del activo de
/// margen ([`ACTIVO_DE_MARGEN`]) en `assets[]` de `/fapi/v2/account`.
///
/// CL-8: es el saldo de la cartera, no `availableBalance` (que Binance ya da
/// NETO del margen inicial que la adopción de posiciones vuelve a reservar).
///
/// CAPITAL-UNICO (corridas a3d/a3f/a3g, 2026-11-09/10): antes se leía
/// `totalWalletBalance`, que suma TODOS los activos (7 299,88 en la Testnet),
/// mientras el stream publica sólo el saldo de USDT (1 655,81). El freno del
/// inmune toma el mínimo de los dos planos contra un pico medido en la unidad
/// de REST: una caída falsa del 77 % ≥ d* cerraba la posición a los 3-6 s.
/// Ahora los dos planos miden el mismo saldo. Sin el activo, o con su saldo
/// fuera de dominio, no se sustituye por otro campo: el llamador reintenta.
pub fn parse_account_capital(text: &str) -> Result<CapitalCuenta, String> {
    match capital_y_rechazo_3a(text)? {
        (_, Some(rechazo)) => Err(rechazo),
        (capital, None) => Ok(capital),
    }
}

/// El saldo de USDT y, aparte, el rechazo 3a (USDT 0 con fondos en otros
/// activos o modo multi-activo). V3 (P1.3): el cero de 3a es un cero
/// EXPLÍCITO y llega al plano de seguridad del puente; sólo el arranque y el
/// tamaño lo rechazan como capital con que operar.
fn capital_y_rechazo_3a(text: &str) -> Result<(CapitalCuenta, Option<String>), String> {
    let account: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| format!("ACCOUNT_EVIDENCE_INVALID: schema: {e}"))?;
    let fila = fila_del_activo(&account)?;
    let total_todos_los_activos =
        numero_cuenta(account.get("totalWalletBalance")).filter(|v| v.is_finite());
    let multi_activo = account.get("multiAssetsMargin").and_then(|v| v.as_bool());
    let capital = match numero_cuenta(fila.get("walletBalance")) {
        Some(v) if v.is_finite() && v >= 0.0 => v,
        Some(v) if v.is_finite() && v < 0.0 => {
            return Err(format!(
                "ACCOUNT_EVIDENCE_INVALID: walletBalance de {ACTIVO_DE_MARGEN} negativo ({v}); en modo multi-activo es un préstamo contra otro colateral: no es un capital con que operar"
            ))
        }
        _ => {
            return Err(format!(
                "ACCOUNT_EVIDENCE_INVALID: walletBalance de {ACTIVO_DE_MARGEN} ausente o fuera de dominio"
            ))
        }
    };
    // Revisión independiente, 3a: saldo de USDT 0 con dinero en otros activos
    // (colateral en USDC/BNB en modo multi-activo) arrancaba con capital 0 y el
    // inmune aplanaba las posiciones adoptadas como «cuenta INSOLVENTE». Una
    // cuenta vacía de verdad (todo 0) sigue dando 0.
    let mut rechazo = None;
    if capital <= 0.0 {
        let otros = total_todos_los_activos.filter(|t| *t > 0.01);
        if otros.is_some() || multi_activo == Some(true) {
            rechazo = Some(format!(
                "ACCOUNT_EVIDENCE_INVALID: saldo de {ACTIVO_DE_MARGEN} 0 con {} en otros activos (multiAssetsMargin={}): el motor no arranca con capital 0 en una cuenta con fondos",
                otros.map_or_else(|| "N/D".to_string(), |t| format!("{t:.4}")),
                multi_activo.map_or_else(|| "N/D".to_string(), |m| m.to_string())
            ));
        }
    }
    Ok((
        CapitalCuenta {
            capital,
            total_todos_los_activos,
            multi_activo,
        },
        rechazo,
    ))
}

fn buzon_aviso_capital() -> &'static std::sync::Mutex<Option<String>> {
    static BUZON: std::sync::OnceLock<std::sync::Mutex<Option<String>>> =
        std::sync::OnceLock::new();
    BUZON.get_or_init(|| std::sync::Mutex::new(None))
}

/// El ejecutor deja aquí el aviso de la última lectura de `/fapi/v2/account`
/// (el trait sólo devuelve el número) para que el host lo escriba en su log.
pub fn publicar_aviso_capital(aviso: Option<String>) {
    if let Ok(mut b) = buzon_aviso_capital().lock() {
        *b = aviso;
    }
}

/// Toma (y vacía) el aviso pendiente de [`publicar_aviso_capital`].
pub fn tomar_aviso_capital() -> Option<String> {
    buzon_aviso_capital().lock().ok().and_then(|mut b| b.take())
}

/// CAPITAL-UNICO V3 — lectura REST completa para el puente de la cuenta
/// ([`crate::puente_cuenta`]): el SALDO (mismos fallos cerrados que
/// [`parse_account_capital`], salvo el cero de 3a, que viaja en
/// `rechazo_arranque` para que llegue al plano de seguridad) y, aparte, las
/// posiciones con margen en USDT para la EQUITY, con la misma definición que
/// el stream. `marginBalance` no se usa: no siembra el arena.
///
/// V3 (P1.1): cada componente lleva SU marca: `updateTime` de la fila de USDT
/// para el saldo y el de cada fila para su posición (nunca el máximo de las
/// dos). V3 (P1.3): una fila con cantidad o PnL ausente o no finito es
/// [`DatoPosicion::Invalida`](crate::puente_cuenta::DatoPosicion::Invalida)
/// (equity incompleta), no un cierre ni un PnL cero. Las filas con cantidad
/// cero son cierres con su marca.
pub fn parse_account_lectura(
    text: &str,
) -> Result<(CapitalCuenta, crate::puente_cuenta::LecturaCuenta), String> {
    use crate::puente_cuenta::{DatoPosicion, PosicionRest};
    let (capital, rechazo_arranque) = capital_y_rechazo_3a(text)?;
    let account: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| format!("ACCOUNT_EVIDENCE_INVALID: schema: {e}"))?;
    let fila_usdt = account
        .get("assets")
        .and_then(|a| a.as_array())
        .and_then(|a| {
            a.iter()
                .find(|f| f.get("asset").and_then(|s| s.as_str()) == Some(ACTIVO_DE_MARGEN))
        });
    let tiempo = |v: Option<&serde_json::Value>| v.and_then(|t| t.as_u64()).filter(|t| *t > 0);
    let tiempo_saldo_ms = fila_usdt.and_then(|f| tiempo(f.get("updateTime")));
    let upnl_del_activo = fila_usdt
        .and_then(|f| numero_cuenta(f.get("unrealizedProfit")))
        .filter(|u| u.is_finite());
    let posiciones = match account.get("positions").and_then(|p| p.as_array()) {
        None => None,
        Some(filas) => {
            let mut m = std::collections::HashMap::new();
            for p in filas {
                let Some(simbolo) = p.get("symbol").and_then(|s| s.as_str()) else {
                    // Fila sin símbolo: no se sabe de qué posición es; la
                    // foto deja de ser completa.
                    m.insert(
                        ("?".to_string(), "?".to_string()),
                        PosicionRest { dato: DatoPosicion::Invalida, tiempo_ms: None },
                    );
                    continue;
                };
                if !crate::puente_cuenta::margen_en_activo(simbolo, None, ACTIVO_DE_MARGEN) {
                    continue;
                }
                let lado = p
                    .get("positionSide")
                    .and_then(|s| s.as_str())
                    .unwrap_or("BOTH")
                    .to_string();
                let cantidad = numero_cuenta(p.get("positionAmt")).filter(|c| c.is_finite());
                let upnl = numero_cuenta(p.get("unrealizedProfit")).filter(|u| u.is_finite());
                let dato = match (cantidad, upnl) {
                    (Some(c), _) if c.abs() <= 1e-12 => DatoPosicion::Cerrada,
                    (Some(c), Some(u)) => DatoPosicion::Abierta { cantidad: c, upnl: u },
                    _ => DatoPosicion::Invalida,
                };
                m.insert(
                    (simbolo.to_string(), lado),
                    PosicionRest { dato, tiempo_ms: tiempo(p.get("updateTime")) },
                );
            }
            Some(m)
        }
    };
    Ok((
        capital,
        crate::puente_cuenta::LecturaCuenta {
            saldo: capital.capital,
            tiempo_saldo_ms,
            posiciones,
            rechazo_arranque,
            upnl_del_activo,
        },
    ))
}

/// El capital de [`parse_account_capital`] (la API que usa el ejecutor).
pub fn parse_account_equity(text: &str) -> Result<f64, String> {
    parse_account_capital(text).map(|c| c.capital)
}

// ---------------------------------------------------------------------
// CARTERA-2a (F1 sombra): lectura multiactivo de /fapi/v2/account.
// No sustituye a parse_account_capital ni a parse_account_lectura: ésas
// siguen siendo la evidencia del plano operativo USDT. Aquí se lee la
// cartera COMPLETA para el estado sombra del puente.
// ---------------------------------------------------------------------

/// Una fila de `assets[]` de /fapi/v2/account. Campo ausente -> `None`
/// (nunca un 0 inventado).
#[derive(Debug, Clone, PartialEq)]
pub struct ActivoCartera {
    pub activo: String,
    pub wallet_balance: Option<f64>,
    pub unrealized_profit: Option<f64>,
    pub margin_balance: Option<f64>,
    pub available_balance: Option<f64>,
    pub margin_available: Option<f64>,
    pub update_time: Option<u64>,
}

/// Una fila de `positions[]` de /fapi/v2/account.
#[derive(Debug, Clone, PartialEq)]
pub struct PosicionCartera {
    pub simbolo: String,
    pub position_side: Option<String>,
    pub position_amt: Option<f64>,
    pub unrealized_profit: Option<f64>,
    /// `marginAsset` si viene; si no, el puente aplica la regla del sufijo
    /// (`puente_cuenta::margen_en_activo`) como hoy.
    pub margin_asset: Option<String>,
    pub update_time: Option<u64>,
}

/// La cartera completa de /fapi/v2/account (sombra F1).
#[derive(Debug, Clone, PartialEq)]
pub struct CuentaCartera {
    pub activos: Vec<ActivoCartera>,
    /// `None` si la respuesta no trae `positions[]` (equity incompleta).
    pub posiciones: Option<Vec<PosicionCartera>>,
    pub available_balance: Option<f64>,
    pub total_margin_balance: Option<f64>,
    pub margen_holgado: bool,
    pub total_wallet_balance: Option<f64>,
    pub multi_assets_margin: Option<bool>,
}

// Criterio local de rearme. Una cartera sana no acredita el colateral de una pierna aislada.
fn margen_holgado(cuenta: &serde_json::Value) -> bool {
    let dato = |campo: &str| numero_cuenta(cuenta.get(campo)).filter(|v| v.is_finite());
    let (Some(saldo), Some(minimo), Some(libre)) = (
        dato("totalMarginBalance"),
        dato("totalMaintMargin"),
        dato("availableBalance"),
    ) else {
        return false;
    };
    if saldo <= 0.0 || minimo < 0.0 || saldo < 2.0 * minimo || libre < 0.2 * saldo {
        return false;
    }
    let multi = cuenta["multiAssetsMargin"].as_bool() == Some(true);
    cuenta["positions"].as_array().is_some_and(|filas| {
        filas
            .iter()
            .all(|p| match numero_cuenta(p.get("positionAmt")) {
                Some(0.0) => true,
                Some(q) if q.is_finite() => {
                    minimo > 0.0
                        && p["isolated"] == false
                        && (multi || p["symbol"].as_str().is_some_and(|s| s.ends_with("USDT")))
                }
                _ => false,
            })
    })
}

fn texto_o_numero(v: Option<&serde_json::Value>) -> Option<String> {
    match v? {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn u64_de_cuenta(v: Option<&serde_json::Value>) -> Option<u64> {
    match v? {
        serde_json::Value::Number(n) => n.as_u64(),
        serde_json::Value::String(s) => s.parse::<u64>().ok(),
        _ => None,
    }
    .filter(|t| *t > 0)
}

/// CARTERA-2a: parsea `/fapi/v2/account` COMPLETO para la sombra de
/// cartera. A diferencia de [`parse_account_lectura`], no se limita al
/// activo de margen ni descarta filas: cada activo de `assets[]` llega con
/// sus campos (`walletBalance`, `unrealizedProfit`, `marginBalance`,
/// `availableBalance`, `marginAvailable`, `updateTime`), cada posición con
/// su `marginAsset` si viene, y los totales de cuenta. Un campo ausente es
/// `None`; un número no finito también (nunca un 0 inventado). Falla sólo
/// si el JSON no es objeto o `assets[]` no es un array.
pub fn parse_account_cartera(text: &str) -> Result<CuentaCartera, String> {
    let account: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("ACCOUNT_EVIDENCE_INVALID: schema: {e}"))?;
    if !account.is_object() {
        return Err("ACCOUNT_EVIDENCE_INVALID: schema: la cuenta no es un objeto".to_string());
    }
    let finito = |v: Option<f64>| v.filter(|x| x.is_finite());
    let activos = match account.get("assets") {
        None => Vec::new(),
        Some(serde_json::Value::Array(filas)) => filas
            .iter()
            .map(|f| ActivoCartera {
                activo: f
                    .get("asset")
                    .and_then(|s| s.as_str())
                    .unwrap_or_default()
                    .to_string(),
                wallet_balance: finito(numero_cuenta(f.get("walletBalance"))),
                unrealized_profit: finito(numero_cuenta(f.get("unrealizedProfit"))),
                margin_balance: finito(numero_cuenta(f.get("marginBalance"))),
                available_balance: finito(numero_cuenta(f.get("availableBalance"))),
                margin_available: finito(numero_cuenta(f.get("marginAvailable"))),
                update_time: u64_de_cuenta(f.get("updateTime")),
            })
            .collect(),
        _ => return Err("ACCOUNT_EVIDENCE_INVALID: schema: assets[] no es un array".to_string()),
    };
    let posiciones = match account.get("positions") {
        None => None,
        Some(serde_json::Value::Array(filas)) => Some(
            filas
                .iter()
                .map(|p| PosicionCartera {
                    simbolo: p
                        .get("symbol")
                        .and_then(|s| s.as_str())
                        .unwrap_or_default()
                        .to_string(),
                    position_side: p
                        .get("positionSide")
                        .and_then(|s| s.as_str())
                        .map(|s| s.to_string()),
                    position_amt: finito(numero_cuenta(p.get("positionAmt"))),
                    unrealized_profit: finito(numero_cuenta(p.get("unrealizedProfit"))),
                    margin_asset: texto_o_numero(p.get("marginAsset")),
                    update_time: u64_de_cuenta(p.get("updateTime")),
                })
                .collect(),
        ),
        _ => {
            return Err("ACCOUNT_EVIDENCE_INVALID: schema: positions[] no es un array".to_string())
        }
    };
    Ok(CuentaCartera {
        activos,
        posiciones,
        available_balance: finito(numero_cuenta(account.get("availableBalance"))),
        total_margin_balance: finito(numero_cuenta(account.get("totalMarginBalance"))),
        margen_holgado: margen_holgado(&account),
        total_wallet_balance: finito(numero_cuenta(account.get("totalWalletBalance"))),
        multi_assets_margin: account.get("multiAssetsMargin").and_then(|v| v.as_bool()),
    })
}

/// Marca nativa y total USD del respaldo defensivo de 4b.
#[doc(hidden)]
pub fn datos_margen_rest_v5(cuenta: &CuentaCartera) -> (u64, Option<f64>) {
    let marca_ms = cuenta
        .activos
        .iter()
        .filter_map(|a| a.update_time)
        .chain(
            cuenta
                .posiciones
                .iter()
                .flatten()
                .filter_map(|p| p.update_time),
        )
        .max()
        .unwrap_or_default();
    let total = (marca_ms > 0)
        .then(|| total_multiactivo_usd(cuenta))
        .flatten();
    (marca_ms, total)
}

fn total_multiactivo_usd(cuenta: &CuentaCartera) -> Option<f64> {
    // Se normaliza el total agregado en USD con USDTUSD al consumirlo.
    let total_usd = cuenta.total_margin_balance.filter(|v| v.is_finite())?;
    let posiciones = cuenta.posiciones.as_ref()?;
    let mut activos = std::collections::HashSet::new();
    if cuenta.multi_assets_margin != Some(true)
        || cuenta.activos.is_empty()
        || cuenta.activos.iter().any(|a| {
            a.activo.is_empty()
                || !activos.insert(a.activo.to_ascii_uppercase())
                || !a.wallet_balance.is_some_and(f64::is_finite)
        })
        || posiciones.iter().any(|p| {
            p.simbolo.is_empty()
                || !p.position_amt.is_some_and(f64::is_finite)
                || (p.position_amt != Some(0.0) && !p.unrealized_profit.is_some_and(f64::is_finite))
        })
    {
        return None;
    }
    Some(total_usd)
}

/// Rechazo del plano operativo de cartera. El 3a historico conserva su texto.
pub const RECHAZO_3A_CARTERA: &str = "ACCOUNT_EVIDENCE_INVALID: RECHAZO_3A_CARTERA";

/// Cuenta y habilitacion de margen autentica. marginAvailable es un permiso,
/// y availableBalance es un importe. El formato de la sombra F1 se conserva.
#[derive(Debug, Clone)]
pub struct CuentaUsoCartera {
    pub cuenta: CuentaCartera,
    /// Valor bruto de updateTime de la raiz. Su presencia no acredita un corte de instantanea.
    pub corte_cuenta_ms: Option<u64>,
    pub margen_inicial_total: Option<f64>,
    pub elegibilidad: std::collections::HashMap<String, bool>,
}

impl CuentaUsoCartera {
    /// Saldos, posiciones y disponible son de la misma instantánea:
    /// `availableBalance = totalMarginBalance - totalInitialMargin`, los tres en USD
    /// y con 8 decimales (cada uno aporta como mucho 1e-8 de redondeo).
    pub fn disponible_cuadra(&self) -> bool {
        let c = &self.cuenta;
        matches!(
            (c.available_balance, c.total_margin_balance, self.margen_inicial_total),
            (Some(libre), Some(margen), Some(inicial)) if (margen - inicial - libre).abs() <= 3e-8
        )
    }
}

pub fn parse_account_cartera_uso(texto: &str) -> Result<CuentaUsoCartera, String> {
    let cuenta = parse_account_cartera(texto)?;
    let wire: serde_json::Value =
        serde_json::from_str(texto).map_err(|e| format!("{RECHAZO_3A_CARTERA}: schema: {e}"))?;
    let multi = cuenta
        .multi_assets_margin
        .ok_or_else(|| format!("{RECHAZO_3A_CARTERA}: multiAssetsMargin ausente"))?;
    let filas = wire
        .get("assets")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("{RECHAZO_3A_CARTERA}: assets ausente"))?;
    let mut elegibilidad = std::collections::HashMap::new();
    let mut vistos = std::collections::HashSet::new();
    for (fila, activo) in filas.iter().zip(&cuenta.activos) {
        if activo.activo.is_empty() || !vistos.insert(activo.activo.to_ascii_uppercase()) {
            return Err(format!("{RECHAZO_3A_CARTERA}: activo ausente o duplicado"));
        }
        if multi {
            // Una fila activa sin permiso no puede presumirse elegible ni ignorarse.
            if let Some(permitido) = fila
                .get("marginAvailable")
                .and_then(serde_json::Value::as_bool)
            {
                elegibilidad.insert(activo.activo.clone(), permitido);
            }
        } else {
            elegibilidad.insert(activo.activo.clone(), activo.activo == ACTIVO_DE_MARGEN);
        }
    }
    if !cuenta.activos.iter().any(|a| a.activo == ACTIVO_DE_MARGEN) {
        return Err(format!("{RECHAZO_3A_CARTERA}: falta la fila de USDT"));
    }
    Ok(CuentaUsoCartera {
        cuenta,
        corte_cuenta_ms: u64_de_cuenta(wire.get("updateTime")),
        margen_inicial_total: numero_cuenta(wire.get("totalInitialMargin"))
            .filter(|x| x.is_finite()),
        elegibilidad,
    })
}

// Deserialize directly from the wire so repeated recognized keys remain errors.
// Unknown venue fields (such as rpiCommissionRate) are intentionally allowed.
#[derive(Deserialize)]
struct CommissionRateRow {
    symbol: String,
    #[serde(
        rename = "makerCommissionRate",
        deserialize_with = "crate::order_types::string_or_f64"
    )]
    maker: f64,
    #[serde(
        rename = "takerCommissionRate",
        deserialize_with = "crate::order_types::string_or_f64"
    )]
    taker: f64,
}

/// Require complete, finite commission evidence for the requested symbol.
/// Signed finite rates retain the existing consumer domain, including rebates;
/// this boundary does not validate a fee tier or impose a rate cap.
pub fn parse_commission_rates(text: &str, expected_symbol: &str) -> Result<(f64, f64), String> {
    if expected_symbol.is_empty() || expected_symbol.trim() != expected_symbol {
        return Err("COMMISSION_EVIDENCE_INVALID: expected symbol is empty or padded".into());
    }
    // Serde structs can also deserialize sequences; the endpoint requires an object.
    if !text.trim_start().starts_with('{') {
        return Err("COMMISSION_EVIDENCE_INVALID: expected an object".into());
    }
    let row: CommissionRateRow = serde_json::from_str(text)
        .map_err(|e| format!("COMMISSION_EVIDENCE_INVALID: schema: {e}"))?;
    if row.symbol != expected_symbol {
        return Err("COMMISSION_EVIDENCE_INVALID: symbol does not match request".into());
    }
    Ok((row.maker, row.taker))
}

/// Accepted means order evidence, not necessarily a fill (NEW is accepted).
/// Every query error, including -2013, is inconclusive: failure to retrieve an
/// order is not a certificate that no execution ever took place.
pub fn classify_query_result(
    symbol: &str,
    client_order_id: &str,
    result: Result<&OrderAck, &str>,
) -> OrderResolution {
    let Ok(ack) = result else {
        return OrderResolution::Timeout;
    };
    if symbol.is_empty()
        || client_order_id.is_empty()
        || ack.symbol != symbol
        || ack.client_order_id != client_order_id
        || ack.order_id == 0
        || !matches!(ack.side.as_str(), "BUY" | "SELL")
        || !ack.orig_qty.is_finite()
        || ack.orig_qty <= 0.0
        || !ack.executed_qty.is_finite()
        || ack.executed_qty < 0.0
        || ack.executed_qty > ack.orig_qty
    {
        return OrderResolution::Timeout;
    }
    match OrderStatus::parse(&ack.status) {
        OrderStatus::New if ack.executed_qty == 0.0 => OrderResolution::Accepted,
        OrderStatus::PartiallyFilled
            if ack.executed_qty > 0.0 && ack.executed_qty < ack.orig_qty =>
        {
            OrderResolution::Accepted
        }
        OrderStatus::Filled if ack.executed_qty == ack.orig_qty => OrderResolution::Accepted,
        OrderStatus::Rejected | OrderStatus::Expired | OrderStatus::Canceled => {
            if ack.executed_qty > 0.0 {
                OrderResolution::Accepted
            } else {
                OrderResolution::Rejected
            }
        }
        _ => OrderResolution::Timeout,
    }
}

/// Strict GET query boundary. Keep permissive OrderAck for legacy/internal POST
/// fixtures, but require the evidence used by this particular consumer on wire.
pub fn parse_query_order_response(body: &str, symbol: &str, id: &str) -> Result<OrderAck, String> {
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|e| format!("ORDER_EVIDENCE_INVALID: schema: {e}"))?;
    for field in [
        "symbol",
        "clientOrderId",
        "orderId",
        "side",
        "status",
        "origQty",
        "executedQty",
    ] {
        if value.get(field).is_none() {
            return Err(format!("ORDER_EVIDENCE_INVALID: missing {field}"));
        }
    }
    let ack: OrderAck = serde_json::from_value(value)
        .map_err(|e| format!("ORDER_EVIDENCE_INVALID: schema: {e}"))?;
    if classify_query_result(symbol, id, Ok(&ack)) == OrderResolution::Timeout {
        return Err("ORDER_EVIDENCE_INVALID: identity, quantity or status inconsistent".into());
    }
    Ok(ack)
}

/// A replacement order is safe only after the maker cannot execute any more.
/// A successful GET returning NEW/PARTIALLY_FILLED does NOT confirm cancel.
pub fn terminal_maker_executed_quantity(
    symbol: &str,
    id: &str,
    ack: &OrderAck,
) -> Result<f64, String> {
    if classify_query_result(symbol, id, Ok(ack)) == OrderResolution::Timeout
        || !matches!(
            OrderStatus::parse(&ack.status),
            OrderStatus::Filled
                | OrderStatus::Canceled
                | OrderStatus::Expired
                | OrderStatus::Rejected
        )
    {
        return Err(
            "MAKER_CHASE_UNVERIFIED: maker identity/fills/terminal state not established".into(),
        );
    }
    Ok(ack.executed_qty)
}

#[cfg(test)]
mod cartera_identidad_tests {
    // Movida desde puente_cuenta.rs (cartera2a_tests): usa el parser de este
    // modulo y los contratos capital_* montan puente_cuenta.rs suelto con
    // #[path], donde este modulo no existe.
    use crate::colateral_index::CatalogoColateral;
    use crate::puente_cuenta::{FilaSaldoActivo, LecturaCartera, PuenteCuenta};
    use std::time::Duration;

    /// Cuenta 100 % USDT: EQUITY_CARTERA == equity USDT de hoy (to_bits).
    #[test]
    fn cartera_identidad_usdt_to_bits() {
        let p = PuenteCuenta::new();
        // Plano operativo: saldo 1000, sin posiciones.
        let ticket = p.ticket();
        let lectura_ops = super::parse_account_lectura(
            r#"{"assets":[{"asset":"USDT","walletBalance":"1000","updateTime":1700000000000}],"positions":[],"totalWalletBalance":"1000","multiAssetsMargin":false}"#,
        )
        .expect("lectura ops");
        let equity_ops = p
            .observar_rest(ticket, &lectura_ops.1)
            .expect("rest ops")
            .equity;

        p.observar_cartera_rest(&LecturaCartera {
            activos: vec![(
                "USDT".to_string(),
                FilaSaldoActivo {
                    wallet_balance: Some(1_000.0),
                    ..FilaSaldoActivo::default()
                },
            )],
            posiciones: Some(Vec::new()),
        });
        let catalogo =
            CatalogoColateral::con_ventanas(Duration::from_secs(60), Duration::from_secs(60));
        let obs = p.observacion_cartera(&catalogo).expect("obs");
        let eq_cartera = obs.equity.expect("observacion_cartera sin equity");
        assert!(obs.completa);
        assert_eq!(eq_cartera.to_bits(), equity_ops.to_bits());
    }
}
