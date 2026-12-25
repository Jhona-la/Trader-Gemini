use serde_json::Value;

/// Domain validation of exchange OHLCV strings, not an outlier or alpha filter.
/// Preserves valid observations exactly. Time ordering/closure is a separate contract.
fn parse_warmup_kline(kline: &[Value]) -> Option<[f64; 5]> {
    if kline.len() < 6 {
        return None;
    }
    let parse = |index: usize| kline[index].as_str()?.parse::<f64>().ok();
    let bar = [parse(1)?, parse(2)?, parse(3)?, parse(4)?, parse(5)?];
    let [o, h, l, c, v] = bar;
    (bar.iter().all(|value| value.is_finite())
        && l > 0.0
        && v >= 0.0
        && l <= o
        && o <= h
        && l <= c
        && c <= h)
        .then_some(bar)
}

/// Ventana maxima desde la apertura de la ultima vela 1m en Testnet (10 min).
pub const MAX_EDAD_ULTIMA_VELA_WARMUP_MS: u64 = 10 * 60 * 1_000;

/// Parsea una vela de warmup preservando su `openTime` (ms UTC) junto al OHLCV.
pub fn parse_warmup_kline_con_apertura(kline: &[Value]) -> Option<(u64, [f64; 5])> {
    let open_time_ms = kline.first().and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_i64().and_then(|n| u64::try_from(n).ok()))
    })?;
    let bar = parse_warmup_kline(kline)?;
    Some((open_time_ms, bar))
}

/// Devuelve `true` si la ultima vela existe y abrio hace <= 10 minutos respecto a
/// `ahora_ms` (saturating_sub evita falsos rechazos por adelanto leve de reloj).
pub fn ultima_vela_abrio_en_ventana(ultimo_open_time_ms: Option<u64>, ahora_ms: u64) -> bool {
    let Some(open_ms) = ultimo_open_time_ms else {
        return false;
    };
    ahora_ms.saturating_sub(open_ms) <= MAX_EDAD_ULTIMA_VELA_WARMUP_MS
}

/// Extrae `serverTime` (si viene) y los simbolos en estado `TRADING` desde JSON de
/// `/fapi/v1/exchangeInfo`. Devuelve `None` si falta el arreglo `symbols` (error o HTML).
pub fn simbolos_trading_de_exchange_info(
    json: &Value,
) -> Option<(Option<u64>, std::collections::HashSet<String>)> {
    let arr = json.get("symbols")?.as_array()?;
    let server_time = json.get("serverTime").and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_i64().and_then(|n| u64::try_from(n).ok()))
    });
    let mut trading = std::collections::HashSet::with_capacity(arr.len());
    for entry in arr {
        let Some(sym) = entry.get("symbol").and_then(|v| v.as_str()) else {
            continue;
        };
        let status = entry.get("status").and_then(|v| v.as_str()).unwrap_or("");
        if status.eq_ignore_ascii_case("TRADING") {
            trading.insert(sym.to_ascii_uppercase());
        }
    }
    Some((server_time, trading))
}

/// Extrae el codigo numerico de error de Binance (ej. `-1121` = Invalid symbol).
pub fn codigo_error_binance(json: &Value) -> Option<i64> {
    json.get("code").and_then(|v| v.as_i64())
}

/// Decision del warmup por simbolo: conservar en `historical_klines` o excluir en Testnet.
#[derive(Debug, Clone, PartialEq)]
pub enum ResultadoWarmupSimbolo {
    /// Conservar barras en `historical_klines` (vacio solo si hubo fallo transitorio).
    Conservar(Vec<[f64; 5]>),
    /// Simbolo no listado en Testnet o con ultima vela (> 10 min): fuera de roster y sonda.
    ExcluirTestnet(String),
}

/// Evalua la respuesta JSON de `/fapi/v1/klines` para un simbolo sin estado de red.
pub fn evaluar_klines_warmup_json(
    usa_testnet: bool,
    json: &Value,
    ahora_ms: u64,
) -> (ResultadoWarmupSimbolo, usize) {
    match json {
        Value::Array(klines) => {
            let mut klines_vec = Vec::with_capacity(klines.len());
            let mut ultimo_open_time_ms: Option<u64> = None;
            for k in klines {
                if let Value::Array(kline_arr) = k
                    && let Some((open_ms, bar)) = parse_warmup_kline_con_apertura(kline_arr)
                {
                    ultimo_open_time_ms =
                        Some(ultimo_open_time_ms.map_or(open_ms, |p| p.max(open_ms)));
                    klines_vec.push(bar);
                }
            }
            let rejected = klines.len().saturating_sub(klines_vec.len());
            if usa_testnet && !ultima_vela_abrio_en_ventana(ultimo_open_time_ms, ahora_ms) {
                let motivo = match ultimo_open_time_ms {
                    None => "sin velas validas en Testnet".to_string(),
                    Some(open_ms) => format!(
                        "ultima vela abrio hace {} ms (> {} ms)",
                        ahora_ms.saturating_sub(open_ms),
                        MAX_EDAD_ULTIMA_VELA_WARMUP_MS
                    ),
                };
                return (ResultadoWarmupSimbolo::ExcluirTestnet(motivo), rejected);
            }
            (ResultadoWarmupSimbolo::Conservar(klines_vec), rejected)
        }
        _ => {
            if usa_testnet && codigo_error_binance(json) == Some(-1121) {
                return (
                    ResultadoWarmupSimbolo::ExcluirTestnet(
                        "Binance Testnet devolvio -1121 (simbolo no listado)".to_string(),
                    ),
                    0,
                );
            }
            (ResultadoWarmupSimbolo::Conservar(Vec::new()), 0)
        }
    }
}

/// Filtra `symbols` tras el warmup cuando `usa_testnet` es true: todo simbolo ausente
/// de `historical_klines` sale del roster operativo y devuelve los excluidos en orden.
pub fn filtrar_roster_operativo_testnet(
    usa_testnet: bool,
    symbols: &[String],
    historical_klines: &std::collections::HashMap<String, Vec<[f64; 5]>>,
) -> (Vec<String>, Vec<String>) {
    if !usa_testnet {
        return (symbols.to_vec(), Vec::new());
    }
    let mut operativos = Vec::with_capacity(symbols.len());
    let mut excluidos = Vec::new();
    for sym in symbols {
        if historical_klines.contains_key(sym) {
            operativos.push(sym.clone());
        } else {
            excluidos.push(sym.clone());
        }
    }
    (operativos, excluidos)
}

fn ahora_warmup_ms(server_time_base_ms: Option<u64>, desde: std::time::Instant) -> u64 {
    if let Some(st) = server_time_base_ms {
        let elapsed = u64::try_from(desde.elapsed().as_millis()).unwrap_or(u64::MAX);
        st.saturating_add(elapsed)
    } else {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }
}

/// CORR-A2 (N1 CODEX2, hallazgo A2): el cliente HTTP del calentamiento. No sigue 3xx y un fallo
/// del builder es un error (sin respaldo a `Client::new()`).
pub fn cliente_de_calentamiento() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        .timeout(std::time::Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())
}

fn warmup_rest_base(usa_testnet: bool) -> &'static str {
    if usa_testnet {
        "https://testnet.binancefuture.com"
    } else {
        "https://fapi.binance.com"
    }
}

/// URL REST de `exchangeInfo` del mismo venue elegido para el calentamiento.
pub fn warmup_exchange_info_url(usa_testnet: bool) -> String {
    format!("{}/fapi/v1/exchangeInfo", warmup_rest_base(usa_testnet))
}

/// CL-156 (G021 de Línea G) — URL de las K-lines REST del calentamiento en
/// el venue del proceso: testnet si el host eligió testnet para el cliente
/// REST y el ejecutor (`USE_TESTNET=true`), mainnet si no. Misma base que el
/// ejecutor (`executor.rs`); el WS de testnet es `stream.binancefuture.com`.
/// Antes el calentamiento vivo fijaba `fapi.binance.com` y en testnet
/// sembraba Hurst, FFT, multifractal y σ̂ con la serie de otro mercado.
///
/// CORR-A1: pública para que el plan de transportes del perfil
/// (`quantum_engine::transportes_perfil`) enumere el MISMO destino que usa el calentamiento.
pub fn warmup_klines_url(usa_testnet: bool, symbol: &str, limit: usize) -> String {
    let base = warmup_rest_base(usa_testnet);
    format!("{base}/fapi/v1/klines?symbol={symbol}&interval=1m&limit={limit}")
}

#[cfg(test)]
mod audit_xiii_tests {
    use super::*;

    #[test]
    fn warmup_rejects_nonfinite_and_malformed_fields() {
        for field in 1..=5 {
            for invalid in ["NaN", "inf", "-inf", "invalid"] {
                let mut bar = serde_json::json!([1000, "10", "12", "9", "11", "2"])
                    .as_array()
                    .unwrap()
                    .clone();
                bar[field] = Value::String(invalid.into());
                assert!(
                    parse_warmup_kline(&bar).is_none(),
                    "field={field} value={invalid}"
                );
            }
        }
    }

    #[test]
    fn warmup_requires_true_ohlc_geometry_and_nonnegative_volume() {
        for bad in [
            serde_json::json!([1000, "13", "12", "9", "11", "2"]),
            serde_json::json!([1000, "8", "12", "9", "11", "2"]),
            serde_json::json!([1000, "10", "12", "-1", "11", "2"]),
            serde_json::json!([1000, "10", "12", "9", "11", "-2"]),
        ] {
            assert!(
                parse_warmup_kline(bad.as_array().unwrap()).is_none(),
                "{bad}"
            );
        }
    }

    #[test]
    fn warmup_preserves_valid_market_values_including_zero_volume() {
        let bar = serde_json::json!([1000, "10", "12", "9", "11", "0"]);
        assert_eq!(
            parse_warmup_kline(bar.as_array().unwrap()),
            Some([10.0, 12.0, 9.0, 11.0, 0.0])
        );
        assert_eq!(parse_warmup_kline(&[]), None);
    }

    /// CL-156 (G021) — en testnet las K-lines salen de testnet; en mainnet
    /// la URL es la de siempre, byte a byte.
    #[test]
    fn cl156_warmup_klines_url_sigue_al_venue() {
        assert_eq!(
            warmup_klines_url(true, "1000SHIBUSDT", 1000),
            "https://testnet.binancefuture.com/fapi/v1/klines?symbol=1000SHIBUSDT&interval=1m&limit=1000"
        );
        assert_eq!(
            warmup_klines_url(false, "1000SHIBUSDT", 1000),
            "https://fapi.binance.com/fapi/v1/klines?symbol=1000SHIBUSDT&interval=1m&limit=1000"
        );
    }

    /// CL-37 — el universo de arranque sale en la grafía canónica, sin
    /// duplicados y dentro de la capacidad del arena: es el mapa slot↔símbolo
    /// que comparten host, núcleo, riesgo y reserva durante toda la sesión.
    #[tokio::test]
    async fn cl37_universo_de_arranque_canonico_unico_y_dentro_de_capacidad() {
        let (_, syms) = SystemDiagnostics::execute_phase_1_and_2(false)
            .await
            .expect("bootloader");
        assert!(!syms.is_empty() && syms.len() <= quantum_arena::state::MAX_COINS);
        let mut vistos = std::collections::HashSet::new();
        for s in &syms {
            assert!(
                !s.is_empty() && s.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()),
                "{s}: el universo debe ir en MAYÚSCULAS ASCII (grafía de models/ y del registro)"
            );
            assert!(vistos.insert(s.clone()), "{s} duplicado");
        }
    }
}

/// CL-123 — EL ROSTER DEL MOTOR, con el nombre que el símbolo tiene en
/// futuros USDⓈ-M de Binance, en MAYÚSCULAS (CL-37: la grafía del registro y
/// de `models/`; los streams del WS se construyen aparte en minúsculas). Es
/// la única lista: el generador de cópulas (`copulas_manifest`) la usa tal
/// cual, así que sus claves son las del roster.
///
/// SHIB cotiza en USDⓈ-M como `1000SHIBUSDT` (mil unidades por contrato).
/// Antes el roster decía `shibusdt`, que no existe en futuros: esa moneda no
/// recibía datos.
pub const ROSTER: &[&str] = &[
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT",
    "1000SHIBUSDT", "DOTUSDT", "LINKUSDT", "POLUSDT", "LTCUSDT", "BCHUSDT", "ATOMUSDT",
    "UNIUSDT", "XLMUSDT", "NEARUSDT", "ICPUSDT", "FILUSDT", "VETUSDT", "AVAXUSDT",
    "OPUSDT", "APTUSDT", "ARBUSDT", "RENDERUSDT", "LDOUSDT",
];

/// Resultado medido de la fase 4 de arranque: Brier fuera de muestra sobre
/// los klines reales del warmup, con el numero real de pasadas completadas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResultadoEntrenamientoFase4 {
    pub metrica: f64,
    pub epochs_efectivas: u32,
    pub muestras_entrenamiento: usize,
    pub muestras_validacion: usize,
    pub particion: &'static str,
    pub embargo_muestras: usize,
    /// Fraccion de y = 1 en train_z (tasa base del train).
    pub tasa_base_train: f64,
    /// Brier de la prediccion climatologica (constante = tasa_base_train)
    /// sobre la MISMA validacion que `metrica`.
    pub brier_referencia: f64,
    /// Skill = 1 - brier_oos / brier_referencia; None si la referencia no es
    /// finita o no es > 0 (p. ej. validacion sin positivos).
    pub skill_brier: Option<f64>,
}

const FASE4_LOOKBACK: usize = 2;
/// Horizonte de la etiqueta: `y` compara el cierre de la barra `i + horizonte`
/// con el de la barra `i` (hoy 1 barra).
const FASE4_HORIZONTE_ETIQUETA: usize = 1;
/// Embargo entre train y validacion, en muestras. La ultima muestra de train
/// usa como etiqueta la barra `i + horizonte`, que es la primera barra de
/// retorno (`r1`) de la primera muestra de validacion: sin embargo ambas
/// compartian 1 barra. Se descartan las primeras `FASE4_LOOKBACK +
/// FASE4_HORIZONTE_ETIQUETA` muestras del bloque de validacion para que ningun
/// par train/validacion comparta barras.
const FASE4_EMBARGO: usize = FASE4_LOOKBACK + FASE4_HORIZONTE_ETIQUETA;
const FASE4_PARTICION: &str = "mitad_temporal_por_simbolo_con_embargo";

#[derive(Clone, Copy)]
struct MuestraFase4 {
    x: [f64; 3],
    y: f64,
}

// Orden de velas verificado: `historical_klines` se llena en
// `execute_phase_3_warmup` (este archivo) desde klines REST con layout
// `[openTime, open, high, low, close, volume, ...]` (comentario en el bucle de
// parseo) a traves de `parse_warmup_kline` (linea 5), que produce
// `[f64; 5] = [open, high, low, close, volume]`. Por tanto `b[1]` = high,
// `b[2]` = low y `b[3]` = close: el uso de abajo es correcto y no se toca.
fn fase4_muestras_simbolo(barras: &[[f64; 5]]) -> Vec<MuestraFase4> {
    let mut out = Vec::new();
    let n = barras.len();
    if n < FASE4_LOOKBACK + FASE4_HORIZONTE_ETIQUETA + 1 {
        return out;
    }
    for i in FASE4_LOOKBACK..n.saturating_sub(FASE4_HORIZONTE_ETIQUETA) {
        let (Some(b0), Some(b1), Some(b2), Some(bn)) = (
            barras.get(i),
            barras.get(i - 1),
            barras.get(i - 2),
            barras.get(i + FASE4_HORIZONTE_ETIQUETA),
        ) else {
            continue;
        };
        let (c0, c1, c2, cn) = (b0[3], b1[3], b2[3], bn[3]);
        if !(c0.is_finite() && c1.is_finite() && c2.is_finite() && cn.is_finite())
            || c0 <= 0.0
            || c1 <= 0.0
            || c2 <= 0.0
            || cn <= 0.0
        {
            continue;
        }
        let r1 = (c0 / c1).ln();
        let r2 = (c1 / c2).ln();
        let rango = (b0[1] - b0[2]) / c0;
        if !(r1.is_finite() && r2.is_finite() && rango.is_finite()) {
            continue;
        }
        out.push(MuestraFase4 {
            x: [r1, r2, rango],
            y: if cn > c0 { 1.0 } else { 0.0 },
        });
    }
    out
}

fn fase4_orden_simbolos(
    symbols: &[String],
    historical_klines: &std::collections::HashMap<String, Vec<[f64; 5]>>,
) -> Vec<String> {
    let mut orden = Vec::new();
    let mut vistos = std::collections::HashSet::new();
    for s in symbols {
        if historical_klines.contains_key(s) && vistos.insert(s.clone()) {
            orden.push(s.clone());
        }
    }
    let mut extras: Vec<String> = historical_klines
        .keys()
        .filter(|k| !vistos.contains(k.as_str()))
        .cloned()
        .collect();
    extras.sort();
    orden.extend(extras);
    orden
}

fn fase4_media_escala(train: &[MuestraFase4]) -> Option<([f64; 3], [f64; 3])> {
    if train.is_empty() {
        return None;
    }
    let n = train.len() as f64;
    let mut suma = [0.0; 3];
    let mut suma2 = [0.0; 3];
    for m in train {
        for j in 0..3 {
            let x = m.x[j];
            suma[j] += x;
            suma2[j] += x * x;
        }
    }
    let mut media = [0.0; 3];
    let mut escala = [1.0; 3];
    for j in 0..3 {
        let mu = suma[j] / n;
        let var = (suma2[j] / n - mu * mu).max(0.0);
        let sd = var.sqrt();
        media[j] = mu;
        if sd.is_finite() && sd > 0.0 {
            escala[j] = sd;
        }
    }
    Some((media, escala))
}

fn fase4_normalizar(m: &MuestraFase4, media: &[f64; 3], escala: &[f64; 3]) -> Option<[f64; 3]> {
    let mut z = [0.0; 3];
    for j in 0..3 {
        let v = (m.x[j] - media[j]) / escala[j];
        if !v.is_finite() {
            return None;
        }
        z[j] = v;
    }
    Some(z)
}

fn fase4_sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

// --- LEGACY SYSTEM DIAGNOSTICS FOR MAIN ENGINE COMPATIBILITY ---
pub struct SystemDiagnostics;

impl SystemDiagnostics {
    /// F1-064 (Ola Ω172): Carga y valida el universo dinámico persistido por `symbol_manager`.
    ///
    /// Valida rigurosamente:
    /// 1. Existencia y formato JSON de `dynamic_config.json`.
    /// 2. Capacidad estricta: `0 < symbols.len() <= quantum_arena::state::MAX_COINS`.
    /// 3. Grafía canónica ASCII mayúscula y sin duplicados.
    /// 4. Disciplina de Roster B3.37: Cada símbolo propuesto debe poseer un modelo activo
    ///    en `models/{SYM}_MOTOR.json` o pertenecer al `ROSTER` canónico fundacional.
    /// 5. Backfill seguro: Si el filtro de modelos reduce la lista por debajo del tamaño de `ROSTER`,
    ///    se completan las plazas con los incumbentes canónicos de `ROSTER` para evitar huecos en la sesión.
    pub fn load_validated_dynamic_universe(
        dynamic_config_path: &std::path::Path,
        models_dir: &std::path::Path,
    ) -> Option<Vec<String>> {
        if !dynamic_config_path.exists() {
            return None;
        }

        let content = std::fs::read_to_string(dynamic_config_path).ok()?;
        let parsed: serde_json::Value = serde_json::from_str(&content).ok()?;
        let raw_symbols = parsed.get("symbols")?.as_array()?;

        if raw_symbols.is_empty() {
            return None;
        }

        // 1. Cargar conjunto de modelos disponibles en models/{SYM}_MOTOR.json
        let mut model_roster = std::collections::HashSet::new();
        if let Ok(entries) = std::fs::read_dir(models_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.ends_with("_MOTOR.json") && !name.contains("_CANDIDATE") {
                    let sym = name.trim_end_matches("_MOTOR.json").to_string();
                    if !sym.is_empty() {
                        model_roster.insert(sym.to_ascii_uppercase());
                    }
                }
            }
        }

        let roster_set: std::collections::HashSet<&str> = ROSTER.iter().copied().collect();

        // 2. Filtrar y deduplicar respetando mayúsculas y disciplina de modelos
        let mut validated = Vec::with_capacity(quantum_arena::state::MAX_COINS);
        let mut seen = std::collections::HashSet::new();

        for item in raw_symbols {
            if validated.len() >= quantum_arena::state::MAX_COINS {
                break;
            }
            if let Some(s) = item.as_str() {
                let sym_upper = s.trim().to_ascii_uppercase();
                if !sym_upper.is_empty()
                    && sym_upper.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
                    && seen.insert(sym_upper.clone())
                {
                    // Aceptar si tiene modelo validado O si está en ROSTER canónico
                    if model_roster.contains(&sym_upper) || roster_set.contains(sym_upper.as_str()) {
                        validated.push(sym_upper);
                    }
                }
            }
        }

        if validated.is_empty() {
            return None;
        }

        // 3. Backfill desde ROSTER si faltan plazas para mantener continuidad
        if validated.len() < ROSTER.len() {
            for &r in ROSTER {
                if validated.len() >= ROSTER.len() || validated.len() >= quantum_arena::state::MAX_COINS {
                    break;
                }
                let sym = r.to_string();
                if seen.insert(sym.clone()) {
                    validated.push(sym);
                }
            }
        }

        Some(validated)
    }

    pub async fn execute_phase_1_and_2(
        is_demo: bool,
    ) -> Result<(i64, Vec<String>), Box<dyn std::error::Error>> {
        // En tests o modo demo con intención de aislamiento, si no hay dynamic config validado, o is_demo,
        // devolvemos el ROSTER canónico intacto (garantiza compatibilidad 100% con cf5_roster).
        if !is_demo {
            let dynamic_path = std::path::Path::new("data/dynamic_config.json");
            let models_dir = std::path::Path::new("models");
            if let Some(syms) = Self::load_validated_dynamic_universe(dynamic_path, models_dir) {
                return Ok((0, syms));
            }
        }
        Ok((0, ROSTER.iter().map(|s| s.to_string()).collect()))
    }

    /// X-017 (REHAB-6): OHLCV COMPLETO por kline — antes solo closes con
    /// banda sintética ±0.05% y volumen fijo 10: v_t (volatilidad de rango)
    /// quedaba clavado en ~0.1% y el ATR vivo des-calibraba los stops por
    /// horas (get_atr_pct alimenta el sizing en vivo).
    ///
    /// CL-156 (G021): `usa_testnet` es el venue que el host eligió para el
    /// cliente REST y el ejecutor (`is_testnet`); las K-lines salen de ese
    /// mismo venue (`warmup_klines_url`). No es el modo demo: SHADOW_MODE y
    /// BINANCE_USE_DEMO operan papel contra mainnet.
    pub async fn execute_phase_3_warmup(
        usa_testnet: bool,
        symbols: &[String],
    ) -> std::collections::HashMap<String, Vec<[f64; 5]>> {
        let mut map = std::collections::HashMap::new();
        // CORR-A2: sin respaldo a `Client::new()` (que sigue 3xx) y sin seguir redirecciones; si
        // el cliente no se construye no hay calentamiento REST (series frias, sin otro cliente).
        let client = match cliente_de_calentamiento() {
            Ok(c) => c,
            Err(e) => {
                eprintln!(
                    "Warmup: cliente REST no construible ({e}); sin calentamiento (sin respaldo)."
                );
                return map;
            }
        };
        let mut trading_testnet: Option<std::collections::HashSet<String>> = None;
        let mut server_time_base_ms: Option<u64> = None;
        let mut ex_t0 = std::time::Instant::now();
        if usa_testnet {
            let ex_url = warmup_exchange_info_url(usa_testnet);
            match quantum_arena::freno_binance::leer(client.get(&ex_url)).await {
                Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
                    Ok(ex_json) => match simbolos_trading_de_exchange_info(&ex_json) {
                        Some((st, trading)) => {
                            if let Some(filas) = ex_json["symbols"].as_array() {
                                quantum_arena::symbol_registry::publicar_entregas(
                                    usa_testnet,
                                    filas.iter().filter_map(|s| {
                                        Some((s["symbol"].as_str()?, s["deliveryDate"].as_u64()))
                                    }),
                                );
                            }
                            ex_t0 = std::time::Instant::now();
                            server_time_base_ms = st;
                            trading_testnet = Some(trading);
                        }
                        None => telemetry_server::telemetry_log!(
                            "[WARMUP][TESTNET] {}",
                            "exchangeInfo sin simbolos validos; validando por klines."
                        ),
                    },
                    Err(e) => telemetry_server::telemetry_log!(
                        "[WARMUP][TESTNET] {}: {e}; validando por klines.",
                        "error JSON en exchangeInfo"
                    ),
                },
                Ok(resp) => telemetry_server::telemetry_log!(
                    "[WARMUP][TESTNET] exchangeInfo HTTP {}; validando por klines.",
                    resp.status()
                ),
                Err(e) => telemetry_server::telemetry_log!(
                    "[WARMUP][TESTNET] error red en exchangeInfo ({e}); validando por klines."
                ),
            }
        }
        let limit = 1000;

        for symbol in symbols {
            if usa_testnet
                && let Some(ref trading) = trading_testnet
                && !trading.contains(&symbol.to_ascii_uppercase())
            {
                telemetry_server::telemetry_log!(
                    "[WARMUP][TESTNET] {} excluido ({}): {}",
                    symbol,
                    "roster y sonda",
                    "no listado TRADING en Testnet"
                );
                continue;
            }
            let url = warmup_klines_url(usa_testnet, &symbol.to_uppercase(), limit);
            match quantum_arena::freno_binance::leer(client.get(&url)).await {
                Ok(resp) => match resp.json::<Value>().await {
                    Ok(json) => {
                        let ahora_ms = ahora_warmup_ms(server_time_base_ms, ex_t0);
                        let (res, rejected) =
                            evaluar_klines_warmup_json(usa_testnet, &json, ahora_ms);
                        if rejected > 0 {
                            eprintln!(
                                "Warmup {symbol}: {rejected} klines rejected by OHLCV validation."
                            );
                        }
                        match res {
                            ResultadoWarmupSimbolo::Conservar(klines_vec) => {
                                map.insert(symbol.clone(), klines_vec);
                            }
                            ResultadoWarmupSimbolo::ExcluirTestnet(motivo) => {
                                telemetry_server::telemetry_log!(
                                    "[WARMUP][TESTNET] {} excluido ({}): {}",
                                    symbol,
                                    "roster y sonda",
                                    motivo
                                );
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("Warmup {symbol}: JSON invalido en klines ({e}).");
                        map.insert(symbol.clone(), Vec::new());
                    }
                },
                Err(e) => {
                    eprintln!("Warmup {symbol}: fallo HTTP en klines ({e}).");
                    map.insert(symbol.clone(), Vec::new());
                }
            }
            tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
        }
        map
    }

    /// FASE 4: entrenza una regresion logistica pequena sobre las muestras de
    /// direccion del warmup y mide Brier fuera de muestra. Devuelve None
    /// (honesto) si no hay datos suficientes o la metrica no es finita.
    pub async fn execute_phase_4_training(
        symbols: &[String],
        historical_klines: &std::collections::HashMap<String, Vec<[f64; 5]>>,
        lr: f64,
        epochs: usize,
    ) -> Option<ResultadoEntrenamientoFase4> {
        if epochs == 0 || !lr.is_finite() || lr <= 0.0 || historical_klines.is_empty() {
            return None;
        }

        let mut train: Vec<MuestraFase4> = Vec::new();
        let mut validacion: Vec<MuestraFase4> = Vec::new();
        for sym in fase4_orden_simbolos(symbols, historical_klines) {
            let Some(barras) = historical_klines.get(&sym) else {
                continue;
            };
            let muestras = fase4_muestras_simbolo(barras);
            let mitad = muestras.len() / 2;
            // Embargo: las primeras FASE4_EMBARGO muestras del bloque de
            // validacion se descartan (ver constante FASE4_EMBARGO).
            let inicio_validacion = mitad.saturating_add(FASE4_EMBARGO);
            for (idx, m) in muestras.into_iter().enumerate() {
                if idx < mitad {
                    train.push(m);
                } else if idx >= inicio_validacion {
                    validacion.push(m);
                }
            }
        }
        if train.len() < crate::calibration::MIN_OBS_BRIER
            || validacion.len() < crate::calibration::MIN_OBS_BRIER
        {
            return None;
        }
        let (media, escala) = fase4_media_escala(&train)?;
        let train_z: Vec<([f64; 3], f64)> = train
            .iter()
            .filter_map(|m| fase4_normalizar(m, &media, &escala).map(|z| (z, m.y)))
            .collect();
        let val_z: Vec<([f64; 3], f64)> = validacion
            .iter()
            .filter_map(|m| fase4_normalizar(m, &media, &escala).map(|z| (z, m.y)))
            .collect();
        if train_z.len() < crate::calibration::MIN_OBS_BRIER
            || val_z.len() < crate::calibration::MIN_OBS_BRIER
        {
            return None;
        }

        let mut pesos = [0.0; 3];
        let mut sesgo = 0.0;
        for _ in 0..epochs {
            for (x, y) in &train_z {
                let z = sesgo
                    + pesos
                        .iter()
                        .zip(x.iter())
                        .map(|(w, xi)| w * xi)
                        .sum::<f64>();
                let err = fase4_sigmoid(z) - *y;
                for (w, xi) in pesos.iter_mut().zip(x.iter()) {
                    *w -= lr * err * xi;
                }
                sesgo -= lr * err;
            }
            if !(pesos.iter().all(|w| w.is_finite()) && sesgo.is_finite()) {
                return None;
            }
        }

        let mut pares = Vec::with_capacity(val_z.len());
        for (x, y) in &val_z {
            let z = sesgo
                + pesos
                    .iter()
                    .zip(x.iter())
                    .map(|(w, xi)| w * xi)
                    .sum::<f64>();
            let p = fase4_sigmoid(z);
            if p.is_finite() {
                pares.push((p, *y));
            }
        }
        let (metrica, n_validas) = crate::calibration::brier_score(&pares);
        if n_validas < crate::calibration::MIN_OBS_BRIER || !metrica.is_finite() {
            return None;
        }

        // Referencia y skill: la tasa base es la fraccion de y = 1 en train_z
        // y el Brier de referencia es el de la prediccion constante igual a
        // esa tasa sobre la MISMA validacion (mismos pares y de val_z).
        let tasa_base_train = if train_z.is_empty() {
            0.0
        } else {
            train_z.iter().filter(|(_, y)| *y == 1.0).count() as f64 / train_z.len() as f64
        };
        let pares_referencia: Vec<(f64, f64)> =
            val_z.iter().map(|(_, y)| (tasa_base_train, *y)).collect();
        let (brier_referencia, _) = crate::calibration::brier_score(&pares_referencia);
        let skill_brier = if brier_referencia.is_finite() && brier_referencia > 0.0 {
            Some(1.0 - metrica / brier_referencia)
        } else {
            None
        };

        Some(ResultadoEntrenamientoFase4 {
            metrica,
            epochs_efectivas: epochs.min(u32::MAX as usize) as u32,
            muestras_entrenamiento: train_z.len(),
            muestras_validacion: n_validas,
            particion: FASE4_PARTICION,
            embargo_muestras: FASE4_EMBARGO,
            tasa_base_train,
            brier_referencia,
            skill_brier,
        })
    }

    pub fn execute_phase_6_hft() {
        println!(
            "🚀 [HFT IGNITION] SystemDiagnostics::execute_phase_6_hft called. Ignition sequence started."
        );
    }
}

#[cfg(test)]
mod fase4_tests {
    use super::*;
    use crate::evidencia_ignicion::{EvidenciaIgnicion, Venue, VeredictoDarwin};

    fn mapa_planas(
        n: usize,
    ) -> (
        Vec<String>,
        std::collections::HashMap<String, Vec<[f64; 5]>>,
    ) {
        let symbols = vec!["TESTUSDT".to_string()];
        let mut map = std::collections::HashMap::new();
        map.insert("TESTUSDT".to_string(), vec![[1.0, 1.0, 1.0, 1.0, 1.0]; n]);
        (symbols, map)
    }

    /// Serie sintetica con patron predecible: los cierres alternan subida y
    /// bajada de la misma proporcion, asi que la direccion de la barra
    /// siguiente es la contraria a `r1`. Las velas OHLCV se construyen
    /// coherentes (open = cierre anterior, high/low = max/min).
    fn mapa_alternante(
        n: usize,
    ) -> (
        Vec<String>,
        std::collections::HashMap<String, Vec<[f64; 5]>>,
    ) {
        let symbols = vec!["ALTUSDT".to_string()];
        let mut cierres = Vec::with_capacity(n);
        let mut cierre = 100.0f64;
        cierres.push(cierre);
        for i in 1..n {
            let signo = if i % 2 == 0 { -1.0 } else { 1.0 };
            cierre *= 1.0 + signo * 0.01;
            cierres.push(cierre);
        }
        let mut barras = Vec::with_capacity(n);
        let mut apertura_previa: Option<f64> = None;
        for &cierre in &cierres {
            let apertura = apertura_previa.unwrap_or(cierre);
            apertura_previa = Some(cierre);
            let (high, low) = if apertura >= cierre {
                (apertura, cierre)
            } else {
                (cierre, apertura)
            };
            barras.push([apertura, high, low, cierre, 1.0]);
        }
        let mut map = std::collections::HashMap::new();
        map.insert("ALTUSDT".to_string(), barras);
        (symbols, map)
    }

    #[tokio::test]
    async fn fase4_brier_coincide_con_la_formula_en_datos_constantes() {
        let n_barras = 600;
        let (symbols, map) = mapa_planas(n_barras);
        let res = SystemDiagnostics::execute_phase_4_training(&symbols, &map, 1e-300, 3)
            .await
            .expect("fase4 con datos suficientes");
        assert_eq!(res.metrica.to_bits(), 0.25f64.to_bits());
        assert_eq!(res.epochs_efectivas, 3);
        // Embargo: con n_barras, muestras = barras - lookback - horizonte;
        // validacion = muestras - mitad - FASE4_EMBARGO (todo con constantes).
        let n_muestras = n_barras - FASE4_LOOKBACK - FASE4_HORIZONTE_ETIQUETA;
        let mitad = n_muestras / 2;
        assert_eq!(res.muestras_entrenamiento, mitad);
        assert_eq!(res.muestras_validacion, n_muestras - mitad - FASE4_EMBARGO);
        assert_eq!(res.embargo_muestras, FASE4_EMBARGO);
        assert_eq!(res.particion, FASE4_PARTICION);
        // Referencia en datos constantes: todas las y = 0, la tasa base es 0
        // y el Brier de referencia es 0, asi que skill es None (la formula
        // no divide por una referencia nula).
        assert_eq!(res.tasa_base_train.to_bits(), 0.0f64.to_bits());
        assert_eq!(res.brier_referencia.to_bits(), 0.0f64.to_bits());
        assert!(res.skill_brier.is_none());

        let ev = EvidenciaIgnicion {
            klines_warmup_por_simbolo: 600,
            minimo_klines_por_simbolo: 500,
            venue: Venue::CuentaViva,
            epochs_entrenamiento_efectivas: res.epochs_efectivas,
            metrica_entrenamiento: Some(res.metrica),
            oms_reconciled: true,
        };
        assert_eq!(ev.aprueba_darwin(), VeredictoDarwin::Aprobado);
    }

    #[tokio::test]
    async fn fase4_aprende_patron_predecible_con_skill_positiva() {
        let (symbols, map) = mapa_alternante(200);
        // lr y epochs con la formula de god_engine.rs
        // (0.001 * (1 + m) y 10 * (1 + m) con m = 0 en la prueba).
        let m = 0.0f64;
        let lr = 0.001 * (1.0 + m);
        let epochs = (10.0 * (1.0 + m)).max(5.0) as usize;
        let res = SystemDiagnostics::execute_phase_4_training(&symbols, &map, lr, epochs)
            .await
            .expect("fase4 con serie alternante");
        assert!(res.brier_referencia.is_finite() && res.brier_referencia > 0.0);
        assert!(res.metrica < res.brier_referencia);
        let skill = res.skill_brier.expect("skill definida con referencia > 0");
        assert!(skill > 0.0);
    }

    #[tokio::test]
    async fn fase4_datos_insuficientes_devuelve_none_y_darwin_rechaza() {
        let (symbols, map) = mapa_planas(40);
        let res = SystemDiagnostics::execute_phase_4_training(&symbols, &map, 0.001, 3).await;
        assert!(res.is_none());

        let ev = EvidenciaIgnicion {
            klines_warmup_por_simbolo: 40,
            minimo_klines_por_simbolo: 30,
            venue: Venue::CuentaViva,
            epochs_entrenamiento_efectivas: 0,
            metrica_entrenamiento: None,
            oms_reconciled: true,
        };
        assert_eq!(
            ev.aprueba_darwin(),
            VeredictoDarwin::Rechazado("training_no_op")
        );
    }

    #[tokio::test]
    async fn fase4_es_determinista_para_los_mismos_datos() {
        let (symbols, map) = mapa_planas(200);
        let a = SystemDiagnostics::execute_phase_4_training(&symbols, &map, 0.001, 4)
            .await
            .expect("fase4 determinista a");
        let b = SystemDiagnostics::execute_phase_4_training(&symbols, &map, 0.001, 4)
            .await
            .expect("fase4 determinista b");
        assert_eq!(a.metrica.to_bits(), b.metrica.to_bits());
        assert_eq!(a.epochs_efectivas, b.epochs_efectivas);
        assert_eq!(a.muestras_entrenamiento, b.muestras_entrenamiento);
        assert_eq!(a.muestras_validacion, b.muestras_validacion);
        assert_eq!(a.tasa_base_train.to_bits(), b.tasa_base_train.to_bits());
        assert_eq!(a.brier_referencia.to_bits(), b.brier_referencia.to_bits());
        assert_eq!(a.skill_brier, b.skill_brier);
    }

    #[test]
    fn d110_icp_parse_warmup_kline_con_apertura_extrae_tiempo_y_ohlcv() {
        let bar = serde_json::json!([1_700_000_000_000u64, "10", "12", "9", "11", "3"]);
        assert_eq!(
            parse_warmup_kline_con_apertura(bar.as_array().unwrap()),
            Some((1_700_000_000_000, [10.0, 12.0, 9.0, 11.0, 3.0]))
        );
        let sin_ts = serde_json::json!(["bad", "10", "12", "9", "11", "3"]);
        assert_eq!(
            parse_warmup_kline_con_apertura(sin_ts.as_array().unwrap()),
            None
        );
    }

    #[test]
    fn d110_icp_ultima_vela_abrio_en_ventana_frontera_10_min() {
        let ahora = 1_700_000_600_000u64;
        assert!(!ultima_vela_abrio_en_ventana(None, ahora));
        assert!(ultima_vela_abrio_en_ventana(Some(ahora), ahora));
        assert!(ultima_vela_abrio_en_ventana(
            Some(ahora - MAX_EDAD_ULTIMA_VELA_WARMUP_MS),
            ahora
        ));
        assert!(!ultima_vela_abrio_en_ventana(
            Some(ahora - MAX_EDAD_ULTIMA_VELA_WARMUP_MS - 1),
            ahora
        ));
        assert!(ultima_vela_abrio_en_ventana(Some(ahora + 2_000), ahora));
    }

    #[test]
    fn d110_icp_exchange_info_filtra_solo_trading_y_rechaza_error() {
        let ok = serde_json::json!({
            "serverTime": 1_700_000_000_000u64,
            "symbols": [
                {"symbol": "btcusdt", "status": "TRADING"},
                {"symbol": "ETHUSDT", "status": "TRADING"},
                {"symbol": "OLDUSDT", "status": "SETTLING"}
            ]
        });
        let (st, set) = simbolos_trading_de_exchange_info(&ok).expect("exchangeInfo valido");
        assert_eq!(st, Some(1_700_000_000_000));
        assert!(set.contains("BTCUSDT"));
        assert!(set.contains("ETHUSDT"));
        assert!(!set.contains("ICPUSDT"));
        assert!(!set.contains("OLDUSDT"));

        let err = serde_json::json!({"code": -1000, "msg": "err"});
        assert!(simbolos_trading_de_exchange_info(&err).is_none());
    }

    #[test]
    fn d110_icp_evaluar_klines_testnet_excluye_1121_y_vela_vieja() {
        let ahora = 1_700_001_000_000u64;
        let err_1121 = serde_json::json!({"code": -1121, "msg": "Invalid symbol."});
        assert!(matches!(
            evaluar_klines_warmup_json(true, &err_1121, ahora).0,
            ResultadoWarmupSimbolo::ExcluirTestnet(_)
        ));

        let err_503 = serde_json::json!({"code": -1003, "msg": "Too many requests."});
        assert_eq!(
            evaluar_klines_warmup_json(true, &err_503, ahora).0,
            ResultadoWarmupSimbolo::Conservar(Vec::new())
        );

        let vela_vieja = serde_json::json!([[
            ahora - MAX_EDAD_ULTIMA_VELA_WARMUP_MS - 1,
            "10",
            "12",
            "9",
            "11",
            "1"
        ]]);
        assert!(matches!(
            evaluar_klines_warmup_json(true, &vela_vieja, ahora).0,
            ResultadoWarmupSimbolo::ExcluirTestnet(_)
        ));

        let vacia = serde_json::json!([]);
        assert!(matches!(
            evaluar_klines_warmup_json(true, &vacia, ahora).0,
            ResultadoWarmupSimbolo::ExcluirTestnet(_)
        ));

        let vela_fresca = serde_json::json!([[ahora - 120_000, "10", "12", "9", "11", "5"]]);
        assert_eq!(
            evaluar_klines_warmup_json(true, &vela_fresca, ahora).0,
            ResultadoWarmupSimbolo::Conservar(vec![[10.0, 12.0, 9.0, 11.0, 5.0]])
        );
        // Mainnet conserva comportamiento historico aunque la vela supere 10 min.
        assert_eq!(
            evaluar_klines_warmup_json(false, &vela_vieja, ahora).0,
            ResultadoWarmupSimbolo::Conservar(vec![[10.0, 12.0, 9.0, 11.0, 1.0]])
        );
    }

    #[test]
    fn d110_icp_filtrar_roster_no_baja_klines_de_los_demas() {
        let roster = vec![
            "BTCUSDT".to_string(),
            "ICPUSDT".to_string(),
            "STALEUSDT".to_string(),
            "ETHUSDT".to_string(),
        ];
        let mut hist = std::collections::HashMap::new();
        hist.insert("BTCUSDT".to_string(), vec![[1.0; 5]; 1000]);
        hist.insert("ETHUSDT".to_string(), vec![[2.0; 5]; 950]);

        let (activos, excluidos) = filtrar_roster_operativo_testnet(true, &roster, &hist);
        assert_eq!(activos, vec!["BTCUSDT".to_string(), "ETHUSDT".to_string()]);
        assert_eq!(
            excluidos,
            vec!["ICPUSDT".to_string(), "STALEUSDT".to_string()]
        );
        let min_klines = hist.values().map(|v| v.len()).min().unwrap_or(0);
        assert_eq!(min_klines, 950);

        let (mainnet_activos, mainnet_excl) =
            filtrar_roster_operativo_testnet(false, &roster, &hist);
        assert_eq!(mainnet_activos, roster);
        assert!(mainnet_excl.is_empty());
    }
}
