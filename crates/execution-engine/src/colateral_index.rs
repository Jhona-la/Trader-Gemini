//! CARTERA-1 (Fase F1 sombra) — CATÁLOGO DE COLATERAL `assetIndex`.
//!
//! Fuente única de verdad de los precios de colateral del exchange:
//! `GET /fapi/v1/assetIndex` (REST) y el stream público `!assetIndex@arr`
//! (WS, frames `assetIndexUpdate`). En F1 este módulo es sombra: nadie lo
//! llama desde un camino de decisión; CARTERA-2 lo cablea.
//!
//! Reglas (diseño `diseno_cartera.txt` (B), aprobado por el consejo):
//! - Monotonía por `marca_exchange_ms`: una fila más vieja nunca pisa a una
//!   más nueva; la misma marca conserva la primera entregada.
//! - Frescura derivada de cadencias ya presentes en el código (nada de
//!   números sueltos): el stream emite ~1 s (doc oficial USD-M; medición
//!   real pendiente, A-CONF-2), el umbral de pánico del transporte WS lo
//!   fija el llamador (`arena.config.latency_ms_panic_threshold`, suelo 50 ms
//!   como en `ws_client.rs:246-256`) y el ciclo del sistema inmune es
//!   `PERIODO_CICLO_INMUNE_MS` (`aplanado_inmune.rs`). La ventana WS es
//!   `max(C_IDX + T_ws, T_inmune)`; la REST de respaldo es `Pausa::MAXIMA`
//!   del resincronizador (`resincronizar_cuenta.rs`).
//! - `valor_usdt` nunca inventa 0 ni 1 para un activo con dato: devuelve
//!   `None` si falta la fila, falta `USDTUSD` o el dato no está fresco.
//!   Excepción deliberada: `USDT` con equity >= 0 vale `equity * 1.0`
//!   exactamente (identidad bit a bit con CAPITAL-UNICO).

use std::collections::HashMap;
use std::fmt;
use std::time::{Duration, Instant};

use crate::aplanado_inmune::PERIODO_CICLO_INMUNE_MS;
use crate::resincronizar_cuenta::Pausa;

/// Símbolo índice de USDT en el feed `assetIndex`.
const SIMBOLO_INDICE_USDT: &str = "USDTUSD";
/// Cadencia de emisión del stream `!assetIndex@arr`: 1 s según la
/// documentación oficial de WebSocket Market Streams de Binance USD-M
/// (A-CONF-2: medición real en Testnet pendiente).
const CADENCIA_INDICE_MS: u64 = 1_000;
/// Suelo del umbral de pánico del transporte WS, el mismo `.max(50.0)` que
/// aplica el llamador del umbral en el host.
const SUELO_T_WS_MS: f64 = 50.0;

/// Origen de una cotización de colateral: decide qué ventana de frescura
/// le toca.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrigenPrecio {
    /// `GET /fapi/v1/assetIndex` (REST).
    Rest,
    /// `!assetIndex@arr` / `<activo>@assetIndex` (stream público de mercado).
    Mercado,
}

/// Una fila del índice de activos: precio, buffers y tasas de descuento
/// del colateral, con su marca del exchange y la marca local monotónica de
/// recepción.
#[derive(Debug, Clone)]
pub struct PrecioColateral {
    /// Símbolo del índice tal cual llega (`BTCUSD`, `USDTUSD`, `USDCUSD`…).
    pub simbolo: String,
    /// Activo de la cartera al que corresponde (`BTC`, `USDT`, `USDC`…),
    /// derivado quitando el sufijo `USD` del símbolo índice.
    pub activo: String,
    /// Precio índice en USD.
    pub index: f64,
    /// Buffer bid del exchange (`bidBuffer`).
    pub bid_buffer: f64,
    /// Buffer ask del exchange (`askBuffer`).
    pub ask_buffer: f64,
    /// Tasa bid del exchange (`bidRate = index * (1 - bidBuffer)`).
    pub bid_rate: f64,
    /// Tasa ask del exchange (`askRate = index * (1 + askBuffer)`).
    pub ask_rate: f64,
    /// Marca de tiempo del exchange en ms (`time` en REST, `E` en WS).
    pub marca_exchange_ms: u64,
    /// Marca local monotónica de recepción (inmune a saltos de reloj).
    pub recibido_mono: Instant,
    /// Origen de la fila (REST o stream de mercado).
    pub origen: OrigenPrecio,
}

impl PrecioColateral {
    /// Valida la fila: todo finito; `index`, `bid_rate` y `ask_rate` > 0;
    /// `0 <= bid_buffer < 1`; `ask_buffer >= 0`; símbolos no vacíos.
    pub fn valida(&self) -> bool {
        self.simbolo.bytes().all(|b| b.is_ascii_alphanumeric())
            && !self.activo.is_empty()
            && self.index.is_finite()
            && self.index > 0.0
            && self.bid_buffer.is_finite()
            && self.bid_buffer >= 0.0
            && self.bid_buffer < 1.0
            && self.ask_buffer.is_finite()
            && self.ask_buffer >= 0.0
            && self.bid_rate.is_finite()
            && self.bid_rate > 0.0
            && self.ask_rate.is_finite()
            && self.ask_rate > 0.0
    }
}

/// Error al parsear o validar una respuesta `assetIndex`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorColateral(pub String);

impl fmt::Display for ErrorColateral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "assetIndex inválido: {}", self.0)
    }
}

impl std::error::Error for ErrorColateral {}

/// Varianza online (Welford) de retornos logaritmicos por raiz de segundo.
#[derive(Debug, Clone)]
struct VolatilidadIndice {
    marca_ms: u64,
    ultima_recepcion: Instant,
    ultimo: f64,
    n: u64,
    media: f64,
    m2: f64,
}

impl VolatilidadIndice {
    fn observar(&mut self, fila: &PrecioColateral) {
        let dt = Duration::from_millis(fila.marca_exchange_ms.saturating_sub(self.marca_ms));
        if dt.is_zero() {
            return;
        }
        let cambio = (fila.index.ln() - self.ultimo.ln()) / dt.as_secs_f64().sqrt();
        self.marca_ms = fila.marca_exchange_ms;
        self.ultima_recepcion = self.ultima_recepcion.max(fila.recibido_mono);
        self.ultimo = fila.index;
        if cambio.is_finite() {
            self.n = self.n.saturating_add(1);
            let delta = cambio - self.media;
            self.media += delta / self.n as f64;
            self.m2 += delta * (cambio - self.media);
        }
    }

    fn sigma(&self) -> Option<f64> {
        let grados = self.n.checked_sub(1)?;
        if grados == 0 {
            return None;
        }
        let s = (self.m2 / grados as f64).sqrt();
        s.is_finite().then_some(s)
    }
}

/// Precio del propio par o cruce de índices USD a la hora de la ejecución.
#[derive(Clone, Debug, serde::Serialize)]
pub struct CambioComision {
    pub(crate) activo: String,
    pub(crate) precio_usdt: f64,
    pub(crate) activo_ms: u64,
    /// Nulo cuando el propio par de la ejecución ya cotiza en USDT.
    pub(crate) usdt_ms: Option<u64>,
}
/// Catálogo de colateral por símbolo índice (`BTCUSD`, `USDTUSD`…).
/// Actualiza una fila sólo si `marca_exchange_ms` es estrictamente más
/// nueva (monotonía): un frame atrasado nunca pisa al vigente.
#[derive(Debug, Clone)]
pub struct CatalogoColateral {
    filas: HashMap<String, PrecioColateral>,
    volatilidad: Option<HashMap<String, VolatilidadIndice>>,
    ventana_ws: Duration,
    ventana_rest: Duration,
}

impl CatalogoColateral {
    /// Despacha un frame identificado sin esperar el mutex y conserva la hora del lector.
    pub fn aplicar_frame_ws(
        catalogo: &std::sync::Mutex<Self>,
        bytes: &[u8],
        recibido_mono: Instant,
    ) -> bool {
        Self::aplicar_frame_ws_y_observar(catalogo, bytes, recibido_mono, || (), |_, ()| {})
    }

    /// Mantiene la guardia del observador durante la insercion del frame.
    pub fn aplicar_frame_ws_y_observar<G>(
        catalogo: &std::sync::Mutex<Self>,
        bytes: &[u8],
        recibido_mono: Instant,
        tomar_guardia: impl FnOnce() -> G,
        observar: impl FnOnce(&Self, G),
    ) -> bool {
        let Ok(mensaje) = std::str::from_utf8(bytes) else {
            return false;
        };
        let Ok(filas) = parsear_asset_index_ws(mensaje) else {
            return false;
        };
        let Ok(mut catalogo) = catalogo.try_lock() else {
            return false;
        };
        let guardia = tomar_guardia();
        let mut aplicado = false;
        for mut fila in filas {
            fila.recibido_mono = recibido_mono;
            aplicado |= catalogo.insertar(fila);
        }
        if aplicado {
            observar(&catalogo, guardia);
        }
        aplicado
    }

    /// Ventana de frescura de una fila vinda del stream `!assetIndex@arr`:
    /// `max(C_IDX + T_ws, T_inmune)`, con `t_ws_panic_ms` el umbral de
    /// pánico del transporte WS del genoma (suelo 50 ms).
    pub fn ventana_frescura_ws(t_ws_panic_ms: f64) -> Duration {
        let t_ws = t_ws_panic_ms.max(SUELO_T_WS_MS);
        let ventana = (CADENCIA_INDICE_MS as f64 + t_ws).max(PERIODO_CICLO_INMUNE_MS as f64);
        Duration::from_millis(ventana as u64)
    }

    /// Ventana de frescura del respaldo REST: `Pausa::MAXIMA` del
    /// resincronizador de cuenta.
    pub fn ventana_frescura_rest() -> Duration {
        Pausa::MAXIMA
    }

    /// Catálogo con las dos ventanas explícitas.
    pub fn con_ventanas(ventana_ws: Duration, ventana_rest: Duration) -> Self {
        Self {
            filas: HashMap::new(),
            volatilidad: None,
            ventana_ws,
            ventana_rest,
        }
    }

    /// Ventana que le toca a una fila según su origen.
    fn ventana_de(&self, origen: OrigenPrecio) -> Duration {
        match origen {
            OrigenPrecio::Rest => self.ventana_rest,
            OrigenPrecio::Mercado => self.ventana_ws,
        }
    }

    /// Inserta o actualiza una fila. Devuelve `true` si quedó registrada:
    /// la fila debe validar y su `marca_exchange_ms` debe ser estrictamente
    /// más nueva que la vigente (o no haber fila previa).
    pub fn insertar(&mut self, fila: PrecioColateral) -> bool {
        if !fila.valida() {
            return false;
        }
        match self.filas.get(&fila.simbolo) {
            Some(vigente) if fila.marca_exchange_ms <= vigente.marca_exchange_ms => false,
            _ => {
                if let Some(series) = self
                    .volatilidad
                    .as_mut()
                    .filter(|_| fila.origen == OrigenPrecio::Mercado)
                {
                    series
                        .entry(fila.simbolo.clone())
                        .and_modify(|v| v.observar(&fila))
                        .or_insert(VolatilidadIndice {
                            marca_ms: fila.marca_exchange_ms,
                            ultima_recepcion: fila.recibido_mono,
                            ultimo: fila.index,
                            n: 0,
                            media: 0.0,
                            m2: 0.0,
                        });
                }
                self.filas.insert(fila.simbolo.clone(), fila);
                true
            }
        }
    }

    /// Acumula volatilidad WS solo en el perfil de prueba con control F1.
    pub fn habilitar_control_f1(&mut self) {
        self.volatilidad.get_or_insert_with(HashMap::new);
    }

    /// Cadencia nominal de las cotizaciones usadas por el control.
    pub const CADENCIA_INDICE: Duration = Duration::from_millis(CADENCIA_INDICE_MS);

    /// Precio efectivo desde un snapshot, con la frescura del instante muestreado.
    pub fn precio_efectivo_control(
        &self,
        activo: &str,
        nativo: f64,
        ahora: Instant,
    ) -> Option<f64> {
        if activo == "USDT" && nativo >= 0.0 {
            return Some(1.0);
        }
        let fila = self.fila_de_activo(activo)?;
        let usdt = self.obtener(SIMBOLO_INDICE_USDT)?;
        if !self.es_fresca_en(fila, ahora) || !self.es_fresca_en(usdt, ahora) {
            return None;
        }
        let tasa = if nativo >= 0.0 {
            fila.bid_rate
        } else {
            fila.ask_rate
        };
        let precio = tasa / usdt.index;
        precio.is_finite().then_some(precio)
    }

    /// Volatilidad de las filas WS vivas. El respaldo REST no renueva la muestra.
    pub fn sigma_indice_ws(&self, fila: &PrecioColateral, ahora: Instant) -> Option<f64> {
        (fila.origen == OrigenPrecio::Mercado && self.es_fresca_en(fila, ahora)).then_some(())?;
        let serie = self.volatilidad.as_ref()?.get(&fila.simbolo)?;
        (serie.ultima_recepcion <= ahora).then_some(())?;
        serie.sigma()
    }

    pub(crate) fn cambio_comision(&self, activo: &str, t: u64) -> Option<CambioComision> {
        let fila = self.fila_activo(activo)?;
        let usdt = self.obtener(SIMBOLO_INDICE_USDT)?;
        let ahora = Instant::now();
        for f in [fila, usdt] {
            if f.marca_exchange_ms == 0
                || !self.es_fresca_en(f, ahora)
                || Duration::from_millis(t.checked_sub(f.marca_exchange_ms)?)
                    > self.ventana_de(f.origen)
            {
                return None;
            }
        }
        let precio_usdt = fila.index / usdt.index;
        (fila.activo == activo && precio_usdt.is_finite() && precio_usdt > 0.0).then(|| {
            CambioComision {
                activo: activo.to_owned(),
                precio_usdt,
                activo_ms: fila.marca_exchange_ms,
                usdt_ms: Some(usdt.marca_exchange_ms),
            }
        })
    }
    /// Filas del catálogo (en orden arbitrario de HashMap).
    pub fn filas(&self) -> impl Iterator<Item = &PrecioColateral> {
        self.filas.values()
    }

    /// La fila vigente de un símbolo índice (`BTCUSD`, `USDTUSD`…).
    pub fn obtener(&self, simbolo: &str) -> Option<&PrecioColateral> {
        self.filas.get(simbolo)
    }

    /// CARTERA-3a: fila vigente de un activo de cartera (`BTC` → `BTCUSD`,
    /// `USDT` → `USDTUSD`); envoltura pública de la búsqueda interna para
    /// las líneas de arranque del host.
    pub fn fila_activo(&self, activo: &str) -> Option<&PrecioColateral> {
        self.fila_de_activo(activo)
    }

    /// CARTERA-3a: frescura pública de una fila (misma regla monotónica que
    /// aplica `valor_usdt` por dentro), para el `estado_precio` de las
    /// líneas `[CARTERA]` del host.
    pub fn es_fresca(&self, fila: &PrecioColateral, ahora: Instant) -> bool {
        self.fresca(fila, ahora)
    }

    /// Frescura causal al instante de la observación. Incluye el extremo de la
    /// ventana y rechaza una fila recibida después de `ahora`: la foto de un
    /// sello no se valora con cotizaciones posteriores a su sello.
    pub fn es_fresca_en(&self, fila: &PrecioColateral, ahora: Instant) -> bool {
        if ahora < fila.recibido_mono {
            return false;
        }
        ahora
            .checked_duration_since(fila.recibido_mono)
            .is_some_and(|edad| edad <= self.ventana_de(fila.origen))
    }

    /// La fila vigente del activo (`BTC` → `BTCUSD`, `USDT` → `USDTUSD`);
    /// si el nombre ya viene como símbolo índice se acepta tal cual.
    fn fila_de_activo(&self, activo: &str) -> Option<&PrecioColateral> {
        self.obtener(activo).or_else(|| {
            let simbolo = format!("{activo}USD");
            self.obtener(&simbolo)
        })
    }

    /// ¿La fila está fresca en `ahora`? Edad monotónica `ahora -
    /// recibido_mono` contra la ventana de su origen; un `ahora` anterior a
    /// la recepción cuenta como edad cero (reloj monotónico nunca retrocede
    /// respecto a sí mismo en la práctica, y saturar es lo seguro).
    fn fresca(&self, fila: &PrecioColateral, ahora: Instant) -> bool {
        let edad = ahora.saturating_duration_since(fila.recibido_mono);
        edad <= self.ventana_de(fila.origen)
    }

    /// Indice USD de USDT, solo mientras siga acreditado por el catalogo.
    pub fn indice_usdt_fresco(&self) -> Option<f64> {
        let fila = self.obtener(SIMBOLO_INDICE_USDT)?;
        self.fresca(fila, Instant::now()).then_some(fila.index)
    }

    /// Valor en USDT de `equity_nativa` unidades del activo `i`, con la
    /// fórmula del diseño (A): USDT con equity >= 0 vale `equity * 1.0`
    /// exacto; cualquier otro caso usa `bid_rate` (equity >= 0) o `ask_rate`
    /// (equity < 0) del activo sobre `index` de `USDTUSD`. Devuelve `None`
    /// si falta la fila del activo, falta `USDTUSD` o alguno no está
    /// fresco: nunca 0 ni 1 inventados.
    pub fn valor_usdt(&self, activo: &str, equity_nativa: f64) -> Option<f64> {
        let ahora = Instant::now();
        self.valor_usdt_con(activo, equity_nativa, |fila| self.fresca(fila, ahora))
    }

    pub fn valor_usdt_en(&self, activo: &str, equity_nativa: f64, ahora: Instant) -> Option<f64> {
        self.valor_usdt_con(activo, equity_nativa, |fila| self.es_fresca_en(fila, ahora))
    }

    fn valor_usdt_con(
        &self,
        activo: &str,
        equity_nativa: f64,
        fresca: impl Fn(&PrecioColateral) -> bool,
    ) -> Option<f64> {
        if !equity_nativa.is_finite() {
            return None;
        }
        if activo == "USDT" && equity_nativa >= 0.0 {
            return Some(equity_nativa * 1.0);
        }
        let fila = self.fila_de_activo(activo)?;
        let usdt = self.obtener(SIMBOLO_INDICE_USDT)?;
        if !fresca(fila) || !fresca(usdt) {
            return None;
        }
        let tasa = if equity_nativa >= 0.0 {
            fila.bid_rate
        } else {
            fila.ask_rate
        };
        Some(equity_nativa * tasa / usdt.index)
    }
}

/// Número de un campo JSON de `assetIndex`: acepta número o cadena
/// (`"59816.98000000"`), como manda el exchange en REST.
fn num_campo(v: Option<&serde_json::Value>) -> Option<f64> {
    match v? {
        serde_json::Value::Number(n) => n.as_f64(),
        serde_json::Value::String(s) => s.parse::<f64>().ok(),
        _ => None,
    }
}

fn u64_campo(v: Option<&serde_json::Value>) -> Option<u64> {
    match v? {
        serde_json::Value::Number(n) => n.as_u64(),
        serde_json::Value::String(s) => s.parse::<u64>().ok(),
        _ => None,
    }
}

fn texto_campo(v: Option<&serde_json::Value>) -> Option<&str> {
    v?.as_str()
}

/// Activo de cartera de un símbolo índice: quita el sufijo `USD`
/// (`BTCUSD` → `BTC`, `USDTUSD` → `USDT`). Si no termina en `USD` queda el
/// símbolo entero (caso no esperado en USD-M, se conserva para no perderlo).
fn activo_de_simbolo(simbolo: &str) -> String {
    simbolo.strip_suffix("USD").unwrap_or(simbolo).to_string()
}

// Los 7 campos de la fila de assetIndex + su origen, en el orden del
// exchange; agruparlos en otra estructura solo duplicaria PrecioColateral.
#[allow(clippy::too_many_arguments)]
fn fila_desde_campos(
    simbolo: String,
    marca_exchange_ms: u64,
    index: f64,
    bid_buffer: f64,
    ask_buffer: f64,
    bid_rate: f64,
    ask_rate: f64,
    origen: OrigenPrecio,
) -> PrecioColateral {
    PrecioColateral {
        activo: activo_de_simbolo(&simbolo),
        simbolo,
        index,
        bid_buffer,
        ask_buffer,
        bid_rate,
        ask_rate,
        marca_exchange_ms,
        recibido_mono: Instant::now(),
        origen,
    }
}

/// Parsea la respuesta REST de `GET /fapi/v1/assetIndex`: un arreglo de
/// objetos con `symbol`, `time`, `index`, `bidBuffer`, `askBuffer`,
/// `bidRate`, `askRate` (números o cadenas; los campos `autoExchange*` se
/// ignoran: son del auto-exchange, no del descuento de colateral).
/// Entradas incompletas o no finitas se descartan; un JSON que no es
/// arreglo es error.
pub fn parsear_asset_index_rest(texto: &str) -> Result<Vec<PrecioColateral>, ErrorColateral> {
    let v: serde_json::Value = serde_json::from_str(texto)
        .map_err(|e| ErrorColateral(format!("JSON REST ilegible: {e}")))?;
    let arreglo = v
        .as_array()
        .ok_or_else(|| ErrorColateral("la respuesta REST no es un arreglo".to_string()))?;
    let mut filas = Vec::with_capacity(arreglo.len());
    for entrada in arreglo {
        let (Some(simbolo), Some(marca)) = (
            texto_campo(entrada.get("symbol")),
            u64_campo(entrada.get("time")),
        ) else {
            continue;
        };
        let (Some(index), Some(bb), Some(ab), Some(br), Some(ar)) = (
            num_campo(entrada.get("index")),
            num_campo(entrada.get("bidBuffer")),
            num_campo(entrada.get("askBuffer")),
            num_campo(entrada.get("bidRate")),
            num_campo(entrada.get("askRate")),
        ) else {
            continue;
        };
        filas.push(fila_desde_campos(
            simbolo.to_string(),
            marca,
            index,
            bb,
            ab,
            br,
            ar,
            OrigenPrecio::Rest,
        ));
    }
    Ok(filas)
}

/// Parsea un mensaje del stream `!assetIndex@arr`. Acepta el sobre WS
/// completo (`{"stream": ..., "data": {...}}`), el `data` solo o el arreglo
/// de elementos. Campos por elemento según la doc oficial USD-M WebSocket
/// Market Streams (`assetIndexUpdate`): `e`, `E`, `s`, `i`, `b`, `a`, `B`,
/// `A` (+ `q`, `Q` de auto-exchange, ignorados). Si `data` trae `a` como
/// arreglo se usan sus elementos; si no, el propio `data` es el elemento.
pub fn parsear_asset_index_ws(mensaje: &str) -> Result<Vec<PrecioColateral>, ErrorColateral> {
    let v: serde_json::Value = serde_json::from_str(mensaje)
        .map_err(|e| ErrorColateral(format!("JSON WS ilegible: {e}")))?;
    let data = v.get("data").unwrap_or(&v);
    let elementos: Vec<&serde_json::Value> =
        if let Some(a) = data.get("a").and_then(|a| a.as_array()) {
            a.iter().collect()
        } else if let Some(a) = data.as_array() {
            a.iter().collect()
        } else {
            vec![data]
        };
    let marca_padre = u64_campo(data.get("E"));
    let mut filas = Vec::with_capacity(elementos.len());
    for el in elementos {
        let Some(simbolo) = texto_campo(el.get("s")) else {
            continue;
        };
        let Some(marca) = u64_campo(el.get("E")).or(marca_padre) else {
            continue;
        };
        let (Some(index), Some(bb), Some(ab), Some(br), Some(ar)) = (
            num_campo(el.get("i")),
            num_campo(el.get("b")),
            num_campo(el.get("a")),
            num_campo(el.get("B")),
            num_campo(el.get("A")),
        ) else {
            continue;
        };
        filas.push(fila_desde_campos(
            simbolo.to_string(),
            marca,
            index,
            bb,
            ab,
            br,
            ar,
            OrigenPrecio::Mercado,
        ));
    }
    Ok(filas)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fila_ok(
        simbolo: &str,
        marca: u64,
        index: f64,
        bid_rate: f64,
        ask_rate: f64,
    ) -> PrecioColateral {
        PrecioColateral {
            simbolo: simbolo.to_string(),
            activo: activo_de_simbolo(simbolo),
            index,
            bid_buffer: 0.0,
            ask_buffer: 0.0,
            bid_rate,
            ask_rate,
            marca_exchange_ms: marca,
            recibido_mono: Instant::now(),
            origen: OrigenPrecio::Mercado,
        }
    }

    fn catalogo_con_usdt() -> CatalogoColateral {
        let mut c = CatalogoColateral::con_ventanas(
            CatalogoColateral::ventana_frescura_ws(3_000.0),
            CatalogoColateral::ventana_frescura_rest(),
        );
        c.insertar(fila_ok("BTCUSD", 1_000, 60_000.0, 57_000.0, 63_000.0));
        // USDTUSD: index 0.99888 (valor real medido en Testnet, respuesta
        // 20261201-2210-genomapiloto sección 6).
        c.insertar(fila_ok("USDTUSD", 1_000, 0.99888, 0.99878, 0.99898));
        c
    }

    #[test]
    fn cuentas_bnb_usa_el_indice_sin_descuento_y_con_ambas_horas() {
        let mut cat = catalogo_con_usdt();
        cat.insertar(fila_ok("USDTUSD", 1_001, 1.0, 1.0, 1.0));
        cat.insertar(fila_ok("BNBUSD", 1_002, 300.0, 290.0, 310.0));
        let c = crate::trade_accounting::BracketClose {
            symbol: "XUSDT".into(),
            ts_ms: 1_003,
            entry_price: 100.0,
            exit_price: 99.0,
            qty: 1.0,
            pnl_gross: 1.0,
            comision: Some(0.01),
            activo_comision: "BNB".into(),
            cambio: cat.cambio_comision("BNB", 1_003),
            comision_entrada_usdt: Some(0.0),
            ..Default::default()
        };
        assert_eq!(c.comisiones_usdt(), Some(3.0));
        assert_eq!(c.checked_numeric_net_pnl(), Ok(-2.0));
        let v: serde_json::Value = serde_json::from_str(&c.journal_line().unwrap()).unwrap();
        assert_eq!(v["cambio"]["activo_ms"], 1_002);
        assert_eq!(v["cambio"]["usdt_ms"], 1_001);
        assert_eq!(v["cambio"]["precio_usdt"], 300.0);
    }

    #[test]
    fn cuentas_cambio_futuro_vencido_o_incompleto_queda_pendiente() {
        let mut cat = catalogo_con_usdt();
        assert!(cat.cambio_comision("BNB", 1_000).is_none());
        cat.insertar(fila_ok("BNBUSD", 1_010, 300.0, 300.0, 300.0));
        assert!(cat.cambio_comision("BNB", 1_009).is_none());
        assert!(cat.cambio_comision("BNB", 90_000).is_none());
        cat.insertar(fila_ok("USDTUSD", 1_011, 1.0, 1.0, 1.0));
        assert!(cat.cambio_comision("BNB", 1_010).is_none());
    }
    #[test]
    fn cartera1_valor_usdt_posicion_y_deuda_contra_formula() {
        let c = catalogo_con_usdt();
        // Positiva: equity * bid_rate_BTC / index_USDTUSD, escrita a mano.
        let esperado_pos: f64 = 2.0 * 57_000.0 / 0.99888;
        let v = c.valor_usdt("BTC", 2.0).unwrap();
        assert_eq!(v.to_bits(), esperado_pos.to_bits());
        // Negativa: equity * ask_rate_BTC / index_USDTUSD (deuda más negativa).
        let esperado_neg: f64 = -1.5 * 63_000.0 / 0.99888;
        let v = c.valor_usdt("BTC", -1.5).unwrap();
        assert_eq!(v.to_bits(), esperado_neg.to_bits());
    }

    #[test]
    fn cartera1_valor_usdt_rechaza_datos_invalidos() {
        let mut c = catalogo_con_usdt();
        // NaN en cualquier campo relevante.
        let mut nan = fila_ok("ETHUSD", 2_000, f64::NAN, 3_000.0, 3_100.0);
        assert!(!c.insertar(nan.clone()));
        nan = fila_ok("ETHUSD", 2_000, 3_000.0, f64::NAN, 3_100.0);
        assert!(!c.insertar(nan));
        // index / tasas en 0 o negativas.
        assert!(!c.insertar(fila_ok("ETHUSD", 2_000, 0.0, 3_000.0, 3_100.0)));
        assert!(!c.insertar(fila_ok("ETHUSD", 2_000, 3_000.0, 0.0, 3_100.0)));
        assert!(!c.insertar(fila_ok("ETHUSD", 2_000, 3_000.0, 3_000.0, -1.0)));
        // bid_buffer >= 1 (y negativo).
        let mut bad = fila_ok("ETHUSD", 2_000, 3_000.0, 2_900.0, 3_100.0);
        bad.bid_buffer = 1.0;
        assert!(!c.insertar(bad.clone()));
        bad.bid_buffer = -0.1;
        assert!(!c.insertar(bad.clone()));
        // ask_buffer negativo.
        bad.bid_buffer = 0.0;
        bad.ask_buffer = -0.1;
        assert!(!c.insertar(bad));
    }

    #[test]
    fn cartera1_monotonia_frame_viejo_no_pisa() {
        let mut c =
            CatalogoColateral::con_ventanas(Duration::from_secs(60), Duration::from_secs(30));
        assert!(c.insertar(fila_ok("BTCUSD", 2_000, 60_000.0, 57_000.0, 63_000.0)));
        // Marca más vieja: no pisa.
        assert!(!c.insertar(fila_ok("BTCUSD", 1_000, 1.0, 1.0, 1.0)));
        assert_eq!(c.obtener("BTCUSD").unwrap().index, 60_000.0);
        // Marca igual: no pisa (la primera entregada se conserva).
        assert!(!c.insertar(fila_ok("BTCUSD", 2_000, 2.0, 2.0, 2.0)));
        assert_eq!(c.obtener("BTCUSD").unwrap().index, 60_000.0);
        // Marca más nueva: sí pisa.
        assert!(c.insertar(fila_ok("BTCUSD", 3_000, 61_000.0, 58_000.0, 64_000.0)));
        assert_eq!(c.obtener("BTCUSD").unwrap().index, 61_000.0);
    }

    #[test]
    fn cartera1_frescura_dato_viejo_da_none() {
        let mut c =
            CatalogoColateral::con_ventanas(Duration::from_millis(500), Duration::from_secs(30));
        let mut vieja = fila_ok("BTCUSD", 1_000, 60_000.0, 57_000.0, 63_000.0);
        vieja.recibido_mono = Instant::now() - Duration::from_secs(5);
        c.insertar(vieja);
        c.insertar(fila_ok("USDTUSD", 1_000, 0.99888, 0.99878, 0.99898));
        assert_eq!(c.valor_usdt("BTC", 1.0), None);
    }

    #[test]
    fn cartera1_foto_antigua_no_toma_cotizacion_posterior_al_sello() {
        // Contraejemplo del recibo 0535 (:975): la foto pedida de nuevo con
        // el mismo sello, tras insertar una cotización posterior, no debe
        // valorar el activo que antes quedó sin cotización.
        let sello = Instant::now() + Duration::from_secs(60);
        let posterior = sello + Duration::from_nanos(1);
        let mut c = CatalogoColateral::con_ventanas(
            CatalogoColateral::ventana_frescura_ws(0.0),
            CatalogoColateral::ventana_frescura_rest(),
        );
        let mut usdt = fila_ok("USDTUSD", 1_000, 1.0, 1.0, 1.0);
        usdt.recibido_mono = sello;
        assert!(c.insertar(usdt));
        let mut futura = fila_ok("BTCUSD", 2_000, 10.0, 10.0, 10.0);
        futura.recibido_mono = posterior;
        assert!(c.insertar(futura));
        assert_eq!(c.valor_usdt_en("BTC", 0.0, sello), None);
        assert_eq!(c.valor_usdt_en("BTC", 0.0, posterior), Some(0.0));
    }

    #[test]
    fn cartera1_usdt_equity_positivo_es_exactamente_uno() {
        // Ni siquiera hace falta catálogo: identidad con CAPITAL-UNICO.
        let c =
            CatalogoColateral::con_ventanas(Duration::from_millis(500), Duration::from_secs(30));
        for equity in [0.0, 1.5, 7168.123456789, 1e-9] {
            let v = c.valor_usdt("USDT", equity).unwrap();
            assert_eq!(v.to_bits(), (equity * 1.0).to_bits());
        }
    }

    #[test]
    fn cartera1_sin_usdtusd_da_none() {
        let mut c = CatalogoColateral::con_ventanas(
            CatalogoColateral::ventana_frescura_ws(3_000.0),
            CatalogoColateral::ventana_frescura_rest(),
        );
        c.insertar(fila_ok("BTCUSD", 1_000, 60_000.0, 57_000.0, 63_000.0));
        assert_eq!(c.valor_usdt("BTC", 1.0), None);
        // Y un activo que no está en el catálogo también da None.
        assert_eq!(c.valor_usdt("DOGE", 1.0), None);
        // Equity no finito: None, nunca un número inventado.
        let c2 = catalogo_con_usdt();
        assert_eq!(c2.valor_usdt("BTC", f64::NAN), None);
    }

    #[test]
    fn cartera1_parser_rest_forma_real() {
        // Forma literal documentada (developers.binance.com, Market Data,
        // consultado 2026-12-02): campos numéricos como cadenas; valores de
        // la captura real de Testnet del 2026-12-01 22:59 (respuesta
        // genomapiloto sección 6).
        let texto = r#"[{"symbol":"BTCUSD","time":1760000000000,"index":"59816.98000000","bidBuffer":"0.05000000","askBuffer":"0.05000000","bidRate":"56826.13000000","askRate":"62807.83000000","autoExchangeBidBuffer":"0.05000000","autoExchangeAskBuffer":"0.05000000","autoExchangeBidRate":"56826.13000000","autoExchangeAskRate":"62807.83000000"},{"symbol":"USDTUSD","time":1760000000000,"index":"0.99888000","bidBuffer":"0.00010000","askBuffer":"0.00010000","bidRate":"0.99878012","askRate":"0.99897989","autoExchangeBidBuffer":"0.00000000","autoExchangeAskBuffer":"0.00000000","autoExchangeBidRate":"0.99888000","autoExchangeAskRate":"0.99888000"}]"#;
        let filas = parsear_asset_index_rest(texto).unwrap();
        assert_eq!(filas.len(), 2);
        let btc = filas.iter().find(|f| f.simbolo == "BTCUSD").unwrap();
        assert_eq!(btc.activo, "BTC");
        assert_eq!(btc.index, 59816.98);
        assert_eq!(btc.bid_buffer, 0.05);
        assert_eq!(btc.marca_exchange_ms, 1_760_000_000_000);
        assert_eq!(btc.origen, OrigenPrecio::Rest);
        let usdt = filas.iter().find(|f| f.simbolo == "USDTUSD").unwrap();
        assert_eq!(usdt.activo, "USDT");
        // Números JSON también valen (algunas variantes los mandan así).
        let numeros = r#"[{"symbol":"ETHUSD","time":1760000000001,"index":1663.82,"bidBuffer":0.05,"askBuffer":0.05,"bidRate":1580.63,"askRate":1747.01}]"#;
        let f2 = parsear_asset_index_rest(numeros).unwrap();
        assert_eq!(f2.len(), 1);
        assert_eq!(f2[0].index, 1663.82);
        // JSON que no es arreglo: error, no pánico.
        assert!(parsear_asset_index_rest("{}").is_err());
    }

    #[test]
    fn kill2_cartera_frame_encolado_caduca_desde_recepcion_y_try_lock_descarta() {
        let ventana = CatalogoColateral::ventana_frescura_ws(0.0);
        let catalogo = std::sync::Mutex::new(CatalogoColateral::con_ventanas(
            ventana,
            CatalogoColateral::ventana_frescura_rest(),
        ));
        let frame = |marca| {
            format!(
                r#"{{"data":[{{"e":"assetIndexUpdate","E":{marca},"s":"BTCUSD","i":10,"b":0.01,"a":0.01,"B":9,"A":11}}]}}"#
            )
        };
        let ahora = Instant::now();
        let viejo = ahora.checked_sub(ventana * 2).expect("clock fixture");
        let retenido = catalogo.lock().expect("fixture");
        assert!(!CatalogoColateral::aplicar_frame_ws(
            &catalogo,
            frame(1).as_bytes(),
            viejo
        ));
        assert!(retenido.obtener("BTCUSD").is_none());
        drop(retenido);
        assert!(CatalogoColateral::aplicar_frame_ws(
            &catalogo,
            frame(1).as_bytes(),
            viejo
        ));
        {
            let cat = catalogo.lock().expect("fixture");
            let fila = cat.obtener("BTCUSD").expect("frame antiguo aplicado");
            assert_eq!(fila.recibido_mono, viejo);
            assert!(!cat.es_fresca(fila, ahora));
        }
        assert!(CatalogoColateral::aplicar_frame_ws(
            &catalogo,
            frame(2).as_bytes(),
            ahora
        ));
        let cat = catalogo.lock().expect("fixture");
        assert!(cat.es_fresca(cat.obtener("BTCUSD").expect("frame nuevo"), ahora));
    }

    #[test]
    fn cartera1_parser_ws_forma_documentada() {
        // Frame del stream público !assetIndex@arr (doc oficial USD-M):
        // sobre {"stream","data"} con data {"e","E","a":[elementos]};
        // campos por elemento e,E,s,i,b,a,B,A.
        let msg = r#"{"stream":"!assetIndex@arr","data":{"e":"assetIndexUpdate","E":1760000001000,"a":[{"e":"assetIndexUpdate","E":1760000001000,"s":"BTCUSD","i":59816.98,"b":0.05,"a":0.05,"B":56826.13,"A":62807.83,"q":0.05,"Q":0.05},{"e":"assetIndexUpdate","E":1760000001000,"s":"USDTUSD","i":0.99888,"b":0.0001,"a":0.0001,"B":0.99878,"A":0.99898,"q":0,"Q":0}]}}"#;
        let filas = parsear_asset_index_ws(msg).unwrap();
        assert_eq!(filas.len(), 2);
        let btc = filas.iter().find(|f| f.simbolo == "BTCUSD").unwrap();
        assert_eq!(btc.index, 59816.98);
        assert_eq!(btc.bid_rate, 56826.13);
        assert_eq!(btc.marca_exchange_ms, 1_760_000_001_000);
        assert_eq!(btc.origen, OrigenPrecio::Mercado);
        // Elemento suelto sin arreglo `a` también se acepta.
        let solo = r#"{"e":"assetIndexUpdate","E":1760000002000,"s":"SOLUSD","i":72.43,"b":0,"a":0,"B":72.43,"A":72.43}"#;
        let f2 = parsear_asset_index_ws(solo).unwrap();
        assert_eq!(f2.len(), 1);
        assert_eq!(f2[0].simbolo, "SOLUSD");
        assert!(parsear_asset_index_ws("no json").is_err());
    }

    #[test]
    fn cartera1_ventanas_derivadas_de_cadencias_del_codigo() {
        // La ventana WS nunca baja del ciclo del sistema inmune (5 s) ni de
        // C_IDX + T_ws; la REST es Pausa::MAXIMA del resincronizador.
        let ws = CatalogoColateral::ventana_frescura_ws(3_000.0);
        assert_eq!(ws, Duration::from_millis(5_000));
        let ws_larga = CatalogoColateral::ventana_frescura_ws(10_000.0);
        assert_eq!(ws_larga, Duration::from_millis(11_000));
        // Suelo de 50 ms del umbral de pánico.
        let ws_min = CatalogoColateral::ventana_frescura_ws(0.0);
        assert_eq!(ws_min, Duration::from_millis(5_000));
        assert_eq!(CatalogoColateral::ventana_frescura_rest(), Pausa::MAXIMA);
        assert_eq!(PERIODO_CICLO_INMUNE_MS, 5_000);
    }
}
