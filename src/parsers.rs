use crossbeam_channel::{Receiver, RecvError};
use data_ingest::cola_ws::{EstadoCola, MensajeWs, CAPACIDAD_COLA_WS};
use god_engine_core::TurnoEntrada;
use simd_json::prelude::ValueAsScalar;
use simd_json::prelude::ValueObjectAccess;
use simd_json::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

/// Los descartes y la reconexión perdida se leen al sacar el mensaje del canal.
pub struct Rafagas<'a> {
    canal: Receiver<MensajeWs>,
    estado: &'a EstadoCola,
    cola: VecDeque<Fila>,
    /// Los tratos de cada moneda que hay en `cola`, y los cortes: ahí se perdió algo.
    esperan: HashMap<String, usize>,
    cortes: usize,
    ultima: u64,
    desde: HashMap<String, Instant>,
    pub marca: (u64, bool),
}
struct Fila {
    mensaje: MensajeWs,
    trato: Option<String>,
    marca: (u64, bool),
    corte: bool,
}
impl<'a> Rafagas<'a> {
    pub fn nueva(canal: Receiver<MensajeWs>, estado: &'a EstadoCola) -> Self {
        Self {
            canal,
            estado,
            cola: VecDeque::new(),
            esperan: HashMap::new(),
            cortes: 0,
            ultima: 0,
            desde: HashMap::new(),
            marca: (0, false),
        }
    }
    fn tomar_marca(&self) -> (u64, bool) {
        let estado = self.estado;
        (estado.descartados(), estado.tomar_reconexion_perdida())
    }
    pub fn recv(&mut self) -> Result<MensajeWs, RecvError> {
        let Some(f) = self.cola.pop_front() else {
            let m = self.canal.recv()?;
            self.marca = self.tomar_marca();
            self.ultima = self.marca.0;
            return Ok(m);
        };
        self.cortes -= usize::from(f.corte);
        if let Some(n) = f.trato.as_ref().and_then(|s| self.esperan.get_mut(s)) {
            *n -= 1;
        }
        self.marca = f.marca;
        Ok(f.mensaje)
    }
    /// Lo que ya ha llegado pasa a `cola`. Cada mensaje se mira una sola vez, haya lo que haya esperando.
    fn adelantar(&mut self) {
        while self.cola.len() < CAPACIDAD_COLA_WS {
            let Ok(mensaje) = self.canal.try_recv() else {
                break;
            };
            let marca = self.tomar_marca();
            let trato = memchr::memmem::find(&mensaje.datos, br#""e":"trade""#).and_then(|_| {
                // El analizador modifica el texto. El host aún necesita los bytes originales.
                let mut copia = mensaje.datos.clone();
                let texto = std::str::from_utf8_mut(&mut copia).ok()?;
                Some(parse_binance_trade_con_id(texto)?.5.to_owned())
            });
            if let Some(s) = &trato {
                *self.esperan.entry(s.clone()).or_default() += 1;
            }
            let corte = mensaje.es_centinela() || marca.1 || marca.0 != self.ultima;
            self.cortes += usize::from(corte);
            self.ultima = marca.0;
            self.cola.push_back(Fila {
                mensaje,
                trato,
                marca,
                corte,
            });
        }
    }
    pub fn turno(&mut self, trato: Option<&str>, panico: bool, ahora: Instant) -> TurnoEntrada {
        let Some(s) = trato else { return panico.into() };
        self.adelantar();
        // Detrás de un corte se han perdido tratos: el de ahora tampoco es el último de su moneda.
        if self.cortes == 0 && self.esperan.get(s).is_none_or(|n| *n == 0) {
            self.desde.remove(s);
            return panico.into();
        }
        let inicio = self.desde.entry(s.to_owned()).or_insert(ahora);
        if ahora.duration_since(*inicio) < Duration::from_millis(25) {
            return TurnoEntrada::INTERMEDIO;
        }
        *inicio = ahora;
        panico.into()
    }
}

/// P-6 — Parser de TODOS los niveles del stream @depth5 (hasta 5 por lado).
/// Es el ÚNICO parser de libro del host (RET-45: el L1 `parse_binance_depth`
/// sólo vivía en tests; su mejor nivel es el nivel 0 de éste).
/// Rellena arrays del caller (zero-alloc) y devuelve
/// (event_time, symbol, last_update_id, n_levels_válidos).
/// Prerrequisito del SpoofingDetector: los muros viven más allá del best.
pub fn parse_binance_depth5_levels<'a>(
    json_str: &'a mut str,
    bids_out: &mut [(f64, f64); 5],
    asks_out: &mut [(f64, f64); 5],
) -> Option<(i64, &'a str, i64, usize)> {
    let (e, s, u, n, _, _) = parse_binance_depth5_con_secuencia(json_str, bids_out, asks_out)?;
    Some((e, s, u, n))
}

/// Hora, moneda, última actualización, niveles, hora de la bolsa (T) y actualización anterior (pu).
pub type ConSecuencia<'a> = (i64, &'a str, i64, usize, u64, Option<u64>);

/// Extrae también T y pu en el mismo parseo. Si faltan, no hay prueba de retiradas.
pub fn parse_binance_depth5_con_secuencia<'a>(
    json_str: &'a mut str,
    bids_out: &mut [(f64, f64); 5],
    asks_out: &mut [(f64, f64); 5],
) -> Option<ConSecuencia<'a>> {
    let bytes: &'a mut [u8] = unsafe { json_str.as_bytes_mut() };
    let parsed = simd_json::to_borrowed_value(bytes).ok()?;
    let data = if let Some(d) = parsed.get("data") {
        d
    } else {
        &parsed
    };
    let e = data.get("E")?.as_i64()?;
    let s_temp = data.get("s")?.as_str()?;
    let s: &'a str = unsafe { std::mem::transmute(s_temp) };
    let last_update_id = data.get("u")?.as_i64()?;

    let fill = |arr: &simd_json::BorrowedValue<'a>, out: &mut [(f64, f64); 5]| -> usize {
        let mut n = 0usize;
        if let Some(levels) = arr.as_array() {
            for lv in levels.iter().take(5) {
                let Some(pair) = lv.as_array() else { continue };
                let (Some(p), Some(q)) = (
                    pair.get(0).and_then(|v| v.as_str()),
                    pair.get(1).and_then(|v| v.as_str()),
                ) else {
                    continue;
                };
                let (Ok(p), Ok(q)) = (p.parse::<f64>(), q.parse::<f64>()) else {
                    continue;
                };
                if p > 0.0 && q >= 0.0 && p.is_finite() && q.is_finite() {
                    out[n] = (p, q);
                    n += 1;
                }
            }
        }
        n
    };

    let bids = data.get("b")?;
    let asks = data.get("a")?;
    let nb = fill(bids, bids_out);
    let na = fill(asks, asks_out);
    if nb == 0 || na == 0 {
        return None;
    }
    // FIX #1417: libro cruzado al mejor nivel ⇒ corrupto.
    if bids_out[0].0 >= asks_out[0].0 {
        return None;
    }
    let corte = data.get("T").and_then(|v| v.as_u64()).unwrap_or(0);
    let previo = data.get("pu").and_then(|v| v.as_u64());
    Some((e, s, last_update_id, nb.min(na), corte, previo))
}

/// Parses a Binance Trade JSON string.
/// Returns (Event_time, trade_time, price, qty, is_buyer_maker, symbol)
pub fn parse_binance_trade<'a>(
    json_str: &'a mut str,
) -> Option<(i64, i64, f64, f64, bool, &'a str)> {
    let (e, t, p, q, m, s, _) = parse_binance_trade_con_id(json_str)?;
    Some((e, t, p, q, m, s))
}

/// El identificador t pertenece a la cinta de operaciones, nunca a la secuencia u del libro.
pub fn parse_binance_trade_con_id<'a>(
    json_str: &'a mut str,
) -> Option<(i64, i64, f64, f64, bool, &'a str, u64)> {
    let bytes: &'a mut [u8] = unsafe { json_str.as_bytes_mut() };
    let parsed = simd_json::to_borrowed_value(bytes).ok()?;
    let data = if let Some(d) = parsed.get("data") {
        d
    } else {
        &parsed
    };

    let e = data.get("E")?.as_i64()?;
    let t = data.get("T")?.as_i64()?;
    let p = data.get("p")?.as_str()?.parse::<f64>().ok()?;
    let q = data.get("q")?.as_str()?.parse::<f64>().ok()?;
    let m = data.get("m")?.as_bool()?;
    let s_temp = data.get("s")?.as_str()?;
    let s: &'a str = unsafe { std::mem::transmute(s_temp) };

    // FIX #1472: Data Integrity Validation & Finitude
    if p <= 0.0 || q < 0.0 || !p.is_finite() || !q.is_finite() {
        return None;
    }

    let id = data.get("t").and_then(|v| v.as_u64()).unwrap_or(0);
    Some((e, t, p, q, m, s, id))
}

pub type KlineData<'a> = (i64, &'a str, f64, f64, f64, f64, f64, bool);

/// Parses a Binance Kline/Candlestick JSON string.
/// Returns (Event_time, symbol, open, high, low, close, volume, is_kline_closed)
pub fn parse_binance_kline<'a>(json_str: &'a mut str) -> Option<KlineData<'a>> {
    let bytes: &'a mut [u8] = unsafe { json_str.as_bytes_mut() };
    let parsed = simd_json::to_borrowed_value(bytes).ok()?;
    let data = if let Some(d) = parsed.get("data") {
        d
    } else {
        &parsed
    };

    // Check if it's a kline event
    if data.get("e")?.as_str()? != "kline" {
        return None;
    }

    let e = data.get("E")?.as_i64()?;
    let s_temp = data.get("s")?.as_str()?;
    let s: &'a str = unsafe { std::mem::transmute(s_temp) };

    let k = data.get("k")?;
    let open = k.get("o")?.as_str()?.parse::<f64>().ok()?;
    let high = k.get("h")?.as_str()?.parse::<f64>().ok()?;
    let low = k.get("l")?.as_str()?.parse::<f64>().ok()?;
    let close = k.get("c")?.as_str()?.parse::<f64>().ok()?;
    let volume = k.get("v")?.as_str()?.parse::<f64>().ok()?;
    let is_closed = k.get("x")?.as_bool()?;

    // FIX #1472: Data Integrity Validation & Finitude
    if open <= 0.0
        || high < low
        || low <= 0.0
        || close <= 0.0
        || volume < 0.0
        || !open.is_finite()
        || !high.is_finite()
        || !low.is_finite()
        || !close.is_finite()
        || !volume.is_finite()
    {
        return None; // Protect the engine from absurd or manipulated data
    }

    Some((e, s, open, high, low, close, volume, is_closed))
}

/// Veredicto de la guardia de secuencia del libro.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqVerdict {
    /// Mensaje nuevo: se procesa.
    Accept,
    /// `update_id` no posterior al último aceptado: rancio, duplicado o fuera
    /// de orden. Se descarta.
    Stale,
    /// Tras una racha de descartes se asume un reinicio de la secuencia del
    /// exchange y se acepta este mensaje como nuevo origen.
    Resync,
}

/// D-610 (DÉCIMA OLA) — GUARDIA DE SECUENCIA DEL LIBRO POR SÍMBOLO.
///
/// `parse_binance_depth` (el parser L1, retirado en RET-45) extraía el `u`
/// (final update id) de cada mensaje y el despacho del motor lo descartaba. Sin comprobar su monotonía el motor no
/// podía detectar tres fallos silenciosos: libro rancio tras una reconexión,
/// mensajes reordenados por la multiplexación —el precio «retrocede» y OBI,
/// OFI y microprecio se calculan sobre un estado viejo— y mensajes duplicados.
///
/// Una guardia estrictamente monótona tiene un modo de fallo propio: si el
/// exchange reiniciara su secuencia, descartaría ese símbolo para siempre. Por
/// eso, tras `RESYNC_AFTER` descartes consecutivos, acepta y resincroniza.
pub struct BookSequenceGuard {
    last: Vec<i64>,
    stale_streak: Vec<u32>,
    /// Mensajes descartados por no ser posteriores al último aceptado.
    pub dropped: u64,
    /// Resincronizaciones por racha de descartes.
    pub resyncs: u64,
}

impl BookSequenceGuard {
    /// Descartes consecutivos tras los que se asume un reinicio de la
    /// secuencia: 50 mensajes del stream `depth@100ms` son 5 segundos sin un
    /// solo `update_id` nuevo, mucho más de lo que dura un reordenamiento
    /// transitorio de la multiplexación.
    pub const RESYNC_AFTER: u32 = 50;

    pub fn new(symbols: usize) -> Self {
        Self {
            last: vec![i64::MIN; symbols],
            stale_streak: vec![0; symbols],
            dropped: 0,
            resyncs: 0,
        }
    }

    pub fn check(&mut self, symbol_id: usize, update_id: i64) -> SeqVerdict {
        if symbol_id >= self.last.len() {
            // Símbolo fuera del universo custodiado: no hay estado que comparar.
            return SeqVerdict::Accept;
        }
        if update_id > self.last[symbol_id] {
            self.last[symbol_id] = update_id;
            self.stale_streak[symbol_id] = 0;
            return SeqVerdict::Accept;
        }
        self.stale_streak[symbol_id] += 1;
        if self.stale_streak[symbol_id] >= Self::RESYNC_AFTER {
            self.last[symbol_id] = update_id;
            self.stale_streak[symbol_id] = 0;
            self.resyncs += 1;
            return SeqVerdict::Resync;
        }
        self.dropped += 1;
        SeqVerdict::Stale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secuencias_de_libro_y_operaciones_no_se_confunden() {
        let mut mensaje = r#"{"data":{"E":501,"T":500,"s":"X","u":42,"pu":35,
            "b":[["100","1"]],"a":[["101","2"]]}}"#
            .to_owned();
        let mut compras = [(0.0, 0.0); 5];
        let mut ventas = compras;
        let datos = parse_binance_depth5_con_secuencia(&mut mensaje, &mut compras, &mut ventas);
        assert_eq!(datos, Some((501, "X", 42, 1, 500, Some(35))));
        let mut operacion =
            r#"{"E":506,"T":505,"s":"X","t":81,"p":"100","q":"2","m":true}"#.to_owned();
        assert_eq!(
            parse_binance_trade_con_id(&mut operacion),
            Some((506, 505, 100.0, 2.0, true, "X", 81))
        );
    }

    #[test]
    fn metadatos_ausentes_conservan_el_parseo_anterior_sin_fabricar_secuencia() {
        let mut mensaje = r#"{"E":501,"s":"X","u":42,
            "b":[["100","1"],["99","NaN"]],"a":[["101","2"]]}"#
            .to_owned();
        let mut clasico = mensaje.clone();
        let mut compras = [(0.0, 0.0); 5];
        let mut ventas = compras;
        assert_eq!(
            parse_binance_depth5_levels(&mut clasico, &mut compras, &mut ventas),
            Some((501, "X", 42, 1))
        );
        assert_eq!(
            parse_binance_depth5_con_secuencia(&mut mensaje, &mut compras, &mut ventas),
            Some((501, "X", 42, 1, 0, None))
        );
    }

    /// P-6 — el parser multi-nivel extrae TODOS los niveles del @depth5 en
    /// orden, con el mejor nivel en [0], y rechaza libros cruzados.
    #[test]
    fn p6_parse_depth5_levels_extrae_los_cinco_niveles() {
        let mut msg = String::from(
            r#"{"e":"depthUpdate","E":1700000000123,"s":"NEARUSDT","U":1,"u":42,"pu":37,"T":1700000000120,
                "b":[["3.10","100.0"],["3.09","500.0"],["3.08","50.0"],["3.07","10.0"],["3.06","90000.0"]],
                "a":[["3.11","80.0"],["3.12","700.0"],["3.13","20.0"],["3.14","5.0"],["3.15","60000.0"]]}"#,
        );
        let mut bids = [(0.0f64, 0.0f64); 5];
        let mut asks = [(0.0f64, 0.0f64); 5];
        let mut clasico = msg.clone();
        let (e, sym, uid, n, corte, previo) =
            parse_binance_depth5_con_secuencia(&mut msg, &mut bids, &mut asks)
                .expect("payload válido");
        assert_eq!(e, 1700000000123);
        assert_eq!(sym, "NEARUSDT");
        assert_eq!(uid, 42);
        assert_eq!((previo, corte), (Some(37), 1700000000120));
        assert_eq!(
            parse_binance_depth5_levels(&mut clasico, &mut bids, &mut asks),
            Some((e, sym, uid, n))
        );
        assert_eq!(n, 5);
        // El mejor nivel es el [0].
        assert_eq!(bids[0], (3.10, 100.0));
        assert_eq!(asks[0], (3.11, 80.0));
        // El muro máximo del bid vive en el nivel 4 (90000 × 3.06): SOLO
        // visible con el parser multi-nivel — el motivo de P-6.
        let max_bid_wall = bids.iter().map(|&(p, q)| p * q).fold(0.0, f64::max);
        assert!((max_bid_wall - 3.06 * 90000.0).abs() < 1e-6);
        let max_ask_wall = asks.iter().map(|&(p, q)| p * q).fold(0.0, f64::max);
        assert!((max_ask_wall - 3.15 * 60000.0).abs() < 1e-6);
    }

    #[test]
    fn p6_parse_depth5_rechaza_libro_cruzado() {
        let mut msg = String::from(
            r#"{"e":"depthUpdate","E":1,"s":"XUSDT","U":1,"u":2,
                "b":[["5.0","1.0"],["4.9","1.0"]],
                "a":[["4.99","1.0"],["5.0","1.0"]]}"#,
        );
        let mut bids = [(0.0f64, 0.0f64); 5];
        let mut asks = [(0.0f64, 0.0f64); 5];
        assert!(parse_binance_depth5_levels(&mut msg, &mut bids, &mut asks).is_none());
    }

    #[test]
    fn d610_acepta_secuencia_creciente_y_descarta_rancios() {
        let mut g = BookSequenceGuard::new(2);
        assert_eq!(g.check(0, 100), SeqVerdict::Accept);
        assert_eq!(g.check(0, 101), SeqVerdict::Accept);
        assert_eq!(g.check(0, 101), SeqVerdict::Stale, "duplicado");
        assert_eq!(g.check(0, 99), SeqVerdict::Stale, "fuera de orden");
        assert_eq!(g.check(0, 102), SeqVerdict::Accept);
        assert_eq!(g.dropped, 2);
    }

    #[test]
    fn d610_cada_simbolo_tiene_su_propia_secuencia() {
        let mut g = BookSequenceGuard::new(2);
        assert_eq!(g.check(0, 500), SeqVerdict::Accept);
        assert_eq!(
            g.check(1, 10),
            SeqVerdict::Accept,
            "otro símbolo, otra secuencia"
        );
        assert_eq!(g.check(1, 9), SeqVerdict::Stale);
    }

    #[test]
    fn d610_resincroniza_tras_un_reinicio_de_la_secuencia() {
        let mut g = BookSequenceGuard::new(1);
        assert_eq!(g.check(0, 1_000_000), SeqVerdict::Accept);
        for i in 0..(BookSequenceGuard::RESYNC_AFTER - 1) {
            assert_eq!(g.check(0, 10 + i as i64), SeqVerdict::Stale);
        }
        assert_eq!(
            g.check(0, 60),
            SeqVerdict::Resync,
            "no puede quedar ciego para siempre"
        );
        assert_eq!(g.check(0, 61), SeqVerdict::Accept);
        assert_eq!(g.resyncs, 1);
    }

    #[test]
    fn d610_simbolo_fuera_del_universo_no_se_bloquea() {
        let mut g = BookSequenceGuard::new(1);
        assert_eq!(g.check(7, 1), SeqVerdict::Accept);
    }

    /// RET-45 — migración del contrato del parser L1 retirado al nivel 0 de
    /// depth5: un mensaje de UN nivel por lado da n = 1 y el mejor nivel
    /// intacto; un libro cruzado (bid ≥ ask) se rechaza.
    #[test]
    fn ret45_depth5_un_nivel_por_lado_y_rechazo_de_libro_cruzado() {
        let mut valid_depth = r#"{"e":"depthUpdate","E":1672531200000,"s":"BTCUSDT","u":12345,"b":[["60000.0","1.5"]],"a":[["60001.0","2.0"]]}"#.to_string();
        let mut bids = [(0.0f64, 0.0f64); 5];
        let mut asks = [(0.0f64, 0.0f64); 5];
        let (e, s, u, n, corte, previo) =
            parse_binance_depth5_con_secuencia(&mut valid_depth, &mut bids, &mut asks)
                .expect("payload de un nivel válido");
        assert_eq!(e, 1672531200000);
        assert_eq!(s, "BTCUSDT");
        assert_eq!(u, 12345);
        assert_eq!((previo, corte), (None, 0));
        assert_eq!(n, 1);
        assert_eq!(bids[0], (60000.0, 1.5));
        assert_eq!(asks[0], (60001.0, 2.0));

        // Crossed book rejection (bid >= ask)
        let mut crossed_depth = r#"{"e":"depthUpdate","E":1672531200000,"s":"BTCUSDT","u":12345,"b":[["60005.0","1.5"]],"a":[["60001.0","2.0"]]}"#.to_string();
        assert!(parse_binance_depth5_levels(&mut crossed_depth, &mut bids, &mut asks).is_none());
    }

    #[test]
    fn test_parse_binance_trade_valid_and_negative_rejection() {
        let mut valid_trade = r#"{"e":"trade","E":1672531200000,"s":"BTCUSDT","t":100,"p":"60000.5","q":"0.1","T":1672531200000,"m":true}"#.to_string();
        let mut clasico = valid_trade.clone();
        let res = parse_binance_trade_con_id(&mut valid_trade);
        assert!(res.is_some());
        let (e, t, p, q, m, s, id) = res.unwrap();
        assert_eq!(id, 100);
        assert_eq!(parse_binance_trade(&mut clasico), Some((e, t, p, q, m, s)));
        assert_eq!(e, 1672531200000);
        assert_eq!(t, 1672531200000);
        assert_eq!(p, 60000.5);
        assert_eq!(q, 0.1);
        assert!(m);
        assert_eq!(s, "BTCUSDT");

        // Negative price rejection
        let mut invalid_trade = r#"{"e":"trade","E":1672531200000,"s":"BTCUSDT","t":100,"p":"-10.0","q":"0.1","T":1672531200000,"m":true}"#.to_string();
        assert!(parse_binance_trade(&mut invalid_trade).is_none());
    }

    #[test]
    fn test_parse_binance_kline_valid_and_integrity() {
        let mut valid_kline = r#"{"e":"kline","E":1672531200000,"s":"BTCUSDT","k":{"o":"60000.0","h":"60100.0","l":"59900.0","c":"60050.0","v":"10.5","x":true}}"#.to_string();
        let res = parse_binance_kline(&mut valid_kline);
        assert!(res.is_some());
        let (e, s, open, high, low, close, vol, is_closed) = res.unwrap();
        assert_eq!(e, 1672531200000);
        assert_eq!(s, "BTCUSDT");
        assert_eq!(open, 60000.0);
        assert_eq!(high, 60100.0);
        assert_eq!(low, 59900.0);
        assert_eq!(close, 60050.0);
        assert_eq!(vol, 10.5);
        assert!(is_closed);

        // Invalid OHLC (high < low)
        let mut invalid_kline = r#"{"e":"kline","E":1672531200000,"s":"BTCUSDT","k":{"o":"60000.0","h":"59800.0","l":"59900.0","c":"60050.0","v":"10.5","x":true}}"#.to_string();
        assert!(parse_binance_kline(&mut invalid_kline).is_none());
    }
}
