//! Las últimas velas de una hora de una moneda, con su prima, para la previsión del riesgo
//! (`signal_engine::riesgo_previsto`). Datos públicos, sin clave: dos peticiones de peso 10 por moneda.

use serde_json::Value;
use std::time::Duration;

pub const HORA_MS: u64 = 3_600_000;

/// Una rejilla de `n` horas seguidas; la última posición es la última vela cerrada y `NaN` es que falta.
#[derive(Clone, Debug, PartialEq)]
pub struct VelasHora {
    pub cierre: Vec<f64>,
    pub alto: Vec<f64>,
    pub bajo: Vec<f64>,
    pub volumen_usdt: Vec<f64>,
    pub prima: Vec<f64>,
}

/// Apertura de la última vela cerrada a la hora `ahora_ms`.
pub fn ultima_cerrada(ahora_ms: u64) -> u64 {
    (ahora_ms / HORA_MS).saturating_sub(1) * HORA_MS
}

fn numero(fila: &Value, i: usize) -> f64 {
    let x = fila.get(i);
    x.and_then(|x| x.as_str().and_then(|s| s.parse().ok()).or(x.as_f64()))
        .unwrap_or(f64::NAN)
}

/// Coloca las respuestas de `/fapi/v1/klines` y `/fapi/v1/premiumIndexKlines` en su hora. La vela que
/// aún no ha cerrado y las anteriores a la rejilla se ignoran.
pub fn rejilla(velas: &Value, prima: &Value, ultima_ms: u64, n: usize) -> Option<VelasHora> {
    let vacia = || vec![f64::NAN; n];
    let mut r = VelasHora {
        cierre: vacia(),
        alto: vacia(),
        bajo: vacia(),
        volumen_usdt: vacia(),
        prima: vacia(),
    };
    let puesto = |fila: &Value| {
        let atras = ultima_ms.checked_sub(fila.get(0)?.as_u64()?)?;
        (n as u64)
            .checked_sub(1 + atras / HORA_MS)
            .map(|i| i as usize)
    };
    for fila in velas.as_array()? {
        let Some(i) = puesto(fila) else { continue };
        let (c, a, b, v) = (
            numero(fila, 4),
            numero(fila, 2),
            numero(fila, 3),
            numero(fila, 7),
        );
        if !(c > 0.0 && a >= b && b > 0.0) {
            continue;
        }
        (r.cierre[i], r.alto[i], r.bajo[i], r.volumen_usdt[i]) = (c, a, b, v);
    }
    for fila in prima.as_array()? {
        if let Some(i) = puesto(fila) {
            r.prima[i] = numero(fila, 4);
        }
    }
    Some(r)
}

/// Por qué no hay velas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fallo {
    /// La red, el símbolo o la respuesta. La moneda se queda sin dato esta hora.
    SinDato,
    /// Binance pide parar (429, o 418 si ya ha bloqueado). Nadie debe pedir nada hasta que pase.
    Espera(Duration),
}

/// Lo que pide esperar una respuesta 429 o 418: lo que diga `Retry-After` y, si no dice nada, uno o
/// cinco minutos.
fn espera(estado: u16, retry_after: Option<&str>) -> Option<Duration> {
    let defecto = match estado {
        429 => 60,
        418 => 300,
        _ => return None,
    };
    let dice = retry_after.and_then(|v| v.trim().parse().ok());
    Some(Duration::from_secs(
        dice.filter(|s| *s > 0).unwrap_or(defecto),
    ))
}

/// Pide las `n` últimas velas cerradas de `simbolo`.
pub async fn pedir(
    cliente: &reqwest::Client,
    base: &str,
    simbolo: &str,
    ultima_ms: u64,
    n: usize,
) -> Result<VelasHora, Fallo> {
    let trae = |ruta: &'static str| async move {
        let url = format!(
            "{base}/fapi/v1/{ruta}?symbol={simbolo}&interval=1h&limit={n}&endTime={}",
            ultima_ms + HORA_MS - 1
        );
        let sin_dato = |_: reqwest::Error| Fallo::SinDato;
        // Con el host en pausa no se pide nada, tampoco la segunda lista.
        let host = quantum_arena::freno_binance::host_de(&url).map_err(|_| Fallo::SinDato)?;
        if let Some(e) = quantum_arena::freno_binance::restante(&host) {
            return Err(Fallo::Espera(e));
        }
        let r = cliente.get(&url).send().await.map_err(sin_dato)?;
        let dice = r.headers().get("Retry-After");
        if let Some(e) = espera(r.status().as_u16(), dice.and_then(|v| v.to_str().ok())) {
            quantum_arena::freno_binance::iniciar();
            quantum_arena::freno_binance::prolongar(&host, e);
            return Err(Fallo::Espera(e));
        }
        let r = r.error_for_status().map_err(sin_dato)?;
        r.json::<Value>().await.map_err(sin_dato)
    };
    let velas = trae("klines").await?;
    let prima = trae("premiumIndexKlines").await?;
    rejilla(&velas, &prima, ultima_ms, n).ok_or(Fallo::SinDato)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn vela(hora: u64, cierre: &str) -> Value {
        json!([
            hora * HORA_MS,
            "1",
            "12",
            "8",
            cierre,
            "100",
            0,
            "1000",
            5,
            "75",
            "750",
            "0"
        ])
    }

    #[test]
    fn cada_vela_en_su_hora() {
        // falta la hora 11, la 13 no ha cerrado y la 8 es anterior a la rejilla
        let velas = json!([vela(8, "7"), vela(10, "10"), vela(12, "11"), vela(13, "99")]);
        let prima = json!([[12 * HORA_MS, "0", "0", "0", "-0.0004"]]);
        let r = rejilla(&velas, &prima, 12 * HORA_MS, 4).unwrap();
        assert!(r.cierre[0].is_nan() && r.cierre[2].is_nan());
        assert_eq!((r.cierre[1], r.cierre[3]), (10.0, 11.0));
        assert_eq!((r.alto[3], r.bajo[3]), (12.0, 8.0));
        assert_eq!(r.volumen_usdt[3], 1000.0);
        assert_eq!(r.prima[3], -0.0004);
        assert!(r.prima[1].is_nan());
    }

    #[test]
    fn lo_roto_no_entra() {
        assert!(rejilla(&json!({"code": -1121}), &json!([]), 0, 4).is_none());
        let mala = json!([
            [12 * HORA_MS, "1", "8", "12", "0", "0", 0, "0", 0, "0", "0"],
            ["x"],
            7
        ]);
        let r = rejilla(&mala, &json!([]), 12 * HORA_MS, 4).unwrap();
        assert!(r.cierre.iter().all(|x| x.is_nan()));
    }

    #[test]
    fn cuanto_hay_que_esperar() {
        let s = |n| Some(Duration::from_secs(n));
        assert_eq!(espera(429, Some(" 7 ")), s(7));
        assert_eq!(espera(429, None), s(60));
        assert_eq!(espera(418, Some("0")), s(300));
        assert_eq!(espera(418, Some("mañana")), s(300));
        assert_eq!(espera(500, Some("7")), None);
        assert_eq!(espera(200, None), None);
    }

    /// Con un 429 no se hace ni la segunda petición de esa moneda.
    #[tokio::test]
    async fn un_429_corta_en_la_primera_peticion() {
        use std::io::{Read, Write};
        let oye = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", oye.local_addr().unwrap());
        let servidor = std::thread::spawn(move || {
            let (mut c, _) = oye.accept().unwrap();
            let _ = c.read(&mut [0; 4096]).unwrap();
            let r = "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 9\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            c.write_all(r.as_bytes()).unwrap();
            drop(c);
            oye.set_nonblocking(true).unwrap();
            std::thread::sleep(Duration::from_millis(200));
            oye.accept().is_ok()
        });
        let cliente = reqwest::Client::builder().no_proxy().build().unwrap();
        let r = pedir(&cliente, &base, "BTCUSDT", 12 * HORA_MS, 4).await;
        assert_eq!(r.err(), Some(Fallo::Espera(Duration::from_secs(9))));
        assert!(!servidor.join().unwrap(), "hubo una segunda petición");
    }

    #[test]
    fn la_ultima_cerrada() {
        assert_eq!(ultima_cerrada(13 * HORA_MS + 5), 12 * HORA_MS);
        assert_eq!(ultima_cerrada(0), 0);
    }
}
