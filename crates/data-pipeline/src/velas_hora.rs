//! Las últimas velas de una hora de una moneda, con su prima, para la previsión del riesgo
//! (`signal_engine::riesgo_previsto`). Datos públicos, sin clave: dos peticiones de peso 10 por moneda.

use serde_json::Value;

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

/// Pide las `n` últimas velas cerradas de `simbolo`. `None` si alguna de las dos peticiones falla.
pub async fn pedir(
    cliente: &reqwest::Client,
    base: &str,
    simbolo: &str,
    ultima_ms: u64,
    n: usize,
) -> Option<VelasHora> {
    let trae = |ruta: &'static str| async move {
        let url = format!(
            "{base}/fapi/v1/{ruta}?symbol={simbolo}&interval=1h&limit={n}&endTime={}",
            ultima_ms + HORA_MS - 1
        );
        let r = cliente.get(&url).send().await.ok()?;
        r.error_for_status().ok()?.json::<Value>().await.ok()
    };
    let velas = trae("klines").await?;
    let prima = trae("premiumIndexKlines").await?;
    rejilla(&velas, &prima, ultima_ms, n)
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
    fn la_ultima_cerrada() {
        assert_eq!(ultima_cerrada(13 * HORA_MS + 5), 12 * HORA_MS);
        assert_eq!(ultima_cerrada(0), 0);
    }
}
