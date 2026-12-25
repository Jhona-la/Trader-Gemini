//! La pausa se comparte sólo entre peticiones al mismo host, con reloj monotónico.
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static PAUSAS: OnceLock<(Instant, Mutex<HashMap<String, Duration>>)> = OnceLock::new();

/// El motor la activa antes del primer envío. Los clientes aislados conservan su freno local.
pub fn iniciar() {
    PAUSAS.get_or_init(|| (Instant::now(), Mutex::default()));
}

pub fn host_de(base: &str) -> Result<String, String> {
    reqwest::Url::parse(base)
        .ok()
        .and_then(|url| url.host_str().map(str::to_owned))
        .ok_or_else(|| "URL de Binance sin host".to_owned())
}

pub fn prolongar(host: &str, espera: Duration) {
    if let Some((origen, pausas)) = PAUSAS.get() {
        let fin = origen.elapsed().saturating_add(espera);
        let mut pausas = pausas.lock().unwrap_or_else(|e| e.into_inner());
        let hasta = pausas.entry(host.to_owned()).or_default();
        *hasta = (*hasta).max(fin);
    }
}

/// Lo que queda de pausa en ese host, si la hay.
pub fn restante(host: &str) -> Option<Duration> {
    let (origen, pausas) = PAUSAS.get()?;
    let fin = *pausas.lock().unwrap_or_else(|e| e.into_inner()).get(host)?;
    fin.checked_sub(origen.elapsed()).filter(|d| !d.is_zero())
}

pub fn comprobar(host: &str) -> Result<(), String> {
    if let Some(d) = restante(host) {
        return Err(format!(
            "RATE_LIMIT_COOLDOWN: pausa de {host}, quedan {} ms",
            d.as_millis()
        ));
    }
    Ok(())
}

/// Antes de reconectar. Nunca se mantiene el candado al dormir.
pub async fn esperar(host: &str) {
    iniciar();
    while let Some(d) = restante(host) {
        tokio::time::sleep(d).await;
    }
}

pub fn avisar(host: &str, estado: u16, retry_after: Option<&str>) -> Option<Duration> {
    let defecto = match estado {
        429 => 60,
        418 => 300,
        _ => return None,
    };
    let espera = crate::reconexion_ws::espera_pedida(estado, retry_after)
        .filter(|d| !d.is_zero())
        .unwrap_or(Duration::from_secs(defecto));
    prolongar(host, espera);
    Some(espera)
}

/// Usa el cliente y la URL de la petición original, incluso si hubo una redirección.
pub async fn leer(peticion: reqwest::RequestBuilder) -> Result<reqwest::Response, String> {
    iniciar();
    let (cliente, peticion) = peticion.build_split();
    let peticion = peticion.map_err(|e| e.to_string())?;
    let host = peticion
        .url()
        .host_str()
        .ok_or("URL de Binance sin host")?
        .to_owned();
    comprobar(&host)?;
    let respuesta = cliente.execute(peticion).await.map_err(|e| e.to_string())?;
    let cabecera = respuesta
        .headers()
        .get("Retry-After")
        .and_then(|v| v.to_str().ok());
    let _ = avisar(&host, respuesta.status().as_u16(), cabecera);
    Ok(respuesta)
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn ficha11_espera_de_los_lectores() {
        iniciar();
        let segundos = |s| Some(Duration::from_secs(s));
        let aviso = |estado, valor| avisar("lector.test", estado, valor);
        assert_eq!(aviso(429, Some(" 7 ")), segundos(7));
        assert_eq!(aviso(429, None), segundos(60));
        assert_eq!(aviso(418, Some("0")), segundos(300));
        assert_eq!(aviso(418, Some("mal")), segundos(300));
        assert_eq!(aviso(503, Some("9")), None);
        assert_eq!(aviso(200, None), None);
    }

    #[test]
    fn ficha11_un_429_corto_no_acorta_un_418() {
        iniciar();
        let host = "plazo.test";
        let (origen, pausas) = PAUSAS.get().unwrap();
        let fin = || pausas.lock().unwrap()[host];
        let antes = origen.elapsed();
        let _ = avisar(host, 418, Some("600"));
        let largo = fin();
        assert!((antes..=origen.elapsed()).contains(&(largo - Duration::from_secs(600))));
        let _ = avisar(host, 429, Some("1"));
        assert_eq!(fin(), largo);
        assert!(comprobar(host).is_err());
    }

    #[test]
    fn ficha11_un_plazo_mayor_solo_amplia_su_host() {
        iniciar();
        let _ = avisar("uno.test", 429, Some("1"));
        let _ = avisar("dos.test", 429, Some("30"));
        let _ = avisar("uno.test", 418, Some("600"));
        assert!(restante("uno.test").unwrap() > Duration::from_secs(590));
        assert!(restante("dos.test").unwrap() <= Duration::from_secs(30));
        assert!(comprobar("tres.test").is_ok());
    }
}
