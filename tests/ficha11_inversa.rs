//! Proceso aparte para invertir los dominios sin acortar ninguna pausa de la prueba directa.
mod ficha11;
use data_pipeline::spot_feed::BINANCE_SPOT_REST_BASE;
use execution_engine::client::BINANCE_BASE_URL;
use execution_engine::reconexion_ws::espera_pedida_por_error;
use execution_engine::user_data_stream::WS_PRIVADO_MAINNET;
use ficha11::{host, salida_y_stop};
use quantum_arena::freno_binance::{avisar, comprobar, iniciar};
use std::time::Duration;

#[tokio::test]
async fn ficha11_los_rechazos_de_fstream_y_demo_no_frenan_fapi() {
    iniciar();
    let futuros = host(BINANCE_BASE_URL);
    let demo = format!("demo-{futuros}");
    let ws = host(WS_PRIVADO_MAINNET);
    let rechazo = tokio_tungstenite::tungstenite::http::Response::builder()
        .status(429)
        .header("Retry-After", "600")
        .body(None)
        .unwrap();
    let error = tokio_tungstenite::tungstenite::Error::Http(rechazo);
    assert_eq!(
        espera_pedida_por_error(&ws, &error),
        Some(Duration::from_secs(600))
    );
    assert!(comprobar(&ws).is_err());
    assert!(comprobar(&futuros).is_ok());
    salida_y_stop(&futuros).await;
    let _ = avisar(&demo, 418, Some("600"));
    assert!(comprobar(&demo).is_err());
    assert!(comprobar(&host(BINANCE_SPOT_REST_BASE)).is_ok());
    salida_y_stop(&futuros).await;
}
