use execution_engine::executor::{ExecutionProvider, OrderExecutor};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

pub fn host(base: &str) -> String {
    quantum_arena::freno_binance::host_de(base).unwrap()
}

pub async fn responder(oyente: &TcpListener, ruta: &str, estado: &str) {
    let (conexion, _) = oyente.accept().await.unwrap();
    let mut peticion = BufReader::new(conexion);
    let mut linea = String::new();
    while !linea.ends_with("\r\n\r\n") {
        assert_ne!(peticion.read_line(&mut linea).await.unwrap(), 0);
    }
    assert!(linea.starts_with(ruta), "{linea}");
    let cuerpo = if ruta == "POST /fapi/v1/order?" {
        let id = linea
            .split("newClientOrderId=")
            .nth(1)
            .unwrap()
            .split('&')
            .next()
            .unwrap();
        format!(
            r#"{{"orderId":7,"symbol":"BTCUSDT","status":"FILLED","clientOrderId":"{id}","origQty":"0.010","executedQty":"0.010","avgPrice":"60000","side":"SELL","type":"MARKET"}}"#
        )
    } else {
        if ruta.contains("algoOrder") {
            assert!(linea.contains("type=STOP_MARKET"));
        }
        String::new()
    };
    let r = format!(
        "HTTP/1.1 {estado}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{cuerpo}",
        cuerpo.len()
    );
    peticion.get_mut().write_all(r.as_bytes()).await.unwrap();
}

// La rama de papel del stop omite la cuota. Aquí se exigen los dos POST reales en loopback.
pub async fn salida_y_stop(destino: &str) {
    let oyente = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ex = OrderExecutor::new(String::new(), String::new(), true)
        .con_host_local(destino, oyente.local_addr().unwrap().port())
        .unwrap();
    assert_eq!(host(ex.client().get_base_url()), destino);
    let servidor = async {
        responder(&oyente, "POST /fapi/v1/order?", "200 OK").await;
        responder(&oyente, "POST /fapi/v1/algoOrder?", "200 OK").await;
    };
    let envios = async {
        ex.execute_reduce_only_market("BTCUSDT", true, 0.01, 0.001)
            .await
            .expect("salida");
        ex.place_algo_leg(
            "BTCUSDT",
            true,
            "STOP_MARKET",
            0.01,
            55000.0,
            0.001,
            0.1,
            "sl",
            false,
            false,
        )
        .await
        .expect("stop");
    };
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(servidor, envios);
    })
    .await
    .expect("dos envíos a la primera");
}
