//! Usa la interfaz anterior para aislar el fallo de la pausa global.
use data_pipeline::spot_feed::BINANCE_SPOT_REST_BASE;
use execution_engine::executor::OrderExecutor;
use futures_util::FutureExt;
use quantum_arena::freno_binance;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[tokio::test]
async fn ficha11_un_429_de_contado_no_frena_una_salida_de_futuros() {
    let oyente = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let local = oyente.local_addr().unwrap();
    let url = reqwest::Url::parse(BINANCE_SPOT_REST_BASE).unwrap();
    let host = url.host_str().unwrap();
    let cliente = reqwest::Client::builder()
        .no_proxy()
        .resolve(host, local)
        .build()
        .unwrap();
    let libro = || {
        cliente.get(format!(
            "http://{host}:{}/api/v3/ticker/bookTicker",
            local.port()
        ))
    };
    let servidor = async {
        let (mut s, _) = oyente.accept().await.unwrap();
        let _ = s.read(&mut [0; 4096]).await.unwrap();
        s.write_all(
            b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 60\r\nContent-Length: 0\r\n\r\n",
        )
        .await
        .unwrap();
    };
    let mut ex = OrderExecutor::new(String::new(), String::new(), false);
    ex.set_paper_trading(true);
    let prueba = async {
        let ((), r) = tokio::join!(servidor, freno_binance::leer(libro()));
        assert_eq!(r.unwrap().status().as_u16(), 429);
        let pausa = freno_binance::leer(libro())
            .now_or_never()
            .unwrap()
            .unwrap_err();
        assert!(pausa.starts_with("RATE_LIMIT_COOLDOWN"));
        // La salida consulta la cuota antes de entrar en modo papel.
        let r = ex
            .execute_reduce_only_market_with_report("BTCUSDT", true, 0.01, 0.001)
            .await;
        assert!(r.is_ok(), "{r:?}");
    };
    tokio::time::timeout(std::time::Duration::from_secs(5), prueba)
        .await
        .unwrap();
}
