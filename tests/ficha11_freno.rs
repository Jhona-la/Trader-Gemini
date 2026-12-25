//! Cada prueba usa hosts distintos para que la pausa de una no alcance a las demás.
mod ficha11;
use data_pipeline::spot_feed::BINANCE_SPOT_REST_BASE;
use data_pipeline::velas_hora::{pedir, Fallo, HORA_MS};
use execution_engine::client::{BINANCE_BASE_URL, BINANCE_TESTNET_URL};
use execution_engine::executor::{ExecutionProvider, OrderExecutor};
use ficha11::{host, responder, salida_y_stop};
use futures_util::FutureExt;
use quantum_arena::freno_binance::{avisar, comprobar, iniciar, leer};
use std::time::Duration;
use tokio::net::TcpListener;

#[tokio::test]
async fn ficha11_el_429_de_velas_frena_prima_libro_ejecutor_y_clones() {
    let oyente = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", oyente.local_addr().unwrap());
    let cliente = reqwest::Client::builder().no_proxy().build().unwrap();
    let ex = OrderExecutor::new(String::new(), String::new(), true).con_base_de_prueba(&base);
    let clon = ex.client().clone();
    let prueba = async {
        let servidor = responder(&oyente, "GET /fapi/v1/klines?", "429 X\r\nRetry-After: 30");
        let ((), velas) = tokio::join!(servidor, pedir(&cliente, &base, "PRUEBA", HORA_MS, 1));
        assert_eq!(velas.err(), Some(Fallo::Espera(Duration::from_secs(30))));
        let frenado = |e: Option<String>| e.is_some_and(|s| s.starts_with("RATE_LIMIT_COOLDOWN"));
        assert!(frenado(
            ex.fetch_all_symbol_filters()
                .now_or_never()
                .and_then(Result::err)
        ));
        assert!(frenado(
            ex.fetch_position_risk()
                .now_or_never()
                .and_then(Result::err)
        ));
        assert!(frenado(
            clon.fetch_server_time()
                .now_or_never()
                .and_then(Result::err)
        ));
        let stop = ex.place_algo_leg(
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
        );
        assert!(frenado(stop.now_or_never().and_then(Result::err)));
        let libro = cliente.get(format!("{base}/api/v3/ticker/bookTicker"));
        assert!(frenado(leer(libro).now_or_never().and_then(Result::err)));
    };
    tokio::time::timeout(Duration::from_secs(5), prueba)
        .await
        .unwrap();
}

#[tokio::test]
async fn ficha11_contado_y_futuros_no_frenan_la_salida_ni_el_stop_en_demo() {
    iniciar();
    let futuros = host(BINANCE_BASE_URL);
    let demo = format!("demo-{futuros}");
    let contado = host(BINANCE_SPOT_REST_BASE);
    let _ = avisar(&contado, 429, Some("60"));
    let _ = avisar(&futuros, 418, Some("600"));
    assert!(comprobar(&contado).is_err() && comprobar(&futuros).is_err());
    salida_y_stop(&demo).await;
}

#[tokio::test]
async fn ficha11_el_429_del_ejecutor_avisa_a_los_lectores_de_su_base() {
    iniciar();
    let oyente = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ex = OrderExecutor::new(String::new(), String::new(), true)
        .con_host_local("ordenes.test", oyente.local_addr().unwrap().port())
        .unwrap();
    let prueba = async {
        let servidor = responder(
            &oyente,
            "GET /fapi/v1/exchangeInfo ",
            "429 X\r\nRetry-After: 30",
        );
        let ((), r) = tokio::join!(servidor, ex.fetch_all_symbol_filters());
        assert!(r.unwrap_err().contains("HTTP_429_RATE_LIMITED"));
        assert!(comprobar("ordenes.test").is_err());
        assert!(comprobar("precios.test").is_ok());
    };
    tokio::time::timeout(Duration::from_secs(5), prueba)
        .await
        .unwrap();
}

#[tokio::test]
async fn ficha11_testnet_consulta_el_host_de_la_base_no_la_bandera() {
    iniciar();
    let _ = avisar(&host(BINANCE_TESTNET_URL), 429, Some("60"));
    let mut ex = OrderExecutor::new(String::new(), String::new(), true);
    ex.set_paper_trading(true);
    let r = ex
        .execute_reduce_only_market("BTCUSDT", true, 0.01, 0.001)
        .await;
    assert!(r.unwrap_err().starts_with("RATE_LIMIT_COOLDOWN"));
    let otro = ex.con_base_de_prueba("https://otra.test");
    otro.execute_reduce_only_market("BTCUSDT", true, 0.01, 0.001)
        .await
        .unwrap();
}

#[tokio::test]
async fn ficha11_el_host_no_incluye_esquema_puerto_ni_ruta() {
    iniciar();
    let _ = avisar("datos.test", 418, Some("600"));
    let cliente = reqwest::Client::builder()
        .no_proxy()
        .resolve("datos.test", ([127, 0, 0, 1], 9876).into())
        .build()
        .unwrap();
    let pedido = cliente.get("http://DATOS.test:9876/otra?ruta=1");
    let e = leer(pedido)
        .now_or_never()
        .expect("antes de la red")
        .unwrap_err();
    assert!(e.starts_with("RATE_LIMIT_COOLDOWN"));
    assert!(comprobar("otros.datos.test").is_ok());
}
