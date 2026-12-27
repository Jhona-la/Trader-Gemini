//! CORR-A2 (N1 CODEX2 sobre DEMO-R `9397f4d74`, hallazgo A2): ningun cliente HTTP alcanzable
//! desde la Demo tiene respaldo a `Client::new()` ni cabecera vacia, y ninguno sigue un 3xx.
//!
//! - `corr_a2_1`: `BinanceClient::with_timeout` (heredado) ya no fabrica una cabecera vacia
//!   (en un proceso hijo real: termina con su causa en stderr) y no sigue un 302 del listenKey.
//! - `corr_a2_2`: `OrderExecutor::try_new` y `try_sucesor_de` no pasan por los constructores
//!   heredados (anclas de sus cuerpos) y su cliente no sigue un 302.
//! - `corr_a2_3`: los clientes REALES del calentamiento, del clasificador, del poller Spot y el
//!   compartido de los pollers omni devuelven el 302 tal cual; el destino de la redireccion (otro
//!   puerto local) no recibe ninguna conexion.
//! - `corr_a2_4`: inventario de fuente de los archivos alcanzables desde el host: ningun
//!   `Client::new()` y cada builder de reqwest lleva `Policy::none()` antes de `.build()`.
//!
//! Sin red externa: dos servidores locales en 127.0.0.1 por caso.

use execution_engine::client::BinanceClient;
use execution_engine::executor::OrderExecutor;
use std::io::{Read, Write};

const CLIENTE: &str = include_str!("../crates/execution-engine/src/client.rs");
const EJECUTOR: &str = include_str!("../crates/execution-engine/src/executor.rs");
const BOOT: &str = include_str!("../crates/god-engine-core/src/bootloader.rs");
const RANKER: &str = include_str!("../crates/data-pipeline/src/dynamic_ranker.rs");
const SPOT: &str = include_str!("../crates/data-pipeline/src/spot_feed.rs");
const HTTP: &str = include_str!("../crates/data-pipeline/src/http_cliente.rs");
const HOST: &str = include_str!("../src/bin/god_engine.rs");
const SIMBOLOS: &str = include_str!("../src/symbol_manager.rs");

fn produccion(texto: &str) -> String {
    texto
        .replace("\r\n", "\n")
        .split("#[cfg(test)]")
        .next()
        .unwrap_or("")
        .to_string()
}

/// Un origen local que responde 302 hacia un destino local distinto. Devuelve (base del origen,
/// hilo del origen con la primera linea pedida, destino no bloqueante).
fn par_302() -> (
    String,
    std::thread::JoinHandle<String>,
    std::net::TcpListener,
) {
    let destino = std::net::TcpListener::bind("127.0.0.1:0").expect("destino");
    destino.set_nonblocking(true).expect("no bloqueante");
    let puerto_destino = destino.local_addr().expect("addr").port();
    let origen = std::net::TcpListener::bind("127.0.0.1:0").expect("origen");
    let base = format!("http://{}", origen.local_addr().expect("addr"));
    let hilo = std::thread::spawn(move || {
        let (mut s, _) = origen.accept().expect("una solicitud");
        let mut buf = [0u8; 4096];
        let n = s.read(&mut buf).unwrap_or(0);
        let primera = String::from_utf8_lossy(&buf[..n])
            .lines()
            .next()
            .unwrap_or("")
            .to_string();
        let resp = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{puerto_destino}/robado\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = s.write_all(resp.as_bytes());
        primera
    });
    (base, hilo, destino)
}

fn destino_intacto(destino: &std::net::TcpListener) -> bool {
    // La petición terminó y el origen ya hizo join. Una redirección estaría en la cola.
    matches!(destino.accept(), Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock)
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
}

/// Hijo de `corr_a2_1`: solo actua con `TG_CORR_A2_HIJO=1` (si no, pasa sin hacer nada).
#[test]
fn corr_a2_0_hijo_heredado_con_llave_invalida() {
    if std::env::var("TG_CORR_A2_HIJO").as_deref() != Ok("1") {
        return;
    }
    let c = BinanceClient::with_timeout(
        "llave\ncon salto".into(),
        true,
        std::time::Duration::from_secs(5),
    );
    // Si se llega aqui, el heredado fabrico un cliente: se informa la cabecera que lleva.
    println!(
        "CLIENTE_FABRICADO cabecera={:?}",
        c.api_key.load().as_bytes()
    );
}

#[test]
fn corr_a2_1_el_cliente_heredado_no_tiene_respaldo_ni_sigue_3xx() {
    // Proceso hijo real (este mismo binario): el heredado con una llave invalida termina con su
    // causa en stderr y no fabrica ningun cliente (antes: cabecera vacia de respaldo).
    let hijo = std::process::Command::new(std::env::current_exe().expect("exe"))
        .args([
            "--exact",
            "corr_a2_0_hijo_heredado_con_llave_invalida",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("TG_CORR_A2_HIJO", "1")
        .output()
        .expect("hijo");
    let salida = String::from_utf8_lossy(&hijo.stdout).to_string();
    let error = String::from_utf8_lossy(&hijo.stderr).to_string();
    assert!(!hijo.status.success(), "el heredado no sigue: {salida}");
    assert!(
        !salida.contains("CLIENTE_FABRICADO"),
        "sin cliente de respaldo: {salida}"
    );
    assert!(error.contains("sin respaldo"), "causa en stderr: {error}");
    let (base, hilo, destino) = par_302();
    let c =
        BinanceClient::with_timeout("CANARIO-a2".into(), true, std::time::Duration::from_secs(5))
            .con_base_de_prueba(&base);
    let resultado = runtime().block_on(c.create_listen_key());
    let primera = hilo.join().expect("origen");
    assert!(
        resultado.is_err(),
        "un 3xx no es un listenKey: {resultado:?}"
    );
    assert!(primera.starts_with("POST /fapi/v1/listenKey "), "{primera}");
    assert!(
        destino_intacto(&destino),
        "el heredado no sigue la redireccion"
    );
}

#[test]
fn corr_a2_2_el_ejecutor_estricto_no_pasa_por_los_constructores_heredados() {
    let e = produccion(EJECUTOR);
    for (firma, fin) in [
        ("pub fn try_new(", "\n    }\n"),
        ("pub fn try_sucesor_de(", "\n    }\n"),
    ] {
        let i = e.find(firma).unwrap_or_else(|| panic!("{firma}"));
        let cuerpo = &e[i..i + e[i..].find(fin).expect("fin del cuerpo")];
        assert!(
            cuerpo.contains("BinanceClient::try_new("),
            "{firma}: cliente estricto"
        );
        for heredado in [
            "Self::new(",
            "Self::new_with_shared(",
            "Self::sucesor_de(",
            "BinanceClient::new(",
            "BinanceClient::with_timeout(",
        ] {
            assert!(!cuerpo.contains(heredado), "{firma} pasa por {heredado}");
        }
    }
    // Funcional: el cliente del sucesor estricto no sigue un 302.
    let arena = quantum_arena::GlobalArena::build_in_own_stack(100.0);
    let previo = OrderExecutor::try_new("k".into(), "s".into(), true).expect("previo");
    previo.arena.store(Some(std::sync::Arc::clone(&arena)));
    let (sucesor, _) =
        OrderExecutor::try_sucesor_de(&previo, "k2".into(), "s2".into(), true, arena)
            .expect("sucesor");
    let (base, hilo, destino) = par_302();
    let c = sucesor.client().clone().con_base_de_prueba(&base);
    let resultado = runtime().block_on(c.create_listen_key());
    let _ = hilo.join();
    assert!(
        resultado.is_err() && destino_intacto(&destino),
        "{resultado:?}"
    );
}

#[test]
fn corr_a2_3_los_clientes_auxiliares_reales_no_siguen_3xx() {
    let rt = runtime();
    let clientes: Vec<(&str, reqwest::Client)> = vec![
        (
            "calentamiento",
            god_engine_core::bootloader::cliente_de_calentamiento().expect("calentamiento"),
        ),
        (
            "clasificador",
            data_pipeline::dynamic_ranker::cliente_universo().expect("clasificador"),
        ),
        (
            "spot",
            data_pipeline::spot_feed::cliente_spot_rest().expect("spot"),
        ),
        (
            "omni",
            (*data_pipeline::http_cliente::cliente_compartido().expect("omni")).clone(),
        ),
    ];
    for (nombre, c) in clientes {
        let (base, hilo, destino) = par_302();
        let r = rt.block_on(async {
            c.get(format!("{base}/fapi/v1/klines"))
                .send()
                .await
                .map(|r| r.status().as_u16())
        });
        let primera = hilo.join().expect("origen");
        assert!(
            primera.starts_with("GET /fapi/v1/klines "),
            "{nombre}: {primera}"
        );
        assert_eq!(r.ok(), Some(302), "{nombre}: el 302 vuelve tal cual");
        assert!(
            destino_intacto(&destino),
            "{nombre}: el destino de la redireccion no recibe nada"
        );
    }
}

/// Los builders de reqwest de un texto de produccion que no fijan `Policy::none()` antes de su
/// `.build()`, y los `Client::new()` que contiene.
fn builders_sin_politica(nombre: &str, texto: &str) -> Vec<String> {
    // Codigo de produccion sin lineas de comentario (la documentacion nombra `Client::new()`).
    let p: String = produccion(texto)
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .map(|l| format!("{l}\n"))
        .collect();
    let mut v = Vec::new();
    if p.contains("Client::new()") {
        v.push(format!("{nombre}: Client::new()"));
    }
    for patron in ["Client::builder()", "ClientBuilder::new()"] {
        let mut desde = 0;
        while let Some(i) = p[desde..].find(patron) {
            let ini = desde + i;
            let fin = p[ini..]
                .find(".build()")
                .map(|j| ini + j)
                .unwrap_or(p.len());
            if !p[ini..fin].contains(".redirect(reqwest::redirect::Policy::none())") {
                v.push(format!(
                    "{nombre}: builder sin Policy::none() en el byte {ini}"
                ));
            }
            desde = ini + patron.len();
        }
    }
    v
}

#[test]
fn corr_a2_4_inventario_de_los_clientes_alcanzables_desde_el_host() {
    // El host llega a estos archivos: ejecutor y su cliente (arranque y relevo), calentamiento
    // (`execute_phase_3_warmup`), clasificador (`symbol_manager` -> `fetch_dynamic_universe`), feed
    // Spot, pollers omni (cliente compartido) y el poller de OI (en linea en el host).
    let h = produccion(HOST);
    assert!(h.contains("execute_phase_3_warmup("));
    assert!(produccion(SIMBOLOS).contains("dynamic_ranker::fetch_dynamic_universe("));
    assert!(h.contains("run_macro_rest_poller_en(") && h.contains("start_spot_feed_sync("));
    let mut v = Vec::new();
    for (nombre, texto) in [
        ("client.rs", CLIENTE),
        ("bootloader.rs", BOOT),
        ("dynamic_ranker.rs", RANKER),
        ("spot_feed.rs", SPOT),
        ("http_cliente.rs", HTTP),
        ("god_engine.rs", HOST),
    ] {
        v.extend(builders_sin_politica(nombre, texto));
    }
    assert!(v.is_empty(), "{v:#?}");
    // El builder unico de BinanceClient tambien fija la politica.
    assert!(produccion(CLIENTE).contains(".redirect(reqwest::redirect::Policy::none())"));
}
