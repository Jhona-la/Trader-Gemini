//! CORR-T1 (N1 CODEX2 sobre DEMO-R `9397f4d74`, hallazgo T1): pruebas FUNCIONALES (no solo
//! anclas) de lo que la entrega declara, con el ejecutor REAL (`OrderExecutor` del perfil sellado,
//! cliente HTTP real) contra un servidor local en 127.0.0.1 que hace de venue y registra cada
//! peticion que llega al cable.
//!
//! - `corr_t1_1`: efecto del STOP: el archivo real -> `candado_del_operador` -> el disparo que usa
//!   el host (`comprometer_disparo`) -> la entrada del ejecutor real NO llega al cable. Control:
//!   antes del STOP la misma entrada llega.
//! - `corr_t1_2`: sucesor estricto `try_sucesor_de` con el kill-switch ya armado (latch propio y
//!   latch de la arena): nace armado y su entrada no llega al cable. Control: sin armar, llega.
//! - `corr_t1_3`: cruce del limite diario en el compromiso HTTP real: el venue local baja la
//!   equity al suelo al recibir el POST de /leverage; la sesion OMS real retiene el POST de la
//!   orden (cero POST /fapi/v1/order). Control: sin cruce, el POST llega.
//! - `corr_t1_4`: con el dia BLOQUEADO, el cierre reduce-only y el bracket OCO del ejecutor real
//!   llegan al cable (la guarda diaria nunca bloquea cierres ni protecciones).
//! - `corr_t1_5`: la decision de envio del host revierte y hace `break 'envio None` ante
//!   cualquier veto previo (FEE-BREAKER incluido) antes de D-382; el veto en si lo prueba
//!   `corr_t1_fee_breaker_veta_la_entrada_del_simbolo_suspendido` del binario.
//!
//! Sin red externa: solo 127.0.0.1.

use arc_swap::ArcSwap;
use execution_engine::aplanado_inmune::comprometer_disparo;
use execution_engine::entry_dispatch::{EntryRequest, EntryRoute};
use execution_engine::executor::{ExecutionProvider, OrderExecutor};
use quantum_arena::GlobalArena;
use quantum_engine::host_oms::{candado_del_operador, GuardaDiariaHost, OmsSession};
use risk_engine::perdida_diaria::{Transicion, CODIGO_DAY_LOSS_LOCKED, MS_POR_DIA_UTC};
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const HOST: &str = include_str!("../src/bin/god_engine.rs");
const GMDD_GEN5: f64 = 0.50;
static SERIE: Mutex<()> = Mutex::new(());
static RELOJ: AtomicU64 = AtomicU64::new(0);

fn reloj() -> u64 {
    RELOJ.load(Ordering::SeqCst)
}

type Gancho = Arc<dyn Fn(&str) + Send + Sync>;

/// Venue local: registra "METODO RUTA?CONSULTA CUERPO" de cada peticion y responde 200 con un
/// JSON segun la ruta. `gancho` corre al recibir cada peticion, antes de responder.
struct VenueLocal {
    base: String,
    vistas: Arc<Mutex<Vec<String>>>,
}

impl VenueLocal {
    fn nuevo(gancho: Gancho) -> Self {
        let l = std::net::TcpListener::bind("127.0.0.1:0").expect("venue local");
        let base = format!("http://{}", l.local_addr().expect("addr"));
        let vistas = Arc::new(Mutex::new(Vec::new()));
        let v = Arc::clone(&vistas);
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let v = Arc::clone(&v);
                let g = Arc::clone(&gancho);
                std::thread::spawn(move || atender(s, v, g));
            }
        });
        Self { base, vistas }
    }
    fn vistas(&self) -> Vec<String> {
        self.vistas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
    fn posts_de_orden(&self) -> Vec<String> {
        self.vistas()
            .into_iter()
            .filter(|l| {
                l.starts_with("POST /fapi/v1/order")
                    || l.starts_with("POST /fapi/v1/algoOrder")
                    || l.starts_with("POST /fapi/v1/batchOrders")
            })
            .collect()
    }
}

fn atender(s: std::net::TcpStream, vistas: Arc<Mutex<Vec<String>>>, gancho: Gancho) {
    let mut escritor = match s.try_clone() {
        Ok(w) => w,
        Err(_) => return,
    };
    let mut r = BufReader::new(s);
    loop {
        let mut primera = String::new();
        if r.read_line(&mut primera).unwrap_or(0) == 0 {
            return;
        }
        let mut largo = 0usize;
        loop {
            let mut h = String::new();
            if r.read_line(&mut h).unwrap_or(0) == 0 {
                return;
            }
            let h = h.trim_end();
            if h.is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    largo = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut cuerpo = vec![0u8; largo];
        if largo > 0 && r.read_exact(&mut cuerpo).is_err() {
            return;
        }
        let mut partes = primera.split_whitespace();
        let metodo = partes.next().unwrap_or("").to_string();
        let ruta = partes.next().unwrap_or("").to_string();
        let linea = format!("{metodo} {ruta} {}", String::from_utf8_lossy(&cuerpo));
        vistas
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(linea.clone());
        gancho(&linea);
        let camino = ruta.split('?').next().unwrap_or("");
        let json = match camino {
            "/fapi/v1/leverage" => format!(r#"{{"leverage":1,"maxNotionalValue":"1000000","symbol":"{}"}}"#, simbolo_de(&linea)),
            "/fapi/v1/order" => r#"{"orderId":4242,"symbol":"BTCUSDT","status":"FILLED","clientOrderId":"t1","price":"0","avgPrice":"100.0","origQty":"0.010","executedQty":"0.010","cumQuote":"1.0","type":"MARKET","side":"BUY","positionSide":"LONG","updateTime":1}"#.to_string(),
            "/fapi/v1/algoOrder" => r#"{"algoId":77,"clientAlgoId":"t1","algoStatus":"NEW"}"#.to_string(),
            "/fapi/v2/positionRisk" | "/fapi/v3/positionRisk" | "/fapi/v1/openOrders" | "/fapi/v1/openAlgoOrders" => "[]".to_string(),
            _ => "{}".to_string(),
        };
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{json}",
            json.len()
        );
        if escritor.write_all(resp.as_bytes()).is_err() {
            return;
        }
    }
}

/// El parametro `symbol` de la consulta o del cuerpo de una peticion registrada.
fn simbolo_de(linea: &str) -> String {
    linea
        .split(['?', '&', ' '])
        .find_map(|p| p.strip_prefix("symbol="))
        .unwrap_or("BTCUSDT")
        .to_string()
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime")
}

/// Ejecutor REAL del perfil sellado (Testnet, cliente estricto) contra el venue local.
fn ejecutor(base: &str, arena: &Arc<GlobalArena>) -> OrderExecutor {
    let e = OrderExecutor::try_new("CANARIO-T1-LLAVE".into(), "CANARIO-T1-SECRETO".into(), true)
        .expect("ejecutor")
        .con_base_de_prueba(base);
    e.arena.store(Some(Arc::clone(arena)));
    e
}

fn carpeta(nombre: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "tg_corr_t1_{nombre}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&d).expect("carpeta");
    d
}

async fn entrada_directa(e: &OrderExecutor, cid: &str) -> Result<(), String> {
    e.execute_raw_qty_with_client_id("BTCUSDT", true, 0.01, 0.001, cid)
        .await
}

#[test]
fn corr_t1_1_el_stop_del_operador_impide_que_la_entrada_real_llegue_al_cable() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let rt = runtime();
    let venue = VenueLocal::nuevo(Arc::new(|_| {}));
    let arena = GlobalArena::build_in_own_stack(100.0);
    let exec = Arc::new(ejecutor(&venue.base, &arena));
    // Control: sin STOP, la entrada real llega al cable.
    let _ = rt.block_on(entrada_directa(&exec, "t1_stop_control"));
    assert_eq!(
        venue.posts_de_orden().len(),
        1,
        "control: {:?}",
        venue.vistas()
    );
    // STOP real: archivo -> candado -> disparo (el del host) -> kill-switch.
    let d = carpeta("stop");
    std::fs::write(d.join("STOP_TRADING.LOCK"), "").expect("STOP");
    assert!(candado_del_operador(&d, None));
    assert!(comprometer_disparo(&arena, || Arc::clone(&exec), None).is_some());
    assert!(exec.is_kill_switch_active());
    let r = rt.block_on(entrada_directa(&exec, "t1_stop_tras"));
    assert!(r.is_err(), "con STOP la entrada falla: {r:?}");
    assert_eq!(
        venue.posts_de_orden().len(),
        1,
        "ningun POST de orden tras el STOP: {:?}",
        venue.vistas()
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn corr_t1_2_el_sucesor_estricto_nace_armado_y_no_envia() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let rt = runtime();
    let venue = VenueLocal::nuevo(Arc::new(|_| {}));
    // Control: previo sin armar -> sucesor sin armar, su entrada llega.
    let arena0 = GlobalArena::build_in_own_stack(100.0);
    let previo0 = ejecutor(&venue.base, &arena0);
    let (s0, _) = OrderExecutor::try_sucesor_de(
        &previo0,
        "k2".into(),
        "s2".into(),
        true,
        Arc::clone(&arena0),
    )
    .expect("sucesor");
    let s0 = s0.con_base_de_prueba(&venue.base);
    assert!(!s0.is_kill_switch_active());
    let _ = rt.block_on(entrada_directa(&s0, "t1_suc_control"));
    assert_eq!(
        venue.posts_de_orden().len(),
        1,
        "control: {:?}",
        venue.vistas()
    );
    // Latch propio del previo, ya armado: el sucesor estricto nace armado y no envia.
    let arena = GlobalArena::build_in_own_stack(100.0);
    let previo = ejecutor(&venue.base, &arena);
    previo.trigger_kill_switch();
    let (s, _) =
        OrderExecutor::try_sucesor_de(&previo, "k2".into(), "s2".into(), true, Arc::clone(&arena))
            .expect("sucesor");
    let s = s.con_base_de_prueba(&venue.base);
    assert!(
        s.is_kill_switch_active(),
        "N58: el latch cruza el relevo estricto"
    );
    assert!(rt.block_on(entrada_directa(&s, "t1_suc_armado")).is_err());
    // Latch de la arena (el inmune lo arma durante el cambio): el sucesor tampoco envia.
    let arena2 = GlobalArena::build_in_own_stack(100.0);
    let previo2 = ejecutor(&venue.base, &arena2);
    assert!(comprometer_disparo(
        &arena2,
        || Arc::new(OrderExecutor::new(String::new(), "x".into(), true)),
        None
    )
    .is_some());
    let (s2, _) = OrderExecutor::try_sucesor_de(
        &previo2,
        "k3".into(),
        "s3".into(),
        true,
        Arc::clone(&arena2),
    )
    .expect("sucesor");
    let s2 = s2.con_base_de_prueba(&venue.base);
    assert!(rt.block_on(entrada_directa(&s2, "t1_suc_arena")).is_err());
    assert_eq!(
        venue.posts_de_orden().len(),
        1,
        "ningun POST de los sucesores armados: {:?}",
        venue.vistas()
    );
}

/// Sesion OMS real con la guarda diaria (dia abierto y acreditado) y el ejecutor REAL que cruza la
/// frontera como transporte. La sesion usa un ejecutor de papel solo para su admision (asi no
/// exige el libro de fees en vivo, ajeno a la guarda diaria); la frontera (`GuardedEntry`) envuelve
/// el transporte dado: el ejecutor real, con su cliente HTTP real, contra el venue local.
fn sesion_con_dia(
    base: &str,
    arena: &Arc<GlobalArena>,
    cuenta: u64,
    corte: u64,
    dir: &std::path::Path,
) -> (Arc<OmsSession>, Arc<GuardaDiariaHost>, Arc<OrderExecutor>) {
    RELOJ.store(corte - 1_000, Ordering::SeqCst);
    let g = Arc::new(GuardaDiariaHost::recuperar(
        cuenta,
        dir.join(format!("perdida_diaria_{cuenta}.txt")),
        reloj,
    ));
    g.publicar_evidencia(vec![(0.0, 0.0)]);
    let _ = g.observar(100.0, 100.0, GMDD_GEN5);
    RELOJ.store(corte + 1_000, Ordering::SeqCst);
    let (t, p) = g.observar(100.0, 100.0, GMDD_GEN5);
    assert!(matches!(t, Transicion::DiaAbierto(_)) && p.is_ok(), "{t:?}");
    let real = Arc::new(ejecutor(base, arena));
    assert!(
        !real.is_paper_trading(),
        "el transporte es el ejecutor real"
    );
    let mut papel = OrderExecutor::new(String::new(), "offline-contract".into(), true);
    papel.set_paper_trading(true);
    let sesion = Arc::new(OmsSession::new(
        Arc::new(ArcSwap::from(Arc::new(papel))),
        Arc::new(AtomicBool::new(true)),
    ));
    sesion.initialize_arena(arena);
    assert!(sesion.vincular_guarda_diaria(Arc::clone(&g)));
    (sesion, g, real)
}

fn pedido(simbolo: &'static str, cid: &'static str) -> EntryRequest<'static> {
    EntryRequest {
        symbol: simbolo,
        is_long: true,
        quantity: 0.01,
        step_size: 0.001,
        tick_size: 0.1,
        leverage: 1,
        client_order_id: cid,
        route: EntryRoute::Market,
    }
}

#[test]
fn corr_t1_3_el_cruce_del_limite_diario_en_el_compromiso_http_real_retiene_el_post() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let rt = runtime();
    let dir = carpeta("compromiso");
    let corte = 21_000 * MS_POR_DIA_UTC;
    let arena = GlobalArena::build_in_own_stack(100.0);
    arena.capital_exchange.store(100.0, Ordering::SeqCst);
    // El venue local baja la equity al suelo al recibir el POST de /leverage (solo si se arma).
    let suelo = Arc::new(Mutex::new(None::<f64>));
    let (arena_v, suelo_v) = (Arc::clone(&arena), Arc::clone(&suelo));
    let venue = VenueLocal::nuevo(Arc::new(move |l: &str| {
        if l.starts_with("POST /fapi/v1/leverage") {
            if let Some(s) = *suelo_v.lock().unwrap_or_else(|e| e.into_inner()) {
                arena_v.capital_exchange.store(s, Ordering::SeqCst);
            }
        }
    }));
    let (sesion, g, real) = sesion_con_dia(&venue.base, &arena, 71, corte, &dir);
    let token = sesion.snapshot_token();
    // Control: sin cruce, el POST de la orden llega al cable.
    let r0 = rt.block_on(sesion.dispatch_entry(
        &token,
        real.as_ref(),
        &pedido("BTCUSDT", "t1_dia_control"),
        &arena,
    ));
    let control = venue.posts_de_orden().len();
    assert_eq!(control, 1, "control ({r0:?}): {:?}", venue.vistas());
    // Cruce en el compromiso HTTP real: el suelo llega con la respuesta de /leverage.
    let e = g.estado().expect("dia");
    *suelo.lock().unwrap_or_else(|e| e.into_inner()) = Some(e.e0 - e.b_d);
    let antes_leverage = venue
        .vistas()
        .iter()
        .filter(|l| l.starts_with("POST /fapi/v1/leverage"))
        .count();
    let r = rt.block_on(sesion.dispatch_entry(
        &token,
        real.as_ref(),
        &pedido("ETHUSDT", "t1_dia_cruce"),
        &arena,
    ));
    let despues_leverage = venue
        .vistas()
        .iter()
        .filter(|l| l.starts_with("POST /fapi/v1/leverage"))
        .count();
    assert!(
        despues_leverage > antes_leverage,
        "el cruce ocurrio en el /leverage real: {:?}",
        venue.vistas()
    );
    assert_eq!(
        venue.posts_de_orden().len(),
        control,
        "cero POST de orden tras el cruce: {:?}",
        venue.vistas()
    );
    let motivo = r.expect_err("retenida");
    assert!(motivo.contains(CODIGO_DAY_LOSS_LOCKED), "{motivo}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corr_t1_4_con_el_dia_bloqueado_cierres_y_protecciones_llegan_al_cable() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let rt = runtime();
    let dir = carpeta("cierres");
    let corte = 21_001 * MS_POR_DIA_UTC;
    let arena = GlobalArena::build_in_own_stack(100.0);
    let venue = VenueLocal::nuevo(Arc::new(|_| {}));
    let (sesion, g, real) = sesion_con_dia(&venue.base, &arena, 72, corte, &dir);
    let e = g.estado().expect("dia");
    // El dia se bloquea (cruce en la admision) y la apertura queda retenida.
    arena.capital_exchange.store(e.e0 - e.b_d, Ordering::SeqCst);
    let token = sesion.snapshot_token();
    let ret = sesion
        .check_entry(&token, &arena)
        .expect_err("dia bloqueado");
    assert!(ret.contains(CODIGO_DAY_LOSS_LOCKED), "{ret}");
    assert_eq!(g.estado().map(|e| e.bloqueado), Some(true));
    let r = rt.block_on(sesion.dispatch_entry(
        &token,
        real.as_ref(),
        &pedido("BTCUSDT", "t1_cierre_entrada"),
        &arena,
    ));
    assert!(
        r.is_err() && venue.posts_de_orden().is_empty(),
        "apertura retenida: {:?}",
        venue.vistas()
    );
    // Cierre reduce-only y bracket OCO del ejecutor real: llegan al cable con el dia bloqueado.
    let exec = Arc::clone(&real);
    let _ = rt.block_on(
        exec.execute_reduce_only_market_with_reconciliation("BTCUSDT", true, 0.01, 0.001),
    );
    let tras_cierre = venue.posts_de_orden();
    assert!(
        !tras_cierre.is_empty(),
        "el cierre llega: {:?}",
        venue.vistas()
    );
    let _ = rt.block_on(exec.execute_oco_order(
        "BTCUSDT",
        true,
        0.01,
        110.0,
        90.0,
        0.001,
        0.1,
        "CONT_oco_t1",
    ));
    let tras_oco = venue.posts_de_orden();
    assert!(
        tras_oco.len() > tras_cierre.len(),
        "la proteccion llega: {:?}",
        venue.vistas()
    );
    assert!(
        g.permite_apertura(&arena).is_err(),
        "y el dia sigue bloqueado"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn corr_t1_5_la_decision_de_envio_revierte_y_no_envia_ante_un_veto_previo() {
    let h = HOST.replace("\r\n", "\n");
    let p = h.split("#[cfg(test)]").next().unwrap_or("");
    let envio = p
        .find("let decision_envio: Option<u32> = 'envio: {")
        .expect("decision de envio");
    let tramo = &p[envio..];
    let veto = tramo
        .find("if let Some(veto) = veto_previo_al_envio(exec_leverage, &parsed_sym_str) {")
        .expect("vetos previos");
    let d382 = tramo
        .find("risk_engine::envio::apalancamiento_de_envio(")
        .expect("D-382");
    assert!(veto < d382, "los vetos previos van antes de D-382");
    // CORR-T1b: el corte se busca SOLO dentro del bloque de los vetos previos (hasta la purga). Antes
    // se buscaba en todo el tramo hasta D-382 y el `break 'envio None;` de la purga tapaba la falta
    // del propio (mutacion t1c_m06 verde).
    let purga = tramo
        .find(".bloquea_entrada(&parsed_sym_str)")
        .expect("purga");
    assert!(
        veto < purga && purga < d382,
        "envolvente y FEE-BREAKER, luego purga, luego D-382"
    );
    let rama = &tramo[veto..purga];
    let rollback = rama
        .find("rollback_positions(&engine_real.arena);")
        .expect("revierte la reserva");
    let corte = rama
        .find("break 'envio None;")
        .expect("el veto previo no envia");
    assert!(rollback < corte, "revierte y despues corta");
    assert_eq!(
        rama.matches("break 'envio None;").count(),
        1,
        "un solo corte en el bloque de vetos previos"
    );
    assert!(
        rama.contains("VetoPrevioAlEnvio::FeeBreaker =>"),
        "el FEE-BREAKER es uno de los vetos"
    );
    let f = p.find("fn veto_previo_al_envio(").expect("vetos");
    let cuerpo = &p[f..f + p[f..].find("\n}\n").expect("fin")];
    let (env, fee) = (
        cuerpo.find("if exec_leverage == 0 {").expect("envolvente"),
        cuerpo
            .find("if is_symbol_suspended(simbolo) {")
            .expect("fee breaker"),
    );
    assert!(env < fee, "orden de los vetos");
}
