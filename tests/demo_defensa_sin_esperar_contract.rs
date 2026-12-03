//! CORR-B2 (N1 CODEX2 sobre DEMO-R `9397f4d74`, hallazgo B2): el efecto de emergencia (STOP,
//! freno duro, kill-switch) no espera al mutex diario ni al disco; las aperturas siguen retenidas
//! mientras la persistencia no este acreditada.
//!
//! - `corr_b2_1`: con el persistidor REAL detenido dentro de una escritura (almacen que bloquea),
//!   el paso del ciclo del inmune que toca la guarda (`observar_sin_esperar`), el STOP del operador
//!   (`candado_del_operador` con el archivo real) y los disparos global y patrimonial
//!   (`aplanado_inmune::comprometer_disparo`, el que usa el host) terminan en menos de 2 s y dejan
//!   el kill-switch armado; la apertura queda retenida. Al soltar el disco, se acredita.
//! - `corr_b2_2`: lo mismo con el disco ROTO (cada escritura falla): defensa inmediata, error
//!   registrado, aperturas retenidas, y el flujo del income no espera.
//! - `corr_b2_3`: anclas del cableado (texto, CRLF normalizado): el lazo del inmune solo entrega
//!   la observacion entre el freno y la decision; el host lanza el persistidor; el STOP del binario
//!   es `candado_del_operador`.
//! - `corr_b2_4` (CORR-B2b, N1 CODEX sobre AB4): el persistidor REAL se pausa (en su aviso
//!   DIA_ABIERTO, ya aplicado y acreditado el dia) ANTES de recibir la observacion de perdida. Con
//!   el dia abierto y acreditado, el venue local encola una equity en el suelo de la propia guarda
//!   al recibir el POST de /leverage y la equity del freno queda restaurada: la frontera del POST
//!   de la orden y la admision siguen retenidas, el cierre limpio no emite `.cierre`, y el reinicio
//!   con la observacion pendiente retiene el dia. Al soltar la pausa, el latch se aplica.
//! - `corr_b4_1..9` (CORR-B4, N1 CODEX sobre UNION-AB6, P1-a y P1-b, con la especificacion de
//!   CODEX2): cierre con quietud demostrada y registro de ejecucion con generacion. Cruces de un
//!   productor con la ultima comprobacion (inmune antes de entrar, entrada admitida, rechazo aun no
//!   contado, income en REST procesado o cancelado, latch, cola), fallos en cada etapa del recibo y
//!   del registro con el disco que vuelve, recibo completo de otra generacion, migracion y un solo
//!   uso, adaptador de Windows. Las pausas son por canal (reloj inyectado que se
//!   detiene en el hilo "pausado"); el oraculo es el arranque siguiente con un objeto nuevo.
//! - `corr_b4_10` ADAPTADO al puerto r1 (20261128-2220-qoder-portarab): r1 porta la maquinaria de
//!   host_oms (B1/B2/B2b/B4) y su cableado en el binario (productor, paso diario, vuelta
//!   disparada, persistidor, STOP) pero NO la reestructuracion AB9 del binario (lazo_del_inmune
//!   fuera de main, costuras, apagado_del_binario, cabecera del income con turno_diario): esas
//!   anclas originales se quitaron y el income sigue llamando `registrar_flujo`, que en el
//!   host_oms porteado ya no espera al disco (CORR-B2 dentro de `registrar_flujo_admitido`).
//!
//! Sin red externa (solo 127.0.0.1). Carpetas temporales propias.

use arc_swap::ArcSwap;
use execution_engine::aplanado_inmune::comprometer_disparo;
use execution_engine::entry_dispatch::{EntryRequest, EntryRoute};
use execution_engine::executor::OrderExecutor;
use quantum_arena::GlobalArena;
use quantum_engine::host_oms::{
    candado_del_operador, publicar_duradero, temporal_de_publicacion, AlmacenDiario,
    GuardaDiariaHost, OmsSession, CAUSA_CAMBIO_TRAS_SELLO, CAUSA_OBSERVACION_PENDIENTE,
    CAUSA_PERSISTENCIA_NO_ACREDITADA, CAUSA_REINICIO_SIN_ACREDITAR, CAUSA_SIN_QUIETUD,
};
use risk_engine::perdida_diaria::{
    EstadoDiario, Transicion, CODIGO_DAY_LOSS_LOCKED, MS_POR_DIA_UTC,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const HOST: &str = include_str!("../src/bin/god_engine.rs");
const HOST_OMS: &str = include_str!("../src/host_oms.rs");
const GMDD_GEN5: f64 = 0.50;
static SERIE: Mutex<()> = Mutex::new(());
static RELOJ: AtomicU64 = AtomicU64::new(0);

fn reloj() -> u64 {
    // CORR-B4: punto de pausa determinista dentro de una entrada (ver `en_hilo_pausado`).
    if std::thread::current().name() == Some("pausado") {
        let p = PAUSA_RELOJ.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some((avisar, soltar)) = p {
            let _ = avisar.send(());
            let _ = soltar.recv();
        }
    }
    RELOJ.load(Ordering::SeqCst)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Modo {
    Normal,
    Detenido,
    Roto,
}

/// Almacen con el disco real que se puede detener (la escritura espera) o romper (falla).
struct AlmacenControlado {
    modo: Mutex<Modo>,
    cv: Condvar,
    dentro: AtomicUsize,
    llamadas: AtomicUsize,
}

impl AlmacenControlado {
    fn nuevo() -> Arc<Self> {
        Arc::new(Self {
            modo: Mutex::new(Modo::Normal),
            cv: Condvar::new(),
            dentro: AtomicUsize::new(0),
            llamadas: AtomicUsize::new(0),
        })
    }
    fn poner(&self, m: Modo) {
        *self.modo.lock().unwrap_or_else(|e| e.into_inner()) = m;
        self.cv.notify_all();
    }
}

impl AlmacenDiario for AlmacenControlado {
    fn guardar(&self, ruta: &std::path::Path, estado: &EstadoDiario) -> std::io::Result<()> {
        self.llamadas.fetch_add(1, Ordering::SeqCst);
        self.dentro.fetch_add(1, Ordering::SeqCst);
        let mut m = self.modo.lock().unwrap_or_else(|e| e.into_inner());
        while *m == Modo::Detenido {
            m = self.cv.wait(m).unwrap_or_else(|e| e.into_inner());
        }
        let modo = *m;
        drop(m);
        self.dentro.fetch_sub(1, Ordering::SeqCst);
        match modo {
            Modo::Roto => Err(std::io::Error::other("disco roto (prueba)")),
            _ => risk_engine::perdida_diaria::guardar_estado(ruta, estado),
        }
    }
}

fn carpeta(nombre: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "tg_corr_b2_{nombre}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&d).expect("carpeta");
    d
}

/// Guarda con el dia abierto y acreditado, y su persistidor lanzado.
fn guarda(
    cuenta: u64,
    dir: &std::path::Path,
    corte: u64,
    almacen: Arc<AlmacenControlado>,
) -> Arc<GuardaDiariaHost> {
    RELOJ.store(corte - 1_000, Ordering::SeqCst);
    let ruta = dir.join(format!("perdida_diaria_{cuenta}.txt"));
    let g = Arc::new(GuardaDiariaHost::recuperar_con_almacen(
        cuenta, ruta, reloj, almacen,
    ));
    g.publicar_evidencia(vec![(0.0, 0.0)]);
    let _ = g.observar(100.0, 100.0, GMDD_GEN5);
    RELOJ.store(corte + 1_000, Ordering::SeqCst);
    let (t, p) = g.observar(100.0, 100.0, GMDD_GEN5);
    assert!(
        matches!(t, Transicion::DiaAbierto(_)) && p.is_ok() && g.acreditado(),
        "{t:?}"
    );
    assert!(g.iniciar_persistidor(Box::new(|_| {})), "persistidor");
    g
}

fn esperar(cond: impl Fn() -> bool, max: Duration) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < max {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    cond()
}

/// El paso defensivo de un ciclo del inmune con la guarda diaria: entrega la observacion,
/// lee el STOP real y compromete los disparos global (STOP) y patrimonial (cuenta liquidada).
/// Devuelve (ejecutores y arenas armados, motivo de la apertura retenida).
fn ciclo_defensivo(
    g: Arc<GuardaDiariaHost>,
    stop: std::path::PathBuf,
    piso: f64,
) -> (bool, bool, String) {
    for _ in 0..10 {
        let _ = g.observar_sin_esperar(piso, 100.0, GMDD_GEN5);
    }
    assert!(
        candado_del_operador(&stop, None),
        "STOP del operador presente"
    );
    let arena = GlobalArena::build_in_own_stack(100.0);
    let exec = Arc::new(OrderExecutor::new(String::new(), "offline".into(), true));
    let global = comprometer_disparo(&arena, || Arc::clone(&exec), None).is_some();
    let arena_p = GlobalArena::build_in_own_stack(100.0);
    arena_p
        .config
        .global_max_drawdown
        .store(GMDD_GEN5, Ordering::Relaxed);
    let exec_p = Arc::new(OrderExecutor::new(String::new(), "offline".into(), true));
    let freno = risk_engine::drawdown::freno_duro(&arena_p, 100.0, 0.0);
    assert!(freno.echado(), "cuenta liquidada: el freno dispara");
    let ambito = arena_p.ambito_del_plano.load(Ordering::Acquire);
    let patrimonial = comprometer_disparo(&arena_p, || Arc::clone(&exec_p), Some(ambito)).is_some();
    let armado = global
        && patrimonial
        && exec.is_kill_switch_active()
        && exec_p.is_kill_switch_active()
        && arena.kill_switch_active.load(Ordering::SeqCst)
        && arena_p.kill_switch_active.load(Ordering::SeqCst);
    let apertura = GlobalArena::build_in_own_stack(100.0);
    apertura.capital_exchange.store(1_000.0, Ordering::SeqCst);
    let motivo = g.permite_apertura(&apertura).err().unwrap_or_default();
    (armado, true, motivo)
}

/// Corre `ciclo_defensivo` con un plazo; si no termina, suelta el disco antes de fallar.
fn con_plazo(
    g: Arc<GuardaDiariaHost>,
    almacen: &Arc<AlmacenControlado>,
    stop: std::path::PathBuf,
    piso: f64,
) -> (bool, String, Duration) {
    let (tx, rx) = std::sync::mpsc::channel();
    let t0 = Instant::now();
    std::thread::spawn(move || {
        let r = ciclo_defensivo(g, stop, piso);
        let _ = tx.send(r);
    });
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok((armado, _, motivo)) => (armado, motivo, t0.elapsed()),
        Err(_) => {
            almacen.poner(Modo::Normal);
            panic!("la defensa espero a la persistencia diaria (mas de 2 s con el disco detenido)");
        }
    }
}

#[test]
fn corr_b2_1_con_el_guardado_diario_detenido_la_defensa_ocurre_igual() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("detenido");
    let stop = carpeta("stop_detenido");
    std::fs::write(stop.join("STOP_TRADING.LOCK"), "").expect("STOP");
    let almacen = AlmacenControlado::nuevo();
    let corte = 20_900 * MS_POR_DIA_UTC;
    let g = guarda(61, &dir, corte, Arc::clone(&almacen));
    let piso = {
        let e = g.estado().expect("dia");
        e.e0 - e.b_d
    };
    // El disco se detiene y el persistidor queda DENTRO de una escritura (el latch del cruce).
    almacen.poner(Modo::Detenido);
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    // Tambien la primera entrega va con plazo: si esperara al disco, se suelta antes de fallar.
    let (tx, rx) = std::sync::mpsc::channel();
    let g1 = Arc::clone(&g);
    std::thread::spawn(move || {
        let _ = tx.send(g1.observar_sin_esperar(piso, 100.0, GMDD_GEN5));
    });
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(entregada) => assert!(entregada, "observacion entregada al persistidor"),
        Err(_) => {
            almacen.poner(Modo::Normal);
            panic!("la observacion del inmune espero al disco detenido (mas de 2 s)");
        }
    }
    assert!(
        esperar(
            || almacen.dentro.load(Ordering::SeqCst) == 1,
            Duration::from_secs(5)
        ),
        "persistidor detenido en el disco"
    );
    let (armado, motivo, tardo) = con_plazo(Arc::clone(&g), &almacen, stop.clone(), piso);
    assert!(
        armado,
        "STOP y disparo patrimonial: kill-switch armado ({tardo:?})"
    );
    assert!(
        motivo.contains(CODIGO_DAY_LOSS_LOCKED),
        "apertura retenida: {motivo}"
    );
    assert!(
        !g.acreditado(),
        "el latch sigue sin escribir mientras el disco esta detenido"
    );
    // Al soltar el disco, el persistidor acredita.
    almacen.poner(Modo::Normal);
    assert!(
        esperar(|| g.acreditado(), Duration::from_secs(5)),
        "acreditado tras soltar el disco"
    );
    assert_eq!(g.estado().map(|e| e.bloqueado), Some(true));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&stop);
}

#[test]
fn corr_b2_2_con_el_guardado_diario_fallando_la_defensa_ocurre_igual() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("roto");
    let stop = carpeta("stop_roto");
    std::fs::write(stop.join("STOP_TRADING.LOCK"), "").expect("STOP");
    let almacen = AlmacenControlado::nuevo();
    let corte = 20_901 * MS_POR_DIA_UTC;
    let g = guarda(62, &dir, corte, Arc::clone(&almacen));
    almacen.poner(Modo::Roto);
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    // Un flujo del income no espera al disco (con persistidor solo avisa).
    let t0 = Instant::now();
    assert!(g
        .registrar_flujo(corte + 2 * 3_600_000, 77, "USDT", 5.0)
        .is_ok());
    assert!(t0.elapsed() < Duration::from_secs(1));
    let (armado, motivo, tardo) = con_plazo(Arc::clone(&g), &almacen, stop.clone(), 100.0);
    assert!(armado, "defensa con el disco roto ({tardo:?})");
    assert!(
        motivo.contains(CAUSA_PERSISTENCIA_NO_ACREDITADA),
        "apertura retenida: {motivo}"
    );
    assert!(
        esperar(
            || g.error_de_persistencia().is_some(),
            Duration::from_secs(5)
        ),
        "el error queda registrado"
    );
    assert!(almacen.llamadas.load(Ordering::SeqCst) >= 2, "se reintenta");
    // Control: el disco vuelve, se acredita y la apertura pasa.
    almacen.poner(Modo::Normal);
    assert!(esperar(|| g.acreditado(), Duration::from_secs(5)));
    let a = GlobalArena::build_in_own_stack(100.0);
    a.capital_exchange.store(100.0, Ordering::SeqCst);
    assert!(g.permite_apertura(&a).is_ok(), "acreditado: permitida");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&stop);
}

#[test]
fn corr_b2_3_cableado_del_inmune_sin_espera_diaria() {
    let h = HOST.replace("\r\n", "\n");
    let p = h.split("#[cfg(test)]").next().unwrap_or("");
    let freno = p
        .find("let freno = risk_engine::drawdown::freno_duro(&arena_imm, peak_capital, cap);")
        .expect("freno");
    let decision = p[freno..]
        .find("if insolvent || dd_breach || lat_breach {")
        .map(|i| freno + i)
        .expect("decision");
    let tramo = &p[freno..decision];
    assert!(
        tramo.contains("quantum_engine::host_oms::paso_diario_del_inmune("),
        "el lazo entrega la observacion"
    );
    for espera in [
        "observar_con_aviso(",
        ".observar(",
        "persistir",
        "registrar_flujo(",
        "cerrar_limpio(",
    ] {
        assert!(
            !tramo.contains(espera),
            "el lazo del inmune no espera: {espera}"
        );
    }
    let vincula = p
        .find("let _ = oms_session.vincular_guarda_diaria(Arc::clone(&g));")
        .expect("vincula");
    let lanza = p.find("g.iniciar_persistidor(").expect("persistidor");
    assert!(
        vincula < lanza && lanza - vincula < 400,
        "el host lanza el persistidor al crear la guarda"
    );
    let stop = p.find("fn operator_lock_exists() -> bool {").expect("STOP");
    assert!(
        p[stop..stop + 400].contains("quantum_engine::host_oms::candado_del_operador("),
        "STOP = candado_del_operador"
    );
    // STOP funcional: el archivo manda, en la carpeta de trabajo o en la del ejecutable.
    let d = carpeta("candado");
    assert!(!candado_del_operador(&d, None));
    std::fs::write(d.join("STOP_TRADING.LOCK"), "").expect("STOP");
    assert!(candado_del_operador(&d, None) && candado_del_operador(&carpeta("vacia"), Some(&d)));
    let _ = std::fs::remove_dir_all(&d);
}

// ---- CORR-B2b: observacion de perdida pendiente en la cola del persistidor ----

type Gancho = Arc<dyn Fn(&str) + Send + Sync>;

/// Venue local (127.0.0.1): registra "METODO RUTA CUERPO" de cada peticion y responde 200 con un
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
    fn contar(&self, prefijo: &str) -> usize {
        self.vistas()
            .iter()
            .filter(|l| l.starts_with(prefijo))
            .count()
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
        let simbolo = linea
            .split(['?', '&', ' '])
            .find_map(|p| p.strip_prefix("symbol="))
            .unwrap_or("BTCUSDT")
            .to_string();
        let json = match ruta.split('?').next().unwrap_or("") {
            "/fapi/v1/leverage" => format!(r#"{{"leverage":1,"maxNotionalValue":"1000000","symbol":"{simbolo}"}}"#),
            "/fapi/v1/order" => r#"{"orderId":4243,"symbol":"BTCUSDT","status":"FILLED","clientOrderId":"b2","price":"0","avgPrice":"100.0","origQty":"0.010","executedQty":"0.010","cumQuote":"1.0","type":"MARKET","side":"BUY","positionSide":"LONG","updateTime":1}"#.to_string(),
            "/fapi/v1/algoOrder" => r#"{"algoId":78,"clientAlgoId":"b2","algoStatus":"NEW"}"#.to_string(),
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

const POST_ORDEN: &str = "POST /fapi/v1/order";
const POST_LEVERAGE: &str = "POST /fapi/v1/leverage";

/// Equity del suelo que el venue encola al recibir el POST de /leverage, con su guarda.
type SueloPendiente = Option<(Arc<GuardaDiariaHost>, f64)>;

#[test]
fn corr_b2_4_una_perdida_encolada_y_no_aplicada_retiene_admision_frontera_cierre_y_reinicio() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = carpeta("pendiente");
    let cuenta = 64;
    let ruta = dir.join(format!("perdida_diaria_{cuenta}.txt"));
    let corte = 20_903 * MS_POR_DIA_UTC;
    let arena = GlobalArena::build_in_own_stack(100.0);
    arena.capital_exchange.store(100.0, Ordering::SeqCst);

    // El venue encola la equity del suelo (sin esperar) al recibir el POST de /leverage, si se arma.
    let encolar: Arc<Mutex<SueloPendiente>> = Arc::new(Mutex::new(None));
    let encolar_v = Arc::clone(&encolar);
    let venue = VenueLocal::nuevo(Arc::new(move |l: &str| {
        if l.starts_with(POST_LEVERAGE) {
            if let Some((g, piso)) = encolar_v.lock().unwrap_or_else(|e| e.into_inner()).take() {
                assert!(
                    g.observar_sin_esperar(piso, 100.0, GMDD_GEN5),
                    "observacion del suelo entregada"
                );
            }
        }
    }));

    // Guarda real (disco real) con el ancla del dia anterior; el dia se abre POR el persistidor.
    RELOJ.store(corte - 1_000, Ordering::SeqCst);
    let g = Arc::new(GuardaDiariaHost::recuperar(cuenta, ruta.clone(), reloj));
    g.publicar_evidencia(vec![(0.0, 0.0)]);
    let _ = g.observar(100.0, 100.0, GMDD_GEN5);
    // Pausa determinista: el aviso DIA_ABIERTO corre en el hilo del persistidor DESPUES de aplicar y
    // escribir la observacion y ANTES de su siguiente recv; ahi se detiene hasta que se suelte.
    let (pausado_tx, pausado_rx) = std::sync::mpsc::channel::<()>();
    let (soltar_tx, soltar_rx) = std::sync::mpsc::channel::<()>();
    let pausa = Mutex::new(Some((pausado_tx, soltar_rx)));
    assert!(g.iniciar_persistidor(Box::new(move |l: String| {
        if l.starts_with("DIA_ABIERTO") {
            if let Some((avisar, esperar_suelta)) =
                pausa.lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                let _ = avisar.send(());
                let _ = esperar_suelta.recv();
            }
        }
    })));
    RELOJ.store(corte + 1_000, Ordering::SeqCst);
    assert!(
        g.observar_sin_esperar(100.0, 100.0, GMDD_GEN5),
        "apertura del dia entregada"
    );
    pausado_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("persistidor pausado tras abrir el dia");

    // Control con la pausa puesta: dia abierto, escrito y acreditado; admision y POST pasan.
    let e = g.estado().expect("dia abierto");
    assert!(
        !e.bloqueado && g.acreditado() && g.observaciones_pendientes() == 0,
        "dia abierto y acreditado"
    );
    assert!(
        g.permite_apertura(&arena).is_ok(),
        "control: admision permitida"
    );
    let real = OrderExecutor::try_new("CANARIO-B2-LLAVE".into(), "CANARIO-B2-SECRETO".into(), true)
        .expect("ejecutor")
        .con_base_de_prueba(&venue.base);
    real.arena.store(Some(Arc::clone(&arena)));
    assert!(
        !real.is_paper_trading(),
        "el transporte es el ejecutor real"
    );
    let mut papel = OrderExecutor::new(String::new(), "offline-contract".into(), true);
    papel.set_paper_trading(true);
    let sesion = OmsSession::new(
        Arc::new(ArcSwap::from(Arc::new(papel))),
        Arc::new(AtomicBool::new(true)),
    );
    sesion.initialize_arena(&arena);
    assert!(sesion.vincular_guarda_diaria(Arc::clone(&g)));
    let token = sesion.snapshot_token();
    let r0 = rt.block_on(sesion.dispatch_entry(
        &token,
        &real,
        &pedido("BTCUSDT", "b2b_control"),
        &arena,
    ));
    let control = venue.contar(POST_ORDEN);
    assert_eq!(control, 1, "control ({r0:?}): {:?}", venue.vistas());

    // Frontera del POST: la admision pasa; durante el /leverage se encola el suelo calculado por la
    // propia guarda (consumidor pausado) y la equity del freno queda restaurada (100).
    let piso = e.e0 - e.b_d;
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    *encolar.lock().unwrap_or_else(|p| p.into_inner()) = Some((Arc::clone(&g), piso));
    let lev0 = venue.contar(POST_LEVERAGE);
    let r1 = rt.block_on(sesion.dispatch_entry(
        &token,
        &real,
        &pedido("ETHUSDT", "b2b_frontera"),
        &arena,
    ));
    assert!(
        venue.contar(POST_LEVERAGE) > lev0,
        "la observacion se encolo en el /leverage real: {:?}",
        venue.vistas()
    );
    assert!(
        encolar.lock().unwrap_or_else(|p| p.into_inner()).is_none(),
        "gancho consumido"
    );
    assert_eq!(
        arena.capital_exchange.load(Ordering::SeqCst),
        100.0,
        "equity restaurada"
    );
    assert_eq!(
        g.estado().map(|e| e.bloqueado),
        Some(false),
        "sin aplicar: el estado aun no tiene latch"
    );
    // Primero el efecto (ningun POST de orden), despues la causa.
    assert_eq!(
        venue.contar(POST_ORDEN),
        control,
        "frontera del POST retenida ({r1:?}): {:?}",
        venue.vistas()
    );
    let m1 = r1.expect_err("frontera retenida");
    assert!(m1.contains(CAUSA_OBSERVACION_PENDIENTE), "{m1}");

    // Admision con la equity restaurada: retenida (por la sesion OMS y directa).
    let r3 = rt.block_on(sesion.dispatch_entry(
        &token,
        &real,
        &pedido("SOLUSDT", "b2b_admision"),
        &arena,
    ));
    assert_eq!(
        venue.contar(POST_ORDEN),
        control,
        "admision retenida, ningun POST de orden ({r3:?}): {:?}",
        venue.vistas()
    );
    assert!(
        r3.as_ref()
            .err()
            .is_some_and(|m| m.contains(CAUSA_OBSERVACION_PENDIENTE)),
        "{r3:?}"
    );
    let m2 = g.permite_apertura(&arena).expect_err("admision retenida");
    assert!(m2.contains(CAUSA_OBSERVACION_PENDIENTE), "{m2}");
    assert!(
        !g.acreditado(),
        "no acreditado con observaciones pendientes"
    );
    assert_eq!(
        g.observaciones_pendientes(),
        1,
        "la perdida sigue en la cola"
    );

    // Cierre limpio con la observacion pendiente: sin recibo `.cierre`.
    let cierre = ruta.with_extension("cierre");
    let c = g.cerrar_limpio(Duration::ZERO);
    assert!(
        !cierre.exists(),
        "no hay recibo limpio con la observacion pendiente ({c:?})"
    );
    let c = c.expect_err("sin cierre limpio con observaciones pendientes");
    assert!(c.contains(CAUSA_OBSERVACION_PENDIENTE), "{c}");

    // Reinicio con la observacion pendiente (se pierde con el proceso): el dia queda retenido.
    // Lo recuperado se escribe primero (la retencion por PERSISTENCIA_NO_ACREDITADA de B1 se va):
    // lo que debe seguir reteniendo es la falta de un cierre limpio.
    let g2 = GuardaDiariaHost::recuperar(cuenta, ruta.clone(), reloj);
    assert!(
        g2.persistir_pendiente().is_ok() && g2.acreditado(),
        "reinicio: estado recuperado escrito"
    );
    let m4 = g2.permite_apertura(&arena).expect_err("reinicio retenido");
    assert!(m4.contains(CAUSA_REINICIO_SIN_ACREDITAR), "{m4}");
    drop(g2);

    // Al soltar la pausa el persistidor aplica la perdida: latch escrito y acreditado.
    soltar_tx.send(()).expect("soltar");
    assert!(
        esperar(|| g.acreditado(), Duration::from_secs(10)),
        "acreditado tras aplicar"
    );
    assert_eq!(
        g.estado().map(|e| e.bloqueado),
        Some(true),
        "latch aplicado"
    );
    let m5 = g.permite_apertura(&arena).expect_err("dia bloqueado");
    assert!(m5.contains(CODIGO_DAY_LOSS_LOCKED), "{m5}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- CORR-B4: cierre con quietud demostrada y registro de ejecucion con generacion ----

type Pausa = (std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>);

/// Plazo del arnes para los cierres que deben terminar (evita colgarse; no coordina nada).
const LARGO: Duration = Duration::from_secs(30);

/// Pausa del reloj inyectado: el hilo llamado "pausado" se detiene en su primera lectura del reloj
/// (dentro de la entrada, DESPUES de tomar el cupo y leer la fase) hasta que se suelte.
static PAUSA_RELOJ: Mutex<Option<Pausa>> = Mutex::new(None);

/// Corre `f` en un hilo "pausado" y vuelve cuando ese hilo quedo detenido en el reloj.
fn en_hilo_pausado<R: Send + 'static>(
    f: impl FnOnce() -> R + Send + 'static,
) -> (std::thread::JoinHandle<R>, std::sync::mpsc::Sender<()>) {
    let (pausado_tx, pausado_rx) = std::sync::mpsc::channel::<()>();
    let (soltar_tx, soltar_rx) = std::sync::mpsc::channel::<()>();
    *PAUSA_RELOJ.lock().unwrap_or_else(|e| e.into_inner()) = Some((pausado_tx, soltar_rx));
    let h = std::thread::Builder::new()
        .name("pausado".into())
        .spawn(f)
        .expect("hilo pausado");
    pausado_rx
        .recv_timeout(LARGO)
        .expect("entrada detenida en el reloj");
    (h, soltar_tx)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Destino {
    Recibo,
    Registro,
}

/// Donde falla una publicacion: antes del efecto, despues del efecto, con escritura parcial del
/// destino, o con el reemplazo fallido (temporal escrito, destino anterior intacto).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Etapa {
    Antes,
    Despues,
    Parcial,
    Reemplazo,
}

/// Disco real con fallos simulables en cada operacion del recibo y del registro. Entre instancias
/// solo se comparten los bytes del disco.
struct AlmacenFallos {
    roto: AtomicBool,
    fallo: Mutex<Option<(Destino, Etapa, bool)>>,
    leer_falla: AtomicBool,
    borrar_falla: AtomicBool,
    publicar_falla: AtomicBool,
}

impl AlmacenFallos {
    fn nuevo() -> Arc<Self> {
        Arc::new(Self {
            roto: AtomicBool::new(false),
            fallo: Mutex::new(None),
            leer_falla: AtomicBool::new(false),
            borrar_falla: AtomicBool::new(false),
            publicar_falla: AtomicBool::new(false),
        })
    }
    fn fallar(&self, d: Destino, e: Etapa, persistente: bool) {
        *self.fallo.lock().unwrap_or_else(|p| p.into_inner()) = Some((d, e, persistente));
    }
}

fn destino_de(ruta: &std::path::Path) -> Option<Destino> {
    match ruta.extension().and_then(|e| e.to_str()) {
        Some("cierre") => Some(Destino::Recibo),
        Some("generacion") => Some(Destino::Registro),
        _ => None,
    }
}

impl AlmacenDiario for AlmacenFallos {
    fn guardar(&self, ruta: &std::path::Path, estado: &EstadoDiario) -> std::io::Result<()> {
        if self.roto.load(Ordering::SeqCst) {
            return Err(std::io::Error::other("disco del estado roto (prueba)"));
        }
        risk_engine::perdida_diaria::guardar_estado(ruta, estado)
    }
    fn leer(&self, ruta: &std::path::Path) -> std::io::Result<Option<Vec<u8>>> {
        if self.leer_falla.load(Ordering::SeqCst) && destino_de(ruta) == Some(Destino::Registro) {
            return Err(std::io::Error::other(
                "lectura dudosa del registro (prueba)",
            ));
        }
        match std::fs::read(ruta) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
    fn publicar(&self, ruta: &std::path::Path, contenido: &[u8]) -> std::io::Result<()> {
        if self.publicar_falla.load(Ordering::SeqCst) {
            return Err(std::io::Error::other("publicacion rota (prueba)"));
        }
        let etapa = {
            let mut f = self.fallo.lock().unwrap_or_else(|p| p.into_inner());
            match *f {
                Some((d, e, persistente)) if Some(d) == destino_de(ruta) => {
                    if !persistente {
                        *f = None;
                    }
                    Some(e)
                }
                _ => None,
            }
        };
        match etapa {
            None => publicar_duradero(ruta, contenido),
            Some(Etapa::Antes) => Err(std::io::Error::other("falla antes del efecto (prueba)")),
            Some(Etapa::Despues) => {
                publicar_duradero(ruta, contenido)?;
                Err(std::io::Error::other("falla despues del efecto (prueba)"))
            }
            Some(Etapa::Parcial) => {
                std::fs::write(ruta, &contenido[..contenido.len() / 2])?;
                Err(std::io::Error::other("escritura parcial (prueba)"))
            }
            Some(Etapa::Reemplazo) => {
                std::fs::write(temporal_de_publicacion(ruta), contenido)?;
                Err(std::io::Error::other(
                    "reemplazo fallido, destino anterior intacto (prueba)",
                ))
            }
        }
    }
    fn borrar(&self, ruta: &std::path::Path) -> std::io::Result<()> {
        if self.borrar_falla.load(Ordering::SeqCst) {
            return Err(std::io::Error::other("borrado fallido (prueba)"));
        }
        match std::fs::remove_file(ruta) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

/// Dia abierto, escrito y acreditado sobre `almacen`.
fn dia_abierto(
    cuenta: u64,
    dir: &std::path::Path,
    corte: u64,
    almacen: Arc<dyn AlmacenDiario>,
) -> (Arc<GuardaDiariaHost>, std::path::PathBuf, f64) {
    RELOJ.store(corte - 1_000, Ordering::SeqCst);
    let ruta = dir.join(format!("perdida_diaria_{cuenta}.txt"));
    let g = Arc::new(GuardaDiariaHost::recuperar_con_almacen(
        cuenta,
        ruta.clone(),
        reloj,
        almacen,
    ));
    g.publicar_evidencia(vec![(0.0, 0.0)]);
    let _ = g.observar(100.0, 100.0, GMDD_GEN5);
    RELOJ.store(corte + 1_000, Ordering::SeqCst);
    let (t, p) = g.observar(100.0, 100.0, GMDD_GEN5);
    assert!(
        matches!(t, Transicion::DiaAbierto(_)) && p.is_ok() && g.acreditado(),
        "{t:?}"
    );
    let e = g.estado().expect("dia");
    (g, ruta, e.e0 - e.b_d)
}

fn dia_con_persistidor(
    cuenta: u64,
    dir: &std::path::Path,
    corte: u64,
    almacen: Arc<dyn AlmacenDiario>,
) -> (Arc<GuardaDiariaHost>, std::path::PathBuf, f64) {
    let (guarda, ruta, umbral) = dia_abierto(cuenta, dir, corte, almacen);
    assert!(guarda.iniciar_persistidor(Box::new(|_| {})), "persistidor");
    (guarda, ruta, umbral)
}

/// El arranque siguiente del mismo dia (disco real, objeto nuevo): escribe primero lo recuperado
/// (B1) y devuelve la decision de apertura con la equity sana.
fn reinicio(cuenta: u64, ruta: &std::path::Path) -> Result<(), String> {
    let g2 = GuardaDiariaHost::recuperar(cuenta, ruta.to_path_buf(), reloj);
    assert!(
        g2.persistir_pendiente().is_ok() && g2.acreditado(),
        "reinicio: estado recuperado escrito"
    );
    let a = GlobalArena::build_in_own_stack(100.0);
    a.capital_exchange.store(100.0, Ordering::SeqCst);
    g2.permite_apertura(&a)
}

fn retenido(r: Result<(), String>, que: &str) {
    let m = r.expect_err(&format!("{que}: el arranque debe retener"));
    assert!(m.contains(CAUSA_REINICIO_SIN_ACREDITAR), "{que}: {m}");
}

fn enclavado(r: Result<(), String>, que: &str) {
    let m = r.expect_err(&format!("{que}: el arranque debe seguir enclavado"));
    assert!(m.contains(CODIGO_DAY_LOSS_LOCKED), "{que}: {m}");
}

fn arena_en(equity: f64) -> Arc<GlobalArena> {
    let a = GlobalArena::build_in_own_stack(100.0);
    a.capital_exchange.store(equity, Ordering::SeqCst);
    a
}

/// (a) El inmune pasa su punto de decision y queda detenido ANTES de entrar a la guarda (sin
/// cupo). El cierre no puede confirmar mientras el productor vive; cuando el inmune reanuda
/// despues de la ultima comprobacion, su observacion se rechaza y el arranque retiene. Control: si
/// el inmune publica su ultimo turno al pedirse el retiro, el cierre confirma CON esa perdida.
#[test]
fn corr_b4_1_inmune_detenido_antes_de_entrar_no_deja_confirmar_y_su_ultimo_turno_se_drena() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    // Caso 1: reanuda despues de la ultima comprobacion.
    let dir = carpeta("b4_inmune");
    let (cuenta, corte) = (81, 20_920 * MS_POR_DIA_UTC);
    let almacen = AlmacenFallos::nuevo();
    let (g, ruta, piso) = dia_con_persistidor(cuenta, &dir, corte, almacen.clone());
    let mut inmune = g.productor();
    assert!(inmune.is_some(), "inmune registrado");
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    // El inmune esta detenido entre su decision y la entrada: el cierre llega a su comprobacion.
    let c = g.cerrar_limpio(Duration::ZERO);
    // El proceso "muere" sin reescribir la foto y el inmune reanuda con la perdida del suelo.
    almacen.roto.store(true, Ordering::SeqCst);
    let entregada =
        quantum_engine::host_oms::paso_diario_del_inmune(&mut inmune, piso, 100.0, GMDD_GEN5);
    // Efecto primero: el arranque retiene el dia.
    retenido(
        reinicio(cuenta, &ruta),
        "inmune tras la ultima comprobacion",
    );
    // Causa: sin confirmacion (productor vivo); despues, rechazada y contada; el inmune se retiro.
    assert!(
        c.as_ref().is_err_and(|m| m.contains(CAUSA_SIN_QUIETUD)),
        "{c:?}"
    );
    assert!(!entregada && inmune.is_none(), "rechazada y retirado");
    assert_eq!(g.rechazos_del_cierre(), 1);
    assert!(!g.cierre_confirmado());
    let _ = std::fs::remove_dir_all(&dir);

    // Caso 2 (control): el inmune espera el retiro, publica la perdida y se suelta; el cierre confirma
    // con el latch y el arranque sigue enclavado.
    let dir = carpeta("b4_inmune_drena");
    let (cuenta, corte) = (82, 20_921 * MS_POR_DIA_UTC);
    let (g, ruta, piso) = dia_con_persistidor(cuenta, &dir, corte, AlmacenFallos::nuevo());
    let inmune = g.productor().expect("inmune");
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let hilo = std::thread::spawn(move || {
        rt.block_on(inmune.retiro_pedido());
        let mut inmune = Some(inmune);
        quantum_engine::host_oms::paso_diario_del_inmune(&mut inmune, piso, 100.0, GMDD_GEN5)
            && inmune.is_none()
    });
    g.cerrar_limpio(LARGO)
        .expect("cierre confirmado tras el ultimo turno");
    assert!(
        hilo.join().expect("inmune"),
        "ultimo turno admitido y retiro"
    );
    enclavado(
        reinicio(cuenta, &ruta),
        "control: la perdida del ultimo turno esta en el recibo",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Una entrada con cupo: (1) admitida antes del cierre y detenida antes de encolar, (2) con la
/// admision ya cerrada y detenida ANTES de contar su rechazo. En los dos casos la ultima
/// comprobacion no puede ver el vacio.
#[test]
fn corr_b4_2_entrada_admitida_o_rechazo_aun_no_contado_impiden_confirmar() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    // (1) Admitida antes del cierre (ve la fase abierta), detenida antes de encolar.
    let dir = carpeta("b4_admitida");
    let (cuenta, corte) = (83, 20_922 * MS_POR_DIA_UTC);
    let almacen = AlmacenFallos::nuevo();
    let (g, ruta, piso) = dia_con_persistidor(cuenta, &dir, corte, almacen.clone());
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    let ge = Arc::clone(&g);
    let (h, soltar) = en_hilo_pausado(move || ge.observar_sin_esperar(piso, 100.0, GMDD_GEN5));
    let c = g.cerrar_limpio(Duration::ZERO);
    almacen.roto.store(true, Ordering::SeqCst);
    soltar.send(()).expect("soltar");
    let entregada = h.join().expect("entrada");
    retenido(reinicio(cuenta, &ruta), "entrada admitida antes del cierre");
    assert!(
        c.as_ref().is_err_and(|m| m.contains(CAUSA_SIN_QUIETUD)),
        "entrada en vuelo: sin confirmacion ({c:?})"
    );
    assert!(
        entregada,
        "lo admitido antes del cierre se encola (y se drena)"
    );
    let _ = std::fs::remove_dir_all(&dir);

    // (2) Rechazo aun no contado: la admision ya esta cerrada (un primer cierre fallo con la cola
    // detenida), la entrada lee la fase cerrada y se detiene antes de contar.
    let dir = carpeta("b4_rechazo");
    let (cuenta, corte) = (84, 20_923 * MS_POR_DIA_UTC);
    let ruta = dir.join(format!("perdida_diaria_{cuenta}.txt"));
    RELOJ.store(corte - 1_000, Ordering::SeqCst);
    let g = Arc::new(GuardaDiariaHost::recuperar(cuenta, ruta.clone(), reloj));
    g.publicar_evidencia(vec![(0.0, 0.0)]);
    let _ = g.observar(100.0, 100.0, GMDD_GEN5);
    let (pausado_tx, pausado_rx) = std::sync::mpsc::channel::<()>();
    let (suelta_tx, suelta_rx) = std::sync::mpsc::channel::<()>();
    let pausa = Mutex::new(Some((pausado_tx, suelta_rx)));
    assert!(g.iniciar_persistidor(Box::new(move |l: String| {
        if l.starts_with("DIA_ABIERTO") {
            let p = pausa.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some((avisar, esperar_suelta)) = p {
                let _ = avisar.send(());
                let _ = esperar_suelta.recv();
            }
        }
    })));
    RELOJ.store(corte + 1_000, Ordering::SeqCst);
    assert!(
        g.observar_sin_esperar(100.0, 100.0, GMDD_GEN5),
        "apertura del dia entregada"
    );
    pausado_rx.recv_timeout(LARGO).expect("persistidor pausado");
    RELOJ.store(corte + 3_600_000, Ordering::SeqCst);
    assert!(
        g.observar_sin_esperar(100.0, 100.0, GMDD_GEN5),
        "observacion encolada antes del cierre"
    );
    let c1 = g.cerrar_limpio(Duration::ZERO).expect_err("cola pendiente");
    assert!(c1.contains(CAUSA_OBSERVACION_PENDIENTE), "{c1}");
    let ge = Arc::clone(&g);
    let (h, soltar) = en_hilo_pausado(move || ge.observar_sin_esperar(100.0, 100.0, GMDD_GEN5));
    suelta_tx.send(()).expect("soltar el persistidor");
    assert!(
        esperar(
            || g.observaciones_pendientes() == 0 && g.acreditado(),
            LARGO
        ),
        "lo admitido se drena"
    );
    // La ultima comprobacion con el rechazo aun sin contar (cupo vivo).
    let c2 = g.cerrar_limpio(Duration::ZERO);
    soltar.send(()).expect("soltar la entrada");
    assert!(!h.join().expect("entrada"), "rechazada");
    retenido(
        reinicio(cuenta, &ruta),
        "rechazo sin contar en la ultima comprobacion",
    );
    assert!(
        c2.as_ref().is_err_and(|m| m.contains(CAUSA_SIN_QUIETUD)),
        "{c2:?}"
    );
    assert_eq!(g.rechazos_del_cierre(), 1);
    let c3 = g
        .cerrar_limpio(LARGO)
        .expect_err("con el rechazo contado no hay confirmacion");
    assert!(c3.contains(CAUSA_CAMBIO_TRAS_SELLO), "{c3}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// El income en REST: la pasada entera corre con el cupo de su turno. (1) Una respuesta que llega
/// despues de la comprobacion: el cierre no confirma; tras procesarla, un reintento confirma con
/// el flujo dentro del recibo. (2) La pasada se cancela (tarea abortada): la incertidumbre impide
/// confirmar.
#[test]
fn corr_b4_3_income_en_rest_procesado_o_cancelado() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("b4_income");
    let (cuenta, corte) = (85, 20_924 * MS_POR_DIA_UTC);
    let (g, ruta, _) = dia_con_persistidor(cuenta, &dir, corte, AlmacenFallos::nuevo());
    let ahora = corte + 2 * 3_600_000;
    RELOJ.store(ahora, Ordering::SeqCst);
    let income = g.productor().expect("income");
    let turno = income.turno(); // la consulta REST empieza
    let c = g.cerrar_limpio(Duration::ZERO);
    retenido(reinicio(cuenta, &ruta), "pasada del income sin resolver");
    assert!(
        c.as_ref().is_err_and(|m| m.contains(CAUSA_SIN_QUIETUD)),
        "pasada en vuelo ({c:?})"
    );
    // Llega la respuesta: el flujo se registra (admitido al abrir el turno) y la pasada termina.
    let antes = g.estado();
    assert!(turno.registrar_flujo(ahora, 9_101, "USDT", -5.0).is_ok());
    assert_ne!(g.estado(), antes, "el flujo cambio el estado");
    let retira = turno.retiro_solicitado();
    turno.completar();
    assert!(retira, "el cierre pidio el retiro");
    drop(income);
    g.cerrar_limpio(LARGO)
        .expect("reintento: quietud y estado acreditado");
    let r = reinicio(cuenta, &ruta);
    assert!(r.is_ok(), "control: el recibo trae el flujo ({r:?})");
    let _ = std::fs::remove_dir_all(&dir);

    // (2) Cancelacion de la pasada con la respuesta pendiente.
    let dir = carpeta("b4_income_cancelado");
    let (cuenta, corte) = (86, 20_925 * MS_POR_DIA_UTC);
    let (g, ruta, _) = dia_con_persistidor(cuenta, &dir, corte, AlmacenFallos::nuevo());
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    let income = g.productor().expect("income");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    let (en_rest_tx, en_rest_rx) = std::sync::mpsc::channel::<()>();
    let (_respuesta_tx, respuesta_rx) = tokio::sync::oneshot::channel::<()>();
    let tarea = rt.spawn(async move {
        let turno = income.turno();
        let _ = en_rest_tx.send(());
        let _ = respuesta_rx.await;
        turno.completar();
    });
    en_rest_rx.recv_timeout(LARGO).expect("pasada en REST");
    tarea.abort();
    assert!(
        rt.block_on(tarea).is_err_and(|e| e.is_cancelled()),
        "pasada cancelada"
    );
    let c = g
        .cerrar_limpio(LARGO)
        .expect_err("cancelada sin resolver: sin confirmacion");
    assert!(c.contains(CAUSA_CAMBIO_TRAS_SELLO), "{c}");
    retenido(reinicio(cuenta, &ruta), "pasada cancelada");
    assert_eq!(g.rechazos_del_cierre(), 1, "incertidumbre contada");
    let _ = std::fs::remove_dir_all(&dir);
}

/// El latch de la frontera de apertura con el cupo tomado antes de leer la fase y hasta terminar
/// `cambiar`: detenido antes de enclavar, el cierre no confirma la foto anterior. Control: el
/// cierre que espera confirma con el latch.
#[test]
fn corr_b4_4_latch_concurrente_con_el_cierre() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("b4_latch");
    let (cuenta, corte) = (87, 20_926 * MS_POR_DIA_UTC);
    let almacen = AlmacenFallos::nuevo();
    let (g, ruta, piso) = dia_con_persistidor(cuenta, &dir, corte, almacen.clone());
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    let ge = Arc::clone(&g);
    let (h, soltar) = en_hilo_pausado(move || ge.permite_apertura(&arena_en(piso)));
    let c = g.cerrar_limpio(Duration::ZERO);
    almacen.roto.store(true, Ordering::SeqCst);
    soltar.send(()).expect("soltar");
    let m = h.join().expect("apertura").expect_err("latch");
    assert!(m.contains(CODIGO_DAY_LOSS_LOCKED), "{m}");
    retenido(reinicio(cuenta, &ruta), "latch tras la ultima comprobacion");
    assert!(
        c.as_ref().is_err_and(|m| m.contains(CAUSA_SIN_QUIETUD)),
        "latch en vuelo ({c:?})"
    );
    let _ = std::fs::remove_dir_all(&dir);

    let dir = carpeta("b4_latch_control");
    let (cuenta, corte) = (88, 20_927 * MS_POR_DIA_UTC);
    let (g, ruta, piso) = dia_con_persistidor(cuenta, &dir, corte, AlmacenFallos::nuevo());
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    let ge = Arc::clone(&g);
    let (h, soltar) = en_hilo_pausado(move || ge.permite_apertura(&arena_en(piso)));
    let gc = Arc::clone(&g);
    let cierre = std::thread::spawn(move || gc.cerrar_limpio(LARGO));
    soltar.send(()).expect("soltar");
    assert!(h.join().expect("apertura").is_err());
    cierre
        .join()
        .expect("cierre")
        .expect("el cierre espera al latch y confirma");
    enclavado(reinicio(cuenta, &ruta), "control: latch dentro del recibo");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Cola y persistidor: una observacion admitida y encolada (el metodo ya volvio) no se pierde: con
/// el contador de cupos en cero, la cola sigue contando; el consumidor la aplica aunque la
/// admision ya este cerrada.
#[test]
fn corr_b4_5_lo_encolado_se_drena_y_bloquea_la_confirmacion_mientras_falte() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    for drenar in [false, true] {
        let dir = carpeta(&format!("b4_cola_{drenar}"));
        let cuenta = if drenar { 90 } else { 89 };
        let corte = (20_928 + u64::from(drenar)) * MS_POR_DIA_UTC;
        let ruta = dir.join(format!("perdida_diaria_{cuenta}.txt"));
        let almacen = AlmacenFallos::nuevo();
        RELOJ.store(corte - 1_000, Ordering::SeqCst);
        let g = Arc::new(GuardaDiariaHost::recuperar_con_almacen(
            cuenta,
            ruta.clone(),
            reloj,
            almacen.clone(),
        ));
        g.publicar_evidencia(vec![(0.0, 0.0)]);
        let _ = g.observar(100.0, 100.0, GMDD_GEN5);
        let (pausado_tx, pausado_rx) = std::sync::mpsc::channel::<()>();
        let (suelta_tx, suelta_rx) = std::sync::mpsc::channel::<()>();
        let pausa = Mutex::new(Some((pausado_tx, suelta_rx)));
        assert!(g.iniciar_persistidor(Box::new(move |l: String| {
            if l.starts_with("DIA_ABIERTO") {
                let p = pausa.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some((avisar, esperar_suelta)) = p {
                    let _ = avisar.send(());
                    let _ = esperar_suelta.recv();
                }
            }
        })));
        RELOJ.store(corte + 1_000, Ordering::SeqCst);
        assert!(
            g.observar_sin_esperar(100.0, 100.0, GMDD_GEN5),
            "apertura del dia entregada"
        );
        pausado_rx.recv_timeout(LARGO).expect("persistidor pausado");
        let piso = g.estado().map(|e| e.e0 - e.b_d).expect("dia");
        RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
        assert!(
            g.observar_sin_esperar(piso, 100.0, GMDD_GEN5),
            "la perdida se encola"
        );
        assert_eq!(g.cupos_en_vuelo(), 0, "el metodo productor ya volvio");
        if drenar {
            // Control: el cierre espera; el consumidor aplica lo admitido con la admision cerrada.
            let gc = Arc::clone(&g);
            let cierre = std::thread::spawn(move || gc.cerrar_limpio(LARGO));
            suelta_tx.send(()).expect("soltar");
            cierre
                .join()
                .expect("cierre")
                .expect("drenado y confirmado");
            enclavado(
                reinicio(cuenta, &ruta),
                "control: la perdida drenada esta en el recibo",
            );
        } else {
            let c = g.cerrar_limpio(Duration::ZERO);
            almacen.roto.store(true, Ordering::SeqCst);
            suelta_tx.send(()).expect("soltar");
            assert!(
                esperar(|| g.observaciones_pendientes() == 0, LARGO),
                "aplicada"
            );
            assert_eq!(
                g.estado().map(|e| e.bloqueado),
                Some(true),
                "latch en memoria"
            );
            retenido(
                reinicio(cuenta, &ruta),
                "perdida en la cola en la ultima comprobacion",
            );
            assert!(
                c.as_ref()
                    .is_err_and(|m| m.contains(CAUSA_OBSERVACION_PENDIENTE)),
                "{c:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Primera ejecucion con cierre confirmado; la segunda arranca sobre `almacen`, acepta ese cierre
/// (control) y queda con su propia generacion ACTIVA.
fn segunda_ejecucion(
    cuenta: u64,
    corte: u64,
    dir: &std::path::Path,
    almacen: Arc<AlmacenFallos>,
) -> (Arc<GuardaDiariaHost>, std::path::PathBuf) {
    let (g1, ruta, _) = dia_con_persistidor(
        cuenta,
        dir,
        corte,
        Arc::new(quantum_engine::host_oms::AlmacenDisco),
    );
    g1.cerrar_limpio(LARGO)
        .expect("primera ejecucion: cierre confirmado");
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    let g2 = Arc::new(GuardaDiariaHost::recuperar_con_almacen(
        cuenta,
        ruta.clone(),
        reloj,
        almacen,
    ));
    let _ = g2.persistir_pendiente();
    (g2, ruta)
}

/// (d) Fallos en cada etapa del recibo y del registro, con el disco sano al arrancar despues.
/// Solo una confirmacion completa (aunque su E/S informe el error despues del efecto) habilita.
/// Incluye el caso del pedido: rechazo tras cerrar la admision, todas las publicaciones y los
/// borrados fallan, el disco vuelve antes del arranque: retiene.
#[test]
fn corr_b4_6_fallos_en_cada_etapa_del_recibo_y_del_registro() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let casos = [
        (Destino::Recibo, Etapa::Antes, false),
        (Destino::Recibo, Etapa::Despues, false),
        (Destino::Recibo, Etapa::Parcial, false),
        (Destino::Recibo, Etapa::Reemplazo, false),
        (Destino::Registro, Etapa::Antes, false),
        (Destino::Registro, Etapa::Parcial, false),
        (Destino::Registro, Etapa::Reemplazo, false),
        (Destino::Registro, Etapa::Despues, true),
    ];
    for (i, (d, e, habilita)) in casos.into_iter().enumerate() {
        let dir = carpeta(&format!("b4_etapa_{i}"));
        let (cuenta, corte) = (100 + i as u64, (20_930 + i as u64) * MS_POR_DIA_UTC);
        let almacen = AlmacenFallos::nuevo();
        let (g2, ruta) = segunda_ejecucion(cuenta, corte, &dir, almacen.clone());
        assert!(
            g2.permite_apertura(&arena_en(100.0)).is_ok(),
            "{d:?}/{e:?}: control, el cierre anterior habilito"
        );
        almacen.fallar(d, e, false);
        let c = g2.cerrar_limpio(LARGO);
        assert!(c.is_err(), "{d:?}/{e:?}: la E/S informa el fallo ({c:?})");
        let r = reinicio(cuenta, &ruta);
        if habilita {
            assert!(
                r.is_ok(),
                "{d:?}/{e:?}: confirmacion completa con error despues del efecto ({r:?})"
            );
        } else {
            retenido(r, &format!("{d:?}/{e:?}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    // Activacion de la generacion fallida: aperturas cerradas y sin confirmacion; el arranque
    // siguiente retiene (el recibo anterior se borro).
    let dir = carpeta("b4_activacion");
    let (cuenta, corte) = (120, 20_940 * MS_POR_DIA_UTC);
    let almacen = AlmacenFallos::nuevo();
    almacen.fallar(Destino::Registro, Etapa::Antes, true);
    let (g2, ruta) = segunda_ejecucion(cuenta, corte, &dir, almacen.clone());
    let m = g2
        .permite_apertura(&arena_en(100.0))
        .expect_err("sin generacion activa");
    assert!(m.contains(CAUSA_REINICIO_SIN_ACREDITAR), "{m}");
    assert!(
        g2.cerrar_limpio(LARGO).is_err(),
        "sin generacion activa no hay confirmacion"
    );
    retenido(reinicio(cuenta, &ruta), "activacion fallida");
    let _ = std::fs::remove_dir_all(&dir);
    // El caso del pedido.
    let dir = carpeta("b4_todo_falla");
    let (cuenta, corte) = (121, 20_941 * MS_POR_DIA_UTC);
    let almacen = AlmacenFallos::nuevo();
    almacen.borrar_falla.store(true, Ordering::SeqCst);
    let (g2, ruta) = segunda_ejecucion(cuenta, corte, &dir, almacen.clone());
    assert!(
        ruta.with_extension("cierre").exists(),
        "precondicion: el recibo anterior completo sigue en disco"
    );
    let gp = g2.productor().expect("inmune");
    assert!(g2.cerrar_limpio(Duration::ZERO).is_err());
    let mut gp = Some(gp);
    let _ = quantum_engine::host_oms::paso_diario_del_inmune(&mut gp, 100.0, 100.0, GMDD_GEN5);
    almacen.publicar_falla.store(true, Ordering::SeqCst);
    almacen.roto.store(true, Ordering::SeqCst);
    let c = g2.cerrar_limpio(LARGO).expect_err("rechazo contado");
    assert!(c.contains(CAUSA_CAMBIO_TRAS_SELLO), "{c}");
    drop(g2);
    retenido(
        reinicio(cuenta, &ruta),
        "rechazo, E/S rota y disco que vuelve",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Un recibo viejo COMPLETO (con su marca) de otra generacion, con los mismos bytes de estado, no
/// habilita: la generacion confirmada del registro manda. Control: el recibo propio habilita.
#[test]
fn corr_b4_7_recibo_completo_de_otra_generacion_no_habilita() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    for cambiar_recibo in [false, true] {
        let dir = carpeta(&format!("b4_generacion_{cambiar_recibo}"));
        let cuenta = 122 + u64::from(cambiar_recibo);
        let corte = (20_942 + u64::from(cambiar_recibo)) * MS_POR_DIA_UTC;
        let (g1, ruta, _) = dia_con_persistidor(
            cuenta,
            &dir,
            corte,
            Arc::new(quantum_engine::host_oms::AlmacenDisco),
        );
        g1.cerrar_limpio(LARGO)
            .expect("primera ejecucion confirmada");
        let viejo =
            std::fs::read(ruta.with_extension("cierre")).expect("recibo de la primera generacion");
        RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
        let g2 = GuardaDiariaHost::recuperar(cuenta, ruta.clone(), reloj);
        assert!(g2.persistir_pendiente().is_ok());
        g2.cerrar_limpio(LARGO)
            .expect("segunda ejecucion confirmada (mismo estado)");
        assert_eq!(
            g1.estado(),
            g2.estado(),
            "precondicion: los mismos bytes de estado"
        );
        if cambiar_recibo {
            std::fs::write(ruta.with_extension("cierre"), &viejo).expect("recibo viejo completo");
            retenido(reinicio(cuenta, &ruta), "recibo de otra generacion");
        } else {
            let r = reinicio(cuenta, &ruta);
            assert!(r.is_ok(), "control: el recibo propio habilita ({r:?})");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn kill2_lock_cierre_real_sella_guarda_y_reporta_fallos() {
    use quantum_engine::host_oms::{PicoDelInmune, ReciboApagado};

    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("kill2_recibo");
    let cuenta = 122;
    let corte = 20_942 * MS_POR_DIA_UTC;
    let (guarda, ruta, _) = dia_con_persistidor(cuenta, &dir, corte, AlmacenFallos::nuevo());
    let mut pico = PicoDelInmune {
        pico_ilegible: false,
        marca_pendiente: true,
        ruta_pico: dir.join("pico.txt"),
        ruta_marca: dir.join("pico.definicion"),
        pico_guardado: 0.0,
    };
    // El pico se guarda, la marca falla. El mismo valor debe poder reintentarse.
    std::fs::create_dir(&pico.ruta_marca).expect("bloquear el reemplazo de marca");
    let mut fallido = ReciboApagado::default();
    let _ = fallido.registrar("pico", pico.confirmar_pico(100.0));
    for paso in ["estado aprendido", "diario", "aplanado verificado"] {
        fallido.confirmar(paso, false);
    }
    assert!(!fallido.completo());
    assert_ne!(fallido.codigo(), 0);
    assert!(!guarda.cierre_confirmado());
    std::fs::remove_dir(&pico.ruta_marca).expect("desbloquear marca propia");

    let mut recibo = ReciboApagado::default();
    let _ = recibo.registrar("pico", pico.confirmar_pico(100.0));
    let _ = recibo.registrar("guarda", guarda.cerrar_limpio(LARGO));
    assert!(recibo.completo(), "{:?}", recibo.errores());
    assert!(guarda.cierre_confirmado());
    assert_eq!(recibo.codigo(), 0);
    assert!(reinicio(cuenta, &ruta).is_ok());
}

#[test]
fn kill2r3_recibo_sella_guarda_con_estado_bloqueado_y_sin_primer_pico() {
    use god_engine_core::estado_aprendido::{cargar, Arranque};
    use god_engine_core::GodEngineCore;
    use quantum_engine::host_oms::{PicoDelInmune, ReciboApagado};

    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    for (estado, cuenta_plana, error_real) in [
        ("bloqueado", true, false),
        ("bloqueado_con_posicion", false, false),
        ("error_de_escritura", true, true),
    ] {
        let dir = carpeta(&format!("kill2r3_{estado}"));
        let cuenta = 122;
        let corte = 20_942 * MS_POR_DIA_UTC;
        let (guarda, ruta, _) = dia_abierto(cuenta, &dir, corte, AlmacenFallos::nuevo());
        let archivo_estado = dir.join("estado_aprendido.json");
        let contenido = b"estado deliberadamente ilegible";
        if !error_real {
            std::fs::write(&archivo_estado, contenido).expect("fixture de estado");
        }
        let arena = GlobalArena::build_in_own_stack(100.0);
        let mut motor = GodEngineCore::new_auxiliar(arena);
        let arranque = motor.arrancar_con_estado(cargar(&archivo_estado));
        assert_eq!(matches!(&arranque, Arranque::Bloqueado(_)), !error_real);
        let mut pico = PicoDelInmune {
            pico_ilegible: false,
            marca_pendiente: true,
            ruta_pico: dir.join("pico.txt"),
            ruta_marca: dir.join("pico.definicion"),
            pico_guardado: 0.0,
        };
        let mut recibo = ReciboApagado::default();
        assert_eq!(
            recibo.registrar("pico", pico.confirmar_pico_al_apagar(0.0)),
            Some(false)
        );
        assert!(!pico.ruta_pico.exists() && !pico.ruta_marca.exists());
        recibo.confirmar("aplanado verificado", cuenta_plana);
        recibo.finalizar_parte_local(
            cuenta_plana,
            Some(guarda.as_ref()),
            LARGO,
            arranque
                .permite_guardar()
                .then_some(|| std::fs::write(&dir, contenido)),
        );

        assert_eq!(recibo.codigo() == 0, cuenta_plana && !error_real);
        assert_eq!(guarda.cierre_confirmado(), cuenta_plana);
        if !error_real {
            assert_eq!(
                std::fs::read(&archivo_estado).expect("archivo original"),
                contenido
            );
        }
        if cuenta_plana {
            assert!(reinicio(cuenta, &ruta).is_ok());
        } else {
            retenido(reinicio(cuenta, &ruta), "exposicion residual");
        }
        if error_real {
            assert!(recibo
                .errores()
                .iter()
                .any(|e| e.starts_with("guardar estado aprendido:")));
        }
    }
}

/// Migracion y consumo: recibo legado sin marca, marca truncada, registro ausente, registro sin
/// confirmar, lectura dudosa del registro: retienen. La aceptacion es de un solo uso.
#[test]
fn corr_b4_8_migracion_lectura_dudosa_y_un_solo_uso() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    #[derive(Debug, Clone, Copy)]
    enum Caso {
        Legado,
        LegadoConRegistro,
        Truncado,
        SinRegistro,
        SinConfirmar,
        LecturaDudosa,
    }
    for (i, caso) in [
        Caso::Legado,
        Caso::LegadoConRegistro,
        Caso::Truncado,
        Caso::SinRegistro,
        Caso::SinConfirmar,
        Caso::LecturaDudosa,
    ]
    .into_iter()
    .enumerate()
    {
        let dir = carpeta(&format!("b4_migracion_{i}"));
        let (cuenta, corte) = (130 + i as u64, (20_950 + i as u64) * MS_POR_DIA_UTC);
        let (g1, ruta, _) = dia_con_persistidor(
            cuenta,
            &dir,
            corte,
            Arc::new(quantum_engine::host_oms::AlmacenDisco),
        );
        g1.cerrar_limpio(LARGO).expect("cierre confirmado");
        let recibo = ruta.with_extension("cierre");
        let registro = ruta.with_extension("generacion");
        let estado = g1.estado().expect("dia").serializar();
        let confirmado = std::fs::read_to_string(&registro).expect("registro");
        match caso {
            Caso::Legado => {
                std::fs::write(&recibo, &estado).expect("recibo legado");
                std::fs::remove_file(&registro).expect("sin registro");
            }
            Caso::LegadoConRegistro => std::fs::write(&recibo, &estado).expect("recibo legado"),
            Caso::Truncado => {
                let b = std::fs::read(&recibo).expect("recibo");
                std::fs::write(&recibo, &b[..b.len() - 3]).expect("truncado");
            }
            Caso::SinRegistro => std::fs::remove_file(&registro).expect("sin registro"),
            Caso::SinConfirmar => {
                std::fs::write(&registro, confirmado.replace("CONFIRMADA", "ACTIVA"))
                    .expect("sin confirmar")
            }
            Caso::LecturaDudosa => {}
        }
        RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
        if let Caso::LecturaDudosa = caso {
            let almacen = AlmacenFallos::nuevo();
            almacen.leer_falla.store(true, Ordering::SeqCst);
            let g2 = GuardaDiariaHost::recuperar_con_almacen(cuenta, ruta.clone(), reloj, almacen);
            assert!(g2.persistir_pendiente().is_ok());
            retenido(
                g2.permite_apertura(&arena_en(100.0)),
                "lectura dudosa del registro",
            );
        } else {
            retenido(reinicio(cuenta, &ruta), &format!("{caso:?}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    // Control positivo y un solo uso: el cierre confirmado habilita una vez; una caida posterior
    // sin cierre nuevo vuelve a retener.
    let dir = carpeta("b4_un_uso");
    let (cuenta, corte) = (140, 20_960 * MS_POR_DIA_UTC);
    let (g1, ruta, _) = dia_con_persistidor(
        cuenta,
        &dir,
        corte,
        Arc::new(quantum_engine::host_oms::AlmacenDisco),
    );
    g1.cerrar_limpio(LARGO).expect("cierre confirmado");
    RELOJ.store(corte + 2 * 3_600_000, Ordering::SeqCst);
    let r = reinicio(cuenta, &ruta);
    assert!(r.is_ok(), "control positivo ({r:?})");
    retenido(reinicio(cuenta, &ruta), "segunda caida sin cierre nuevo");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Adaptador real de Windows: con destino existente, la publicacion reemplaza; con el destino
/// abierto sin compartir, falla, conserva los bytes anteriores y esos bytes no habilitan.
#[cfg(windows)]
#[test]
fn corr_b4_9_adaptador_windows_reemplazo_y_destino_bloqueado() {
    use std::os::windows::fs::OpenOptionsExt;
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let dir = carpeta("b4_windows");
    let f = dir.join("x.cierre");
    std::fs::write(&f, b"viejo").expect("destino");
    publicar_duradero(&f, b"nuevo").expect("reemplazo con destino existente");
    assert_eq!(std::fs::read(&f).ok(), Some(b"nuevo".to_vec()));
    assert!(
        !temporal_de_publicacion(&f).exists(),
        "sin temporal tras publicar"
    );
    // Recibo de la primera ejecucion que no se pudo borrar al arrancar la segunda, abierto sin
    // compartir durante el cierre de la segunda.
    let (cuenta, corte) = (141, 20_961 * MS_POR_DIA_UTC);
    let almacen = AlmacenFallos::nuevo();
    almacen.borrar_falla.store(true, Ordering::SeqCst);
    let (g2, ruta) = segunda_ejecucion(cuenta, corte, &dir, almacen);
    let recibo = ruta.with_extension("cierre");
    let antes = std::fs::read(&recibo).expect("recibo anterior");
    let candado = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(&recibo)
        .expect("candado");
    let c = g2.cerrar_limpio(LARGO);
    drop(candado);
    assert!(c.is_err(), "reemplazo fallido no es exito ({c:?})");
    assert_eq!(
        std::fs::read(&recibo).ok(),
        Some(antes),
        "destino anterior intacto"
    );
    drop(g2);
    retenido(
        reinicio(cuenta, &ruta),
        "recibo anterior intacto tras reemplazo fallido",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Anclas del cableado del host (texto, CRLF normalizado). El efecto lo prueban las de arriba con
/// las MISMAS funciones (`paso_diario_del_inmune`, `ProductorDiario`, `cerrar_limpio`).
/// ADAPTADO al puerto r1 (20261128-2220-qoder-portarab): se conservan las anclas del inmune; las
/// del income y del apagado (AB8/AB9/AB10: `turno_diario`, `costuras`, `apagado_del_binario`)
/// corresponden a la reestructuracion del binario que r1 NO porta; en su lugar se ancla la
/// proteccion equivalente del lado del host: el income sigue llamando `registrar_flujo`, que con
/// persistidor lanzado ya no espera al disco (CORR-B2 dentro de `registrar_flujo_admitido`).
#[test]
fn corr_b4_10_cableado_del_host() {
    let h = HOST.replace("\r\n", "\n");
    let p = h.split("#[cfg(test)]").next().unwrap_or("");
    // Inmune: productor registrado al montar el lazo y su paso diario.
    let reg = p
        .find("let productor_diario_imm = guarda_diaria.as_ref().and_then(|g| g.productor());")
        .expect("inmune registrado");
    let paso = p.find("quantum_engine::host_oms::paso_diario_del_inmune(\n                        &mut productor_diario_imm,").expect("paso del inmune");
    assert!(reg < paso);
    assert!(
        !p.contains("guarda_diaria_imm"),
        "el inmune ya no publica sin turno"
    );
    // AB8 (H1): la rama `latched` pasa por `vuelta_del_inmune_disparado` (retiro y reintento) antes
    // de su `continue`, sin otro `continue` entre la condicion y la llamada.
    // El rearme por latencia corre entre la vuelta y el continue de la rama.
    // El vigilante del candado trabaja fuera de esa vuelta.
    let latched = p
        .find("                    if latched {\n")
        .expect("rama latched");
    let vuelta = p.find("quantum_engine::host_oms::vuelta_del_inmune_disparado(&mut productor_diario_imm, async {").expect("vuelta disparada");
    let fin_vuelta = p[vuelta..]
        .find("})\n                        .await;\n")
        .map(|i| vuelta + i)
        .expect("await de la vuelta");
    let sigue = p[fin_vuelta..]
        .find("                        continue;\n                    }")
        .map(|i| fin_vuelta + i)
        .expect("continue tras la vuelta");
    let tramo = &p[fin_vuelta..sigue];
    let vigilante = p
        .split_once("while !shutdown_lock.load(Ordering::SeqCst) {")
        .expect("vigilante del operador")
        .1
        .split_once("let productor_diario_imm")
        .expect("el vigilante precede al lazo del inmune")
        .0;
    let candado = vigilante
        .find("if hay_candado_operador() {")
        .expect("candado");
    let latch = vigilante
        .find("aplanado_inmune::marcar_lock_fijo(")
        .expect("latch fijo");
    let solicita = vigilante
        .find("shutdown_lock.store(true, Ordering::SeqCst);")
        .expect("solicita cierre");
    let despierta = vigilante
        .find("wake_imm.try_send(")
        .expect("despierta el host");
    assert!(candado < latch && latch < solicita && solicita < despierta);
    assert!(
        !tramo.contains("continue;") && !tramo.contains("break") && !tramo.contains("return"),
        "nada corta la rama entre la vuelta y su continue"
    );
    assert!(
        reg < latched
            && latched < vuelta
            && vuelta < fin_vuelta
            && fin_vuelta < sigue
            && sigue < paso,
        "orden del lazo del inmune"
    );
    assert!(
        !p[latched..vuelta].contains("continue;"),
        "nada salta la vuelta disparada"
    );
    assert_eq!(p.matches("vuelta_del_inmune_disparado(").count(), 1);
    // Host: el persistidor se lanza al crear la guarda (CORR-B2) y el STOP del binario es
    // `candado_del_operador` (probado funcionalmente en corr_b2_3).
    let vincula = p
        .find("let _ = oms_session.vincular_guarda_diaria(Arc::clone(&g));")
        .expect("vincula");
    let lanza = p.find("g.iniciar_persistidor(").expect("persistidor");
    assert!(
        vincula < lanza && lanza - vincula < 400,
        "el host lanza el persistidor al crear la guarda"
    );
    // Income (adaptado a r1): el binario sigue llamando `registrar_flujo` en el lazo del breaker;
    // con el persistidor lanzado esa llamada no espera al disco: la proteccion vive en
    // `registrar_flujo_admitido` del host (avisar_cambio sin E/S en el hilo del llamante).
    let ho = HOST_OMS.replace("\r\n", "\n");
    let flujo = ho.find("pub fn registrar_flujo(&self, tiempo_ms: u64, id: u64, activo: &str, importe: f64) -> Result<(), String> {").expect("registrar_flujo publico");
    assert!(
        ho[flujo..].contains("registrar_flujo_admitido(tiempo_ms, id, activo, importe)"),
        "el flujo publico entra por la via admitida"
    );
    let via = ho.find("fn registrar_flujo_admitido(\n        &self,\n        tiempo_ms: u64,\n        id: u64,\n        activo: &str,\n        importe: f64,\n    ) -> Result<(), String> {").expect("via admitida");
    let cuerpo = &ho[via..via + 800];
    assert!(
        cuerpo.contains("CORR-B2: con persistidor, el lazo del income"),
        "el income no espera al disco: la proteccion esta en el host"
    );
    assert!(
        cuerpo.contains("if !self.acreditado() && self.avisar_cambio()"),
        "sin persistencia acreditada avisa y sigue, sin E/S en el hilo del llamante"
    );
    // KILL2: el binario acredita el cierre diario antes de publicar el recibo.
    let cierre_local = p
        .find("recibo.finalizar_parte_local(")
        .expect("cierre local");
    let publica = p
        .find("linea_recibo_apagado(&recibo, conteos, epoch_ms_host())")
        .expect("recibo");
    assert!(cierre_local < publica);
    let oms = include_str!("../src/host_oms.rs");
    let sella = oms
        .split_once("pub fn finalizar_parte_local(")
        .expect("cierre local")
        .1;
    let sella = sella.split_once("pub fn ").expect("fin del cierre local").0;
    assert!(sella.contains("guarda.filter(|_| cuenta_plana)"));
    assert!(sella.contains("guarda.cerrar_limpio(plazo)"));
    assert!(p.contains("std::process::exit(recibo.codigo());"));
    assert!(!p.contains("invalidar_cierre"), "sin invalidacion final");
}

// ---- AB8: orquestacion del host ejecutada (H1 y H2) ----
//
// Las pruebas corren las MISMAS funciones del host (`vuelta_del_inmune_disparado` en la rama
// latched, `vuelta_del_income` en la cabecera del income, `paso_diario_del_inmune`,
// `apagado_del_host` con `cerrar_limpio` real) con la guarda, el almacen y la recuperacion reales.
// Se sustituyen la salida del proceso, el aplanado, el reintento del aplanado y la consulta REST.
// Las etapas se ordenan por canales y acuses; `LARGO` solo detecta un bloqueo.

type Traza = Arc<Mutex<Vec<String>>>;

fn anotar(t: &Traza, s: impl Into<String>) {
    t.lock().unwrap_or_else(|e| e.into_inner()).push(s.into());
}

fn posicion(t: &Traza, que: &str) -> usize {
    let v = t.lock().unwrap_or_else(|e| e.into_inner()).clone();
    v.iter()
        .position(|l| l.contains(que))
        .unwrap_or_else(|| panic!("falta en la traza: {que}; traza {v:?}"))
}

fn en_traza(t: &Traza, que: &str) -> bool {
    t.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|l| l.contains(que))
}

/// El almacen de `AlmacenFallos` que anota cada publicacion (destino, resultado y primera linea) en
/// la traza y que puede detener una escritura del estado por canal (persistidor detenido).
struct AlmacenTraza {
    base: Arc<AlmacenFallos>,
    traza: Traza,
    guardar_detenido: Mutex<Option<Pausa>>,
}

impl AlmacenDiario for AlmacenTraza {
    fn guardar(&self, ruta: &std::path::Path, estado: &EstadoDiario) -> std::io::Result<()> {
        let p = self
            .guardar_detenido
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some((avisar, soltar)) = p {
            let _ = avisar.send(());
            let _ = soltar.recv();
        }
        self.base.guardar(ruta, estado)
    }
    fn leer(&self, ruta: &std::path::Path) -> std::io::Result<Option<Vec<u8>>> {
        self.base.leer(ruta)
    }
    fn publicar(&self, ruta: &std::path::Path, contenido: &[u8]) -> std::io::Result<()> {
        let r = self.base.publicar(ruta, contenido);
        let destino = ruta
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("?")
            .to_string();
        let linea = String::from_utf8_lossy(contenido)
            .lines()
            .next()
            .unwrap_or("")
            .to_string();
        anotar(
            &self.traza,
            format!(
                "publica {destino} {}: {linea}",
                if r.is_ok() { "ok" } else { "error" }
            ),
        );
        r
    }
    fn existe(&self, ruta: &std::path::Path) -> std::io::Result<bool> {
        self.base.existe(ruta)
    }
    fn borrar(&self, ruta: &std::path::Path) -> std::io::Result<()> {
        self.base.borrar(ruta)
    }
}

/// La generacion escrita en el registro de ejecucion de `ruta`.
fn generacion_de(ruta: &std::path::Path) -> String {
    let b = std::fs::read(ruta.with_extension("generacion")).expect("registro");
    let t = String::from_utf8(b).expect("utf8");
    t.split_whitespace()
        .find_map(|c| c.strip_prefix("generacion="))
        .expect("generacion")
        .to_string()
}

fn registro_de(ruta: &std::path::Path) -> String {
    std::fs::read_to_string(ruta.with_extension("generacion")).unwrap_or_default()
}

/// Las defensas globales del inmune en la prueba: arena y ejecutor reales armados por
/// `comprometer_disparo` con causa global (STOP del operador, archivo real), y el reintento.
struct Defensa {
    arena: Arc<GlobalArena>,
    exec: Arc<OrderExecutor>,
    stop: std::path::PathBuf,
    reintentos: AtomicU64,
}

impl Defensa {
    fn armada(&self) -> bool {
        self.arena.kill_switch_active.load(Ordering::SeqCst) && self.exec.is_kill_switch_active()
    }
}

enum OrdenInmune {
    /// Una vuelta sin latch: paso diario con `equity` y, si `dispara`, el disparo global.
    Paso { equity: f64, dispara: bool },
    /// Una vuelta (con el latch ya puesto, la rama `latched`).
    Vuelta,
}

/// El lazo del inmune de la prueba con el control del host: con `latched`, la vuelta es
/// `vuelta_del_inmune_disparado` y despues `continue`; sin latch, `paso_diario_del_inmune` y el
/// disparo global real. Cada orden es un tick; cada vuelta deja un acuse.
async fn lazo_inmune(
    mut productor: Option<quantum_engine::host_oms::ProductorDiario>,
    mut ordenes: tokio::sync::mpsc::UnboundedReceiver<OrdenInmune>,
    acks: std::sync::mpsc::Sender<String>,
    defensa: Arc<Defensa>,
) {
    let mut latched = false;
    while let Some(orden) = ordenes.recv().await {
        if latched {
            quantum_engine::host_oms::vuelta_del_inmune_disparado(&mut productor, async {
                defensa.reintentos.fetch_add(1, Ordering::SeqCst);
            })
            .await;
            let n = defensa.reintentos.load(Ordering::SeqCst);
            let _ = acks.send(format!(
                "inmune vuelta productor={} reintentos={n} armada={}",
                productor.is_some(),
                defensa.armada()
            ));
            continue;
        }
        let OrdenInmune::Paso { equity, dispara } = orden else {
            let _ = acks.send("inmune vuelta sin latch".into());
            continue;
        };
        let entregada = quantum_engine::host_oms::paso_diario_del_inmune(
            &mut productor,
            equity,
            100.0,
            GMDD_GEN5,
        );
        if dispara
            && candado_del_operador(&defensa.stop, None)
            && comprometer_disparo(&defensa.arena, || Arc::clone(&defensa.exec), None).is_some()
        {
            latched = true;
        }
        let _ = acks.send(format!(
            "inmune paso entregada={entregada} latched={latched} productor={}",
            productor.is_some()
        ));
    }
}

enum Pasada {
    KillSwitch,
    ErrorRest,
    EraCaducada,
    /// Consulta REST detenida hasta la respuesta: `Some(flujo)` con la era vigente, `None` caducada.
    Rest(tokio::sync::oneshot::Receiver<Option<(u64, f64)>>),
}

/// El lazo del income de la prueba: la cabecera es `vuelta_del_income` (la del host); el tick es
/// una orden del canal. Los caminos de kill-switch, error REST y era caducada hacen `continue`
/// como en el host; la consulta REST espera su respuesta y registra el flujo en el turno.
async fn lazo_income(
    productor: Option<quantum_engine::host_oms::ProductorDiario>,
    mut ticks: tokio::sync::mpsc::UnboundedReceiver<Pasada>,
    acks: std::sync::mpsc::Sender<String>,
    ahora: u64,
) {
    let mut turno = None;
    loop {
        let mut pasada = None;
        if !quantum_engine::host_oms::vuelta_del_income(productor.as_ref(), &mut turno, async {
            pasada = ticks.recv().await;
        })
        .await
        {
            break;
        }
        let Some(pasada) = pasada else { break };
        let abierto = turno.is_some();
        match pasada {
            Pasada::KillSwitch => {
                let _ = acks.send(format!("income kill-switch turno={abierto}"));
                continue;
            }
            Pasada::ErrorRest => {
                let _ = acks.send(format!("income error-rest turno={abierto}"));
                continue;
            }
            Pasada::EraCaducada => {
                let _ = acks.send(format!("income era-caducada turno={abierto}"));
                continue;
            }
            Pasada::Rest(respuesta) => {
                let _ = acks.send(format!("income en-rest turno={abierto}"));
                match respuesta.await {
                    Ok(Some((id, importe))) => {
                        let r = turno
                            .as_ref()
                            .map(|t| t.registrar_flujo(ahora, id, "USDT", importe));
                        let _ = acks.send(format!(
                            "income flujo {}",
                            if matches!(r, Some(Ok(()))) {
                                "registrado"
                            } else {
                                "rechazado"
                            }
                        ));
                    }
                    _ => {
                        let _ = acks.send("income respuesta descartada".into());
                        continue;
                    }
                }
            }
        }
    }
    drop(turno);
    let _ = acks.send("income sale".into());
    drop(productor);
}

/// Una escena del host: dia abierto, sano y acreditado (persistidor real) sobre `AlmacenTraza`,
/// los lazos del inmune y del income con productores registrados ANTES de poder publicar, un
/// testigo del retiro y la defensa global.
struct Escena {
    rt: tokio::runtime::Runtime,
    g: Arc<GuardaDiariaHost>,
    ruta: std::path::PathBuf,
    dir: std::path::PathBuf,
    cuenta: u64,
    piso: f64,
    ahora: u64,
    almacen: Arc<AlmacenTraza>,
    traza: Traza,
    acks: std::sync::mpsc::Receiver<String>,
    acks_tx: std::sync::mpsc::Sender<String>,
    inmune: Option<tokio::sync::mpsc::UnboundedSender<OrdenInmune>>,
    income: Option<tokio::sync::mpsc::UnboundedSender<Pasada>>,
    income_tarea: Option<tokio::task::JoinHandle<()>>,
    defensa: Arc<Defensa>,
}

impl Escena {
    fn nueva(nombre: &str, cuenta: u64, dia: u64) -> Self {
        let dir = carpeta(nombre);
        let corte = dia * MS_POR_DIA_UTC;
        let traza: Traza = Arc::new(Mutex::new(Vec::new()));
        let base = AlmacenFallos::nuevo();
        let almacen = Arc::new(AlmacenTraza {
            base,
            traza: Arc::clone(&traza),
            guardar_detenido: Mutex::new(None),
        });
        let (g, ruta, piso) = dia_con_persistidor(cuenta, &dir, corte, almacen.clone());
        let ahora = corte + 2 * 3_600_000;
        RELOJ.store(ahora, Ordering::SeqCst);
        let stop = dir.join("cwd");
        std::fs::create_dir_all(&stop).expect("cwd");
        std::fs::write(stop.join("STOP_TRADING.LOCK"), b"prueba").expect("STOP");
        let defensa = Arc::new(Defensa {
            arena: GlobalArena::build_in_own_stack(100.0),
            exec: Arc::new(OrderExecutor::new(String::new(), "offline".into(), true)),
            stop,
            reintentos: AtomicU64::new(0),
        });
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("runtime");
        let (acks_tx, acks) = std::sync::mpsc::channel();
        Self {
            rt,
            g,
            ruta,
            dir,
            cuenta,
            piso,
            ahora,
            almacen,
            traza,
            acks,
            acks_tx,
            inmune: None,
            income: None,
            income_tarea: None,
            defensa,
        }
    }

    fn con_inmune(mut self) -> Self {
        let p = self.g.productor();
        assert!(p.is_some(), "inmune registrado antes de publicar");
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        self.rt.spawn(lazo_inmune(
            p,
            rx,
            self.acks_tx.clone(),
            Arc::clone(&self.defensa),
        ));
        self.inmune = Some(tx);
        self
    }

    fn con_income(mut self) -> Self {
        let p = self.g.productor();
        assert!(p.is_some(), "income registrado antes de publicar");
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        self.income_tarea =
            Some(
                self.rt
                    .spawn(lazo_income(p, rx, self.acks_tx.clone(), self.ahora)),
            );
        self.income = Some(tx);
        self
    }

    /// Un productor testigo que solo acusa el retiro pedido por el cierre y se suelta enseguida.
    fn con_testigo(self) -> Self {
        let p = self.g.productor().expect("testigo registrado");
        let acks = self.acks_tx.clone();
        self.rt.spawn(async move {
            p.retiro_pedido().await;
            let _ = acks.send("testigo retiro".into());
            drop(p);
        });
        self
    }

    fn ack(&self) -> String {
        self.acks
            .recv_timeout(LARGO)
            .expect("acuse (plazo del arnes)")
    }

    /// Espera estos acuses en cualquier orden; cualquier otro es un fallo.
    fn acuses(&self, esperados: &[&str]) {
        let mut faltan: Vec<&str> = esperados.to_vec();
        while !faltan.is_empty() {
            let a = self.ack();
            match faltan.iter().position(|f| *f == a) {
                Some(i) => {
                    faltan.remove(i);
                }
                None => panic!("acuse inesperado: {a}; se esperaba {faltan:?}"),
            }
        }
    }

    fn inmune(&self, o: OrdenInmune) -> String {
        self.inmune
            .as_ref()
            .expect("inmune")
            .send(o)
            .expect("orden al inmune");
        self.ack()
    }

    fn income(&self, p: Pasada) -> String {
        self.income
            .as_ref()
            .expect("income")
            .send(p)
            .expect("tick al income");
        self.ack()
    }

    /// El inmune ya disparado por la causa global (STOP real) tras un paso diario sano.
    fn disparar_inmune(&self, equity: f64) {
        assert_eq!(
            self.inmune(OrdenInmune::Paso {
                equity,
                dispara: true
            }),
            "inmune paso entregada=true latched=true productor=true"
        );
        assert!(
            self.defensa.armada(),
            "kill-switch de arena y ejecutor armados"
        );
    }

    /// El apagado del host en su hilo: `apagado_del_host` real con aplanado y salida sustituidos.
    fn apagar(&self, plazo: Duration, con_guarda: bool) -> std::thread::JoinHandle<i32> {
        let g = con_guarda.then(|| Arc::clone(&self.g));
        let traza = Arc::clone(&self.traza);
        let acks = self.acks_tx.clone();
        std::thread::spawn(move || {
            quantum_engine::host_oms::apagado_del_host(
                || {
                    anotar(&traza, "aplanado");
                    let _ = acks.send("host aplanado".into());
                },
                g.as_deref(),
                plazo,
                |l| anotar(&traza, format!("aviso {l}")),
                || anotar(&traza, "despues"),
                || {
                    anotar(&traza, "salida");
                    let _ = acks.send("host salida".into());
                    0
                },
            )
        })
    }

    fn sin_confirmacion(&self, que: &str) {
        assert!(
            !registro_de(&self.ruta).contains("estado=CONFIRMADA"),
            "{que}: el registro no esta confirmado"
        );
        assert!(
            !self.ruta.with_extension("cierre").exists(),
            "{que}: sin recibo"
        );
        assert!(!en_traza(&self.traza, "salida"), "{que}: el host no salio");
        assert!(!self.g.cierre_confirmado(), "{que}");
    }
}

impl Drop for Escena {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// AB8 (H1 y H2), control sano: dia abierto sin latch diario, almacen sano, inmune ya latched por
/// el STOP del operador (causa global, sin rearme ni cancelacion) e income con su consulta REST en
/// vuelo. El apagado real pide el retiro; mientras el income no resuelve y el inmune no se retira
/// no hay confirmacion. El income resuelve (flujo en el turno) y sale por la cabecera; el inmune
/// disparado se retira en su vuelta siguiente y sigue reintentando. Despues el cierre publica el
/// recibo y la confirmacion de su generacion y el host llega a la salida; el arranque siguiente
/// permite la apertura por la guarda diaria, y las defensas globales siguen armadas.
///
/// Sin el retiro en la rama latched (H1) el inmune no se suelta y el cierre no confirma; sin la
/// llamada a `cerrar_limpio` en `apagado_del_host` (m12) el retiro no se pide y el host sale sin
/// confirmar: el reinicio queda retenido.
#[test]
fn corr_b5_1_apagado_sano_con_inmune_disparado_e_income_en_rest() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let e = Escena::nueva("b5_sano", 91, 20_930)
        .con_inmune()
        .con_income()
        .con_testigo();
    let gen = generacion_de(&e.ruta);
    assert!(
        registro_de(&e.ruta).contains("estado=ACTIVA"),
        "generacion ACTIVA al arrancar"
    );
    // El inmune entrega un paso sano y queda disparado por la causa global.
    e.disparar_inmune(100.0);
    assert_eq!(
        e.inmune(OrdenInmune::Vuelta),
        "inmune vuelta productor=true reintentos=1 armada=true",
        "sin retiro pedido sigue registrado"
    );
    // El income recorre kill-switch, error REST y era caducada (cada `continue` vuelve a la cabecera)
    // y queda con su consulta REST en vuelo.
    assert_eq!(
        e.income(Pasada::KillSwitch),
        "income kill-switch turno=true"
    );
    assert_eq!(e.income(Pasada::ErrorRest), "income error-rest turno=true");
    assert_eq!(
        e.income(Pasada::EraCaducada),
        "income era-caducada turno=true"
    );
    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    assert_eq!(e.income(Pasada::Rest(resp_rx)), "income en-rest turno=true");
    let antes = e.g.estado();
    // Apagado: aplanado y, despues, el cierre pide el retiro.
    let host = e.apagar(LARGO, true);
    assert_eq!(e.ack(), "host aplanado");
    e.acuses(&["testigo retiro"]);
    e.sin_confirmacion("income en REST e inmune sin retirar");
    // La respuesta llega con la era vigente: el flujo se registra en el turno; la cabecera resuelve
    // el turno, ve el retiro y el income sale.
    resp_tx.send(Some((9_201, -5.0))).expect("respuesta REST");
    e.acuses(&["income flujo registrado", "income sale"]);
    assert_ne!(e.g.estado(), antes, "el flujo cambio el estado");
    e.sin_confirmacion("inmune disparado sin retirar");
    // La vuelta siguiente del inmune disparado atiende el retiro y sigue reintentando el aplanado.
    anotar(&e.traza, "vuelta del inmune tras el retiro");
    assert_eq!(
        e.inmune(OrdenInmune::Vuelta),
        "inmune vuelta productor=false reintentos=2 armada=true",
        "retiro del inmune disparado"
    );
    assert_eq!(e.ack(), "host salida");
    assert_eq!(host.join().expect("host"), 0);
    // Publicaciones: el recibo y la confirmacion de ESTA generacion, despues del retiro y antes de la salida.
    let vuelta = posicion(&e.traza, "vuelta del inmune tras el retiro");
    let recibo = posicion(
        &e.traza,
        &format!(
            "publica cierre ok: TG_CIERRE_DIARIO v1 cuenta={:016x}",
            e.cuenta
        ),
    );
    let confirmada = posicion(&e.traza, &format!("publica generacion ok: TG_REGISTRO_DIARIO v1 cuenta={:016x} generacion={gen} estado=CONFIRMADA", e.cuenta));
    let aviso = posicion(&e.traza, "aviso 🛡️ [DIA-UTC] cierre limpio confirmado");
    let (aplanado, despues, salida) = (
        posicion(&e.traza, "aplanado"),
        posicion(&e.traza, "despues"),
        posicion(&e.traza, "salida"),
    );
    assert!(
        aplanado < vuelta
            && vuelta < recibo
            && recibo < confirmada
            && confirmada < aviso
            && aviso < despues
            && despues < salida,
        "orden {:?}",
        e.traza
    );
    assert!(
        en_traza(&e.traza, &format!("generacion={gen} version=")),
        "recibo de la generacion propia"
    );
    // El arranque siguiente del mismo dia (objeto nuevo, mismo almacen) permite la apertura.
    let r = reinicio(e.cuenta, &e.ruta);
    assert!(r.is_ok(), "reinicio permitido por la guarda diaria ({r:?})");
    // Las defensas globales vigentes conservan su veto: el reinicio permitido no las rearma.
    assert!(
        candado_del_operador(&e.defensa.stop, None),
        "el STOP del operador sigue"
    );
    assert_eq!(
        e.inmune(OrdenInmune::Vuelta),
        "inmune vuelta productor=false reintentos=3 armada=true",
        "el latch y el reintento siguen tras el cierre"
    );
}

/// AB8: income esperando el tick (sale por el retiro de la espera) y ultima observacion del
/// inmune en el suelo ya encolada con el persistidor detenido por canal. Mientras esta detenido la
/// defensa sigue (el inmune disparado reintenta) y el cierre no confirma; al soltarlo, el cierre
/// drena la observacion y confirma con el latch diario: el arranque sigue enclavado.
#[test]
fn corr_b5_2_income_en_el_tick_y_ultima_observacion_en_el_suelo_con_persistidor_detenido() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    let e = Escena::nueva("b5_suelo", 92, 20_931)
        .con_inmune()
        .con_income()
        .con_testigo();
    assert_eq!(
        e.income(Pasada::KillSwitch),
        "income kill-switch turno=true"
    );
    // El persistidor se detendra al escribir la observacion del suelo (aplicada, aun pendiente).
    let (detenido_tx, detenido_rx) = std::sync::mpsc::channel::<()>();
    let (soltar_tx, soltar_rx) = std::sync::mpsc::channel::<()>();
    *e.almacen
        .guardar_detenido
        .lock()
        .unwrap_or_else(|p| p.into_inner()) = Some((detenido_tx, soltar_rx));
    e.disparar_inmune(e.piso);
    detenido_rx
        .recv_timeout(LARGO)
        .expect("persistidor detenido en la escritura");
    assert!(
        e.g.observaciones_pendientes() > 0,
        "la ultima observacion sigue pendiente"
    );
    // La defensa no espera a la E/S diaria detenida.
    assert_eq!(
        e.inmune(OrdenInmune::Vuelta),
        "inmune vuelta productor=true reintentos=1 armada=true"
    );
    let host = e.apagar(LARGO, true);
    assert_eq!(e.ack(), "host aplanado");
    // El income espera el tick: el retiro de la espera lo saca sin otra pasada.
    e.acuses(&["testigo retiro", "income sale"]);
    assert_eq!(
        e.inmune(OrdenInmune::Vuelta),
        "inmune vuelta productor=false reintentos=2 armada=true",
        "retiro con el persistidor detenido"
    );
    e.sin_confirmacion("observacion pendiente con el persistidor detenido");
    anotar(&e.traza, "persistidor suelto");
    soltar_tx.send(()).expect("soltar el persistidor");
    assert_eq!(e.ack(), "host salida");
    assert_eq!(host.join().expect("host"), 0);
    assert!(posicion(&e.traza, "persistidor suelto") < posicion(&e.traza, "publica cierre ok"));
    assert!(e.g.cierre_confirmado());
    enclavado(
        reinicio(e.cuenta, &e.ruta),
        "la observacion del suelo drenada esta en el recibo",
    );
}

/// AB8: omision del cierre y fallos. Ninguno confirma y el arranque retiene
/// (REINICIO_SIN_ACREDITAR, o DAY_LOSS_LOCKED si hay latch diario); un fallo informado despues de
/// una confirmacion completa no retiene. En todos, el host llega a la salida y la defensa sigue.
#[test]
fn corr_b5_3_omision_y_fallos_del_apagado_retienen() {
    let _s = SERIE.lock().unwrap_or_else(|e| e.into_inner());
    // (a) Sin llamada al cierre (guarda ausente en el tramo): la generacion ACTIVA instalada al
    // arrancar sigue sin confirmar.
    {
        let e = Escena::nueva("b5_omite", 93, 20_932);
        let host = e.apagar(LARGO, false);
        assert_eq!(e.ack(), "host aplanado");
        assert_eq!(e.ack(), "host salida");
        assert_eq!(host.join().expect("host"), 0);
        assert!(
            registro_de(&e.ruta).contains("estado=ACTIVA")
                && !en_traza(&e.traza, "publica cierre")
                && !en_traza(&e.traza, "estado=CONFIRMADA")
        );
        retenido(
            reinicio(e.cuenta, &e.ruta),
            "cierre omitido tras instalar ACTIVA",
        );
    }
    // (b) Inmune disparado que aun no se retiro en la ultima comprobacion.
    {
        let e = Escena::nueva("b5_inmune_vivo", 94, 20_933).con_inmune();
        e.disparar_inmune(100.0);
        let host = e.apagar(Duration::ZERO, true);
        assert_eq!(e.ack(), "host aplanado");
        assert_eq!(e.ack(), "host salida");
        assert_eq!(host.join().expect("host"), 0);
        assert!(en_traza(&e.traza, CAUSA_SIN_QUIETUD), "{:?}", e.traza);
        retenido(reinicio(e.cuenta, &e.ruta), "productor sin retirar");
        assert_eq!(
            e.inmune(OrdenInmune::Vuelta),
            "inmune vuelta productor=false reintentos=1 armada=true",
            "la defensa sigue tras el apagado"
        );
    }
    // (c) Consulta REST sin resolver en la ultima comprobacion.
    {
        let e = Escena::nueva("b5_rest", 95, 20_934).con_income();
        let (_resp_tx, resp_rx) = tokio::sync::oneshot::channel();
        assert_eq!(e.income(Pasada::Rest(resp_rx)), "income en-rest turno=true");
        let host = e.apagar(Duration::ZERO, true);
        assert_eq!(e.ack(), "host aplanado");
        assert_eq!(e.ack(), "host salida");
        assert_eq!(host.join().expect("host"), 0);
        assert!(en_traza(&e.traza, CAUSA_SIN_QUIETUD), "{:?}", e.traza);
        retenido(reinicio(e.cuenta, &e.ruta), "publicacion sin resolver");
    }
    // (d) Cancelacion de la tarea del income con la consulta en vuelo: incertidumbre.
    {
        let mut e = Escena::nueva("b5_cancelada", 96, 20_935).con_income();
        let (_resp_tx, resp_rx) = tokio::sync::oneshot::channel();
        assert_eq!(e.income(Pasada::Rest(resp_rx)), "income en-rest turno=true");
        let tarea = e.income_tarea.take().expect("tarea");
        tarea.abort();
        assert!(
            e.rt.block_on(tarea).is_err_and(|x| x.is_cancelled()),
            "cancelada"
        );
        let host = e.apagar(LARGO, true);
        assert_eq!(e.ack(), "host aplanado");
        assert_eq!(e.ack(), "host salida");
        assert_eq!(host.join().expect("host"), 0);
        assert!(en_traza(&e.traza, CAUSA_CAMBIO_TRAS_SELLO), "{:?}", e.traza);
        retenido(reinicio(e.cuenta, &e.ruta), "cancelacion con incertidumbre");
    }
    // (e) El registro no se puede confirmar (falla antes del efecto) con latch diario: enclavado.
    {
        let e = Escena::nueva("b5_registro_roto", 97, 20_936)
            .con_inmune()
            .con_testigo();
        // El cierre drena la observacion del suelo antes de publicar (sin esperas de la prueba).
        e.disparar_inmune(e.piso);
        e.almacen.base.fallar(Destino::Registro, Etapa::Antes, true);
        let host = e.apagar(LARGO, true);
        assert_eq!(e.ack(), "host aplanado");
        e.acuses(&["testigo retiro"]);
        assert_eq!(
            e.inmune(OrdenInmune::Vuelta),
            "inmune vuelta productor=false reintentos=1 armada=true"
        );
        assert_eq!(e.ack(), "host salida");
        assert_eq!(host.join().expect("host"), 0);
        assert!(
            en_traza(&e.traza, "publica generacion error") && !e.g.cierre_confirmado(),
            "{:?}",
            e.traza
        );
        enclavado(
            reinicio(e.cuenta, &e.ruta),
            "registro sin confirmar con latch diario",
        );
    }
    // (f) El registro falla DESPUES del efecto: la confirmacion completa queda y se consume.
    {
        let e = Escena::nueva("b5_registro_despues", 98, 20_937);
        e.almacen
            .base
            .fallar(Destino::Registro, Etapa::Despues, false);
        let host = e.apagar(LARGO, true);
        assert_eq!(e.ack(), "host aplanado");
        assert_eq!(e.ack(), "host salida");
        assert_eq!(host.join().expect("host"), 0);
        assert!(
            en_traza(&e.traza, "aviso 🛡️ [DIA-UTC] cierre sin confirmar"),
            "el fallo se informa"
        );
        assert!(
            registro_de(&e.ruta).contains("estado=CONFIRMADA"),
            "la confirmacion completa quedo"
        );
        let r = reinicio(e.cuenta, &e.ruta);
        assert!(r.is_ok(), "juzgado por lo acreditado ({r:?})");
    }
}
