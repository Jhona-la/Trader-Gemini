use execution_engine::{
    colateral_index::{CatalogoColateral, OrigenPrecio, PrecioColateral},
    executor::OrderExecutor,
    puente_cuenta::{FilaSaldoActivo, LecturaCartera, LecturaCuenta, PuenteCuenta},
};
use quantum_arena::GlobalArena;
use quantum_engine::host_oms::{
    cartera::{self, FaseCartera, FrenoCartera, PasoCartera},
    paso_del_freno_del_inmune, GuardaDiariaHost, OmsSession, PicoDelInmune,
};
use risk_engine::{
    drawdown::{self, CargaPico, FlujoExterno, FlujosExternos, RutasPico, UnidadPico},
    perdida_diaria::{self as diaria, Transicion},
};
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

const DRAWDOWN: f64 = 0.20;
const CUENTA: u64 = 125;
const DENTRO_DEL_DIA: u64 = diaria::MS_POR_DIA_UTC * 20_943;
static RELOJ: AtomicU64 = AtomicU64::new(DENTRO_DEL_DIA);

fn reloj() -> u64 {
    RELOJ.load(Ordering::SeqCst)
}

fn directorio(nombre: &str) -> PathBuf {
    let sufijo = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("reloj del fixture")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "cartera4b_{nombre}_{}_{sufijo}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("directorio privado de la prueba");
    dir
}

fn precio(activo: &str, valor: f64, marca: u64) -> PrecioColateral {
    PrecioColateral {
        simbolo: format!("{activo}USD"),
        activo: activo.into(),
        index: valor,
        bid_buffer: 0.0,
        bid_rate: valor,
        ask_buffer: 0.0,
        ask_rate: valor,
        marca_exchange_ms: marca,
        recibido_mono: Instant::now(),
        origen: OrigenPrecio::Mercado,
    }
}

fn catalogo(btc: Option<f64>, marca: u64) -> CatalogoColateral {
    let mut catalogo = CatalogoColateral::con_ventanas(
        CatalogoColateral::ventana_frescura_ws(0.0),
        CatalogoColateral::ventana_frescura_rest(),
    );
    assert!(catalogo.insertar(precio("USDT", 1.0, marca)));
    if let Some(valor) = btc {
        assert!(catalogo.insertar(precio("BTC", valor, marca)));
    }
    catalogo
}

fn cartera(puente: &PuenteCuenta, usdt: f64, btc: Option<f64>, marca: u64) {
    let saldo = |wallet_balance| FilaSaldoActivo {
        wallet_balance: Some(wallet_balance),
        marca_ms: Some(marca),
        ..Default::default()
    };
    let mut activos = vec![("USDT".into(), saldo(usdt))];
    if let Some(btc) = btc {
        activos.push(("BTC".into(), saldo(btc)));
    }
    puente.observar_cartera_rest(&LecturaCartera {
        activos,
        posiciones: Some(Vec::new()),
    });
}

fn lectura_usdt(puente: &PuenteCuenta, saldo: f64, marca: u64) {
    let lectura = LecturaCuenta {
        saldo,
        tiempo_saldo_ms: Some(marca),
        posiciones: Some(Default::default()),
        rechazo_arranque: None,
        upnl_del_activo: Some(0.0),
    };
    let ticket = puente.ticket();
    puente.observar_rest(ticket, &lectura).expect("foto USDT");
}

fn arena() -> Arc<GlobalArena> {
    let arena = GlobalArena::build_in_own_stack(100.0);
    arena
        .config
        .dimensionable_derivado
        .store(true, Ordering::Release);
    arena
        .config
        .global_max_drawdown
        .store(DRAWDOWN, Ordering::Release);
    arena
}

fn rutas(fase: FaseCartera, dir: &Path) -> RutasPico {
    fase.rutas_pico("demo_cuenta", |n| dir.join(n))
}

fn estado_pico(r: &RutasPico, pico_guardado: f64) -> PicoDelInmune {
    PicoDelInmune {
        pico_ilegible: false,
        marca_pendiente: pico_guardado == 0.0,
        ruta_pico: r.pico.clone(),
        ruta_marca: r.marca.clone(),
        pico_guardado,
    }
}

fn restaurar_v5(arena: &GlobalArena, rutas: &RutasPico, _: bool) -> (bool, bool) {
    let (carga, _, marca) = cartera::aplicar_pico_cartera(arena, rutas);
    (matches!(carga, CargaPico::Ilegible(_)), marca)
}

struct Montaje {
    puente: Arc<PuenteCuenta>,
    arena: Arc<GlobalArena>,
    catalogo: Arc<Mutex<CatalogoColateral>>,
    freno: Arc<FrenoCartera>,
    buzon: Mutex<Option<RutasPico>>,
    flujos: Mutex<FlujosExternos>,
    pico: PicoDelInmune,
}

impl Montaje {
    fn nuevo(dir: &Path, precio_btc: Option<f64>) -> Self {
        let arena = arena();
        let puente = Arc::new(PuenteCuenta::new());
        let catalogo = Arc::new(Mutex::new(catalogo(precio_btc, DENTRO_DEL_DIA)));
        let freno = Arc::new(FrenoCartera::nuevo(&puente, Arc::clone(&catalogo)));
        let rutas = rutas(FaseCartera::F2, dir);
        drawdown::preparar_ambito_del_pico(&arena);
        let (ilegible, marca) = restaurar_v5(&arena, &rutas, false);
        let mut pico = estado_pico(&rutas, arena.pico_capital.load(Ordering::Acquire));
        pico.pico_ilegible = ilegible;
        pico.marca_pendiente = marca;
        Self {
            puente,
            arena,
            catalogo,
            freno,
            buzon: Mutex::new(None),
            flujos: Mutex::new(FlujosExternos::default()),
            pico,
        }
    }

    fn paso(&mut self) -> PasoCartera {
        self.freno.paso(
            &self.puente,
            &self.arena,
            &self.buzon,
            &self.flujos,
            &mut self.pico,
            restaurar_v5,
        )
    }

    fn cambiar_indice(&self, btc: Option<f64>, marca: u64) {
        *self.catalogo.lock().expect("fixture") = catalogo(btc, marca);
    }
}

#[test]
fn cartera4b_interruptor_exacto_y_defecto_f1() {
    let invalida = Some("[CARTERA] fase=F1 motivo=CARTERA_FASE_INVALIDA");
    for testnet in [true, false] {
        for (valor, esperado) in [
            (None, (FaseCartera::F1, None)),
            (Some("F1"), (FaseCartera::F1, None)),
            (Some("f2"), (FaseCartera::F1, invalida)),
            (Some(" F2"), (FaseCartera::F1, invalida)),
            (Some("F2 "), (FaseCartera::F1, invalida)),
            (Some(""), (FaseCartera::F1, invalida)),
            (Some("F3"), (FaseCartera::F1, invalida)),
        ] {
            assert_eq!(
                FaseCartera::de_arranque(valor.map(OsStr::new), testnet),
                esperado,
                "{valor:?} testnet={testnet}"
            );
        }
    }
}

/// F2 mueve el freno, el tamaño y el margen a la cartera: fuera de Testnet no se activa y se dice.
#[test]
fn cartera_f2_solo_se_activa_en_testnet() {
    let f2 = Some(OsStr::new("F2"));
    assert_eq!(
        FaseCartera::de_arranque(f2, true),
        (FaseCartera::F2, Some("[CARTERA] fase=F2"))
    );
    assert_eq!(
        FaseCartera::de_arranque(f2, false),
        (
            FaseCartera::F1,
            Some("[CARTERA] fase=F1 motivo=CARTERA_FASE_F2_SOLO_TESTNET")
        )
    );
}

/// El interruptor recibe el venue del perfil sellado, no una variable suelta.
#[test]
fn cartera_el_host_pasa_el_perfil_sellado_a_la_fase() {
    let host = include_str!("../src/bin/god_engine.rs");
    let llamada = host
        .split("FaseCartera::de_arranque(")
        .nth(1)
        .expect("el host decide la fase");
    let argumentos = llamada.split(");").next().expect("llamada cerrada");
    assert!(argumentos.contains("contexto_arranque.testnet()"));
}

#[test]
fn cartera4b_f1_conserva_pico_y_decisiones_usdt() {
    let dir = directorio("paridad");
    let arena_f1 = arena();
    let puente_usdt = PuenteCuenta::new();
    let mut f2 = Montaje::nuevo(&dir, None);
    let r = rutas(FaseCartera::F1, &dir);
    let r_historica = RutasPico::del_espacio("demo_cuenta", |n| dir.join(n));
    assert_eq!(r.pico, r_historica.pico);
    assert_eq!(r.marca, r_historica.marca);
    let mut pico_f1 = estado_pico(&r, 0.0);
    let buzon = Mutex::new(None);
    let flujos = Mutex::new(FlujosExternos::default());
    let entrada = |arena: &GlobalArena, paso: &quantum_engine::host_oms::PasoDelFreno| {
        drawdown::freno_duro(arena, paso.pico, paso.cap).echado() || paso.cap <= 0.0
    };
    for (paso, saldo, veto) in [(0, 100.0, false), (1, 10.0, true)] {
        let marca = DENTRO_DEL_DIA + paso;
        lectura_usdt(&puente_usdt, saldo, marca);
        cartera(&f2.puente, saldo, None, marca);
        let uno = paso_del_freno_del_inmune(
            &puente_usdt,
            &arena_f1,
            &buzon,
            &flujos,
            &mut pico_f1,
            |_, _, _| unreachable!("la fase y la cuenta no cambian"),
        );
        let dos = f2.paso();
        assert!(dos.completa);
        assert_eq!(uno.cap.to_bits(), dos.freno.cap.to_bits());
        assert_eq!(uno.pico.to_bits(), dos.freno.pico.to_bits());
        assert_eq!(entrada(&arena_f1, &uno), veto);
        assert_eq!(entrada(&f2.arena, &dos.freno), veto);
    }
    assert!(drawdown::marca_vigente(&r.marca));
}

#[test]
fn cartera4b_f2_multiactivo_dispara_freno_y_perdida_diaria() {
    let dir = directorio("multiactivo");
    let mut m = Montaje::nuevo(&dir, Some(1_000.0));
    let ruta = dir.join(FaseCartera::F2.archivo_diario(CUENTA));
    RELOJ.store(DENTRO_DEL_DIA - 1, Ordering::SeqCst);
    let diario = GuardaDiariaHost::recuperar_cartera(CUENTA, ruta.clone(), reloj);
    diario.publicar_evidencia(vec![(0.0, 0.0)]);

    cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA - 1);
    let inicio = m.paso();
    assert!(inicio.completa && inicio.pico_creado);
    assert_eq!(inicio.freno.cap, 1_100.0);
    assert_eq!(inicio.freno.pico, inicio.freno.cap);
    assert!(diario
        .observar(inicio.freno.cap, inicio.freno.pico, DRAWDOWN)
        .1
        .is_ok());
    RELOJ.store(DENTRO_DEL_DIA + 1, Ordering::SeqCst);
    let (abierto, persistio) = diario.observar(inicio.freno.cap, inicio.freno.pico, DRAWDOWN);
    assert!(matches!(abierto, Transicion::DiaAbierto(_)) && persistio.is_ok());
    let aporte = FlujoExterno {
        id: 3,
        activo: "BTC",
        importe: 0.01,
    };
    let instante = DENTRO_DEL_DIA + 1;
    let fx = m
        .freno
        .fx_del_flujo(aporte.activo, aporte.importe, instante);
    diario
        .registrar_flujo_cartera(instante, aporte, &fx)
        .expect("flujo V5");
    let estado = diario.estado().expect("dia abierto");
    assert_eq!(estado.flujos.get(&aporte.id).copied(), Some(10.0));

    m.cambiar_indice(Some(100.0), DENTRO_DEL_DIA + 2);
    let baja = m.paso();
    assert!(baja.completa);
    assert_eq!(baja.freno.cap, 200.0);
    assert_eq!(baja.freno.pico, 1_100.0);
    assert!(drawdown::freno_duro(&m.arena, baja.freno.pico, baja.freno.cap).echado());
    assert!(!drawdown::freno_duro(&m.arena, 100.0, 100.0).echado());
    assert!(matches!(
        diario.observar(baja.freno.cap, baja.freno.pico, DRAWDOWN).0,
        Transicion::Bloqueado
    ));
    assert!(diario
        .permite_apertura(&m.arena)
        .expect_err("latch")
        .contains(diaria::CODIGO_DAY_LOSS_LOCKED));
    diario
        .cerrar_limpio(std::time::Duration::from_millis(
            quantum_engine::host_oms::PLAZO_CIERRE_DIARIO_MS,
        ))
        .expect("sella V5");
    let estado = diaria::cargar_estado_con_unidad(
        &ruta,
        CUENTA,
        diaria::dia_utc(DENTRO_DEL_DIA),
        UnidadPico::CarteraV5,
    )
    .expect("formato V5")
    .expect("dia persistido");
    assert!(estado.bloqueado);
    assert!(diaria::cargar_estado(&ruta, CUENTA, diaria::dia_utc(DENTRO_DEL_DIA)).is_err());
}

#[test]
fn cartera4b_incompleta_retiene_entradas_y_congela_pico() {
    let dir = directorio("incompleta");
    let mut m = Montaje::nuevo(&dir, None);
    cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
    let sin_historia = m.paso();
    assert!(!sin_historia.completa && sin_historia.freno.cap.is_nan());
    assert!(!m.pico.ruta_pico.exists());

    let ejecutor = OrderExecutor::new(String::new(), "offline-contract".into(), true);
    let session = OmsSession::new(
        Arc::new(arc_swap::ArcSwap::from_pointee(ejecutor)),
        Arc::new(AtomicBool::new(false)),
    );
    assert!(session.vincular_freno_cartera(Arc::clone(&m.freno)));
    let token = session.snapshot_token();
    assert!(session
        .entrega_vigente(&token, &m.arena, None)
        .expect_err("veta antes del transporte")
        .contains("CARTERA_INCOMPLETA"));

    m.cambiar_indice(Some(900.0), DENTRO_DEL_DIA + 1);
    let plena = m.paso();
    assert!(plena.completa && plena.pico_creado);
    let comprobacion = session.entrega_vigente(&token, &m.arena, None);
    assert_eq!(
        comprobacion,
        Err("session is refreshing or unreconciled".into())
    );
    let bytes = std::fs::read(&m.pico.ruta_pico).expect("pico V5");
    m.cambiar_indice(None, DENTRO_DEL_DIA + 2);
    cartera(&m.puente, 60.0, Some(1.0), DENTRO_DEL_DIA + 2);
    let prudente = m.paso();
    assert!(!prudente.completa && !prudente.respaldo_rest);
    assert_eq!(prudente.freno.cap, 960.0);
    assert_eq!(prudente.freno.pico, plena.freno.pico);
    assert!(!prudente.pico_creado);
    assert!(
        cartera::confirmar_pico_cartera(&mut m.pico, &prudente).expect("verifica sin reescribir")
    );
    assert_eq!(
        std::fs::read(&m.pico.ruta_pico).expect("pico congelado"),
        bytes
    );
}

#[test]
fn cartera4b_volver_a_f1_recupera_el_pico_usdt_intacto() {
    let dir = directorio("retorno");
    let usdt = rutas(FaseCartera::F1, &dir);
    drawdown::guardar_pico(&usdt.pico, 420.0).expect("fixture USDT");
    drawdown::guardar_marca_definicion(&usdt.marca).expect("marca USDT");
    let pico = std::fs::read(&usdt.pico).expect("pico");
    let marca = std::fs::read(&usdt.marca).expect("marca");

    let mut f2 = Montaje::nuevo(&dir, Some(900.0));
    cartera(&f2.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
    let paso = f2.paso();
    assert!(paso.pico_creado);
    let v5 = rutas(FaseCartera::F2, &dir);
    assert_ne!((&usdt.pico, &usdt.marca), (&v5.pico, &v5.marca));
    assert!(matches!(
        drawdown::decidir_arranque_pico_con_unidad(&v5, UnidadPico::CarteraV5).carga,
        CargaPico::Leido(1_000.0)
    ));
    assert!(matches!(
        drawdown::decidir_arranque_pico(&usdt).carga,
        CargaPico::Leido(420.0)
    ));
    assert_eq!(std::fs::read(&usdt.pico).expect("pico intacto"), pico);
    assert_eq!(std::fs::read(&usdt.marca).expect("marca intacta"), marca);
    assert_ne!(
        FaseCartera::F2.archivo_diario(CUENTA),
        FaseCartera::F1.archivo_diario(CUENTA)
    );

    drawdown::guardar_marca_definicion(&v5.marca).expect("marca de otra unidad");
    let otro_arranque = arena();
    let (carga, _, _) = cartera::aplicar_pico_cartera(&otro_arranque, &v5);
    assert!(matches!(carga, CargaPico::Ilegible(_)));
    assert_eq!(std::fs::read(&usdt.pico).expect("pico intacto"), pico);
}

#[test]
fn cartera4b_flujo_no_usdt_usa_indice_de_su_instante() {
    let dir = directorio("flujo");
    let mut m = Montaje::nuevo(&dir, None);
    let mut fila = precio("BTC", 1_000.0, DENTRO_DEL_DIA);
    fila.bid_buffer = 0.10;
    fila.ask_buffer = 0.20;
    fila.bid_rate = 900.0;
    fila.ask_rate = 1_200.0;
    assert!(m.catalogo.lock().expect("catalogo").insertar(fila));
    cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
    assert!(m.paso().completa);
    let importe = -0.25;
    let fx = m.freno.fx_del_flujo("btc", importe, DENTRO_DEL_DIA);
    assert_eq!(fx.get("BTC").copied(), Some(900.0));
    assert!(m
        .freno
        .fx_del_flujo("BTC", importe, DENTRO_DEL_DIA - 1)
        .is_empty());
    let mut flujos = FlujosExternos::default();
    let flujo = FlujoExterno {
        id: 1,
        activo: "BTC",
        importe,
    };
    assert_eq!(
        flujos.registrar_con_fx(CUENTA, flujo, m.puente.era(), &fx),
        drawdown::RegistroDeFlujo::Nuevo
    );
    assert_eq!(flujos.neto_incierto(), importe * 900.0);
    assert_eq!(
        flujos.registrar_con_fx(CUENTA, flujo, m.puente.era(), &fx),
        drawdown::RegistroDeFlujo::Repetido
    );
}

#[test]
fn cartera4b_r2_h2_relevo_v5_comparte_adopcion_en_ciclo_y_cierre() {
    for primero_cierre in [false, true] {
        for con_pico in [false, true] {
            let dir = directorio("relevo_v5");
            let mut m = Montaje::nuevo(&dir, Some(900.0));
            m.puente.anunciar_cuenta(CUENTA);
            cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
            assert!(m.paso().completa);
            m.puente.anunciar_cuenta(CUENTA + 1);
            m.puente.nueva_era();
            drawdown::preparar_ambito_del_pico(&m.arena);
            m.arena.ganancia_en_stops.store(2.0, Ordering::Release);
            m.arena.perdida_en_stops.store(3.0, Ordering::Release);
            let ruta = FaseCartera::F2.rutas_pico("sucesora", |n| dir.join(n));
            let pico = 1_200.0;
            drawdown::guardar_marca_definicion_con_unidad(&ruta.marca, UnidadPico::CarteraV5)
                .expect("marca V5");
            if con_pico {
                drawdown::guardar_pico(&ruta.pico, pico).expect("pico V5");
            }
            let marca = std::fs::read(&ruta.marca).expect("bytes marca");
            *m.buzon.lock().expect("buzon") = Some(ruta.clone());
            if !primero_cierre {
                cartera::adoptar_cartera_del_relevo(
                    &m.puente,
                    &m.arena,
                    &m.buzon,
                    &m.flujos,
                    &mut m.pico,
                    restaurar_v5,
                );
            }
            let paso = m
                .freno
                .paso_final(&m.puente, &m.arena, &m.buzon, &m.flujos, &mut m.pico)
                .expect("foto del sucesor");
            assert_eq!(paso.freno.ruta_del_pico, ruta.pico);
            assert_eq!(paso.freno.pico, if con_pico { pico } else { 0.0 });
            assert!(!m.pico.pico_ilegible);
            assert_eq!(
                cartera::confirmar_pico_cartera(&mut m.pico, &paso),
                Ok(con_pico)
            );
            assert_eq!(m.arena.ganancia_en_stops.load(Ordering::Acquire), 2.0);
            assert_eq!(m.arena.perdida_en_stops.load(Ordering::Acquire), 3.0);
            assert_eq!(
                std::fs::read(&ruta.marca).expect("marca del sucesor"),
                marca
            );
            assert_eq!(ruta.pico.exists(), con_pico);
        }
    }
}

#[test]
fn cartera4b_r2_h3_pico_del_pulso_entre_turnos_y_cartera_incompleta() {
    let dir = directorio("maximo_entre_turnos");
    let mut m = Montaje::nuevo(&dir, Some(100.0));
    cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
    let inicial = m.paso();
    assert_eq!(inicial.freno.cap, 200.0);
    m.cambiar_indice(Some(1_000.0), DENTRO_DEL_DIA + 1);
    let (foto, _) = m
        .puente
        .observacion_cartera_para_telemetria(&m.catalogo.lock().expect("catalogo del pulso"))
        .expect("ticket");
    let foto = foto.expect("foto");
    assert!(foto.completa);
    assert_eq!(foto.equity, Some(1_100.0));

    m.cambiar_indice(Some(100.0), DENTRO_DEL_DIA + 2);
    let baja = m.paso();
    assert_eq!(baja.freno.cap, inicial.freno.cap);
    assert_eq!(baja.freno.pico, foto.equity.expect("maximo"));
    assert!(drawdown::freno_duro(&m.arena, baja.freno.pico, baja.freno.cap).por_capital());
    let guardado = std::fs::read(&m.pico.ruta_pico).expect("maximo persistido");

    m.cambiar_indice(None, DENTRO_DEL_DIA + 3);
    cartera(&m.puente, 2_000.0, Some(1.0), DENTRO_DEL_DIA + 3);
    let incompleta = m.paso();
    assert!(!incompleta.completa);
    assert_eq!(incompleta.freno.pico, baja.freno.pico);
    assert_eq!(
        std::fs::read(&m.pico.ruta_pico).expect("pico congelado"),
        guardado
    );
}

#[test]
fn cartera4b_r2_h4_relevo_conserva_defensa_solo_de_la_misma_cuenta() {
    let dir = directorio("techo_relevo");
    let mut m = Montaje::nuevo(&dir, Some(900.0));
    m.puente.anunciar_cuenta(CUENTA);
    cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
    let antes = m.paso();
    let bytes = std::fs::read(&m.pico.ruta_pico).expect("pico");
    m.puente.nueva_era();
    m.cambiar_indice(None, DENTRO_DEL_DIA + 1);
    let sin_tabla = m.paso();
    assert!(!sin_tabla.completa);
    assert_eq!(sin_tabla.freno.cap, antes.freno.cap);
    cartera(&m.puente, 60.0, None, DENTRO_DEL_DIA + 2);
    let perdida = m.paso();
    assert!(m.freno.incompleta());
    assert_eq!(perdida.freno.cap, 960.0);
    assert_eq!(perdida.freno.pico, antes.freno.pico);
    assert_eq!(
        std::fs::read(&m.pico.ruta_pico).expect("sin escritura"),
        bytes
    );
    m.puente.anunciar_cuenta(CUENTA + 1);
    m.puente.nueva_era();
    assert!(m.paso().freno.cap.is_nan());
}

fn cuenta_respaldo(
    modo: Option<bool>,
    total: f64,
    marca: u64,
) -> execution_engine::execution_evidence::CuentaCartera {
    use execution_engine::execution_evidence::{ActivoCartera, CuentaCartera};
    let fila = |activo: &str, saldo: f64| ActivoCartera {
        activo: activo.into(),
        wallet_balance: Some(saldo),
        unrealized_profit: Some(0.0),
        margin_balance: None,
        available_balance: None,
        margin_available: None,
        update_time: Some(marca),
    };
    CuentaCartera {
        activos: vec![fila("USDT", 60.0), fila("BTC", 1.0)],
        posiciones: Some(Vec::new()),
        available_balance: None,
        total_margin_balance: Some(total),
        margen_holgado: false,
        total_wallet_balance: None,
        multi_assets_margin: modo,
    }
}

#[tokio::test]
async fn cartera4b_r2_h5_respaldo_requiere_modo_frescura_y_ticket_del_socket() {
    use execution_engine::resincronizar_cuenta::{resincronizar_cartera_v5, Pausa};
    let dir = directorio("respaldo_certificado");
    let mut m = Montaje::nuevo(&dir, Some(900.0));
    cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
    assert_eq!(m.paso().freno.pico, 1_000.0);
    m.cambiar_indice(None, DENTRO_DEL_DIA + 1);
    cartera(&m.puente, 60.0, Some(1.0), DENTRO_DEL_DIA + 1);
    let conservadora = m.paso();
    assert_eq!(conservadora.freno.cap, 960.0);
    assert!(!conservadora.respaldo_rest);

    for (modo, total, paso, retroceso, fallo_esperado) in [
        (None, 500.0, 1, false, false),
        (Some(false), 500.0, 2, false, false),
        (Some(true), 1_100.0, 3, false, false),
        (Some(true), 500.0, 3, false, true),
        (Some(false), 10.0, 3, false, false),
        (Some(true), 500.0, 4, false, true),
        (None, 10.0, 0, false, false),
        (Some(true), 10.0, 6, true, false),
    ] {
        let marca = DENTRO_DEL_DIA + paso;
        let mut cat = catalogo(None, marca);
        let p = &m.puente;
        let ticket = p.ticket();
        let indice = async {
            if retroceso {
                p.abrir_socket(ticket.era()).expect("socket sucesor");
            }
            Err("indice no disponible".into())
        };
        let error = resincronizar_cartera_v5(
            p,
            ticket.sesion(),
            async { Ok(cuenta_respaldo(modo, total, marca)) },
            Some(indice),
            &mut cat,
            Pausa::MAXIMA,
        )
        .await
        .expect_err("falla indice");
        assert!(error.contains("assetIndex"));
        let paso = m.paso();
        assert_eq!(paso.respaldo_rest, fallo_esperado);
        assert_eq!(
            paso.freno.cap,
            if fallo_esperado {
                total
            } else {
                conservadora.freno.cap
            }
        );
        if fallo_esperado {
            let mut cat = catalogo(None, marca);
            let fallo_cuenta = resincronizar_cartera_v5(
                &m.puente,
                m.puente.ticket().sesion(),
                async { Err("transporte no disponible".into()) },
                Some(async { Ok(Vec::new()) }),
                &mut cat,
                Pausa::MAXIMA,
            )
            .await;
            assert!(fallo_cuenta.is_err());
            assert_eq!(m.paso().freno.cap, total);
        }
        assert_eq!(paso.freno.pico, conservadora.freno.pico);
        assert_eq!(
            drawdown::freno_duro(&m.arena, paso.freno.pico, paso.freno.cap).por_capital(),
            fallo_esperado
        );
    }
}

#[test]
fn cartera4b_r2_h6_replay_v5_persistido_sin_fx_y_contradiccion_nativa() {
    let dir = directorio("replay_diario");
    let ruta = dir.join(FaseCartera::F2.archivo_diario(CUENTA));
    let mut guarda = diaria::GuardaDiaria::recuperar_con_unidad(
        CUENTA,
        &ruta,
        DENTRO_DEL_DIA - 1,
        UnidadPico::CarteraV5,
    );
    guarda.publicar_evidencia(vec![(0.0, 0.0)]);
    guarda.observar(DENTRO_DEL_DIA - 1, 1_000.0, 1_000.0, DRAWDOWN);
    assert!(matches!(
        guarda.observar(DENTRO_DEL_DIA + 1, 1_000.0, 1_000.0, DRAWDOWN),
        Transicion::DiaAbierto(_)
    ));
    let flujo = FlujoExterno {
        id: 3,
        activo: "BTC",
        importe: -0.25,
    };
    let mut fx = drawdown::FxPorActivo::new();
    fx.insert("BTC".into(), 900.0);
    let marca = DENTRO_DEL_DIA + 1;
    assert_eq!(guarda.registrar_flujo_con_fx(marca, flujo, &fx), Ok(()));
    let estado = guarda.estado.as_ref().expect("ledger V5");
    diaria::guardar_estado_con_unidad(&ruta, estado, UnidadPico::CarteraV5).expect("escritura V5");
    let neto = estado.flujo_neto();
    let vacio = drawdown::FxPorActivo::new();
    let mut recuperada =
        diaria::GuardaDiaria::recuperar_con_unidad(CUENTA, &ruta, marca, UnidadPico::CarteraV5);
    assert_eq!(
        recuperada.registrar_flujo_con_fx(marca, flujo, &vacio),
        Ok(())
    );
    let estado = recuperada.estado.as_ref().expect("ledger recuperado");
    assert_eq!(estado.flujo_neto(), neto);
    assert_eq!(estado.nd, None);
    let texto = estado.serializar_con_unidad(UnidadPico::CarteraV5);
    let anterior: String = texto
        .lines()
        .map(|linea| {
            if linea.starts_with("flujo=") {
                let (id, campos) = linea.split_once(':').expect("flujo V5");
                let (valor, _) = campos.split_once(':').expect("valor V5");
                format!("{id}:{valor}\n")
            } else {
                format!("{linea}\n")
            }
        })
        .collect();
    let estado_r1 = diaria::EstadoDiario::deserializar_con_unidad(&anterior, UnidadPico::CarteraV5)
        .expect("lee filas V5 de r1");
    assert_eq!(estado_r1.flujo_neto(), neto);
    let distinto = FlujoExterno {
        importe: -0.5,
        ..flujo
    };
    assert_eq!(
        recuperada.registrar_flujo_con_fx(marca, distinto, &vacio),
        Err(diaria::CausaNd::FlujoContradictorio)
    );
}

#[test]
fn cartera4b_r2_h7_flujo_tardio_corrige_intervalo_y_no_cruza_el_relevo() {
    let dir = directorio("atribucion");
    let mut m = Montaje::nuevo(&dir, Some(900.0));
    m.puente.anunciar_cuenta(CUENTA);
    let t0 = DENTRO_DEL_DIA;
    cartera(&m.puente, 100.0, Some(1.0), t0);
    m.paso();
    cartera(&m.puente, 60.0, Some(1.0), t0 + 2);
    assert!(m.paso().desglose.expect("pendiente").pnl_trading.is_nan());
    cartera(&m.puente, 50.0, Some(1.0), t0 + 4);
    assert!(m.paso().desglose.expect("pendientes").pnl_trading.is_nan());
    let era = m.puente.era();
    let retiro = [("USDT", -40.0, t0 + 1, 3)];
    for _ in 0..2 {
        assert_eq!(
            m.puente
                .con_flujos_cartera_v5_de_era(era, retiro, Some((t0, t0 + 4)), || ()),
            Some(())
        );
    }
    let reconciliado = m.paso().desglose.expect("atribucion conciliada");
    assert_eq!(reconciliado.flujo_externo, -40.0);
    assert_eq!(reconciliado.pnl_trading, -10.0);
    m.puente.anunciar_cuenta(CUENTA + 1);
    m.puente.nueva_era();
    assert_eq!(
        m.puente
            .con_flujos_cartera_v5_de_era(era, retiro, Some((t0, t0 + 4)), || ()),
        None
    );
}

#[test]
fn cartera4b_r2_h8_cierre_local_no_espera_si_catalogo_o_plano_estan_ocupados() {
    let dir = directorio("cierre_acotado");
    let mut m = Montaje::nuevo(&dir, Some(900.0));
    cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
    assert!(m.paso().completa);
    let sesion = Arc::new(Mutex::new(m.puente.ticket().sesion()));
    let normal = Arc::clone(&sesion);
    let cierre = Arc::clone(&sesion);
    m.puente
        .vincular_testigo_de_sesion(move || *normal.lock().expect("testigo fixture"));
    m.puente
        .vincular_testigo_cierre_v5(move || cierre.try_lock().ok().map(|s| *s));
    m.puente.retirar_observadores_cartera_v5();
    {
        let _sesion_ocupada = sesion.lock().expect("sesion detenida");
        let error = m
            .freno
            .paso_final(&m.puente, &m.arena, &m.buzon, &m.flujos, &mut m.pico)
            .err();
        assert_eq!(error, Some("CARTERA_CIERRE_PUENTE_NO_DISPONIBLE"));
    }
    let bytes = std::fs::read(&m.pico.ruta_pico).expect("pico inicial");
    {
        let _ocupado = m.catalogo.lock().expect("escritor detenido");
        assert!(m.freno.incompleta());
        let error = m
            .freno
            .paso_final(&m.puente, &m.arena, &m.buzon, &m.flujos, &mut m.pico)
            .err();
        assert_eq!(error, Some("CARTERA_CIERRE_CATALOGO_OCUPADO"));
    }
    {
        let _ocupado = m
            .arena
            .plano_freno_escritor
            .lock()
            .expect("escritor detenido");
        let error = m
            .freno
            .paso_final(&m.puente, &m.arena, &m.buzon, &m.flujos, &mut m.pico)
            .err();
        assert_eq!(error, Some("CARTERA_CIERRE_PLANO_OCUPADO"));
    }
    assert_eq!(
        std::fs::read(&m.pico.ruta_pico).expect("pico sin cambios"),
        bytes
    );
    let completa = m
        .freno
        .paso_final(&m.puente, &m.arena, &m.buzon, &m.flujos, &mut m.pico)
        .expect("cierre completo");
    assert!(completa.completa);
    assert_eq!(
        cartera::confirmar_pico_cartera(&mut m.pico, &completa),
        Ok(true)
    );
    m.cambiar_indice(None, DENTRO_DEL_DIA + 1);
    let incompleta = m
        .freno
        .paso_final(&m.puente, &m.arena, &m.buzon, &m.flujos, &mut m.pico)
        .expect("cierre incompleto");
    assert!(!incompleta.completa);
    assert_eq!(
        cartera::confirmar_pico_cartera(&mut m.pico, &incompleta),
        Ok(true)
    );
}

#[test]
fn cartera4b_r2_h9_defensa_diaria_no_abre_el_dia_pero_si_enclava_dia_acreditado() {
    use diaria::FuenteEquityDiaria::{Completa, Defensiva, RespaldoRest};
    let dir = directorio("ancla_acreditada");
    let ruta = dir.join(FaseCartera::F2.archivo_diario(CUENTA));
    let nueva = || {
        let mut g = diaria::GuardaDiaria::recuperar_con_unidad(
            CUENTA,
            &ruta,
            DENTRO_DEL_DIA - 1,
            UnidadPico::CarteraV5,
        );
        g.publicar_evidencia(vec![(0.0, 0.0)]);
        g
    };
    for (antes, despues) in [
        (RespaldoRest, RespaldoRest),
        (Completa, Defensiva),
        (Defensiva, Completa),
    ] {
        let mut g = nueva();
        g.observar_con_fuente(DENTRO_DEL_DIA - 1, 900.0, 1_000.0, DRAWDOWN, antes);
        assert!(matches!(
            g.observar_con_fuente(DENTRO_DEL_DIA + 1, 850.0, 1_000.0, DRAWDOWN, despues),
            Transicion::SinAncla(_)
        ));
        g.observar_con_fuente(DENTRO_DEL_DIA + 2, 1_000.0, 1_000.0, DRAWDOWN, Completa);
        assert!(g.estado.is_none());
        assert!(matches!(
            g.permite_apertura(DENTRO_DEL_DIA + 2, 1_000.0),
            diaria::DecisionDiaria::DayEquityNd(_)
        ));
    }
    let mut g = nueva();
    g.observar_con_fuente(DENTRO_DEL_DIA - 1, 1_000.0, 1_000.0, DRAWDOWN, Completa);
    assert!(matches!(
        g.observar_con_fuente(DENTRO_DEL_DIA + 1, 1_000.0, 1_000.0, DRAWDOWN, Completa),
        Transicion::DiaAbierto(_)
    ));
    assert!(matches!(
        g.observar_con_fuente(DENTRO_DEL_DIA + 2, 500.0, 1_000.0, DRAWDOWN, RespaldoRest),
        Transicion::Bloqueado
    ));
    assert_eq!(g.estado.expect("ancla").e0, 1_000.0);
}

#[tokio::test]
async fn cartera4b_r3_respuesta_obsoleta_no_reactiva_respaldo_ni_completa_cartera() {
    use execution_engine::resincronizar_cuenta::{resincronizar_cartera_v5, Pausa};
    for demora_en_indice in [false, true] {
        let dir = directorio("orden_rest");
        let mut m = Montaje::nuevo(&dir, Some(900.0));
        cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
        let inicial = m.paso();
        m.cambiar_indice(None, DENTRO_DEL_DIA + 1);
        let p = &m.puente;
        let sesion = p.ticket().sesion();
        let (peticion_tx, peticion_rx) = tokio::sync::oneshot::channel();
        let (liberar_tx, liberar_rx) = tokio::sync::oneshot::channel();
        let demora = Some((peticion_tx, liberar_rx));
        let (demora_cuenta, demora_indice) = if demora_en_indice {
            (None, demora)
        } else {
            (demora, None)
        };
        let mut catalogo_anterior = catalogo(None, DENTRO_DEL_DIA + 1);
        let cuenta_anterior = async move {
            if let Some((aviso, espera)) = demora_cuenta {
                aviso.send(()).unwrap();
                espera.await.unwrap();
            }
            Ok(cuenta_respaldo(Some(true), 25.0, DENTRO_DEL_DIA + 1))
        };
        // Una lectura completa tardia tampoco suelta los vetos.
        let indice_anterior = async move {
            if let Some((aviso, espera)) = demora_indice {
                aviso.send(()).unwrap();
                espera.await.unwrap();
            }
            Ok(vec![precio("BTC", 100.0, DENTRO_DEL_DIA + 2)])
        };
        let anterior = resincronizar_cartera_v5(
            p,
            sesion,
            cuenta_anterior,
            Some(indice_anterior),
            &mut catalogo_anterior,
            Pausa::MAXIMA,
        );
        let reciente = async {
            peticion_rx.await.unwrap();
            let mut cat = catalogo(None, DENTRO_DEL_DIA + 1);
            let invalidacion = resincronizar_cartera_v5(
                p,
                sesion,
                async { Ok(cuenta_respaldo(None, 10.0, 0)) },
                Some(async { Err("indice incompleto".into()) }),
                &mut cat,
                Pausa::MAXIMA,
            )
            .await;
            assert!(invalidacion.unwrap_err().contains("assetIndex"));
            liberar_tx.send(()).unwrap();
        };
        let (resultado, ()) = tokio::join!(anterior, reciente);
        assert!(resultado.unwrap_err().contains("lectura cartera rechazada"));
        let posterior = m.paso();
        assert!(!posterior.completa && !posterior.respaldo_rest);
        assert!(m.freno.incompleta());
        assert_eq!(posterior.freno.pico, inicial.freno.pico);
    }
}

#[tokio::test]
async fn cartera4b_r3_respaldo_usa_fx_rest_fresco_sin_btc_y_preserva_veto_y_ruina() {
    use execution_engine::resincronizar_cuenta::{resincronizar_cartera_v5, Pausa};
    let dir = directorio("fx_rest_parcial");
    let mut m = Montaje::nuevo(&dir, Some(900.0));
    cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
    let inicial = m.paso();
    let marca = DENTRO_DEL_DIA + 1;
    m.cambiar_indice(None, DENTRO_DEL_DIA);
    let mut obsoleto = precio("USDT", 1.0, marca);
    obsoleto.recibido_mono = Instant::now()
        .checked_sub(CatalogoColateral::ventana_frescura_ws(0.0) * 2)
        .expect("reloj del fixture");
    {
        let mut cat = m.catalogo.lock().unwrap();
        assert!(cat.insertar(obsoleto));
    }
    let mut cat = m.catalogo.lock().unwrap().clone();
    let p = &m.puente;
    let sesion = p.ticket().sesion();
    let fx = 2.0;
    let total_usd = 500.0;
    let error = resincronizar_cartera_v5(
        p,
        sesion,
        async { Ok(cuenta_respaldo(Some(true), total_usd, marca)) },
        Some(async {
            let mut usdt = precio("USDT", fx, marca + 1);
            usdt.origen = OrigenPrecio::Rest;
            Ok(vec![usdt])
        }),
        &mut cat,
        Pausa::MAXIMA,
    )
    .await
    .expect_err("sin precio BTC fresco");
    assert!(error.contains("assetIndex"));
    let sin_fundir = m.paso();
    assert!(!sin_fundir.completa && !sin_fundir.respaldo_rest);
    // La fila REST supera la marca anterior. BTC sigue ausente y el modo
    // operativo permanece INCOMPLETA, aunque el respaldo reduce su cota.
    m.freno.fundir_catalogo_rest(&cat);
    let paso = m.paso();
    assert!(!paso.completa && paso.respaldo_rest);
    assert!(m.freno.incompleta());
    assert_eq!(paso.freno.cap, total_usd / fx);
    let ejecutor = OrderExecutor::new(String::new(), "offline-respaldo".into(), true);
    let sesion_oms = OmsSession::new(
        Arc::new(arc_swap::ArcSwap::from_pointee(ejecutor)),
        Arc::new(AtomicBool::new(false)),
    );
    assert!(sesion_oms.vincular_freno_cartera(Arc::clone(&m.freno)));
    assert!(sesion_oms
        .entrega_vigente(&sesion_oms.snapshot_token(), &m.arena, None)
        .expect_err("el respaldo no habilita entradas")
        .contains("CARTERA_INCOMPLETA"));
    assert_eq!(paso.freno.pico, inicial.freno.pico);
    assert!(drawdown::freno_duro(&m.arena, paso.freno.pico, paso.freno.cap).por_capital());

    let ruina = resincronizar_cartera_v5(
        &m.puente,
        sesion,
        async { Ok(cuenta_respaldo(Some(true), -total_usd, marca)) },
        Some(async { Err("sin BTCUSD".into()) }),
        &mut cat,
        Pausa::MAXIMA,
    )
    .await;
    assert!(ruina.is_err());
    let paso = m.paso();
    assert!(paso.respaldo_rest && paso.freno.cap <= 0.0 && m.freno.incompleta());
}

#[test]
fn cartera4b_r3_picos_de_mercado_y_cuenta_sobreviven_incompleta_y_reinicio() {
    use execution_engine::puente_cuenta::EventoCartera;
    for (desde_mercado, al_cerrar) in [(true, false), (false, true)] {
        let dir = directorio("pico_ws");
        let mut m = Montaje::nuevo(&dir, Some(100.0));
        cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
        assert_eq!(m.paso().freno.pico, 200.0);
        let marca = DENTRO_DEL_DIA + 1;
        if desde_mercado {
            let frame = format!(
                r#"{{"data":[{{"e":"assetIndexUpdate","E":{marca},"s":"BTCUSD","i":1000,"b":0,"a":0,"B":1000,"A":1000}}]}}"#
            );
            m.freno
                .aplicar_indice_de_mercado(frame.as_bytes(), Instant::now());
            m.cambiar_indice(None, marca + 1);
        } else {
            let actualizar = |saldo, tiempo_ms| {
                let evento = EventoCartera {
                    tiempo_ms: Some(tiempo_ms),
                    activos: vec![(
                        "USDT".into(),
                        FilaSaldoActivo {
                            wallet_balance: Some(saldo),
                            ..Default::default()
                        },
                    )],
                    posiciones: Vec::new(),
                };
                m.puente
                    .observar_cartera_stream(m.puente.era(), m.puente.socket(), &evento)
                    .unwrap();
            };
            actualizar(1_000.0, marca);
            actualizar(100.0, marca + 1);
            m.puente.perdida_socket(m.puente.era()).unwrap();
        }
        assert_eq!(m.pico.pico_guardado, 200.0);
        let paso = if al_cerrar {
            m.puente.retirar_observadores_cartera_v5();
            m.freno
                .paso_final(&m.puente, &m.arena, &m.buzon, &m.flujos, &mut m.pico)
                .expect("lectura final incompleta")
        } else {
            m.paso()
        };
        assert!(!paso.completa && paso.pico_acreditado);
        assert_eq!(paso.freno.pico, 1_100.0);
        assert_eq!(
            cartera::confirmar_pico_cartera(&mut m.pico, &paso),
            Ok(true)
        );
        let restaurada = Montaje::nuevo(&dir, None);
        assert_eq!(restaurada.pico.pico_guardado, paso.freno.pico);
        assert!(drawdown::marca_vigente_con_unidad(
            &restaurada.pico.ruta_marca,
            UnidadPico::CarteraV5
        ));
    }
}

#[test]
fn cartera4b_r3_cierre_reintenta_contencion_transitoria_y_agota_el_remanente() {
    use std::{sync::mpsc, time::Duration};
    let dir = directorio("reintento_cierre");
    let mut m = Montaje::nuevo(&dir, Some(900.0));
    cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
    assert!(m.paso().completa);
    let catalogo = Arc::clone(&m.catalogo);
    let plazo = Duration::from_secs(2);
    std::thread::scope(|scope| {
        let (ocupado_tx, ocupado_rx) = mpsc::channel();
        let (intentar_tx, intentar_rx) = mpsc::channel();
        scope.spawn(move || {
            let _retenido = catalogo.lock().unwrap();
            ocupado_tx.send(()).unwrap();
            intentar_rx.recv_timeout(plazo).unwrap();
            std::thread::sleep(Duration::from_millis(20));
        });
        ocupado_rx.recv_timeout(plazo).unwrap();
        let error = m
            .freno
            .paso_final_con_plazo(
                &m.puente,
                &m.arena,
                &m.buzon,
                &m.flujos,
                &mut m.pico,
                Duration::ZERO,
            )
            .err();
        assert_eq!(error, Some("CARTERA_CIERRE_CATALOGO_OCUPADO"));
        intentar_tx.send(()).unwrap();
        let paso = m
            .freno
            .paso_final_con_plazo(&m.puente, &m.arena, &m.buzon, &m.flujos, &mut m.pico, plazo)
            .expect("catalogo liberado dentro del plazo");
        assert_eq!(
            cartera::confirmar_pico_cartera(&mut m.pico, &paso),
            Ok(true)
        );
    });
    let nueva_ruta = rutas(FaseCartera::F2, &dir);
    *m.buzon.lock().unwrap() = Some(nueva_ruta);
    let flujos_retenidos = m.flujos.lock().unwrap();
    let error = m
        .freno
        .paso_final_con_plazo(
            &m.puente,
            &m.arena,
            &m.buzon,
            &m.flujos,
            &mut m.pico,
            Duration::from_millis(20),
        )
        .err();
    assert_eq!(error, Some("CARTERA_CIERRE_FLUJOS_OCUPADOS"));
    assert!(m.buzon.lock().unwrap().is_some());
    drop(flujos_retenidos);
    let buzon_retenido = m.buzon.lock().unwrap();
    let error = m
        .freno
        .paso_final_con_plazo(
            &m.puente,
            &m.arena,
            &m.buzon,
            &m.flujos,
            &mut m.pico,
            Duration::ZERO,
        )
        .err();
    assert_eq!(error, Some("CARTERA_CIERRE_BUZON_OCUPADO"));
    assert!(buzon_retenido.is_some());
}

#[test]
fn cartera4b_r4_el_maximo_ws_sobrevive_a_la_contencion_y_al_retroceso() {
    use execution_engine::puente_cuenta::EventoCartera;
    use std::{
        sync::{mpsc, Barrier},
        time::Duration,
    };

    for desde_mercado in [false, true] {
        let dir = directorio("pico_ws_contencion");
        let mut m = Montaje::nuevo(&dir, Some(100.0));
        cartera(&m.puente, 100.0, Some(1.0), DENTRO_DEL_DIA);
        assert_eq!(m.paso().freno.pico, 200.0);
        let era = m.puente.era();
        let socket = m.puente.socket();
        let marca = DENTRO_DEL_DIA + 1;
        let emitir = |valor, marca| {
            if desde_mercado {
                let frame = format!(
                    r#"{{"data":[{{"e":"assetIndexUpdate","E":{marca},"s":"BTCUSD","i":{valor},"b":0,"a":0,"B":{valor},"A":{valor}}}]}}"#
                );
                m.freno
                    .aplicar_indice_de_mercado(frame.as_bytes(), Instant::now());
            } else {
                let evento = EventoCartera {
                    tiempo_ms: Some(marca),
                    activos: vec![(
                        "USDT".into(),
                        FilaSaldoActivo {
                            wallet_balance: Some(valor),
                            ..Default::default()
                        },
                    )],
                    posiciones: Vec::new(),
                };
                m.puente
                    .observar_cartera_stream(era, socket, &evento)
                    .unwrap();
            }
        };

        let listo = Barrier::new(2);
        std::thread::scope(|scope| {
            let (terminado, respuesta) = mpsc::channel();
            let listo_alto = &listo;
            let emitir_alto = &emitir;
            let alto = scope.spawn(move || {
                listo_alto.wait();
                emitir_alto(1_000.0, marca);
                terminado.send(()).unwrap();
            });
            let durante_contencion = || {
                listo.wait();
                // El timeout permite soltar el candado aunque el productor espere.
                let _ = respuesta.recv_timeout(Duration::from_millis(50));
            };
            if desde_mercado {
                m.puente.relevar_sesion(|| {
                    durante_contencion();
                    ((), None)
                });
            } else {
                let _retenido = m.catalogo.lock().unwrap();
                durante_contencion();
            }
            alto.join().unwrap();
        });

        emitir(100.0, marca + 1);
        let paso = m.paso();
        assert!(paso.completa && paso.pico_acreditado);
        assert_eq!(paso.freno.cap, 200.0);
        assert_eq!(paso.freno.pico, 1_100.0, "mercado={desde_mercado}");
    }
}

#[test]
fn cartera4b_r3_fuente_diaria_llega_al_persistidor_sin_doble_publicacion() {
    use diaria::FuenteEquityDiaria::{Completa, Defensiva, RespaldoRest};
    use quantum_engine::host_oms::{paso_diario_cartera_del_inmune, paso_diario_del_inmune};
    static HORA: AtomicU64 = AtomicU64::new(DENTRO_DEL_DIA);
    fn ahora() -> u64 {
        HORA.load(Ordering::SeqCst)
    }

    for fuente in [Defensiva, RespaldoRest, Completa] {
        let dir = directorio("productor_diario");
        let ruta = dir.join(FaseCartera::F2.archivo_diario(CUENTA));
        HORA.store(DENTRO_DEL_DIA - 1, Ordering::SeqCst);
        let diario = Arc::new(GuardaDiariaHost::recuperar_cartera(
            CUENTA,
            ruta.clone(),
            ahora,
        ));
        diario.publicar_evidencia(vec![(0.0, 0.0)]);
        assert!(diario.iniciar_persistidor(Box::new(|_| {})));
        let mut productor = diario.productor();
        assert!(paso_diario_cartera_del_inmune(
            &mut productor,
            1_000.0,
            1_000.0,
            DRAWDOWN,
            Completa
        ));

        HORA.store(DENTRO_DEL_DIA + 1, Ordering::SeqCst);
        assert!(paso_diario_cartera_del_inmune(
            &mut productor,
            1_000.0,
            1_000.0,
            DRAWDOWN,
            fuente
        ));
        let reservado = productor.take();
        assert!(!paso_diario_del_inmune(
            &mut productor,
            1_000.0,
            1_000.0,
            DRAWDOWN
        ));
        productor = reservado;
        HORA.store(DENTRO_DEL_DIA + 2, Ordering::SeqCst);
        assert!(paso_diario_cartera_del_inmune(
            &mut productor,
            500.0,
            1_000.0,
            DRAWDOWN,
            RespaldoRest
        ));
        drop(productor);
        diario
            .cerrar_limpio(std::time::Duration::from_millis(
                quantum_engine::host_oms::PLAZO_CIERRE_DIARIO_MS,
            ))
            .expect("persistidor drenado");
        let estado = diaria::cargar_estado_con_unidad(
            &ruta,
            CUENTA,
            diaria::dia_utc(DENTRO_DEL_DIA),
            UnidadPico::CarteraV5,
        )
        .unwrap();
        if fuente == Completa {
            let estado = estado.expect("dia acreditado");
            assert_eq!(estado.e0, 1_000.0);
            assert!(estado.bloqueado);
        } else {
            assert!(estado.is_none());
        }
    }
}
