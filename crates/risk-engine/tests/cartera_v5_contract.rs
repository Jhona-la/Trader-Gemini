use risk_engine::drawdown::{
    self, ArranquePico, CargaPico, FlujoExterno, FlujosExternos, FxPorActivo, OrigenDeLaCaida,
    RegistroDeFlujo, RutasPico, UnidadPico,
};
use risk_engine::freno_estrategia::FrenoEstrategia;
use risk_engine::perdida_diaria::{
    self, CausaNd, DecisionDiaria, EstadoDiario, GuardaDiaria, Transicion, MS_POR_DIA_UTC,
};
use risk_engine::ruin::CONSERVATIVE_Q;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const CUENTA: u64 = 7;
const ESPACIO: &str = "prueba_cartera4a";
const V5: UnidadPico = UnidadPico::CarteraV5;
const V4J: UnidadPico = UnidadPico::UsdtV4J;
const EQUITY: f64 = 100.0;
const GMDD: f64 = 0.5;
const RETIRO: FlujoExterno<'_> = FlujoExterno {
    id: 11,
    activo: "bnb",
    importe: -2.0,
};

fn dir_temporal() -> io::Result<PathBuf> {
    static SECUENCIA: AtomicU64 = AtomicU64::new(0);
    loop {
        let n = SECUENCIA.fetch_add(1, Ordering::Relaxed);
        let ruta = std::env::temp_dir().join(format!("tg_cartera4a_{}_{n}", std::process::id()));
        match std::fs::create_dir(&ruta) {
            Ok(()) => return Ok(ruta),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
}

fn rutas_cartera(raiz: &Path) -> RutasPico {
    RutasPico::del_espacio_con_unidad(ESPACIO, V5, |n| raiz.join(n))
}

fn fx_bnb() -> FxPorActivo {
    FxPorActivo::from([("BNB".to_owned(), 2.5)])
}

#[test]
fn cartera_v5_rutas_y_marca() -> io::Result<()> {
    let dir = dir_temporal()?;
    let rutas = rutas_cartera(&dir);
    assert_eq!(
        rutas.pico,
        dir.join("pico_capital_prueba_cartera4a_cartera.txt")
    );
    assert_eq!(
        rutas.marca,
        dir.join("pico_capital_prueba_cartera4a_cartera.definicion")
    );

    drawdown::guardar_pico(&rutas.pico, EQUITY)?;
    drawdown::guardar_marca_definicion_con_unidad(&rutas.marca, V5)?;
    assert_eq!(
        std::fs::read_to_string(&rutas.marca)?,
        "capital = EQUITY_CARTERA conservadora del puente (assetIndex bidRate/askRate); pico de esa magnitud (CARTERA V5)\n"
    );
    assert!(drawdown::marca_vigente_con_unidad(&rutas.marca, V5));
    assert!(matches!(
        drawdown::decidir_arranque_pico(&rutas).carga,
        CargaPico::Ilegible(_)
    ));
    assert_eq!(
        drawdown::decidir_arranque_pico_con_unidad(&rutas, V5).carga,
        CargaPico::Leido(EQUITY)
    );
    Ok(())
}

#[test]
fn cartera_v5_ausente_sin_rearmar_stops() -> io::Result<()> {
    let rutas = rutas_cartera(&dir_temporal()?);
    assert_eq!(
        drawdown::decidir_arranque_pico_con_unidad(&rutas, V5),
        ArranquePico {
            carga: CargaPico::Ausente,
            rearmar_stops: false,
            avisos: Vec::new()
        }
    );
    drawdown::guardar_marca_definicion(&rutas.marca)?;
    assert!(!drawdown::decidir_arranque_pico_con_unidad(&rutas, V5).rearmar_stops);
    Ok(())
}

#[test]
fn cartera_v5_cifra_sin_marca_ilegible() -> io::Result<()> {
    let rutas = rutas_cartera(&dir_temporal()?);
    drawdown::guardar_pico(&rutas.pico, EQUITY)?;
    for marca in [None, Some(drawdown::MARCA_DEFINICION)] {
        if let Some(marca) = marca {
            std::fs::write(&rutas.marca, marca)?;
        }
        let arranque = drawdown::decidir_arranque_pico_con_unidad(&rutas, V5);
        assert!(matches!(arranque.carga, CargaPico::Ilegible(_)));
        assert!(!arranque.rearmar_stops);
    }
    Ok(())
}

#[test]
fn cartera_v5_usdt_es_ajeno() -> io::Result<()> {
    let dir = dir_temporal()?;
    let usdt = RutasPico::del_espacio(ESPACIO, |n| dir.join(n));
    drawdown::guardar_pico(&usdt.pico, EQUITY)?;
    drawdown::guardar_marca_definicion(&usdt.marca)?;
    let cartera = rutas_cartera(&dir);
    let arranque = drawdown::decidir_arranque_pico_con_unidad(&cartera, V5);
    assert!(cartera.ajenos.contains(&usdt.pico));
    assert_eq!(arranque.carga, CargaPico::Ausente);
    assert!(!arranque.rearmar_stops);
    let aviso = arranque.avisos.join("\n");
    assert_eq!(arranque.avisos.len(), 1);
    assert_eq!(
        aviso
            .matches("pico_capital_prueba_cartera4a_usdt.txt")
            .count(),
        1
    );
    assert_eq!(drawdown::leer_pico(&usdt.pico), CargaPico::Leido(EQUITY));
    assert!(drawdown::marca_vigente(&usdt.marca));
    assert!(!cartera.pico.exists() && !cartera.marca.exists());
    Ok(())
}

#[test]
fn flujo_no_usdt_valorado_con_fx() {
    let mut flujos = FlujosExternos::default();
    let fx = fx_bnb();
    assert_eq!(
        flujos.registrar_con_fx(CUENTA, RETIRO, 1, &fx),
        RegistroDeFlujo::Nuevo
    );
    assert_eq!(
        flujos.registrar_con_fx(CUENTA, RETIRO, 2, &fx),
        RegistroDeFlujo::Repetido
    );
    assert_eq!(flujos.cantidad(), 1);
    assert_eq!(flujos.neto_incierto(), -5.0);
    assert_eq!(flujos.origen_de_la_caida(), OrigenDeLaCaida::FlujoIncierto);

    let mut depositos = FlujosExternos::default();
    let deposito = FlujoExterno {
        importe: -RETIRO.importe,
        ..RETIRO
    };
    assert_eq!(
        depositos.registrar_con_fx(CUENTA, deposito, 1, &fx),
        RegistroDeFlujo::Nuevo
    );
    assert_eq!(depositos.neto_incierto(), 5.0);
    assert_eq!(depositos.origen_de_la_caida(), OrigenDeLaCaida::Patrimonio);
}

#[test]
fn flujo_no_usdt_sin_fx_queda_incierto() {
    let deposito = FlujoExterno {
        importe: -RETIRO.importe,
        ..RETIRO
    };
    for fx in [
        FxPorActivo::new(),
        FxPorActivo::from([("BNB".to_owned(), f64::NAN)]),
        FxPorActivo::from([("BNB".to_owned(), f64::INFINITY)]),
        FxPorActivo::from([("BNB".to_owned(), f64::NEG_INFINITY)]),
        FxPorActivo::from([("BNB".to_owned(), 0.0)]),
        FxPorActivo::from([("BNB".to_owned(), -2.5)]),
    ] {
        let mut flujos = FlujosExternos::default();
        assert_eq!(
            flujos.registrar_con_fx(CUENTA, deposito, 1, &fx),
            RegistroDeFlujo::OtroActivo
        );
        assert_eq!(flujos.neto_incierto(), 0.0);
        assert_eq!(flujos.origen_de_la_caida(), OrigenDeLaCaida::FlujoIncierto);
    }

    let desborde = FlujoExterno {
        id: 13,
        activo: "BNB",
        importe: f64::MAX,
    };
    let mut flujos = FlujosExternos::default();
    assert_eq!(
        flujos.registrar_con_fx(CUENTA, desborde, 1, &fx_bnb()),
        RegistroDeFlujo::OtroActivo
    );
    assert_eq!(flujos.neto_incierto(), 0.0);
    assert_eq!(flujos.origen_de_la_caida(), OrigenDeLaCaida::FlujoIncierto);

    let sin_id = FlujoExterno { id: 0, ..RETIRO };
    let mut flujos = FlujosExternos::default();
    assert_eq!(
        flujos.registrar_con_fx(CUENTA, sin_id, 1, &fx_bnb()),
        RegistroDeFlujo::SinIdentidad
    );
    assert_eq!(
        flujos.registrar_con_fx(CUENTA, sin_id, 2, &fx_bnb()),
        RegistroDeFlujo::SinIdentidad
    );
    assert_eq!(flujos.sin_identidad(), 2);
    assert_eq!(flujos.neto_incierto(), 0.0);
    assert_eq!(flujos.origen_de_la_caida(), OrigenDeLaCaida::FlujoIncierto);
}

#[test]
fn perdida_diaria_cartera_con_flujo_no_usdt() -> io::Result<()> {
    let ruta = dir_temporal()?.join("perdida_diaria_cartera.txt");
    let corte = MS_POR_DIA_UTC;
    let mut guarda = GuardaDiaria::recuperar_con_unidad(CUENTA, &ruta, corte - 1, V5);
    guarda.publicar_evidencia(vec![(0.0, 0.0)]);
    assert_eq!(
        guarda.observar(corte - 1, EQUITY, EQUITY, GMDD),
        Transicion::SinAncla(CausaNd::SinAncla)
    );
    assert!(matches!(
        guarda.observar(corte, EQUITY, EQUITY, GMDD),
        Transicion::DiaAbierto(_)
    ));

    let fx = fx_bnb();
    assert_eq!(guarda.registrar_flujo_con_fx(corte, RETIRO, &fx), Ok(()));
    assert_eq!(
        guarda.estado.as_ref().map(EstadoDiario::flujo_neto),
        Some(0.0)
    );
    assert_eq!(
        guarda.registrar_flujo_con_fx(corte + 1, RETIRO, &fx),
        Ok(())
    );
    assert_eq!(
        guarda.registrar_flujo_con_fx(corte + 1, RETIRO, &fx),
        Ok(())
    );
    let estado = guarda.estado.as_ref().expect("ancla de cartera");
    assert_eq!(estado.flujo_neto(), -5.0);
    assert_eq!(estado.perdida(95.0), Some(0.0));
    assert_eq!(estado.perdida(94.0), Some(1.0));
    assert_eq!(
        guarda.permite_apertura(corte + 1, 95.0),
        DecisionDiaria::Permitida
    );

    let deposito = FlujoExterno {
        id: 12,
        importe: 2.0,
        ..RETIRO
    };
    for fx_malo in [
        FxPorActivo::new(),
        FxPorActivo::from([("BNB".to_owned(), f64::NAN)]),
        FxPorActivo::from([("BNB".to_owned(), f64::INFINITY)]),
        FxPorActivo::from([("BNB".to_owned(), 0.0)]),
        FxPorActivo::from([("BNB".to_owned(), -2.5)]),
    ] {
        let mut g = guarda.clone();
        assert_eq!(
            g.registrar_flujo_con_fx(corte + 2, deposito, &fx_malo),
            Err(CausaNd::FlujoOtroActivo)
        );
        assert_eq!(
            g.permite_apertura(corte + 2, 95.0),
            DecisionDiaria::DayEquityNd(CausaNd::FlujoOtroActivo)
        );
    }
    let mut g_desborde = guarda.clone();
    assert_eq!(
        g_desborde.registrar_flujo_con_fx(
            corte + 2,
            FlujoExterno {
                id: 13,
                importe: f64::MAX,
                ..RETIRO
            },
            &fx
        ),
        Err(CausaNd::FlujoInvalido)
    );
    assert_eq!(
        g_desborde.permite_apertura(corte + 2, 95.0),
        DecisionDiaria::DayEquityNd(CausaNd::FlujoInvalido)
    );
    let mut g_contra = guarda;
    assert_eq!(
        g_contra.registrar_flujo_con_fx(
            corte + 2,
            RETIRO,
            &FxPorActivo::from([("BNB".to_owned(), 3.0)])
        ),
        Err(CausaNd::FlujoContradictorio)
    );
    assert_eq!(
        g_contra.permite_apertura(corte + 2, 95.0),
        DecisionDiaria::DayEquityNd(CausaNd::FlujoContradictorio)
    );
    Ok(())
}

#[test]
fn perdida_diaria_cartera_aisla_el_estado_en_disco() -> io::Result<()> {
    let dir = dir_temporal()?;
    let ruta_v4j = dir.join("diaria_usdt.txt");
    let ruta_v5 = dir.join("diaria_cartera.txt");
    let corte = MS_POR_DIA_UTC;
    let dia = perdida_diaria::dia_utc(corte);
    let (estado, _) = EstadoDiario::abrir(CUENTA, dia, EQUITY, EQUITY, CONSERVATIVE_Q, GMDD)
        .expect("ancla de prueba");
    perdida_diaria::guardar_estado(&ruta_v4j, &estado)?;
    perdida_diaria::guardar_estado_con_unidad(&ruta_v5, &estado, V5)?;

    let guarda = GuardaDiaria::recuperar_con_unidad(CUENTA, &ruta_v5, corte, V5);
    assert_eq!(guarda.estado, Some(estado));
    let mut guarda = GuardaDiaria::recuperar_con_unidad(CUENTA, &ruta_v4j, corte, V5);
    assert_eq!(
        guarda.permite_apertura(corte, EQUITY),
        DecisionDiaria::DayEquityNd(CausaNd::EstadoIlegible)
    );
    assert_eq!(
        perdida_diaria::cargar_estado(&ruta_v5, CUENTA, dia),
        Err(CausaNd::EstadoIlegible)
    );

    let mitad = corte + MS_POR_DIA_UTC / 2;
    let siguiente_corte = corte + MS_POR_DIA_UTC;
    let ruta_v5_nueva = dir.join("diaria_cartera_nueva.txt");
    let mut cambio_ruta_propia =
        GuardaDiaria::recuperar_con_unidad(CUENTA, &ruta_v5_nueva, mitad, V5);
    cambio_ruta_propia.publicar_evidencia(vec![(0.0, 0.0)]);
    assert_eq!(
        cambio_ruta_propia.permite_apertura(mitad, EQUITY),
        DecisionDiaria::DayEquityNd(CausaNd::SinAncla)
    );
    assert_eq!(
        cambio_ruta_propia.observar(siguiente_corte - 1, EQUITY, EQUITY, GMDD),
        Transicion::SinAncla(CausaNd::SinAncla)
    );
    assert!(matches!(
        cambio_ruta_propia.observar(siguiente_corte, EQUITY, EQUITY, GMDD),
        Transicion::DiaAbierto(_)
    ));

    let mut cambio_misma_ruta = GuardaDiaria::recuperar_con_unidad(CUENTA, &ruta_v4j, mitad, V5);
    cambio_misma_ruta.publicar_evidencia(vec![(0.0, 0.0)]);
    assert_eq!(
        cambio_misma_ruta.permite_apertura(mitad, EQUITY),
        DecisionDiaria::DayEquityNd(CausaNd::EstadoIlegible)
    );
    assert_eq!(
        cambio_misma_ruta.observar(siguiente_corte - 1, EQUITY, EQUITY, GMDD),
        Transicion::SinAncla(CausaNd::EstadoIlegible)
    );
    assert!(matches!(
        cambio_misma_ruta.observar(siguiente_corte, EQUITY, EQUITY, GMDD),
        Transicion::DiaAbierto(_)
    ));
    Ok(())
}

#[test]
fn usdt_v4j_conserva_rutas_marca_arranque_y_flujos() -> io::Result<()> {
    let dir = dir_temporal()?;
    let anterior = RutasPico::del_espacio(ESPACIO, |n| dir.join(n));
    let explicita = RutasPico::del_espacio_con_unidad(ESPACIO, V4J, |n| dir.join(n));
    assert_eq!(anterior, explicita);
    assert_eq!(
        anterior.pico,
        dir.join("pico_capital_prueba_cartera4a_usdt.txt")
    );
    assert_eq!(
        anterior.marca,
        dir.join("pico_capital_prueba_cartera4a_usdt.definicion")
    );
    drawdown::guardar_marca_definicion(&anterior.marca)?;
    assert_eq!(
        std::fs::read_to_string(&anterior.marca)?,
        drawdown::MARCA_DEFINICION
    );
    assert!(drawdown::decidir_arranque_pico(&anterior).rearmar_stops);
    drawdown::guardar_pico(&anterior.pico, EQUITY)?;
    let arranque = drawdown::decidir_arranque_pico(&anterior);
    assert_eq!(arranque.carga, CargaPico::Leido(EQUITY));
    assert_eq!(
        arranque,
        drawdown::decidir_arranque_pico_con_unidad(&explicita, V4J)
    );

    let mut flujos = FlujosExternos::default();
    assert_eq!(
        flujos.registrar(CUENTA, 10, "usdt", -3.0, 1),
        RegistroDeFlujo::Nuevo
    );
    assert_eq!(
        flujos.registrar(CUENTA, RETIRO.id, RETIRO.activo, RETIRO.importe, 1),
        RegistroDeFlujo::OtroActivo
    );
    assert_eq!(flujos.neto_incierto(), -3.0);
    assert_eq!(flujos.origen_de_la_caida(), OrigenDeLaCaida::FlujoIncierto);

    let ruta = dir.join("perdida_diaria.txt");
    let corte = MS_POR_DIA_UTC;
    let dia = perdida_diaria::dia_utc(corte);
    let (estado, _) = EstadoDiario::abrir(CUENTA, dia, EQUITY, EQUITY, CONSERVATIVE_Q, GMDD)
        .expect("ancla de prueba");
    perdida_diaria::guardar_estado(&ruta, &estado)?;
    let texto = std::fs::read_to_string(&ruta)?;
    assert!(texto.starts_with("perdida_diaria v1\n"));
    assert_eq!(texto, estado.serializar());

    let mut anterior = GuardaDiaria::recuperar(CUENTA, &ruta, corte);
    let mut explicita = GuardaDiaria::recuperar_con_unidad(CUENTA, &ruta, corte, V4J);
    let usdt = FlujoExterno {
        id: 10,
        activo: "USDT",
        importe: -3.0,
    };
    assert_eq!(
        anterior.registrar_flujo(corte + 1, usdt.id, usdt.activo, usdt.importe),
        Ok(())
    );
    assert_eq!(
        explicita.registrar_flujo_con_fx(corte + 1, usdt, &fx_bnb()),
        Ok(())
    );
    assert_eq!(
        anterior.permite_apertura(corte + 1, 97.0),
        DecisionDiaria::Permitida
    );
    assert_eq!(
        explicita.permite_apertura(corte + 1, 97.0),
        DecisionDiaria::Permitida
    );
    assert_eq!(
        explicita.registrar_flujo_con_fx(corte + 2, RETIRO, &fx_bnb()),
        Err(CausaNd::FlujoOtroActivo)
    );
    assert_eq!(
        anterior.registrar_flujo(corte + 2, RETIRO.id, RETIRO.activo, RETIRO.importe),
        Err(CausaNd::FlujoOtroActivo)
    );
    assert_eq!(anterior.estado, explicita.estado);
    Ok(())
}

#[test]
fn cartera_reval_colateral_vs_trading_y_frenos_contract() {
    let arena = quantum_arena::GlobalArena::build_in_own_stack(EQUITY);
    let mut estrategia = FrenoEstrategia::new();
    estrategia.registrar(-1.0, 2.25, 1.0);
    let mut control = estrategia;
    let antes = drawdown::freno_duro(&arena, EQUITY, EQUITY);
    let despues = drawdown::freno_duro(&arena, EQUITY, 90.0);
    assert!(despues.caida_capital > antes.caida_capital);
    assert!(!despues.echado());
    assert_eq!(despues.caida_en_stops, antes.caida_en_stops);
    let ruptura = drawdown::freno_duro(&arena, EQUITY, EQUITY * (1.0 - antes.tope_capital) - 1.0);
    assert!(ruptura.por_capital());
    assert!(ruptura.echado());
    assert!(!ruptura.por_stops());
    assert_eq!(ruptura.caida_en_stops, antes.caida_en_stops);
    assert_eq!(estrategia, control);
    assert_eq!(
        estrategia.registrar(2.25, 2.25, 1.0),
        control.registrar(2.25, 2.25, 1.0)
    );
    assert_eq!(estrategia, control);
}
